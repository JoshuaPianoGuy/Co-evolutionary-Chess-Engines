"""Labelled positions for inherited replay buffers (cfg.replay_inherit).

Every position an engine learns from is written once, at the end of its generation, to
<run>/positions/gen_NNNNN.npy as one fixed-width row: its features, its legal moves and its raw
Stockfish label (targets.py turns raw labels into targets when the row is read, with the
current config). A position's id is (generation << GEN_SHIFT) | row.

Value-only rows (cfg.value_rows, value-policy-plans.md §2a: the positions after each MultiPV
move, labelled with that move's negated score) go to gen_NNNNN_v.npy, ~80 bytes a row, and
their ids carry VFLAG.

An individual's inherited buffers are just arrays of ids: what its parents had learned from
during their lives plus what they had inherited themselves (lineage experience only, never
other lineages' games). Workers memory-map the generation files and read the sampled rows.

Files written before raw labels were stored (DTYPE_V1) hold the policy and scalar value
targets themselves; they are still read, with those targets.
"""
from __future__ import annotations

import os

import numpy as np

from engine import MAX_ACTIVE, PAD
from targets import policy_target, value_target, wdl_from_cp

MP = 128                  # positions with more legal moves are learned from but not stored
GEN_SHIFT = 20            # up to ~1M stored positions per generation
ROW_MASK = (1 << GEN_SHIFT) - 1
VFLAG = np.int64(1) << 40  # id of a value-only row
SEED_GEN0 = 1 << 19       # seed positions (seed_gen.py) use generation numbers from here up, so
                          # they never clash with a run's generations and are easy to tell apart
NL = 8                    # MultiPV lines kept per position
NO_RES = -128

DTYPE_V1 = np.dtype([("idx", np.int16, (MAX_ACTIVE,)), ("nm", np.int16), ("fr", np.int8, (MP,)),
                     ("to", np.int16, (MP,)), ("pt", np.float16, (MP,)), ("v", np.float32)])
DTYPE = np.dtype(DTYPE_V1.descr + [("score", np.int16), ("wdl", np.uint16, (3,)), ("nl", np.uint8),
                                   ("lk", np.uint8, (NL,)), ("lcp", np.int16, (NL,)), ("res", np.int8)])
DTYPE_VAL = np.dtype([("idx", np.int16, (MAX_ACTIVE,)), ("score", np.int16), ("wdl", np.uint16, (3,)),
                      ("res", np.int8)])


def chunk_path(d, gen, value=False):
    return os.path.join(d, f"gen_{gen:05d}{'_v' if value else ''}.npy")


def gen_of(ids):
    return (np.asarray(ids, np.int64) & (VFLAG - 1)) >> GEN_SHIFT


def is_seed(ids):
    """True for seed positions (fresh-run scaffolding from seed_gen.py)."""
    return gen_of(ids) >= SEED_GEN0


def make_ids(gen, n, value=False):
    ids = (np.int64(gen) << GEN_SHIFT) | np.arange(n, dtype=np.int64)
    return ids | VFLAG if value else ids


def _raw_fields(a, raw):
    a["score"] = int(np.clip(raw["score"], -32000, 32000))
    a["wdl"] = raw["wdl"] if raw.get("wdl") is not None else (0, 0, 0)
    a["res"] = NO_RES if raw.get("res") is None else raw["res"]


def pack(rows):
    """Policy rows (engine row tuples with a raw label) -> (structured array, kept mask)."""
    keep = np.array([len(r[2]) <= MP for r in rows], dtype=bool)
    arr = np.zeros(int(keep.sum()), dtype=DTYPE)
    j = 0
    for r, k in zip(rows, keep):
        if not k:
            continue
        ix, _, fr, to, pt, v, _, _, raw = r
        m = len(fr)
        a = arr[j]
        a["idx"] = ix
        a["nm"] = m
        a["fr"][:m] = fr
        a["to"][:m] = to
        a["pt"][:m] = pt
        a["v"] = v if np.ndim(v) == 0 else float(v[0] - v[2])
        _raw_fields(a, raw)
        nl = min(NL, len(raw["lk"]))
        a["nl"] = nl
        a["lk"][:nl] = raw["lk"][:nl]
        a["lcp"][:nl] = np.clip(raw["lcp"][:nl], -32000, 32000)
        j += 1
    return arr, keep


def pack_values(rows):
    """Value-only rows -> structured array (all kept)."""
    arr = np.zeros(len(rows), dtype=DTYPE_VAL)
    for a, r in zip(arr, rows):
        a["idx"] = r[0]
        _raw_fields(a, r[8])
    return arr


def _res(x):
    return None if int(x) == NO_RES else int(x)


def _wdl(x):
    return None if int(x.sum()) == 0 else tuple(int(t) for t in x)


def policy_row(rec, cfg, mix=True, weight=1.0):
    """One stored policy record -> engine row tuple, targets from the current config."""
    m = int(rec["nm"])
    ix = rec["idx"].astype(np.int32)
    fr, to = rec["fr"][:m].astype(np.int32), rec["to"][:m].astype(np.int32)
    if "score" in rec.dtype.names:
        nl = int(rec["nl"])
        pt = policy_target(m, rec["lk"][:nl], rec["lcp"][:nl], cfg)
        vt = value_target(int(rec["score"]), _wdl(rec["wdl"]), _res(rec["res"]), cfg, mix)
    else:                                   # DTYPE_V1: targets as stored
        pt = rec["pt"][:m].astype(np.float32)
        v = float(rec["v"])
        vt = (wdl_from_cp(np.arctanh(np.clip(v, -0.999999, 0.999999)) * cfg.value_cp_scale)
              if getattr(cfg, "value_head", "scalar") == "wdl" else v)
    return (ix, (ix != PAD).astype(np.float32), fr, to, pt, vt, weight, weight, None)


_EMPTY_I = np.zeros(0, np.int32)
_EMPTY_F = np.zeros(0, np.float32)


def value_row(rec, cfg, mix=True):
    ix = rec["idx"].astype(np.int32)
    vt = value_target(int(rec["score"]), _wdl(rec["wdl"]), _res(rec["res"]), cfg, mix)
    return (ix, (ix != PAD).astype(np.float32), _EMPTY_I, _EMPTY_I, _EMPTY_F, vt,
            cfg.value_row_weight, 0.0, None)


class Reader:
    """Worker-side access to stored positions, by id. Generation files are memory-mapped."""

    def __init__(self, dirs, cfg, max_open=200):
        self.dirs = list(dirs)
        self.cfg = cfg
        self.cache = {}
        self.max_open = max_open

    def _chunk(self, gen, value):
        c = self.cache.get((gen, value))
        if c is None:
            for d in self.dirs:
                p = chunk_path(d, gen, value)
                if os.path.exists(p):
                    c = np.load(p, mmap_mode="r")
                    break
            else:
                raise FileNotFoundError(f"no stored positions for generation {gen} in {self.dirs}")
            if len(self.cache) >= self.max_open:
                self.cache.pop(next(iter(self.cache)))
            self.cache[(gen, value)] = c
        return c

    def rows(self, ids):
        """Ids -> engine row tuples (see Engine.learn), targets from the current config."""
        ids = np.asarray(ids, dtype=np.int64)
        value = (ids & VFLAG) != 0
        gens = gen_of(ids)
        out = [None] * len(ids)
        for v in (False, True):
            for g in np.unique(gens[value == v]):
                sel = np.nonzero((gens == g) & (value == v))[0]
                recs = self._chunk(int(g), v)[ids[sel] & ROW_MASK]
                for j, rec in zip(sel, recs):
                    out[j] = value_row(rec, self.cfg) if v else policy_row(rec, self.cfg)
        return out
