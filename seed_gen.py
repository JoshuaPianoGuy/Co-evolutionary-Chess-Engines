"""Seed positions for fresh runs (fresh runs plan.md, buffer seeding).

Random short openings: k uniformly random legal moves from the start position (k in
[--kmin, --kmax]), labelled by Stockfish exactly as training positions are (depth, MultiPV and
targets from --config). Positions with |eval| >= --max-cp (side to move) are dropped, and
duplicates (same placement, side, castling and en passant) are kept once. Stockfish only grades
positions here; it never chooses which positions are seen. Optionally (--extend-frac, default 0)
a share of openings continues for --extend-plies plies, each move picked at random from
Stockfish's top 3 lines; extended positions are counted separately in meta.json.

Output in --out:
    gen_<SEED_GEN0 + c>.npy   seed chunks, in random order (positions.py format, raw labels)
    heldout.npy               a neutral held-out slice no run trains on and no lineage produced
    meta.json                 chunks, counts, settings, k histogram, rejection rates

EvolutionManager gives individual i the seed ids [i x seed_per_lineage, (i+1) x seed_per_lineage),
so lineages start disjoint. Generate once and reuse for every fresh run.

    python seed_gen.py --out seeds/open16_d8 --positions 1048576 --heldout 10000
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from config import Config
from positions import SEED_GEN0, chunk_path, pack

CHUNK = 1 << 17          # positions per seed chunk file
_W = {}


def _init(cfg_dict):
    os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
    from teacher import Teacher
    cfg = Config(**cfg_dict)
    _W["cfg"] = cfg
    _W["teacher"] = Teacher(cfg.stockfish_path, cfg.sf_depth, cfg.sf_multipv, cfg.sf_hash_mb)


def _label(b):
    """(analysis, row, key) for board b, or None if the game is over."""
    import bulletchess as bc
    from engine import Features, make_targets, raw_label
    if b in bc.CHECKMATE or b in bc.DRAW:
        return None
    cfg, t = _W["cfg"], _W["teacher"]
    t.new_game()
    fen = b.fen()
    an = t.analyse(fen)
    if not an["moves"]:
        return None
    f = Features(b)
    pt, vt = make_targets(f, an, cfg)
    raw = raw_label(f, an)
    raw["res"] = None                      # no game: value target is Stockfish's alone
    to = f.to if cfg.policy_head == "piece_to" else f.to % 64
    return an, (f.idx, f.mask, f.fr, to, pt, vt, 1.0, 1.0, raw), " ".join(fen.split()[:4])


def _work(task):
    """task: (seed, openings, kmin, kmax, max_cp, extend_frac, extend_plies)
    -> (packed array, keys, ks, extended flags, stats)."""
    import bulletchess as bc
    seed, n, kmin, kmax, max_cp, ext_frac, ext_plies = task
    rng = np.random.default_rng(seed)
    rows, keys, ks, ext = [], [], [], []
    st = {"openings": 0, "game_over": 0, "rejected_eval": 0, "labels": 0}

    def keep(b, k, extended):
        r = _label(b)
        if r is None:
            st["game_over"] += 1
            return None
        st["labels"] += 1
        an, row, key = r
        if abs(an["score"]) >= max_cp:
            st["rejected_eval"] += 1
            return an
        rows.append(row); keys.append(key); ks.append(k); ext.append(extended)
        return an

    for _ in range(n):
        st["openings"] += 1
        b = bc.Board()
        k = int(rng.integers(kmin, kmax + 1))
        over = False
        for _ in range(k):
            moves = b.legal_moves()
            if not moves or b in bc.DRAW:
                over = True
                break
            b.apply(moves[int(rng.integers(len(moves)))])
        if over:
            st["game_over"] += 1
            continue
        an = keep(b, k, False)
        if an is None or rng.random() >= ext_frac:
            continue
        for j in range(ext_plies):           # extension: random pick among Stockfish's top 3
            top = [m for m, _ in an["moves"][:3]]
            b.apply(bc.Move.from_uci(top[int(rng.integers(len(top)))]))
            an = keep(b, k + j + 1, True)
            if an is None:
                break
    arr, kept = pack(rows)
    sel = np.nonzero(kept)[0]
    return arr, [keys[i] for i in sel], [ks[i] for i in sel], [ext[i] for i in sel], st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--positions", type=int, default=1 << 20, help="seed positions (after the held-out slice)")
    ap.add_argument("--heldout", type=int, default=10000, help="neutral held-out positions")
    ap.add_argument("--config", default="runs/scaled_eqc_ctrl/config.json",
                    help="run config for depth, MultiPV, policy head and targets")
    ap.add_argument("--depth", type=int, help="Stockfish depth (default: the config's sf_depth)")
    ap.add_argument("--kmin", type=int, default=0)
    ap.add_argument("--kmax", type=int, default=16)
    ap.add_argument("--max-cp", type=int, default=300)
    ap.add_argument("--extend-frac", type=float, default=0.0)
    ap.add_argument("--extend-plies", type=int, default=4)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--batch", type=int, default=2000, help="openings per task")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    base = json.load(open(a.config))
    cfg = Config(**{k: v for k, v in base.items() if k in Config.__dataclass_fields__})
    if a.depth:
        cfg.sf_depth = a.depth
    os.makedirs(a.out, exist_ok=True)
    need = a.positions + a.heldout
    parts, seen, ks, ext = [], set(), [], []
    stats = {"openings": 0, "game_over": 0, "rejected_eval": 0, "labels": 0, "duplicates": 0}
    t0, task_seed, have = time.time(), a.seed * 1_000_003, 0
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(cfg.to_dict(),)) as ex:
        while have < need:
            # enough openings for the shortfall, assuming ~half survive (rejects, duplicates),
            # in rounds of at most 4 tasks per worker so the last round overshoots little
            n_tasks = min(4 * a.workers, max(a.workers, int(np.ceil(2 * (need - have) / a.batch))))
            tasks = [(task_seed + i, a.batch, a.kmin, a.kmax, a.max_cp, a.extend_frac, a.extend_plies)
                     for i in range(n_tasks)]
            task_seed += n_tasks
            for arr, keys, k_, e_, st in ex.map(_work, tasks):
                for kk in stats:
                    stats[kk] += st.get(kk, 0)
                new = [i for i, key in enumerate(keys) if key not in seen and not seen.add(key)]
                stats["duplicates"] += len(keys) - len(new)
                parts.append(arr[new]); ks += [k_[i] for i in new]; ext += [e_[i] for i in new]
                have += len(new)
                if have >= need:
                    break
            print(f"{have:,} / {need:,} positions, {stats['labels']:,} labels "
                  f"({time.time() - t0:.0f}s)", flush=True)
    arr = np.concatenate(parts)
    perm = np.random.default_rng(a.seed).permutation(len(arr))[:need]
    arr, ks, ext = arr[perm], np.array(ks)[perm], np.array(ext)[perm]
    np.save(os.path.join(a.out, "heldout.npy"), arr[:a.heldout])
    chunks = []
    for c, s in enumerate(range(a.heldout, need, CHUNK)):
        part = arr[s:min(s + CHUNK, need)]
        np.save(chunk_path(a.out, SEED_GEN0 + c), part)
        chunks.append([SEED_GEN0 + c, len(part)])
    meta = {"positions": a.positions, "heldout": a.heldout, "chunks": chunks,
            "depth": cfg.sf_depth, "multipv": cfg.sf_multipv, "policy_head": cfg.policy_head,
            "kmin": a.kmin, "kmax": a.kmax, "max_cp": a.max_cp, "extend_frac": a.extend_frac,
            "extend_plies": a.extend_plies, "seed": a.seed, "config": a.config,
            "extended_share": float(ext.mean()),
            "k_hist": {int(k): int(n) for k, n in zip(*np.unique(ks, return_counts=True))},
            "stats": stats, "seconds": time.time() - t0}
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    print(f"saved {a.out}: {a.positions:,} seed positions in {len(chunks)} chunks + {a.heldout:,} held-out; "
          f"{stats['rejected_eval'] / max(1, stats['labels']):.0%} rejected (|eval| >= {a.max_cp}), "
          f"{stats['duplicates']:,} duplicates, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
