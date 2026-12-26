"""Offline head-training lab (value-policy-plans.md §5.1-5.4): compare training variants on
identical data, without co-evolution games.

Every variant starts from the same engine weights and takes the same number of optimiser steps
on the same stream of stored positions (same sampling seed), exactly as lifetime learning does
(Engine.step: Adam, LR gene x adam_lr_scale, decay, clamping, head-training mode). Then they are
compared on a held-out set with target-independent metrics: value MSE against tanh(cp/scale),
policy top-1 and top-k recall, plus the policy cross-entropy, and the gradient norm each loss
sends into the shared accumulator (W1, b1), which shows whether the policy dominates it (§5.3).

Uses:
  * interference test (§5.4): "value_only:policy_loss_weight=0" against the joint baseline.
    If the joint run's held-out value MSE is clearly worse, the policy hurts the value head.
  * loss balance (§5.3): policy_loss_weight=0.03 / 0.1 / 0.3.
  * policy targets (§5.2): policy_temp_cp=200, policy_unlisted_margin_cp=100 (needs raw labels:
    --label-gens, since files written before raw labels keep their old targets).
  * value targets (§3): value_head=wdl, value_rows (value_replay_batch=64).

    python head_lab.py runs/scaled_g8cap_550 --steps 3000 \\
        --variant joint --variant value_only:policy_loss_weight=0 \\
        --variant stopgrad:head_training=stopgrad --variant beta0.1:policy_loss_weight=0.1

    # Stockfish-label the last 20 generations' games once (raw labels, value rows) into
    # <run>/headlab/, then target variants work too:
    python head_lab.py runs/scaled_g8cap_550 --label-gens 20 --variant joint \\
        --variant t200:policy_temp_cp=200 --variant unlisted:policy_unlisted_margin_cp=100
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from config import Config


def load_cfg(run):
    c = json.load(open(os.path.join(run, "config.json")))
    c = {k: v for k, v in c.items() if k in Config.__dataclass_fields__}
    c["lr_bounds"] = tuple(c["lr_bounds"])
    return Config(**c)


def parse_variant(s, base):
    name, _, kv = s.partition(":")
    over = {}
    for item in filter(None, kv.split(",")):
        k, v = item.split("=")
        f = Config.__dataclass_fields__[k]
        t = type(getattr(base, k))
        over[k] = (v.lower() in ("1", "true", "yes")) if t is bool else t(v)
    if over.get("value_rows") and not over.get("value_replay_batch"):
        over["value_replay_batch"] = 64
    return name, over


def label(run, cfg, gens, workers, depth=None):
    """Label the last `gens` generations of the run's games (+ the generation before them as the
    held-out set) with raw labels and value rows, into <run>/headlab/ (<run>/headlab_d<depth>/
    at a given Stockfish depth). Done once; reused."""
    from evolution_manager import _worker_init, _worker_label
    from positions import chunk_path, pack, pack_values
    out = os.path.join(run, "headlab" if depth is None else f"headlab_d{depth}")
    games = [json.loads(l) for l in open(os.path.join(run, "games.jsonl"))]
    last = max(g["generation"] for g in games)
    want = list(range(last - gens, last + 1))
    if all(os.path.exists(chunk_path(out, g)) for g in want[1:]) and os.path.exists(
            os.path.join(out, "heldout.npy")):
        return out, want[1:]
    os.makedirs(out, exist_ok=True)
    lcfg = Config(**(cfg.to_dict() | {"value_rows": True} | ({} if depth is None else {"sf_depth": depth})))
    t0 = time.time()
    with ProcessPoolExecutor(workers, initializer=_worker_init, initargs=(lcfg.to_dict(),)) as ex:
        for g in want:
            lines = [(x["line"], x.get("result")) for x in games if x["generation"] == g]
            parts = list(ex.map(_worker_label, [lines[i::workers] for i in range(workers)]))
            rows = [r for p, _ in parts for r in p]
            vrows = [r for _, p in parts for r in p]
            arr, _ = pack(rows)
            if g == want[0]:
                np.save(os.path.join(out, "heldout.npy"), arr)
            else:
                np.save(chunk_path(out, g), arr)
                np.save(chunk_path(out, g, value=True), pack_values(vrows))
            print(f"labelled generation {g} at depth {lcfg.sf_depth}: {len(arr)} positions, "
                  f"{len(vrows)} value rows ({time.time() - t0:.0f}s)", flush=True)
    return out, want[1:]


def heldout_arrays(path, cfg):
    import mlx.core as mx
    from engine import PAD
    from positions import policy_row
    arr = np.load(path)
    n, mp = len(arr), int(arr["nm"].max())
    lm = (np.arange(mp)[None, :] < arr["nm"][:, None]).astype(np.float32)
    idx = arr["idx"].astype(np.int32)
    pt = np.zeros((n, mp), np.float32)
    for i, rec in enumerate(arr):
        r = policy_row(rec, cfg, mix=False)
        pt[i, :len(r[4])] = r[4]
    vs = (np.tanh(arr["score"].astype(np.float32) / cfg.value_cp_scale)
          if "score" in arr.dtype.names else arr["v"].astype(np.float32))
    return [mx.array(np.ascontiguousarray(a)) for a in (
        idx, (idx != PAD).astype(np.float32), arr["fr"][:, :mp].astype(np.int32),
        arr["to"][:, :mp].astype(np.int32), lm, pt, vs)]


def trunk_grad_norms(eng, rows):
    """|grad| on the shared accumulator (W1, b1) from the value loss and from the policy loss,
    each as weighted in the variant (value_loss_weight / policy_loss_weight)."""
    import mlx.core as mx
    from engine import _loss, make_batch
    batch = make_batch(rows, len(rows))
    out = []
    for wv, wp in ((eng.cfg.value_loss_weight, 0.0), (0.0, eng.cfg.policy_loss_weight)):
        g = mx.grad(lambda P: _loss(P, *batch, mx.array(wv), mx.array(wp),
                                    stopgrad=eng.mode == "stopgrad")[0])(eng.p)
        out.append(float(mx.sqrt(mx.sum(mx.square(g["W1"])) + mx.sum(mx.square(g["b1"])))))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", help="run directory (config, positions, heldout.npy, best/)")
    ap.add_argument("--engine", default="white_rank0_learned", help="start weights in <run>/best")
    ap.add_argument("--variant", action="append", default=[],
                    help="name[:key=value,...] config overrides; first is the baseline")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--gens", type=int, default=20, help="latest stored generations to sample from")
    ap.add_argument("--label-gens", type=int, default=0,
                    help="Stockfish-label this many generations of games first (raw labels)")
    ap.add_argument("--label-depth", type=int,
                    help="with --label-gens: Stockfish depth for the labels (default: the run's), "
                         "stored in <run>/headlab_d<depth>/")
    ap.add_argument("--heldout", help="held-out .npy to evaluate on (default: the run's own, or the "
                    "labelled generation before --label-gens' window)")
    ap.add_argument("--lr", type=float, help="LR gene (default: the engine's own)")
    ap.add_argument("--topk", type=int, nargs="+", default=[3, 5, 10])
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scratch", action="store_true",
                    help="start every variant from fresh random weights (its own config, e.g. "
                         "acc_size) instead of --engine: a capacity test, not a fine-tuning one")
    ap.add_argument("--pos-runs", nargs="*", default=[],
                    help="also sample stored positions from these runs' positions/ (e.g. a resumed "
                         "run's ancestors); --gens then counts the combined generations")
    ap.add_argument("--save-dir", help="save each variant's final weights as <dir>/<variant>.npz")
    ap.add_argument("--out", help="JSON output (default <run>/headlab.json)")
    a = ap.parse_args()

    import mlx.core as mx
    from engine import Engine, add_pair_head, add_policy_hidden, heldout_metrics, to_wdl_head
    from positions import Reader, chunk_path, make_ids

    base = load_cfg(a.run)
    meta = json.load(open(os.path.join(a.run, "best", "meta.json")))
    name = a.engine.rsplit("_", 1)[0]
    lr = a.lr or next(e["lr"] for e in meta["engines"] if e["name"] == name)
    P0 = dict(np.load(os.path.join(a.run, "best", a.engine + ".npz")))

    if a.label_gens:
        data_dir, gens = label(a.run, base, a.label_gens, a.workers, a.label_depth)
        held_path = os.path.join(data_dir, "heldout.npy")
    else:
        data_dirs = [os.path.join(r, "positions") for r in [a.run] + a.pos_runs]
        where = {}
        for d in data_dirs:
            for n in os.listdir(d):
                if n.startswith("gen_") and n.endswith(".npy") and "_v" not in n:
                    where.setdefault(int(n[4:9]), d)
        gens = sorted(where)[-a.gens:]
        held_path = os.path.join(a.run, "heldout.npy")
    if a.label_gens:
        data_dirs, where = [data_dir], {g: data_dir for g in gens}
    held_path = a.heldout or held_path
    ids = np.concatenate([make_ids(g, len(np.load(chunk_path(where[g], g), mmap_mode="r"))) for g in gens])
    vfiles = [g for g in gens if os.path.exists(chunk_path(where[g], g, value=True))]
    vids = (np.concatenate([make_ids(g, len(np.load(chunk_path(where[g], g, True), mmap_mode="r")), True)
                            for g in vfiles]) if vfiles else np.zeros(0, np.int64))
    print(f"{a.engine} (LR gene {lr:.4g}) | {len(ids)} positions, {len(vids)} value rows from "
          f"generations {gens[0]}-{gens[-1]} | held-out {held_path} | {a.steps} steps per variant\n",
          flush=True)

    variants = [parse_variant(v, base) for v in (a.variant or ["joint"])]
    results = {}
    for vname, over in variants:
        cfg = Config(**(base.to_dict() | over))
        cfg.lr_bounds = tuple(cfg.lr_bounds)
        if over.get("value_rows") and not len(vids):
            raise SystemExit(f"{vname}: no value rows stored; use --label-gens")
        if a.scratch:
            from engine import random_genome
            P = random_genome(cfg, np.random.default_rng(a.seed))["params"]
        else:
            P = {k: v.copy() for k, v in P0.items()}
        if cfg.value_head == "wdl":
            to_wdl_head(P)
        add_pair_head(P, cfg, np.random.default_rng(a.seed))
        add_policy_hidden(P, cfg, np.random.default_rng(a.seed + 1))
        held = heldout_arrays(held_path, cfg)
        reader = Reader(data_dirs, cfg)
        eng = Engine(P, lr, cfg, inherited=ids, vinherited=vids, reader=reader)
        eng._rng = np.random.default_rng(a.seed)         # same sample stream for every variant
        nb, kv = cfg.replay_batch, cfg.value_replay_batch
        hist = []

        def evaluate(step):
            m = [heldout_metrics(eng.p, *held, k) for k in a.topk]
            rows = eng._sample([], ids, nb) + eng._sample([], vids, kv)
            gv, gp = trunk_grad_norms(eng, rows)
            r = {"step": step, "value_mse": m[0][0], "policy_ce": m[0][1], "top1": m[0][2],
                 **{f"top{k}_recall": x[3] for k, x in zip(a.topk, m)},
                 "trunk_grad_value": gv, "trunk_grad_policy": gp}
            hist.append(r)
            print(f"  {vname:<14} step {step:5d}  value mse {r['value_mse']:.4f}  policy ce "
                  f"{r['policy_ce']:.3f}  top1 {r['top1']:.3f}  "
                  + "  ".join(f"top{k} {r[f'top{k}_recall']:.3f}" for k in a.topk)
                  + f"  |grad W1| value {gv:.3g} policy {gp:.3g}", flush=True)

        prio_err = []

        def sample():
            """Uniform rows, or with prio_alpha > 0 a prio_mix share picked by value error."""
            if cfg.prio_alpha <= 0 or cfg.prio_mix <= 0:
                return eng._sample([], ids, nb)
            kp = max(1, int(round(nb * cfg.prio_mix)))
            cand = eng._sample([], ids, kp * cfg.prio_pool)
            v = eng._batch([(r[0], r[1]) for r in cand])[0][:len(cand)].reshape(-1)
            err = np.abs(v - np.array([float(np.ravel(r[5])[0]) for r in cand])) + 1e-3
            pr = err ** cfg.prio_alpha
            pick = eng._rng.choice(len(cand), size=kp, replace=False, p=pr / pr.sum())
            prio_err.append((float(err[pick].mean()), float(err.mean())))
            return [cand[i] for i in pick] + eng._sample([], ids, nb - kp)

        t0 = time.time()
        evaluate(0)
        for step in range(1, a.steps + 1):
            rows = sample() + eng._sample([], vids, kv)
            if prio_err and step % a.eval_every == 0:
                pe = np.array(prio_err[-a.eval_every:])
                print(f"  {vname:<14} prioritised rows |value err| {pe[:, 0].mean():.3f} vs "
                      f"candidates {pe[:, 1].mean():.3f}", flush=True)
            eng.step(rows, nb + kv)
            if step % a.eval_every == 0 or step == a.steps:
                evaluate(step)
        results[vname] = {"overrides": over, "history": hist, "seconds": time.time() - t0}
        if a.save_dir:
            os.makedirs(a.save_dir, exist_ok=True)
            np.savez(os.path.join(a.save_dir, f"{vname}.npz"), **eng.export_params())

    first = variants[0][0]
    print(f"\nfinal, change from step 0 (baseline = {first}):")
    keys = ["value_mse", "policy_ce", "top1"] + [f"top{k}_recall" for k in a.topk]
    print(f'{"variant":<14}' + "".join(f"{k:>20}" for k in keys))
    for vname, r in results.items():
        h0, h1 = r["history"][0], r["history"][-1]
        print(f"{vname:<14}" + "".join(f"{h1[k]:.4f} ({h1[k] - h0[k]:+.4f})".rjust(20) for k in keys))
    out = a.out or os.path.join(a.run, "headlab.json")
    json.dump({"run": a.run, "engine": a.engine, "lr": lr, "steps": a.steps, "results": results},
              open(out, "w"), indent=2)
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
