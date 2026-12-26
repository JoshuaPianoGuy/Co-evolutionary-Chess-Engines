"""Offline test of the sleep phase (policy-bottleneck-plan.md step 5), before any fork.

Loads a run's checkpoint (the next generation's children, mutated but not yet slept, with their
inherited buffers), runs Engine.sleep on some of them for each variant, and reports the change in
held-out metrics (the run's heldout.npy, or --heldout), the change in loss on the held-back buffer
positions, the steps taken before early stopping, and the time per individual.

    python sleep_lab.py runs/scaled_div_760 --per-side 3 \\
        --variant s300:sleep_steps=300 --variant s1000:sleep_steps=1000 \\
        --variant s1000_lr4:sleep_steps=1000,sleep_lr=0.004
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from config import Config
from positions import SEED_GEN0, gen_of
from head_lab import heldout_arrays, load_cfg, parse_variant

_W = {}


def _init(held_path, pos_dirs):
    os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
    _W["held_path"], _W["pos_dirs"] = held_path, pos_dirs


def _run(t):
    import mlx.core as mx
    from engine import Engine, heldout_metrics
    from positions import Reader
    cfg = Config(**t["cfg"])
    cfg.lr_bounds = tuple(cfg.lr_bounds)
    held = heldout_arrays(_W["held_path"], cfg)
    g = t["genome"]
    lr = cfg.sleep_lr if cfg.sleep_lr > 0 else g["lr"]
    e = Engine(g["params"], lr, cfg, inherited=t["buf"], reader=Reader(_W["pos_dirs"], cfg),
               vinherited=t["vbuf"])
    e._rng = np.random.default_rng(t["seed"])
    before = heldout_metrics(e.p, *held, cfg.top_k_root)
    st = e.sleep(cfg.sleep_steps, cfg.sleep_batch, cfg.sleep_val, cfg.sleep_eval_every,
                 cfg.sleep_patience, cfg.sleep_warmup, cfg.sleep_bias_correct,
                 ids=t.get("sleep_ids"), epochs=cfg.sleep_epochs)
    after = heldout_metrics(e.p, *held, cfg.top_k_root)
    return {"variant": t["variant"], "ind": t["ind"], "before": before, "after": after, **st}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", help="run directory with checkpoint.pkl, config.json, heldout.npy")
    ap.add_argument("--variant", action="append", default=[],
                    help="name:key=value,... config overrides (sleep_steps, sleep_batch, sleep_lr, ...)")
    ap.add_argument("--per-side", type=int, default=3, help="individuals per side to sleep")
    ap.add_argument("--heldout", help="held-out .npy (default <run>/heldout.npy)")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", help="JSON output (default <run>/sleeplab.json)")
    a = ap.parse_args()

    base = load_cfg(a.run)
    ck = pickle.load(open(os.path.join(a.run, "checkpoint.pkl"), "rb"))
    pos_dirs = ck["pos_dirs"]
    held_path = a.heldout or os.path.join(a.run, "heldout.npy")
    rng = np.random.default_rng(a.seed)
    inds = []
    for s in ("white", "black"):
        pop = ck["pop"][s]
        for j in rng.choice(len(pop), size=min(a.per_side, len(pop)), replace=False):
            inds.append((f"{s}{j}", pop[j]))
    variants = [parse_variant(v, base) for v in (a.variant or ["default:sleep_steps=500"])]
    tasks = []
    for vname, over in variants:
        cfg = Config(**(base.to_dict() | over))
        for k, (name, ind) in enumerate(inds):
            sids = None
            if cfg.sleep_new_gens > 0:
                g_ = gen_of(ind["buf"])
                sids = ind["buf"][(g_ >= ck["generation"] - cfg.sleep_new_gens) & (g_ < SEED_GEN0)]
            tasks.append({"sleep_ids": sids, "variant": vname, "ind": name, "cfg": cfg.to_dict(), "genome": ind["genome"],
                          "buf": ind["buf"], "vbuf": ind["vbuf"], "seed": a.seed + k})
    print(f"{a.run} gen {ck['generation']}: {len(inds)} individuals x {len(variants)} variants, "
          f"buffers ~{np.mean([len(i['buf']) for _, i in inds]):.0f} | held-out {held_path}", flush=True)
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(held_path, pos_dirs)) as ex:
        res = list(ex.map(_run, tasks))
    names = ("value", "policy", "top1", "topk")
    print(f"\n{'variant':<14} {'steps':>6} {'s/ind':>6} {'val dloss':>9} " +
          " ".join(f"{'d' + n:>9}" for n in names))
    summary = {}
    for vname, _ in variants:
        r = [x for x in res if x["variant"] == vname and x["steps"]]
        if not r:
            print(f"{vname:<14} (no sleep: buffer too small?)")
            continue
        d = np.mean([[b - a_ for a_, b in zip(x["before"], x["after"])] for x in r], axis=0)
        row = {"steps": float(np.mean([x["steps"] for x in r])),
               "seconds": float(np.mean([x["seconds"] for x in r])),
               "val_dloss": float(np.mean([x["val_after"][0] - x["val_before"][0] for x in r])),
               **{f"d{n}": float(v) for n, v in zip(names, d)}}
        summary[vname] = row
        print(f"{vname:<14} {row['steps']:6.0f} {row['seconds']:6.1f} {row['val_dloss']:+9.4f} " +
              " ".join(f"{row['d' + n]:+9.4f}" for n in names))
    out = a.out or os.path.join(a.run, "sleeplab.json")
    json.dump({"summary": summary, "results": res}, open(out, "w"), indent=1, default=float)
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
