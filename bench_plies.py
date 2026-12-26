"""Time production search (Engine.choose_move) at several plies, under a realistic worker load.

Positions come from the run's last generation of games. Each worker times every ply setting on
its own slice of positions with the best white engine (white to move) or black engine (black to
move), so all plies see the same positions under the same parallel load.

    python bench_plies.py runs/scaled_eqc_ctrl --plies 3 4 --positions 2000 --workers 10
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from config import Config
from profile_costs import positions


def _work(task):
    os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
    import bulletchess as bc
    from engine import Engine, Features
    run, cfg_dict, fens, plies, engine_tag = task
    out = {}
    engines = {}
    for side in ("white", "black"):
        p = dict(np.load(os.path.join(run, "best", f"{side}_rank0_{engine_tag}.npz")))
        engines[side] = p
    boards = [bc.Board.from_fen(f) for f in fens]
    for n in plies:
        cfg = Config(**cfg_dict)
        cfg.search_plies = n
        es = {s: Engine(engines[s], 0.0, cfg, learns=False) for s in engines}
        for b in boards[:5]:                                  # warm up MLX shapes
            es["white" if b.turn == bc.WHITE else "black"].choose_move(b, Features(b))
        ts = []
        for b in boards:
            e = es["white" if b.turn == bc.WHITE else "black"]
            t0 = time.perf_counter()
            e.choose_move(b, Features(b))
            ts.append(time.perf_counter() - t0)
        out[n] = ts
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--plies", type=int, nargs="+", default=[3, 4])
    ap.add_argument("--positions", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--engine", default="birth", choices=["birth", "learned"])
    a = ap.parse_args()
    base = json.load(open(os.path.join(a.run, "config.json")))
    cfg = Config(**{k: v for k, v in base.items() if k in Config.__dataclass_fields__})
    fens = positions(a.run, a.positions, np.random.default_rng(0))
    slices = [fens[i::a.workers] for i in range(a.workers)]
    tasks = [(a.run, cfg.to_dict(), s, a.plies, a.engine) for s in slices]
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(_work, tasks))
    out = {"run": a.run, "positions": len(fens), "workers": a.workers,
           "top_k_root": cfg.top_k_root, "seconds": time.time() - t0, "plies": {}}
    print(f"{a.run}: {len(fens)} positions, {a.workers} workers in parallel, "
          f"root top-k {cfg.top_k_root}, qsearch {cfg.qsearch_depth}")
    base_ms = None
    for n in a.plies:
        ts = np.concatenate([r[n] for r in res]) * 1000
        row = {"mean_ms": float(ts.mean()), "median_ms": float(np.median(ts)),
               "p90_ms": float(np.percentile(ts, 90)), "max_ms": float(ts.max())}
        base_ms = base_ms or row["mean_ms"]
        row["ratio"] = row["mean_ms"] / base_ms
        out["plies"][n] = row
        print(f"  {n}-ply: mean {row['mean_ms']:7.1f} ms/move  median {row['median_ms']:7.1f}  "
              f"p90 {row['p90_ms']:7.1f}  max {row['max_ms']:8.1f}  ({row['ratio']:.2f}x)")
    path = os.path.join(a.run, "bench_plies.json")
    json.dump(out, open(path, "w"), indent=1)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
