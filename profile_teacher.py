"""Profile Stockfish teacher depth: cost per call and label quality.

Cost: ms per analyse() call at each depth, single process and with `--workers` processes
analysing at once (the training load: one Stockfish per worker). Quality: each depth's
labels compared with a deeper reference search (--ref-depth) on the same positions:
best-move agreement, value-target error (tanh(cp/scale), as the engines learn it) and policy-
target total variation distance. Positions come from the run's last generation of games.

    python profile_teacher.py runs/scaled_inherit_g8_500 --depths 8 10 12 --ref-depth 18
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import bulletchess as bc
import numpy as np

from config import Config
from engine import Features, make_targets
from teacher import Teacher


def positions(run, n, rng):
    games = [json.loads(l) for l in open(os.path.join(run, "games.jsonl"))]
    last = max(g["generation"] for g in games)
    fens = []
    for g in (g for g in games if g["generation"] == last):
        b = bc.Board()
        for u in g["line"]:
            if not (b in bc.CHECKMATE or b in bc.DRAW):
                fens.append(b.fen())
            b.apply(bc.Move.from_uci(u))
    pick = rng.choice(len(fens), size=min(n, len(fens)), replace=False)
    return [fens[i] for i in pick]


def _analyse(args):
    """One worker: analyse its FENs at `depth`, return (analyses, seconds per call)."""
    path, depth, multipv, hash_mb, fens = args
    t = Teacher(path, depth, multipv, hash_mb)
    t.new_game()
    t.analyse(fens[0])                       # warm-up (process start, hash allocation)
    out = []
    t0 = time.perf_counter()
    for f in fens:
        t.new_game()                         # training labels positions from many games
        out.append(t.analyse(f))
    s = (time.perf_counter() - t0) / len(fens)
    t.close()
    return out, s


def run_depth(cfg, depth, fens, workers):
    chunks = [fens[i::workers] for i in range(workers)]
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(_analyse, [(cfg.stockfish_path, depth, cfg.sf_multipv, cfg.sf_hash_mb, c)
                                     for c in chunks]))
    out = [None] * len(fens)
    for w, (an, _) in enumerate(res):
        for j, a in enumerate(an):
            out[w + j * workers] = a
    return out, 1000 * float(np.mean([s for _, s in res]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--positions", type=int, default=400)
    ap.add_argument("--depths", type=int, nargs="+", default=[8, 10, 12])
    ap.add_argument("--ref-depth", type=int, default=18)
    ap.add_argument("--workers", type=int, default=5, help="parallel Stockfish processes (training load)")
    a = ap.parse_args()
    cfg = Config(**{k: v for k, v in json.load(open(os.path.join(a.run, "config.json"))).items()
                    if k in Config.__dataclass_fields__})
    fens = positions(a.run, a.positions, np.random.default_rng(0))
    print(f"{len(fens)} positions from {a.run}, MultiPV {cfg.sf_multipv}, hash {cfg.sf_hash_mb} MB\n")

    single = {}
    for d in a.depths:
        _, single[d] = run_depth(cfg, d, fens[:100], 1)
    labels, loaded = {}, {}
    for d in a.depths + [a.ref_depth]:
        labels[d], loaded[d] = run_depth(cfg, d, fens, a.workers)

    feats = [Features(bc.Board.from_fen(f)) for f in fens]
    tg = {d: [make_targets(f, an, cfg) for f, an in zip(feats, labels[d])] for d in labels}
    ref = tg[a.ref_depth]
    out = {"positions": len(fens), "ref_depth": a.ref_depth, "workers": a.workers, "depths": {}}
    print(f'{"depth":>5} {"ms/call 1 proc":>15} {"ms/call loaded":>15} {"x depth 8":>10} '
          f'{"best = ref":>11} {"ref best in top5":>17} {"value err":>10} {"policy TV":>10}')
    base = loaded.get(8, loaded[a.depths[0]])
    for d in a.depths + [a.ref_depth]:
        best = np.mean([x["moves"][0][0] == y["moves"][0][0] for x, y in zip(labels[d], labels[a.ref_depth])
                        if x["moves"] and y["moves"]])
        top5 = np.mean([y["moves"][0][0] in {m for m, _ in x["moves"]}
                        for x, y in zip(labels[d], labels[a.ref_depth]) if x["moves"] and y["moves"]])
        verr = np.mean([abs(v - rv) for (_, v), (_, rv) in zip(tg[d], ref)])
        ptv = np.mean([0.5 * np.abs(p - rp).sum() for (p, _), (rp, _) in zip(tg[d], ref)])
        out["depths"][d] = {"ms_single": single.get(d), "ms_loaded": loaded[d], "best_agree": float(best),
                            "ref_best_in_top": float(top5), "value_mae": float(verr), "policy_tv": float(ptv)}
        s1 = f"{single[d]:15.1f}" if d in single else f'{"-":>15}'
        print(f"{d:>5} {s1} {loaded[d]:15.1f} {loaded[d] / base:9.1f}x {best:11.3f} {top5:17.3f} "
              f"{verr:10.4f} {ptv:10.3f}")
    print(f"\nreference = depth {a.ref_depth} (its own row is the self-comparison).")
    json.dump(out, open(os.path.join(a.run, "profile_teacher.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
