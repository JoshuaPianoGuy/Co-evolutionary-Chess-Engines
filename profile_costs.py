"""Measure how per-move cost scales with Stockfish teacher depth and engine search depth.

    python profile_costs.py runs/scaled_open8_replay16_300 --positions 300

Positions are replayed from the run's logged games (last generation). Single process, so the
absolute ms are lower than under a 10-worker load; the ratios are what matter.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import bulletchess as bc
import numpy as np

from config import Config
from engine import Engine, Features, encode_position, WIN_SCORE
from teacher import Teacher


def positions(run, n, rng):
    games = [json.loads(l) for l in open(os.path.join(run, "games.jsonl"))]
    last = max(g["generation"] for g in games)
    games = [g for g in games if g["generation"] == last]
    fens = []
    for g in games:
        b = bc.Board()
        for u in g["line"]:
            fens.append(b.fen())
            b.apply(bc.Move.from_uci(u))
    pick = rng.choice(len(fens), size=min(n, len(fens)), replace=False)
    return [fens[i] for i in pick]


def search_nply(e: Engine, board, plies):
    """Policy-pruned negamax to `plies` (top-5 at every node), quiescence at leaves, one batched
    network call per tree level. plies=2 matches Engine.choose_move."""
    k = e.cfg.top_k_root
    # level 0: root
    frontier = [(board.copy(), [])]          # (board, path of move indices)
    tree = {(): None}
    for depth in range(plies):
        encs = [encode_position(b) for b, _ in frontier]
        _, pf, pt = e._batch(encs)
        nxt = []
        for j, (b, path) in enumerate(frontier):
            f = Features(b)
            if not f.moves:
                continue
            lg = e._move_logits(pf[j], pt[j], f.fr, f.to, f.under)
            for r in np.argsort(-lg)[:k]:
                c = b.copy(); c.apply(f.moves[r])
                if c in bc.CHECKMATE or c in bc.DRAW:
                    continue
                nxt.append((c, path + [int(r)]))
        frontier = nxt
    qencs, leaves = [], []
    for b, _ in frontier:
        leaves.append(e._qbuild(b, e.cfg.qsearch_depth, qencs) if e.cfg.qsearch_depth else None)
        if not e.cfg.qsearch_depth:
            qencs.append(encode_position(b))
    if qencs:
        v, _, _ = e._batch(qencs)
        if e.cfg.qsearch_depth:
            _ = [Engine._qvalue(n, v) for n in leaves]
    return len(frontier), len(qencs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--positions", type=int, default=300)
    ap.add_argument("--depths", default="6,8,10,12")
    ap.add_argument("--plies", default="2,3")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    cfg = Config(**{k: v for k, v in json.load(open(os.path.join(a.run, "config.json"))).items()
                    if k in Config.__dataclass_fields__})
    fens = positions(a.run, a.positions, rng)
    out = {"positions": len(fens), "teacher": {}, "search": {}}

    for d in map(int, a.depths.split(",")):
        t = Teacher(cfg.stockfish_path, d, cfg.sf_multipv, cfg.sf_hash_mb)
        t.new_game(); t.analyse(fens[0])
        t0 = time.perf_counter()
        for f in fens:
            t.analyse(f)
        ms = 1000 * (time.perf_counter() - t0) / len(fens)
        t.close()
        out["teacher"][d] = ms
        print(f"teacher depth {d:2d}: {ms:7.1f} ms/position")

    p = dict(np.load(os.path.join(a.run, "best", "white_rank0_birth.npz")))
    e = Engine(p, 0.0, cfg, learns=False)
    boards = [bc.Board.from_fen(f) for f in fens]
    for b in boards[:20]:                     # warm up MLX shapes
        e.choose_move(b, Features(b)); search_nply(e, b, 2)
    t0 = time.perf_counter()
    for b in boards:
        e.choose_move(b, Features(b))
    ms = 1000 * (time.perf_counter() - t0) / len(boards)
    out["search"]["choose_move"] = ms
    print(f"engine choose_move (2-ply, production): {ms:7.1f} ms/move")
    for n in map(int, a.plies.split(",")):
        t0 = time.perf_counter(); leaves = evals = 0
        for b in boards:
            l, q = search_nply(e, b, n); leaves += l; evals += q
        ms = 1000 * (time.perf_counter() - t0) / len(boards)
        out["search"][f"{n}ply"] = {"ms": ms, "leaves": leaves / len(boards), "evals": evals / len(boards)}
        print(f"engine {n}-ply prototype: {ms:7.1f} ms/move, {leaves/len(boards):.0f} leaves, "
              f"{evals/len(boards):.0f} leaf+qsearch evals")
    json.dump(out, open(os.path.join(a.run, "profile_costs.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
