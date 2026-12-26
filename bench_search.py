"""Check and time the alpha-beta search against the batched full-tree search.

For every position both searches pick a move with the same network; alpha-beta searches the
same policy-pruned tree, so the moves should agree (barring exact float ties and repetition
draws seen through the transposition table). Positions come from the engine's own games.

    python bench_search.py runs/lamarckian_500_mut02/best --plies 2 3 4
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import bulletchess as bc

from config import Config
from engine import Engine, Features


def positions(eng, n_games, seed):
    """FENs (with move history replayed) from self-play: 8 sampled plies, then 2-ply search."""
    rng_state = np.random.default_rng(seed)
    eng._rng = rng_state
    out = []
    for _ in range(n_games):
        b = bc.Board()
        ucis = []
        for ply in range(90):
            if b in bc.CHECKMATE or b in bc.DRAW:
                break
            f = Features(b)
            m = eng.sample_move(b, f, 1.0) if ply < 8 else eng._choose_batched2(b, f)
            if ply >= 6 and ply % 3 == 0:
                out.append(list(ucis))
            ucis.append(m.uci())
            b.apply(m)
    return out


def board_of(ucis):
    b = bc.Board()
    for u in ucis:
        b.apply(bc.Move.from_uci(u))
    return b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("engines_dir")
    ap.add_argument("--engine", default="white_rank0_birth")
    ap.add_argument("--plies", type=int, nargs="+", default=[2, 3, 4])
    ap.add_argument("--games", type=int, default=12)
    ap.add_argument("--no-reference", action="store_true", help="time alpha-beta only")
    ap.add_argument("--top-k", type=int, help="override the moves searched per node")
    a = ap.parse_args()

    meta = json.load(open(os.path.join(a.engines_dir, "meta.json")))
    cfg = Config(**{k: v for k, v in meta["config"].items() if k in Config.__dataclass_fields__})
    if a.top_k:
        cfg.top_k_root = cfg.top_k_reply = a.top_k
    P = dict(np.load(os.path.join(a.engines_dir, a.engine + ".npz")))
    print(f"engine {a.engine}: acc {cfg.acc_size}, trunk layers {cfg.trunk_layers}, "
          f"policy {cfg.policy_head}, qsearch {cfg.qsearch_depth}, top-k {cfg.top_k_root}/{cfg.top_k_reply}")

    cfg.search_plies, cfg.search_algo = 2, "batched"
    ref = Engine(P, 0.0, cfg, learns=False)
    ref._choose_batched2 = ref.choose_move
    games = positions(ref, a.games, 0)
    print(f"{len(games)} positions\n")
    print(f'{"plies":>5} {"batched ms":>11} {"alphabeta ms":>13} {"speed-up":>9} {"agree":>7} '
          f'{"ab warm ms":>11} {"nodes":>6} {"qnodes":>7} {"evals":>6}')
    for plies in a.plies:
        cfg.search_plies = plies
        t_ref, ref_moves = None, None
        if not a.no_reference:
            cfg.search_algo = "batched"
            eng = Engine(P, 0.0, cfg, learns=False)
            ref_moves = []
            t = time.perf_counter()
            for g in games:
                b = board_of(g)
                ref_moves.append(eng.choose_move(b, Features(b)))
            t_ref = (time.perf_counter() - t) / len(games)

        cfg.search_algo = "alphabeta"
        # warm: one searcher across positions (caches kept, as in a no-learning game);
        # cold: caches cleared before every move (as after a learning step)
        res = {}
        for mode in ("warm", "cold"):
            eng = Engine(P, 0.0, cfg, learns=False)
            moves = []
            t = time.perf_counter()
            for g in games:
                b = board_of(g)
                if mode == "cold":
                    eng._ab_stale = True
                moves.append(eng.choose_move(b, Features(b)))
            res[mode] = ((time.perf_counter() - t) / len(games), moves, dict(eng._ab.stats))
        t_ab, moves, _ = res["cold"]
        st = res["cold"][2]
        n = len(games)
        agree = f'{np.mean([x == y for x, y in zip(moves, ref_moves)]):.3f}' if ref_moves else "-"
        print(f'{plies:>5} {1000 * t_ref if t_ref else float("nan"):>11.2f} {1000 * t_ab:>13.2f} '
              f'{(t_ref / t_ab) if t_ref else float("nan"):>8.1f}x {agree:>7} {1000 * res["warm"][0]:>11.2f} '
              f'{st["nodes"] / n:>6.0f} {st["qnodes"] / n:>7.0f} {st["evals"] / n:>6.0f}')
        if ref_moves:
            for i, (x, y) in enumerate(zip(moves, ref_moves)):
                if x != y:
                    print(f"      differs at position {i}: alphabeta {x.uci()} vs batched {y.uci()}")
    print("\nalphabeta ms: caches cleared before every move, as after each learning step in training."
          "\nab warm ms: caches kept across positions, as in no-learning (benchmark/Elo) games."
          "\nnodes/qnodes/evals: per move, cold.")


if __name__ == "__main__":
    main()
