"""Why do the engines make mistakes? Plays games between the GUI's best engines, finds their
mistakes and blunders with Stockfish, and tests each one with counterfactual searches.

    python diagnose_blunders.py --games-per-pair 3 --plies 6 --out runs/blunder_diag

For every engine move (book moves excluded) Stockfish (--sf-depth, default 14) scores the position
before and after it; the drop in the mover's win chance (lichess formula, as in the GUI) marks
mistakes (>10%) and blunders (>20%). For each of those, from the same position:
  policy rank  where Stockfish's best move sits in the engine's own move ordering (the search only
               looks at the top `top_k_root` = 10 moves at the root, `top_k_reply` = 12 below)
  root_all     same depth, every root move searched        -> was the right move pruned at the root?
  reply30      same depth, 30 moves searched below the root -> was the refutation pruned deeper?
  deep8        8 ply, normal widths                         -> was it beyond the search horizon?
A counterfactual "fixes" the mistake if its move loses at most 5% win chance.
Mistakes no counterfactual fixes point at the evaluation (value head) itself.

Games are also written to games/ in play_gui.py's format, so they can be reviewed in the GUI.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime

import bulletchess as bc

ROOT = os.path.dirname(os.path.abspath(__file__))
_W = {}


def winp(cp):
    """White-independent: win chance (0-100) for the side whose score cp is."""
    return 50 + 50 * (2 / (1 + math.exp(-0.00368208 * cp)) - 1)


def _init(sf_depth):
    from config import Config
    from teacher import Teacher
    _W["sf"] = Teacher(Config().stockfish_path, sf_depth, 1, 64)


def sf_eval(fen):
    """(cp for the side to move, best uci) ; terminal positions handled."""
    from play_gui import status_of
    from teacher import MATE_CP
    b = bc.Board.from_fen(fen)
    kind = status_of(b)[0]
    if kind == "checkmate":
        return -MATE_CP, None
    if kind == "draw":
        return 0, None
    r = _W["sf"].analyse(fen)
    return int(r["score"]), (r["moves"][0][0] if r["moves"] else None)


def drop_of(fen_before, cp_before, move_uci):
    """Mover's win-chance loss of move_uci from fen_before (cp_before = best, mover's view)."""
    b = bc.Board.from_fen(fen_before)
    b.apply({m.uci(): m for m in b.legal_moves()}[move_uci])
    cp_after, _ = sf_eval(b.fen())
    return max(0.0, winp(cp_before) - winp(-cp_after)), -cp_after


def policy_rank(eng, board, uci):
    from engine import Features
    f = Features(board)
    _, pf, pt = eng._batch([(f.idx, f.mask)])
    logits = eng._move_logits(pf[0], pt[0], f.fr, f.to, f.under)
    order = sorted(range(len(f.moves)), key=lambda i: -logits[i])
    ranks = {f.moves[i].uci(): r + 1 for r, i in enumerate(order)}
    return ranks.get(uci), len(f.moves)


def play_one(task):
    from play_gui import build_engine, status_of, BOOK
    from engine import Features
    wid, bid, opening, plies, max_plies, seed = (task[k] for k in
                                                 ("white", "black", "opening", "plies", "max_plies", "seed"))
    engs = {"white": build_engine(wid, "white", plies), "black": build_engine(bid, "black", plies)}
    line = dict(BOOK)[opening]
    b = bc.Board()
    moves = []
    for u in line:
        m = {x.uci(): x for x in b.legal_moves()}[u]
        moves.append({"uci": u, "san": m.san(b), "by": "book", "think": 0.0, "fen_before": b.fen()})
        b.apply(m)
    while status_of(b)[0] == "playing" and len(moves) < max_plies:
        side = "white" if b.turn == bc.WHITE else "black"
        fen = b.fen()
        t = time.perf_counter()
        m = engs[side].choose_move(b.copy(), Features(b))
        think = time.perf_counter() - t
        moves.append({"uci": m.uci(), "san": m.san(b), "by": "engine", "think": round(think, 3),
                      "fen_before": fen, "side": side})
        b.apply(m)
    kind, text, result = status_of(b)
    if kind == "playing":
        text, result = f"Stopped at {max_plies} plies", "*"

    # Stockfish evaluation of every position (side to move's view) -> mistakes
    fens = [mv["fen_before"] for mv in moves] + [b.fen()]
    evs = [sf_eval(f) for f in fens]
    mistakes = []
    for i, mv in enumerate(moves):
        if mv["by"] != "engine":
            continue
        cp_b, best = evs[i]
        cp_a = -evs[i + 1][0]                               # after the move, mover's view
        drop = max(0.0, winp(cp_b) - winp(cp_a))
        mv["drop"] = drop
        if drop <= 10 or best is None or best == mv["uci"]:
            continue
        board = bc.Board.from_fen(mv["fen_before"])
        side = mv["side"]
        eid = wid if side == "white" else bid
        rank, nmoves = policy_rank(engs[side], board, best)
        played_rank, _ = policy_rank(engs[side], board, mv["uci"])
        bsan = {x.uci(): x for x in board.legal_moves()}[best].san(board)
        rec = {"game": task["gid"], "ply": i + 1, "side": side, "engine": eid, "fen": mv["fen_before"],
               "played": mv["san"], "best": bsan, "drop": round(drop, 1),
               "kind": "blunder" if drop > 20 else "mistake",
               "cp_before": cp_b, "cp_after": cp_a, "best_rank": rank, "played_rank": played_rank,
               "n_moves": nmoves, "best_tactical": ("x" in bsan) or ("+" in bsan) or ("#" in bsan),
               "pieces": sum(1 for c in mv["fen_before"].split()[0] if c.isalpha() and c not in "pPkK"),
               "fixes": {}}
        for name, over in (("root_all", {"top_k_root": 256}), ("reply30", {"top_k_reply": 30}),
                           ("deep8", {"search_plies": 8})):
            e = build_engine(eid, side, over.get("search_plies", plies))
            for k, v in over.items():
                setattr(e.cfg, k, v)
            t = time.perf_counter()
            m2 = e.choose_move(board.copy(), Features(board))
            d2, _ = drop_of(mv["fen_before"], cp_b, m2.uci()) if m2.uci() != mv["uci"] else (drop, None)
            rec["fixes"][name] = {"move": m2.uci(), "drop": round(d2, 1), "fixed": d2 <= 5,
                                  "s": round(time.perf_counter() - t, 2)}
        mistakes.append(rec)

    # the game, in play_gui.py's saved-game format (evals from White's point of view)
    from teacher import MATE_CP
    ev_out = []
    for f, (cp, best) in zip(fens, evs):
        white = f.split()[1] == "w"
        cpw = cp if white else -cp
        mate = None
        if abs(cp) > MATE_CP - 1000:
            n = MATE_CP - abs(cp)
            mate = (n if cp > 0 else -n) * (1 if white else -1)
        bb = bc.Board.from_fen(f)
        lg = {x.uci(): x for x in bb.legal_moves()}
        ev_out.append({"cp": cpw, "mate": mate, "best": best,
                       "best_san": lg[best].san(bb) if best in lg else None})
    game = {"white": task["wname"], "black": task["bname"], "result": result, "reason": text,
            "opening": opening, "plies": len(moves), "start_fen": bc.Board().fen(),
            "players": {"white": {"kind": "engine", "eid": wid, "plies": plies},
                        "black": {"kind": "engine", "eid": bid, "plies": plies}},
            "ratings": {"white": None, "black": None},
            "moves": [m["uci"] for m in moves], "by": [m["by"] for m in moves],
            "thinks": [m["think"] for m in moves], "evals": ev_out}
    n_engine = sum(1 for m in moves if m["by"] == "engine")
    inacc = sum(1 for m in moves if m["by"] == "engine" and 5 < m.get("drop", 0) <= 10)
    return {"task": task, "game": game, "mistakes": mistakes, "n_engine_moves": n_engine,
            "n_inaccuracies": inacc,
            "per_side_moves": {s: sum(1 for m in moves if m.get("side") == s) for s in ("white", "black")}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engines", nargs="+", default=["offline", "isl400", "rt300", "rt350"])
    ap.add_argument("--games-per-pair", type=int, default=3)
    ap.add_argument("--plies", type=int, default=6)
    ap.add_argument("--max-plies", type=int, default=200)
    ap.add_argument("--sf-depth", type=int, default=14)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/blunder_diag")
    ap.add_argument("--no-save-games", action="store_true")
    a = ap.parse_args()
    from play_gui import ENGINES, BOOK
    rng = random.Random(a.seed)
    names = [n for n, _ in BOOK]
    tasks, gid = [], 0
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    for w, b in itertools.product(a.engines, repeat=2):
        for op in rng.sample(names, a.games_per_pair):
            tasks.append({"white": w, "black": b, "opening": op, "plies": a.plies, "max_plies": a.max_plies,
                          "seed": a.seed, "gid": f"{stamp}-{gid:03d}",
                          "wname": f'{ENGINES[w]["name"]} ({a.plies} ply)', "bname": f'{ENGINES[b]["name"]} ({a.plies} ply)'})
            gid += 1
    os.makedirs(a.out, exist_ok=True)
    print(f"{len(tasks)} games at {a.plies} ply, Stockfish depth {a.sf_depth}, {a.workers} workers", flush=True)
    results, t0 = [], time.time()
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(a.sf_depth,)) as ex:
        futs = [ex.submit(play_one, t) for t in tasks]
        for k, f in enumerate(as_completed(futs), 1):
            r = f.result()
            results.append(r)
            print(f"  {k}/{len(tasks)} {r['task']['wname']} - {r['task']['bname']}: {r['game']['result']} "
                  f"({r['game']['plies']} plies, {len(r['mistakes'])} mistakes) {time.time() - t0:.0f}s", flush=True)

    mistakes = [m for r in results for m in r["mistakes"]]
    with open(os.path.join(a.out, "mistakes.jsonl"), "w") as fh:
        for m in mistakes:
            fh.write(json.dumps(m) + "\n")
    if not a.no_save_games:
        gd = os.path.join(ROOT, "games")
        os.makedirs(gd, exist_ok=True)
        for r in results:
            g = r["game"]
            name = f'{r["task"]["gid"]}_diag_{r["task"]["white"]}_vs_{r["task"]["black"]}'
            json.dump({"id": name, "date": datetime.now().strftime("%Y.%m.%d"), **g},
                      open(os.path.join(gd, name + ".json"), "w"))

    # ---- summary
    n_moves = sum(r["n_engine_moves"] for r in results)
    k_root, k_reply = 10, 12
    def pct(x, n):
        return f"{100 * x / n:.0f}%" if n else "-"
    lines = [f"games {len(results)}, engine moves {n_moves}, inaccuracies {sum(r['n_inaccuracies'] for r in results)}, "
             f"mistakes {sum(m['kind'] == 'mistake' for m in mistakes)}, blunders {sum(m['kind'] == 'blunder' for m in mistakes)} "
             f"({pct(len(mistakes), n_moves)} of moves are mistakes or blunders)"]
    for kind in ("all", "blunder", "mistake"):
        sub = [m for m in mistakes if kind == "all" or m["kind"] == kind]
        n = len(sub)
        if not n:
            continue
        out_root = sum(1 for m in sub if m["best_rank"] and m["best_rank"] > k_root)
        fx = {k: sum(m["fixes"][k]["fixed"] for m in sub) for k in ("root_all", "reply30", "deep8")}
        none = sum(1 for m in sub if not any(v["fixed"] for v in m["fixes"].values()))
        lines += [f"\n[{kind}] n={n}",
                  f"  Stockfish's move outside the root search (policy rank > {k_root}): {pct(out_root, n)}"
                  f"  (median rank {sorted(m['best_rank'] or 99 for m in sub)[n // 2]})",
                  f"  best move is a capture/check: {pct(sum(m['best_tactical'] for m in sub), n)}",
                  f"  fixed by: all root moves {pct(fx['root_all'], n)}, 30 replies {pct(fx['reply30'], n)}, "
                  f"8 ply {pct(fx['deep8'], n)}; by none {pct(none, n)}"]
        for lo, hi, lab in ((9, 99, "opening/middlegame (>8 pieces)"), (4, 8, "late middlegame (4-8)"), (0, 3, "endgame (<=3)")):
            s2 = [m for m in sub if lo <= m["pieces"] <= hi]
            if s2:
                lines.append(f"  {lab}: {len(s2)} ({pct(len(s2), n)})")
    eng_lines = ["\nper engine (mistakes+blunders per 100 moves):"]
    for e in a.engines:
        for s in ("white", "black"):
            mv = sum(r["per_side_moves"][s] for r in results if r["task"][s] == e)
            mk = sum(1 for m in mistakes if m["engine"] == e and m["side"] == s)
            eng_lines.append(f"  {e:8s} {s}: {mk}/{mv} = {100 * mk / mv:.1f}" if mv else f"  {e} {s}: -")
    text = "\n".join(lines + eng_lines)
    print("\n" + text)
    json.dump({"args": vars(a), "summary": text, "n_moves": n_moves, "n_games": len(results)},
              open(os.path.join(a.out, "report.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
