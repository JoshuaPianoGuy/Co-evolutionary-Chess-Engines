"""Playstyle statistics from a run's games (games.jsonl), per colour, over generation bins.

The first opening_sample_plies plies of every game are random (sampled openings) and are
skipped; everything after them is the engines' own play. Per mover:
  capture%, check%       share of its moves that capture / give check
  castle%, castle ply    share of games in which it castled (after the random opening) and when
  O-O-O%                 share of its castlings that are queenside
  P N B R Q K            share of its moves made with each piece
  Q early%               share of games with a queen move in its first 10 own moves
  promo / game           promotions per game
Per game: length (plies) and how games end. With pedigree.jsonl and islands, --by-island splits
the rows by the mover's island.

    python game_style.py runs/fresh_seed_100 --bin 10
    python game_style.py runs/islands_100 --bin 20 --by-island
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict

import bulletchess as bc
import numpy as np

from pgn_export import san as std_san

PIECES = "PNBRQK"


def game_features(line, skip):
    """Per-colour move statistics for one game (moves after the first `skip` plies)."""
    b = bc.Board()
    st = {c: Counter() for c in ("white", "black")}
    for i, u in enumerate(line):
        m = bc.Move.from_uci(u)
        san = std_san(m, b, u)
        b.apply(m)
        if i < skip:
            continue
        c = "white" if i % 2 == 0 else "black"
        s = st[c]
        s["moves"] += 1
        own = (i - skip) // 2          # this colour's own move number after the opening
        if san.startswith("O-O"):
            s["K"] += 1
            if not s["castled"]:
                s["castled"] = 1
                s["castle_ply"] = i + 1
                s["long"] = int(san.startswith("O-O-O"))
            continue
        piece = san[0] if san[0] in "NBRQK" else "P"
        s[piece] += 1
        s["capture"] += "x" in san
        s["check"] += san.endswith(("+", "#"))
        s["promo"] += "=" in san
        if piece == "Q" and own < 10:
            s["q_early"] = 1
    return st


def summarise(games, skip):
    rows = {}
    for c in ("white", "black"):
        agg, n_games, castle_plies, longs = Counter(), 0, [], 0
        for g in games:
            s = g["feat"][c]
            if not s["moves"]:
                continue
            n_games += 1
            agg.update({k: v for k, v in s.items() if k not in ("castle_ply", "long")})
            if s["castled"]:
                castle_plies.append(s["castle_ply"])
                longs += s["long"]
        mv = max(1, agg["moves"])
        rows[c] = {"games": n_games,
                   "capture%": 100 * agg["capture"] / mv, "check%": 100 * agg["check"] / mv,
                   "castle%": 100 * agg["castled"] / max(1, n_games),
                   "castle_ply": float(np.median(castle_plies)) if castle_plies else None,
                   "O-O-O%": 100 * longs / max(1, len(castle_plies)),
                   **{p: 100 * agg[p] / mv for p in PIECES},
                   "Q_early%": 100 * agg["q_early"] / max(1, n_games),
                   "promo_per_game": agg["promo"] / max(1, n_games)}
    lengths = [len(g["line"]) for g in games]
    ends = Counter(g.get("reason", "?") for g in games)
    res = Counter(g["result"] for g in games)
    return {"games": len(games), "plies": float(np.mean(lengths)) if lengths else 0,
            "ends": {k: v / max(1, len(games)) for k, v in ends.items()},
            "white_score": float(np.mean([g["result"] for g in games])) if games else None,
            "draw%": 100 * res.get(0.5, 0) / max(1, len(games)), **rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--bin", type=int, default=10, help="generations per row")
    ap.add_argument("--by-island", action="store_true", help="split by the mover's island (pedigree.jsonl)")
    ap.add_argument("--skip", type=int, help="random opening plies to skip (default: the run's opening_sample_plies)")
    ap.add_argument("--out", help="default <run>/game_style.json")
    a = ap.parse_args()
    cfg = json.load(open(os.path.join(a.run, "config.json")))
    skip = a.skip if a.skip is not None else int(cfg.get("opening_sample_plies", 0))
    ped = {}
    if a.by_island:
        for l in open(os.path.join(a.run, "pedigree.jsonl")):
            r = json.loads(l)
            ped[r["generation"]] = r
    groups = defaultdict(list)
    for l in open(os.path.join(a.run, "games.jsonl")):
        g = json.loads(l)
        g["feat"] = game_features(g["line"], skip)
        b0 = g["generation"] // a.bin * a.bin
        if a.by_island:
            p = ped.get(g["generation"])
            if p is None:
                continue
            # a game belongs to both movers' islands: count each colour under its own island
            groups[(b0, "W", p["white"][g["wi"]]["island"])].append(g)
            groups[(b0, "B", p["black"][g["bi"]]["island"])].append(g)
        else:
            groups[(b0, None, None)].append(g)
    out = []
    print(f"random opening plies skipped: {skip}")
    hdr = (f"{'gens':>9} {'isl':>5} {'plies':>5} {'draw%':>5} | {'col':>3} {'capt%':>5} {'chk%':>5} {'cast%':>5} "
           f"{'c.ply':>5} {'OOO%':>4} " + " ".join(f"{p:>4}" for p in PIECES) + f" {'Qearly%':>7} {'promo':>5}")
    print(hdr)
    for key in sorted(groups, key=lambda k: (k[0], str(k[1]), -1 if k[2] is None else k[2])):
        b0, col, isl = key
        s = summarise(groups[key], skip)
        s.update({"gen_from": b0, "gen_to": b0 + a.bin - 1, "colour": col, "island": isl})
        out.append(s)
        for c in (("white", "black") if col is None else ({"W": "white", "B": "black"}[col],)):
            r = s[c]
            cp = "-" if r["castle_ply"] is None else f"{r['castle_ply']:.0f}"
            print(f"{b0:>4}-{b0 + a.bin - 1:<4} {'' if isl is None else isl:>5} {s['plies']:>5.0f} {s['draw%']:>5.1f} | "
                  f"{c[0].upper():>3} {r['capture%']:>5.1f} {r['check%']:>5.1f} {r['castle%']:>5.0f} {cp:>5} "
                  f"{r['O-O-O%']:>4.0f} " + " ".join(f"{r[p]:>4.0f}" for p in PIECES)
                  + f" {r['Q_early%']:>7.0f} {r['promo_per_game']:>5.2f}")
    path = a.out or os.path.join(a.run, "game_style.json")
    json.dump(out, open(path, "w"), indent=1)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
