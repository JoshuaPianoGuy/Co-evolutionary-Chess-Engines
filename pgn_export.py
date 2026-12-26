"""Export a run's logged games (games.jsonl) as PGN, for looking at how play evolves.

Every game the population played is in games.jsonl (moves, result, termination, ACPL, and the
white / black population slots wi / bi). If the run also wrote pedigree.jsonl (runs from
2026-12-15 on), players are named by individual id (W123 / B456) with their parents in the tags,
so one engine's games can be followed and its family traced; otherwise by slot (Wslot5).

    python pgn_export.py runs/fresh_seed_100                          # all games -> <run>/games.pgn
    python pgn_export.py runs/fresh_seed_100 --every 10 --per-gen 8   # a sample: 8 games every 10 gens
    python pgn_export.py runs/fresh_seed_100 --gens 0 50 99 --out early_mid_late.pgn
"""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict

import bulletchess as bc
import numpy as np


def result_tag(r):
    return {1.0: "1-0", 0.0: "0-1", 0.5: "1/2-1/2"}.get(r, "*")


def san(move, board, uci):
    """Standard SAN: bulletchess writes promotions as a8Q; PGN wants a8=Q (check marks kept)."""
    s = move.san(board)
    if len(uci) == 5 and "=" not in s:
        i = len(s.rstrip("+#")) - 1          # the promotion piece letter
        s = s[:i] + "=" + s[i:]
    return s


def movetext(line, result):
    b, out = bc.Board(), []
    for i, u in enumerate(line):
        m = bc.Move.from_uci(u)
        if i % 2 == 0:
            out.append(f"{i // 2 + 1}.")
        out.append(san(m, b, u))
        b.apply(m)
    out.append(result)
    # wrap at ~80 columns, as PGN readers expect
    lines, cur = [], ""
    for tok in out:
        if len(cur) + len(tok) + 1 > 79:
            lines.append(cur)
            cur = tok
        else:
            cur = f"{cur} {tok}" if cur else tok
    return "\n".join(lines + [cur])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--out", help="default <run>/games.pgn")
    ap.add_argument("--gens", type=int, nargs="*", help="only these generations")
    ap.add_argument("--every", type=int, default=1, help="only every Nth generation")
    ap.add_argument("--per-gen", type=int, help="at most N games per generation (random sample)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    ped = {}
    pp = os.path.join(a.run, "pedigree.jsonl")
    if os.path.exists(pp):
        for l in open(pp):
            r = json.loads(l)
            ped[r["generation"]] = r
    by_gen = defaultdict(list)
    for l in open(os.path.join(a.run, "games.jsonl")):
        g = json.loads(l)
        by_gen[g["generation"]].append(g)
    gens = sorted(by_gen)
    first = gens[0]
    gens = [x for x in gens if (a.gens is None or x in a.gens) and (x - first) % a.every == 0]
    rng = np.random.default_rng(a.seed)
    run_name = os.path.basename(os.path.normpath(a.run))
    out = a.out or os.path.join(a.run, "games.pgn")
    n = 0
    with open(out, "w") as f:
        for gen in gens:
            games = by_gen[gen]
            if a.per_gen and len(games) > a.per_gen:
                games = [games[i] for i in sorted(rng.choice(len(games), a.per_gen, replace=False))]
            for k, g in enumerate(games):
                res = result_tag(g["result"])
                tags = {"Event": f"{run_name} generation {gen}", "Site": "co-evolution",
                        "Round": f"{gen}.{k + 1}"}
                p = ped.get(gen)
                for side, key, letter in (("white", "wi", "W"), ("black", "bi", "B")):
                    slot = g.get(key)
                    if p and slot is not None:
                        ind = p[side][slot]
                        tags[side.capitalize()] = f"{letter}{ind['id']}"
                        tags[f"{side.capitalize()}Parents"] = " ".join(f"{letter}{x}" for x in ind["parents"]) or "-"
                        tags[f"{side.capitalize()}Fitness"] = f"{ind['fitness']:.3f}"
                    else:
                        tags[side.capitalize()] = f"{letter}slot{slot}" if slot is not None else "?"
                tags["Result"] = res
                tags["Termination"] = g.get("reason", "")
                tags["PlyCount"] = str(len(g["line"]))
                for side in ("white", "black"):
                    if g.get(f"acpl_{side}") is not None:
                        tags[f"{side.capitalize()}ACPL"] = f"{g[f'acpl_{side}']:.0f}"
                f.write("".join(f'[{t} "{v}"]\n' for t, v in tags.items()))
                f.write("\n" + movetext(g["line"], res) + "\n\n")
                n += 1
    print(f"wrote {n:,} games from {len(gens)} generations to {out}")


if __name__ == "__main__":
    main()
