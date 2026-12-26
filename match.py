"""Direct round-robin between runs' best engines: far tighter Elo differences than the ladder.

Every white engine of every run plays every black engine of every run, from the same set of
opening lines (the first --opening-plies moves of games from --openings-from, so no engine's
own policy picks the opening). Engines are side-specialised, so white engines are compared
through their results against the common black opponents and vice versa. One Bradley-Terry
fit; confidence intervals come from a bootstrap over openings (games from one opening are
correlated). Stockfish only adjudicates at the ply cap (and gives ACPL), at --sf-depth.

    python match.py runs/scaled_sf12_450/best runs/scaled_inherit_400/best --names sf12 sinh400
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

import bulletchess as bc
import numpy as np

from config import Config
from estimate_elo import fit_bt

_W = {}
ENGINES = ("birth", "learned")


class Opening:
    """Plays its side's moves of a fixed opening line, then hands over to the engine."""

    def __init__(self, inner, line, side):
        self.inner = inner
        self.moves = [bc.Move.from_uci(u) for u in line[(0 if side == "white" else 1)::2]]
        self.i = 0

    def choose_move(self, board, feats):
        if self.i < len(self.moves):
            self.i += 1
            return self.moves[self.i - 1]
        return self.inner.choose_move(board, feats)

    def learn(self, *a, **k):
        pass


def load_cfg(d, plies, algo):
    meta = json.load(open(os.path.join(d, "meta.json")))
    cfg = Config(**{k: v for k, v in meta["config"].items() if k in Config.__dataclass_fields__})
    cfg.lr_bounds = tuple(cfg.lr_bounds)
    if plies is not None:              # else each engine directory keeps its own (meta config)
        cfg.search_plies = plies
    cfg.search_algo = algo
    return cfg


def _init(cfgs, sf_depth):
    from teacher import Teacher
    _W["cfgs"] = {d: Config(**c) for d, c in cfgs.items()}
    base = next(iter(_W["cfgs"].values()))
    _W["cfg"] = base
    _W["teacher"] = Teacher(base.stockfish_path, sf_depth, base.sf_multipv, base.sf_hash_mb)


def _play(t):
    from engine import Engine
    from game import play_game
    def player(spec, side):
        d, path = spec
        e = Engine(dict(np.load(path)), 0.0, _W["cfgs"][d], learns=False)
        return Opening(e, t["line"], side)
    r = play_game(player(t["wspec"], "white"), player(t["bspec"], "black"), _W["teacher"], _W["cfg"],
                  learning=False)
    return {"white": t["white"], "black": t["black"], "opening": t["opening"], "result": r["result"],
            "plies": r["plies"], "reason": r["reason"], "acpl_white": r["acpl_white"],
            "acpl_black": r["acpl_black"]}


def openings(src, n, plies, rng):
    lines = []
    for l in open(os.path.join(src, "games.jsonl")):
        line = json.loads(l)["line"]
        if len(line) > plies + 10:
            lines.append(tuple(line[:plies]))
    lines = sorted(set(lines))
    pick = rng.choice(len(lines), size=min(n, len(lines)), replace=False)
    return [list(lines[i]) for i in pick]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+", help="engine directories (runs/<run>/best)")
    ap.add_argument("--names", nargs="+", help="short name per directory")
    ap.add_argument("--openings", type=int, default=50)
    ap.add_argument("--opening-plies", type=int, default=8)
    ap.add_argument("--openings-from", default="runs/scaled_inherit_g8_500",
                    help="run whose games.jsonl supplies the opening lines")
    ap.add_argument("--search-plies", type=int,
                    help="override every engine's search depth (default: each directory's own)")
    ap.add_argument("--search-algo", default="alphabeta")
    ap.add_argument("--sf-depth", type=int, default=8, help="Stockfish depth for adjudication / ACPL")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--out", default="runs/match.json")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sequential", type=int, metavar="N",
                    help="play the openings N at a time and stop early once the first comparison "
                         "(names[0] - names[1], mean of 4) is clear: its interim 99%% bootstrap CI "
                         "excludes 0 (checked from the second batch on). The stricter interim level "
                         "offsets the repeated looks; the final report uses all games played")
    a = ap.parse_args()
    names = a.names or [os.path.basename(os.path.dirname(os.path.abspath(d))) for d in a.dirs]
    assert len(names) == len(a.dirs)
    rng = np.random.default_rng(a.seed)

    cfgs = {d: load_cfg(d, a.search_plies, a.search_algo).to_dict() for d in a.dirs}
    players = {"white": {}, "black": {}}
    for d, nm in zip(a.dirs, names):
        meta = json.load(open(os.path.join(d, "meta.json")))
        for e in meta["engines"]:
            if e["rank"] != 0:
                continue
            for w in ENGINES:
                players[e["side"]][f'{nm}:{e["side"]}_{w}'] = (d, os.path.join(d, f'{e["name"]}_{w}.npz'))
    ops = openings(a.openings_from, a.openings, a.opening_plies, rng)
    tasks = [{"white": wn, "wspec": ws, "black": bn, "bspec": bs, "line": line, "opening": i}
             for i, line in enumerate(ops)
             for wn, ws in players["white"].items() for bn, bs in players["black"].items()]
    print(f"{len(players['white'])} white x {len(players['black'])} black engines, {len(ops)} openings "
          f"({a.opening_plies} plies) -> {len(tasks)} games on {a.workers} workers", flush=True)
    allp = list(players["white"]) + list(players["black"])
    anchor = allp[0]

    def bootstrap(games, n):
        by_op = {}
        for g in games:
            by_op.setdefault(g["opening"], []).append(g)
        keys = list(by_op)
        return [fit_bt([g for k in rng.choice(keys, size=len(keys)) for g in by_op[k]], allp, anchor, 0.0)
                for _ in range(n)]

    def mean4(r, x, y):
        return np.mean([r[f"{x}:{s}_{w}"] - r[f"{y}:{s}_{w}"] for s in ("white", "black") for w in ENGINES])

    games = []
    step = a.sequential or len(ops)
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(cfgs, a.sf_depth)) as ex:
        for lo in range(0, len(ops), step):
            batch = [t for t in tasks if lo <= t["opening"] < lo + step]
            games += list(ex.map(_play, batch, chunksize=2))
            if a.sequential and lo > 0 and lo + step < len(ops) and len(names) > 1:
                est = fit_bt(games, allp, anchor, 0.0)
                bs = [mean4(r, names[0], names[1]) for r in bootstrap(games, 200)]
                lo99, hi99 = np.percentile(bs, [0.5, 99.5])
                print(f"after {lo + step} openings: {names[0]} - {names[1]} = "
                      f"{mean4(est, names[0], names[1]):+.0f}, 99% [{lo99:+.0f}, {hi99:+.0f}]", flush=True)
                if lo99 > 0 or hi99 < 0:
                    print("clear result: stopping early", flush=True)
                    break
    played = sorted({g["opening"] for g in games})
    ops = [ops[i] for i in played]
    est = fit_bt(games, allp, anchor, 0.0)
    boots = bootstrap(games, a.bootstrap)

    def diff(x, y):
        """Run x minus run y: per engine and the mean of the 4 (white/black x birth/learned)."""
        rows = {}
        pairs = [(f"{s}_{w}", f"{x}:{s}_{w}", f"{y}:{s}_{w}") for s in ("white", "black") for w in ENGINES]
        for lab, p, q in pairs + [("mean of 4", None, None)]:
            f = ((lambda r: np.mean([r[p_] - r[q_] for _, p_, q_ in pairs])) if p is None
                 else (lambda r, p=p, q=q: r[p] - r[q]))
            bs = [f(r) for r in boots]
            rows[lab] = {"diff": float(f(est)), "ci95": [float(np.percentile(bs, 2.5)),
                                                         float(np.percentile(bs, 97.5))]}
        return rows

    out = {"dirs": a.dirs, "names": names, "openings": ops, "sf_depth": a.sf_depth,
           "search_plies": a.search_plies, "ratings": {p: float(est[p]) for p in allp}, "diffs": {},
           "games": games}
    print(f"\n{'engine':<28} {'rating':>7} {'score':>6} {'acpl':>6} {'games':>6}")
    for p in allp:
        mine = [g for g in games if p in (g["white"], g["black"])]
        sc = np.mean([g["result"] if g["white"] == p else 1 - g["result"] for g in mine])
        ac = np.mean([g["acpl_white"] if g["white"] == p else g["acpl_black"] for g in mine])
        print(f"{p:<28} {est[p]:7.0f} {sc:6.2f} {ac:6.0f} {len(mine):6d}")
    for i, x in enumerate(names):
        for y in names[i + 1:]:
            d = diff(x, y)
            out["diffs"][f"{x} - {y}"] = d
            # head-to-head team score: x's engines against y's, both colours
            h2h = [g["result"] if g["white"].startswith(x + ":") else 1 - g["result"] for g in games
                   if {g["white"].split(":")[0], g["black"].split(":")[0]} == {x, y}]
            print(f"\n{x} - {y}   (direct games: {x} scores {np.mean(h2h):.3f} in {len(h2h)})")
            for lab, r in d.items():
                print(f"  {lab:<16} {r['diff']:+7.0f}  [{r['ci95'][0]:+.0f}, {r['ci95'][1]:+.0f}]")
    json.dump(out, open(a.out, "w"), indent=2)
    print(f"\nsaved {a.out}")


if __name__ == "__main__":
    main()
