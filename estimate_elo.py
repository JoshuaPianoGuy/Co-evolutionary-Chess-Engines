"""Estimate the saved engines' Elo on a CCRL-anchored scale.

Anchor: Stockfish Skill Level 0. Stockfish's UCI_Elo (calibrated to CCRL 40/4 at 120s+1s)
bottoms out at 1320, which maps internally to Skill Level 0; Skill 0 chooses its weakened
move at depth 1, so it plays (close to) that strength regardless of our node limit.

Our engines are far below that, so a calibration ladder extends the scale downward: rung p
plays a uniformly random legal move with probability p, otherwise Skill 0's move. Adjacent
(and next-adjacent) rungs play each other, the engines play every rung, and one joint
maximum-likelihood Bradley-Terry fit (draws = half points) places everything on the anchored
scale. Confidence intervals come from bootstrap resampling of games.

    python estimate_elo.py runs/baldwinian_100/best

Re-rating engines without replaying the calibration ladder (e.g. a 3-ply re-run of the same
networks): --no-rungs pools the calibration games from <engines_dir>/elo_estimate.json (and any
--pool files), so the ladder stays tied to the anchor. --no-play just refits pooled games.

    python estimate_elo.py runs/lamarckian_500_mut02/best --search-plies 3 --suffix _3ply --no-rungs
    python estimate_elo.py runs/lamarckian_500_mut02/best --no-play --suffix _pooled \
        --pool runs/lamarckian_500_mut02/best/elo_estimate.json runs/lamarckian_500_mut02/best/elo_estimate_3ply.json

Engines above the anchor: --upper adds stronger Stockfish rungs (skillN = Skill Level N, eloN =
UCI_LimitStrength at UCI_Elo N; node limits as in play_stockfish.py). They are NOT anchored: they
play the anchor and each other (adjacent and next-adjacent, like the lower ladder), so the one fit
places them, and eloN's fitted rating vs its nominal N is a check on the scale. --engine-rungs
limits which rungs the engines play (lower rungs they always beat carry no information).

    python estimate_elo.py runs/scaled_eqc_ctrl/best --upper skill3 skill6 skill10 elo1600 elo2000 \
        --engine-rungs mix0.30 mix0.15 mix0.00 skill3 skill6 skill10 elo1600 elo2000 --engine-games 40
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from config import Config

ANCHOR_NAME, ANCHOR_ELO = "mix0.00", 1320.0
RUNG_PS = [1.0, 0.95, 0.9, 0.8, 0.65, 0.5, 0.3, 0.15, 0.0]
RUNGS = [f"mix{p:.2f}" for p in RUNG_PS]

_W = {}


class MixPlayer:
    """Random legal move with probability p, else Stockfish Skill 0."""
    learns = False

    def __init__(self, p, sf, seed):
        self.p, self.sf = p, sf
        self.rng = np.random.default_rng(seed)

    def choose_move(self, board, feats):
        if self.p >= 1.0 or self.rng.random() < self.p:
            return feats.moves[int(self.rng.integers(len(feats.moves)))]
        return self.sf.choose_move(board)

    def learn(self, *a, **k):
        pass


def _init(cfg_dict):
    from teacher import Teacher, StockfishPlayer
    cfg = Config(**cfg_dict)
    _W["cfg"] = cfg
    _W["teacher"] = Teacher(cfg.stockfish_path, cfg.sf_depth, cfg.sf_multipv, cfg.sf_hash_mb)
    _W["sf0"] = StockfishPlayer(cfg.stockfish_path, skill=0, nodes=5000)


def upper_opts(name):
    """Stockfish options for an upper rung: skillN or eloN."""
    if name.startswith("skill"):
        n = int(name[5:])
        return {"skill": n, "nodes": 5000 if n == 0 else 20000 if n <= 3 else 50000 if n <= 6 else 100000}
    if name.startswith("elo"):
        return {"elo": int(name[3:]), "nodes": 200000}
    raise ValueError(f"unknown upper rung {name!r} (use skillN or eloN)")


def _player(spec, seed):
    from engine import Engine
    if spec.startswith("mix"):
        return MixPlayer(float(spec[3:]), _W["sf0"], seed)
    if spec.startswith(("skill", "elo")):
        from teacher import StockfishPlayer
        if spec not in _W:
            _W[spec] = StockfishPlayer(_W["cfg"].stockfish_path, **upper_opts(spec))
        return _W[spec]
    return Engine(dict(np.load(spec)), 0.0, _W["cfg"], learns=False)


def _play(task):
    from game import play_game
    w = _player(task["white_spec"], task["seed"])
    b = _player(task["black_spec"], task["seed"] + 1)
    r = play_game(w, b, _W["teacher"], _W["cfg"], learning=False)
    return {"white": task["white"], "black": task["black"], "result": r["result"],
            "plies": r["plies"], "reason": r["reason"]}


def fit_bt(games, players, anchor, anchor_elo, iters=20000, prior_sd=1500.0, tol=1e-4,
           return_info=False):
    """Joint ML Bradley-Terry ratings with one fixed anchor and a very weak prior.

    Iterates to convergence (max step < tol Elo). A player who won or lost every game, or a
    group cut off from the anchor, has no finite ML rating: the weak prior then dominates and
    the value only says "far above/below"; such players are listed in info["unidentified"].
    """
    idx = {p: i for i, p in enumerate(players)}
    wi = np.array([idx[g["white"]] for g in games])
    bi = np.array([idx[g["black"]] for g in games])
    s = np.array([g["result"] for g in games], float)
    k = np.log(10) / 400
    r = np.full(len(players), float(anchor_elo))
    a = idx[anchor]
    cnt = np.bincount(np.concatenate([wi, bi]), minlength=len(r))
    # exact diagonal of the Hessian is k^2 * sum e(1-e); with the prior term this is always > 0
    converged = False
    for it in range(iters):
        e = 1 / (1 + np.exp(-k * (r[wi] - r[bi])))
        g = np.zeros_like(r)
        np.add.at(g, wi, k * (s - e))
        np.add.at(g, bi, -k * (s - e))
        g -= (r - anchor_elo) / prior_sd**2
        h = np.zeros_like(r)
        np.add.at(h, wi, k * k * e * (1 - e))
        np.add.at(h, bi, k * k * e * (1 - e))
        h += 1 / prior_sd**2
        step = np.clip(g / np.maximum(h, k * k * (cnt + 1) / 16), -200, 200)
        step[a] = 0
        r += step
        if np.max(np.abs(step)) < tol:
            converged = True
            break
    est = dict(zip(players, r))
    if not return_info:
        return est
    # unidentified: perfect/zero score, or no path of decisive-and-drawn games to the anchor
    sc = {p: [] for p in players}
    adj = {p: set() for p in players}
    for gm in games:
        sc[gm["white"]].append(gm["result"]); sc[gm["black"]].append(1 - gm["result"])
        adj[gm["white"]].add(gm["black"]); adj[gm["black"]].add(gm["white"])
    seen, stack = {anchor}, [anchor]
    while stack:
        for q in adj[stack.pop()] - seen:
            seen.add(q); stack.append(q)
    bad = [p for p in players if p != anchor and
           (not sc[p] or p not in seen or min(sc[p]) == max(sc[p]) and sc[p][0] in (0.0, 1.0))]
    return est, {"converged": converged, "iterations": it + 1, "unidentified": bad}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("engines_dir")
    ap.add_argument("--rung-games", type=int, default=60, help="games per adjacent rung pair")
    ap.add_argument("--engine-games", type=int, default=20, help="games per engine per rung")
    ap.add_argument("--bootstrap", type=int, default=300)
    ap.add_argument("--no-rungs", action="store_true",
                    help="skip calibration games; pool them from <engines_dir>/elo_estimate.json "
                         "(and --pool files) instead")
    ap.add_argument("--pool", nargs="*", default=[],
                    help="extra elo_estimate*.json files whose games join the fit (not re-saved)")
    ap.add_argument("--no-auto-pool", action="store_true",
                    help="with --no-rungs: don't pool <engines_dir>/elo_estimate.json (e.g. its engine "
                         "names would clash with another run's in --pool)")
    ap.add_argument("--no-play", action="store_true", help="play nothing; just fit the pooled games")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--search-plies", type=int, help="override the engines' search depth")
    ap.add_argument("--search-algo", choices=("batched", "alphabeta"), help="override the search")
    ap.add_argument("--top-k", type=int, help="override the moves searched per node (root and replies)")
    ap.add_argument("--sf-depth", type=int,
                    help="Stockfish depth for in-game analysis (adjudication, ACPL); keep 8 to match "
                         "earlier fits when the engines were trained at another depth")
    ap.add_argument("--suffix", default="", help="appended to output file and engine names")
    ap.add_argument("--upper", nargs="*", default=[],
                    help="stronger rungs above the anchor, weakest first: skillN / eloN")
    ap.add_argument("--engine-rungs", nargs="*", help="rungs the engines play (default: all)")
    a = ap.parse_args()
    for u in a.upper:
        upper_opts(u)

    meta = json.load(open(os.path.join(a.engines_dir, "meta.json")))
    cfg = Config(**{k: v for k, v in meta["config"].items() if k in Config.__dataclass_fields__})
    if a.sf_depth:
        cfg.sf_depth = a.sf_depth
    cfg.lr_bounds = tuple(cfg.lr_bounds)
    if a.search_plies:
        cfg.search_plies = a.search_plies
    if a.search_algo:
        cfg.search_algo = a.search_algo
    if a.top_k:
        cfg.top_k_root = cfg.top_k_reply = a.top_k
    rng = np.random.default_rng(0)
    tasks = []

    def add(white, wspec, black, bspec, n):
        for _ in range(n):
            tasks.append({"white": white, "white_spec": wspec, "black": black, "black_spec": bspec,
                          "seed": int(rng.integers(1 << 30))})

    # calibration ladder: adjacent pairs, plus next-adjacent at half the games; both colours
    for gap, n in (() if a.no_rungs else ((1, a.rung_games), (2, a.rung_games // 2))):
        for i in range(len(RUNGS) - gap):
            x, y = RUNGS[i], RUNGS[i + gap]
            add(x, x, y, y, n // 2)
            add(y, y, x, x, n - n // 2)
    # upper rungs: chained up from the anchor the same way
    up = [ANCHOR_NAME] + a.upper
    for gap, n in (((1, a.rung_games), (2, a.rung_games // 2)) if a.upper and not a.no_rungs else ()):
        for i in range(len(up) - gap):
            x, y = up[i], up[i + gap]
            add(x, x, y, y, n // 2)
            add(y, y, x, x, n - n // 2)
    all_rungs = RUNGS + a.upper
    eng_rungs = a.engine_rungs or all_rungs
    if set(eng_rungs) - set(all_rungs):
        sys.exit(f"--engine-rungs not in the ladder: {sorted(set(eng_rungs) - set(all_rungs))}")

    engines = []
    for e in meta["engines"]:
        if e["rank"] != 0:
            continue
        for weights in ("birth", "learned"):
            path = os.path.join(a.engines_dir, f'{e["name"]}_{weights}.npz')
            if not os.path.exists(path):
                continue
            name = f'{e["side"]}_best_{weights}{a.suffix}'
            engines.append(name)
            for rung in eng_rungs:
                if e["side"] == "white":
                    add(name, path, rung, rung, a.engine_games)
                else:
                    add(rung, rung, name, path, a.engine_games)

    pool_files = list(a.pool)
    default_cal = os.path.join(a.engines_dir, "elo_estimate.json")
    if a.no_rungs and not a.no_play and not a.no_auto_pool and default_cal not in pool_files and os.path.exists(default_cal):
        pool_files.insert(0, default_cal)
    out = os.path.join(a.engines_dir, f"elo_estimate{a.suffix}.json")
    if os.path.abspath(out) in map(os.path.abspath, pool_files):
        sys.exit(f"refusing to overwrite pooled input {out}: pass a different --suffix")
    pooled = []
    for f in dict.fromkeys(pool_files):
        pooled += json.load(open(f))["games"]
        print(f"pooled {f}", flush=True)
    if (a.no_rungs or a.no_play) and not any(g["white"] in RUNGS and g["black"] in RUNGS for g in pooled):
        sys.exit("no calibration (rung vs rung) games to anchor the ladder: run without --no-rungs, "
                 "or pass an elo_estimate.json with --pool")

    if a.no_play:
        new_games = []
    else:
        print(f"{len(tasks)} games on {a.workers} workers ...", flush=True)
        with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(cfg.to_dict(),)) as ex:
            new_games = list(ex.map(_play, tasks, chunksize=4))
    games = pooled + new_games

    seen_players = dict.fromkeys(all_rungs + ([] if a.no_play else engines))
    for g in games:
        seen_players.update(dict.fromkeys((g["white"], g["black"])))
    players = list(seen_players)
    est, info = fit_bt(games, players, ANCHOR_NAME, ANCHOR_ELO, return_info=True)
    if not info["converged"]:
        print(f'WARNING: fit did not converge in {info["iterations"]} iterations', flush=True)
    boots = []
    for _ in range(a.bootstrap):
        sample = [games[i] for i in rng.integers(len(games), size=len(games))]
        boots.append(fit_bt(sample, players, ANCHOR_NAME, ANCHOR_ELO))
    ci = {p: (float(np.percentile([b[p] for b in boots], 2.5)),
              float(np.percentile([b[p] for b in boots], 97.5))) for p in players}

    def raw_score(p):
        sc = [g["result"] if g["white"] == p else 1 - g["result"] for g in games if p in (g["white"], g["black"])]
        return float(np.mean(sc)), len(sc)

    print(f'\n{"player":<22} {"Elo":>6} {"95% CI":>15} {"score":>6} {"games":>5}')
    rows = []
    for p in players:
        sc, n = raw_score(p)
        tag = "  (anchor: Stockfish Skill 0)" if p == ANCHOR_NAME else ("  (random mover)" if p == "mix1.00" else
                 (f"  (Stockfish UCI_Elo {p[3:]}, nominal)" if p.startswith("elo") else ""))
        if p in info["unidentified"]:
            tag += "  [UNIDENTIFIED: all-win/all-loss or not linked to anchor; value is a bound]"
        print(f'{p:<22} {est[p]:>6.0f} {ci[p][0]:>7.0f}–{ci[p][1]:<7.0f} {sc:>6.2f} {n:>5}{tag}')
        rows.append({"player": p, "elo": float(est[p]), "ci95": ci[p], "score": sc, "games": n,
                     "identified": p not in info["unidentified"]})
    # "games" holds only the games played by this invocation, so files can be pooled without
    # double counting; "pooled_from" records what else went into the ratings.
    with open(out, "w") as f:
        json.dump({"anchor": {ANCHOR_NAME: ANCHOR_ELO}, "ratings": rows, "games": new_games,
                   "pooled_from": list(dict.fromkeys(pool_files)), "fit": info}, f, indent=2)
    print("saved", out)


if __name__ == "__main__":
    main()
