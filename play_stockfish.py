"""Play saved engines against a ladder of stronger Stockfish levels (learning off).

    python play_stockfish.py runs/baldwinian_100/best --games 10

Each saved engine plays its own colour (white engines play white). Both the birth
genome and the end-of-life learned weights are tested, so the ladder also shows how
much of the strength is innate versus learned.
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from config import Config

# (name, Stockfish options) - ordered weakest to strongest
LADDER = [
    ("skill0", {"skill": 0, "nodes": 5000}),
    ("skill3", {"skill": 3, "nodes": 20000}),
    ("skill6", {"skill": 6, "nodes": 50000}),
    ("skill10", {"skill": 10, "nodes": 100000}),
    ("elo1320", {"elo": 1320, "nodes": 200000}),
    ("elo1600", {"elo": 1600, "nodes": 200000}),
]

_W = {}


def _init(cfg_dict):
    from teacher import Teacher
    cfg = Config(**cfg_dict)
    _W["cfg"] = cfg
    _W["teacher"] = Teacher(cfg.stockfish_path, cfg.sf_depth, cfg.sf_multipv, cfg.sf_hash_mb)
    _W["opps"] = {}


def _play(task):
    from engine import Engine
    from game import play_game
    from teacher import StockfishPlayer
    cfg = _W["cfg"]
    level = task["level"]
    if level not in _W["opps"]:
        _W["opps"][level] = StockfishPlayer(cfg.stockfish_path, **dict(LADDER)[level])
    opp = _W["opps"][level]
    eng = Engine(dict(np.load(task["path"])), 0.0, cfg, learns=False)
    if task["side"] == "white":
        r = play_game(eng, opp, _W["teacher"], cfg, learning=False)
        score, acpl = r["result"], r["acpl_white"]
    else:
        r = play_game(opp, eng, _W["teacher"], cfg, learning=False)
        score, acpl = 1.0 - r["result"], r["acpl_black"]
    return {**{k: task[k] for k in ("engine", "weights", "side", "level")},
            "score": score, "acpl": acpl, "plies": r["plies"], "reason": r["reason"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("engines_dir")
    ap.add_argument("--games", type=int, default=10, help="games per engine per level")
    ap.add_argument("--ranks", type=int, default=1, help="how many top engines per side")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--search-plies", type=int, help="override the engines' search depth")
    ap.add_argument("--search-algo", choices=("batched", "alphabeta"), help="override the search")
    ap.add_argument("--top-k", type=int, help="override the moves searched per node (root and replies)")
    ap.add_argument("--suffix", default="", help="appended to output file and engine names")
    a = ap.parse_args()

    meta = json.load(open(os.path.join(a.engines_dir, "meta.json")))
    cfg = Config(**{k: v for k, v in meta["config"].items() if k in Config.__dataclass_fields__})
    cfg.lr_bounds = tuple(cfg.lr_bounds)
    if a.search_plies:
        cfg.search_plies = a.search_plies
    if a.search_algo:
        cfg.search_algo = a.search_algo
    if a.top_k:
        cfg.top_k_root = cfg.top_k_reply = a.top_k
    tasks = []
    for e in meta["engines"]:
        if e["rank"] >= a.ranks:
            continue
        for weights in ("birth", "learned"):
            path = os.path.join(a.engines_dir, f'{e["name"]}_{weights}.npz')
            if not os.path.exists(path):
                continue
            for level, _ in LADDER:
                for _ in range(a.games):
                    tasks.append({"engine": e["name"], "weights": weights, "side": e["side"],
                                  "level": level, "path": path})

    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(cfg.to_dict(),)) as ex:
        results = list(ex.map(_play, tasks))

    summary = {}
    for r in results:
        key = (r["engine"], r["weights"], r["level"])
        d = summary.setdefault(key, {"games": 0, "wins": 0, "draws": 0, "losses": 0, "acpl": []})
        d["games"] += 1
        d["wins"] += r["score"] == 1.0
        d["draws"] += r["score"] == 0.5
        d["losses"] += r["score"] == 0.0
        d["acpl"].append(r["acpl"])
    rows = []
    print(f'{"engine":<14} {"weights":<8} {"level":<8} {"W-D-L":>8} {"score":>6} {"acpl":>6}')
    for (eng, w, lvl), d in summary.items():
        score = (d["wins"] + 0.5 * d["draws"]) / d["games"]
        acpl = float(np.mean(d["acpl"]))
        print(f'{eng:<14} {w:<8} {lvl:<8} {d["wins"]:>2}-{d["draws"]}-{d["losses"]:<3} {score:>6.2f} {acpl:>6.0f}')
        rows.append({"engine": eng, "weights": w, "level": lvl, "games": d["games"], "wins": d["wins"],
                     "draws": d["draws"], "losses": d["losses"], "score": score, "acpl": acpl})
    out = os.path.join(a.engines_dir, f"stockfish_ladder{a.suffix}.json")
    with open(out, "w") as f:
        json.dump({"ladder": LADDER, "summary": rows, "games": results}, f, indent=2)
    print("saved", out)


if __name__ == "__main__":
    main()
