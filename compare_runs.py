"""Overlay several runs (e.g. Baldwinian vs Lamarckian) in one figure.

    python compare_runs.py runs/baldwinian_100 runs/lamarckian_100 -o runs/compare.png
"""
from __future__ import annotations

import argparse
import json
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plot_metrics import SURFACE, INK, INK2, load, smooth  # also applies the shared rcParams

RUN_COLORS = ["#1baf7a", "#6250d6", "#2a78d6", "#eb6834"]


def label_of(run_dir):
    cfg = json.load(open(os.path.join(run_dir, "config.json")))
    lab = (cfg.get("inheritance", os.path.basename(run_dir)).capitalize() if cfg.get("learning", True)
           else "No learning")
    if cfg.get("mutation_scale", 0.1) != 0.1:
        lab += f', mut {cfg["mutation_scale"]:g}'
    if cfg.get("replay_batch", 1) > 1 or cfg.get("qsearch_depth", 0) > 0 or cfg.get("acc_size", 256) != 256:
        lab += ", scaled"
    if cfg.get("fixed_lr", 0) > 0:
        lab += f', fixed LR {cfg["fixed_lr"]:g}'
    if cfg.get("opening_sample_plies", 0) > 0:
        lab += f', open {cfg["opening_sample_plies"]}'
    fit = [n for k, n in (("game_score", "graded"), ("fitness_sharing", "sharing"), ("ratings", "ratings"))
           if cfg.get(k) not in (None, False, "wdl")]
    if cfg.get("games_per_individual", 4) != 4:
        fit.insert(0, f'{cfg["games_per_individual"]} games')
    if fit:
        lab += ", " + "+".join(fit)
    if "resumed_from" in cfg:
        lab += f', to gen {cfg["resumed_at_generation"] + cfg["generations"]}'
    return lab


def both_sides(recs, key):
    return np.array([(r["white"][key] + r["black"][key]) / 2 for r in recs])


def main():
    warnings.filterwarnings("ignore", "Mean of empty slice")
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("-o", "--out", default="runs/compare.png")
    ap.add_argument("--title")
    a = ap.parse_args()

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    ax = axes.ravel()
    elo_rows = []
    for c, run in zip(RUN_COLORS, a.runs):
        lab = label_of(run)
        recs = load(os.path.join(run, "generations.jsonl"))
        g = [r["generation"] for r in recs]

        y = both_sides(recs, "acpl_mean")
        ax[0].plot(g, y, color=c, alpha=0.25, linewidth=1)
        ax[0].plot(g, smooth(y), color=c, label=lab)

        learns = json.load(open(os.path.join(run, "config.json"))).get("learning", True)
        y = both_sides(recs, "lr_median")
        if learns:
            ax[1].plot(g, y, color=c, alpha=0.25, linewidth=1)
            ax[1].plot(g, smooth(y), color=c, label=lab)

        y = np.array([np.nanmean([r[s].get("child_minus_parent", np.nan) for s in ("white", "black")])
                      for r in recs])
        ax[2].plot(g, y, color=c, alpha=0.25, linewidth=1)
        ax[2].plot(g, smooth(y), color=c, label=lab)

        ax[5].plot(g, [r["wall_s"] for r in recs], color=c, label=lab)

        lad = os.path.join(run, "best", "stockfish_ladder.json")
        if os.path.exists(lad):
            d = json.load(open(lad))
            levels = [n for n, _ in d["ladder"]]
            for w, ls in (("learned", "-"), ("birth", "--")):
                if not any(r["weights"] == w for r in d["summary"]):
                    continue
                y = [np.mean([r["acpl"] for r in d["summary"] if r["level"] == l and r["weights"] == w])
                     for l in levels]
                ax[4].plot(range(len(levels)), y, ls, color=c, marker="o", markersize=5,
                           markeredgecolor=SURFACE, markeredgewidth=1, label=f"{lab}, {w}")
            ax[4].set_xticks(range(len(levels)), levels)

        est = os.path.join(run, "best", "elo_estimate.json")
        if os.path.exists(est):
            for r in json.load(open(est))["ratings"]:
                if "best" in r["player"] or r["player"] == "mix1.00":
                    elo_rows.append((lab, c, r))

    # Elo dot plot with 95% CIs
    names = ["mix1.00", "white_best_birth", "white_best_learned", "black_best_birth", "black_best_learned"]
    pretty = {"mix1.00": "random mover", "white_best_birth": "white best · birth",
              "white_best_learned": "white best · learned", "black_best_birth": "black best · birth",
              "black_best_learned": "black best · learned"}
    labs = list(dict.fromkeys(l for l, _, _ in elo_rows))
    off = {l: (i - (len(labs) - 1) / 2) * 0.25 for i, l in enumerate(labs)}
    for lab, c, r in elo_rows:
        yi = names.index(r["player"]) + off[lab]
        ax[3].plot(r["ci95"], [yi, yi], color=c, linewidth=2, solid_capstyle="round")
        ax[3].plot(r["elo"], yi, "o", color=c, markersize=8, markeredgecolor=SURFACE, markeredgewidth=1.5)
        ax[3].annotate(f'{r["elo"]:.0f}', (r["elo"], yi), xytext=(0, 6), textcoords="offset points",
                       ha="center", fontsize=8, color=INK2)
    for lab in labs:
        c = next(cc for l, cc, _ in elo_rows if l == lab)
        ax[3].plot([], [], "o-", color=c, label=lab)
    ax[3].set_yticks(range(len(names)), [pretty[n] for n in names])
    ax[3].invert_yaxis()
    ax[3].grid(axis="y", visible=False)

    ax[0].set_title("Avg centipawn loss in co-evolution games"); ax[0].set_ylabel("ACPL (lower = better)")
    ax[1].set_title("Evolved learning rate (median)"); ax[1].set_ylabel("learning rate (log)"); ax[1].set_yscale("log")
    ax[2].set_title("Child − parent fitness"); ax[2].set_ylabel("Δ fitness"); ax[2].axhline(0, color=INK2, linewidth=0.8)
    ax[3].set_title("Estimated Elo (95% CI), anchored Skill 0 = 1320"); ax[3].set_xlabel("Elo")
    ax[4].set_title("ACPL vs Stockfish ladder (learning off)"); ax[4].set_ylabel("ACPL (lower = better)")
    ax[4].set_xlabel("opponent (weakest → strongest)")
    ax[5].set_title("Wall time per generation"); ax[5].set_ylabel("seconds")
    for i in (0, 1, 2, 5):
        ax[i].set_xlabel("generation")
    for a_ in ax:
        a_.legend(loc="best")
    ap_title = a.title or " vs ".join(label_of(r) for r in a.runs)
    fig.suptitle(ap_title,
                 x=0.01, y=0.995, ha="left", va="top", fontsize=14, fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(a.out, dpi=130)
    print("saved", a.out)


if __name__ == "__main__":
    main()
