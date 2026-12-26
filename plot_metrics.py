"""Plot a run's metrics to PNGs in the run directory.

    python plot_metrics.py runs/baldwinian_100

Colour = population (white pop blue, black pop orange). Line style = weights in benchmark
panels (solid = learned at end of life, dashed = birth genome): the gap between them is
the assimilation signal (a shrinking gap suggests the Baldwin effect).
"""
from __future__ import annotations

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
SIDE_COLOR = {"white": "#2a78d6", "black": "#eb6834"}
SIDE_LABEL = {"white": "White pop", "black": "Black pop"}
OUTCOME_COLOR = {"checkmate": "#2a78d6", "draw": "#1baf7a", "adjudicated": "#eda100"}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.labelsize": 9, "xtick.color": INK2, "ytick.color": INK2,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 2, "legend.fontsize": 8, "legend.frameon": False, "legend.handlelength": 3.5, "font.size": 9,
})


def load(path):
    if not os.path.exists(path):
        return []
    return [json.loads(line) for line in open(path)]


def smooth(y, k=5):
    y = np.asarray(y, float)
    if len(y) < k:
        return y
    pad = np.pad(y, (k // 2, k - 1 - k // 2), mode="edge")
    return np.convolve(pad, np.ones(k) / k, mode="valid")


def per_side(ax, gens, recs, key, label_end=True, log=False):
    for s in ("white", "black"):
        y = [r[s][key] for r in recs]
        ax.plot(gens, y, color=SIDE_COLOR[s], alpha=0.25, linewidth=1)
        ax.plot(gens, smooth(y), color=SIDE_COLOR[s], label=SIDE_LABEL[s])
    if log:
        ax.set_yscale("log")


def bench_panel(ax, bench, opponent, metric, title, ylabel):
    gens = [b["generation"] for b in bench]
    for s in ("white", "black"):
        for w, ls in (("learned", "-"), ("birth", "--")):
            key = f"{s}/{w}/{opponent}"
            y = [b[key][metric] if key in b else np.nan for b in bench]
            ax.plot(gens, y, ls, color=SIDE_COLOR[s], marker="o", markersize=4,
                    markeredgecolor=SURFACE, markeredgewidth=1,
                    label=f"{SIDE_LABEL[s]}, {w}")
    ax.set_title(title)
    ax.set_ylabel(ylabel)


def main(run_dir):
    gens_rec = load(os.path.join(run_dir, "generations.jsonl"))
    bench = load(os.path.join(run_dir, "benchmark.jsonl"))
    if not gens_rec:
        sys.exit(f"no generations.jsonl in {run_dir}")
    g = [r["generation"] for r in gens_rec]

    fig, axes = plt.subplots(4, 3, figsize=(15, 15.5))
    ax = axes.ravel()

    # --- co-evolution (relative) metrics
    for s in ("white", "black"):
        mean = smooth([r[s]["fitness_mean"] for r in gens_rec])
        lo = smooth([r[s]["fitness_min"] for r in gens_rec])
        hi = smooth([r[s]["fitness_max"] for r in gens_rec])
        ax[0].fill_between(g, lo, hi, color=SIDE_COLOR[s], alpha=0.12, linewidth=0)
        ax[0].plot(g, mean, color=SIDE_COLOR[s], label=SIDE_LABEL[s])
    ax[0].set_title("Fitness (relative to opposing pop)")
    ax[0].set_ylabel("mean score/game  (band = min–max)")
    ax[0].legend(loc="upper left")

    per_side(ax[1], g, gens_rec, "acpl_mean")
    ax[1].set_title("Avg centipawn loss in co-evolution games")
    ax[1].set_ylabel("ACPL (lower = better)")
    ax[1].legend(loc="upper right")

    per_side(ax[2], g, gens_rec, "lr_median", log=True)
    ax[2].set_title("Evolved learning rate (median)")
    ax[2].set_ylabel("learning rate (log)")
    ax[2].legend(loc="best")

    for s in ("white", "black"):
        y = [r[s].get("child_minus_parent", np.nan) for r in gens_rec]
        ax[3].plot(g, y, color=SIDE_COLOR[s], alpha=0.25, linewidth=1)
        ax[3].plot(g, smooth(y), color=SIDE_COLOR[s], label=SIDE_LABEL[s])
    ax[3].axhline(0, color=INK2, linewidth=0.8)
    ax[3].set_title("Child − parent fitness (crossover health)")
    ax[3].set_ylabel("Δ fitness")
    ax[3].legend(loc="best")

    ws = [r["white_score"] for r in gens_rec]
    ax[4].plot(g, ws, color=INK2, alpha=0.25, linewidth=1)
    ax[4].plot(g, smooth(ws), color=INK)
    ax[4].axhline(0.5, color=INK2, linewidth=0.8, linestyle=":")
    ax[4].set_ylim(0, 1)
    ax[4].set_title("Population balance: white's score")
    ax[4].set_ylabel("white score per game (0.5 = balanced)")

    games = np.array([r["games"] for r in gens_rec], float)
    bottom = np.zeros(len(g))
    for k in ("checkmate", "draw", "adjudicated"):
        frac = np.array([r["results"][k] for r in gens_rec]) / games
        ax[5].bar(g, frac, bottom=bottom, width=0.9, color=OUTCOME_COLOR[k], label=k,
                  edgecolor=SURFACE, linewidth=0.5)
        bottom += frac
    ax[5].set_ylim(0, 1)
    ax[5].set_title("How games ended")
    ax[5].set_ylabel("fraction of games")
    ax[5].legend(loc="upper left", ncols=3)

    # --- absolute benchmark (learning off)
    if bench:
        bench_panel(ax[6], bench, "random", "score_rate", "Benchmark vs random mover", "score rate")
        bench_panel(ax[7], bench, "sf0", "score_rate", "Benchmark vs Stockfish Skill 0", "score rate")
        bench_panel(ax[8], bench, "gen0", "score_rate", "Benchmark vs frozen gen-0 champion", "score rate")
        bench_panel(ax[9], bench, "random", "acpl", "Benchmark ACPL vs random mover", "ACPL (lower = better)")
        bench_panel(ax[10], bench, "sf0", "acpl", "Benchmark ACPL vs Stockfish Skill 0", "ACPL (lower = better)")
        for a_ in (ax[6], ax[7], ax[8]):
            a_.set_ylim(-0.05, 1.05)
        ax[6].legend(loc="lower right")

    wall = [r["wall_s"] for r in gens_rec]
    ax[11].plot(g, wall, color=INK)
    ax[11].set_ylim(0, max(wall) * 1.15)
    ax[11].set_title("Wall time per generation")
    ax[11].set_ylabel("seconds")

    for a_ in ax:
        a_.set_xlabel("generation")
    cfg_path = os.path.join(run_dir, "config.json")
    mode = json.load(open(cfg_path)).get("inheritance", "baldwinian") if os.path.exists(cfg_path) else ""
    fig.suptitle(f"{os.path.basename(run_dir.rstrip('/'))}: {mode.capitalize()} co-evolution",
                 x=0.01, y=0.995, ha="left", va="top", fontsize=14, fontweight="bold", color=INK)
    fig.text(0.01, 0.973,  "Top rows: relative co-evolution metrics (thin = raw, thick = 5-gen mean).  "
             "Bottom rows: absolute benchmark with learning off — solid = learned weights, "
             "dashed = birth genome.", color=INK2, fontsize=9, va="top")
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    out = os.path.join(run_dir, "metrics.png")
    fig.savefig(out, dpi=130)
    print("saved", out)

    ladder_path = os.path.join(run_dir, "best", "stockfish_ladder.json")
    if os.path.exists(ladder_path):
        plot_ladder(json.load(open(ladder_path)), os.path.join(run_dir, "stockfish_ladder.png"))


def plot_ladder(data, out):
    levels = [name for name, _ in data["ladder"]]
    rows = [r for r in data["summary"] if r["engine"].endswith("rank0")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    x = np.arange(len(levels))
    for s in ("white", "black"):
        for w, ls in (("learned", "-"), ("birth", "--")):
            sel = {r["level"]: r for r in rows if r["engine"].startswith(s) and r["weights"] == w}
            if not sel:
                continue
            for a_, metric in zip(axes, ("score", "acpl")):
                y = [sel[l][metric] if l in sel else np.nan for l in levels]
                a_.plot(x, y, ls, color=SIDE_COLOR[s], marker="o", markersize=5,
                        markeredgecolor=SURFACE, markeredgewidth=1, label=f"{SIDE_LABEL[s]} best, {w}")
    axes[0].set_title("Score vs Stockfish ladder")
    axes[0].set_ylabel("score rate")
    axes[0].set_ylim(-0.05, 1.05)
    axes[1].set_title("ACPL vs Stockfish ladder")
    axes[1].set_ylabel("ACPL (lower = better)")
    for a_ in axes:
        a_.set_xticks(x, levels)
        a_.set_xlabel("opponent (weakest → strongest)")
    axes[0].legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    print("saved", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "runs/baldwinian_100")
