"""Run the co-evolution loop.

    python main.py --generations 100 --pop 16 --games 4 --workers 10
    python main.py --resume runs/lamarckian_100 --run-name lamarckian_300 --generations 200

With --resume, settings come from the source run's config.json; only flags given explicitly
override them. --generations is then the number of *additional* generations.
"""
from __future__ import annotations

import argparse

from config import Config


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name")
    ap.add_argument("--generations", type=int)
    ap.add_argument("--pop", type=int, dest="pop_size")
    ap.add_argument("--games", type=int, dest="games_per_individual")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--sf-depth", type=int)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--inheritance", choices=("baldwinian", "lamarckian"))
    ap.add_argument("--mutation-scale", type=float)
    ap.add_argument("--no-learning", dest="learning", action="store_const", const=False,
                    help="pure evolution baseline: no lifetime SGD (teacher still scores ACPL)")
    ap.add_argument("--acc", type=int, dest="acc_size")
    ap.add_argument("--trunk-layers", type=int)
    ap.add_argument("--policy-head", choices=("fromto", "piece_to"))
    ap.add_argument("--replay-batch", type=int)
    ap.add_argument("--qsearch-depth", type=int)
    ap.add_argument("--replay-inherit", action="store_const", const=True,
                    help="offspring inherit their parents' replay buffers (lineage experience)")
    ap.add_argument("--inherit-capacity", type=int)
    ap.add_argument("--buffer-both-parents", action="store_const", const=True,
                    help="mutation-only children also inherit a second (tournament-picked) parent's buffer")
    ap.add_argument("--seed-buffer-gens", type=int, metavar="K",
                    help="with --resume: start inherited buffers from the source run's last K "
                         "generations of games, labelled by Stockfish")
    ap.add_argument("--optimizer", choices=("sgd", "adam"), help="lifetime optimiser")
    ap.add_argument("--adam-lr-scale", type=float, help="Adam step = LR gene x this (default 0.01)")
    ap.add_argument("--scaled", action="store_true",
                    help="plan.md §4.5 preset: replay batch 16, quiescence depth 2, accumulator 512, "
                         "piece-to policy head, two trunk layers (explicit flags still override)")
    ap.add_argument("--fixed-lr", type=float, help="fix every individual's learning rate (no LR evolution)")
    ap.add_argument("--search-plies", type=int, help="search depth in plies (default 2)")
    ap.add_argument("--search-algo", choices=("batched", "alphabeta"),
                    help="alphabeta: same moves as batched, faster at 3+ plies and with qsearch")
    ap.add_argument("--opening-sample-plies", type=int)
    ap.add_argument("--opening-temp", type=float)
    ap.add_argument("--game-score", choices=("wdl", "graded"))
    ap.add_argument("--fitness-sharing", action="store_const", const=True)
    ap.add_argument("--ratings", action="store_const", const=True,
                    help="persistent Glicko-1 ratings; selection on mean rank of score and r - k*RD")
    ap.add_argument("--rating-k", type=float)
    # value-policy-plans.md (see config.py for each option)
    g = ap.add_argument_group("value-policy-plans.md")
    g.add_argument("--weight-decay", type=float, help="§1a decoupled L2 on weights")
    g.add_argument("--inherit-max-age", type=int, help="§1a drop inherited positions older than N generations")
    g.add_argument("--mirror-prob", type=float, help="§1b mirror replayed castling-free rows left-right")
    g.add_argument("--sf-cache", type=int, help="§1c per-worker Stockfish cache entries")
    g.add_argument("--offline-rows", type=int,
                   help="per ply, label N positions the search considered but did not play")
    g.add_argument("--offline-depth", type=int, help="Stockfish depth for --offline-rows labels")
    g.add_argument("--sleep-steps", type=int, help="sleep phase: max updates on the inherited buffer")
    g.add_argument("--sleep-batch", type=int)
    g.add_argument("--sleep-lr", type=float, help="sleep LR in LR-gene units (0 = own gene)")
    g.add_argument("--sleep-val", type=int, help="buffer positions held back for early stopping")
    g.add_argument("--sleep-eval-every", type=int)
    g.add_argument("--sleep-patience", type=int)
    g.add_argument("--sleep-warmup", type=int, help="linear LR warm-up steps for the sleep phase")
    g.add_argument("--seed-dir", help="fresh run: seed_gen.py output; each individual starts with its "
                   "own slice of seed positions, and the set's held-out slice becomes heldout.npy")
    g.add_argument("--seed-per-lineage", type=int, help="seed positions per individual (default 32768)")
    g.add_argument("--seed-fade-gens", type=int,
                   help="seed positions per inherited buffer fall linearly to 0 over N generations")
    g.add_argument("--heldout-ref", help="a second held-out .npy, logged as ref_heldout_*")
    g.add_argument("--lr-warmup-gens", type=int,
                   help="LR cap rises linearly from --lr-warmup-start x the LR cap over N generations")
    g.add_argument("--lr-warmup-start", type=float)
    g.add_argument("--islands", type=int, help="split each side into N islands (ring migration)")
    g.add_argument("--migrate-every", type=int, help="islands: migrate each island's best every N generations")
    g.add_argument("--tournament-size", type=int, help="tournament size (capped at the island size)")
    g.add_argument("--elitism", type=int, help="elites kept unchanged (per island with --islands)")
    g.add_argument("--selection", choices=["tournament", "random"],
                   help="random: parents and elites ignore fitness (control)")
    g.add_argument("--sleep-new-gens", type=int,
                   help="sleep only on inherited positions from the last N generations (0: all)")
    g.add_argument("--sleep-epochs", type=float,
                   help="sleep steps = ceil(EPOCHS x sleep positions / --sleep-batch), capped by --sleep-steps")
    g.add_argument("--no-sleep-bias-correct", dest="sleep_bias_correct", action="store_const", const=False)
    g.add_argument("--value-rows", action="store_const", const=True,
                   help="§2a value-only rows from the MultiPV moves' positions")
    g.add_argument("--value-row-margin-cp", type=float)
    g.add_argument("--value-row-weight", type=float)
    g.add_argument("--value-replay-batch", type=int, help="§2a value-only rows added per minibatch")
    g.add_argument("--value-inherit-capacity", type=int)
    g.add_argument("--value-head", choices=("scalar", "wdl"), help="§3 (scalar genomes convert on resume)")
    g.add_argument("--value-result-lambda", type=float, help="§3 target = lambda*SF + (1-lambda)*result")
    g.add_argument("--policy-temp-cp", type=float, help="§5.2 policy target temperature")
    g.add_argument("--policy-unlisted-margin-cp", type=float, help="§5.2 score for unlisted moves")
    g.add_argument("--value-loss-weight", type=float)
    g.add_argument("--policy-loss-weight", type=float, help="§5.3 beta")
    g.add_argument("--head-training", choices=("joint", "stopgrad", "alternate"), help="§5.4")
    g.add_argument("--policy-lr-scale", type=float, help="§5.4 alternate: policy step LR multiplier")
    g.add_argument("--policy-lr-gene", action="store_const", const=True,
                   help="second LR gene for the policy head (initialised to lr x --policy-lr-init-scale)")
    g.add_argument("--policy-lr-init-scale", type=float)
    g.add_argument("--policy-lr-max", type=float, help="upper bound on the policy LR gene")
    g.add_argument("--lr-selection", choices=("game", "head"),
                   help="head: select each LR gene on its own head's held-out lifetime improvement")
    g.add_argument("--top-k-root", type=int, help="§5.6 moves searched at the root (256: all)")
    g.add_argument("--policy-mutation-scale", type=float,
                   help="mutation sigma for the policy-head tensors (default: --mutation-scale)")
    g.add_argument("--log-mutation-effect", action="store_const", const=True,
                   help="log the held-out change from mutation vs from lifetime learning, and "
                        "weight-space diversity, every generation")
    g.add_argument("--top-k-reply", type=int, help="§5.6 moves searched below the root")
    g.add_argument("--retrain-every", type=int, metavar="N",
                   help="every N generations, train one network offline on all stored positions and "
                        "put it into the population (keeps all stored positions)")
    g.add_argument("--retrain-steps", type=int)
    g.add_argument("--retrain-batch", type=int)
    g.add_argument("--retrain-lr", type=float, help="retraining LR in LR-gene units")
    g.add_argument("--retrain-init", choices=("scratch", "best"))
    g.add_argument("--retrain-gens", type=int, help="retrain on the last N generations' positions (0: all)")
    g.add_argument("--retrain-islands", choices=("one", "all"))
    g.add_argument("--retrain-eval-every", type=int)
    ap.add_argument("--time-budget", type=float, metavar="SECONDS",
                    help="stop after the generation that ends past SECONDS of wall-clock "
                         "(--generations is then an upper bound)")
    ap.add_argument("--resume", metavar="RUN_DIR", help="continue from RUN_DIR/checkpoint.pkl")
    ap.add_argument("--config-from", metavar="RUN_DIR",
                    help="fresh run (generation 0, new population) with RUN_DIR/config.json's settings; "
                         "flags given explicitly override them. Not with --resume")
    ap.add_argument("--reset-lr", type=float, metavar="LR",
                    help="with --resume: set every individual's LR gene to LR (it keeps evolving)")
    ap.add_argument("--lr-max", type=float,
                    help="upper bound on the LR gene (with --resume, genes above it are clipped)")
    ap.add_argument("--heldout-from", nargs=2, metavar=("RUN_DIR", "GEN"),
                    help="with --seed-buffer-gens: label the held-out set from RUN_DIR's games of "
                         "generation GEN (games the population never trained on) instead of the "
                         "generation before the seeded window")
    return ap.parse_args()


def fmt(rec):
    w, b = rec["white"], rec["black"]
    s = (f'gen {rec["generation"]:3d} | {rec["wall_s"]:6.1f}s {rec["plies_per_s"]:6.0f} ply/s | '
         f'W fit {w["fitness_mean"]:.2f} (max {w["fitness_max"]:.2f}) lr {w["lr_median"]:.4f}'
         + (f'/p {w["lr_p_median"]:.4f}' if "lr_p_median" in w else "") + ' | '
         f'B fit {b["fitness_mean"]:.2f} (max {b["fitness_max"]:.2f}) lr {b["lr_median"]:.4f}'
         + (f'/p {b["lr_p_median"]:.4f}' if "lr_p_median" in b else "") + ' | '
         f'acpl W {w["acpl_mean"]:.0f} B {b["acpl_mean"]:.0f} | {rec["results"]}')
    if "train_value_loss" in w:
        s += f' | loss v {w["train_value_loss"]:.3f}/{b["train_value_loss"]:.3f}'
    if "heldout_value_mean" in w:
        s += (f' | held-out v {w["heldout_value_mean"]:.3f}/{b["heldout_value_mean"]:.3f}'
              f' p {w["heldout_policy_mean"]:.2f}/{b["heldout_policy_mean"]:.2f}')
    if "heldout_top1_mean" in w:
        s += (f' top1 {w["heldout_top1_mean"]:.2f}/{b["heldout_top1_mean"]:.2f}'
              f' topk {w["heldout_topk_mean"]:.2f}/{b["heldout_topk_mean"]:.2f}')
    if "value_progress_mean" in w:
        s += (f' | life gain v {w["value_progress_mean"]:+.4f}/{b["value_progress_mean"]:+.4f}'
              f' p {w["policy_progress_mean"]:+.3f}/{b["policy_progress_mean"]:+.3f}')
    if "mutation_dpolicy" in w:
        s += (f' | dp mut {w["mutation_dpolicy"]:+.4f}/{b["mutation_dpolicy"]:+.4f}'
              f' life {w["lifetime_dpolicy"]:+.4f}/{b["lifetime_dpolicy"]:+.4f}'
              f' | div {w["diversity"]:.2f}/{b["diversity"]:.2f}')
    if "top1_agreement" in w:
        s += f' | agree {w["top1_agreement"]:.2f}/{b["top1_agreement"]:.2f}'
    if "value_gap" in w:
        s += f' vgap {w["value_gap"]:.3f}/{b["value_gap"]:.3f}'
    if "top1_agreement_within" in w:
        s += (f' (in-island {w["top1_agreement_within"]:.2f}/{b["top1_agreement_within"]:.2f},'
              f' between {w["top1_agreement_between"]:.2f}/{b["top1_agreement_between"]:.2f})')
    if rec.get("retrain_s"):
        s += f' | retrained {rec["retrain_s"]:.0f}s on {rec["retrain_positions"]:,} pos -> islands {rec["retrain_islands"]}'
    if rec.get("migrated"):
        s += " | migration"
    if "seed_frac_mean" in w:
        s += f' | seeds {w["seed_frac_mean"]:.0%}/{b["seed_frac_mean"]:.0%} (cap {rec["seed_cap"]})'
    if "lr_cap" in rec:
        s += f' | lr cap {rec["lr_cap"]:.4f}'
    if "ref_heldout_policy_mean" in w:
        s += (f' | ref held-out v {w["ref_heldout_value_mean"]:.3f}/{b["ref_heldout_value_mean"]:.3f}'
              f' p {w["ref_heldout_policy_mean"]:.2f}/{b["ref_heldout_policy_mean"]:.2f}')
    if rec.get("sleep_n"):
        s += (f' | sleep {rec["sleep_s"]:.0f}s {rec.get("sleep_steps_mean", 0):.0f} steps'
              f' on {rec.get("sleep_positions_mean", 0):.0f} pos'
              f' val dp {rec.get("sleep_val_dpolicy", 0):+.4f}')
        if "sleep_dpolicy" in rec:
            s += f' held-out dp {rec["sleep_dpolicy"]:+.4f}'
    if rec.get("offline_rows"):
        s += f' | off-line rows {rec["offline_rows"]} ({rec["sf_off_ms_per_call"]:.1f} ms)'
    if rec.get("sf_cache_hit_rate"):
        s += f' | sf cache {100 * rec["sf_cache_hit_rate"]:.0f}%'
    if "inherited_mean" in w:
        s += f' | buf {w["inherited_mean"]:.0f}/{b["inherited_mean"]:.0f}'
    if "buf_union_mean" in w:
        s += (f' (union {w["buf_union_mean"]:.0f}/{b["buf_union_mean"]:.0f},'
              f' overlap {w["buf_overlap_mean"]:.2f}/{b["buf_overlap_mean"]:.2f})')
    if "rd_mean" in w and w["rd_mean"] < 350:
        s += f' | rating W {w["rating_mean"]:.0f}±{w["rd_mean"]:.0f} B {b["rating_mean"]:.0f}±{b["rd_mean"]:.0f}'

    if "benchmark" in rec:
        bm = rec["benchmark"]
        s += "\n   bench: " + "  ".join(f'{k}={v["score_rate"]:.2f}' for k, v in sorted(bm.items()))
    return s


def main():
    a = parse_args()
    over = {k: v for k, v in vars(a).items()
            if v is not None and k not in ("resume", "scaled", "seed_buffer_gens", "reset_lr", "lr_max", "heldout_from", "policy_lr_max", "time_budget", "config_from")}
    if a.scaled:
        over = {"replay_batch": 16, "qsearch_depth": 2, "acc_size": 512,
                "policy_head": "piece_to", "trunk_layers": 2} | over
    if a.lr_max:
        over["lr_bounds"] = (Config.lr_bounds[0], a.lr_max)
    if a.policy_lr_max:
        over["policy_lr_bounds"] = (Config.policy_lr_bounds[0], a.policy_lr_max)
    if a.resume:
        import json
        base = json.load(open(f"{a.resume}/config.json"))
        base = {k: v for k, v in base.items() if k in Config.__dataclass_fields__}
        base["lr_bounds"] = tuple(base["lr_bounds"])
        if "policy_lr_bounds" in base:
            base["policy_lr_bounds"] = tuple(base["policy_lr_bounds"])
        if over.get("pop_size", base["pop_size"]) != base["pop_size"]:
            raise SystemExit("--pop cannot change on resume")
        cfg = Config(**(base | over))
    elif a.config_from:
        import json
        base = json.load(open(f"{a.config_from}/config.json"))
        # settings only: what belongs to that run (name, length, its seeding/held-out sources,
        # sleep and warm-up experiments) does not carry over
        drop = {"run_name", "generations", "seed_dir", "heldout_ref", "seed_fade_gens", "seed_per_lineage",
                "lr_warmup_gens", "lr_warmup_start", "selection", "islands", "migrate_every", "sleep_steps", "sleep_new_gens", "sleep_epochs"}
        base = {k: v for k, v in base.items() if k in Config.__dataclass_fields__ and k not in drop}
        for k in ("lr_bounds", "policy_lr_bounds"):
            if k in base:
                base[k] = tuple(base[k])
        cfg = Config(**(base | over))
        print(f"settings from {a.config_from}/config.json ({len(base)} fields; {len(over)} overridden by flags)",
              flush=True)
    else:
        cfg = Config(**over)
    from evolution_manager import EvolutionManager
    mgr = EvolutionManager(cfg, resume_from=a.resume)
    if a.config_from and a.resume:
        raise SystemExit("--config-from is for fresh runs; --resume already takes the source's settings")
    if a.reset_lr:
        if not a.resume:
            raise SystemExit("--reset-lr needs --resume")
        for side in mgr.pop.values():
            for ind in side:
                ind["genome"]["lr"] = a.reset_lr
        print(f"LR genes reset to {a.reset_lr}", flush=True)
    if a.lr_max:
        n = 0
        for side in mgr.pop.values():
            for ind in side:
                n += ind["genome"]["lr"] > a.lr_max
                ind["genome"]["lr"] = min(ind["genome"]["lr"], a.lr_max)
        print(f"LR gene capped at {a.lr_max} ({n} genes clipped)", flush=True)
    if a.policy_lr_max:
        for side in mgr.pop.values():
            for ind in side:
                if "lr_p" in ind["genome"]:
                    ind["genome"]["lr_p"] = min(ind["genome"]["lr_p"], a.policy_lr_max)
    if a.seed_buffer_gens:
        if not (a.resume and cfg.replay_inherit):
            raise SystemExit("--seed-buffer-gens needs --resume and --replay-inherit")
        mgr.seed_buffers(a.resume, a.seed_buffer_gens,
                         heldout=(a.heldout_from[0], int(a.heldout_from[1])) if a.heldout_from else None)
    try:
        mgr.run(on_generation=lambda r: print(fmt(r), flush=True), games_log=True, save_final=True,
                time_budget=a.time_budget)
        print("best engines saved to", f"{mgr.run_dir}/best")
    finally:
        mgr.close()


if __name__ == "__main__":
    main()
