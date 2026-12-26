# Run lineage (generated before deleting old engine snapshots, 2026-12-08)

Every run's `config.json`, `games.jsonl`, `generations.jsonl`, logs and `best/` engines are kept.
Deleted: per-generation `champions/` snapshots (nothing reads them), `checkpoint.pkl` of runs no
fork continues from, and `positions/` that no live replay buffer references (re-label from
`games.jsonl` with `head_lab.py --label-gens` if ever needed).

To recreate a run: `python main.py --resume runs/<parent> --run-name <run> --generations N <flags>`
(or without --resume for roots), with the flags given by the config differences below.

## baldwinian_100
- parent: (new run); gens 0-99
- config vs defaults: none

## baldwinian_mut02_100
- parent: (new run); gens 0-99
- config vs defaults: `mutation_scale=0.02`

## lamarckian_100
- parent: (new run); gens 0-99
- config vs defaults: `inheritance=lamarckian`

## lamarckian_300
- parent: lamarckian_100; gens 0-299
- config vs parent: `generations=200`, `workers=5`

## lamarckian_300_mut02
- parent: lamarckian_100; gens 0-299
- config vs parent: `generations=200`, `mutation_scale=0.02`, `workers=5`

## lamarckian_3ply_600
- parent: lamarckian_500_mut02; gens 0-599
- config vs parent: `generations=100`, `search_algo=alphabeta`, `search_plies=3`

## lamarckian_3ply_inherit_700
- parent: lamarckian_3ply_600; gens 0-699
- config vs parent: `optimizer=adam`, `replay_batch=64`, `replay_inherit=True`

## lamarckian_500_mut02
- parent: lamarckian_300_mut02; gens 0-499
- config vs parent: none

## lamarckian_mut02_100
- parent: (new run); gens 0-99
- config vs defaults: `inheritance=lamarckian`, `mutation_scale=0.02`, `workers=5`

## lamarckian_scaled_100
- parent: (new run); gens 0-99
- config vs defaults: `acc_size=512`, `inheritance=lamarckian`, `mutation_scale=0.02`, `policy_head=piece_to`, `qsearch_depth=2`, `replay_batch=16`, `trunk_layers=2`

## lamarckian_scaled_300
- parent: lamarckian_scaled_100; gens 0-299
- config vs parent: `generations=200`

## lamarckian_scaled_500
- parent: lamarckian_scaled_300; gens 0-499
- config vs parent: `workers=5`

## lamarckian_scaled_fixedlr_100
- parent: (new run); gens 0-99
- config vs defaults: `acc_size=512`, `fixed_lr=0.02`, `inheritance=lamarckian`, `mutation_scale=0.02`, `policy_head=piece_to`, `qsearch_depth=2`, `replay_batch=16`, `trunk_layers=2`

## nolearn_mut02_100
- parent: (new run); gens 0-99
- config vs defaults: `learning=False`, `mutation_scale=0.02`, `workers=5`

## scaled_ctrl_580
- parent: scaled_g8cap_550; gens 0-579
- config vs parent: `generations=30`, `policy_lr_bounds=[1e-05, 0.5]`

## scaled_g4cap_550
- parent: scaled_sf8ctrl_450; gens 0-549
- config vs parent: `generations=100`

## scaled_g8cap_550
- parent: scaled_sf8ctrl_450; gens 0-549
- config vs parent: `games_per_individual=8`, `generations=100`

## scaled_inherit_400
- parent: scaled_open8_replay16_300; gens 0-399
- config vs parent: `generations=100`, `optimizer=adam`, `replay_batch=64`, `replay_inherit=True`, `search_algo=alphabeta`, `search_plies=3`, `workers=5`

## scaled_inherit_g8_500
- parent: scaled_inherit_400; gens 0-499
- config vs parent: `games_per_individual=8`

## scaled_open8_fitness_100
- parent: (new run); gens 0-99
- config vs defaults: `acc_size=512`, `fitness_sharing=True`, `game_score=graded`, `games_per_individual=8`, `inheritance=lamarckian`, `mutation_scale=0.02`, `opening_sample_plies=8`, `policy_head=piece_to`, `qsearch_depth=2`, `ratings=True`, `replay_batch=16`, `trunk_layers=2`

## scaled_open8_g8graded_100
- parent: (new run); gens 0-99
- config vs defaults: `acc_size=512`, `game_score=graded`, `games_per_individual=8`, `inheritance=lamarckian`, `mutation_scale=0.02`, `opening_sample_plies=8`, `policy_head=piece_to`, `qsearch_depth=2`, `replay_batch=16`, `trunk_layers=2`

## scaled_open8_replay16
- parent: (new run); gens 0-99
- config vs defaults: `acc_size=512`, `inheritance=lamarckian`, `mutation_scale=0.02`, `opening_sample_plies=8`, `policy_head=piece_to`, `qsearch_depth=2`, `replay_batch=16`, `trunk_layers=2`, `workers=5`

## scaled_open8_replay16_300
- parent: scaled_open8_replay16; gens 0-299
- config vs parent: `generations=200`, `workers=10`

## scaled_open8_replay5
- parent: (new run); gens 0-99
- config vs defaults: `acc_size=512`, `inheritance=lamarckian`, `mutation_scale=0.02`, `opening_sample_plies=8`, `policy_head=piece_to`, `qsearch_depth=2`, `replay_batch=5`, `trunk_layers=2`, `workers=5`

## scaled_sf12_450
- parent: scaled_inherit_400; gens 0-449
- config vs parent: `generations=50`, `inherit_capacity=65536`, `lr_bounds=[1e-05, 0.005]`, `sf_depth=12`, `workers=10`

## scaled_sf8ctrl_450
- parent: scaled_inherit_400; gens 0-449
- config vs parent: `generations=50`, `inherit_capacity=65536`, `lr_bounds=[1e-05, 0.005]`, `workers=10`

## scaled_topk10_580
- parent: scaled_g8cap_550; gens 0-579
- config vs parent: `generations=30`, `top_k_root=10`

## timing_thermal_10min
- parent: (new run); gens 0-52
- config vs defaults: none
## Kept for continuing the work
- scaled_topk10_580, scaled_ctrl_580: checkpoint + positions (resumable forks).
- scaled_g8cap_550: checkpoint, positions (gens 450-549), best/, best_k10/ (best with top_k_root=10), headlab/.
- scaled_sf8ctrl_450: positions (gens 391-449, still in the live forks' inherited buffers).

## Key results
- match_topk10 (100 openings): topk10 - ctrl +26 [+7,+47]; topk10 - g8cap +43 [+23,+63]; ctrl - g8cap +17 [-1,+35].
- Earlier Elo / match outputs: runs/joint_elo_*.json, runs/match_*.json, runs/headlab_*.json.

## 2026-12-09: data-diversity forks (runs/queue_diversity.sh)
- `scaled_div_700`: resume ctrl_670, 30 gens, root 10 / reply 12, `--mirror-prob 0.5 --buffer-both-parents --inherit-capacity 262144`.
- `scaled_ctrl_700`: resume ctrl_670, 30 gens, root 10 / reply 12, otherwise unchanged (control).
- Match: runs/match_div.json (100 openings).

## 2026-12-09: buffer-size test (runs/queue_div1m.sh)
- `scaled_div1m_730`: resume div_700, 30 gens, `--inherit-capacity 1048576` (else div_700's config).
- `scaled_div_730`: resume div_700, 30 gens, unchanged (256k cap; control).
- Match: runs/match_div1m.json (100 openings).

## 2026-12-09: label depth + attribution (runs/queue_labels_buf.sh)
- head_lab label-depth test: div_730 gens 720-729 labelled at depths 8/6/5/4 into runs/scaled_div_730/headlab_d*/; logs runs/headlab_depth_d*.log.
- `scaled_buf_700`: resume ctrl_670, 30 gens, root 10 / reply 12, `--inherit-capacity 262144` only (no mirroring, single-parent buffers).
- Match: runs/match_buf.json (buf vs div_700 vs ctrl_700, 100 openings).

## 2026-12-11: off-line positions (runs/queue_offline.sh)
- `scaled_off_760`: resume div_730, 30 gens, `--offline-rows 2 --offline-depth 5` (else div_730's config: mirror 0.5, both-parent buffers, 256k, reply 12).
- `scaled_div_760`: resume div_730, 30 gens, unchanged (control).
- Match: runs/match_off.json (100 openings).

## 2026-12-14: sleep phase, equal compute (runs/queue_sleep_eqc.sh)
- `scaled_sleep_790`: resume div_760, 30 gens, `--sleep-steps 1000 --sleep-lr 0.05 --sleep-batch 1024 --sleep-patience 0 --sleep-warmup 0 --log-mutation-effect` (else div_760's config).
- `scaled_eqc_ctrl`: resume div_760, no sleep, `--time-budget` = the sleep fork's wall-clock (runs/sleep_eqc_budget.txt), `--log-mutation-effect`.
- Match: runs/match_sleep_eqc.json (100 openings).
- Result: control ran 174 gens (to gen 933); sleep - ctrl -85 [-107, -65]. scaled_eqc_ctrl is the current best lineage.

## 2026-12-14: seeds + 4-ply match (runs/queue_seeds_p4.sh)
- seeds/open16_d8: seed_gen.py, random 0-16-ply openings, depth 8, |eval| < 300, 1,048,576 seeds + 10,000 neutral held-out (log runs/seed_gen_open16_d8.log).
- Search-only match: scaled_eqc_ctrl/best (3-ply) vs best_p4 (4-ply; same weights, root 10 / reply 12), 100 openings -> runs/match_p4_eqc.json.
- Seeds done 00:10 (7,019 s): 2.11M openings, 24% rejected |eval|>=300, 555k duplicates, k mostly 4-16 (peak 6). Match done 00:30 (20 min): p3 - p4 = -171 [-201, -146] (mean of 4; p3 scores 0.278 in direct games); all four pairs -132 to -196.

## 2026-12-15: Stockfish ladder on scaled_eqc_ctrl/best (estimate_elo.py --upper; runs/elo_ladder_eqc.log)
- New estimate_elo flags: --upper (unanchored Stockfish rungs above Skill 0: skillN, eloN) and --engine-rungs.
- Run: --upper skill1 skill2 skill3 elo1600 skill6 elo2000, engines vs mix0.15 and up, 40 games each, 3-ply; 2,480 games.
- Result: W birth 1589, W learned 1557, B birth 1539, B learned 1563 (CIs about ±70); mean ~1560. Output runs/scaled_eqc_ctrl/best/elo_estimate.json.

## 2026-12-15: code for the fresh 100-gen run (nothing run)
- main.py --config-from RUN: fresh population with RUN's settings (drops run name, length, seeding, held-out ref, sleep, warm-up, selection); dry-checked against scaled_eqc_ctrl: only the fresh-run fields differ.
- pedigree.jsonl per generation (id, parents, fitness, elite, lr per slot; games.jsonl wi/bi index it).
- Behavioural diversity in generations.jsonl: top1_agreement (pairwise share of held-out positions with the same top move), distinct_top1. eqc_ctrl's last population: W 0.89 / 1.38, B 0.91 / 1.29; 33 best nets from different runs: 0.41 / 6.4.
- pgn_export.py: games.jsonl -> PGN (ids/parents from pedigree when present; --every, --per-gen, --gens).

## 2026-12-15: fresh_seed_100 (from scratch)
- `python main.py --config-from runs/scaled_eqc_ctrl --run-name fresh_seed_100 --generations 100 --seed-dir seeds/open16_d8 --seed-fade-gens 50 --lr-warmup-gens 20 --heldout-ref runs/scaled_eqc_ctrl/heldout.npy` (log runs/fresh_seed_100.log). Smoke test (2 gens) passed first: ~110 s/gen, deleted.
- Compare with the initial 100-gen runs (lamarckian_100, lamarckian_scaled_100, scaled_open8_*_100) and later an Elo ladder at gen 100. Random-selection control not yet run.

## 2026-12-15: island model built (nothing run)
- --islands N (consecutive slots; selection, crossover and buffer inheritance inside an island; fitness still vs the whole other side), --migrate-every M (each island's best + its buffer to the next island in a ring, replacing one child), --tournament-size (capped at island size), --elitism (per island).
- Logs: top1_agreement_within / _between, "migrated", island + migrant in pedigree.jsonl.
- Tests: stubbed 12-generation check (parents always from own island, migrants from the previous island's best, migrations every 5); islands=1 reproduces the old code exactly (same RNG draws).

## 2026-12-15: diversity analysis tools
- Logged per generation (new runs): value_spread / value_gap (evaluation disagreement on 2,000 held-out positions; within/between islands with --islands).
- pedigree_analysis.py: surviving founders, top founder share, TMRCA (per island too) from pedigree.jsonl. fresh_seed_100: 3/16 W and 4/16 B founders survive past gen 5; TMRCA 3-10 gens throughout.
- game_style.py: per-colour playstyle over generation bins (capture/check rates, castling, piece-move shares, early queen, promotions; --by-island). fresh_seed_100: castling 10% -> ~78% by gen 30, then style flat; black captures/checks more than white (21.8/12.5% vs 19.4/7.0%).
- pgn_export.py now writes standard promotion SAN (a8=Q; bulletchess gives a8Q).
- fresh_seed_100 ladder: ~1400 at gen 100 (eqc_ctrl ~1520 in the same fit). runs/elo_ladder_fresh100.log

## 2026-12-16: islands_100 (from scratch, island model)
- As fresh_seed_100 plus `--islands 4 --migrate-every 5 --tournament-size 2 --elitism 1` (log runs/islands_100.log). Smoke test (6 gens) passed and was deleted: migration after gen 4, in-island agreement 0.83/0.90 vs between 0.62/0.63 at gen 4; overall agreement 0.69 at gen 5 (fresh_seed_100: 0.76).
- Compare with fresh_seed_100: ladder at gen 100 (~1400), diversity, pedigree, game_style --by-island.
- Result (gen 99, 3.4 h): agreement 0.84/0.86 (in-island 0.88/0.91, between 0.83/0.85) vs fresh 0.94/0.92; weight div ~13/12 vs ~4-5; vgap 0.075/0.054 vs ~0.04; ACPL 111/109 vs 131/109; W fit 0.41 (fresh 0.23). Pedigree: founders 2/2 (fresh 3/4) but whole-side TMRCA 16-31 gens (fresh 4-9); one founder lineage everywhere by gen 40. Style (game_style --by-island): islands indistinguishable; same end style as fresh (castle ~85%, capt ~20%).
- Ladder (pooled with eqc_ctrl + fresh100, elo_estimate_islands100.json): W birth/learned 1413/1468, B 1476/1464, mean ~1455 vs fresh_seed_100 ~1398 and eqc_ctrl ~1518 in same fit. +57 over fresh (mostly white, +89; black +25); per-engine CIs ±55, so suggestive not conclusive.

## Cleanup 2026-12-18
In every run except islands_100/200/300, scaled_eqc_ctrl and fresh_seed_100: deleted `best/*.npz` engine
weights, `checkpoint.pkl`, `positions/` and `champions/` snapshots. Configs, logs, games.jsonl,
generations.jsonl, meta.json and all Elo JSON files are kept. Those runs can no longer be resumed or
re-laddered (scaled_eqc_ctrl's ancestors included, so scaled_eqc_ctrl itself can't be resumed).
