# Changes and findings since value-policy-plans.md (to 2026-12-08)

## Code changes (all off by default; defaults verified bit-identical to the old engine)

| Plan § | Change | Flag(s) | Tested in co-evolution? |
|---|---|---|---|
| 1a | Weight decay; age cap on inherited positions | `--weight-decay`, `--inherit-max-age` | no |
| 1b | Left–right mirroring of replayed positions (skipped when castling rights exist) | `--mirror-prob` | no |
| 1c | Stockfish result cache per worker (FEN-keyed) | `--sf-cache` | no |
| 2a | MultiPV value rows: the position after each listed move, with that move's negated score, stored in `gen_NNNNN_v.npy` | `--value-rows`, `--value-row-margin-cp`, `--value-row-weight`, `--value-replay-batch` | offline only |
| 2b | Learning from the opponent's positions | already on before the plan | — |
| 2c / 3 | Raw labels stored (score, WDL, MultiPV moves and scores, game result); targets computed when a row is read, from the current config (`targets.py`) | — | yes (all new runs) |
| 3 | WDL value head, mixed with the game result | `--value-head wdl`, `--value-result-lambda` | no |
| 5.1 | `head_lab.py`: offline comparison of training variants on identical data; held-out top-1 / top-k recall | — | — |
| 5.2 | Policy temperature; probability for moves Stockfish didn't list | `--policy-temp-cp`, `--policy-unlisted-margin-cp` | offline only |
| 5.3 | Loss weights per head | `--value-loss-weight`, `--policy-loss-weight` | offline only |
| 5.4 | Head training modes: joint, stop-gradient, alternating (separate Adam moments for the policy step); a faster policy learning rate | `--head-training`, `--policy-lr-scale` | yes |
| — | A separate policy learning-rate gene, with each head's rate selected on its own held-out improvement | `--policy-lr-gene`, `--lr-selection head`, `--policy-lr-max` | yes |
| 5.6 | Search widths as flags | `--top-k-root`, `--top-k-reply` | yes |
| — | `match.py --sequential N` (early stop); each engine folder keeps its own search depth unless `--search-plies` is given | — | — |

Not done: §4 king-bucket features, §5.5 architecture changes.

## Offline findings (head_lab, 20,000 steps from the gen-550 best engine)

- **Baseline policy quality:** top-1 is 0.28; Stockfish's best move is in the top 3 / 5 / 10 in 52% / 64% / 80% of positions.
- **Duplicates:** about 7% of positions; all 8-ply openings are distinct.
- **Stockfish depth-8 WDL is very drawish** (93.5% draw after 1.e4), so WDL targets would need mixing with game results.
- **The heads don't interfere.** Removing the policy loss doesn't improve value, and the loss weight is irrelevant.
- **Target changes don't help.** Temperature 200 cp gave nothing; unlisted-move probability (margin 100) cost about 2.3 points of top-5.
- **Value rows help value modestly:** 0.1109 against 0.1121.
- **A faster policy learning rate helped offline.** On the policy head only, gains level off at about 10×. Alternating at 5×, which also moves the shared first layer, was best on everything, including value: 0.1106 against 0.1121; top-1 +1.2 points, top-10 +1.6.

## Co-evolution results (30-generation forks plus matched controls; 100-opening matches, average of 4 engines, 95% range)

| Test | Result |
|---|---|
| Root top-k 5 → 10, search only (same weights) | **+34 [+12, +56]** |
| Root top-k 10 fork − control (from gen 550) | **+26 [+7, +47]**, now the default |
| Policy LR gene + per-head selection + alternating − control (from 580) | −11 [−30, +5] |
| Alternating, policy LR fixed at 5×, game selection − control (from 610) | −5 [−23, +17] |
| Control 610 → 640 (no change) | +4 [−15, +22], so progress has stalled |

- **Per-head selection drove the rates down.** The policy rate fell from 5× to about 1–2× the value rate, and white's value rate fell from 0.0042 to 0.0007. One lifetime's held-out improvement (about ±0.0005) is too small and noisy to select on, and big steps score worse in the short run.
- **Alternating updates made each generation about 25–45% slower.**

## Why policy learning has stalled (diagnosis, gen-640 best engines)

- **A lifetime is about 860 updates** (8 games × ~107 plies, learning from both sides' positions), about 23× fewer than the offline test.
- **One lifetime improves held-out policy loss by about 0.0002** (2.6465 → 2.6463); top-5 is unchanged.
- **One mutation (scale 0.02) costs about 0.0005.** Lifetime learning moves the weights only 0.1–0.6× as far as one mutation does, so mutation erases each generation's learning. Held-out policy loss has stayed at 2.65–2.67 for 90 generations.
- **Selection can't reward a higher learning rate,** because the benefit arrives after the games that score the engine. The rates drift down (white 0.0014, black 0.0006).
- **Game length isn't the limit.** Stockfish takes about 25 ms of each ply's ~80 ms. Re-using stored positions is the cheap resource: batch 1024 processes about 2× as many positions per second as batch 64.

## Next steps, cheapest first

1. A fork at `--mutation-scale 0.005`, with a matched control.
2. A floor on the learning-rate gene (about 0.004), or a fixed rate.
3. A "sleep" phase: each new engine trains on its inherited buffer before playing, in large batches with no Stockfish. This needs code.
4. Several replay updates per ply.

## Search-only match, gen-640 engines (same weights; `runs/match_search640.json`)

| Setting | Elo vs current (3-ply, root 10, reply 5) | Search time per move (one process, quiet machine) |
|---|---|---|
| Reply top-k 8 | **+77 [+56, +98]** | 5.8 ms (current: 4.1 ms) |
| 4-ply | **+94 [+77, +113]** | 12.1 ms |
| 4-ply − reply 8 | +17 [−1, +35] | — |

Reply top-k 8 gives about 80% of 4-ply's gain at about a quarter of its extra search time, roughly +10% generation time against about +40% for 4-ply. Search width is now the clearest lever.

## Housekeeping

- `runs/` cut from 14 GB to 3.3 GB. Lineage and the flags for every run are in `runs/RUNS.md`.
- Kept forks: `scaled_topk10_580`, `scaled_ctrl_610`, `scaled_ctrl_640`, `scaled_g8cap_550`.

## Root search over all legal moves (policy-bottleneck-plan.md step 3; `runs/match_rootall640.json`)

| Comparison (gen-640 weights) | Elo |
|---|---|
| root 10 / reply 8 − all root moves / reply 5 | +146 [+125, +168] |
| root 10 / reply 8 − all root moves / reply 8 | +34 [+12, +55] |

Searching every root move is worse. The policy's root filter helps: with ~30 candidates, the
value head's errors win the max more often. A wider reply search helps because it finds
refutations. Forks from here use root 10 / reply 8.

## Per-move (pair) policy head, offline (step 4; `runs/headlab_g8cap_pair.json`, 20,000 steps)

| Variant | Value error | Policy loss change | Top-1 | Top-5 | Top-10 |
|---|---|---|---|---|---|
| current head, joint | 0.1121 | -0.019 | +0.5 | +0.4 | +0.7 |
| alternating 5x | 0.1106 | -0.044 | +1.2 | +1.1 | +1.6 |
| alternating 20x | 0.1117 | -0.049 | +0.5 | +1.5 | +1.7 |
| pair 32, joint | 0.1121 | -0.020 | +0.4 | +0.4 | +0.7 |
| pair 32, alternating 5x | 0.1105 | -0.044 | +1.1 | +1.3 | +1.6 |
| pair 64, alternating 5x | 0.1107 | -0.044 | +0.9 | +1.1 | +1.8 |

- **The pair term adds nothing.** From-square interactions are not what limits the policy.
- **Alternating at 20x is barely better than 5x on policy, and worse on value.** So the policy is not mainly under-trained by learning rate.
- **The policy is far from its floor.** On the held-out set, policy loss for uniform-over-legal is 3.10 nats and the targets' own entropy (the minimum possible) is 1.32. The policy, at 2.65, has removed only about 25% of the removable loss, and 20,000 steps remove about 3% more.
- **Next candidate is the head's depth:** the policy head is linear on the 512 accumulator units, while the value head has two hidden layers. Test a hidden policy layer, added as a residual with zero-initialised output, offline.

## Step 1: cutting weight mutation (`runs/match_mut.json`; 30 generations from gen 640, root 10 / reply 8)

| Comparison | Elo |
|---|---|
| A (mutation 0.005) - control (0.02) | -10 [-30, +8] |
| B (0.005, no policy-head mutation) - control | -7 [-24, +12] |
| A - B | -4 [-22, +14] |

| Per generation, gens 654 / 669 (white / black) | Control | A | B |
|---|---|---|---|
| Policy-loss change from mutation | +0.0002-0.0003 | 0.0000 | 0.0000 |
| Policy-loss change over a lifetime | -0.0002 to -0.0005 | -0.0005 to +0.0002 | -0.0002 to +0.0001 |
| Weight diversity at gen 669 (gen 640: 8.5 / 4.8) | 4.8 / 5.6 | 6.8 / 2.1 | 6.3 / 1.3 |

- **The prediction held for mutation itself:** at 0.005 it does no measurable damage.
- **But the policy still did not improve.** With nothing to repair, a lifetime's learning
  fell to about zero. The control's lifetime learning was mostly repairing its own mutation damage.
- **The held-out set's age is not the cause.** On a fresh held-out set (fork B's gen-669 games,
  which neither the control nor fork A trained on), the control's best engines still improve
  slowly (policy 2.654 -> 2.643 white, 2.617 -> 2.608 black from gen 640 to 670), and fork A's
  improve no faster.
- **Crossover costs nothing measurable** (child minus parents' mean: policy -0.0001).
- **Diversity collapsed in the low-mutation forks** (black 4.8 -> 1.3-2.1).
- **Conclusion:** mutation was not what blocked the policy. Keep 0.02. What limits progress is how little
  each update improves the policy, which the offline tests also show.

## Hidden policy layer, offline (`runs/headlab_g8cap_hidden.json`, 20,000 steps)

| Variant | Value error | Policy loss change | Top-1 | Top-5 | Top-10 |
|---|---|---|---|---|---|
| current head, joint | 0.1121 | -0.019 | +0.5 | +0.4 | +0.7 |
| hidden 128, joint | 0.1121 | -0.021 | +0.4 | +0.5 | +0.7 |
| alternating 5x (earlier run) | 0.1106 | -0.044 | +1.2 | +1.1 | +1.6 |
| hidden 128, alternating 5x | 0.1105 | -0.046 | +1.0 | +1.1 | +1.7 |
| hidden 256, alternating 5x | 0.1105 | -0.046 | +1.3 | +1.4 | +1.7 |

- **Within noise of the linear head.** Three head designs (linear, pair, hidden) learn at the same rate,
  so the head's design is not the limit. That leaves the shared accumulator and input features,
  or the targets themselves.

## Search width at gen 670 (`runs/match_width670.json`; ctrl_670 weights, 60 openings)

| Comparison | Elo |
|---|---|
| reply 10 − reply 8 (root 10) | +20 [-3, +42] |
| reply 12 − reply 8 | **+33 [+14, +54]** |
| reply 12 − reply 10 | +14 [-8, +35] |
| root 8 − root 10 (reply 8) | -19 [-41, +1] |

A wider reply search still helps, with diminishing returns. Narrowing the root to 8 hurts.

## Capacity test from scratch (`runs/headlab_capacity.json`; 440k positions from gens 640-669, batch 256, 30,000 steps; fresh held-out gen-669 set)

| Variant | Best held-out (step 5,000): policy loss / top-10 | Step 30,000: policy loss / top-10 |
|---|---|---|
| accumulator 512 | 2.621 / 0.822 | 2.742 / 0.810 |
| accumulator 1024 | 2.636 / 0.823 | 2.910 / 0.796 |
| accumulator 2048 | 2.658 / 0.816 | 3.095 / 0.786 |
| 512 + hidden policy 256 | 2.622 / 0.824 | 2.753 / 0.807 |

For comparison, the evolved gen-670 engines score 2.643 (white) and 2.608 (black) on the same set.

- **Every variant overfits after about 3 passes over the data.** Held-out loss is lowest at step 5,000 and then rises, and value error rises too (0.117 to 0.128 at 512). Bigger networks overfit sooner and further.
- **A fresh 512 network matches the evolved engines in 5,000 steps.** Training from scratch on only 30 generations' data takes about 2 minutes. So the weights 900 generations produced are no better than this, and the limit is in the data, not in the network or in optimisation.
- **More capacity doesn't help.** The policy is limited by data: how many distinct positions there are and how varied they are. It is not limited by the network's size or design.
- **Consequences:**
  - A wider accumulator would not help.
  - A sleep phase on lineage buffers (~64k positions, far fewer than 440k) would overfit within a few hundred large-batch steps unless it stops early on held-out loss.
  - The useful direction is more diverse labelled positions, plus regularisation (weight decay, mirroring), both of which already exist as flags.

## Data-diversity fork (`runs/match_div.json`; 30 gens from ctrl_670, both at root 10 / reply 12)

Fork `scaled_div_700`: mirroring 0.5, both-parent buffers for every child, 256k buffer cap. Control `scaled_ctrl_700`: unchanged.

**div − ctrl = +50 [+23, +77]** (all four engines positive; two individually significant).

| Best engine, gen 670 → 699 (white / black) | Fork | Control |
|---|---|---|
| Held-out policy loss | 2.637 → 2.618 / 2.597 → 2.587 | 2.637 → 2.630 / 2.596 → 2.601 |
| Held-out top-10 | 0.812 → 0.818 / 0.824 → 0.831 | 0.812 → 0.815 / 0.827 → 0.824 |
| Held-out value | 0.109 → 0.105 / 0.105 → 0.103 | 0.110 → 0.110 / 0.104 → 0.105 |
| Train policy loss at gen 699 (gap to held-out) | 2.584 / 2.575 (0.03 / 0.01) | 2.464 / 2.416 (0.17 / 0.19) |
| Buffer size | 64k → 262k (cap reached at gen ~695) | 64k |
| Parent-buffer overlap | 0.91-0.98 | 0.62-0.76 |

- **First steady held-out policy improvement in co-evolution**, and the memorisation gap all but disappeared (control's gap kept widening).
- **Both-parent buffers probably contributed little:** with big buffers the parents share 91-98% of positions (common ancestry). The likely drivers are the larger cap (each position replayed far less often) and mirroring. Not separated yet.
- **The 256k cap is already full**, so the gain may level off unless the cap rises again.
- Generation times (124 s fork vs 158 s control, run one after another) are dominated by machine slowdown over the session, not by the settings.

## Buffer size beyond 256k (`runs/match_div1m.json`; 30 gens from div_700)

**div1m (1M cap) − div256k = +14 [−14, +43]**: not significant.

| Best engine, gen 700 → 729 (white / black) | 1M cap | 256k cap |
|---|---|---|
| Held-out policy loss | 2.616 → 2.609 / 2.587 → 2.580 | 2.617 → 2.613 / 2.587 → 2.582 |
| Held-out top-10 | 0.818 → 0.821 / 0.831 → 0.832 | 0.819 → 0.819 / 0.829 → 0.833 |
| Buffer size at gen 729 | ~475k / ~500k (never full) | 262k |
| Parent-buffer overlap | 0.99 | 0.64–0.83 |

- **The gain from bigger buffers is mostly spent at 256k.** The 1M fork's policy improves slightly faster, but by much less than in the div_700 step, and with no clear Elo gain. Cost was the same: ~13.5 ms per update, ~0.7 GB per run.
- **At a 1M cap, the lineage buffers are essentially the whole population's history (overlap 0.99).** Keeping buffers within lineages no longer limits the data. Further gains need *more newly labelled positions* (plan steps 2 and 4), not longer retention.
- Policy improvement is slowing in both runs (about −0.005 per 30 gens, against −0.019 in div_700).

## Cheaper labels (policy-data-diversity-plan.md step 2; `runs/headlab_depth_d*.log`)

Same ~150k positions (div_730 gens 720-729) labelled at each depth; fresh 512 networks, 6,000 steps at batch 256; held-out = gen 719 at depth 8.

| Label depth | Labelling time, 11 generations (10 workers) | Held-out policy loss | Top-1 | Top-5 | Top-10 | Best value error |
|---|---|---|---|---|---|---|
| 8 | 217 s | 2.722 | 0.243 | 0.592 | 0.770 | 0.143 |
| 6 | 88 s (2.5× cheaper) | 2.732 | 0.225 | 0.591 | 0.769 | 0.147 |
| 5 | 63 s (3.4×) | 2.735 | 0.229 | 0.589 | 0.767 | 0.149 |
| 4 | 47 s (4.6×) | 2.734 | 0.228 | 0.590 | 0.768 | 0.143 |

- **Top-5 and top-10 are within 0.3 points at every depth**, inside the plan's 0.5-point rule. Top-1 is 1.4-1.8 points lower below depth 8.
- **Caveat:** all four networks were still improving at step 6,000 (best point = last point), so this compares learning speed, not the converged level.

## Attribution of the div fork's gain (`runs/match_buf.json`; all from ctrl_670, reply 12)

| Comparison | Elo |
|---|---|
| buf (256k cap only) − ctrl | +21 [+3, +41] |
| div (256k + mirroring + both-parent buffers) − buf | +22 [+1, +43] |
| div − ctrl | +44 [+21, +66] |

| Best engine, gen 670 → 699 (white / black) | buf | div | ctrl |
|---|---|---|---|
| Held-out policy loss | 2.637 → 2.631 / 2.595 → 2.590 | 2.637 → 2.618 / 2.597 → 2.587 | 2.637 → 2.630 / 2.596 → 2.601 |
| Train − held-out policy gap | 0.12 / 0.08 | 0.03 / 0.01 | 0.17 / 0.19 |
| Buffer at gen 699 | 192k / 230k (not full) | 262k (full) | 64k |

- **The gain splits about evenly:** about half from the larger cap, half from mirroring + both-parent buffers.
- **The held-out policy improvement came almost entirely from the second half.** Buffer-only improved the policy no more than the control did.
- **Both-parent buffers also make buffers grow faster:** buf's buffers were still below the cap at gen 699. So the two remaining changes are still not fully separated.

## Off-line positions (policy-data-diversity-plan.md step 4; `runs/match_off.json`; 30 gens from div_730)

Fork `scaled_off_760`: 2 positions per ply from the mover's non-played root candidates, labelled at depth 5 (~27k extra rows per generation, ~2.8× the stored positions; 31% of Stockfish time). Control `scaled_div_760`: unchanged.

**off − ctrl = −19 [−43, +4]** (white birth −75 [−121, −28]; the other three within noise).

| Best engine at gen 759 (white / black) | Fork | Control |
|---|---|---|
| Held-out policy loss | 2.615 / 2.571 | 2.613 / 2.576 |
| Held-out top-10 | 0.820 / 0.835 | 0.820 / 0.833 |
| Held-out value | 0.108 / 0.104 | 0.103 / 0.102 |
| Train policy loss | 2.573 / 2.524 (falling) | 2.594 / 2.564 (flat) |

- **No gain.** Policy is unchanged, value slightly worse, Elo leaning negative.
- **Why, most likely:**
  - **The buffer cap.** The 256k cap was already full, so the extra rows only make the buffer turn over ~3× faster. Each buffer holds the same number of positions, just covering fewer generations.
  - **Correlated, shifted positions.** The extra rows are close siblings of played positions, and many come after a weaker move, so they don't match the game positions the held-out set measures.
  - **Labels.** Depth-5 labels have lower top-1.
- **Combined with the 1M-cap result:** once memorisation was removed (gap ~0.03), more or longer-kept positions stopped helping. The likely limit now is the number of updates (~860 per lifetime), not the data.

## Sleep phase, offline (`runs/sleeplab_div760.log`; div_760's gen-760 children, 3 per side, run's held-out set)

First attempt: every variant stopped at 100 steps with no change. Fresh Adam moments without bias correction make the first steps too large, so the loss on the held-back buffer positions rises for ~20 steps and only recovers after ~300. Fixed with a linear LR warm-up (`--sleep-warmup`) and no early stopping during it.

| Variant (LR in gene units) | Steps | s / individual | Held-out policy change | Value change | Top-1 change |
|---|---|---|---|---|---|
| 0.005, batch 256 | ~1,200 | 46 | −0.0037 | −0.0004 | +0.26 pts |
| 0.02, batch 256 | 500 (stopped) | 20 | 0 | 0 | 0 |
| 0.05, batch 256 | 500 (stopped) | 20 | 0 | 0 | 0 |
| **0.02, batch 1024** | ~830 | 86 | **−0.0114** | **−0.0023** | +0.19 pts |

- **White children at 0.02 / batch 1024: −0.020 to −0.022 policy and −0.003 to −0.006 value after 1,000 steps (still improving).** One sleep equals the whole div_700 fork's 30-generation policy gain, and ~40× one lifetime's learning. So the number of updates was the limit.
- **Black children mostly stopped after 500 steps with no gain.** Their held-back loss had not recovered from the warm-up bump by the third check; the one black child that ran 1,000 steps gained −0.008. Patience or warm-up is too short for them.
- **Cost:** ~0.1 s per batch-1024 step. 1,000 steps for all 32 individuals on 10 workers is ~320 s per generation, about 3× a generation now.

### Sleep, offline tests 2-3 (`runs/sleeplab2_div760.log`, `runs/sleeplab3_div760.log`; same 6 children, batch 1024)

- **Bias correction** (`--sleep-bias-correct`, default on) removes the dependence on warm-up (warm-up 0 vs 50 identical), but gives about the same gain as the uncorrected version at a slightly higher LR; the early loss rise remains (any step ~40× the lifetime's disturbs the tuned weights first).
- **Early stopping on held-back buffer positions is the wrong signal.** Those positions were trained on by the ancestors (black fits them at 2.539 vs 2.577 on the true held-out set), so their loss barely moves while held-out loss improves; all black children stopped with no change. Fixed-length sleep (`--sleep-patience 0`) instead:

| Fixed sleep, LR 0.05, batch 1024 | s / individual | Policy change, white | Policy change, black | Value change (mean) | Top-10 (mean) |
|---|---|---|---|---|---|
| 300 steps | 41 | −0.004 to −0.007 | **+0.002** (worse) | +0.0003 | −0.2 pts |
| 600 steps | 82 | −0.013 to −0.015 | −0.001 to −0.004 | −0.0014 | +0.1 pts |
| 1,000 steps | 120 | **−0.018 to −0.021** | **−0.006 to −0.008** | −0.0023 | +0.2 pts |

- **Short sleeps are harmful** (net damage at 300 steps for black); the gain needs ~600+ steps.
- **Cost of 1,000 steps:** ~120 s per individual with 10 in parallel → ~400-480 s per generation for 32 individuals, ~4-5× the current ~110 s. Top-1 changes are noisy per individual (±1.5 pts).

## 2026-12-14: sleep fork scaled_sleep_790 (interim, before the equal-compute match)
- 30 gens from div_760, 1,000-step sleep per child (lr 0.05, batch 1024, fixed length). Wall-clock 22,811 s (6.3 h); sleep ~640 s/gen, not the 400-480 s estimated.
- Only the first sleep helped: held-out policy dp -0.0123 at gen 760 (matches the offline test). Every later sleep made held-out policy slightly worse (+0.001 to +0.004 per gen).
- Overfitting accumulates under Lamarckian inheritance: children inherit slept weights and nearly the same 256k buffer, so each gen adds ~4 more epochs over the same positions. Training value loss 0.093 -> 0.053 while held-out value went 0.099 -> 0.106 (W) / 0.100 (B); held-out policy 2.59/2.56 at gen 760 -> 2.61/2.59 at gen 789 (worse than div_760's start, 2.61/2.58).
- Weight-space diversity 4.5 -> ~30; lifetime learning then repairs the damage (life dp -0.003/-0.006 vs -0.0001/-0.0005 in the control).
- Control at gen 857 (98 gens, same budget not yet used): held-out p 2.59/2.57, v 0.100/0.102, already better than the fork.
- The offline test measured one sleep on unslept networks, so it could not show this.

## 2026-12-14: equal-compute result (runs/match_sleep_eqc.json)
- Control scaled_eqc_ctrl ran 174 gens (760-933) in the sleep fork's 22,811 s.
- **sleep - ctrl: -85 [-107, -65] (mean of 4)**; white_birth -149, white_learned -93, black_birth -53, black_learned -43 [-91, +5]. Sleep scores 0.381 in 800 direct games.
- Even at equal generations sleep was not ahead: control gen 789 held-out p 2.60/2.58, v 0.102/0.102 vs sleep 2.61/2.59, 0.106/0.100.
- Control kept improving: gen 933 held-out p 2.56/2.57, v 0.094/0.101 (white policy 2.56 is the best yet); white LR gene drifted up (0.0005 -> 0.004 around gen 900 -> 0.0011).
- Conclusion: whole-buffer 1,000-step sleep at lr 0.05 is rejected. Any further sleep variant must stop the accumulation (sleep on new positions only, ~1 epoch, lower lr / weight decay, early stopping on never-trained positions).

## 2026-12-14: new-positions sleep, offline (runs/sleeplab_new_eqc*.json)
- eqc_ctrl gen-934 children, 5 per side, fixed length. Buffers hold ~1.3k positions from the last gen, ~9k from the last 5.
- Sleep LR 0.01-0.05 (gene units), batch 256: every variant fits the new positions (val dloss -0.003 to -0.020) but worsens held-out policy, +0.003 to +0.039 (lr 0.05 worst; top-10 -1.1 pts).
- Sleep LR 0.0005-0.002, or own gene at batch 64: held-out value -0.0006 to -0.0009, policy -0.0002 to +0.0002, top-1/top-10 within ±0.2 pts. Negligible: about one lifetime's gain.
- Conclusion: a new-positions sleep is harmful at high LR and adds nothing measurable at low LR; it is just a few % more lifetime training. No fork. Sleep phase shelved; new data per generation is the limit.

## 2026-12-14: Stockfish depth 6, label agreement by position type (label_agreement.py; runs/label_agreement_eqc.json)
- 3,000 positions from eqc_ctrl's last generation, reference depth 16, MultiPV 5, 10 Stockfish in parallel.
- Cost per call: d6 10.4 ms, d8 17.3, d12 135, d16 1340. d6 is only 1.7x cheaper than d8 under load (not 2.5x).
- Stockfish is ~21% of generation worker time (14.7k calls x 16 ms of ~1,140 worker-s), so d6 would save ~7% of a generation: ~0.6 extra games per individual, not 8 -> 12.
- vs d16, d6 is uniformly a bit worse than d8 (best-move agreement 0.504 vs 0.543; ref best in top 5 0.873 vs 0.895; value MAE 0.059 vs 0.049; policy TV 0.339 vs 0.299). Same ratio in quiet (31%), captures (60%) and check (9%) positions.
- Sharp positions (ref best/second > 150 cp, 12%): d6 errs most there: |value err| > 0.3 in 10.2% vs 6.4% (d8) and 0.6% (d12); both d6 and d8 biased pessimistic for the side to move (-0.054 / -0.032).
- Hybrid d6 / d8 on check, capture available or large d6 gap: "capture available" covers 60% of positions, so 71% go to d8 and the hybrid costs more than plain d8 (22.7 ms). Not useful.
- Conclusion: no depth-6 fork. Keep depth 8. Labels are cheap relative to search + learning (~79% of time).

## 2026-12-15: 4-ply search on the current best (runs/match_p4_eqc.json)
- scaled_eqc_ctrl/best at 3 plies vs the same weights at 4 plies (root 10, reply 12, qsearch 2), 100 openings, 1,600 games.
- p4 - p3 = +171 [+146, +201] (mean of 4); every pair is +132 to +196, and p4 has slightly lower ACPL.
- On 2026-12-07 (sinh400, root top-5) the gain was -35 n.s., and on 2026-12-08 (ctrl_640) it was +94. Better policy ordering lets the extra ply pay off more and more.
- Cost (bench_plies.py, 2,000 positions from eqc_ctrl's last gen, 10 workers in parallel, runs/scaled_eqc_ctrl/bench_plies.json): 3-ply 15.1 ms/move (median 14.1, p90 27.5), 4-ply 61.6 (median 55.9, p90 113) = 4.07x. Search is ~31% of generation worker time (15,251 plies x 23.5 ms in-run of ~1,140 worker-s), so training at 4 plies would make a generation ~2x longer. Playing at 4 plies costs nothing in training: train at 3, play and measure at 4.
- Seeds for fresh runs: seeds/open16_d8 (1,048,576 + 10,000 held-out; 24% eval-rejected, 555k duplicates dropped; 117 min).


## 2026-12-15: absolute Elo of scaled_eqc_ctrl/best (Stockfish ladder extended above Skill 0)
- Ladder anchored at Skill 0 = 1320 as before. New rungs, fitted (not fixed): skill1 1578, skill2 1732, skill3 1795, skill6 2125; UCI_Elo 1600 fits at 1736 and UCI_Elo 2000 at 1954, so our scale agrees with Stockfish's own calibration to within ~140.
- Engines at 3 ply: W birth 1589 [1522, 1659], W learned 1557, B birth 1539, B learned 1563 -> ~1560. They beat Skill 0 about 31-8 and score ~50% against Skill 1.
- With the 4-ply gain (+171) the same weights are ~1730. Gain since sinh400 (~1209, 2026-12-07): ~+350 at 3 ply. The match-chain estimate (1550-1700) overstated it slightly.
- Learned weights ≈ birth weights (no lifetime gain at this level).
- 4-ply on the ladder (runs/scaled_eqc_ctrl/best/elo_estimate_4ply.json, 1,120 games, pooled with the 3-ply ladder): W birth 1678, W learned 1652, B birth 1631, B learned 1589 -> mean ~1640, vs ~1550 for 3-ply in the same fit = +89 against Stockfish opponents. The head-to-head match said +171: depth gains against a copy of yourself overstate gains against other opponents by about half.

## 2026-12-15: fresh_seed_100 (from scratch, seeds + LR warm-up, best settings; 3.2 h)
- Diversity collapses within ~20 generations: top-1 agreement 0.39 (gen 0) -> 0.76 (5) -> 0.88/0.84 (20) -> 0.93/0.90 (60) -> 0.94/0.92 (99); weight spread 85 -> ~4-5 by gen 20 (the same level as the 930-gen lineage).
- Seed held-out policy CE 2.91 -> 2.53 by gen 20, flat from ~gen 30 (2.54/2.50 at 99). Reference held-out (eqc_ctrl's game positions) still falling slowly: p 3.19 -> 2.73/2.65, v 0.56 -> 0.118/0.113 (eqc_ctrl gen 933: p ~2.56, v ~0.094/0.101).
- ACPL 374 -> ~150 by gen 15 -> 131/109 at gen 99 (the old 100-gen runs plateaued at ~230-250). Bench vs Skill 0 (2 games each): 50-100% from gen ~40.
- White fell behind from gen ~30 (white fitness 0.54 -> 0.23; white LR 0.0003 vs black 0.0007-0.002), as in earlier runs.
- fresh_seed_100 ancestry (pedigree_analysis.py): only 3/16 white and 4/16 black founders have descendants after 5 generations; the whole side descends from one individual 3-10 generations back throughout. Evaluation disagreement (value_gap) at the end: ~0.04 (eqc_ctrl 0.03), about a tenth of the value error vs Stockfish (rmse ~0.3).
- Playstyle (game_style.py, after the 8 random plies): castling 10% -> 45% (gens 10-19) -> ~78%; early-queen moves ~57% throughout; from gen ~30 style is flat; black plays more forcing chess than white (captures 21.8% vs 19.4%, checks 12.5% vs 7.0% of moves) as black came to dominate.
- Ladder (runs/fresh_seed_100/best/elo_estimate_fresh100.json, pooled with eqc_ctrl's ladder): fresh_seed_100 gen 100 at 3 ply: W birth 1386, W learned 1326, B birth 1430, B learned 1469 -> ~1400; eqc_ctrl in the same fit ~1520 (-25 vs its own fit). The fresh run reaches within ~120 Elo of the 930-generation lineage in 100 generations (3.2 h); the early 100-gen runs were ~400-650 (Baldwinian far lower).

## Island model vs single population, 100 gens from scratch (2026-12-16)
4 islands x 4/side, k=2, 1 elite/island, ring migration every 5 gens, otherwise identical to fresh_seed_100. Islands kept ~3x the weight spread and lower move agreement (0.85 vs 0.93), and deep family-tree branches (TMRCA 16-31 vs 4-9 gens), though founder count still collapsed to 2/side via migration. No island-specific playstyles emerged. Ladder: ~1455 vs ~1398 (+57, mainly white), still below the 930-gen eqc_ctrl (~1518). Modest, plausible gain; would need a repeat seed to confirm.
