# Fresh Runs: Buffer Seeding, Depth 6 and Controls

2026-12-14

## Buffer seeding

Seed each fresh run's buffers with Stockfish-labelled positions from random short openings. How the positions are generated decides both how well the seed works and what "fresh" means in the write-up.

| Generator | Realism | Purity | Verdict |
| --- | --- | --- | --- |
| Fully random-move games | Poor: both sides hang pieces, extreme evals | Highest | Positions that never occur in real play; the policy learns from the wrong distribution |
| Stockfish self-play | High | Lowest: the population starts from the teacher's own play, a soft form of imitation | Muddies the research claim |
| Random short openings (k random legal moves from the start, k ≈ 0–16, keep positions with \|eval\| < 300 cp) | Reasonable: openings and early middlegames | Good: Stockfish only labels positions, never chooses them | Recommended |

Random short openings fit the "Stockfish is the teacher" framing: it grades positions but doesn't steer what the engines see. For more middlegame coverage, extend some openings by a few plies chosen at random from Stockfish's top few moves at low depth. Keep that share small and document it.

Practical details:

- **Generate once, save to disk, reuse for every fresh run.** All runs then start identically, which fair comparison needs.
- **Give each lineage its own disjoint slice** (e.g. 32k positions each), not the same set, so lineages start out diverse. Smaller mutation has already collapsed diversity once.
- **Cost:** about 1M positions at depth 8 (~25 ms each) is ~7 CPU-hours, roughly an hour across 8 cores. A one-off.
- **Tag seed rows.** Real games push them out of the buffer, so they act as scaffolding without permanently shaping the data. Log when they've gone.
- **Add the learning-rate warm-up as well.** A lower learning-rate cap that rises as buffers fill guards against Adam overfitting the first few hundred real positions, the mechanism behind black dominating when runs started from empty buffers.

## Stockfish depth 6

Depth 6 makes labels about 2.5× cheaper, but it may mislabel tactical positions. The offline test can't rule that out: a top-10 average within 0.3 points can hide **systematic** errors where depth 6 hits the horizon, and systematic errors are worse than random ones because the network learns them consistently.

1. **Check label agreement by position type.** Relabel the held-out set at depths 6, 8 and 12. Compare best-move agreement and value error, split into:
    - quiet positions
    - positions with captures available
    - positions in check
    - positions where the top MultiPV moves' scores differ widely

    If depth 6 matches depth 8 everywhere except tactical positions, that shows where the risk lies.
2. **Use a hybrid depth if needed.** Depth 6 by default; depth 8 when the position is in check, has a capture available, or shows a large gap between the best and second-best line. Most of the saving remains and the risky cases are covered.
3. **Judge the fork at equal compute.** Compare depth 6 + 12 games against depth 8 + 8 games. The case for depth 6 is the extra data it pays for.

An alternative is to limit Stockfish by **nodes** instead of depth: cost per call becomes predictable, and complex positions automatically get relatively more search.

## Controls to add before the fresh runs

**A random-selection control.** Changes to evolution itself have added nothing since the early runs, and smaller mutation collapsed diversity. Mutation now seems to maintain diversity, while the gains come from learning, data and search. A co-evolution claim needs to show what selection contributes. Run one fresh-run variant with random parent selection and everything else unchanged. A clearly worse result is evidence that evolution matters; no difference is an important finding in itself.

**A neutral held-out set.** `heldout.npy` comes from scaled_eqc_ctrl's own games, so it slightly favours what that lineage learned to play. Keep it, and also hold out a slice of the seed generator's positions, which no run trains on and no lineage produced. Report results on both.

## Order

1. Build the seed generator and label ~1M positions (one-off), splitting off the neutral held-out slice.
2. Run the depth 6 / 8 / 12 label-agreement check (offline, quick).
3. Run the depth-6 equal-compute fork and the 4-ply search-only match in parallel (~3 hours).
4. Start the fresh runs: best config + seeds + warm-up, plus the random-selection control.