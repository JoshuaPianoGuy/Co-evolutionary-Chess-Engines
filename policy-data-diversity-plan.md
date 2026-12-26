# Policy Data Diversity: Plan (2026-12-09)

## 1. Diagnosis

### 1.1 The policy is limited by data, not capacity
Fresh networks trained on ~440k positions from gens 640–669 and tested on a held-out set:

| Network | Best (step 5k): policy loss / top-10 | End (step 30k) |
|---|---|---|
| Accumulator 512 | 2.621 / 0.822 | 2.742 / 0.810 |
| Accumulator 1024 | 2.636 / 0.823 | 2.910 / 0.796 |
| Accumulator 2048 | 2.658 / 0.816 | 3.095 / 0.786 |
| 512 + hidden policy layer | 2.622 / 0.824 | 2.753 / 0.807 |
| Evolved gen-670 (white / black) | 2.643 / 2.608 (loss) | — |

- A fresh 512 network matches 900 generations of evolution in ~5,000 steps.
- Every network starts memorising after ~3 passes over the data; larger networks memorise sooner.
- The pair-head and hidden-layer results agree: **the limit is the number and variety of distinct labelled positions.**

### 1.2 The binding constraint is per-lineage data
- The fresh network needed **~440k** positions from the *whole population* to match the evolved engines.
- Each lineage trains on **~64k**, about a seventh of that.
- Keeping buffers within lineages (no population-wide pool) is a deliberate design choice, and it is exactly what limits the policy. The goal is to get **more distinct labelled positions into each lineage without pooling**.

### 1.3 Ruled out
- **Wider accumulator / more layers:** worse (§1.1).
- **Sleep phase on the current buffer:** would memorise 64k positions within a few hundred large-batch steps; any gain is capped by the same data limit.
- **Labelled master games:** outside data, which breaks the rule that everything comes from co-evolution.
- **A pool shared across lineages:** excluded by design.

### 1.4 Ready to adopt
- **Reply top-k 12** is the only search change that is clearly better. Root stays at 10 (8 is worse).

---

## 2. Plan

| Step | Change | Extra distinct positions | Cost | Code |
|---|---|---|---|---|
| 1 | Mirroring, weight decay, 256k buffer with no age cap, reply 12 | moderate | none at runtime | flags only |
| 2 | Lower-depth labels (offline test) | enables step 4 | head_lab run | none |
| 3 | Buffer inheritance from both parents | up to ~2× per lineage | none at runtime | ~20 lines |
| 4 | Label positions just off the game line | ~2–4× per lifetime | same Stockfish budget if step 2 holds | small |
| 5 | Branched starts from lineage positions | new middlegame / endgame coverage | none extra | moderate |
| 6 | Temperature sampling past the opening | more varied trajectories | fitness noise | small |
| 7 | *(Optional)* self-generated policy targets | policy labels for value-only rows | none | small |

### Step 1: Turn on what already exists

**Justification.** Mirroring and weight decay are implemented but untested in co-evolution. Mirroring produces genuinely new positions, and weight decay directly delays the memorising seen after ~3 passes. Under Lamarckian + cultural inheritance, ancestors' positions are the lineage's own experience, so the age cap throws away valid data. Duplicates are only ~7%, so a larger buffer holds mostly new positions.

**Details.**
- Fork `ctrl_670` with:
  - `--mirror-prob` (e.g. 0.5)
  - `--weight-decay` (start ~1e-4; tune in head_lab if needed)
  - buffer capacity 256k per lineage, `--inherit-max-age` off
  - reply top-k 12
- Matched control: `ctrl_670` with reply 8 and current settings.
- Memory: at ~100 B per row (int16 feature indices + labels), 32 lineages × 256k ≈ 800 MB. Check this fits alongside the Stockfish workers on the Air.
- *Optional:* split into two forks (search change vs. data changes) to attribute the gains.

**Success criterion.** Held-out policy top-10 rises above the evolved engines' current level and the train–held-out gap shrinks; Elo beats the control.

### Step 2: Test whether cheaper labels are good enough (offline)

**Justification.** Depth 12 vs 8 made no difference, so label quality isn't the limit. If depth 5–6 labels train a policy nearly as well, each Stockfish call gets several times cheaper, and the savings can buy more labelled positions (step 4).

**Details.**
- Relabel a fixed set of positions (e.g. 100–200k) at depths 5, 6 and 8, MultiPV 5.
- head_lab: train fresh 512 networks on each label set and evaluate on the **same depth-8-labelled held-out set**. Compare the best-point policy loss and top-1 / top-5 / top-10.
- Record the average Stockfish time per call at each depth on the Air.

**Decision rule.** If depth 5 or 6 is within ~0.5 points of top-10 of depth 8, adopt it for the extra labels in step 4 (and consider it for all labels).

### Step 3: Inherit the buffer from both parents

**Justification.** A child's buffer currently comes from one parent. Inheriting from both parents doubles the distinct positions a child starts with, and over a few generations each lineage's buffer includes several ancestral lines. This stays inside the purity rule: it is **vertical** cultural transmission (parents to offspring), not **oblique** transmission from unrelated individuals, which is where a shared pool would begin.

**Details.**
- At reproduction, the child's buffer = the union of both parents' buffers, deduplicated by Zobrist hash, then cut to capacity (keep the most recent, or sample evenly from each parent).
- This works even if the child's **weights** come from one parent (mutation-only reproduction): choose a second parent by the same selection method for its buffer alone.
- Log the number of distinct positions per lineage buffer each generation, and the overlap between the two parents' buffers. As lineages converge under selection, overlap will rise and the benefit will shrink.

**Success criterion.** More distinct positions per buffer, better held-out top-10 than step 1 alone.

### Step 4: Label positions just off the game line

**Justification.** Every ply, the search already reaches positions the game never plays: the root's top-10 children and their replies. They're positions the engine itself considered, so labelling them stays within its own experience. They spread the data *around* the game line instead of only *along* it, which is the kind of variety the policy lacks.

**Details.**
- Each ply, sample 1–3 positions the search visited (e.g. children of non-chosen root moves, weighted toward high policy probability so they're realistic).
- Label them with Stockfish at the depth chosen in step 2 (MultiPV 5): full policy + value rows.
- Use the Stockfish cache, since sibling positions repeat across games.
- Mark these rows with a type flag so their effect can be measured separately; optionally weight them a little below positions actually played.
- Budget: aim to keep total Stockfish time per ply roughly unchanged (e.g. one depth-8 call + two depth-5 calls instead of one depth-8 call), and time a generation to confirm.

**Success criterion.** 2–4× labelled policy rows per lifetime at a similar cost per generation; held-out top-10 improves beyond step 3.

### Step 5: Branch games from the lineage's own past positions

**Justification.** Every game re-walks the opening, while the policy is likely weakest in less-visited middlegames and endgames. Starting some games from positions the lineage has already reached (the restart idea from Go-Explore) spends playing time where new data is most valuable, using only the lineage's own experience.

**Details.**
- **Start positions:** sample from the white engine's lineage buffer (or alternate between the two engines' buffers each game), favouring positions that are:
  - rarely visited (few near-duplicates), or
  - high in held-out policy loss.
  
  Restrict to positions where it is the right side to move for the colour populations, and to a reasonable evaluation range (e.g. |eval| < 200 cp) so games stay competitive.
- **Mix:** e.g. half normal games and half branched games, so opening play doesn't go stale.
- **Fitness adjustment:** a start position isn't balanced, so score each game as
  ```
  fitness = game_score − expected_score(start)
  ```
  where `expected_score(start)` comes from Stockfish's WDL (or a logistic of the cp eval) at the start position. Engines are credited for improving on the starting position, not for being handed a winning one. Both engines play from the same start, so the comparison stays fair.
- Cap branched games at a shorter length (e.g. 60–80 plies) and adjudicate with Stockfish, to keep the cost per game down.

**Success criterion.** Wider spread of game phases in the buffer (log a piece-count histogram); held-out top-10 improves, especially on middlegame and endgame positions; Elo against the benchmark doesn't fall (watch for weaker opening play).

### Step 6: Temperature sampling past the opening

**Justification.** Move choice is near-greedy after ply 8, so trajectories concentrate along a few lines. Sampling with a temperature for longer produces more distinct positions per game.

**Details.**
- Sample the move from softmax(search scores / T) for the first 20–30 plies, applied **to both sides equally**.
- Keep T low (choices close to greedy). Check that fitness rankings stay stable by playing duplicate matches with T on vs. off.
- Step 5 gives similar variety with less fitness noise, so try it first and treat this step as an alternative or complement.

### Step 7 (optional): Self-generated policy targets

**Justification.** The MultiPV value rows have value labels but no policy label. The engine's own search scores at those positions could serve as a weak policy target at no Stockfish cost.

**Caveats.**
- AlphaZero-flavoured: the engine partly teaches itself, which moves away from Stockfish as the anchor.
- With a mediocre value head, it risks reinforcing the engine's own mistakes.
- Use a small weight (e.g. 0.1–0.2 of Stockfish-labelled rows), and only try it after steps 1–5.

---

## 3. Measurement
Log per generation, per population:
- held-out policy loss, top-1 / top-5 / top-10; held-out value loss
- the gap between training and held-out loss (memorising)
- **distinct positions per lineage buffer** (Zobrist hashes), and the duplicate rate
- distribution of game phases in the buffer (piece-count histogram)
- source mix of rows (played / off-line / branched / mirrored)
- Stockfish time per ply and time per generation

Use a **fixed held-out set** (e.g. positions from gens 640–669 that no run trains on) so all forks are compared on identical positions.

## 4. Experiment protocol
- Fork each variant from `ctrl_670` with a matched control, 30 generations.
- One change per fork where practical, added in plan order, keeping what works.
- 100-opening paired matches (colours swapped), averaged over 4 engines, 95% ranges, `match.py --sequential` for early stopping.

## 5. Order
1. **Step 1** fork, and **step 2** offline in parallel.
2. **Step 3** (both-parent buffers).
3. **Step 4** if step 2 shows cheaper labels hold up.
4. **Step 5**, then step 6 only if more variety is still needed.
5. Step 7 last, if at all.