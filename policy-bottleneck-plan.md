# Policy Bottleneck: Diagnosis and Plan (2026-12-08)

## 1. Diagnosis

The policy head is the main limit on playing strength: it decides which moves the search considers. The gen-640 numbers point to **two separate problems**.

### 1.1 Mutation erases lifetime learning
| Quantity | Effect on held-out policy loss |
|---|---|
| One lifetime of learning (~860 updates) | improves it by ~0.0002 |
| One mutation (σ = 0.02) | worsens it by ~0.0005 |

Lifetime learning moves the weights only 0.1–0.6× as far as one mutation. Under Lamarckian inheritance, each generation's learning is passed on and then undone by mutation, so held-out policy loss has stayed at 2.65–2.67 for 90 generations.

### 1.2 Selection can't reward a higher learning rate
The benefit of a higher learning rate arrives *after* the games that score the engine, while bigger steps score slightly worse in the short run. With per-head selection the rates drifted down (white value rate 0.0042 → 0.0007; policy rate from 5× to ~1–2× the value rate). One lifetime's held-out improvement (~±0.0005) is too small and noisy to select on.

### 1.3 The policy also hits a ceiling from its design
The offline head_lab run used 20,000 steps, ~23× a lifetime, with **no mutation**. It still gave only +1.2 points of top-1 and +1.6 of top-10. With ample updates and nothing undoing them, the policy hardly improves. Fixing mutation will unblock learning, but probably won't raise this ceiling on its own. The likely causes are the head's design (from/to scores can't express "this piece to that square") or the capacity of the shared trunk.

### 1.4 What is *not* the limit
- **Game length:** Stockfish takes ~25 ms of each ~80 ms ply. Longer or more games add little (8 vs 4 games: +22 Elo).
- **Label quality:** Stockfish depth 12 vs 8 made no difference.
- **Interference between heads:** removing the policy loss doesn't improve the value head.
- **Target shape:** temperature and probability for unlisted moves didn't help.

### 1.5 Current policy quality (gen 550)
Top-1 is 0.28; Stockfish's best move is in the top 3 / 5 / 10 in 52% / 64% / 80% of positions. With root top-k = 10, the best move is pruned from the root search in **~20% of positions**.

---

## 2. Plan

| Step | Change | Targets | Cost | Code needed |
|---|---|---|---|---|
| 1 | Cut weight mutation | 1.1 | flags + fork | none |
| 2 | Fix learning rates | 1.2 | flags + fork | none / trivial |
| 3 | Root search over all legal moves | 1.5 | search-only match | none |
| 4 | Per-move policy head (offline) | 1.3 | head_lab run | small |
| 5 | Sleep phase after mutation | 1.1, 1.3 | fork | moderate |

### Step 1: Cut weight mutation, especially on the policy

**Justification.** Near a trained optimum, the loss is roughly quadratic, so the expected damage from Gaussian noise grows with σ². Going from σ = 0.02 to 0.005 should cut the damage per mutation by about 16×:

> 0.0005 / 16 ≈ **0.00003** per mutation, against ~0.0002 gained per lifetime, so learning wins by about 6×.

That is a concrete, testable prediction.

Going further: under Lamarckian inheritance, gradient descent does nearly all of the weight optimisation, so weight mutation mostly adds noise. Mutating only the hyperparameter genes, while selection decides which learned networks get copied, is the structure of **Population Based Training** (Jaderberg et al., 2017): exploit by copying the better individuals' weights, explore by perturbing the hyperparameters. It remains co-evolution, because selection still comes from games against the opposing population.

**Details.**
- Fork A: `--mutation-scale 0.005` (all weights).
- Fork B: zero mutation on the policy-head weights, 0.005 elsewhere (needs a per-head mutation-scale flag if one doesn't exist).
- Both against a matched control from the same checkpoint (gen 640), 30 generations, 100-opening paired matches.
- **Log per generation:** held-out policy loss, top-5 / top-10 recall, and the loss change from mutation vs. from lifetime learning, so the prediction above can be checked directly.

**Success criterion.** Held-out policy loss trends down across generations (it has been flat for 90), and match Elo beats the control.

**Risk.** With less mutation there's less exploration, so diversity could collapse. Track weight-space diversity (e.g. mean pairwise L2 distance between individuals' weights) and the spread of fitness within each population.

### Step 2: Fix the learning rates

**Justification.** Selection systematically pushes the learning rates down (§1.2), which is the opposite of what offline tests show helps. Offline, a 5× policy rate with alternating updates was best on every metric, including value (0.1106 vs 0.1121; top-1 +1.2, top-10 +1.6).

**Details.**
- Remove the learning-rate genes from selection: fixed value rate at the pre-drift level (~0.004), policy rate 5× with alternating updates.
- Alternative if alternating updates are too slow (25–45% per generation): joint updates with a separate policy learning rate of 5×. Test both in head_lab first if unsure.
- *Later, optional:* restore learning-rate evolution with **credit by lineage**, scoring a rate gene by how well its descendants do over the next few generations rather than by the individual's own games (as PBT does).

**Success criterion.** The rates stay where they're set, and held-out policy loss improves faster than in the step-1 fork alone.

### Step 3: Search every legal move at the root (search-only test)

**Justification.** Root top-k 5 → 10 gave **+34 Elo [+12, +56]** with identical weights, and the best move is still pruned in ~20% of positions at k = 10. The root is where pruning the best move costs the most. Searching every legal move at the root (~30) removes the policy's influence there while keeping replies pruned.

**Details.**
- Search-only match of the gen-640 engines: `--top-k-root` = all legal moves vs. 10, with the current reply width. Run alongside the pending `match_search640.json` match.
- Measure time per move as well as Elo, so the cost is known.
- If the gain is clear, also test **quiescence search** on captures at the leaves, so the value head is only trusted in quiet positions.

**Success criterion.** A clear Elo gain at an acceptable cost per generation.

### Step 4: Per-move policy head (offline first)

**Justification.** §1.3 suggests a design ceiling. Separate from-square and to-square scores can't represent interactions such as "knight from g1 to f3 is good, but bishop to f3 is not". Scoring each legal move directly gives the head the capacity to represent that.

**Details.**
- Add a pairwise term:
  ```
  logit(move) = from_score + to_score + pair_score(move)
  ```
  with `pair_score` as either
  - the dot product of a from-square embedding and a to-square embedding, both computed from the accumulator (e.g. 32-dim each), or
  - a small layer over `[accumulator ‖ piece type ‖ from ‖ to]`.
- **Zero-initialise** `pair_score`'s output layer, so existing lineages start out behaving exactly as they do now and keep their learned weights (important under Lamarckian inheritance).
- Cost: evaluated only for the ~30 legal moves per position, which is small next to the accumulator.
- **Offline test:** head_lab, 20,000 steps, same data and seed as the baseline. Compare held-out top-1, top-5 and top-10.

**Decision rule.**
- Clearly better than the current head (well above +1.6 top-10) → add it to co-evolution.
- No better → the ceiling lies in the targets or in the shared trunk's capacity; next test a wider accumulator in head_lab.

### Step 5: Sleep phase after mutation

**Justification.**
- The policy needs many more updates than a lifetime gives (~860 vs. the 20k used offline).
- Replaying stored positions is the cheap resource: batch 1024 processes ~2× as many positions per second as batch 64, and needs no Stockfish.
- Cultural inheritance means each child already has a buffer to train on.
- **Placement matters:** sleeping *after* mutation lets the network repair the mutation's damage before its games are scored, so fitness reflects ability after the repair. This also makes any remaining weight mutation much less harmful.

**Details.**
- Generation cycle: **reproduce → mutate → sleep → play**.
- Sleep: 1,000–3,000 steps at batch 1024 on the inherited buffer, both heads, alternating or joint as chosen in step 2.
- **Overfitting guards** (there's already a gap between training and held-out loss):
  - weight decay;
  - hold out ~5% of the buffer and stop early when held-out loss stops improving;
  - the larger buffer from the MultiPV value rows helps.
- Time the sleep phase as a fraction of the generation, and choose the step count so it stays under ~20–30%.
- This makes "several replay updates per ply" largely redundant: sleep does the same job at much better batch efficiency.

**Success criterion.** Held-out policy loss drops each generation by much more than ~0.0002, and Elo beats a control with the same mutation settings.

**Research note.** Sleep-like consolidation of experience between lifetimes is a learning-and-evolution mechanism in its own right, worth a paragraph in the write-up.

---

## 3. Experiment protocol
- Fork every variant from the same checkpoint (gen 640) with a matched control, 30 generations.
- One change per fork, applied in plan order, keeping each change that works.
- 100-opening paired matches (colours swapped), averaged over 4 engines, with 95% ranges; use `match.py --sequential` for early stopping.
- Log per generation, per population:
  - held-out policy loss, top-1, top-5, top-10
  - held-out value loss
  - change in loss from mutation vs. from learning (vs. from sleep, once step 5 is in)
  - learning rates (if still evolving) and weight-space diversity
  - time per generation

## 4. Order and dependencies
1. **Step 1** (mutation forks) and **step 3** (search-only match) in parallel: no code needed.
2. **Step 2** on top of the better step-1 fork.
3. **Step 4** offline while steps 1–2 run.
4. **Step 5** once the mutation and rate settings are fixed, so its effect can be attributed.