# Co-Evolutionary Chess Engine: Next Steps

## 1. Free, small changes

### 1a. Regularisation (targets the overfitting gap)
- L2 weight decay on all layers.
- Cap how many times any buffer row can be sampled.
- Policy targets: a softmax temperature, not near-one-hot targets (see §5).

### 1b. Left–right mirroring
- Valid only when **no castling rights remain**. The label is unchanged.
- Apply it **at sampling time** using a precomputed 768-entry index lookup table, so it needs no extra storage.
- For policy rows, mirror the move targets with a 64-entry square map.

### 1c. Stockfish result cache
- At a fixed depth with one thread and the hash cleared per call, Stockfish is close to deterministic.
- Cache `{zobrist_hash → (multipv scores, moves, wdl)}` for the whole run.
- It saves calls on repeated openings and common positions, and doesn't change what is learned.

---

## 2. More value data from existing Stockfish calls

### 2a. MultiPV value rows (~5× value data)
- Each Stockfish call already scores 5 candidate moves. Each score is the value of **the position after that move**.
- Push the move, encode the position (~36 sparse indices), pop the move, and store the result as a **value-only** row.
- **Negate the score**: after the move it's the other side to move.
- Non-best scores are less precise. Down-weight them, or keep only moves within ~150 cp of the best.

### 2b. Own-game cross-colour rows (~2× data, pure)
- Every game contains positions with both sides to move. With side-to-move perspective encoding, a white engine can train on the black-to-move positions **from its own games**.
- The labels already exist: the opponent's Stockfish calls scored those positions in the same game.
- These rows include policy targets, so they help both heads.
- Optionally weight them slightly lower than the engine's own-move rows.

### 2c. Storage and compute
- Store rows as **int16 feature indices + label + weight + type flag (value-only / value+policy)**, about 80–100 bytes per row.
- Keep the **minibatch size and steps per move unchanged**. The pool you sample from grows, not the training compute.
- **Buffer size:** rows now arrive 5–10× faster, so a 64k buffer turns over 5–10× faster and the inherited buffer holds less history. Try **128k–256k** per lineage. At ~100 B/row, 32 lineages × 256k is about 800 MB, so check memory on the Air.

---

## 3. Better value targets

- **WDL targets:** enable `UCI_ShowWDL` in Stockfish (free). Predict win/draw/loss probabilities with a 3-way softmax instead of one scalar.
- **Mix in game results:** `target = λ·SF + (1 − λ)·game_result`, with λ ≈ 0.7–0.9. The game result is the engine's own experience, so this stays pure.
- **Keep a scalar for search:** E = P(win) − P(loss), or P(win) + ½·P(draw).

---

## 4. King-bucket input features

- Piece features relative to the king's square, grouped into **4–8 king buckets** (mirrored left to right). The ~36 active features per position stay the same, so search speed is roughly unchanged.
- **Factorise:** each bucket's weights = shared base weights + a bucket-specific offset, with the offsets **initialised to zero**. A new bucket starts out behaving exactly like the current network and only specialises as data arrives. This greatly reduces the extra data needed.
- With Lamarckian inheritance, the factorised form also lets existing lineages **convert without losing what they've learned**: copy the current first-layer weights into the shared base.
- Do this **after steps 2–3**, once there's enough data.

---

## 5. The policy problem

Steps 1–4 mostly help the **value head**, the engine's sense of *how good a position is*. Only the cross-colour rows, mirroring and king buckets (through the shared trunk) also feed the policy. The policy, *which moves are worth considering*, needs its own fixes.

### 5.1 Diagnose before changing anything
Held-out cross-entropy in nats is hard to interpret. Add:
- **Top-1 accuracy:** how often the policy's top move is Stockfish's best move.
- **Top-k recall:** how often Stockfish's best move is in the policy's top *k* (*k* = the pruning width). **This is the metric that matters for search.** If the best move is regularly pruned away, the search can't find it however good the value head is.

### 5.2 Target design (likely a big part of the 2.6 nats)
- **What do moves outside the top 5 get?** If they are hard zeros, the target is badly incomplete: the network is penalised for spreading probability over moves Stockfish never scored. Options:
  - assign unlisted moves a small shared probability mass, or
  - give them a score of the 5th-best score minus a margin, then apply the softmax.
- **Temperature:** targets = softmax(cp / T). If T is too low, the targets are near one-hot, which makes them noisy and over-confident. If it is too high, they are uninformative. Try T ≈ 100–200 cp and tune it on held-out top-k recall.
- **Mate scores:** clip them to a large finite cp value before the softmax.

### 5.3 Loss balance between the heads
The policy loss (~2.6 nats, cross-entropy) and the value loss (~0.1, MSE) are on very different scales. The policy's gradients likely **dominate the shared trunk**, so the value head may be competing for capacity against a noisy policy signal.
- Weight the losses: `L = L_value + β·L_policy`, with β chosen so the two contribute comparable gradient magnitudes. Start around β ≈ 0.05–0.2 and tune.
- Check by comparing the **gradient norm in the trunk** from each loss.

### 5.4 Training the heads separately: options
| Option | How | Cost | When it's worth it |
|---|---|---|---|
| **A. Joint, rebalanced** | One loss with weight β (§5.3) | None | Try first |
| **B. Stop-gradient policy** | The policy head trains on the trunk's features, but its gradients don't flow into the trunk; only the value loss shapes the trunk | None | If the value head is the priority and the joint test shows interference |
| **C. Alternating updates** | Value step, then policy step, each with its own optimiser and learning rate | Small | If the two heads need very different learning rates |
| **D. Separate networks** | Independent value and policy networks | ~2× compute and genome size, no shared representation | Only if A–C all fail |

**Test for interference:** fork a checkpoint and train (i) value-only and (ii) joint on identical data. If held-out value loss is clearly worse in the joint run, the policy is hurting the value head, so go to B. If not, stay with A.

### 5.5 Architecture
- Separate from-square and to-square scores can't express "this piece to that square". Score each legal move directly, e.g. a small layer over `[accumulator ‖ piece ‖ from ‖ to]`, or the dot product of a from-square embedding and a to-square embedding.
- Do this **after** fixing the targets (§5.2). Otherwise you can't tell whether a gain came from the architecture or the targets.

### 5.6 Reduce search's dependence on the policy
- Replace the fixed top-k pruning with **alpha-beta using policy move ordering**. A weak policy then only costs speed (worse ordering), not correctness (missing the best move).
- Add **quiescence search** on captures, so the value head is only trusted in quiet positions.

---

## 6. Experiment protocol (keeps compute down)
- **Fork from a recent checkpoint** (e.g. generation ~540) and run each variant for 20–30 generations. Don't retrain from scratch.
- **One change per fork**, so the gains can be attributed.
- **Paired openings** in benchmark matches: each opening is played twice with colours swapped. This cuts the noise in Elo estimates substantially.
- Report **Elo ± a confidence interval**, and use an SPRT-style stopping rule so clear results end early.
- Log per head: held-out loss, top-1 accuracy, top-k recall, and the train/held-out gap.

## 7. Order
1. Regularisation, mirroring, Stockfish cache (§1)
2. Policy diagnostics and target fixes, plus loss balance (§5.1–5.3)
3. MultiPV value rows + own-game cross-colour rows, with a larger buffer (§2)
4. WDL targets + game-result mixing (§3)
5. Interference test → choose a head-training option (§5.4)
6. King buckets with factorisation (§4)
7. Per-move policy head, then alpha-beta + quiescence (§5.5–5.6)