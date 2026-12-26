# Co-Evolutionary Chess Engine: Design Plan

## 1. The Idea

### What this project is
A chess engine trained by **competitive co-evolution**. Two populations, white engines and black engines, evolve against each other. Each engine is a small neural network with a **policy head** (which move to play) and a **value head** (how good a position is). During its lifetime, each engine also **learns after every move** from Stockfish, which acts as its teacher.

### Why a policy + value network
A heuristic engine scores positions with hand-written rules (material, mobility, king safety) and searches deeply to make up for how shallow its judgement is. The goal here is the opposite: an engine that *understands* chess more, where good moves and good positions are recognised from learned patterns rather than worked out by brute force.

- The **value head** learns an internal sense of who is winning and why.
- The **policy head** learns which moves are worth considering, an intuition that prunes the search before it starts.
- Together they let a very shallow search play sensible chess, because most of the knowledge lives in the network rather than in the search.

### Why teacher–student with Stockfish
Stockfish is effectively ground truth at the level this engine will reach. Using it as a teacher gives:

- **An anchor.** Co-evolution alone is relative: an engine is only "good" compared with its current opponents, and the whole system can drift, cycle, or settle into mediocre play that happens to beat other mediocre play. Stockfish's evaluations are a fixed reference point that keeps lifetime learning pointed at real chess strength.
- **A dense learning signal.** A game result is one bit of information after ~80 moves. A Stockfish evaluation is a precise target at *every* move, for every position the engine actually reaches.
- **Targets for both heads.** The value head learns from Stockfish's eval; the policy head learns from Stockfish's ranking of candidate moves (MultiPV).

### Why co-evolution + Baldwinian learning
- **Co-evolution** supplies a stream of opponents that keeps changing, and so a curriculum that grows with the engines, putting each population under pressure to beat whatever the other side has become.
- **Per-move (within-lifetime) learning** helps on rugged, shifting fitness landscapes. An individual whose genome lands *near* a good solution can learn its way the rest of the distance, so selection rewards genomes that are good *starting points for learning* rather than only genomes that are already good. When the landscape keeps moving (because opponents keep evolving), lifetime learning lets individuals adapt within a generation instead of waiting for selection.
- **Baldwinian, not Lamarckian.** Offspring inherit the **genome** (weights at birth), not the weights learned during the parent's life. Learning guides selection; it doesn't write itself directly into the genome. Over time, useful learned behaviour may become built into the genome itself (the Baldwin effect), and seeing whether that happens is one of the main things to watch for.

### Division of roles (the core design decision)
| Signal | Source | Used for |
|---|---|---|
| **Evolutionary fitness** | Game results vs. the opposing population | Selection: who becomes a parent |
| **Lifetime learning** | Stockfish evals + MultiPV, every move | Gradient updates to policy and value heads during a lifetime |

Keeping these separate is what makes the system genuinely co-evolutionary. If fitness were "maximise Stockfish's eval", every individual would be scored against a fixed oracle, and the opponents would only decide which positions came up, so there would be no arms race. Stockfish anchors *learning*; the opponents drive *selection*.

---

## 2. Architecture

### Main loop
1. Create the initial white and black populations (random genomes).
2. For each generation:
   - Pair engines across populations. Each plays **4–6 sampled opponents**.
   - During every game, each engine updates its weights **after every move** using Stockfish.
   - Compute fitness from game results.
   - Select parents, apply elitism, crossover and mutation → next generation.
3. Repeat for ~100 generations (adjust once one generation has been timed).
4. Every ~5 generations, run the **benchmark** (see §3.1).

### Engine (one class per individual)
- **Genome:** initial network weights + **learning rate** (evolvable).
- **Board:** `bulletchess` (C-backed, fast move generation and legality).
- **Network: "NNUE-lite"**, an NNUE-shaped network with a small input space (see §2.1).
  - **Input:** 768 sparse features (12 piece types × 64 squares) from the **side-to-move's perspective** (board flipped for black), plus castling bits. Only ~32 features are active per position.
  - **Accumulator layer:** 128–256 units, clipped ReLU. Its output is a sum of the active input rows, so it can be updated incrementally later.
  - **Trunk:** 1 small dense layer (e.g. 32–64 units) on top of the accumulator.
  - **Policy head:** from-square (64) + to-square (64) logits off the accumulator, illegal moves masked. Avoids a 4096-wide output dominating the parameter count.
  - **Value head:** single scalar in [-1, 1] (tanh), compared against Stockfish's centipawn eval squashed to [-1, 1] (e.g. `tanh(cp / 400)`).

  ```
  768 sparse inputs (side-to-move perspective)
          ↓
  accumulator (128–256, clipped ReLU)   ← incrementally updatable
          ↓                    ↓
  small dense → value     policy head (from/to squares)
  ```
- **Move selection:** policy-pruned 2-ply lookahead (3-ply only if timing allows), scored by the value head (§3.3).
- **Per-move update:**
  - Value head regresses toward Stockfish's eval of the current position.
  - Policy head is trained toward Stockfish's MultiPV move preferences (e.g. a softmax over the top-N moves' evals).
  - Stockfish runs at **fixed depth or node count** (not time), so targets are consistent from run to run.

### 2.1 Why NNUE-lite rather than full NNUE
Stockfish's NNUE is fast because of **incremental accumulator updates** (a move changes a few input features, so only a few rows are added or subtracted) combined with **quantised integer SIMD code** in C++. That pays off when a deep alpha-beta search evaluates millions of positions per second.

Full NNUE is a poor fit here:
- **Little speed benefit:** a policy-pruned 2-ply search evaluates ~125 leaves per move, Stockfish's teacher calls are the bottleneck, and in Python the interpreter overhead would swamp the gain from incremental updates.
- **Genome size:** king-relative inputs (HalfKP/HalfKA) mean tens of thousands of features and millions of first-layer weights. Mutation and crossover work poorly in spaces that large, and each weight would get much less learning in a single lifetime.
- **Value-only:** NNUE has no policy head.
- **Quantisation versus learning:** integer weights don't work with per-move gradient updates, so a float copy would be needed, which removes the efficiency anyway.

What's borrowed from NNUE:
- **Perspective encoding:** each engine always sees "my pieces vs. their pieces", which generalises better.
- **Sparse first layer:** the forward pass is a sum of ~32 rows, and per-move gradients touch only those rows.
- **Upgrade path:** if ported to Java with deeper search, incremental accumulator updates can be added to this exact architecture without retraining.
- **Crossover unit:** each accumulator neuron (its input-weight column plus outgoing weights) is a natural unit for neuron-level crossover (§3.2).

### Evolution Manager
- Manages each generation: pairing, game scheduling, ranking.
- **Selection:** tournament selection (suits relative fitness).
- **Elitism:** carry a few of the best genomes into the next generation, as **genomes at birth**, which re-learn from scratch (§3.1).
- **Crossover:** neuron-level or layer/head-level (§3.2).
- **Mutation:** Gaussian noise on weights; mutate the learning-rate gene as well.

---

## 3. Practical Changes and Decisions

### 3.1 Elitism and progress tracking
- **Elitism** keeps good solutions from being lost through crossover and mutation. It does **not** prevent co-evolutionary cycling (A beats B, B adapts, A forgets how to beat the old B).
- **Baldwinian detail:** elites carry over their *birth* weights, not their learned weights. Copying learned weights would make elitism quietly Lamarckian.
- **Benchmark tracking (required):** relative fitness can't show absolute improvement. Every ~5 generations, play the current best engines against fixed opponents:
  - Stockfish at `Skill Level 0`
  - a random mover
  - frozen copies of generation-0 champions

  This curve is the real measure of progress and the one to report.
- *Optional later:* a hall of fame (archive of past champions used as extra opponents during evaluation) if cycling shows up in the benchmark curve.

### 3.2 Crossover on network weights
Naive weight averaging or splicing is often destructive: hidden neuron *i* in one parent may do a different job from neuron *i* in the other (the competing-conventions problem).
- Cross over **whole neurons**: a hidden unit's incoming and outgoing weights come from the same parent. With the NNUE-lite network, each accumulator unit is the natural crossover unit.
- Or cross over **whole layers/heads**: trunk from one parent, value head from the other.
- Mutation remains the main source of variation.
- **Log child vs. parent fitness.** If children are consistently worse, crossover is hurting.

### 3.3 Lookahead cost
~35 legal moves per position means a full 3-ply search is ~43,000 leaf evaluations per move, which is MCTS-level cost again.
- **Prune with the policy head:** expand only the top-k moves per ply. k=5, 3 ply → 125 leaves.
- **Batch leaf evaluations** into one forward pass per move.
- Start at **2 ply**; move to 3 only if timing allows.

### 3.4 Lifetime learning and fitness timing
Weights change during a lifetime, so an individual's later games benefit from its earlier ones. Choose deliberately:
- **Option A:** fitness = results summed over the whole lifetime → rewards *learning speed*.
- **Option B:** fitness = a few evaluation games at the end with learning frozen → rewards *what was learned*.

Both are valid, but they test different hypotheses.

### 3.5 Game logistics
- **Games per individual:** 4–6 opponents. A single pairing gives very noisy fitness.
- **Game length cap:** 100–150 plies; adjudicate unfinished games with Stockfish's eval (weak engines shuffle pieces for a long time).
- **Fitness alternative / tie-break:** average centipawn loss on the engine's *own* moves (so it isn't credited for the opponent's blunders).

### 3.6 Compute budget (Mac M4 Air)
- Stockfish is the bottleneck: one thread per process, one persistent process per core, fixed depth 6–8 or fixed nodes.
- Starting point: **16–24 individuals per side**, 4–6 games each.
- **Time one full generation first**, then scale population size and games per individual to fit.
- Network: PyTorch (MPS backend) or Apple MLX. At this size, CPU may be just as fast; benchmark both.

### 3.7 Tooling
- **bulletchess** for board representation and move generation. Its wheels appear to target Python 3.13, so match your Python version.
- If bulletchess has no UCI/engine wrapper, use **python-chess's `chess.engine`** only for Stockfish calls, passing positions across as FEN.
- Port to Java later (e.g. `chesslib` for bitboard move generation) only once the idea works and deeper search is needed.

---

## 4. Scaling Up (after the baseline works)

### 4.1 The real limit: learning per lifetime
Under Baldwinian inheritance every engine re-learns from its birth weights. With 4–6 games of ~60 moves, a lifetime is only ~300 gradient updates, which isn't enough to fill a larger network's capacity. Nothing learned carries forward except through selection. Before growing the network, increase lifetime learning:
- **Replay buffer within a lifetime:** store the positions seen (with their Stockfish labels) and take a small minibatch step after each move instead of a single update. Costs no extra Stockfish calls.
- **More teacher positions:** also label some positions reached by moves the lookahead considered but didn't play.
- **Longer lifetimes:** more games per individual, fewer individuals.

### 4.2 Growing the network (roughly best value first)
1. **Widen the accumulator** (256 → 512 → 1024). Inputs are sparse, so cost ≈ ~32 active features × width.
2. **Better input features:** cut-down king-relative inputs. Group the king's square into 4–8 buckets (mirrored left to right), with a separate set of piece-square weights per bucket. Most of HalfKP's benefit at a fraction of its size.
3. **Output buckets by game phase:** a few small value heads selected by piece count (opening / middlegame / endgame).
4. **Better policy head:** from/to scores can't express "this piece to that square", because the to-square score ignores which piece moved. Score each legal move directly, e.g. a small layer over `[accumulator ‖ piece ‖ from ‖ to]`, or the dot product of from- and to-square embeddings. A better policy also improves the policy-pruned search.
5. **One more small dense layer** after the accumulator (e.g. 32 → 32 → 1, as in NNUE). Deeper gives diminishing returns and noisier per-move learning.

Avoid convolutional networks and transformers: too expensive per move, and genomes too large to evolve.

### 4.3 Evolving larger genomes
- **Scale mutation strength per layer** (e.g. σ ∝ 1/√fan-in) so wide layers aren't swamped by noise.
- **Start small and widen during the run** using Net2Net-style widening (copy existing neurons with added noise, which preserves behaviour). Early generations stay cheap; capacity arrives when it's useful.

### 4.4 Search improvements
3 ply with top-k pruning (k=5 → 125 leaves) is affordable, but these probably help more:
- **Quiescence search:** at the leaves, keep searching captures (and checks) until the position is quiet. Fixes the horizon effect, the biggest weakness of a 2–3 ply search, cheaply.
- **Alpha-beta with policy move ordering** instead of a fixed top-k: good ordering cuts off most branches, so the search can be wider at the same cost.
- **Iterative deepening with a transposition table** under a fixed node budget: reuses work between depths and gives every engine the same compute per move, keeping comparisons fair.

### 4.5 Suggested order
1. Replay buffer
2. Quiescence search
3. Accumulator → 512
4. King buckets or the per-move policy head
5. Extra dense layers (last)

Time a generation after each change. Stockfish calls and search depth will dominate long before the network size does.

---

## 5. Experiments and Baselines
Without baselines you can't say whether the Baldwinian learning helped.

| Run | Learning | Inheritance | Purpose |
|---|---|---|---|
| **Main** | Per-move, Stockfish teacher | Baldwinian | The hypothesis |
| **No learning** | None | Genome only | Pure neuroevolution baseline |
| **Lamarckian** | Per-move, Stockfish teacher | Learned weights | Compare inheritance modes |

### What to measure
- Benchmark win/draw/loss and centipawn loss vs. fixed opponents (§3.1)
- Fitness distributions per generation, for both populations
- **Evolved learning rate over time:** a falling learning rate alongside steady performance suggests assimilation (the Baldwin effect)
- **Birth-weight performance** (engine with learning disabled) vs. post-learning performance across generations: a shrinking gap is evidence of the Baldwin effect
- Child vs. parent fitness (crossover health)
- Balance between the white and black populations (watch for one side dominating)

---

## 6. Resources
- **Chess Programming Wiki** (chessprogramming.org): bitboards, move generation, alpha-beta, UCI, perft.
- **bulletchess docs** (zedeckj.github.io/bulletchess) and **python-chess `chess.engine`** docs.
- David, Koppel & Netanyahu, *Genetic Algorithms for Evolving Computer Chess Programs* (2014): mentor-assisted evolution then co-evolution.
- Fogel et al., *A Self-Learning Evolutionary Chess Program* (2004); Chellapilla & Fogel's Blondie24 (checkers).
- Rosin & Belew, *New Methods for Competitive Coevolution* (1997): hall of fame, opponent sampling.
- Hinton & Nowlan, *How Learning Can Guide Evolution* (1987).
- Ackley & Littman, *Interactions Between Learning and Evolution* (1991).
- Stockfish NNUE documentation and the Chess Programming Wiki's NNUE page: accumulators, incremental updates, perspective encoding.

*Paper titles and years were cited from memory. Verify them before referencing.*