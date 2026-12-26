"""Experiment configuration. One dataclass so every run's settings are logged verbatim."""
from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict

ROOT = os.path.dirname(os.path.abspath(__file__))


@dataclass
class Config:
    # --- run ---
    run_name: str = "baldwinian"
    seed: int = 0
    generations: int = 100
    workers: int = max(1, (os.cpu_count() or 4))
    out_dir: str = os.path.join(ROOT, "runs")

    # --- learning mode (only Baldwinian is implemented for now) ---
    inheritance: str = "baldwinian"        # "baldwinian": offspring inherit birth weights (learned discarded)
                                           # "lamarckian": offspring inherit end-of-life learned weights
    learning: bool = True                  # per-move Stockfish-teacher updates during lifetime
    learn_from_opponent_positions: bool = True  # both engines learn from every ply of their game

    # --- populations / games ---
    pop_size: int = 16                     # per side (white pop, black pop)
    games_per_individual: int = 4          # distinct sampled opponents per generation
    max_plies: int = 150                   # cap; unfinished games adjudicated by Stockfish
    opening_sample_plies: int = 0          # co-evolution games only: for the first N plies each engine
                                           # samples its move from its own policy (softmax(logits/T))
                                           # instead of searching. Benchmarks/Elo games stay deterministic.
    opening_temp: float = 1.0
    adjudicate_cp: int = 300               # |eval| >= this at cap -> win for leader, else draw
    fitness_mode: str = "lifetime"         # "lifetime" (Option A, §3.4). "frozen_eval" not yet built
    acpl_tiebreak: float = 1e-4            # fitness -= acpl * this (tiny tie-break, §3.5)
    # --- fitness measure (all relative to the opposing population; defaults = plain mean W/D/L) ---
    game_score: str = "wdl"                # "wdl": 1 / 0.5 / 0. "graded": checkmate 1/0, stalemate and
                                           # insufficient material 0.5, every other game
                                           # 0.5 + 0.5*tanh(final Stockfish cp / graded_cp_scale)
    graded_cp_scale: float = 400.0
    fitness_sharing: bool = False          # competitive fitness sharing (Rosin & Belew 1997):
                                           # sum_j s_ij / sum_k s_kj over opponents j
    ratings: bool = False                  # persistent Glicko-1 ratings carried across generations
    rating_k: float = 1.0                  # select on r - k*RD (conservative rating)
    rating_drift: float = 30.0             # RD added per generation to survivors (weights change)
    rating_child_rd: float = 100.0         # RD added to the parents' RD for a child (new genome)

    # --- network (NNUE-lite) ---
    acc_size: int = 256
    trunk_size: int = 32
    trunk_layers: int = 1                  # dense layers after the accumulator (2 = acc->32->32->1, §4.2.5)
    policy_head: str = "fromto"            # "fromto": from[64] + to[64] logits;
                                           # "piece_to": from[64] + (moving piece x to)[384] (§4.2.4)
    policy_pair_dim: int = 0               # > 0: add a rank-d pairwise from x to policy term
                                           # (offline/head_lab only for now)
    policy_hidden: int = 0                 # > 0: hidden ReLU policy layer of this width, added to
                                           # the linear head, output zero-initialised (offline only)

    # --- scaling-up options (§4); defaults reproduce the baseline engine ---
    replay_batch: int = 1                  # minibatch per lifetime SGD step: current position + (n-1)
                                           # replayed from this lifetime's buffer (1 = single step)
    replay_capacity: int = 1024            # positions kept per lifetime (oldest dropped)
    replay_inherit: bool = False           # offspring inherit their parents' replay buffers: the
                                           # positions each parent learned from in its life plus what
                                           # it inherited (lineage experience; positions.py)
    inherit_capacity: int = 32768          # inherited buffer size cap (random subsample above it)
    buffer_both_parents: bool = False      # mutation-only children also inherit the buffer of a second
                                           # parent (picked by tournament, for its buffer only); crossover
                                           # children always get both parents' buffers
    optimizer: str = "sgd"                 # lifetime optimiser: "sgd" (grad-norm clipped) or "adam"
                                           # (moments reset at birth, carried between a life's games)
    adam_lr_scale: float = 0.01            # Adam step = LR gene x this (keeps genes in SGD's range)
    qsearch_depth: int = 0                 # capture-only plies searched beyond each 2-ply leaf
    qsearch_k: int = 3                     # captures expanded per quiescence node (MVV-LVA order)

    # --- search ---
    search_plies: int = 2                  # policy-pruned negamax depth (2 = the original search)
    search_algo: str = "batched"           # "batched": whole tree level per MLX call (engine.py).
                                           # "alphabeta": same tree, same move; NumPy alpha-beta with
                                           # TT + iterative deepening (search.py), faster at 3+ plies
    top_k_root: int = 5
    top_k_reply: int = 5
    underpromotion_penalty: float = 5.0    # logit penalty, underpromotions share the queen's logit

    # --- lifetime learning ---
    lr_init_min: float = 1e-3              # learning-rate gene initialised log-uniform in [min, max]
    lr_init_max: float = 3e-2
    lr_bounds: tuple = (1e-5, 0.5)
    fixed_lr: float = 0.0                  # > 0: every individual uses this LR and the LR gene never mutates
    value_cp_scale: float = 400.0          # value target = tanh(cp / scale)
    policy_temp_cp: float = 100.0          # policy target = softmax(multipv cp / temp)
    value_loss_weight: float = 1.0
    policy_loss_weight: float = 1.0
    grad_clip: float = 1.0
    # --- value-policy-plans.md; every default reproduces the runs before it ---
    weight_decay: float = 0.0              # §1a decoupled L2 decay on weights (not biases): each step
                                           # w -= step_lr * weight_decay * w (step_lr includes adam_lr_scale)
    inherit_max_age: int = 0               # §1a sample cap: inherited positions older than this many
                                           # generations are dropped at birth (0 = no limit)
    mirror_prob: float = 0.0               # §1b replayed rows with no castling rights are mirrored
                                           # left-right with this probability (labels unchanged)
    sf_cache: int = 0                      # §1c per-worker Stockfish result cache (entries; 0 = off)
    offline_rows: int = 0                  # policy-data-diversity-plan.md step 4: per ply, label this
                                           # many positions the mover's search considered but did not
                                           # play (children of other root candidates, sampled toward
                                           # high policy rank) and add them to both engines' buffers
                                           # (stored and inherited; no extra optimiser step)
    offline_depth: int = 5                 # Stockfish depth for those labels (own process and cache)
    sleep_steps: int = 0                   # policy-bottleneck-plan.md step 5: before each lifetime, up
                                           # to this many large-batch updates on the inherited buffer
                                           # (after mutation, so fitness reflects the repaired network)
    sleep_batch: int = 256                 # sleep minibatch (policy+value rows)
    sleep_lr: float = 0.0                  # sleep LR, in LR-gene units (x adam_lr_scale); 0 = own gene
    sleep_val: int = 2048                  # buffer positions held back to stop sleep early
    sleep_eval_every: int = 50             # sleep steps between checks on the held-back positions
    sleep_patience: int = 2                # checks without improvement before stopping (best kept);
                                           # 0 = no early stopping: exactly sleep_steps, final weights
    sleep_bias_correct: bool = True        # standard Adam bias correction during sleep (an LR factor)
    sleep_warmup: int = 100                # linear LR warm-up steps (fresh Adam moments without bias
                                           # correction make the first steps too large); no early
                                           # stopping before it ends
    seed_dir: str = ""                     # fresh runs: seed_gen.py output; each individual starts with
                                           # its own disjoint slice of Stockfish-labelled positions from
                                           # random short openings, and the slice's held-out set
                                           # becomes the run's (neutral) heldout.npy
    seed_per_lineage: int = 32768          # seed positions per individual at generation 0
    seed_fade_gens: int = 0                # seed positions an inherited buffer may hold fall linearly
                                           # from seed_per_lineage to 0 over this many generations
                                           # (0 = no fade: just capped at seed_per_lineage)
    heldout_ref: str = ""                  # a second held-out .npy, logged as ref_heldout_* (e.g. the
                                           # best lineage's, to compare fresh runs with it)
    lr_warmup_gens: int = 0                # LR cap rises linearly from lr_warmup_start x lr_bounds[1]
    lr_warmup_start: float = 0.1           # to lr_bounds[1] over the first lr_warmup_gens generations
                                           # (applied to the LR used, the gene is unchanged)
    selection: str = "tournament"          # "random": parents and elites chosen uniformly at random
                                           # (control for what selection contributes)
    sleep_new_gens: int = 0                # 0: sleep on the whole inherited buffer; k: only on its
                                           # positions from the last k generations (the ones the
                                           # lineage has trained on least), so repeated sleeps under
                                           # Lamarckian inheritance don't keep re-fitting old data
    sleep_epochs: float = 0.0              # >0: steps = ceil(epochs x sleep positions / sleep_batch),
                                           # capped by sleep_steps
    value_rows: bool = False               # §2a store the position after each MultiPV move as a
                                           # value-only row (score negated), no extra Stockfish calls
    value_row_margin_cp: float = 150.0     # only moves within this of the best move's score
    value_row_weight: float = 0.5          # value-loss weight of a value-only row (policy rows: 1)
    value_replay_batch: int = 0            # value-only rows added to each minibatch (on top of
                                           # replay_batch, which stays policy+value rows)
    value_inherit_capacity: int = 131072   # inherited value-only buffer cap
    value_head: str = "scalar"             # §3 "scalar": tanh(cp/scale), MSE. "wdl": 3-way softmax
                                           # trained by cross-entropy on Stockfish's WDL; search uses
                                           # P(win) - P(loss). Scalar genomes are converted on resume.
    value_result_lambda: float = 1.0       # §3 stored rows' value target = lambda*SF + (1-lambda)*result
    policy_unlisted_margin_cp: float = 0.0 # §5.2 > 0: moves outside the MultiPV list get the worst
                                           # listed score minus this (0 = hard zeros, the original)
    head_training: str = "joint"           # §5.4 "joint": one loss (weights above). "stopgrad": policy
                                           # heads train on the accumulator but send it no gradient.
                                           # "alternate": a value step then a policy step per update,
                                           # separate Adam moments, policy step LR x policy_lr_scale
    policy_lr_scale: float = 1.0           # policy-head LR = value LR x this (no policy LR gene)
    # --- separate policy learning rate gene ---
    policy_lr_gene: bool = False           # genomes carry a second LR gene, for the policy head
                                           # (Wf, bf, Wt, bt); the "lr" gene then drives the rest
    policy_lr_init_scale: float = 5.0      # policy gene of a genome without one = lr x this
    policy_lr_bounds: tuple = (1e-5, 0.5)
    lr_selection: str = "game"             # how LR genes are selected. "game": they travel with the
                                           # weights of the game-fitness parents (as before).
                                           # "head": each child's value LR gene comes from a
                                           # tournament on held-out value improvement over a
                                           # lifetime, its policy LR gene from one on held-out
                                           # policy improvement; weights still come from game fitness
    # NNUE-style weight clamping, applied after every SGD step, mutation and at birth.
    # 127/64 is the range nnue-pytorch clips hidden layers to so they quantise to int8 (scale 64).
    weight_clip: float = 127 / 64          # W2, w3, Wf, Wt (layers after the accumulator)
    ft_weight_clip: float = 0.0            # W1 (feature transformer); 0 = unclamped, as in NNUE

    # --- teacher (Stockfish) ---
    stockfish_path: str = os.path.join(ROOT, "stockfish", "stockfish")
    sf_depth: int = 8
    sf_multipv: int = 5
    sf_hash_mb: int = 16

    # --- evolution ---
    tournament_size: int = 3
    elitism: int = 2                       # with islands > 1: elites per island
    islands: int = 1                       # >1: each side's population is split into this many islands
                                           # (consecutive slots); selection, crossover and buffer
                                           # inheritance stay inside an island, fitness still comes
                                           # from games against the whole other side
    migrate_every: int = 5                 # islands: every N generations each island's best moves
                                           # (with its buffer) to the next island in a ring, taking
                                           # one child's place there
    crossover_prob: float = 0.5
    crossover_mode: str = "neuron"         # "neuron" | "layer"
    mutation_scale: float = 0.1            # Gaussian sigma as a fraction of each tensor's init std
    lr_mutation_sigma: float = 0.2         # log-normal step on the learning-rate gene
    policy_mutation_scale: float = -1.0    # policy-head tensors (Wf, bf, Wt, bt); < 0: mutation_scale
    log_mutation_effect: bool = False      # per generation: held-out change from mutation vs from
                                           # lifetime learning, and weight-space diversity

    # --- periodic offline retraining ---
    retrain_every: int = 0                 # >0: at the start of every generation divisible by N, train
                                           # one network offline on all stored game positions of the
                                           # lineage (every pos_dir; seed positions excluded) and put it
                                           # into the population; stored positions are then never pruned
    retrain_steps: int = 100000            # Adam steps for that network
    retrain_batch: int = 256
    retrain_lr: float = 0.1                # LR-gene units (x adam_lr_scale), as head_lab --lr
    retrain_init: str = "scratch"          # "scratch": fresh random weights; "best": the fittest elite's
    retrain_gens: int = 0                  # train on the last N generations' positions (0: all)
    retrain_islands: str = "one"           # "one": the network enters one island per side (rotating),
                                           # migration spreads it if it wins; "all": every island
    retrain_eval_every: int = 10000        # steps between held-out checks (logged, not used to stop)
    # loss-weighted replay (head_lab.py offline tests for now): a prio_mix share of each batch is
    # drawn from prio_pool x as many uniform candidates with probability ~ (|value error| + 1e-3)^prio_alpha
    prio_alpha: float = 0.0                # 0: off (uniform replay)
    prio_pool: int = 4
    prio_mix: float = 0.5

    # --- benchmark (§3.1) ---
    benchmark_every: int = 5
    bench_games_random: int = 4
    bench_games_sf0: int = 2
    bench_sf0_nodes: int = 5000

    def to_dict(self):
        return asdict(self)
