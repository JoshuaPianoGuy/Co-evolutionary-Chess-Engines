# Co-evolutionary Chess Engines

**Version 1.0.0** (see [Versioning](#versioning))

Two populations of small neural-network chess engines, one for White and one for Black, evolve
against each other. Each engine also learns during its lifetime from Stockfish's labels of the
positions it plays. This README covers:

- [Setup](#setup)
- [What is and isn't in the repository](#what-is-and-isnt-in-the-repository)
- [Running the GUI](#running-the-gui)
- [Training runs](#training-runs) and their [parameters](#training-parameters)
- [Offline retraining](#offline-retraining)
- [Rating engines (Elo ladder)](#rating-engines-elo-ladder)
- [How the current configuration was reached](#how-the-current-configuration-was-reached)
- [Versioning](#versioning)
- [References](#references)

The honours paper this project builds on is
`How Within-Lifetime Learning Affects Evolution`, which was the my ALife paper on the interaction between learning and evolution. Although the chess engines differ from the Baldwinian learning dynamics, the idea came from how within-lifetime learning is more useful when the selection signal is not obvious, which is expected in co-evolution as landscapes constantly change. Older design notes are in
`plan.md`, `structure.md` and the other `*-plan.md` files. The full log of past runs and results
is in `runs/RUNS.md`.

---

## Setup

- **Python:** 3.15, with a virtual environment in `.venv`. The packages and versions are in
  `requirements.txt` (`mlx`, `numpy`, `bulletchess`, `matplotlib`). MLX makes it Apple Silicon
  only.
- **Stockfish 19:** built from source, at `stockfish/stockfish`. The path is set in `config.py`
  (`stockfish_path`). The `stockfish/` folder isn't in the repository, so clone and build it.
- **Seed positions:** only needed for a fresh run (generation 0). `seeds/open16_d8` isn't in the
  repository (about 760 MB); regenerate it with `seed_gen.py`. It takes a while, since Stockfish
  labels about a million positions.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# Stockfish 19, built for Apple Silicon and copied to stockfish/stockfish:
git clone --branch sf_19 --depth 1 https://github.com/official-stockfish/Stockfish.git stockfish
(cd stockfish/src && make -j build ARCH=apple-silicon) && cp stockfish/src/stockfish stockfish/stockfish

# Seed positions for fresh runs (defaults reproduce seeds/open16_d8):
.venv/bin/python seed_gen.py --out seeds/open16_d8
```

The GUI and the Elo ladder only need Python and Stockfish.

---

## What is and isn't in the repository

`.gitignore` keeps the source code, the paper, the notes and the small files the commands below
rely on, and leaves out the bulky outputs (the full set is about 12 GB).

**Kept:**

| Path | Why |
|---|---|
| `*.py`, `requirements.txt` | Source code and package versions. |
| `README.md`, `*.md`, the paper PDF | Documentation, design notes and the honours paper. |
| `runs/RUNS.md` | Log of every run and result. |
| `runs/queue_*.sh` and the other `runs/*.sh` | The exact commands used for runs and ladders. |
| `runs/*/config.json` | Every run's settings, so `--config-from` works and runs can be reproduced. |
| `runs/*/best/meta.json` | Search settings of each run's best engines. |
| `runs/**/elo_estimate*.json` | Every Elo result, including the calibration games. New ladders pool these with `--pool`. |
| `runs/scaled_eqc_ctrl/heldout.npy` | The fixed held-out positions used by `head_lab.py` and `--heldout-ref`. |
| Weights in `runs/offline_a512/best`, `runs/islands_400_retrain/best`, `runs/retrained_isl400/g300/best`, `runs/retrained_isl400/g350/best` | The four engines the GUI plays (about 43 MB). |

**Left out** (and how to get it back):

| Path | Get it back by |
|---|---|
| `.venv/`, `__pycache__/` | `pip install -r requirements.txt`; Python recreates the cache. |
| `stockfish/` | Building Stockfish 19 (above). |
| `seeds/` | `seed_gen.py` (above). |
| `games/` | Games saved by the GUI and `diagnose_blunders.py`; created when needed. |
| Everything else in `runs/` | Rerunning: weights of other runs, `checkpoint.pkl`, `positions/`, `champions/`, `games.jsonl`, `generations.jsonl`, `pedigree.jsonl`, logs. |

Because checkpoints and stored positions aren't kept, a fresh clone can't `--resume` a run or
retrain on old positions (`head_lab.py`, `--retrain-every`). Those need the original `runs/`
folders. A fresh run (`--config-from`), the GUI and new Elo ladders all work from a clone.

All commands below are run from the project folder, with `.venv/bin/python`.

---

## Running the GUI

```bash
.venv/bin/python play_gui.py              # opens http://127.0.0.1:8765 in your browser
.venv/bin/python play_gui.py --no-browser --port 9000 --sf-depth 16
```

| Option | Default | What it does |
|---|---|---|
| `--port` | 8765 | Port for the local server. |
| `--no-browser` | off | Don't open the browser automatically. |
| `--sf-depth` | 14 | Stockfish depth used for the analysis. Higher is slower but more accurate. |

Stop the server with Ctrl+C, or `pkill -f play_gui.py` if it runs in the background. It uses
only the Python standard library and runs on your machine; nothing is sent anywhere.

### The engines

Only the four best engines are listed. They all use learned weights, and each can play either
colour. Elo is anchored at Stockfish Skill 0 = 1320, ±50:

| Engine | Files | Elo at 6 ply (White / Black) | Elo at 3 ply |
|---|---|---|---|
| Offline network | `runs/offline_a512/best` | 1990 / 1922 | 1663 / 1625 |
| Islands gen 400 | `runs/islands_400_retrain/best` | 1884 / 1910 | 1677 / 1658 |
| Retrained gen 300 | `runs/retrained_isl400/g300/best` | 1918 / 1843 | – |
| Retrained gen 350 | `runs/retrained_isl400/g350/best` | 1884 / 1895 | – |

The list is the `ENGINES` table at the top of `play_gui.py`. To add an engine, add an entry
there. The folder needs a `meta.json` and `white_rank0_learned.npz` / `black_rank0_learned.npz`.

**Search depth:** you can choose 2–7 ply per side. A move takes about 0.03 s at 4 ply,
0.1 s at 5 ply and 0.4 s at 6 ply. Ratings are only known at the depths in the table.

### Play tab: you vs an engine, or engine vs engine

- Set **White** and **Black** to "You" or an engine, each with its own depth.
- **Moving:** click a piece and then a square, or drag it. Promotions ask which piece you want.
- **Opening:** the engines are deterministic, so the same opening always gives the same game.
  - *Random book opening* picks one of 23 standard openings each game.
  - You can also pick an opening by name, use the standard start, or enter a FEN.
- **Engine vs engine only:**
  - *Delay between moves* sets how fast the game plays.
  - *Keep playing* starts a new game after each one and keeps a series score.
  - *Swap colours* alternates which engine plays White.

### Review tab: analysis

Stockfish analyses every position in the background. It does the newest position first, then
the rest of the game.

- **Eval bar** beside the board, and a green **arrow** for Stockfish's best move in the position
  shown.
- **Move classifications:** ★ Best, ! Excellent, ✓ Good, ?! Inaccuracy, ? Mistake, ?? Blunder,
  ≡ Book. They're based on how much the move lowers the mover's chance of winning: 2, 5, 10 and
  20% are the cut-offs. A move is Best when it matches Stockfish's move or loses nothing.
- **Accuracy:** each side's accuracy uses lichess's published formula. Average centipawn loss
  caps each move at 10 pawns.
- **Eval graph:** shows how White's winning chance changes over the game, with mistakes and
  blunders marked. Click it to jump to a move.

### Moving through a game

| Key or button | Action |
|---|---|
| ← → | Back / forward one move |
| Home / End (or ↑ ↓) | Start / latest position |
| f | Flip the board |
| Space | Pause / resume an engine game |
| ↶ | Take back (your move and the engine's reply, or one move in an engine game) |
| ⤴ | Continue the game from the position shown (drops the later moves) |
| ⬇ | Download the PGN, with Stockfish evals and thinking times as comments |

### Games tab: saved and imported games

- **Saved games:** every finished game is saved to `games/` as `<date-time>_<white>_vs_<black>.json`
  plus a `.pgn`. Click a game in the list to review it.
- **Importing:** paste a PGN, or a plain list of moves, to analyse any game. Variations and
  comments in the PGN are ignored.

---

## Training runs

`main.py` runs the co-evolution. Every generation:

1. Each engine plays `--games` games against engines from the other population, starting from
   varied openings.
2. Each engine learns during its games from Stockfish's labels of the positions (lifetime
   learning).
3. Parents are chosen by tournament selection, then crossover and mutation produce the next
   generation.
4. With Lamarckian inheritance, children start from their parents' learned weights. They also
   inherit the parents' replay buffers of labelled positions.

### Typical commands

```bash
# Fresh run with the same settings as the island run (4 islands per side), new seed:
.venv/bin/python main.py --config-from runs/islands_100 --run-name islands_seed1 \
    --generations 100 --seed 1

# The same without islands (tournament selection over the whole side):
.venv/bin/python main.py --config-from runs/islands_100 --run-name tourn_seed1 \
    --generations 100 --seed 1 --islands 1

# Continue a run for 100 more generations, into a new folder:
.venv/bin/python main.py --resume runs/islands_300 --run-name islands_400 --generations 100

# ...with an offline retrain every 50 generations (how islands_400_retrain was made):
.venv/bin/python main.py --resume runs/islands_300 --run-name islands_400_retrain --generations 100 \
    --retrain-every 50 --retrain-steps 100000 --retrain-init scratch --retrain-islands one
```

- `--config-from RUN` starts a new run (generation 0) with that run's `config.json`. Flags you
  give override it.
- `--resume RUN` continues from `RUN/checkpoint.pkl`. Resumed runs also read the earlier runs'
  stored positions, so don't delete the folders they came from. Checkpoints and positions aren't
  in the repository, so this only works with the original `runs/` folders.
- A fresh run needs the seed positions in `seeds/open16_d8` (see [Setup](#setup)).
- `.venv/bin/python main.py --help` lists every option.

**Speed:** with 16 engines per side and 10 workers, a generation takes about 110–150 s, so 100
generations take about 3½ hours. A retrain adds about 45 minutes. Stored positions use about
11 MB per generation.

### What a run writes (`runs/<run-name>/`)

| File | Contents |
|---|---|
| `config.json` | Every setting used. |
| `generations.jsonl` | Per-generation stats: fitness, ACPL, losses, held-out scores, diversity. |
| `games.jsonl` | Every game: moves, result, reason, ACPL. |
| `pedigree.jsonl` | Parents of each engine, its island, and migrant / retrained flags. |
| `best/` | The top engines at the end (`<side>_rank<k>_{birth,learned}.npz` + `meta.json`). |
| `champions/gen_XXXX/` | A snapshot of the best engines every 5 generations. |
| `positions/` | Stockfish-labelled positions per generation, used for inherited buffers and retraining. |
| `checkpoint.pkl` | The whole population, for `--resume`. |
| `retrain.jsonl`, `retrained/` | Retrain scores and weights (only with `--retrain-every`). |

The console log (for example `runs/islands_400_retrain.log`) has one line per generation.

---

## Training parameters

The values below are the ones used for the island runs (`runs/islands_100/config.json`). These
are the runs the best engines come from. Defaults for anything not listed are in `config.py`.

### Population and games

| Setting (flag) | Value | Meaning |
|---|---|---|
| `pop_size` (`--pop`) | 16 | Engines per side (White and Black). |
| `games_per_individual` (`--games`) | 8 | Games each engine plays per generation. |
| `max_plies` | 150 | Game length cap. Unfinished games are adjudicated by Stockfish. |
| `adjudicate_cp` | 300 | Stockfish eval needed to call an unfinished game a win. |
| `opening_sample_plies` / `opening_temp` | 8 / 1.0 | The first 8 plies are sampled from the policy for variety. |
| `game_score` (`--game-score`) | wdl | Fitness from win/draw/loss. `graded` scales by the final eval instead. |
| `workers` (`--workers`) | 10 | Parallel game processes. |
| `seed` (`--seed`) | 0 | Random seed. |

### Selection and evolution

| Setting (flag) | Value | Meaning |
|---|---|---|
| `inheritance` (`--inheritance`) | lamarckian | Children start from parents' learned weights. `baldwinian` uses birth weights. |
| `islands` (`--islands`) | 4 | Islands per side, with 4 engines each. Selection happens inside an island. |
| `migrate_every` (`--migrate-every`) | 5 | Every 5 generations, each island's best moves to the next island (ring). |
| `tournament_size` (`--tournament-size`) | 2 | Tournament size for picking parents. |
| `elitism` (`--elitism`) | 1 | Best engines kept unchanged per island. |
| `crossover_prob` / `crossover_mode` | 0.5 / neuron | Chance of crossover, swapping whole neurons between parents. |
| `mutation_scale` (`--mutation-scale`) | 0.02 | Gaussian weight-mutation size. |
| `lr_mutation_sigma` | 0.2 | Mutation of the evolved learning-rate gene (log scale). |
| `selection` (`--selection`) | tournament | `random` ignores fitness (a control). |

### Network

| Setting (flag) | Value | Meaning |
|---|---|---|
| `acc_size` (`--acc`) | 512 | Width of the NNUE-style accumulator layer. |
| `trunk_size` / `trunk_layers` (`--trunk-layers`) | 32 / 2 | Hidden layers after the accumulator. |
| `policy_head` (`--policy-head`) | piece_to | Move-prediction head (scores piece × destination square). |
| `value_head` (`--value-head`) | scalar | Position-evaluation head. |

The network-size test found that 2× or 4× wider networks don't learn better from this data, so
512 is enough.

### Lifetime learning

| Setting (flag) | Value | Meaning |
|---|---|---|
| `learning` (`--no-learning` turns it off) | on | Engines learn from Stockfish labels during their games. |
| `optimizer` (`--optimizer`) | adam | Lifetime optimiser. The step is the LR gene × `adam_lr_scale` (0.01). |
| `lr_init_min` / `lr_init_max` | 0.001 / 0.03 | Range of starting LR genes. |
| `lr_bounds` (`--lr-max` sets the top) | 1e-5 – 0.005 | Allowed range of the evolved LR gene. |
| `lr_warmup_gens` / `lr_warmup_start` | 20 / 0.1 | The LR cap rises from 10% to full over the first 20 generations. |
| `replay_batch` (`--replay-batch`) | 64 | Replayed positions per update. |
| `replay_inherit` / `inherit_capacity` | on / 262144 | Children inherit up to 262k labelled positions from their parents. |
| `buffer_both_parents` | on | Mutation-only children also get a second parent's buffer. |
| `mirror_prob` (`--mirror-prob`) | 0.5 | Chance of mirroring a replayed position left-right (if no castling rights). |
| `sf_depth` / `sf_multipv` (`--sf-depth`) | 8 / 5 | Stockfish depth and number of lines used for labels. |
| `policy_temp_cp` | 100 | Softness of the move-target distribution built from Stockfish's lines. |
| `value_cp_scale` | 400 | Converts centipawns to value targets. |
| `value_loss_weight` / `policy_loss_weight` | 1.0 / 1.0 | Weights of the two training losses. |

### Search

| Setting (flag) | Value | Meaning |
|---|---|---|
| `search_algo` (`--search-algo`) | alphabeta | Alpha-beta search using the policy to order and prune moves. |
| `search_plies` (`--search-plies`) | 3 | Search depth during training. The GUI and ladders can use more. |
| `top_k_root` / `top_k_reply` | 10 / 12 | Moves searched at the root / at deeper nodes, in policy order. |
| `qsearch_depth` / `qsearch_k` | 2 / 3 | Capture search at the leaves. |

### Seeding a fresh run

| Setting (flag) | Value | Meaning |
|---|---|---|
| `seed_dir` (`--seed-dir`) | seeds/open16_d8 | Stockfish-labelled random-opening positions that new engines start from. Made by `seed_gen.py`. |
| `seed_per_lineage` | 32768 | Seed positions per starting engine. |
| `seed_fade_gens` | 50 | Seed positions fade out of inherited buffers over 50 generations. |
| `heldout_ref` (`--heldout-ref`) | runs/scaled_eqc_ctrl/heldout.npy | A fixed held-out position set, logged as `ref_heldout_*` so runs can be compared. |

### Periodic retraining (`--retrain-every`)

This step is what broke the gen-200–300 plateau, adding about 100–120 Elo.

| Setting (flag) | Used | Meaning |
|---|---|---|
| `retrain_every` (`--retrain-every`) | 50 | Retrain every N generations (0 = off). Old position files are then kept. |
| `retrain_steps` / `retrain_batch` | 100000 / 256 | Training length, about 45 minutes. |
| `retrain_lr` | 0.1 | Learning rate, in LR-gene units. |
| `retrain_init` (`--retrain-init`) | scratch | Start from random weights, or `best` to fine-tune the current best engine. |
| `retrain_gens` (`--retrain-gens`) | 0 | Train on the last N generations only (0 = all). Using only recent generations overfits. |
| `retrain_islands` (`--retrain-islands`) | one | Insert into one island per side (it changes each time), or `all`. |

---

## Offline retraining

`head_lab.py` trains a network on a run's stored positions outside evolution. It needs the
runs' `positions/` folders, which aren't in the repository. This is how the Offline network was
made:

```bash
.venv/bin/python head_lab.py runs/islands_300 --pos-runs runs/islands_200 runs/islands_100 \
    --scratch --lr 0.1 --gens 300 --heldout runs/scaled_eqc_ctrl/heldout.npy \
    --steps 100000 --eval-every 10000 --variant a512:replay_batch=256 \
    --save-dir runs/offline_a512 --out runs/offline_a512/train.json
```

- `--scratch` starts from random weights.
- `--pos-runs` adds the positions of the runs it was resumed from.
- `--variant NAME:key=value,...` trains one network per variant. For example,
  `a1024:replay_batch=256,acc_size=1024` tests a wider network.
- `--save-dir` writes `<variant>.npz`.

To use the result in the GUI or a ladder, copy it to `<dir>/best/white_rank0_learned.npz` and
`black_rank0_learned.npz`, with a `meta.json`. See `runs/queue_offline_a512.sh`.

---

## Rating engines (Elo ladder)

`estimate_elo.py` plays a run's best engines against Stockfish levels and fits ratings:

```bash
.venv/bin/python estimate_elo.py runs/islands_400_retrain/best --no-rungs --search-plies 6 \
    --suffix _isl400rt_6ply --workers 10 \
    --pool runs/scaled_eqc_ctrl/best/elo_estimate.json runs/islands_300/best/elo_estimate_islands300.json \
    --upper skill1 skill2 skill3 elo1600 skill6 elo2000 \
    --engine-rungs mix0.00 skill1 skill2 skill3 elo1600 skill6 elo2000 --engine-games 40
```

| Option | Meaning |
|---|---|
| `--pool` | Earlier results to fit together with, so every rating is on one scale. |
| `--no-rungs` | Reuse the pooled calibration games between Stockfish levels instead of replaying them. |
| `--engine-rungs` / `--engine-games` | Which levels the engines play, and games per level. |
| `--search-plies` | Depth the engines search at. |
| `--suffix` | Added to the engine names and the output file. |

- **Levels:** `mixX` is Stockfish with a share X of random moves, `skillN` is Skill Level N, and
  `eloN` is UCI_Elo N.
- **Output:** `<dir>/elo_estimate<suffix>.json`.
- **Engines:** the folder needs the weights. In a fresh clone only the four GUI engines' weights
  are there; the `--pool` files are all kept.
- **Time:** a ladder at 3–6 ply takes about 1–2 hours.

The queue scripts in `runs/queue_*.sh` hold the exact commands used for every run and ladder.

---

## How the current configuration was reached

The settings in [Training parameters](#training-parameters) are the result of about 50 runs between
2026-12-02 and 2026-12-26. Each run and its exact settings are in `runs/RUNS.md` and
`runs/*/config.json`.

Ratings below are Elo anchored at Stockfish Skill 0 = 1320. Before 2026-12-15 the ladder had
fewer and weaker Stockfish levels, so early numbers are rough. Close engines were compared with
direct matches between them (`match.py`), which are much more precise (about ±20 instead of
±50–100).

### The initial idea

The starting design is in `plan.md`. In short:

- **Competitive co-evolution:** a White and a Black population evolve against each other.
  Fitness comes only from game results against the other side, so each side is always under
  pressure from whatever the other has become.
- **Stockfish as teacher, not judge:** during its games each engine learns from Stockfish's
  evaluation (value) and its ranking of moves (policy). Stockfish never decides fitness, so the
  arms race stays co-evolutionary.
- **Baldwinian inheritance first:** following the honours paper, children inherit their parents'
  weights *at birth*, not what they learned. The question was whether learning would guide
  evolution and slowly become built in (the Baldwin effect), as it did on hard fitness
  landscapes in the paper.
- **A small "NNUE-lite" network:** NNUE's sparse, side-to-move input and accumulator layer, with
  a policy head and a value head, so that a 2-ply search could play sensibly.
- **Standard evolution:** tournament selection, elitism, crossover of whole neurons and Gaussian
  mutation, plus an evolved learning-rate gene.
- **Baselines:** no learning, and Lamarckian inheritance (children inherit learned weights).

### What changed, in order

| Stage | Change | Result | Kept? |
|---|---|---|---|
| 1 | Baldwinian baseline, 100 generations | Plateaued by gen 25, about 130 Elo above a random mover. Learning-rate genes rose to the cap and the learned behaviour never became built in. The no-learning baseline was just as good. | No |
| 2 | Lamarckian inheritance | About +450–580 Elo over Baldwinian at gen 100. | Yes |
| 3 | Mutation 0.1 → 0.02 | The Lamarckian plateau was mutation noise wiping out what was learned: +260 Elo by gen 300. | Yes |
| 4 | Fixed learning rate instead of an evolved gene | Learned weights got worse (−99). Selection lowering the rate was right. | No |
| 5 | Larger network (512 accumulator, piece-to-square policy, 2 trunk layers, capture search) | Worse than the small network at first, because the evolved learning rate fell to the floor. Clearly better once replay buffers were inherited (stage 9). | Yes |
| 6 | First 8 moves sampled from the engine's own policy | Varied openings and +143 Elo for birth weights. | Yes |
| 7 | Graded game scores, competitive fitness sharing, Glicko ratings | No gain. Sharing and ratings let Black dominate. | No |
| 8 | 3-ply alpha-beta search with policy move ordering | +130–145 Elo when playing at 3 ply. Training at 3 ply added nothing further, but alpha-beta made search 2–5× faster. | Yes |
| 9 | Adam, replay batches of 64, and replay buffers inherited from parents | One lifetime of plain updates made held-out error *worse*. With inherited buffers: +225 Elo, the largest single step. | Yes |
| 10 | Teacher depth 12 instead of 8 | No gain at 6× the cost. The gain in that run came from a 64k buffer and a learning-rate cap of 0.005 (+130). | Depth 8, cap kept |
| 11 | 8 games per engine instead of 4 | +22 Elo for 2× the compute. | Yes |
| 12 | Search width: root moves 5 → 10, replies 5 → 12 | +26–34 (root) and +77, then +33 (replies). Searching every root move was worse. | Yes |
| 13 | Head-training changes (policy LR gene, alternating head updates), mutation 0.005 | Offline gains didn't carry over into evolution. Lower mutation collapsed diversity. | No |
| 14 | Mirrored positions, buffers from both parents, 256k buffer | +50 Elo; memorising the buffer stopped. A 1M buffer and extra labelled side positions added nothing. | Yes |
| 15 | "Sleep" phase: large-batch training on the buffer before each generation | −85 Elo at equal compute: it overfit the shared buffers. | No |
| 16 | Fresh runs from Stockfish-labelled random openings (`seeds/open16_d8`), LR warm-up | About 1400 Elo at gen 100, against 400–650 for the first 100-generation runs. Diversity collapsed by gen 20. | Yes |
| 17 | Island model: 4 islands × 4 engines, migration every 5 generations | About 3× the weight diversity and +57 Elo at gen 100 (suggestive, one seed). Plateaued at about 1520 by gen 200–300, the same as the long tournament run after 900+ generations. | Yes |
| 18 | Wider networks (2× and 4× accumulator, 4× trunk), trained offline | No better. But *every* network trained offline on all stored positions beat the evolved ones. | Size kept |
| 19 | Offline retraining on all 4.66M stored positions | +100 Elo at 3 ply and +170 at 6 ply over the evolved engines. | Yes |
| 20 | Periodic retraining inside the run (every 50 generations) | Broke the plateau: +115 Elo at 3 ply from gen 300 to 400. Evolution kept the retrained network's strength, but didn't add to it. | Yes |
| 21 | Deeper search when playing (4, 5, 6 ply) | +85, +104, then +38 Elo per extra ply. | 6 ply in the GUI |
| 22 | Loss-weighted replay (train more on positions the network gets wrong) | No gain over uniform replay (−25, within noise). | No |

### What worked

- **Letting learning carry over (Lamarckian inheritance) and protecting it** from mutation noise
  (lower mutation, a learning-rate cap).
- **More and more varied training data per engine:** inherited replay buffers, mirroring,
  buffers from both parents, sampled openings and seeded starts.
- **Search:** alpha-beta with policy ordering, a wider root and reply search, and deeper search
  at play time.
- **Islands** kept the populations more diverse and got to the plateau faster.
- **Retraining on everything stored:** the clearest finding is that evolution doesn't get full
  use of its own data. Each engine only trains on its recent buffer in small steps, and mutation
  adds noise. One offline pass over all stored positions makes a much stronger network.

### What didn't

- **The Baldwin effect didn't appear** in this setting: learned behaviour never became built into
  birth weights, and Baldwinian runs were no better than no learning at all.
- **Changing the fitness signal** (graded scores, fitness sharing, ratings) didn't help and could
  unbalance the two sides.
- **A deeper teacher, bigger buffers past 256k, wider networks and extra labelled positions** all
  gave nothing: past a point the bottleneck was how the data was used, not how much there was.
- **Extra training phases inside evolution** (sleep phase, head-specific learning rates,
  loss-weighted replay) either overfit or made no difference.

### Open questions

- Islands versus a single tournament population, on a different seed (planned, not yet run).
- Why retraining inside the run reaches about 1880–1890 Elo at 6 ply while the same recipe
  offline reaches about 1950. Training luck explains only about 15–40 Elo.
- The blunder diagnosis (`diagnose_blunders.py`) found that about 38% of mistakes come from a
  misleading value head and about 20% from the right move never being searched at the root. A
  wider root search and policy training weighted towards mistake positions are untested.

---

## Versioning

The project uses [semantic versioning](https://semver.org): MAJOR.MINOR.PATCH.

- **MAJOR:** changes that break saved runs or engines, for example a new network format that old
  `.npz` files can't load, or a changed `config.json` layout.
- **MINOR:** new features or training methods that keep old runs working, such as a new flag that
  defaults to the old behaviour.
- **PATCH:** bug fixes and documentation.

Each release is a git tag named `v<version>` (for example `v1.1.0`) on the commit it was made
from, so every version stays tied to its exact code. To make a release:

1. Update the version at the top of this README and add a row to the table below.
2. Commit, then tag and push the tag:

```bash
git tag -a v1.1.0 -m "v1.1.0: <what it adds>"
git push origin v1.1.0
```

`git tag` lists the releases, and `git checkout v1.0.0` returns to one.

Versions before 1.0.0 were assigned afterwards, to the stages above:

| Version | Date | What it added |
|---|---|---|
| 0.1.0 | 2026-12-02 | First co-evolution loop: Baldwinian learning, NNUE-lite network, 2-ply search, Elo ladder. |
| 0.2.0 | 2026-12-05 | Lamarckian inheritance, lower mutation, larger network, sampled openings, fitness options. |
| 0.3.0 | 2026-12-06 | Alpha-beta search, Adam, inherited replay buffers. |
| 0.4.0 | 2026-12-11 | Buffer cap and learning-rate cap, 8 games, wider search, mirroring, both-parent buffers, `match.py`, `head_lab.py`. |
| 0.5.0 | 2026-12-16 | Seeded fresh runs, island model, diversity and pedigree tools, extended Elo ladder. |
| 0.6.0 | 2026-12-19 | Offline retraining and periodic retraining inside evolution. |
| 1.0.0 | 2026-12-26 | Browser GUI with analysis, blunder diagnosis, loss-weighted replay option, README, `.gitignore`, `requirements.txt`. |

---

## References

### Learning and evolution

- Baldwin, J. M. (1896). A New Factor in Evolution. *The American Naturalist*, 30(354), 441–451.
  doi:10.1086/276408
- Hinton, G. E., & Nowlan, S. J. (1987). How Learning Can Guide Evolution. *Complex Systems*,
  1(3), 495–502.
- Ackley, D. H., & Littman, M. L. (1992). Interactions Between Learning and Evolution. In
  C. G. Langton et al. (Eds.), *Artificial Life II* (pp. 487–509). Addison-Wesley.
- Whitley, L. D., Gordon, V. S., & Mathias, K. E. (1994). Lamarckian Evolution, the Baldwin Effect
  and Function Optimization. In *Parallel Problem Solving from Nature — PPSN III*, LNCS 866
  (pp. 6–15). Springer. doi:10.1007/3-540-58484-6_245
- Mayley, G. (1997). Guiding or Hiding: Explorations into the Effects of Learning on the Rate of
  Evolution. In *Proceedings of the Fourth European Conference on Artificial Life* (pp. 135–144).
  MIT Press.
- Sznajder, B., Sabelis, M. W., & Egas, M. (2012). How Adaptive Learning Affects Evolution:
  Reviewing Theory on the Baldwin Effect. *Evolutionary Biology*, 39(3), 301–310.
  doi:10.1007/s11692-011-9155-2

### Co-evolution and evolutionary algorithms

- Hillis, W. D. (1990). Co-evolving Parasites Improve Simulated Evolution as an Optimization
  Procedure. *Physica D*, 42(1–3), 228–234. doi:10.1016/0167-2789(90)90076-2
- Rosin, C. D., & Belew, R. K. (1997). New Methods for Competitive Coevolution. *Evolutionary
  Computation*, 5(1), 1–29. doi:10.1162/evco.1997.5.1.1. Source of competitive fitness sharing
  (stage 7) and the hall-of-fame idea in `plan.md`.
- Whitley, D., Rana, S., & Heckendorn, R. B. (1999). The Island Model Genetic Algorithm: On
  Separability, Population Size and Convergence. *Journal of Computing and Information
  Technology*, 7(1), 33–47. The island model (stage 17).
- Montana, D. J., & Davis, L. (1989). Training Feedforward Neural Networks Using Genetic
  Algorithms. In *Proceedings of IJCAI-89*, Vol. 1 (pp. 762–767). Neuron-level crossover.
- Stanley, K. O., & Miikkulainen, R. (2002). Evolving Neural Networks through Augmenting
  Topologies. *Evolutionary Computation*, 10(2), 99–127. doi:10.1162/106365602320169811. The
  competing-conventions problem behind crossing over whole neurons.

### Evolving game-playing programs

- Chellapilla, K., & Fogel, D. B. (2001). Evolving an Expert Checkers Playing Program without
  Using Human Expertise. *IEEE Transactions on Evolutionary Computation*, 5(4), 422–428.
  doi:10.1109/4235.942536
- Fogel, D. B., Hays, T. J., Hahn, S. L., & Quon, J. (2004). A Self-Learning Evolutionary Chess
  Program. *Proceedings of the IEEE*, 92(12), 1947–1954. doi:10.1109/JPROC.2004.837633
- David, O. E., van den Herik, H. J., Koppel, M., & Netanyahu, N. S. (2014). Genetic Algorithms
  for Evolving Computer Chess Programs. *IEEE Transactions on Evolutionary Computation*, 18(5),
  779–789. doi:10.1109/TEVC.2013.2285111

### Networks, training and search

- Nasu, Y. (2018). *Efficiently Updatable Neural-Network-based Evaluation Functions for Computer
  Shogi* (in Japanese). Ziosoft Computer Shogi Club. The origin of NNUE, whose input encoding and
  accumulator the network borrows.
- Silver, D., et al. (2018). A General Reinforcement Learning Algorithm that Masters Chess,
  Shogi, and Go through Self-Play. *Science*, 362(6419), 1140–1144. doi:10.1126/science.aar6404.
  The policy-plus-value network guiding a search.
- Hinton, G., Vinyals, O., & Dean, J. (2015). Distilling the Knowledge in a Neural Network.
  arXiv:1503.02531. Learning from a stronger teacher's soft move preferences.
- Kingma, D. P., & Ba, J. (2015). Adam: A Method for Stochastic Optimization. *ICLR 2015*.
  arXiv:1412.6980
- Lin, L.-J. (1992). Self-Improving Reactive Agents Based on Reinforcement Learning, Planning and
  Teaching. *Machine Learning*, 8(3–4), 293–321. doi:10.1007/BF00992699. Experience replay.
- Schaul, T., Quan, J., Antonoglou, I., & Silver, D. (2016). Prioritized Experience Replay.
  *ICLR 2016*. arXiv:1511.05952. The loss-weighted replay test (stage 22).
- Chess Programming Wiki, https://www.chessprogramming.org: alpha-beta, move ordering,
  quiescence search, transposition tables and NNUE.

### Rating and analysis

- Bradley, R. A., & Terry, M. E. (1952). Rank Analysis of Incomplete Block Designs: I. The Method
  of Paired Comparisons. *Biometrika*, 39(3/4), 324–345. The model `estimate_elo.py` and
  `match.py` fit.
- Elo, A. E. (1978). *The Rating of Chessplayers, Past and Present.* Arco.
- Glickman, M. E. (1999). Parameter Estimation in Large Dynamic Paired Comparison Experiments.
  *Journal of the Royal Statistical Society, Series C (Applied Statistics)*, 48(3), 377–394.
  Glicko ratings (stage 7).
- Lichess, "Accuracy", https://lichess.org/page/accuracy. The win-chance and accuracy formulas
  used in the GUI.

### Software

- Stockfish 19, https://stockfishchess.org (source: https://github.com/official-stockfish/Stockfish).
  The teacher, the Elo ladder's opponents and the GUI's analysis.
- MLX (Apple), https://github.com/ml-explore/mlx. Network training.
- NumPy: Harris, C. R., et al. (2020). Array Programming with NumPy. *Nature*, 585, 357–362.
  doi:10.1038/s41586-020-2649-2
- bulletchess, https://github.com/zedeckj/bulletchess. Board representation and move generation.
