#!/bin/zsh
# 1. head_lab policy/value-target checks  2. search-only match (same weights, root 5 vs 10)
# 3. 30-gen fork with root 10  4. 30-gen control fork (root 5)  5. three-way match
cd "/Users/joshuadiegaardt/Documents/Co-evolutionary Chess Engines"
PY=.venv/bin/python
$PY -u head_lab.py runs/scaled_g8cap_550 --label-gens 20 --heldout runs/scaled_g8cap_550/heldout.npy \
  --steps 20000 --eval-every 5000 \
  --variant joint --variant t200:policy_temp_cp=200 --variant unlisted:policy_unlisted_margin_cp=100 \
  --variant alt:head_training=alternate --variant alt_plr5:head_training=alternate,policy_lr_scale=5 \
  --variant vrows:value_rows=1 \
  --out runs/headlab_g8cap_targets.json > runs/headlab_g8cap_targets.log 2>&1
$PY -u match.py runs/scaled_g8cap_550/best runs/scaled_g8cap_550/best_k10 --names k5 k10 \
  --openings 100 --out runs/match_k5_vs_k10_search.json > runs/match_k5_vs_k10_search.log 2>&1
$PY -u main.py --resume runs/scaled_g8cap_550 --run-name scaled_topk10_580 --generations 30 \
  --top-k-root 10 > runs/scaled_topk10_580.log 2>&1
$PY -u main.py --resume runs/scaled_g8cap_550 --run-name scaled_ctrl_580 --generations 30 \
  > runs/scaled_ctrl_580.log 2>&1
$PY -u match.py runs/scaled_topk10_580/best runs/scaled_ctrl_580/best runs/scaled_g8cap_550/best \
  --names topk10 ctrl g8cap --openings 100 --out runs/match_topk10.json > runs/match_topk10.log 2>&1
