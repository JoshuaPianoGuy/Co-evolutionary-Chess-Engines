#!/bin/zsh
# 1. 30-gen fork from topk10_580: policy LR gene, head-isolated LR selection, alternating steps
# 2. 30-gen control fork from topk10_580 (root top-k 10 only)  3. three-way match
cd "/Users/joshuadiegaardt/Documents/Co-evolutionary Chess Engines"
PY=.venv/bin/python
$PY -u main.py --resume runs/scaled_topk10_580 --run-name scaled_plr_610 --generations 30 \
  --top-k-root 10 --policy-lr-gene --lr-selection head --head-training alternate \
  --policy-lr-max 0.05 > runs/scaled_plr_610.log 2>&1
$PY -u main.py --resume runs/scaled_topk10_580 --run-name scaled_ctrl_610 --generations 30 \
  --top-k-root 10 > runs/scaled_ctrl_610.log 2>&1
$PY -u match.py runs/scaled_plr_610/best runs/scaled_ctrl_610/best runs/scaled_topk10_580/best \
  --names plr ctrl topk10 --openings 100 --out runs/match_plr.json > runs/match_plr.log 2>&1
