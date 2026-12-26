#!/bin/zsh
# 1. 30-gen fork from ctrl_610: alternating steps, fixed policy LR = 5x the LR gene, game selection
# 2. 30-gen control fork from ctrl_610  3. three-way match
cd "/Users/joshuadiegaardt/Documents/Co-evolutionary Chess Engines"
PY=.venv/bin/python
$PY -u main.py --resume runs/scaled_ctrl_610 --run-name scaled_alt5_640 --generations 30 \
  --top-k-root 10 --head-training alternate --policy-lr-scale 5 > runs/scaled_alt5_640.log 2>&1
$PY -u main.py --resume runs/scaled_ctrl_610 --run-name scaled_ctrl_640 --generations 30 \
  --top-k-root 10 > runs/scaled_ctrl_640.log 2>&1
$PY -u match.py runs/scaled_alt5_640/best runs/scaled_ctrl_640/best runs/scaled_ctrl_610/best \
  --names alt5 ctrl ctrl610 --openings 100 --out runs/match_alt5.json > runs/match_alt5.log 2>&1
