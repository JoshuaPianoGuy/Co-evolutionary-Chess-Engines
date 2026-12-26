#!/bin/zsh
# policy-data-diversity-plan.md, cheapest steps: from ctrl_670 at root 10 / reply 12 (both runs).
# fork: mirroring 0.5 + both-parent buffers for every child + 256k buffer cap; control: settings unchanged.
cd "/Users/joshuadiegaardt/Documents/Co-evolutionary Chess Engines"
PY=.venv/bin/python
COMMON=(--generations 30 --top-k-root 10 --top-k-reply 12)
$PY -u main.py --resume runs/scaled_ctrl_670 --run-name scaled_div_700 $COMMON \
  --mirror-prob 0.5 --buffer-both-parents --inherit-capacity 262144 > runs/scaled_div_700.log 2>&1
$PY -u main.py --resume runs/scaled_ctrl_670 --run-name scaled_ctrl_700 $COMMON > runs/scaled_ctrl_700.log 2>&1
$PY -u match.py runs/scaled_div_700/best runs/scaled_ctrl_700/best --names div ctrl \
  --openings 100 --out runs/match_div.json > runs/match_div.log 2>&1
