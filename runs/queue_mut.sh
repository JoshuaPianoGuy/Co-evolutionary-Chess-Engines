#!/bin/zsh
# policy-bottleneck-plan.md step 1, all from ctrl_640 at root 10 / reply 8, with mutation-effect logging:
# A: mutation 0.005  B: 0.005 with no policy-head mutation  control: 0.02; then a three-way match
cd "/Users/joshuadiegaardt/Documents/Co-evolutionary Chess Engines"
PY=.venv/bin/python
COMMON=(--generations 30 --top-k-root 10 --top-k-reply 8 --log-mutation-effect)
$PY -u main.py --resume runs/scaled_ctrl_640 --run-name scaled_mutA_670 $COMMON --mutation-scale 0.005 \
  > runs/scaled_mutA_670.log 2>&1
$PY -u main.py --resume runs/scaled_ctrl_640 --run-name scaled_mutB_670 $COMMON --mutation-scale 0.005 \
  --policy-mutation-scale 0 > runs/scaled_mutB_670.log 2>&1
$PY -u main.py --resume runs/scaled_ctrl_640 --run-name scaled_ctrl_670 $COMMON > runs/scaled_ctrl_670.log 2>&1
$PY -u match.py runs/scaled_mutA_670/best runs/scaled_ctrl_670/best runs/scaled_mutB_670/best \
  --names mutA ctrl mutB --openings 100 --out runs/match_mut.json > runs/match_mut.log 2>&1
