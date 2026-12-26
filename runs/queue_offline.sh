#!/bin/zsh
# policy-data-diversity-plan.md step 4: label positions just off the game line. Both from div_730
# (mirror 0.5, both-parent buffers, 256k cap, root 10 / reply 12 carried in its config).
# fork: 2 off-line positions per ply at Stockfish depth 5; control: unchanged.
cd "/Users/joshuadiegaardt/Documents/Co-evolutionary Chess Engines"
PY=.venv/bin/python
$PY -u main.py --resume runs/scaled_div_730 --run-name scaled_off_760 --generations 30 \
  --offline-rows 2 --offline-depth 5 > runs/scaled_off_760.log 2>&1
$PY -u main.py --resume runs/scaled_div_730 --run-name scaled_div_760 --generations 30 \
  > runs/scaled_div_760.log 2>&1
$PY -u match.py runs/scaled_off_760/best runs/scaled_div_760/best --names off ctrl \
  --openings 100 --out runs/match_off.json > runs/match_off.log 2>&1
