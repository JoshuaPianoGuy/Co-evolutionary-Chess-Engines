#!/bin/zsh
# Resume islands_300 for 100 gens with offline retraining every 50 (gens 300, 350; from scratch,
# one island per side), then 3- and 6-ply Elo ladders in the same fit as islands_300 / offline_a512.
cd "/Users/joshuadiegaardt/Documents/Co-evolutionary Chess Engines"
PY=.venv/bin/python
R=islands_400_retrain
$PY -u main.py --resume runs/islands_300 --run-name $R --generations 100 \
  --retrain-every 50 --retrain-steps 100000 --retrain-init scratch --retrain-islands one \
  > runs/$R.log 2>&1
grep -q "best engines saved" runs/$R.log || { echo "$R did not finish cleanly; ladders skipped"; exit 1; }
B=runs/islands_300/best; O=runs/offline_a512/best
POOL=(runs/scaled_eqc_ctrl/best/elo_estimate.json runs/scaled_eqc_ctrl/best/elo_estimate_4ply.json
      $B/elo_estimate_islands300.json $B/elo_estimate_islands300_4ply.json
      $B/elo_estimate_islands300_5ply.json $B/elo_estimate_islands300_6ply.json
      $O/elo_estimate_offline512.json $O/elo_estimate_offline512_6ply.json)
$PY estimate_elo.py runs/$R/best --no-rungs --suffix _isl400rt --workers 10 --pool $POOL \
  --upper skill1 skill2 skill3 elo1600 skill6 elo2000 \
  --engine-rungs mix0.30 mix0.15 mix0.00 skill1 skill2 skill3 elo1600 skill6 elo2000 --engine-games 40 \
  > runs/elo_ladder_isl400rt.log 2>&1 || exit 1
$PY estimate_elo.py runs/$R/best --no-rungs --search-plies 6 --suffix _isl400rt_6ply --workers 10 \
  --pool $POOL runs/$R/best/elo_estimate_isl400rt.json \
  --upper skill1 skill2 skill3 elo1600 skill6 elo2000 \
  --engine-rungs mix0.00 skill1 skill2 skill3 elo1600 skill6 elo2000 --engine-games 40 \
  > runs/elo_ladder_isl400rt_6ply.log 2>&1
