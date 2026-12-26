#!/bin/zsh
# Wait for islands_200 to finish, then run the Elo ladder (same setup as islands_100's).
cd "/Users/joshuadiegaardt/Documents/Co-evolutionary Chess Engines"
while pgrep -f "run-name islands_200" >/dev/null; do sleep 60; done
grep -q "best engines saved" runs/islands_200.log || { echo "islands_200 did not finish cleanly; ladder skipped"; exit 1; }
.venv/bin/python estimate_elo.py runs/islands_200/best --no-rungs --suffix _islands200 --workers 10 \
  --pool runs/scaled_eqc_ctrl/best/elo_estimate.json runs/fresh_seed_100/best/elo_estimate_fresh100.json \
         runs/islands_100/best/elo_estimate_islands100.json \
  --upper skill1 skill2 skill3 elo1600 skill6 elo2000 \
  --engine-rungs mix0.30 mix0.15 mix0.00 skill1 skill2 skill3 elo1600 skill6 elo2000 --engine-games 40
