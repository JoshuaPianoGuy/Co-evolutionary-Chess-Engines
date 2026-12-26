#!/bin/zsh
# Resume islands_200 for 100 more gens, then run the Elo ladder (same setup as islands_100/200).
cd "/Users/joshuadiegaardt/Documents/Co-evolutionary Chess Engines"
.venv/bin/python main.py --resume runs/islands_200 --run-name islands_300 --generations 100 > runs/islands_300.log 2>&1
grep -q "best engines saved" runs/islands_300.log || { echo "islands_300 did not finish cleanly; ladder skipped"; exit 1; }
.venv/bin/python estimate_elo.py runs/islands_300/best --no-rungs --suffix _islands300 --workers 10 \
  --pool runs/scaled_eqc_ctrl/best/elo_estimate.json runs/fresh_seed_100/best/elo_estimate_fresh100.json \
         runs/islands_100/best/elo_estimate_islands100.json runs/islands_200/best/elo_estimate_islands200.json \
         runs/islands_200/champions/gen_150/elo_estimate_isl_g150.json \
  --upper skill1 skill2 skill3 elo1600 skill6 elo2000 \
  --engine-rungs mix0.30 mix0.15 mix0.00 skill1 skill2 skill3 elo1600 skill6 elo2000 --engine-games 40
