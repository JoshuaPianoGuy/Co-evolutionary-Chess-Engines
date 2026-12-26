#!/bin/zsh
# 5- and 6-ply Elo ladders for the islands_300 best engines (same rungs as the 4-ply ladder).
cd "/Users/joshuadiegaardt/Documents/Co-evolutionary Chess Engines"
B=runs/islands_300/best
POOL=(runs/scaled_eqc_ctrl/best/elo_estimate.json runs/scaled_eqc_ctrl/best/elo_estimate_4ply.json
      $B/elo_estimate_islands300.json $B/elo_estimate_islands300_4ply.json)
for P in 5 6; do
  .venv/bin/python estimate_elo.py $B --no-rungs --search-plies $P --suffix _islands300_${P}ply --workers 10 \
    --pool $POOL \
    --upper skill1 skill2 skill3 elo1600 skill6 elo2000 \
    --engine-rungs mix0.00 skill1 skill2 skill3 elo1600 skill6 elo2000 --engine-games 40 \
    > runs/elo_ladder_islands300_${P}ply.log 2>&1 || exit 1
  POOL+=($B/elo_estimate_islands300_${P}ply.json)
done
