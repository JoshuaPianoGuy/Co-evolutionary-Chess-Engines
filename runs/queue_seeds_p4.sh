#!/bin/zsh
# fresh runs plan.md: 1. seed positions for fresh runs (random 0-16-ply openings, depth 8,
# |eval| < 300, 1,048,576 seeds + 10,000 neutral held-out); 3. 4-ply search-only match on the
# best lineage's weights (scaled_eqc_ctrl gen 933: 3-ply vs 4-ply, both root 10 / reply 12).
cd "/Users/joshuadiegaardt/Documents/Co-evolutionary Chess Engines"
PY=.venv/bin/python
$PY -u seed_gen.py --out seeds/open16_d8 --positions 1048576 --heldout 10000 \
  > runs/seed_gen_open16_d8.log 2>&1
$PY -u match.py runs/scaled_eqc_ctrl/best runs/scaled_eqc_ctrl/best_p4 --names p3 p4 \
  --openings 100 --out runs/match_p4_eqc.json > runs/match_p4_eqc.log 2>&1
