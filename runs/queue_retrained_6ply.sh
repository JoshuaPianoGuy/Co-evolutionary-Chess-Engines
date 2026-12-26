#!/bin/zsh
# 6-ply Elo ladders for the two networks retrained inside islands_400_retrain (gens 300, 350),
# each entered as white and black, pooled with islands_300, offline_a512 and isl400rt fits.
cd "/Users/joshuadiegaardt/Documents/Co-evolutionary Chess Engines"
PY=.venv/bin/python
B=runs/islands_300/best; O=runs/offline_a512/best; R=runs/islands_400_retrain/best
POOL=(runs/scaled_eqc_ctrl/best/elo_estimate.json runs/scaled_eqc_ctrl/best/elo_estimate_4ply.json
      $B/elo_estimate_islands300.json $B/elo_estimate_islands300_4ply.json
      $B/elo_estimate_islands300_5ply.json $B/elo_estimate_islands300_6ply.json
      $O/elo_estimate_offline512.json $O/elo_estimate_offline512_6ply.json
      $R/elo_estimate_isl400rt.json $R/elo_estimate_isl400rt_6ply.json)
for G in 300 350; do
  D=runs/retrained_isl400/g$G
  mkdir -p $D/best
  cp runs/islands_400_retrain/retrained/gen_0$G.npz $D/best/white_rank0_learned.npz
  cp runs/islands_400_retrain/retrained/gen_0$G.npz $D/best/black_rank0_learned.npz
  cp runs/islands_400_retrain/config.json $D/config.json
  $PY -c "
import json
m = json.load(open('$R/meta.json'))
m['engines'] = [{'name': f'{s}_rank0', 'side': s, 'rank': 0, 'source': 'islands_400_retrain retrained/gen_0$G.npz'} for s in ('white', 'black')]
json.dump(m, open('$D/best/meta.json', 'w'), indent=2)"
  $PY estimate_elo.py $D/best --no-rungs --search-plies 6 --suffix _rt${G}_6ply --workers 10 --pool $POOL \
    --upper skill1 skill2 skill3 elo1600 skill6 elo2000 \
    --engine-rungs mix0.00 skill1 skill2 skill3 elo1600 skill6 elo2000 --engine-games 40 \
    > runs/elo_ladder_rt${G}_6ply.log 2>&1 || exit 1
  POOL+=($D/best/elo_estimate_rt${G}_6ply.json)
done
