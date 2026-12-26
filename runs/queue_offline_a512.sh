#!/bin/zsh
# Offline-retrained network: fresh a512 (same architecture as the evolved engines) trained on all
# island positions (gens 0-299), then laddered at 3 and 6 ply next to the islands_300 engines.
cd "/Users/joshuadiegaardt/Documents/Co-evolutionary Chess Engines"
PY=.venv/bin/python
OUT=runs/offline_a512
mkdir -p $OUT/best
$PY -u head_lab.py runs/islands_300 --pos-runs runs/islands_200 runs/islands_100 --scratch --lr 0.1 --gens 300 \
  --heldout runs/scaled_eqc_ctrl/heldout.npy --steps 100000 --eval-every 10000 \
  --variant a512:replay_batch=256 --save-dir $OUT --out $OUT/train.json > $OUT/train.log 2>&1 || exit 1
# one side-agnostic network, entered as both a white and a black engine; search settings from islands_300
cp $OUT/a512.npz $OUT/best/white_rank0_learned.npz
cp $OUT/a512.npz $OUT/best/black_rank0_learned.npz
cp runs/islands_300/config.json $OUT/config.json
$PY -c "
import json
m = json.load(open('runs/islands_300/best/meta.json'))
m['engines'] = [{'name': f'{s}_rank0', 'side': s, 'rank': 0, 'source': 'offline head_lab a512, 100k steps, islands gens 0-299'} for s in ('white', 'black')]
json.dump(m, open('$OUT/best/meta.json', 'w'), indent=2)"
B=runs/islands_300/best
POOL=(runs/scaled_eqc_ctrl/best/elo_estimate.json runs/scaled_eqc_ctrl/best/elo_estimate_4ply.json
      $B/elo_estimate_islands300.json $B/elo_estimate_islands300_4ply.json
      $B/elo_estimate_islands300_5ply.json $B/elo_estimate_islands300_6ply.json)
$PY estimate_elo.py $OUT/best --no-rungs --suffix _offline512 --workers 10 --pool $POOL \
  --upper skill1 skill2 skill3 elo1600 skill6 elo2000 \
  --engine-rungs mix0.30 mix0.15 mix0.00 skill1 skill2 skill3 elo1600 skill6 elo2000 --engine-games 40 \
  > runs/elo_ladder_offline512.log 2>&1 || exit 1
$PY estimate_elo.py $OUT/best --no-rungs --search-plies 6 --suffix _offline512_6ply --workers 10 \
  --pool $POOL $OUT/best/elo_estimate_offline512.json \
  --upper skill1 skill2 skill3 elo1600 skill6 elo2000 \
  --engine-rungs mix0.00 skill1 skill2 skill3 elo1600 skill6 elo2000 --engine-games 40 \
  > runs/elo_ladder_offline512_6ply.log 2>&1
