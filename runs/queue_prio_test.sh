#!/bin/zsh
# Loss-weighted replay test: networks trained offline on all island positions (gens 0-299), same
# recipe as runs/offline_a512 (= uniform, seed 0). New: uniform seed 1, prioritised seeds 0 and 1
# (half of each batch drawn from 4x candidates with p ~ |value error|). Then 6-ply Elo ladders,
# pooled with every earlier fit.
cd "/Users/joshuadiegaardt/Documents/Co-evolutionary Chess Engines"
PY=.venv/bin/python
OUT=runs/prio_test
mkdir -p $OUT
COMMON=(runs/islands_300 --pos-runs runs/islands_200 runs/islands_100 --scratch --lr 0.1 --gens 300
        --heldout runs/scaled_eqc_ctrl/heldout.npy --steps 100000 --eval-every 10000)
$PY -u head_lab.py $COMMON --seed 1 --variant "uni_s1:replay_batch=256" --save-dir $OUT --out $OUT/uni_s1.json > $OUT/uni_s1.log 2>&1 &
$PY -u head_lab.py $COMMON --seed 0 --variant "prio_s0:replay_batch=256,prio_alpha=1,prio_pool=4,prio_mix=0.5" --save-dir $OUT --out $OUT/prio_s0.json > $OUT/prio_s0.log 2>&1 &
$PY -u head_lab.py $COMMON --seed 1 --variant "prio_s1:replay_batch=256,prio_alpha=1,prio_pool=4,prio_mix=0.5" --save-dir $OUT --out $OUT/prio_s1.json > $OUT/prio_s1.log 2>&1 &
wait
B=runs/islands_300/best; O=runs/offline_a512/best; R=runs/islands_400_retrain/best
POOL=(runs/scaled_eqc_ctrl/best/elo_estimate.json runs/scaled_eqc_ctrl/best/elo_estimate_4ply.json
      $B/elo_estimate_islands300.json $B/elo_estimate_islands300_4ply.json
      $B/elo_estimate_islands300_5ply.json $B/elo_estimate_islands300_6ply.json
      $O/elo_estimate_offline512.json $O/elo_estimate_offline512_6ply.json
      $R/elo_estimate_isl400rt.json $R/elo_estimate_isl400rt_6ply.json
      runs/retrained_isl400/g300/best/elo_estimate_rt300_6ply.json runs/retrained_isl400/g350/best/elo_estimate_rt350_6ply.json)
for V in prio_s0 prio_s1 uni_s1; do
  [ -f $OUT/$V.npz ] || { echo "$V: no weights, skipped"; continue; }
  D=$OUT/$V
  mkdir -p $D/best
  cp $OUT/$V.npz $D/best/white_rank0_learned.npz
  cp $OUT/$V.npz $D/best/black_rank0_learned.npz
  cp runs/islands_300/config.json $D/config.json
  $PY -c "
import json
m = json.load(open('runs/islands_300/best/meta.json'))
m['engines'] = [{'name': f'{s}_rank0', 'side': s, 'rank': 0, 'source': 'head_lab $V, 100k steps, islands gens 0-299'} for s in ('white', 'black')]
json.dump(m, open('$D/best/meta.json', 'w'), indent=2)"
  $PY estimate_elo.py $D/best --no-rungs --search-plies 6 --suffix _${V}_6ply --workers 10 --pool $POOL \
    --upper skill1 skill2 skill3 elo1600 skill6 elo2000 \
    --engine-rungs mix0.00 skill1 skill2 skill3 elo1600 skill6 elo2000 --engine-games 40 \
    > runs/elo_ladder_${V}_6ply.log 2>&1 || exit 1
  POOL+=($D/best/elo_estimate_${V}_6ply.json)
done
