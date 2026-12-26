#!/bin/zsh
# Network-size test at the current level: fresh networks trained offline on the island runs' stored
# positions (gens 0-299, 4.66M), scored on eqc_ctrl's held-out game positions (a lineage they never saw).
cd "/Users/joshuadiegaardt/Documents/Co-evolutionary Chess Engines"
PY=.venv/bin/python
COMMON=(runs/islands_300 --pos-runs runs/islands_200 runs/islands_100 --scratch --lr 0.1
        --heldout runs/scaled_eqc_ctrl/heldout.npy --steps 60000 --eval-every 5000)
run() { $PY -u head_lab.py $COMMON --gens $2 --variant $1:$3 --out runs/capacity_isl_$1.json > runs/capacity_isl_$1.log 2>&1 }
run a512   300 replay_batch=256 &
run a1024  300 replay_batch=256,acc_size=1024 &
run a2048  300 replay_batch=256,acc_size=2048 &
run t128   300 replay_batch=256,trunk_size=128 &
run a512g30 30 replay_batch=256 &
# reference: the evolved islands_300 networks on the same held-out set (no training)
for E in white_rank0_learned black_rank0_learned; do
  $PY -u head_lab.py runs/islands_300 --engine $E --steps 0 --heldout runs/scaled_eqc_ctrl/heldout.npy \
    --out runs/capacity_isl_ref_$E.json > runs/capacity_isl_ref_$E.log 2>&1
done
wait
