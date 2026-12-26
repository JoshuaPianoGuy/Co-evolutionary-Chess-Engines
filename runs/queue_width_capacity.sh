#!/bin/zsh
# 1. search-only match on ctrl_670 weights: root 10 / reply 8 (base) vs reply 10, reply 12, root 8
# 2. offline capacity test: fresh networks trained on ctrl_670's stored positions (gens 640-669),
#    evaluated on a held-out set from fork B's gen-669 games (a lineage they never trained on)
cd "/Users/joshuadiegaardt/Documents/Co-evolutionary Chess Engines"
PY=.venv/bin/python
$PY -u match.py runs/scaled_ctrl_670/best runs/scaled_ctrl_670/best_r10 runs/scaled_ctrl_670/best_r12 \
  runs/scaled_ctrl_670/best_k8 --names base r10 r12 k8 --openings 60 \
  --out runs/match_width670.json > runs/match_width670.log 2>&1 &
$PY -u head_lab.py runs/scaled_ctrl_670 --scratch --lr 0.1 --gens 30 \
  --heldout runs/scaled_mutB_670/heldout_gen669.npy --steps 30000 --eval-every 5000 \
  --variant a512:replay_batch=256 --variant a1024:replay_batch=256,acc_size=1024 \
  --variant a2048:replay_batch=256,acc_size=2048 --variant a512_h256:replay_batch=256,policy_hidden=256 \
  --out runs/headlab_capacity.json > runs/headlab_capacity.log 2>&1
wait
