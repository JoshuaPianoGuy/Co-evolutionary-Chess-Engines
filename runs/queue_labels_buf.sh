#!/bin/zsh
# 1) policy-data-diversity-plan.md step 2: are cheaper Stockfish labels good enough? The same games
#    (div_730 gens 720-729) labelled at depths 8/6/5/4; fresh 512 networks trained on each, all
#    evaluated on gen 719 labelled at depth 8.
# 2) attribution of the div fork's +50: buffer only (256k cap, no mirroring, single-parent buffers)
#    from ctrl_670, then a three-way match with div_700 and ctrl_700.
cd "/Users/joshuadiegaardt/Documents/Co-evolutionary Chess Engines"
PY=.venv/bin/python
R=runs/scaled_div_730
for D in 8 6 5 4; do
  $PY -u head_lab.py $R --scratch --lr 0.1 --label-gens 10 --label-depth $D \
    --heldout $R/headlab_d8/heldout.npy --steps 6000 --eval-every 500 \
    --variant d$D:replay_batch=256 --out runs/headlab_depth_d$D.json > runs/headlab_depth_d$D.log 2>&1
done
$PY -u main.py --resume runs/scaled_ctrl_670 --run-name scaled_buf_700 --generations 30 \
  --top-k-root 10 --top-k-reply 12 --inherit-capacity 262144 > runs/scaled_buf_700.log 2>&1
$PY -u match.py runs/scaled_buf_700/best runs/scaled_div_700/best runs/scaled_ctrl_700/best \
  --names buf div ctrl --openings 100 --out runs/match_buf.json > runs/match_buf.log 2>&1
