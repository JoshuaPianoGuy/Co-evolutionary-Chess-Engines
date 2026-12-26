#!/bin/zsh
# policy-bottleneck-plan.md step 5, equal compute. Both from div_760 (mirror 0.5, both-parent
# buffers, 256k cap, root 10 / reply 12 carried in its config).
# fork: 30 gens, each child sleeps a fixed 1,000 steps (lr 0.05, batch 1024, bias-corrected Adam)
#       after mutation, before its games.
# control: no sleep, run for the same wall-clock time as the fork (--time-budget).
cd "/Users/joshuadiegaardt/Documents/Co-evolutionary Chess Engines"
PY=.venv/bin/python
t0=$(date +%s)
$PY -u main.py --resume runs/scaled_div_760 --run-name scaled_sleep_790 --generations 30 \
  --sleep-steps 1000 --sleep-lr 0.05 --sleep-batch 1024 --sleep-patience 0 --sleep-warmup 0 \
  --log-mutation-effect > runs/scaled_sleep_790.log 2>&1
budget=$(( $(date +%s) - t0 ))
echo "sleep fork wall-clock ${budget}s" > runs/sleep_eqc_budget.txt
$PY -u main.py --resume runs/scaled_div_760 --run-name scaled_eqc_ctrl --generations 400 \
  --time-budget $budget --log-mutation-effect > runs/scaled_eqc_ctrl.log 2>&1
$PY -u match.py runs/scaled_sleep_790/best runs/scaled_eqc_ctrl/best --names sleep ctrl \
  --openings 100 --out runs/match_sleep_eqc.json > runs/match_sleep_eqc.log 2>&1
