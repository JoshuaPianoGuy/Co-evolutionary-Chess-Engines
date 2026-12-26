#!/bin/zsh
# Offline sleep test 2: Adam bias correction on (default), batch 1024, same div_760 children as test 1.
cd "/Users/joshuadiegaardt/Documents/Co-evolutionary Chess Engines"
C=sleep_batch=1024,sleep_eval_every=100,sleep_patience=3
.venv/bin/python -u sleep_lab.py runs/scaled_div_760 --per-side 3 \
  --variant bc02_w0:sleep_steps=1000,sleep_lr=0.02,sleep_warmup=0,$C \
  --variant bc02_w50:sleep_steps=1000,sleep_lr=0.02,sleep_warmup=50,$C \
  --variant bc05_w50:sleep_steps=1000,sleep_lr=0.05,sleep_warmup=50,$C \
  --variant bc02_300:sleep_steps=300,sleep_lr=0.02,sleep_warmup=50,$C \
  --out runs/sleeplab2_div760.json > runs/sleeplab2_div760.log 2>&1
