#!/bin/zsh
# Offline sleep-phase test on div_760's next generation (children with their inherited buffers):
# LR (gene units; the evolved genes are ~2-5e-4, far too small) x batch, with LR warm-up.
cd "/Users/joshuadiegaardt/Documents/Co-evolutionary Chess Engines"
C=sleep_eval_every=100,sleep_patience=3,sleep_warmup=200
.venv/bin/python -u sleep_lab.py runs/scaled_div_760 --per-side 3 \
  --variant lr005:sleep_steps=2000,sleep_lr=0.005,$C \
  --variant lr02:sleep_steps=2000,sleep_lr=0.02,$C \
  --variant lr05:sleep_steps=2000,sleep_lr=0.05,$C \
  --variant lr02_b1024:sleep_steps=1000,sleep_lr=0.02,sleep_batch=1024,$C \
  --out runs/sleeplab_div760.json > runs/sleeplab_div760.log 2>&1
