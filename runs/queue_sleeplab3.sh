#!/bin/zsh
# Offline sleep test 3: fixed-length sleep (no early stopping), bias correction on, batch 1024.
cd "/Users/joshuadiegaardt/Documents/Co-evolutionary Chess Engines"
C=sleep_batch=1024,sleep_patience=0,sleep_warmup=0
.venv/bin/python -u sleep_lab.py runs/scaled_div_760 --per-side 3 \
  --variant fix05_300:sleep_steps=300,sleep_lr=0.05,$C \
  --variant fix05_600:sleep_steps=600,sleep_lr=0.05,$C \
  --variant fix05_1000:sleep_steps=1000,sleep_lr=0.05,$C \
  --out runs/sleeplab3_div760.json > runs/sleeplab3_div760.log 2>&1
