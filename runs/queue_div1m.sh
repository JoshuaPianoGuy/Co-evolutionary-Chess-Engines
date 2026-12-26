#!/bin/zsh
# Does the data-diversity gain keep growing with buffer size? Both from div_700 (mirror 0.5, both-parent
# buffers, root 10 / reply 12 carried in its config). fork: cap 1M; control: cap 256k (unchanged).
cd "/Users/joshuadiegaardt/Documents/Co-evolutionary Chess Engines"
PY=.venv/bin/python
$PY -u main.py --resume runs/scaled_div_700 --run-name scaled_div1m_730 --generations 30 \
  --inherit-capacity 1048576 > runs/scaled_div1m_730.log 2>&1
$PY -u main.py --resume runs/scaled_div_700 --run-name scaled_div_730 --generations 30 \
  > runs/scaled_div_730.log 2>&1
$PY -u match.py runs/scaled_div1m_730/best runs/scaled_div_730/best --names div1m div256k \
  --openings 100 --out runs/match_div1m.json > runs/match_div1m.log 2>&1
