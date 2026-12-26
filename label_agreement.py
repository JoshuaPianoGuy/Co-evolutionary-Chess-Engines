"""Label agreement by position type (fresh runs plan.md, Stockfish depth 6, step 1).

Labels positions from a run's last generation of games at several depths and at a deeper
reference, and compares each depth's training targets with the reference's, split by position
type: quiet, captures available, in check, and sharp (reference best and second-best lines more
than --gap cp apart). Also scores a hybrid labeller: depth --lo by default, depth --hi when the
position is in check, has a capture available, or the depth---lo gap exceeds --gap.

    python label_agreement.py runs/scaled_eqc_ctrl --positions 3000 --depths 6 8 12 --ref-depth 16
"""
from __future__ import annotations

import argparse
import json
import os

import bulletchess as bc
import numpy as np

from config import Config
from engine import Features, make_targets
from profile_teacher import positions, run_depth


def gap(an):
    m = an["moves"]
    return abs(m[0][1] - m[1][1]) if len(m) >= 2 else 0


def metrics(lab, ref, tg, rtg, idx):
    idx = [i for i in idx if lab[i]["moves"] and ref[i]["moves"]]
    if not idx:
        return None
    rb = [ref[i]["moves"][0][0] for i in idx]
    dv = np.array([tg[i][1] - rtg[i][1] for i in idx])
    return {"n": len(idx),
            "best_agree": float(np.mean([lab[i]["moves"][0][0] == b for i, b in zip(idx, rb)])),
            "ref_best_in_top": float(np.mean([b in {m for m, _ in lab[i]["moves"]} for i, b in zip(idx, rb)])),
            "value_mae": float(np.mean(np.abs(dv))),
            "value_bias": float(np.mean(dv)),            # + = label too optimistic for the side to move
            "value_big_err": float(np.mean(np.abs(dv) > 0.3)),
            "policy_tv": float(np.mean([0.5 * np.abs(tg[i][0] - rtg[i][0]).sum() for i in idx]))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--positions", type=int, default=3000)
    ap.add_argument("--depths", type=int, nargs="+", default=[6, 8, 12])
    ap.add_argument("--ref-depth", type=int, default=16)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--gap", type=int, default=150, help="cp gap between best and second line = sharp")
    ap.add_argument("--lo", type=int, default=6)
    ap.add_argument("--hi", type=int, default=8)
    ap.add_argument("--out")
    a = ap.parse_args()
    cfg = Config(**{k: v for k, v in json.load(open(os.path.join(a.run, "config.json"))).items()
                    if k in Config.__dataclass_fields__})
    fens = positions(a.run, a.positions, np.random.default_rng(0))
    boards = [bc.Board.from_fen(f) for f in fens]
    feats = [Features(b) for b in boards]
    labels, ms = {}, {}
    for d in a.depths + [a.ref_depth]:
        labels[d], ms[d] = run_depth(cfg, d, fens, a.workers)
        print(f"depth {d}: {ms[d]:.1f} ms/call ({a.workers} parallel)", flush=True)
    tg = {d: [make_targets(f, an, cfg) for f, an in zip(feats, labels[d])] for d in labels}
    ref, rtg = labels[a.ref_depth], tg[a.ref_depth]

    check = [b in bc.CHECK for b in boards]
    capt = [not c and any(m.is_capture(b) for m in b.legal_moves()) for b, c in zip(boards, check)]
    cats = {"all": range(len(fens)),
            "quiet": [i for i in range(len(fens)) if not check[i] and not capt[i]],
            "captures": [i for i in range(len(fens)) if capt[i]],
            "check": [i for i in range(len(fens)) if check[i]],
            "sharp(ref)": [i for i in range(len(fens)) if gap(ref[i]) > a.gap]}

    # hybrid: lo by default, hi when in check, capture available, or the lo-depth gap is large
    lo, hi = labels[a.lo], labels[a.hi]
    use_hi = [check[i] or capt[i] or gap(lo[i]) > a.gap for i in range(len(fens))]
    hyb = [hi[i] if use_hi[i] else lo[i] for i in range(len(fens))]
    htg = [tg[a.hi][i] if use_hi[i] else tg[a.lo][i] for i in range(len(fens))]
    share = float(np.mean(use_hi))
    hyb_ms = ms[a.lo] + share * ms[a.hi]     # hi positions are labelled at lo first (the gap test)
    rows = {str(d): (labels[d], tg[d]) for d in a.depths} | {f"hyb{a.lo}/{a.hi}": (hyb, htg)}

    out = {"run": a.run, "positions": len(fens), "ref_depth": a.ref_depth, "gap": a.gap,
           "ms_per_call": {str(d): ms[d] for d in ms}, "hybrid_hi_share": share,
           "hybrid_ms_per_call": hyb_ms, "results": {}}
    print(f"\nreference depth {a.ref_depth}; hybrid uses depth {a.hi} on {share:.0%} of positions, "
          f"~{hyb_ms:.1f} ms/call vs {ms[a.hi]:.1f} at depth {a.hi}")
    for c, idx in cats.items():
        print(f"\n{c}: {len(idx)} positions ({len(idx) / len(fens):.0%})")
        print(f'  {"labels":>9} {"best=ref":>9} {"ref in top5":>12} {"value MAE":>10} {"bias":>8} '
              f'{"|err|>0.3":>10} {"policy TV":>10}')
        for name, (lab, t) in rows.items():
            r = metrics(lab, ref, t, rtg, list(idx))
            out["results"].setdefault(c, {})[name] = r
            if r:
                print(f'  {name:>9} {r["best_agree"]:9.3f} {r["ref_best_in_top"]:12.3f} {r["value_mae"]:10.4f} '
                      f'{r["value_bias"]:+8.4f} {r["value_big_err"]:10.3f} {r["policy_tv"]:10.3f}')
    path = a.out or os.path.join(a.run, "label_agreement.json")
    json.dump(out, open(path, "w"), indent=1)
    print(f"\nsaved {path}")


if __name__ == "__main__":
    main()
