"""Ancestry of a run's population from pedigree.jsonl: how fast lineages die out.

For every generation and side:
  founders   how many generation-0 individuals are still ancestors of someone alive
             (through either parent; elites and migrants count as their own descendants)
  top_share  share of the living population that descends from the most widespread founder
  tmrca      generations back to the most recent common ancestor of the whole side (one
             individual that is an ancestor of everyone alive); None if there is none yet
  tmrca_isl  with islands: the same per island, averaged over islands

    python pedigree_analysis.py runs/fresh_seed_100
    python pedigree_analysis.py runs/fresh_seed_100 --every 5 --out runs/fresh_seed_100/pedigree_summary.json
"""
from __future__ import annotations

import argparse
import json
import os


def analyse(rows, side):
    gen_of, anc = {}, {}            # id -> generation; id -> ancestor bitset over all ids (incl. itself)
    bit = {}
    founders = None
    out = []
    for r in rows:
        g, pop = r["generation"], r[side]
        for ind in pop:
            i = ind["id"]
            if i not in bit:
                bit[i] = 1 << len(bit)
                gen_of[i] = g
            a = bit[i]
            for p in ind["parents"]:
                a |= anc.get(p, 0)
            anc[i] = a
        if founders is None:
            founders = [ind["id"] for ind in pop]
        alive = [ind["id"] for ind in pop]
        fcount = [sum(1 for i in alive if anc[i] & bit[f]) for f in founders]
        # MRCA: the latest-born id whose bit is in every living individual's ancestor set
        common = anc[alive[0]]
        for i in alive[1:]:
            common &= anc[i]
        tmrca = None
        if common:
            latest = max((i for i, b in bit.items() if common & b), key=lambda i: gen_of[i])
            tmrca = g - gen_of[latest]
        rec = {"generation": g, "founders": sum(c > 0 for c in fcount),
               "top_share": max(fcount) / len(alive), "tmrca": tmrca}
        isl = [ind.get("island") for ind in pop]
        if any(x not in (None, 0) for x in isl):
            t = []
            for k in sorted(set(isl)):
                members = [i for i, x in zip(alive, isl) if x == k]
                c = anc[members[0]]
                for i in members[1:]:
                    c &= anc[i]
                if c:
                    latest = max((i for i, b in bit.items() if c & b), key=lambda i: gen_of[i])
                    t.append(g - gen_of[latest])
            rec["tmrca_isl"] = sum(t) / len(t) if t else None
            rec["founders_per_island"] = [
                sum(1 for f in founders if any(anc[i] & bit[f] for i, x in zip(alive, isl) if x == k))
                for k in sorted(set(isl))]
        out.append(rec)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--every", type=int, default=10, help="print every Nth generation")
    ap.add_argument("--out", help="default <run>/pedigree_summary.json")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(os.path.join(a.run, "pedigree.jsonl"))]
    res = {s: analyse(rows, s) for s in ("white", "black")}
    print(f"{'gen':>4} | {'founders W/B':>12} {'top share W/B':>14} {'TMRCA W/B':>10}")
    for w, b in zip(res["white"], res["black"]):
        if w["generation"] % a.every and w is not res["white"][-1]:
            continue
        t = lambda x: "-" if x["tmrca"] is None else str(x["tmrca"])
        line = (f"{w['generation']:>4} | {w['founders']:>5}/{b['founders']:<6} "
                f"{w['top_share']:>6.2f}/{b['top_share']:<7.2f} {t(w):>4}/{t(b):<5}")
        if "tmrca_isl" in w:
            line += f" | island TMRCA {w['tmrca_isl']}/{b['tmrca_isl']}  founders/island {w['founders_per_island']}/{b['founders_per_island']}"
        print(line)
    out = a.out or os.path.join(a.run, "pedigree_summary.json")
    json.dump(res, open(out, "w"), indent=1)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
