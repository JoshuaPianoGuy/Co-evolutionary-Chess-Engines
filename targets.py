"""Training targets from raw Stockfish labels (value-policy-plans.md §3, §5.2).

Raw labels are kept with every stored position, so targets are computed when a row is read,
from the *current* config: changing the policy temperature, the unlisted-move margin, the
value head (scalar / WDL) or the game-result mix applies to inherited buffers too, with no
relabelling.

Raw label of a position (all from the side to move's perspective):
    score   Stockfish cp of the best line (mates as +-(MATE_CP - n))
    wdl     Stockfish's win/draw/loss per mille for the best line, or None
    lk      indices (into the position's legal-move list) of the MultiPV moves, best first
    lcp     their cp scores
    res     game result for the side to move: +1 / 0 / -1, or None (unknown, e.g. mid-game)
"""
from __future__ import annotations

import numpy as np

CP_CLIP = 3000            # mate scores are clipped to this before any softmax / tanh


def wdl_from_cp(cp):
    """Fallback WDL for labels without Stockfish's own (rows stored before UCI_ShowWDL):
    a logistic model with 50% win at +100 cp (Stockfish's normalisation), symmetric loss."""
    cp = float(np.clip(cp, -CP_CLIP, CP_CLIP))
    w = 1.0 / (1.0 + np.exp(-(cp - 100.0) / 60.0))
    l = 1.0 / (1.0 + np.exp(-(-cp - 100.0) / 60.0))
    return np.array([w, max(0.0, 1.0 - w - l), l], np.float32)


def value_target(score, wdl, res, cfg, mix=True):
    """Scalar target tanh(cp/scale), or a WDL probability vector when cfg.value_head == "wdl";
    mixed with the game result as lambda*SF + (1-lambda)*result when the result is known."""
    lam = getattr(cfg, "value_result_lambda", 1.0)
    use_res = mix and res is not None and lam < 1.0
    if getattr(cfg, "value_head", "scalar") == "wdl":
        p = (np.asarray(wdl, np.float32) / 1000.0 if wdl is not None and sum(wdl) > 0
             else wdl_from_cp(score))
        p = p / p.sum()
        if use_res:
            p = lam * p + (1.0 - lam) * np.eye(3, dtype=np.float32)[1 - int(res)]
        return p.astype(np.float32)
    v = float(np.tanh(np.clip(score, -10 * CP_CLIP, 10 * CP_CLIP) / cfg.value_cp_scale))
    return lam * v + (1.0 - lam) * float(res) if use_res else v


def policy_target(n_moves, lk, lcp, cfg):
    """Policy target over the legal moves: softmax(cp / T) over the MultiPV moves. Moves
    Stockfish did not list get 0 (cfg.policy_unlisted_margin_cp <= 0, the original target)
    or the score of the worst listed move minus that margin, so they share some probability."""
    pt = np.zeros(n_moves, np.float32)
    if len(lk) == 0 or n_moves == 0:
        return pt
    lk = np.asarray(lk, np.int64)
    cps = np.clip(np.asarray(lcp, np.float64), -CP_CLIP, CP_CLIP)
    margin = getattr(cfg, "policy_unlisted_margin_cp", 0.0)
    if margin > 0 and len(lk) < n_moves:
        full = np.full(n_moves, cps.min() - margin)
        full[lk] = cps
        w = np.exp((full - full.max()) / cfg.policy_temp_cp)
        return (w / w.sum()).astype(np.float32)
    w = np.exp((cps - cps.max()) / cfg.policy_temp_cp)
    w /= w.sum()
    np.add.at(pt, lk, w.astype(np.float32))
    return pt
