"""One game between two players, with Stockfish analysing every ply.

The analysis of each position serves three purposes at once:
  * lifetime-learning targets (value + MultiPV policy) for the engines,
  * centipawn loss of the move that led here (scored against the previous ply's best),
  * adjudication if the ply cap is reached.
"""
from __future__ import annotations

import math
import time

import bulletchess as bc
import numpy as np

from engine import Features, make_targets, raw_label, value_rows

CPL_CAP = 1000


def _offline_positions(board, player, played, n, rng):
    """Up to n root candidates the player's last search considered but did not play, sampled
    without replacement with weight 1 / (policy rank + 1) (realistic alternatives first)."""
    cand = [m for m in (getattr(player, "last_root", None) or []) if m != played]
    if not cand or n <= 0:
        return []
    w = 1.0 / np.arange(1, len(cand) + 1)
    pick = rng.choice(len(cand), size=min(n, len(cand)), replace=False, p=w / w.sum())
    return [cand[i] for i in sorted(pick)]


def play_game(white, black, teacher, cfg, learning=True, max_plies=None, sample_plies=0,
              off_teacher=None):
    """sample_plies > 0: players that support it sample their first moves from their own policy.
    off_teacher: a (shallower) Stockfish for cfg.offline_rows positions just off the game line."""
    max_plies = max_plies or cfg.max_plies
    board = bc.Board()
    teacher.new_game()
    n_off = getattr(cfg, "offline_rows", 0) if (learning and off_teacher is not None) else 0
    if n_off:
        off_teacher.new_game()
        off_rng = np.random.default_rng()
    off_count = 0
    players = {bc.WHITE: white, bc.BLACK: black}
    cpl = {bc.WHITE: [], bc.BLACK: []}
    prev_best = None          # best score for the side that just moved, from its perspective
    result, reason = None, None
    t0 = time.perf_counter()
    plies = 0
    moves = []
    labels = []               # (raw label, +1 if white is to move there else -1): result filled in at the end

    while True:
        if board in bc.CHECKMATE:
            result = 0.0 if board.turn == bc.WHITE else 1.0
            reason = "checkmate"
            graded = result
        elif board in bc.DRAW:
            result, reason = 0.5, "draw"
            if board in bc.STALEMATE or board in bc.INSUFFICIENT_MATERIAL or prev_best is None:
                graded = 0.5
            else:
                # repetition / 50-move: grade by the eval before the drawing move
                # (prev_best is from the perspective of the side that just moved)
                s = -prev_best if board.turn == bc.WHITE else prev_best
                graded = 0.5 + 0.5 * math.tanh(s / cfg.graded_cp_scale)
        if result is not None:
            break

        analysis = teacher.analyse(board.fen())
        mover = board.turn
        if prev_best is not None and plies - 1 >= sample_plies:
            # (sampled opening moves are excluded: ACPL measures the engines' searched play)
            # score after the move, from the previous mover's perspective, is -analysis.score
            loss = max(0, prev_best - (-analysis["score"]))
            cpl[bc.BLACK if mover == bc.WHITE else bc.WHITE].append(min(loss, CPL_CAP))

        if plies >= max_plies:
            s = analysis["score"] if mover == bc.WHITE else -analysis["score"]
            result = 1.0 if s >= cfg.adjudicate_cp else 0.0 if s <= -cfg.adjudicate_cp else 0.5
            reason = "adjudicated"
            graded = 0.5 + 0.5 * math.tanh(s / cfg.graded_cp_scale)
            break

        feats = Features(board)
        p = players[mover]
        searched = False
        if plies < sample_plies and hasattr(p, "sample_move"):
            move = p.sample_move(board, feats, cfg.opening_temp)
        else:
            if hasattr(p, "last_root"):
                p.last_root = None
            move = p.choose_move(board, feats)
            searched = True
        moves.append(move.uci())
        if learning:
            targets = make_targets(feats, analysis, cfg)
            raw = raw_label(feats, analysis)
            stm = 1 if mover == bc.WHITE else -1
            labels.append((raw, stm))
            vrows = value_rows(board, feats, analysis, cfg) if getattr(cfg, "value_rows", False) else []
            labels.extend((r[8], -stm) for r in vrows)
            players[mover].learn(feats, targets, raw, vrows)
            other = players[bc.BLACK if mover == bc.WHITE else bc.WHITE]
            if cfg.learn_from_opponent_positions and other is not players[mover]:
                other.learn(feats, targets, raw, vrows)
            for m in (_offline_positions(board, p, move, n_off, off_rng) if n_off and searched else ()):
                board.apply(m)
                if not (board in bc.CHECKMATE or board in bc.DRAW):
                    of = Features(board)
                    an = off_teacher.analyse(board.fen())
                    oraw = raw_label(of, an)
                    labels.append((oraw, -stm))          # the opponent is to move there
                    ot = make_targets(of, an, cfg)
                    players[mover].add_rows(of, ot, oraw)
                    if cfg.learn_from_opponent_positions and other is not players[mover]:
                        other.add_rows(of, ot, oraw)
                    off_count += 1
                board.undo()
        prev_best = analysis["score"]
        board.apply(move)
        plies += 1

    # game result for the side to move in every labelled position (value-policy-plans.md §3)
    for raw, stm in labels:
        raw["res"] = int(round(2 * result - 1)) * stm

    def acpl(c):
        return sum(cpl[c]) / len(cpl[c]) if cpl[c] else 0.0

    return {
        "result": result,           # from white's perspective
        "graded": graded,           # graded outcome in [0, 1], white's perspective
        "reason": reason,
        "plies": plies,
        "acpl_white": acpl(bc.WHITE),
        "acpl_black": acpl(bc.BLACK),
        "seconds": time.perf_counter() - t0,
        "line": moves,               # UCI moves played
        "offline_rows": off_count,   # extra labelled positions just off the game line
    }
