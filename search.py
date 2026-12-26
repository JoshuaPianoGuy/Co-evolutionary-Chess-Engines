"""Alpha-beta search over the engine's policy-pruned tree (cfg.search_algo = "alphabeta").

It searches exactly the same tree as the batched search in engine.py: every node expands its
policy's top-k moves (top_k_root at the root, top_k_reply below), leaves take the value head,
optionally extended by the capture-only quiescence search. Alpha-beta only skips subtrees that
cannot change the result, so the chosen move is the same as the full-tree minimax, including
the policy-rank tie-break at the root. What makes it faster:

  * NumPy forward pass. MLX costs ~0.1 ms per call whatever the batch, which suits evaluating
    a whole tree level at once but not a depth-first search; NumPy costs ~17 us for one
    position. The weights are copied from the engine's MLX arrays after every learning step.
  * Alpha-beta with move ordering: transposition-table move first, then the children's static
    evaluations (each node's children are evaluated in one batch when it is expanded).
  * Transposition table and evaluation cache keyed by the board hash (side to move, castling,
    en passant and the halfmove clock are part of it). TT values are reused only at exactly the
    same remaining depth, so results never depend on earlier, deeper searches. Both are kept
    between moves while the weights are unchanged (benchmark and Elo games) and cleared after
    every learning step (co-evolution games).
  * Iterative deepening, so the TT orders each iteration with the previous one's best moves.

Known approximation (shared with every hashed search): repetition draws depend on the move
history, which the hash ignores, so a TT entry can carry a value computed along another path.
"""
from __future__ import annotations

import numpy as np
import bulletchess as bc

from engine import MAX_ACTIVE, PAD, WIN_SCORE, _captures

_TYPES = (bc.PAWN, bc.KNIGHT, bc.BISHOP, bc.ROOK, bc.QUEEN, bc.KING)
_PIECES = {c: [bc.Piece(c, t) for t in _TYPES] for c in (bc.WHITE, bc.BLACK)}
_CASTLE = {bc.WHITE: (bc.WHITE_KINGSIDE, bc.WHITE_QUEENSIDE, bc.BLACK_KINGSIDE, bc.BLACK_QUEENSIDE),
           bc.BLACK: (bc.BLACK_KINGSIDE, bc.BLACK_QUEENSIDE, bc.WHITE_KINGSIDE, bc.WHITE_QUEENSIDE)}
_OFFSETS = (np.arange(12) * 64).repeat(64).reshape(12, 64)


def encode_position(board):
    """Feature indices as engine.encode_position (same set, different order), from bitboards:
    own pieces 0-5, opponent's 6-11, squares flipped vertically when black is to move
    (a byte swap of each bitboard), then the 4 castling bits (us K, us Q, them K, them Q)."""
    turn = board.turn
    other = bc.BLACK if turn == bc.WHITE else bc.WHITE
    bbs = np.array([int(board[p]) for p in _PIECES[turn] + _PIECES[other]], dtype=np.uint64)
    if turn == bc.BLACK:
        bbs = bbs.byteswap()
    bits = np.unpackbits(bbs.view(np.uint8).reshape(12, 8), axis=1, bitorder="little")
    feats = _OFFSETS[bits.astype(bool)]
    cr = board.castling_rights
    cast = [768 + i for i, c in enumerate(_CASTLE[turn]) if c in cr]
    idx = np.full(MAX_ACTIVE, PAD, dtype=np.int32)
    n = len(feats)
    idx[:n] = feats + np.nonzero(bits.ravel())[0] % 64
    idx[n:n + len(cast)] = cast
    return idx, None

EXACT, LOWER, UPPER = 0, 1, 2
_PT_IDX = {bc.PAWN: 0, bc.KNIGHT: 1, bc.BISHOP: 2, bc.ROOK: 3, bc.QUEEN: 4, bc.KING: 5}
MAX_CACHE = 400_000          # entries; the caches are cleared when they grow past this


def encode_moves_fast(board, moves):
    """Same output as engine.encode_moves (minus the move list), without string handling."""
    flip = 0 if board.turn == bc.WHITE else 56
    n = len(moves)
    fr = np.empty(n, np.int32); to = np.empty(n, np.int32); under = np.zeros(n, np.float32)
    for i, m in enumerate(moves):
        o = m.origin
        fr[i] = o.index() ^ flip
        to[i] = (m.destination.index() ^ flip) + 64 * _PT_IDX[board[o].piece_type]
        if m.is_promotion() and m.promotion != bc.QUEEN:
            under[i] = 1.0
    return fr, to, under


class NumpyNet:
    """Inference-only copy of the network (see engine._forward)."""

    def __init__(self, P, cfg):
        self.W1 = P["W1"].copy()
        self.W1[PAD] = 0.0                      # padding row contributes nothing (= the mask)
        self.b1, self.W2, self.b2 = P["b1"], P["W2"], P["b2"]
        self.W2b, self.b2b = P.get("W2b"), P.get("b2b")
        self.w3, self.b3 = P["w3"], P["b3"]               # (trunk, 1) scalar or (trunk, 3) WDL
        self.Wf, self.bf, self.Wt, self.bt = P["Wf"], P["bf"], P["Wt"], P["bt"]
        if "Wc" in P or "Wh" in P:
            raise NotImplementedError("policy_pair_dim / policy_hidden are offline-only (head_lab) for now")
        self.calls = 0

    def __call__(self, idx, policy):
        """idx (n, MAX_ACTIVE) -> values (n,) and, if policy, accumulators for the policy heads."""
        self.calls += 1
        acc = self.W1[idx].sum(axis=1)
        acc += self.b1
        np.clip(acc, 0.0, 1.0, out=acc)
        h = np.maximum(acc @ self.W2 + self.b2, 0.0)
        if self.W2b is not None:
            h = np.maximum(h @ self.W2b + self.b2b, 0.0)
        z = h @ self.w3 + self.b3
        if z.shape[1] == 3:                     # WDL head: P(win) - P(loss)
            e = np.exp(z - z.max(axis=1, keepdims=True))
            v = (e[:, 0] - e[:, 2]) / e.sum(axis=1)
        else:
            v = np.tanh(z[:, 0])
        return v, (acc if policy else None)


class AlphaBeta:
    def __init__(self, cfg, iterative=True):
        self.cfg = cfg
        self.iterative = iterative
        self.piece_to = cfg.policy_head == "piece_to"
        self.kmax = max(cfg.top_k_root, cfg.top_k_reply)
        self.net = None
        self.evals = {}      # hash -> [value, top moves in policy order or None, accumulator or None]
        self.tt = {}         # (hash, k) -> (depth, value, flag, best move)
        self.stats = {"nodes": 0, "qnodes": 0, "evals": 0, "tt_cuts": 0}

    def set_params(self, P):
        self.net = NumpyNet(P, self.cfg)
        self.evals.clear()
        self.tt.clear()

    # ---- evaluation
    def _eval(self, items, policy):
        """items: [(hash, idx)] not yet (fully) cached. Stores value, plus accumulator if policy."""
        if not items:
            return
        idx = np.stack([i for _, i in items]) if len(items) > 1 else items[0][1][None]
        v, acc = self.net(idx, policy)
        self.stats["evals"] += len(items)
        for j, (key, _) in enumerate(items):
            e = self.evals.get(key)
            if e is None:
                self.evals[key] = [float(v[j]), None, acc[j] if policy else None]
            elif policy:
                e[2] = acc[j]

    def _top(self, board, key):
        """The node's legal moves in policy order, top kmax (computed once per position)."""
        e = self.evals[key]
        if e[1] is None:
            moves = board.legal_moves()
            fr, to, under = encode_moves_fast(board, moves)
            acc = e[2]
            if acc is None:
                _, a = self.net(encode_position(board)[0][None], True)
                acc = a[0]
            pf = acc[None] @ self.net.Wf + self.net.bf          # (1, 64): same rounding as a batch
            pt = acc[None] @ self.net.Wt + self.net.bt
            lg = pf[0][fr] + pt[0][to if self.piece_to else to % 64] \
                - self.cfg.underpromotion_penalty * under
            e[1] = [moves[r] for r in np.argsort(-lg)[: self.kmax]]
            e[2] = None                                         # accumulator no longer needed
        return e[1]

    def _children(self, board, key, k, policy):
        """[(move, terminal score from the child's side or None, child hash)] for the top k."""
        return self._expand(board, self._top(board, key)[:k], policy)

    def _expand(self, board, moves, policy):
        """Children for `moves`, evaluated in one batch (with policy accumulators if policy)."""
        kids, todo = [], []
        for m in moves:
            board.apply(m)
            if board in bc.CHECKMATE:
                kids.append((m, -WIN_SCORE, None))              # side to move at the child is mated
            elif board in bc.DRAW:
                kids.append((m, 0.0, None))
            else:
                ck = hash(board)
                e = self.evals.get(ck)
                if e is None or (policy and e[1] is None and e[2] is None):
                    todo.append((ck, encode_position(board)[0]))
                kids.append((m, None, ck))
            board.undo()
        seen = set()
        self._eval([t for t in todo if not (t[0] in seen or seen.add(t[0]))], policy)
        return kids

    # ---- quiescence: capture-only negamax with stand-pat (same tree as Engine._qbuild)
    def _qsearch(self, board, key, qd, alpha, beta):
        self.stats["qnodes"] += 1
        best = self.evals[key][0]                               # stand pat
        if qd == 0 or best >= beta:
            return best
        alpha = max(alpha, best)
        kids, todo = [], []
        for m in _captures(board, self.cfg.qsearch_k):
            board.apply(m)
            if board in bc.CHECKMATE:
                kids.append((m, WIN_SCORE, None))               # this node's mover delivers mate
            elif board in bc.DRAW:
                kids.append((m, 0.0, None))
            else:
                ck = hash(board)
                if ck not in self.evals:
                    todo.append((ck, encode_position(board)[0]))
                kids.append((m, None, ck))
            board.undo()
        seen = set()
        self._eval([t for t in todo if not (t[0] in seen or seen.add(t[0]))], False)
        for m, s, ck in kids:
            if s is None:
                board.apply(m)
                s = -self._qsearch(board, ck, qd - 1, -beta, -alpha)
                board.undo()
            if s > best:
                best = s
                if best >= beta:
                    break
                alpha = max(alpha, best)
        return best

    # ---- main search (fail-soft negamax); `key` is the node's hash, already evaluated
    def _search(self, board, key, depth, alpha, beta, k):
        if depth == 0:
            qd = self.cfg.qsearch_depth
            return self._qsearch(board, key, qd, alpha, beta) if qd > 0 else self.evals[key][0]
        self.stats["nodes"] += 1
        tkey = (key, k)
        ent = self.tt.get(tkey)
        tt_move = None
        if ent is not None:
            if ent[0] == depth:
                d, v, flag, tt_move = ent
                if flag == EXACT or (flag == LOWER and v >= beta) or (flag == UPPER and v <= alpha):
                    self.stats["tt_cuts"] += 1
                    return v
            else:
                tt_move = ent[3]
        if depth == 1:
            best, best_move = self._leaf_parent(board, key, alpha, beta, k, tt_move)
        else:
            best, best_move = self._interior(board, key, depth, alpha, beta, k, tt_move)
        flag = LOWER if best >= beta else UPPER if best <= alpha else EXACT
        self.tt[tkey] = (depth, best, flag, best_move)
        return best

    def _leaf_parent(self, board, key, alpha, beta, k, tt_move):
        """depth 1: children are leaves. Evaluate the first child (TT move, else best policy
        move) alone, the rest in one batch only if it does not already cause a cutoff."""
        top = self._top(board, key)[:k]
        if tt_move in top:
            top = [tt_move] + [m for m in top if m != tt_move]
        qd = self.cfg.qsearch_depth
        best, best_move = -np.inf, None
        for chunk in (top[:1], top[1:]):
            kids = self._expand(board, chunk, False)
            if len(kids) > 1:          # best static score first (the leaf value when qd == 0)
                kids.sort(key=lambda t: t[1] if t[1] is not None else self.evals[t[2]][0])
            for m, term, ck in kids:
                if term is not None:
                    s = -term
                elif qd == 0:
                    s = -self.evals[ck][0]
                else:
                    board.apply(m)
                    s = -self._qsearch(board, ck, qd, -beta, -max(alpha, best))
                    board.undo()
                if s > best:
                    best, best_move = s, m
                    if best >= beta:
                        return best, best_move
        return best, best_move

    def _interior(self, board, key, depth, alpha, beta, k, tt_move):
        kids = self._children(board, key, k, policy=depth >= 2)

        def order(t):
            i, (m, term, ck) = t
            s = -term if term is not None else -self.evals[ck][0]
            return (m != tt_move, -s, i)
        best, best_move = -np.inf, None
        for _, (m, term, ck) in sorted(enumerate(kids), key=order):
            if term is not None:
                s = -term
            else:
                board.apply(m)
                s = -self._search(board, ck, depth - 1, -beta, -max(alpha, best), self.cfg.top_k_reply)
                board.undo()
            if s > best:
                best, best_move = s, m
                if best >= beta:
                    break
        return best, best_move

    def choose(self, board, feats, plies):
        """Best root move: argmax of (value - 1e-6 * policy rank), as in Engine.choose_move."""
        if len(self.evals) > MAX_CACHE or len(self.tt) > MAX_CACHE:
            self.evals.clear(); self.tt.clear()
        key = hash(board)
        e = self.evals.get(key)
        if e is None or (e[1] is None and e[2] is None):
            self._eval([(key, feats.idx)], True)
        # root moves in policy order; rank = position in this list (the tie-break)
        root = self._children(board, key, self.cfg.top_k_root, policy=plies >= 2)
        rank = {m: i for i, (m, _, _) in enumerate(root)}
        self.last_root = [m for m, term, _ in root if term is None]   # non-terminal, policy order
        prev_best = None
        for d in (range(1, plies + 1) if self.iterative else (plies,)):
            policy = d >= 2
            if policy:
                self._children(board, key, self.cfg.top_k_root, True)   # children's policy
            # search the previous iteration's best first: tightens the window for the rest
            order = sorted(root, key=lambda t: (t[0] != prev_best, rank[t[0]]))
            best, best_s = None, -np.inf
            for m, term, ck in order:
                r = rank[m]
                alpha = best_s + 1e-6 * r                       # m must beat best_s after its rank penalty
                if term is not None:
                    v = -term
                elif d == 1 and self.cfg.qsearch_depth == 0:
                    v = -self.evals[ck][0]
                else:
                    board.apply(m)
                    v = -self._search(board, ck, d - 1, -np.inf, -alpha, self.cfg.top_k_reply)
                    board.undo()
                if v - 1e-6 * r > best_s:                       # v > alpha: exact (beta = +inf)
                    best, best_s = m, v - 1e-6 * r
            prev_best = best
        return best
