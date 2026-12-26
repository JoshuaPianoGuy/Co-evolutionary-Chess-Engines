"""NNUE-lite engine: sparse perspective features -> accumulator -> (value head, from/to policy head).

Genomes live as dicts of numpy float32 arrays (cheap to pickle between processes and to
mutate/crossover). Each Engine converts its genome into MLX arrays for search and learning.
"""
from __future__ import annotations

import os
import time

import numpy as np
import bulletchess as bc
import mlx.core as mx

from targets import policy_target, value_target

if os.environ.get("CCE_DEVICE", "cpu") == "cpu":
    mx.set_default_device(mx.cpu)

N_FEATURES = 768 + 4          # 12 piece types x 64 squares + 4 castling bits
PAD = N_FEATURES              # padding row (masked out)
MAX_ACTIVE = 36               # 32 pieces + 4 castling bits
PIECE_IDX = {"P": 0, "N": 1, "B": 2, "R": 3, "Q": 4, "K": 5}
WIN_SCORE = 2.0               # search score for delivering mate (beyond the tanh range)


# ----------------------------------------------------------------------------- features

def encode_position(board):
    """Active feature indices from the side-to-move's perspective (board flipped for black)."""
    placement, turn, castling = board.fen().split(" ", 3)[:3]
    white = turn == "w"
    idx = np.full(MAX_ACTIVE, PAD, dtype=np.int32)
    n = 0
    rank, file = 7, 0
    for c in placement:
        if c == "/":
            rank -= 1
            file = 0
        elif c.isdigit():
            file += int(c)
        else:
            sq = rank * 8 + file
            if not white:
                sq ^= 56
            own = c.isupper() == white
            idx[n] = ((0 if own else 6) + PIECE_IDX[c.upper()]) * 64 + sq
            n += 1
            file += 1
    us_k, us_q, th_k, th_q = ("K", "Q", "k", "q") if white else ("k", "q", "K", "Q")
    for i, flag in enumerate((us_k, us_q, th_k, th_q)):
        if flag in castling:
            idx[n] = 768 + i
            n += 1
    mask = np.zeros(MAX_ACTIVE, dtype=np.float32)
    mask[:n] = 1.0
    return idx, mask


def encode_moves(board, moves=None):
    """Legal moves + their (from, to) squares in side-to-move perspective.

    `to` is the plain to-square (0-63) plus 64 x the moving piece's type, so a "piece_to"
    policy head can use it directly and a "fromto" head uses `to % 64`.
    """
    if moves is None:
        moves = board.legal_moves()
    flip = 0 if board.turn == bc.WHITE else 56
    fr = np.fromiter((m.origin.index() ^ flip for m in moves), dtype=np.int32, count=len(moves))
    to = np.fromiter((m.destination.index() ^ flip for m in moves), dtype=np.int32, count=len(moves))
    pc = np.fromiter((PIECE_IDX[str(board[m.origin])[0].upper()] for m in moves),
                     dtype=np.int32, count=len(moves))
    under = np.fromiter((m.is_promotion() and m.promotion != bc.QUEEN for m in moves),
                        dtype=np.float32, count=len(moves))
    return moves, fr, to + 64 * pc, under


class Features:
    """Everything about a position that doesn't depend on the network; computed once per ply."""
    __slots__ = ("idx", "mask", "moves", "fr", "to", "under", "uci")

    def __init__(self, board):
        self.idx, self.mask = encode_position(board)
        self.moves, self.fr, self.to, self.under = encode_moves(board)
        self.uci = [m.uci() for m in self.moves]


# material values for MVV-LVA capture ordering in quiescence search
_PIECE_VALUE = {"P": 1, "N": 3, "B": 3, "R": 5, "Q": 9, "K": 0}


def _captures(board, k):
    """Up to k captures, most valuable victim first, then least valuable attacker."""
    caps = []
    for m in board.legal_moves():
        if m.is_capture(board):
            # (in check, stand-pat is optimistic; acceptable at this depth and kept for speed)
            victim = board[m.destination]
            vv = _PIECE_VALUE[str(victim)[0].upper()] if victim is not None else 1   # en passant
            caps.append((10 * vv - _PIECE_VALUE[str(board[m.origin])[0].upper()], m))
    caps.sort(key=lambda t: -t[0])
    return [m for _, m in caps[:k]]


def _pad_len(n, sizes=(1, 8, 32, 64, 128, 256, 512, 1024)):
    for s in sizes:
        if n <= s:
            return s
    return n


# ----------------------------------------------------------------------------- genome

def n_to(cfg):
    return 6 * 64 if cfg.policy_head == "piece_to" else 64


def param_shapes(cfg):
    acc, trunk = cfg.acc_size, cfg.trunk_size
    s = {"W1": (N_FEATURES + 1, acc), "b1": (acc,), "W2": (acc, trunk), "b2": (trunk,)}
    if cfg.trunk_layers >= 2:
        s |= {"W2b": (trunk, trunk), "b2b": (trunk,)}
    nv = 3 if getattr(cfg, "value_head", "scalar") == "wdl" else 1
    s |= {"w3": (trunk, nv), "b3": (nv,),
          "Wf": (acc, 64), "bf": (64,), "Wt": (acc, n_to(cfg)), "bt": (n_to(cfg),)}
    hp = getattr(cfg, "policy_hidden", 0)
    if hp:  # hidden policy layer, residual to the linear head (policy-bottleneck-plan.md)
        s |= {"Wh": (acc, hp), "bh": (hp,), "Whf": (hp, 64), "Wht": (hp, n_to(cfg))}
    d = getattr(cfg, "policy_pair_dim", 0)
    if d:   # pairwise from x to term (policy-bottleneck-plan.md step 4), see _move_logits_mx
        s |= {"Wc": (acc, d), "bc": (d,), "Pu": (64, d), "Pv": (n_to(cfg), d)}
    return s


def init_std(name, cfg):
    """He/LeCun-style init (∝ 1/sqrt(fan-in)); mutation sigma is a fixed fraction of this,
    which is the per-layer 1/sqrt(fan-in) mutation scaling of §4.3."""
    acc, trunk = cfg.acc_size, cfg.trunk_size
    return {
        "W1": 0.5 / np.sqrt(32), "b1": 0.0,          # fan-in = ~32 active features
        "W2": np.sqrt(2.0 / acc), "b2": 0.0,
        "W2b": np.sqrt(2.0 / trunk), "b2b": 0.0,
        "w3": 1.0 / np.sqrt(trunk), "b3": 0.0,
        "Wf": 1.0 / np.sqrt(acc), "bf": 0.0,
        "Wt": 1.0 / np.sqrt(acc), "bt": 0.0,
        "Wc": 1.0 / np.sqrt(acc), "bc": 0.0,
        "Wh": np.sqrt(2.0 / acc), "bh": 0.0,
        "Whf": 1.0 / np.sqrt(max(1, getattr(cfg, "policy_hidden", 0))),
        "Wht": 1.0 / np.sqrt(max(1, getattr(cfg, "policy_hidden", 0))),
        "Pu": max(1, getattr(cfg, "policy_pair_dim", 0)) ** -0.25,
        "Pv": max(1, getattr(cfg, "policy_pair_dim", 0)) ** -0.25,
    }[name]


def random_genome(cfg, rng: np.random.Generator):
    params = {}
    for k, shape in param_shapes(cfg).items():
        std = init_std(k, cfg)
        params[k] = (rng.standard_normal(shape) * std).astype(np.float32)
    params["b1"][:] = 0.5        # centre accumulator in the clipped-ReLU's linear range
    params["W1"][PAD] = 0.0
    for k in ("Wc", "bc", "Whf", "Wht"):   # pair term / hidden policy layer start at exactly 0
        if k in params:
            params[k][:] = 0.0
    clamp_params(params, cfg)
    lr = float(np.exp(rng.uniform(np.log(cfg.lr_init_min), np.log(cfg.lr_init_max))))
    if cfg.fixed_lr > 0:
        lr = cfg.fixed_lr
    g = {"params": params, "lr": lr}
    if getattr(cfg, "policy_lr_gene", False):
        g["lr_p"] = init_policy_lr(lr, cfg)
    return g


def add_pair_head(params, cfg, rng):
    """Give an existing genome the pairwise policy term (cfg.policy_pair_dim), with its context
    weights at zero: the policy's logits are unchanged until it learns, and the square
    embeddings are random so the gradient into the context weights is not zero."""
    d = cfg.policy_pair_dim
    if not d or "Wc" in params:
        return params
    acc = params["W1"].shape[1]
    params["Wc"] = np.zeros((acc, d), np.float32)
    params["bc"] = np.zeros(d, np.float32)
    s = d ** -0.25               # Pu[f] . Pv[t] elementwise ~ 1/sqrt(d): the term's scale is d-free
    params["Pu"] = (rng.standard_normal((64, d)) * s).astype(np.float32)
    params["Pv"] = (rng.standard_normal((params["Wt"].shape[1], d)) * s).astype(np.float32)
    return params


def add_policy_hidden(params, cfg, rng):
    """Give an existing genome the hidden policy layer (cfg.policy_hidden): random first layer,
    zero output layers, so the logits are unchanged until it learns (the output layers get
    gradient at once, the first layer once they are non-zero)."""
    hp = getattr(cfg, "policy_hidden", 0)
    if not hp or "Wh" in params:
        return params
    acc = params["W1"].shape[1]
    params["Wh"] = (rng.standard_normal((acc, hp)) * np.sqrt(2.0 / acc)).astype(np.float32)
    params["bh"] = np.zeros(hp, np.float32)
    params["Whf"] = np.zeros((hp, 64), np.float32)
    params["Wht"] = np.zeros((hp, params["Wt"].shape[1]), np.float32)
    return params


def init_policy_lr(lr, cfg):
    """Policy LR gene for a genome that has none: the value LR x policy_lr_init_scale."""
    return float(np.clip(lr * cfg.policy_lr_init_scale, *cfg.policy_lr_bounds))


# ----------------------------------------------------------------------------- network

def _heads(p, idx, mask, stopgrad=False, with_acc=False):
    """Value-head output z (B, 1) or WDL logits (B, 3), and the two policy heads' logits.
    stopgrad: the policy heads see the accumulator but send it no gradient (§5.4 option B)."""
    emb = p["W1"][idx] * mask[..., None]                      # (B, L, H)
    acc = mx.clip(emb.sum(axis=1) + p["b1"], 0.0, 1.0)        # clipped ReLU accumulator
    h = mx.maximum(acc @ p["W2"] + p["b2"], 0.0)
    if "W2b" in p:                                            # optional second trunk layer
        h = mx.maximum(h @ p["W2b"] + p["b2b"], 0.0)
    z = h @ p["w3"] + p["b3"]
    pa = mx.stop_gradient(acc) if stopgrad else acc
    pf, pt = pa @ p["Wf"] + p["bf"], pa @ p["Wt"] + p["bt"]
    if "Wh" in p:                                             # hidden policy layer (residual)
        hh = mx.maximum(pa @ p["Wh"] + p["bh"], 0.0)
        pf, pt = pf + hh @ p["Whf"], pt + hh @ p["Wht"]
    out = (z, pf, pt)
    return out + (pa,) if with_acc else out


def _move_logits_mx(p, pf, pt, pa, fr, to):
    """Logits of the listed moves (B, M): from-score + to-score, plus with policy_pair_dim a
    pairwise term sum_d c_d(position) * Pu[from, d] * Pv[to, d], so the same to-square can be
    good from one square and bad from another (a rank-d, position-dependent from x to score)."""
    lg = mx.take_along_axis(pf, fr, axis=1) + mx.take_along_axis(pt, to, axis=1)
    if "Wc" in p:
        c = pa @ p["Wc"] + p["bc"]                                # (B, d)
        lg = lg + (c[:, None, :] * p["Pu"][fr] * p["Pv"][to]).sum(axis=-1)
    return lg


def _value(z):
    """Search value in [-1, 1]: tanh of the scalar head, or P(win) - P(loss) of the WDL head."""
    if z.shape[1] == 3:
        q = mx.softmax(z, axis=1)
        return q[:, 0] - q[:, 2]
    return mx.tanh(z)[:, 0]


def _forward(p, idx, mask):
    z, pf, pt = _heads(p, idx, mask)
    return _value(z), pf, pt


forward = mx.compile(_forward)


def _loss(p, idx, mask, fr, to, lmask, ptarget, vtarget, sw, pw, wv, wp, stopgrad=False):
    """Minibatch loss. idx/mask (B, L); fr/to/lmask/ptarget (B, M); vtarget (B,) scalar or
    (B, 3) WDL; sw/pw (B,) per-row value / policy weights (0 = padding, or no policy target).
    Each loss is its weighted mean over the rows that have it."""
    z, pf, pt, pa = _heads(p, idx, mask, stopgrad, with_acc=True)
    logits = _move_logits_mx(p, pf, pt, pa, fr, to)
    logits = mx.where(lmask > 0, logits, -1e9)
    logp = logits - mx.logsumexp(logits, axis=1, keepdims=True)
    pol = -(ptarget * logp).sum(axis=1)
    if z.shape[1] == 3:                                       # WDL: cross-entropy
        val = -(vtarget * (z - mx.logsumexp(z, axis=1, keepdims=True))).sum(axis=1)
    else:
        val = mx.square(mx.tanh(z)[:, 0] - vtarget)
    val = (sw * val).sum() / mx.maximum(sw.sum(), 1e-6)
    pol = (pw * pol).sum() / mx.maximum(pw.sum(), 1e-6)
    return wv * val + wp * pol, (val, pol)


def heldout_metrics(p, idx, mask, fr, to, lmask, ptarget, vscalar, k):
    """Held-out diagnostics (§5.1), comparable across value heads and policy targets:
      value MSE    the search value (tanh, or P(win) - P(loss)) against tanh(cp / scale),
      policy CE    cross-entropy against the run's policy targets,
      top-1        the policy's top move is Stockfish's best,
      top-k        Stockfish's best is in the policy's top k (a top-k search can find it)."""
    z, pf, pt, pa = _heads(p, idx, mask, with_acc=True)
    vmse = mx.mean(mx.square(_value(z) - vscalar))
    logits = _move_logits_mx(p, pf, pt, pa, fr, to)
    logits = mx.where(lmask > 0, logits, -1e9)
    pce = mx.mean(-(ptarget * (logits - mx.logsumexp(logits, axis=1, keepdims=True))).sum(axis=1))
    lg, tg = np.array(logits), np.array(ptarget)
    best = np.argmax(tg, axis=1)
    rank = (lg > np.take_along_axis(lg, best[:, None], axis=1)).sum(axis=1)
    return float(vmse), float(pce), float(np.mean(rank == 0)), float(np.mean(rank < k))


def heldout_top_moves(p, idx, mask, fr, to, lmask, with_value=False):
    """Index of the policy's top legal move per position (behavioural-diversity probe), and with
    with_value also the search value per position (side to move, in [-1, 1])."""
    z, pf, pt, pa = _heads(p, idx, mask, with_acc=True)
    logits = mx.where(lmask > 0, _move_logits_mx(p, pf, pt, pa, fr, to), -1e9)
    top = np.array(mx.argmax(logits, axis=1))
    return (top, np.array(_value(z)).reshape(-1)) if with_value else top


CLAMPED_KEYS = ("W2", "W2b", "w3", "Wf", "Wt")    # weights after the accumulator (biases unclamped)


def clamp_params(p, cfg):
    """NNUE-style weight clamping on a numpy genome (in place)."""
    for k in CLAMPED_KEYS:
        if k in p:
            np.clip(p[k], -cfg.weight_clip, cfg.weight_clip, out=p[k])
    if cfg.ft_weight_clip > 0:
        np.clip(p["W1"], -cfg.ft_weight_clip, cfg.ft_weight_clip, out=p["W1"])
    return p


DECAY_KEYS = ("W1", "W2", "W2b", "w3", "Wf", "Wt", "Wc", "Wh", "Whf", "Wht")   # weights, not biases
POLICY_KEYS = ("Wf", "bf", "Wt", "bt", "Wc", "bc", "Pu", "Pv",  # policy-head parameters: step at plr
               "Wh", "bh", "Whf", "Wht")


def _lr_of(k, lr, plr):
    return plr if k in POLICY_KEYS else lr


def _finish(p, new_p, lr, plr, wclip, ftclip, wd):
    """Decoupled weight decay (from the pre-step weights), then NNUE-style clamping."""
    for k in DECAY_KEYS:
        if k in new_p:
            new_p[k] = new_p[k] - _lr_of(k, lr, plr) * wd * p[k]
    for k in CLAMPED_KEYS:
        if k in new_p:
            new_p[k] = mx.clip(new_p[k], -wclip, wclip)
    new_p["W1"] = mx.clip(new_p["W1"], -ftclip, ftclip)   # ftclip = inf when disabled
    return new_p


def _make_steps(stopgrad):
    loss_grad = mx.value_and_grad(lambda *a: _loss(*a, stopgrad=stopgrad))

    # lr: every parameter except the policy head's, which steps at plr (= lr unless the run
    # gives the policy its own rate: policy_lr_scale or the policy LR gene)
    def sgd(p, idx, mask, fr, to, lmask, ptarget, vtarget, sw, pw, wv, wp, lr, plr, clip, wclip, ftclip, wd):
        (_, (val, pol)), g = loss_grad(p, idx, mask, fr, to, lmask, ptarget, vtarget, sw, pw, wv, wp)
        gnorm = mx.sqrt(sum(mx.sum(mx.square(x)) for x in g.values()))
        scale = mx.minimum(1.0, clip / (gnorm + 1e-6))
        new_p = {k: p[k] - _lr_of(k, lr, plr) * scale * g[k] for k in p}
        return _finish(p, new_p, lr, plr, wclip, ftclip, wd), val, pol

    def adam(p, m, v, idx, mask, fr, to, lmask, ptarget, vtarget, sw, pw, wv, wp, lr, plr, wclip, ftclip, wd):
        """Adam (beta 0.9/0.999, eps 1e-8, no bias correction, as mlx.optimizers.Adam's
        default), no gradient clipping."""
        (_, (val, pol)), g = loss_grad(p, idx, mask, fr, to, lmask, ptarget, vtarget, sw, pw, wv, wp)
        new_m = {k: 0.9 * m[k] + 0.1 * g[k] for k in p}
        new_v = {k: 0.999 * v[k] + 0.001 * mx.square(g[k]) for k in p}
        new_p = {k: p[k] - _lr_of(k, lr, plr) * new_m[k] / (mx.sqrt(new_v[k]) + 1e-8) for k in p}
        return _finish(p, new_p, lr, plr, wclip, ftclip, wd), new_m, new_v, val, pol

    return mx.compile(sgd), mx.compile(adam)


_STEPS = {}


def steps(stopgrad=False):
    """(sgd_step, adam_step), compiled once per process for each head-training mode."""
    if stopgrad not in _STEPS:
        _STEPS[stopgrad] = _make_steps(stopgrad)
    return _STEPS[stopgrad]


def to_wdl_head(params):
    """Scalar value head -> WDL head with (almost) the same search value: logits (z, d, -z) with
    a draw logit d = -4 give P(win) - P(loss) ~ tanh(z). Used when a run switches value_head."""
    w3, b3 = params["w3"], params["b3"]
    if w3.shape[1] == 3:
        return params
    params["w3"] = np.concatenate([w3, np.zeros_like(w3), -w3], axis=1).astype(np.float32)
    params["b3"] = np.array([b3[0], -4.0, -b3[0]], np.float32)
    return params


# mirror maps (§1b): file a <-> h, for positions without castling rights
_MIRROR_FEAT = np.arange(N_FEATURES + 1, dtype=np.int32)
_MIRROR_FEAT[:768] = (_MIRROR_FEAT[:768] // 64) * 64 + ((_MIRROR_FEAT[:768] % 64) ^ 7)


def mirror_row(row):
    """Left-right mirror of a replay row (labels unchanged), or the row itself if any castling
    right remains (castling breaks the symmetry)."""
    ix = row[0]
    if ((ix >= 768) & (ix < 772)).any():
        return row
    to = row[3]
    return (_MIRROR_FEAT[ix], row[1], row[2] ^ 7, (to // 64) * 64 + ((to % 64) ^ 7)) + tuple(row[4:])


# ----------------------------------------------------------------------------- engine

class Engine:
    """One individual's phenotype for one lifetime: network weights that change as it learns."""

    def __init__(self, params: dict, lr: float, cfg, learns: bool = True, replay=None,
                 inherited=None, reader=None, opt_state=None, vreplay=None, vinherited=None,
                 lr_p=None):
        self.cfg = cfg
        self.lr = lr
        self.learns = learns and cfg.learning
        self.piece_to = cfg.policy_head == "piece_to"
        # this lifetime's replay buffers of engine rows (see learn); carried between an
        # individual's games by the caller (inheritance goes through `inherited` below).
        # replay: positions with policy + value targets; vreplay: value-only rows (§2a)
        self.replay = replay if replay is not None else []
        self.vreplay = vreplay if vreplay is not None else []
        # inherited replay buffers (cfg.replay_inherit): ids of stored positions from the
        # lineage's earlier lifetimes, read through `reader` (positions.Reader)
        self.inherited = inherited if inherited is not None else np.zeros(0, np.int64)
        self.vinherited = vinherited if vinherited is not None else np.zeros(0, np.int64)
        self.reader = reader
        self.new_rows = []           # positions learned from in this Engine's game(s), for storage
        self.new_vrows = []          # value-only rows created in them
        self.adam = getattr(cfg, "optimizer", "sgd") == "adam"
        self.mode = getattr(cfg, "head_training", "joint")
        self._sgd, self._adam = steps(self.mode == "stopgrad")
        if self.adam:
            # moments live for one lifetime: carried between its games, reset at birth.
            # "alternate" keeps a second set for the policy steps (keys "pol:<name>")
            keys = list(params) + ([f"pol:{k}" for k in params] if self.mode == "alternate" else [])
            st = opt_state or {}
            z = lambda k: params[k.split(":")[-1]]
            self._m = {k: mx.array(st[k][0] if k in st else np.zeros_like(z(k))) for k in keys}
            self._v = {k: mx.array(st[k][1] if k in st else np.zeros_like(z(k))) for k in keys}
        # policy-head LR: the policy LR gene if the genome has one, else lr x policy_lr_scale
        plr = lr_p if lr_p is not None else lr * getattr(cfg, "policy_lr_scale", 1.0)
        if self.adam:
            lr, plr = lr * cfg.adam_lr_scale, plr * cfg.adam_lr_scale
        self._rng = np.random.default_rng()
        self.p = {k: mx.array(v) for k, v in params.items()}
        self._lr = mx.array(lr, dtype=mx.float32)
        self._plr = mx.array(plr, dtype=mx.float32)
        self._wd = mx.array(getattr(cfg, "weight_decay", 0.0), dtype=mx.float32)
        self._zero = mx.array(0.0, dtype=mx.float32)
        self._wv = mx.array(cfg.value_loss_weight, dtype=mx.float32)
        self._wp = mx.array(cfg.policy_loss_weight, dtype=mx.float32)
        self._clip = mx.array(cfg.grad_clip, dtype=mx.float32)
        self._wclip = mx.array(cfg.weight_clip, dtype=mx.float32)
        self._ftclip = mx.array(cfg.ft_weight_clip if cfg.ft_weight_clip > 0 else np.inf,
                                dtype=mx.float32)
        self.stats = {"updates": 0, "value_loss": 0.0, "policy_loss": 0.0,
                      "search_s": 0.0, "learn_s": 0.0, "moves": 0}
        self._ab = None              # alpha-beta searcher (search.py), built on first use
        self.last_root = None        # the last search's non-terminal root candidates (offline_rows)
        self._ab_stale = True        # its NumPy weights need refreshing (after a learning step)

    def export_params(self):
        mx.eval(self.p)
        return {k: np.array(v) for k, v in self.p.items()}

    def export_opt_state(self):
        if not self.adam:
            return None
        mx.eval(self._m, self._v)
        return {k: (np.array(self._m[k]), np.array(self._v[k])) for k in self._m}

    def _moments(self, pol):
        """The Adam moments a step uses: the policy set ("pol:" keys) or the main one."""
        if not pol:
            return ({k: self._m[k] for k in self.p}, {k: self._v[k] for k in self.p})
        return ({k: self._m["pol:" + k] for k in self.p}, {k: self._v["pol:" + k] for k in self.p})

    def _set_moments(self, pol, m, v):
        for k in self.p:
            key = "pol:" + k if pol else k
            self._m[key], self._v[key] = m[k], v[k]

    # ---- network helpers
    def _batch(self, encs):
        b = _pad_len(len(encs))
        idx = np.full((b, MAX_ACTIVE), PAD, dtype=np.int32)
        mask = np.zeros((b, MAX_ACTIVE), dtype=np.float32)
        for i, (ix, mk) in enumerate(encs):
            idx[i], mask[i] = ix, mk
        v, pf, pt = forward(self.p, mx.array(idx), mx.array(mask))
        mx.eval(v, pf, pt)
        return np.array(v), np.array(pf), np.array(pt)

    def _to(self, to):
        return to if self.piece_to else to % 64

    def _move_logits(self, pf, pt, fr, to, under):
        if "Wc" in self.p:
            raise NotImplementedError("policy_pair_dim is offline-only (head_lab) for now: "
                                      "the search does not use the pairwise term yet")
        return pf[fr] + pt[self._to(to)] - self.cfg.underpromotion_penalty * under

    # ---- quiescence (§4.4): capture-only tree below a leaf, evaluated in one batch later
    def _qbuild(self, board, depth, encs):
        node = (len(encs), [])
        encs.append(encode_position(board))
        if depth > 0:
            for m in _captures(board, self.cfg.qsearch_k):
                board.apply(m)
                if board in bc.CHECKMATE:
                    node[1].append(WIN_SCORE)          # capture mates: win for this node's mover
                elif board in bc.DRAW:
                    node[1].append(0.0)
                else:
                    node[1].append(self._qbuild(board, depth - 1, encs))
                board.undo()
        return node

    @staticmethod
    def _qvalue(node, v):
        """Negamax with stand-pat: the side to move may take the static eval or any capture."""
        i, kids = node
        best = float(v[i])
        for k in kids:
            s = k if isinstance(k, float) else -Engine._qvalue(k, v)
            best = max(best, s)
        return best

    # ---- opening diversity: sample a move from the engine's own policy (no search)
    def sample_move(self, board, feats: Features, temp: float):
        if len(feats.moves) == 1:
            return feats.moves[0]
        _, pf, pt = self._batch([(feats.idx, feats.mask)])
        z = self._move_logits(pf[0], pt[0], feats.fr, feats.to, feats.under) / max(temp, 1e-6)
        p = np.exp(z - z.max()); p /= p.sum()
        return feats.moves[int(self._rng.choice(len(p), p=p))]

    # ---- search: policy-pruned 2-ply minimax over the value head (§3.3)
    def choose_move(self, board, feats: Features):
        if getattr(self.cfg, "search_algo", "batched") == "alphabeta":
            return self._choose_alphabeta(board, feats)
        if getattr(self.cfg, "search_plies", 2) > 2:
            return self._choose_nply(board, feats, self.cfg.search_plies)
        t0 = time.perf_counter()
        moves = feats.moves
        if len(moves) == 1:
            return moves[0]
        _, pf, pt = self._batch([(feats.idx, feats.mask)])
        root_logits = self._move_logits(pf[0], pt[0], feats.fr, feats.to, feats.under)
        order = np.argsort(-root_logits)[: self.cfg.top_k_root]

        child_score = {}
        expand = []          # (root move index, child encoding, child moves enc)
        for i in order:
            m = moves[i]
            board.apply(m)
            if board in bc.CHECKMATE:
                board.undo()
                self.stats["search_s"] += time.perf_counter() - t0
                self.stats["moves"] += 1
                return m
            if board in bc.DRAW:
                child_score[i] = 0.0
            else:
                expand.append((i, encode_position(board), encode_moves(board)))
            board.undo()

        leaves = []          # encodings to evaluate with the value head
        leaf_owner = []      # (root move index) for each leaf
        fixed = {}           # root move index -> list of terminal leaf scores
        qencs = []           # all quiescence-node encodings (when qsearch is on)
        if expand:
            _, cpf, cpt = self._batch([e[1] for e in expand])
            for j, (i, _, (cmoves, cfr, cto, cunder)) in enumerate(expand):
                logits = self._move_logits(cpf[j], cpt[j], cfr, cto, cunder)
                replies = np.argsort(-logits)[: self.cfg.top_k_reply]
                board.apply(moves[i])
                for r in replies:
                    board.apply(cmoves[r])
                    if board in bc.CHECKMATE:
                        fixed.setdefault(i, []).append(-WIN_SCORE)
                    elif board in bc.DRAW:
                        fixed.setdefault(i, []).append(0.0)
                    else:
                        if self.cfg.qsearch_depth > 0:
                            leaves.append(self._qbuild(board, self.cfg.qsearch_depth, qencs))
                        else:
                            leaves.append(encode_position(board))
                        leaf_owner.append(i)
                    board.undo()
                board.undo()
        if leaves and self.cfg.qsearch_depth > 0:
            v, _, _ = self._batch(qencs)
            for node, i in zip(leaves, leaf_owner):
                fixed.setdefault(i, []).append(self._qvalue(node, v))
        elif leaves:
            v, _, _ = self._batch(leaves)
            for n, i in enumerate(leaf_owner):
                fixed.setdefault(i, []).append(float(v[n]))
        for i, scores in fixed.items():
            child_score[i] = min(scores)

        self.last_root = [moves[i] for i in order if i in child_score or i in fixed]
        # argmax over minimax scores; policy rank breaks ties
        best_i, best_s = None, -np.inf
        for rank, i in enumerate(order):
            s = child_score.get(i, -np.inf) - 1e-6 * rank
            if s > best_s:
                best_i, best_s = i, s
        self.stats["search_s"] += time.perf_counter() - t0
        self.stats["moves"] += 1
        return moves[best_i]

    def _choose_alphabeta(self, board, feats: Features):
        t0 = time.perf_counter()
        if len(feats.moves) == 1:
            return feats.moves[0]
        if self._ab is None:
            from search import AlphaBeta
            self._ab = AlphaBeta(self.cfg)
        if self._ab_stale:
            self._ab.set_params(self.export_params())
            self._ab_stale = False
        move = self._ab.choose(board, feats, self.cfg.search_plies)
        self.last_root = self._ab.last_root
        self.stats["search_s"] += time.perf_counter() - t0
        self.stats["moves"] += 1
        return move

    # ---- deeper search: policy-pruned negamax to `plies`, one batched network call per level
    def _choose_nply(self, board, feats: Features, plies: int):
        """Every node expands its policy's top-k moves (k = top_k_root at the root, top_k_reply
        below); leaves get the value head (with quiescence if enabled). Values are from the
        side to move's perspective. plies=2 gives the same tree as choose_move."""
        t0 = time.perf_counter()
        if len(feats.moves) == 1:
            return feats.moves[0]
        root = {"kids": []}
        frontier = [(root, board.copy(), feats)]
        leaves, qencs = [], []                       # (kid dict, qnode or enc index)
        for depth in range(plies):
            _, pf, pt = self._batch([(f.idx, f.mask) for _, _, f in frontier])
            k = self.cfg.top_k_root if depth == 0 else self.cfg.top_k_reply
            nxt = []
            for j, (node, b, f) in enumerate(frontier):
                lg = self._move_logits(pf[j], pt[j], f.fr, f.to, f.under)
                for r in np.argsort(-lg)[:k]:
                    c = b.copy()
                    c.apply(f.moves[r])
                    kid = {"move": f.moves[r], "kids": []}
                    node["kids"].append(kid)
                    if c in bc.CHECKMATE:
                        kid["value"] = -WIN_SCORE        # side to move at kid is mated
                    elif c in bc.DRAW:
                        kid["value"] = 0.0
                    elif depth + 1 < plies:
                        nxt.append((kid, c, Features(c)))
                    elif self.cfg.qsearch_depth > 0:
                        leaves.append((kid, self._qbuild(c, self.cfg.qsearch_depth, qencs)))
                    else:
                        leaves.append((kid, len(qencs)))
                        qencs.append(encode_position(c))
            frontier = nxt
        if qencs:
            v, _, _ = self._batch(qencs)
            for kid, q in leaves:
                kid["value"] = self._qvalue(q, v) if self.cfg.qsearch_depth > 0 else float(v[q])

        def value(n):
            if "value" in n:
                return n["value"]
            return max(-value(c) for c in n["kids"]) if n["kids"] else 0.0

        best, best_s = None, -np.inf
        for rank, kid in enumerate(root["kids"]):        # policy order breaks ties
            s = -value(kid) - 1e-6 * rank
            if s > best_s:
                best, best_s = kid["move"], s
        self.stats["search_s"] += time.perf_counter() - t0
        self.stats["moves"] += 1
        return best

    # ---- lifetime learning: one optimiser step toward Stockfish's targets for this position
    def _sample(self, own, inherited, k):
        """k rows, uniform over this lifetime's buffer `own` and the inherited ids."""
        n_inh, n_own = len(inherited), len(own)
        pool = n_inh + n_own
        if not pool or k <= 0:
            return []
        k = min(k, pool)
        pick = (self._rng.integers(pool, size=k) if pool > 4 * k
                else self._rng.choice(pool, size=k, replace=False))
        rows = [own[j - n_inh] for j in pick if j >= n_inh]
        inh = pick[pick < n_inh]
        if len(inh):
            rows += self.reader.rows(inherited[inh])
        mp = getattr(self.cfg, "mirror_prob", 0.0)
        if mp > 0:
            rows = [mirror_row(r) if self._rng.random() < mp else r for r in rows]
        return rows

    def learn(self, feats: Features, targets, raw=None, vrows=()):
        """targets: (policy target, value target) for this position; raw: its raw Stockfish label
        (stored for inheritance); vrows: value-only rows made from the same analysis (§2a).

        A row is (idx, mask, fr, to, ptarget, vtarget, value weight, policy weight, raw)."""
        if not self.learns:
            return
        t0 = time.perf_counter()
        ptarget, vtarget = targets
        cur = (feats.idx, feats.mask, feats.fr, self._to(feats.to), ptarget, vtarget, 1.0, 1.0, raw)
        rows = [cur]
        self.new_rows.append(cur)
        self.new_vrows.extend(vrows)
        nb, kv = self.cfg.replay_batch, getattr(self.cfg, "value_replay_batch", 0)
        if nb > 1:
            # current position + (nb-1) earlier positions, sampled uniformly from this lifetime's
            # buffer and (if any) the inherited buffer
            rows += self._sample(self.replay, self.inherited, nb - 1)
            self.replay.append(cur)
            if len(self.replay) > self.cfg.replay_capacity:
                del self.replay[0]
        if kv > 0:
            rows += self._sample(self.vreplay, self.vinherited, kv)
            self.vreplay.extend(vrows)
            if len(self.vreplay) > 8 * self.cfg.replay_capacity:
                del self.vreplay[: len(self.vreplay) - 8 * self.cfg.replay_capacity]
        self.step(rows, (nb if nb > 1 else 1) + kv)  # fixed batch size keeps compiled shapes few
        self.stats["learn_s"] += time.perf_counter() - t0

    def add_rows(self, feats: Features, targets, raw):
        """An extra labelled position (offline_rows): into this lifetime's replay buffer and the
        stored rows (so offspring inherit it), without an optimiser step of its own."""
        if not self.learns:
            return
        ptarget, vtarget = targets
        row = (feats.idx, feats.mask, feats.fr, self._to(feats.to), ptarget, vtarget, 1.0, 1.0, raw)
        self.new_rows.append(row)
        if self.cfg.replay_batch > 1:
            self.replay.append(row)
            if len(self.replay) > self.cfg.replay_capacity:
                del self.replay[0]

    def sleep(self, steps, batch, val_n=2048, eval_every=50, patience=2, warmup=0, bias_correct=True,
              ids=None, epochs=0.0):
        """Sleep phase (policy-bottleneck-plan.md step 5): up to `steps` updates of `batch` rows
        on the inherited buffer alone (no Stockfish). val_n random buffer positions are held back;
        every eval_every steps the training loss on them is checked, training stops after
        `patience` checks without improvement (counted after the `warmup` steps, over which the
        LR rises linearly), and the best weights are kept. bias_correct: standard Adam bias
        correction (the lifetime's Adam has none; from fresh moments that makes the first few
        hundred steps ~3x too large), applied as an LR factor. The optimiser
        moments and the lifetime stats are left as they were. ids: the positions to sleep on
        (default: the whole inherited buffer). epochs > 0: steps = ceil(epochs x training
        positions / batch), capped by `steps`. Returns a stats dict."""
        ids = self.inherited if ids is None else ids
        fixed = patience <= 0          # no early stopping: exactly `steps` updates, final weights kept
        if fixed:                      # held back only to report the loss before / after
            val_n = min(val_n, 512, len(ids) // 8)
        if not self.learns or steps <= 0 or len(ids) < max(64, 4 * val_n):
            return {"steps": 0}
        t0 = time.perf_counter()
        perm = self._rng.permutation(len(ids))
        val_ids, train_ids = ids[perm[:val_n]], np.sort(ids[perm[val_n:]])
        if epochs > 0:
            steps = min(steps, max(1, int(np.ceil(epochs * len(train_ids) / batch))))
        if fixed:
            eval_every = max(eval_every, steps)
        vb = make_batch(self.reader.rows(val_ids), val_n)

        def val_loss():
            tot, (v, p) = _loss(self.p, *vb, self._wv, self._wp)
            mx.eval(tot, v, p)
            return float(tot), float(v), float(p)

        nb = self.cfg.replay_batch if self.cfg.replay_batch > 1 else 1
        kv = int(round(getattr(self.cfg, "value_replay_batch", 0) * batch / nb))
        saved = (dict(self.stats), self._m, self._v) if self.adam else (dict(self.stats), None, None)
        if self.adam:   # fresh moments for the sleep; the lifetime keeps its own
            self._m = {k: mx.zeros_like(v) for k, v in self._m.items()}
            self._v = {k: mx.zeros_like(v) for k, v in self._v.items()}
        first = best = val_loss()
        best_p, bad, done = self.p, 0, 0
        lr0, plr0 = self._lr, self._plr
        while done < steps:
            t = done + 1
            f = min(1.0, t / warmup) if warmup > 0 else 1.0
            if bias_correct and self.adam:
                f *= np.sqrt(1 - 0.999 ** t) / (1 - 0.9 ** t)
            self._lr, self._plr = lr0 * f, plr0 * f
            rows = self._sample([], train_ids, batch)
            if kv:
                rows += self._sample([], self.vinherited, kv)
            self.step(rows, batch + kv)
            done += 1
            if done % eval_every == 0 or done == steps:
                cur = val_loss()
                if fixed:
                    best, best_p = cur, self.p
                elif cur[0] < best[0]:
                    best, best_p, bad = cur, self.p, 0
                elif done > warmup:
                    bad += 1
                    if bad >= patience:
                        break
        self.p = best_p
        self._lr, self._plr = lr0, plr0
        self._ab_stale = True
        self.stats, m, v = saved
        if self.adam:
            self._m, self._v = m, v
        return {"steps": done, "val_before": first, "val_after": best, "positions": len(train_ids),
                "seconds": time.perf_counter() - t0}

    def step(self, rows, b):
        """One optimiser update (two with head_training "alternate") on `rows`, padded to b."""
        batch = make_batch(rows, b)
        # (weight on the value loss, on the policy loss, LR, policy-head LR, moment set, decay)
        # per step. One step: the policy head moves at plr, everything else (the shared
        # accumulator included) at lr. "alternate": a value step at lr, then a policy step at plr
        # (which also moves the accumulator); weights decay once, in the value step
        if self.mode == "alternate":
            plan = [(self._wv, self._zero, self._lr, self._lr, False, self._wd),
                    (self._zero, self._wp, self._plr, self._plr, True, self._zero)]
        else:
            plan = [(self._wv, self._wp, self._lr, self._plr, False, self._wd)]
        vals = []
        for wv_, wp_, lr, plr, pol_set, wd in plan:
            if self.adam:
                m, v = self._moments(pol_set)
                self.p, m, v, val, pol = self._adam(self.p, m, v, *batch, wv_, wp_, lr, plr,
                                                    self._wclip, self._ftclip, wd)
                self._set_moments(pol_set, m, v)
                mx.eval(self.p, m, v, val, pol)
            else:
                self.p, val, pol = self._sgd(self.p, *batch, wv_, wp_, lr, plr, self._clip,
                                             self._wclip, self._ftclip, wd)
                mx.eval(self.p, val, pol)
            vals.append((float(val), float(pol)))
        self._ab_stale = True
        self.stats["updates"] += 1
        self.stats["value_loss"] += vals[0][0]
        self.stats["policy_loss"] += vals[-1][1]
        return vals


def make_batch(rows, b):
    """Engine rows -> padded MLX minibatch (idx, mask, fr, to, lmask, ptarget, vtarget, sw, pw)."""
    mp = _pad_len(max(len(r[2]) for r in rows), (32, 64, 128, 256))
    idx = np.full((b, MAX_ACTIVE), PAD, np.int32); mask = np.zeros((b, MAX_ACTIVE), np.float32)
    fr = np.zeros((b, mp), np.int32); to = np.zeros((b, mp), np.int32)
    lmask = np.zeros((b, mp), np.float32); pt = np.zeros((b, mp), np.float32)
    vt = np.zeros((b, 3) if np.ndim(rows[0][5]) == 1 else b, np.float32)
    sw = np.zeros(b, np.float32); pw = np.zeros(b, np.float32)
    for r, (ix, mk, f, t, ptg, v, wv_, wp_, _) in enumerate(rows):
        m = len(f)
        idx[r], mask[r] = ix, mk
        fr[r, :m], to[r, :m], lmask[r, :m], pt[r, :m] = f, t, 1.0, ptg
        vt[r], sw[r], pw[r] = v, wv_, wp_
    return tuple(mx.array(a) for a in (idx, mask, fr, to, lmask, pt, vt, sw, pw))


def raw_label(feats: Features, analysis):
    """Stockfish analysis -> raw label (targets.py): best score, WDL, MultiPV moves as indices
    into the legal-move list, their scores. The game result is filled in after the game."""
    pos = {u: i for i, u in enumerate(feats.uci)}
    lines = [(pos[u], cp) for u, cp in analysis["moves"] if u in pos]
    return {"score": analysis["score"], "wdl": analysis.get("wdl"),
            "lk": np.array([i for i, _ in lines], np.int64),
            "lcp": np.array([cp for _, cp in lines], np.int64), "res": None}


def value_rows(board, feats: Features, analysis, cfg):
    """§2a: the positions after the MultiPV moves within cfg.value_row_margin_cp of the best,
    as value-only rows labelled with the move's score negated (the opponent is to move there).
    Positions that end the game are skipped (search scores those itself)."""
    out = []
    moves = {u: m for u, m in zip(feats.uci, feats.moves)}
    wdls = analysis.get("wdls") or [None] * len(analysis["moves"])
    best = analysis["score"]
    for (u, cp), w in zip(analysis["moves"], wdls):
        if u not in moves or best - cp > cfg.value_row_margin_cp:
            continue
        board.apply(moves[u])
        if not (board in bc.CHECKMATE or board in bc.DRAW):
            ix, mk = encode_position(board)
            raw = {"score": -cp, "wdl": None if w is None else (w[2], w[1], w[0]), "res": None}
            vt = value_target(raw["score"], raw["wdl"], None, cfg)
            out.append((ix, mk, _EMPTY_I, _EMPTY_I, _EMPTY_F, vt, cfg.value_row_weight, 0.0, raw))
        board.undo()
    return out


_EMPTY_I = np.zeros(0, np.int32)
_EMPTY_F = np.zeros(0, np.float32)


def make_targets(feats: Features, analysis, cfg):
    """Stockfish analysis -> (policy target over legal moves, value target): a scalar in
    [-1, 1], or a WDL probability vector with cfg.value_head == "wdl"."""
    raw = raw_label(feats, analysis)
    return (policy_target(len(feats.moves), raw["lk"], raw["lcp"], cfg),
            value_target(raw["score"], raw["wdl"], None, cfg))


class RandomPlayer:
    learns = False

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def choose_move(self, board, feats):
        return feats.moves[int(self.rng.integers(len(feats.moves)))]

    def learn(self, *a, **k):
        pass
