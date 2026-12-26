"""Minimal UCI client for Stockfish: teacher (MultiPV analysis) and weak opponent (Skill Level 0)."""
from __future__ import annotations

import subprocess
import time

MATE_CP = 10000


def _score_to_cp(tokens, i):
    kind, val = tokens[i + 1], int(tokens[i + 2])
    if kind == "cp":
        return val
    # mate in N (positive = side to move mates)
    return (MATE_CP - abs(val)) * (1 if val > 0 else -1) if val != 0 else -MATE_CP


class UCIEngine:
    def __init__(self, path: str, options: dict):
        self.proc = subprocess.Popen(
            [path], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, bufsize=1,
        )
        self._send("uci")
        self._until("uciok")
        for k, v in options.items():
            self._send(f"setoption name {k} value {v}")
        self._send("isready")
        self._until("readyok")
        self.calls = 0
        self.seconds = 0.0

    def _send(self, s: str):
        self.proc.stdin.write(s + "\n")
        self.proc.stdin.flush()

    def _until(self, prefix: str):
        lines = []
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("Stockfish exited unexpectedly")
            lines.append(line)
            if line.startswith(prefix):
                return lines

    def new_game(self):
        self._send("ucinewgame")
        self._send("isready")
        self._until("readyok")

    def close(self):
        try:
            self._send("quit")
            self.proc.wait(timeout=2)
        except Exception:
            self.proc.kill()


class Teacher(UCIEngine):
    """Fixed-depth MultiPV analysis. Scores are from the side-to-move's perspective.

    UCI_ShowWDL is on, so every line also carries Stockfish's win/draw/loss estimate (per
    mille). cache > 0 keeps up to that many results keyed by the FEN without the move number
    (value-policy-plans.md §1c): repeated positions (openings, transpositions) cost nothing.
    Within a game the hash carries over between plies, so a cached result can differ slightly
    from a fresh call; it is a label of the same quality either way."""

    def __init__(self, path, depth=8, multipv=5, hash_mb=16, cache=0):
        super().__init__(path, {"Threads": 1, "Hash": hash_mb, "MultiPV": multipv,
                                "UCI_ShowWDL": "true"})
        self.depth = depth
        self.cache_size = cache
        self.cache = {}
        self.hits = 0

    def analyse(self, fen: str):
        key = fen.rsplit(" ", 1)[0] if self.cache_size else None
        if key is not None and key in self.cache:
            self.hits += 1
            return self.cache[key]
        t0 = time.perf_counter()
        self._send("position fen " + fen)
        self._send(f"go depth {self.depth}")
        lines = self._until("bestmove")
        best = {}
        for line in lines:
            if not line.startswith("info") or " multipv " not in line or " pv " not in line:
                continue
            tok = line.split()
            try:
                k = int(tok[tok.index("multipv") + 1])
                cp = _score_to_cp(tok, tok.index("score"))
                mv = tok[tok.index("pv") + 1]
                wdl = None
                if "wdl" in tok:
                    i = tok.index("wdl")
                    wdl = (int(tok[i + 1]), int(tok[i + 2]), int(tok[i + 3]))
            except (ValueError, IndexError):
                continue
            if "lowerbound" in tok or "upperbound" in tok:
                if k in best:  # keep last exact score if we have one
                    continue
            best[k] = (mv, cp, wdl)
        self.calls += 1
        self.seconds += time.perf_counter() - t0
        lines_ = [best[k] for k in sorted(best)]
        out = {"score": lines_[0][1] if lines_ else 0,
               "wdl": lines_[0][2] if lines_ else None,
               "moves": [(m, cp) for m, cp, _ in lines_],
               "wdls": [w for _, _, w in lines_]}
        if key is not None:
            if len(self.cache) >= self.cache_size:
                self.cache.pop(next(iter(self.cache)))      # oldest first
            self.cache[key] = out
        return out


class StockfishPlayer(UCIEngine):
    """Stockfish as a fixed opponent, weakened by Skill Level and/or UCI_Elo."""

    learns = False

    def __init__(self, path, skill=None, elo=None, nodes=None, depth=None):
        opts = {"Threads": 1, "Hash": 16}
        if skill is not None:
            opts["Skill Level"] = skill
        if elo is not None:
            opts["UCI_LimitStrength"] = "true"
            opts["UCI_Elo"] = elo
        super().__init__(path, opts)
        self.go = f"go nodes {nodes}" if nodes else f"go depth {depth or 10}"

    def choose_move(self, board, feats=None):
        self._send("position fen " + board.fen())
        self._send(self.go)
        uci = self._until("bestmove")[-1].split()[1]
        for m in board.legal_moves():
            if m.uci() == uci:
                return m
        raise RuntimeError(f"Stockfish returned illegal move {uci}")

    def learn(self, *a, **k):
        pass


def SkillZeroPlayer(path, nodes=5000):
    return StockfishPlayer(path, skill=0, nodes=nodes)
