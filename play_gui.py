"""Play and analyse the best evolved engines in a browser.

    python play_gui.py                 # then open http://127.0.0.1:8765
    python play_gui.py --port 9000 --no-browser --sf-depth 16

A small local server (standard library only) runs the engines and a Stockfish analyser; the
page draws the board. Either side can be you or an engine, so engines can play each other
(one game, or a series over book openings with colours swapped). Every finished game is saved
to games/ (JSON + PGN) and can be reopened for review. Stockfish analyses every position in the
background: eval bar, eval graph, best-move arrow, move classifications and per-side accuracy.
Learning is off: engine weights do not change during a game. The engines are deterministic, so
the same opening and engines give the same game; use book openings for variety.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import re
import threading
import time
import webbrowser
from datetime import date, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

import numpy as np
import bulletchess as bc

from config import Config
from engine import Engine, Features
from teacher import Teacher, MATE_CP

ROOT = os.path.dirname(os.path.abspath(__file__))
GAMES_DIR = os.path.join(ROOT, "games")
START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"

# The best engines. Elo (white, black) is CCRL-anchored (Stockfish Skill 0 = 1320), ±~50, from
# the pooled ladders in runs/*/best/elo_estimate_*.json. The offline and retrained networks see
# the board from the side to move, so one network file plays both colours.
ENGINES = {
    "offline": {"name": "Offline network", "dir": "runs/offline_a512/best",
                "elo": {6: (1990, 1922), 3: (1663, 1625)},
                "about": "Trained offline on all 4.66M island positions (gens 0-299)"},
    "isl400": {"name": "Islands gen 400", "dir": "runs/islands_400_retrain/best",
               "elo": {6: (1884, 1910), 3: (1677, 1658)},
               "about": "Best evolved engines after 400 generations with periodic retraining"},
    "rt300": {"name": "Retrained gen 300", "dir": "runs/retrained_isl400/g300/best",
              "elo": {6: (1918, 1843)},
              "about": "Network retrained inside the island run at generation 300"},
    "rt350": {"name": "Retrained gen 350", "dir": "runs/retrained_isl400/g350/best",
              "elo": {6: (1884, 1895)},
              "about": "Network retrained inside the island run at generation 350"},
}
ENGINES = {k: v for k, v in ENGINES.items()
           if os.path.exists(os.path.join(ROOT, v["dir"], "meta.json"))}

BOOK = [
    ("Ruy Lopez", "e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5a4 g8f6"),
    ("Italian Game", "e2e4 e7e5 g1f3 b8c6 f1c4 f8c5 c2c3 g8f6"),
    ("Scotch Game", "e2e4 e7e5 g1f3 b8c6 d2d4 e5d4 f3d4"),
    ("Petrov Defence", "e2e4 e7e5 g1f3 g8f6 f3e5 d7d6 e5f3 f6e4"),
    ("King's Gambit", "e2e4 e7e5 f2f4 e5f4 g1f3 g7g5"),
    ("Sicilian, Najdorf", "e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 a7a6"),
    ("Sicilian, Dragon", "e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 g7g6"),
    ("Sicilian, Alapin", "e2e4 c7c5 c2c3 g8f6 e4e5 f6d5"),
    ("French, Winawer", "e2e4 e7e6 d2d4 d7d5 b1c3 f8b4"),
    ("French, Advance", "e2e4 e7e6 d2d4 d7d5 e4e5 c7c5 c2c3"),
    ("Caro-Kann, Classical", "e2e4 c7c6 d2d4 d7d5 b1c3 d5e4 c3e4 c8f5"),
    ("Scandinavian", "e2e4 d7d5 e4d5 d8d5 b1c3 d5a5"),
    ("Pirc Defence", "e2e4 d7d6 d2d4 g8f6 b1c3 g7g6"),
    ("Queen's Gambit Declined", "d2d4 d7d5 c2c4 e7e6 b1c3 g8f6 c1g5 f8e7"),
    ("Queen's Gambit Accepted", "d2d4 d7d5 c2c4 d5c4 g1f3 g8f6 e2e3 e7e6"),
    ("Slav Defence", "d2d4 d7d5 c2c4 c7c6 g1f3 g8f6 b1c3 d5c4"),
    ("King's Indian", "d2d4 g8f6 c2c4 g7g6 b1c3 f8g7 e2e4 d7d6 g1f3 e8g8"),
    ("Nimzo-Indian", "d2d4 g8f6 c2c4 e7e6 b1c3 f8b4"),
    ("Grünfeld", "d2d4 g8f6 c2c4 g7g6 b1c3 d7d5 c4d5 f6d5 e2e4 d5c3 b2c3"),
    ("London System", "d2d4 d7d5 c1f4 g8f6 e2e3 e7e6 g1f3 c7c5"),
    ("Dutch Defence", "d2d4 f7f5 g2g3 g8f6 f1g2 e7e6"),
    ("English Opening", "c2c4 e7e5 b1c3 g8f6 g1f3 b8c6"),
    ("Réti Opening", "g1f3 d7d5 c2c4 e7e6 g2g3 g8f6"),
]


def _legal_line(line):
    b = bc.Board()
    for u in line.split():
        legal = {m.uci(): m for m in b.legal_moves()}
        if u not in legal:
            return False
        b.apply(legal[u])
    return True


BOOK = [(n, l.split()) for n, l in BOOK if _legal_line(l)]

_DRAWS = [(bc.STALEMATE, "stalemate"), (bc.INSUFFICIENT_MATERIAL, "insufficient material"),
          (bc.THREEFOLD_REPETITION, "threefold repetition"), (bc.FIFTY_MOVE_TIMEOUT, "50-move rule")]

LOCK = threading.Condition()     # guards GAME and the analysis cache (re-entrant)
STATE_VER = [0]                  # bumped on any change the page should redraw for


def bump():
    STATE_VER[0] += 1
    LOCK.notify_all()


def fen_key(fen):
    return " ".join(fen.split()[:4])


def status_of(b):
    """(kind, text, result) for a board."""
    if b in bc.CHECKMATE:
        w = "Black" if b.turn == bc.WHITE else "White"
        return "checkmate", f"{w} wins by checkmate", "0-1" if w == "Black" else "1-0"
    for st, why in _DRAWS:
        if b in st:
            return "draw", f"Draw by {why}", "1/2-1/2"
    if b in bc.DRAW:
        return "draw", "Draw", "1/2-1/2"
    return "playing", ("White" if b.turn == bc.WHITE else "Black") + " to move", "*"


_PARAMS = {}


def build_engine(eid, side, plies):
    e = ENGINES[eid]
    d = os.path.join(ROOT, e["dir"])
    meta = json.load(open(os.path.join(d, "meta.json")))
    cfg = Config(**{k: v for k, v in meta["config"].items() if k in Config.__dataclass_fields__})
    cfg.lr_bounds = tuple(cfg.lr_bounds)
    cfg.search_plies = plies
    path = os.path.join(d, f"{side}_rank0_learned.npz")
    if path not in _PARAMS:
        _PARAMS[path] = dict(np.load(path))
    return Engine(dict(_PARAMS[path]), 0.0, cfg, learns=False)


def player_name(p):
    if p["kind"] == "human":
        return "You"
    return f'{ENGINES[p["eid"]]["name"]} ({p["plies"]} ply)'


def player_rating(p, side):
    if p["kind"] != "engine":
        return None
    r = ENGINES[p["eid"]]["elo"].get(p["plies"])
    return r[0 if side == "white" else 1] if r else None


def eval_tag(e):
    if e.get("mate") is not None:
        return "#" + str(e["mate"])
    return f'{e["cp"] / 100:.2f}'


class Game:
    def __init__(self):
        self.version = 0
        self.series = False
        self.swap = True
        self.delay = 0.8
        self.series_log = []
        self.new({"kind": "human"}, {"kind": "engine", "eid": next(iter(ENGINES)), "plies": 6},
                 "standard")

    # ---- setup
    def new(self, white, black, opening="standard", fen=None):
        self.version += 1
        self.mode = "live"
        self.players = {"white": white, "black": black}
        self.names = {s: player_name(p) for s, p in self.players.items()}
        self.ratings = {s: player_rating(p, s) for s, p in self.players.items()}
        self.engines = {s: build_engine(p["eid"], s, p["plies"])
                        for s, p in self.players.items() if p["kind"] == "engine"}
        self.opening_choice = opening
        self.start_fen = START_FEN
        line, self.opening = [], None
        if fen:
            try:
                bc.Board.from_fen(fen)
            except Exception as e:
                raise ValueError(f"bad FEN: {e}")
            self.start_fen, self.opening = fen, "Custom position"
        elif opening == "random":
            self.opening, line = random.choice(BOOK)
        elif opening != "standard":
            hit = [b for b in BOOK if b[0] == opening]
            if not hit:
                raise ValueError(f"unknown opening {opening}")
            self.opening, line = hit[0]
        self.board = bc.Board.from_fen(self.start_fen)
        self.moves = []
        for u in line:
            self._push(self._legal()[u], 0.0, "book")
        self.paused = False
        self.ended_at = None
        self.saved = None
        self.id = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.last_move_t = time.time()

    def load(self, data):
        """A saved or imported game, for review only."""
        board = bc.Board.from_fen(data.get("start_fen") or START_FEN)
        by = data.get("by") or ["book" if b else "engine" for b in data.get("books", [])]
        thinks = data.get("thinks", [])
        moves = []
        for i, u in enumerate(data["moves"]):
            legal = {m.uci(): m for m in board.legal_moves()}
            if u not in legal:
                raise ValueError(f"illegal move {u} at ply {i + 1}")
            san = legal[u].san(board)
            board.apply(legal[u])
            moves.append({"uci": u, "san": san, "think": thinks[i] if i < len(thinks) else 0.0,
                          "by": by[i] if i < len(by) else "other", "fen": board.fen()})
        self.version += 1
        self.mode = "review"
        self.players = data.get("players") or {"white": {"kind": "other"}, "black": {"kind": "other"}}
        self.names = {"white": data.get("white") or "White", "black": data.get("black") or "Black"}
        self.ratings = data.get("ratings") or {"white": None, "black": None}
        self.engines = {}
        self.opening = data.get("opening")
        self.opening_choice = None
        self.start_fen = data.get("start_fen") or START_FEN
        self.board, self.moves = board, moves
        self.paused = True
        self.ended_at = None
        self.saved = data.get("id")
        self.id = data.get("id") or datetime.now().strftime("%Y%m%d-%H%M%S-import")

    # ---- moves
    def _legal(self):
        return {m.uci(): m for m in self.board.legal_moves()}

    def _push(self, m, think, by):
        san = m.san(self.board)
        self.board.apply(m)
        self.moves.append({"uci": m.uci(), "san": san, "think": round(think, 3), "by": by,
                           "fen": self.board.fen()})
        self.last_move_t = time.time()

    def turn(self):
        return "white" if self.board.turn == bc.WHITE else "black"

    def status(self):
        return status_of(self.board)

    def engine_game(self):
        return all(p["kind"] == "engine" for p in self.players.values())

    def engine_to_move(self):
        return self.mode == "live" and self.status()[0] == "playing" and \
            self.players[self.turn()]["kind"] == "engine"

    def user_move(self, uci):
        if self.mode != "live" or self.status()[0] != "playing" or \
                self.players[self.turn()]["kind"] != "human":
            raise ValueError("not your move")
        legal = self._legal()
        if uci not in legal:
            raise ValueError(f"illegal move {uci}")
        self._push(legal[uci], 0.0, "human")
        self.version += 1
        self._after_move()

    def engine_push(self, m, think):
        self._push(m, think, "engine")
        self.version += 1
        self._after_move()

    def _after_move(self):
        if self.status()[0] != "playing":
            self.ended_at = time.time()
            if any(m["by"] != "book" for m in self.moves):
                self.save()
                if self.series:
                    self.series_log.append({"white": self.names["white"], "black": self.names["black"],
                                            "result": self.status()[2], "opening": self.opening})

    def _rebuild(self, keep):
        old = self.moves[:keep]
        self.board = bc.Board.from_fen(self.start_fen)
        self.moves = []
        for mv in old:
            self._push(self._legal()[mv["uci"]], mv["think"], mv["by"])
        self.version += 1
        self.ended_at = None
        self.saved = None

    def undo(self):
        """Human game: take back the engine's reply and your last move. Engine game: one move."""
        if self.mode != "live":
            raise ValueError("this game is for review only")
        n = len(self.moves)
        if self.engine_game():
            if n and self.moves[n - 1]["by"] != "book":
                n -= 1
            self.paused = True
        else:
            while n and self.moves[n - 1]["by"] == "engine":
                n -= 1
            if n and self.moves[n - 1]["by"] == "human":
                n -= 1
        self._rebuild(n)

    def truncate(self, ply):
        """Continue the live game from an earlier position (drops the later moves)."""
        if self.mode != "live":
            raise ValueError("this game is for review only")
        self._rebuild(max(0, min(int(ply), len(self.moves))))
        self.paused = self.engine_game()

    # ---- output
    def summary(self):
        kind, text, result = self.status()
        return {"white": self.names["white"], "black": self.names["black"], "result": result,
                "reason": text, "opening": self.opening, "plies": len(self.moves)}

    def to_json(self, evals):
        return {"id": self.id, "date": f"{date.today():%Y.%m.%d}", **self.summary(),
                "players": self.players, "ratings": self.ratings, "start_fen": self.start_fen,
                "moves": [m["uci"] for m in self.moves], "by": [m["by"] for m in self.moves],
                "thinks": [m["think"] for m in self.moves], "evals": evals}

    def pgn(self, evals):
        kind, text, result = self.status()
        tags = [("Event", "Evolved engines" if self.mode == "live" else "Review"), ("Site", "play_gui.py"),
                ("Date", f"{date.today():%Y.%m.%d}"), ("White", self.names["white"]),
                ("Black", self.names["black"]), ("Result", result)]
        for s, tag in (("white", "WhiteElo"), ("black", "BlackElo")):
            if self.ratings.get(s):
                tags.append((tag, str(self.ratings[s])))
        if self.opening:
            tags.append(("Opening", self.opening))
        if self.start_fen != START_FEN:
            tags += [("SetUp", "1"), ("FEN", self.start_fen)]
        if kind != "playing":
            tags.append(("Termination", text))
        out, b = [], bc.Board.from_fen(self.start_fen)
        for i, m in enumerate(self.moves):
            num = b.fen().split()[5]
            unit = (f"{num}. " if b.turn == bc.WHITE else f"{num}... " if i == 0 else "") + m["san"]
            com = []
            e = evals[i + 1] if i + 1 < len(evals) else None
            if e:
                com.append(f"[%eval {eval_tag(e)}]")
            if m["by"] == "book":
                com.append("book")
            elif m["think"]:
                com.append(f'[%emt {m["think"]:.2f}]')
            if com:
                unit += " {" + " ".join(com) + "}"
            out.append(unit)
            b.apply({x.uci(): x for x in b.legal_moves()}[m["uci"]])
        body, line = [], ""
        for tok in out + [result]:
            if line and len(line) + len(tok) + 1 > 80:
                body.append(line)
                line = tok
            else:
                line = f"{line} {tok}".strip()
        body.append(line)
        return "\n".join(f'[{k} "{v}"]' for k, v in tags) + "\n\n" + "\n".join(body) + "\n"

    def save(self):
        os.makedirs(GAMES_DIR, exist_ok=True)
        slug = lambda s: re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")
        name = f'{self.id}_{slug(self.names["white"])}_vs_{slug(self.names["black"])}'
        ev = ANALYZER.evals_for(self)
        json.dump(self.to_json(ev), open(os.path.join(GAMES_DIR, name + ".json"), "w"))
        open(os.path.join(GAMES_DIR, name + ".pgn"), "w").write(self.pgn(ev))
        self.saved = name

    def fens(self):
        return [self.start_fen] + [m["fen"] for m in self.moves]

    def state(self):
        kind, text, result = self.status()
        human_turn = self.mode == "live" and kind == "playing" and \
            self.players[self.turn()]["kind"] == "human"
        return {"v": STATE_VER[0], "mode": self.mode, "id": self.id, "players": self.players,
                "names": self.names, "ratings": self.ratings, "start_fen": self.start_fen,
                "moves": self.moves, "evals": ANALYZER.evals_for(self), "status": kind, "text": text,
                "result": result, "turn": self.turn(),
                "legal": list(self._legal()) if human_turn else [], "human_turn": human_turn,
                "thinking": self.engine_to_move() and not self.paused, "paused": self.paused,
                "opening": self.opening, "series": self.series, "swap": self.swap, "delay": self.delay,
                "series_log": self.series_log, "saved": self.saved, "engine_game": self.engine_game(),
                "analysing": ANALYZER.pending(self), "sf_depth": ANALYZER.depth}


class Analyzer(threading.Thread):
    """Stockfish evaluation of every position of the current game, in the background.
    Scores are stored from White's point of view; the newest position is analysed first so
    the eval bar keeps up with a live game, then the rest from the start."""

    def __init__(self, depth):
        super().__init__(daemon=True)
        self.depth = depth
        self.cache = {}
        self.sf = None

    def evals_for(self, g):
        return [self.cache.get(fen_key(f)) for f in g.fens()]

    def pending(self, g):
        return sum(1 for f in g.fens() if fen_key(f) not in self.cache)

    def _next(self, g):
        fens = g.fens()
        if fen_key(fens[-1]) not in self.cache:
            return fens[-1]
        for f in fens:
            if fen_key(f) not in self.cache:
                return f
        return None

    def analyse(self, fen):
        b = bc.Board.from_fen(fen)
        white = b.turn == bc.WHITE
        kind = status_of(b)[0]
        if kind == "checkmate":
            return {"cp": -MATE_CP if white else MATE_CP, "mate": 0, "best": None, "best_san": None}
        if kind == "draw":
            return {"cp": 0, "mate": None, "best": None, "best_san": None}
        if self.sf is None:
            self.sf = Teacher(Config().stockfish_path, self.depth, 1, 64)
        r = self.sf.analyse(fen)
        cp = int(r["score"])
        best = r["moves"][0][0] if r["moves"] else None
        legal = {m.uci(): m for m in b.legal_moves()}
        san = legal[best].san(b) if best in legal else None
        mate = None
        if abs(cp) > MATE_CP - 1000:
            n = MATE_CP - abs(cp)                         # moves to mate
            mate = n if cp > 0 else -n
        if not white:                                     # to White's point of view
            cp, mate = -cp, (-mate if mate is not None else None)
        return {"cp": cp, "mate": mate, "best": best, "best_san": san}

    def run(self):
        while True:
            with LOCK:
                fen = self._next(GAME)
                while fen is None:
                    LOCK.wait(2.0)
                    fen = self._next(GAME)
            try:
                res = self.analyse(fen)
            except Exception as e:  # keep the GUI alive if Stockfish dies; retry with a new one
                print("analysis error:", e)
                self.sf = None
                time.sleep(1.0)
                continue
            with LOCK:
                self.cache[fen_key(fen)] = res
                bump()


def engine_loop():
    """Plays the engine side(s) of the live game; a series starts its next game here."""
    while True:
        with LOCK:
            g = GAME
            if g.mode == "live" and g.series and not g.paused and g.ended_at and \
                    time.time() - g.ended_at > 2.5:
                w, b = g.players["white"], g.players["black"]
                if g.swap:
                    w, b = b, w
                g.new(w, b, g.opening_choice or "random")
                bump()
                continue
            if not (g.engine_to_move() and not g.paused):
                LOCK.wait(0.5)
                continue
            ver, side = g.version, g.turn()
            board, eng = g.board.copy(), g.engines[side]
            wait = g.delay - (time.time() - g.last_move_t) if g.engine_game() else 0.0
        if wait > 0:
            time.sleep(min(wait, 0.25))
            continue
        t = time.perf_counter()
        m = eng.choose_move(board, Features(board))
        think = time.perf_counter() - t
        with LOCK:
            if g.version == ver and not g.paused:
                legal = g._legal()
                if m.uci() in legal:
                    g.engine_push(legal[m.uci()], think)
                    bump()


def parse_pgn(text):
    tags = dict(re.findall(r'\[(\w+)\s+"([^"]*)"\]', text))
    body = re.sub(r"\[[^\]]*\]", " ", text)
    body = re.sub(r"\{[^}]*\}", " ", body)
    body = re.sub(r";[^\n]*", " ", body)
    prev = None
    while prev != body:
        prev, body = body, re.sub(r"\([^()]*\)", " ", body)
    body = re.sub(r"\$\d+", " ", body)
    start = tags.get("FEN") or START_FEN
    b = bc.Board.from_fen(start)
    moves = []
    for tok in body.split():
        tok = re.sub(r"^\d+\.+", "", tok)
        tok = re.sub(r"[!?+#]+$", "", tok)
        if not tok or tok in ("1-0", "0-1", "1/2-1/2", "*"):
            continue
        legal = {m.uci(): m for m in b.legal_moves()}
        m = legal.get(tok)
        if m is None:
            sans = {x.san(b).rstrip("+#"): x for x in legal.values()}
            m = sans.get(tok.replace("0-0-0", "O-O-O").replace("0-0", "O-O"))
        if m is None:
            raise ValueError(f"can't read move '{tok}' (move {len(moves) // 2 + 1})")
        moves.append(m.uci())
        b.apply(m)
    if not moves:
        raise ValueError("no moves found")
    elo = lambda k: int(tags[k]) if tags.get(k, "").isdigit() else None
    return {"white": tags.get("White", "White"), "black": tags.get("Black", "Black"),
            "opening": tags.get("Opening"), "start_fen": start, "moves": moves,
            "ratings": {"white": elo("WhiteElo"), "black": elo("BlackElo")}}


def saved_games():
    out = []
    for p in sorted(glob.glob(os.path.join(GAMES_DIR, "*.json")), reverse=True)[:300]:
        try:
            d = json.load(open(p))
        except (OSError, ValueError):
            continue
        out.append({"id": os.path.basename(p)[:-5], "white": d.get("white"), "black": d.get("black"),
                    "result": d.get("result"), "reason": d.get("reason"), "opening": d.get("opening"),
                    "plies": d.get("plies"), "date": d.get("date")})
    return out


def load_saved(gid):
    d = json.load(open(os.path.join(GAMES_DIR, os.path.basename(gid) + ".json")))
    d["id"] = os.path.basename(gid)
    # reuse the stored Stockfish evals so a reopened game is reviewed at once
    with LOCK:
        b = bc.Board.from_fen(d.get("start_fen") or START_FEN)
        fens = [b.fen()]
        for u in d["moves"]:
            b.apply({m.uci(): m for m in b.legal_moves()}[u])
            fens.append(b.fen())
        for f, e in zip(fens, d.get("evals") or []):
            if e and fen_key(f) not in ANALYZER.cache:
                ANALYZER.cache[fen_key(f)] = e
    return d


def meta():
    return {"engines": [{"id": k, "name": v["name"], "about": v["about"],
                         "elo": {str(p): r for p, r in v["elo"].items()}} for k, v in ENGINES.items()],
            "book": [n for n, _ in BOOK]}


def parse_player(p):
    if not p or p.get("kind") == "human":
        return {"kind": "human"}
    if p.get("eid") not in ENGINES:
        raise ValueError("unknown engine")
    return {"kind": "engine", "eid": p["eid"], "plies": max(1, min(8, int(p.get("plies", 6))))}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json"):
        data = body.encode() if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        u = urlparse(self.path)
        if u.path == "/":
            return self._send(200, PAGE, "text/html; charset=utf-8")
        if u.path == "/api/state":
            since = parse_qs(u.query).get("since", [None])[0]
            with LOCK:
                if since is not None and since.lstrip("-").isdigit() and int(since) == STATE_VER[0]:
                    return self._send(200, '{"same":true}')
                return self._send(200, json.dumps(GAME.state()))
        if u.path == "/api/meta":
            return self._send(200, json.dumps(meta()))
        if u.path == "/api/games":
            return self._send(200, json.dumps(saved_games()))
        if u.path == "/api/pgn":
            with LOCK:
                return self._send(200, GAME.pgn(ANALYZER.evals_for(GAME)), "text/plain; charset=utf-8")
        self._send(404, "{}")

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(n) or b"{}")
            p = self.path
            if p == "/api/load":
                data = load_saved(body["id"])
            with LOCK:
                if p == "/api/new":
                    white, black = parse_player(body.get("white")), parse_player(body.get("black"))
                    GAME.series = bool(body.get("series")) and white["kind"] == black["kind"] == "engine"
                    GAME.swap = bool(body.get("swap", True))
                    GAME.delay = float(body.get("delay", GAME.delay))
                    GAME.series_log = []
                    GAME.new(white, black, body.get("opening", "standard"),
                             (body.get("fen") or "").strip() or None)
                elif p == "/api/move":
                    GAME.user_move(body["uci"])
                elif p == "/api/undo":
                    GAME.undo()
                elif p == "/api/truncate":
                    GAME.truncate(body["ply"])
                elif p == "/api/pause":
                    GAME.paused = bool(body.get("paused"))
                    if not GAME.paused:
                        GAME.last_move_t = 0
                elif p == "/api/settings":
                    if "delay" in body:
                        GAME.delay = float(body["delay"])
                elif p == "/api/load":
                    GAME.load(data)
                    GAME.series = False
                elif p == "/api/import":
                    GAME.load(parse_pgn(body.get("pgn", "")))
                    GAME.series = False
                else:
                    return self._send(404, "{}")
                bump()
                return self._send(200, json.dumps(GAME.state()))
        except (ValueError, KeyError, OSError, TypeError) as e:
            return self._send(400, json.dumps({"error": str(e) or type(e).__name__}))


PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Evolved engines</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root { --light:#ebecd0; --dark:#739552; --bg:#302e2b; --panel:#262522; --panel2:#1f1e1b; --fg:#e9e7e2;
  --mute:#9e9b95; --line:#3c3a36; --green:#81b64c; --sq:64px;
  --best:#81b64c; --excellent:#96bc4b; --good:#97af8b; --inacc:#f7c631; --mistake:#ffa459; --blunder:#fa412d; --book:#a88865; }
* { box-sizing:border-box; }
html, body { margin:0; }
body { font:14px/1.4 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background:var(--bg); color:var(--fg);
  display:flex; justify-content:center; align-items:flex-start; padding:18px 12px; }
.app { display:flex; gap:18px; align-items:flex-start; flex-wrap:wrap; justify-content:center; }
.left { display:flex; gap:8px; }
#evalbar { width:26px; border-radius:3px; overflow:hidden; background:#403e3a; position:relative; flex:none; margin-top:50px; }
#evalbar .w { position:absolute; left:0; right:0; background:#f0f0f0; transition:height .35s ease; }
#evalbar .lab { position:absolute; left:0; right:0; text-align:center; font-size:10.5px; font-weight:700; }
.boardcol { display:flex; flex-direction:column; gap:6px; }
.pbar { display:flex; align-items:center; gap:10px; height:44px; }
.avatar { width:36px; height:36px; border-radius:4px; display:flex; align-items:center; justify-content:center; font-size:22px; flex:none; }
.avatar.w { background:#e8e6e1; color:#302e2b; } .avatar.b { background:#1b1a18; color:#e8e6e1; border:1px solid #4a4844; }
.pinfo { flex:1; min-width:0; }
.pname { font-weight:700; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.pname .elo { color:var(--mute); font-weight:400; margin-left:5px; }
.caps { font-size:16px; height:18px; letter-spacing:-2px; white-space:nowrap; }
.caps .adv { letter-spacing:0; font-size:12px; margin-left:6px; color:var(--mute); }
.clock { min-width:104px; text-align:right; padding:6px 10px; border-radius:4px; background:#1f1e1b; color:var(--mute);
  font:600 16px ui-monospace, Menlo, monospace; white-space:nowrap; }
.clock.on { background:#e8e6e1; color:#1f1e1b; }
.clock .dots { font-size:12px; }
#board { position:relative; width:calc(var(--sq) * 8); height:calc(var(--sq) * 8); display:grid;
  grid-template-columns:repeat(8, var(--sq)); grid-template-rows:repeat(8, var(--sq)); border-radius:3px; overflow:hidden;
  user-select:none; -webkit-user-select:none; touch-action:none; }
.sq { position:relative; }
.sq.l { background-color:var(--light); } .sq.d { background-color:var(--dark); }
.sq.last.l, .sq.sel.l { background-color:#f5f682; } .sq.last.d, .sq.sel.d { background-color:#b9ca43; }
.sq.hint::after { content:""; position:absolute; left:35%; top:35%; width:30%; height:30%; border-radius:50%; background:rgba(0,0,0,.14); z-index:3; }
.sq.hint.cap::after { left:4%; top:4%; width:92%; height:92%; background:none; border:calc(var(--sq) * .08) solid rgba(0,0,0,.14); }
.sq.check { background-image:radial-gradient(circle, rgba(255,30,30,1) 0%, rgba(231,0,0,.75) 35%, rgba(169,0,0,0) 72%); }
.coord { position:absolute; font-size:calc(var(--sq) * .19); font-weight:700; pointer-events:none; }
.coord.f { right:4%; bottom:1%; } .coord.r { left:4%; top:2%; }
.l .coord { color:var(--dark); } .d .coord { color:var(--light); }
.pc { position:absolute; inset:0; display:flex; align-items:center; justify-content:center; font-size:calc(var(--sq) * .84);
  line-height:1; cursor:grab; z-index:2; font-family:"Segoe UI Symbol", "Apple Symbols", "DejaVu Sans", sans-serif; }
.pc.w { color:#fff; text-shadow:0 0 1px #000, 0 0 1px #000, 0 0 2px #000, 0 2px 3px rgba(0,0,0,.35); }
.pc.b { color:#1a1a1a; text-shadow:0 0 1px rgba(255,255,255,.35), 0 2px 3px rgba(0,0,0,.35); }
.pc.drag { opacity:.3; }
#ghost { position:fixed; pointer-events:none; z-index:50; display:none; width:var(--sq); height:var(--sq); }
#arrows { position:absolute; left:0; top:0; pointer-events:none; z-index:4; }
.badge { position:absolute; right:-4%; top:-4%; width:calc(var(--sq) * .38); height:calc(var(--sq) * .38); border-radius:50%;
  z-index:5; display:flex; align-items:center; justify-content:center; color:#fff; font-weight:800;
  font-size:calc(var(--sq) * .19); box-shadow:0 1px 3px rgba(0,0,0,.45); pointer-events:none; }
.panel { width:400px; background:var(--panel); border-radius:6px; display:flex; flex-direction:column; overflow:hidden; }
.tabs { display:flex; background:var(--panel2); flex:none; }
.tabs button { flex:1; background:none; border:none; color:var(--mute); padding:12px 0 9px; font:600 13.5px inherit; cursor:pointer;
  border-bottom:3px solid transparent; }
.tabs button:hover { color:var(--fg); }
.tabs button.on { color:var(--fg); border-bottom-color:var(--green); }
.tab { display:none; padding:12px 16px 14px; } .tab.on { display:block; overflow-y:auto; flex:0 0 auto; max-height:58%; }
label { display:block; color:var(--mute); font-size:12px; margin:9px 0 4px; }
select, input[type=text], textarea { width:100%; font:inherit; color:var(--fg); background:#3a3835; border:1px solid #4a4844;
  border-radius:4px; padding:7px 8px; }
select:disabled { opacity:.45; }
textarea { height:80px; font:12px ui-monospace, Menlo, monospace; resize:vertical; }
.row { display:flex; gap:8px; } .row > * { flex:1; min-width:0; } .row > .narrow { flex:0 0 92px; }
.btn { font:600 14px inherit; color:var(--fg); background:#3d3b37; border:none; border-radius:5px; padding:9px 12px; cursor:pointer;
  box-shadow:0 3px 0 #2a2825; }
.btn:hover { background:#4a4844; }
.btn.go { background:var(--green); color:#fff; box-shadow:0 4px 0 #45753c; font-size:17px; padding:12px; width:100%; margin-top:14px; }
.btn.go:hover { background:#95c95d; }
.check { display:flex; align-items:center; gap:7px; color:var(--fg); font-size:13px; margin:9px 0 0; cursor:pointer; }
.mute { color:var(--mute); font-size:12.5px; }
.status { padding:9px 16px; border-top:1px solid var(--line); font-weight:600; flex:none; }
.coachline { padding:9px 16px; border-top:1px solid var(--line); min-height:46px; display:flex; gap:10px; align-items:center; flex:none; }
.coachline .ic { width:24px; height:24px; border-radius:50%; flex:none; display:flex; align-items:center; justify-content:center;
  color:#fff; font-weight:800; font-size:11px; }
#graph { display:block; width:100%; height:90px; background:#403e3a; border-radius:3px; cursor:pointer; }
table.rev { width:100%; border-collapse:collapse; margin-top:8px; font-size:13px; }
table.rev td { padding:3px 4px; } table.rev td:nth-child(2), table.rev td:nth-child(4) { text-align:center; font-weight:700; width:96px; }
table.rev tr.acc td { font-size:20px; font-weight:800; }
table.rev tr.hd td { color:var(--mute); font-size:12px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; max-width:96px; }
.accbox { display:inline-block; min-width:64px; padding:4px 6px; border-radius:4px; text-align:center; }
#moves { flex:1 1 auto; overflow-y:auto; min-height:110px; border-top:1px solid var(--line); font-size:13.5px; }
.mrow { display:grid; grid-template-columns:44px 1fr 1fr; } .mrow:nth-child(odd) { background:#2b2a27; }
.mrow .n { color:var(--mute); padding:4px 0 4px 12px; }
.mv { margin:1px 0; padding:3px 6px; border-radius:3px; cursor:pointer; display:flex; align-items:center; gap:5px; width:fit-content; font-weight:600; }
.mv:hover { background:#3d3b37; } .mv.cur { background:#4b4946; }
.mv .t { color:var(--mute); font-weight:400; font-size:11px; }
.mv .bd { font-size:11.5px; font-weight:800; }
.nav { display:flex; gap:4px; padding:8px; background:var(--panel2); flex:none; }
.nav .btn { flex:1; padding:8px 0; font-size:15px; box-shadow:none; }
.games { max-height:300px; overflow-y:auto; margin-top:6px; }
.gitem { padding:7px 8px; border-radius:4px; cursor:pointer; display:flex; justify-content:space-between; gap:8px; }
.gitem:hover { background:#3a3835; }
.gitem .res { font-weight:700; white-space:nowrap; }
.series { margin-top:12px; padding:10px; background:#2f2d2a; border-radius:5px; font-size:13px; }
#promo { display:none; position:fixed; inset:0; background:rgba(0,0,0,.55); align-items:center; justify-content:center; z-index:60; }
#promo > div { background:#fff; border-radius:6px; display:flex; overflow:hidden; }
#promo button { position:relative; width:76px; height:76px; border:none; background:#fff; cursor:pointer; --sq:76px; }
#promo button:hover { background:#f2c86b; }
.err { position:fixed; left:50%; bottom:24px; transform:translateX(-50%); background:#c33; color:#fff; padding:9px 14px;
  border-radius:5px; display:none; z-index:70; }
</style></head><body>
<div class="app">
  <div class="left">
    <div id="evalbar" title="Stockfish evaluation"><div class="w"></div><div class="lab"></div></div>
    <div class="boardcol">
      <div class="pbar" id="ptop"></div>
      <div id="board"></div>
      <div class="pbar" id="pbot"></div>
    </div>
  </div>
  <div class="panel" id="panel">
    <div class="tabs">
      <button data-tab="play" class="on">Play</button>
      <button data-tab="review">Review</button>
      <button data-tab="games">Games</button>
    </div>
    <div class="tab on" id="tab-play">
      <div class="row">
        <div><label>White</label><select id="wsel"></select></div>
        <div class="narrow"><label>Depth</label><select id="wply"></select></div>
      </div>
      <div class="row">
        <div><label>Black</label><select id="bsel"></select></div>
        <div class="narrow"><label>Depth</label><select id="bply"></select></div>
      </div>
      <label>Opening</label><select id="opening"></select>
      <input type="text" id="fen" placeholder="FEN of the start position" style="display:none; margin-top:6px">
      <div id="eveopts">
        <label>Delay between moves</label><select id="delay">
          <option value="0">None</option><option value="0.3">0.3 s</option><option value="0.8">0.8 s</option>
          <option value="1.5">1.5 s</option><option value="3">3 s</option></select>
        <label class="check"><input type="checkbox" id="series"><span>Keep playing: start a new game after each one</span></label>
        <label class="check"><input type="checkbox" id="swap" checked><span>Swap colours between games</span></label>
      </div>
      <button class="btn go" id="start">Start game</button>
      <div class="mute" id="engabout" style="margin-top:10px"></div>
      <div class="series" id="seriesbox" style="display:none"></div>
    </div>
    <div class="tab" id="tab-review">
      <svg id="graph"></svg>
      <div class="mute" id="anstat" style="margin-top:6px"></div>
      <table class="rev" id="revtable"></table>
      <label class="check"><input type="checkbox" id="showbest" checked><span>Show Stockfish's best move</span></label>
      <label class="check"><input type="checkbox" id="showbadge" checked><span>Show move classifications on the board</span></label>
    </div>
    <div class="tab" id="tab-games">
      <div class="mute">Finished games are saved in the <b>games/</b> folder. Click one to review it.</div>
      <div class="games" id="gamelist"></div>
      <label>Import a game (PGN or a list of moves)</label>
      <textarea id="pgnin" placeholder="1. e4 e5 2. Nf3 Nc6 ..."></textarea>
      <button class="btn" id="import" style="margin-top:8px; width:100%">Review this game</button>
    </div>
    <div class="status" id="status"></div>
    <div class="coachline" id="coach"></div>
    <div id="moves"></div>
    <div class="nav">
      <button class="btn" id="first" title="Start (Home)">⏮</button>
      <button class="btn" id="prev" title="Back (←)">◀</button>
      <button class="btn" id="next" title="Forward (→)">▶</button>
      <button class="btn" id="last" title="Latest move (End)">⏭</button>
      <button class="btn" id="pause" title="Pause / resume (space)">⏸</button>
      <button class="btn" id="undo" title="Take back">↶</button>
      <button class="btn" id="fromhere" title="Continue the game from the position shown">⤴</button>
      <button class="btn" id="flip" title="Flip board (f)">⇅</button>
      <button class="btn" id="pgn" title="Download PGN">⬇</button>
    </div>
  </div>
</div>
<div id="ghost"></div>
<div id="promo"><div></div></div>
<div class="err" id="err"></div>
<script>
const G = {K:"♚︎", Q:"♛︎", R:"♜︎", B:"♝︎", N:"♞︎", P:"♟︎"};
const VAL = {P:1, N:3, B:3, R:5, Q:9, K:0};
const CLS = {
  book:{c:"var(--book)", s:"≡", t:"a book move"}, best:{c:"var(--best)", s:"★", t:"the best move"},
  excellent:{c:"var(--excellent)", s:"!", t:"excellent"}, good:{c:"var(--good)", s:"✓", t:"good"},
  inaccuracy:{c:"var(--inacc)", s:"?!", t:"an inaccuracy"}, mistake:{c:"var(--mistake)", s:"?", t:"a mistake"},
  blunder:{c:"var(--blunder)", s:"??", t:"a blunder"}};
const ORDER = ["book", "best", "excellent", "good", "inaccuracy", "mistake", "blunder"];
let S = null, M = null, view = 0, flipped = false, sel = null, drag = null, busy = false, V = -1, A = [];
const $ = id => document.getElementById(id);
const sqPx = () => parseFloat(getComputedStyle(document.documentElement).getPropertyValue("--sq"));
const short = n => n.replace(/ \(.*/, "");

async function api(path, body) {
  const r = await fetch(path, body === undefined ? {} : {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(body)});
  const j = await r.json(); if (!r.ok) throw new Error(j.error || r.status); return j;
}
function err(m) { const e = $("err"); e.textContent = m; e.style.display = "block"; clearTimeout(err.t); err.t = setTimeout(() => e.style.display = "none", 3500); }
function parseFen(fen) {
  const m = {}; fen.split(" ")[0].split("/").forEach((row, i) => { let f = 0;
    for (const c of row) { if (/\d/.test(c)) f += +c; else { m["abcdefgh"[f] + (8 - i)] = c; f++; } } });
  return m;
}
const fens = () => [S.start_fen, ...S.moves.map(m => m.fen)];
const turnOf = fen => fen.split(" ")[1] === "w" ? "white" : "black";
const sideOf = i => (i % 2 === 0) === (turnOf(S.start_fen) === "white") ? "white" : "black";

// ---- analysis maths (win% and accuracy formulas as published by lichess)
function winp(e) {                       // White's chance to win, 0-100
  if (!e) return null;
  if (e.mate !== null && e.mate !== undefined) return e.mate > 0 ? 100 : e.mate < 0 ? 0 : (e.cp > 0 ? 100 : 0);
  return 50 + 50 * (2 / (1 + Math.exp(-0.00368208 * e.cp)) - 1);
}
const cpc = e => Math.max(-1000, Math.min(1000, e.cp));
function analyse() {
  const ev = S.evals, out = [];
  for (let i = 0; i < S.moves.length; i++) {
    const mv = S.moves[i], a = ev[i], b = ev[i + 1], white = sideOf(i) === "white";
    if (mv.by === "book") { out.push({cls:"book"}); continue; }
    if (!a || !b) { out.push(null); continue; }
    const before = white ? winp(a) : 100 - winp(a), after = white ? winp(b) : 100 - winp(b);
    const drop = Math.max(0, before - after), cpl = Math.max(0, (white ? 1 : -1) * (cpc(a) - cpc(b)));
    let cls = drop <= 2 ? "excellent" : drop <= 5 ? "good" : drop <= 10 ? "inaccuracy" : drop <= 20 ? "mistake" : "blunder";
    const mates = white ? b.mate === 0 && b.cp > 0 : b.mate === 0 && b.cp < 0;   // this move mates
    if (a.best === mv.uci || drop < 0.3 || mates) cls = "best";
    const acc = Math.max(0, Math.min(100, 103.1668 * Math.exp(-0.04354 * drop) - 3.1669));
    out.push({cls, drop, cpl, acc, best:a.best, best_san:a.best_san});
  }
  return out;
}
function fmtEval(e) {
  if (!e) return "…";
  if (e.mate !== null && e.mate !== undefined) return e.mate === 0 ? (e.cp > 0 ? "1-0" : "0-1") : (e.mate > 0 ? "M" : "-M") + Math.abs(e.mate);
  const v = e.cp / 100; return (v > 0 ? "+" : "") + v.toFixed(Math.abs(v) >= 10 ? 0 : 2);
}

// ---- layout
function size() {
  const side = window.innerWidth > 1000;
  const w = (window.innerWidth - (side ? 418 : 0) - 24 - 34) / 8, h = (window.innerHeight - 36 - 100) / 8;
  const sq = Math.max(34, Math.floor(Math.min(w, side ? h : 1e9, 100)));
  document.documentElement.style.setProperty("--sq", sq + "px");
  $("evalbar").style.height = (sq * 8) + "px";
  $("panel").style.height = side ? (sq * 8 + 100) + "px" : "auto";
  $("panel").style.width = side ? "400px" : (sq * 8 + 34) + "px";
  if (S) render();
}
window.addEventListener("resize", size);

// ---- rendering
function render() {
  if (!S) return;
  A = analyse();
  const F = fens(), fen = F[view], pos = parseFen(fen), b = $("board");
  b.innerHTML = "";
  const files = flipped ? "hgfedcba" : "abcdefgh", ranks = flipped ? "12345678" : "87654321";
  const canMove = view === S.moves.length && S.human_turn && !busy;
  const targets = sel && canMove ? S.legal.filter(u => u.startsWith(sel)).map(u => u.slice(2, 4)) : [];
  const lm = view > 0 ? S.moves[view - 1].uci : null, last = lm ? [lm.slice(0, 2), lm.slice(2, 4)] : [];
  const ev = S.evals[view], a = view > 0 ? A[view - 1] : null;
  const kingSq = inCheck(pos, turnOf(fen)) ? Object.keys(pos).find(s => pos[s] === (turnOf(fen) === "white" ? "K" : "k")) : null;
  for (const r of ranks) for (const f of files) {
    const sq = f + r, d = document.createElement("div"), p = pos[sq];
    d.className = "sq " + (("abcdefgh".indexOf(f) + +r) % 2 === 1 ? "l" : "d"); d.dataset.sq = sq;
    if (last.includes(sq)) d.classList.add("last");
    if (sq === sel && canMove) d.classList.add("sel");
    if (sq === kingSq) d.classList.add("check");
    if (targets.includes(sq)) { d.classList.add("hint"); if (p) d.classList.add("cap"); }
    if (p) {
      const s = document.createElement("div"); s.className = "pc " + (p === p.toUpperCase() ? "w" : "b");
      s.textContent = G[p.toUpperCase()]; if (drag && drag.moved && drag.from === sq) s.classList.add("drag"); d.appendChild(s);
    }
    if (f === files[0]) d.insertAdjacentHTML("beforeend", `<span class="coord r">${r}</span>`);
    if (r === ranks[7]) d.insertAdjacentHTML("beforeend", `<span class="coord f">${f}</span>`);
    if (a && a.cls && sq === last[1] && $("showbadge").checked && a.cls !== "good")
      d.insertAdjacentHTML("beforeend", `<div class="badge" style="background:${CLS[a.cls].c}">${CLS[a.cls].s}</div>`);
    b.appendChild(d);
  }
  if ($("showbest").checked && ev && ev.best) b.insertAdjacentHTML("beforeend", arrow(ev.best, files, ranks));
  renderBars(pos); renderEvalBar(ev); renderMoves(); renderStatus(); renderCoach(a); renderReview(); renderSeries();
  const live = S.mode === "live";
  $("pause").textContent = S.paused ? "▶︎" : "⏸"; $("pause").title = S.paused ? "Resume (space)" : "Pause (space)";
  $("pause").style.visibility = live && S.engine_game && S.status === "playing" ? "visible" : "hidden";
  $("undo").style.visibility = live && S.moves.some(m => m.by !== "book") ? "visible" : "hidden";
  $("fromhere").style.visibility = live && view < S.moves.length ? "visible" : "hidden";
}
function inCheck(pos, side) {           // is `side`'s king attacked?
  const white = side === "white", king = Object.keys(pos).find(s => pos[s] === (white ? "K" : "k"));
  if (!king) return false;
  const kf = king.charCodeAt(0) - 97, kr = +king[1];
  const at = (f, r) => (f < 0 || f > 7 || r < 1 || r > 8) ? null : (pos[String.fromCharCode(97 + f) + r] || "");
  const enemy = (p, t) => p && p.toUpperCase() === t && (white ? p === p.toLowerCase() : p === p.toUpperCase());
  for (const [df, dr] of [[1,2],[2,1],[-1,2],[-2,1],[1,-2],[2,-1],[-1,-2],[-2,-1]]) if (enemy(at(kf + df, kr + dr), "N")) return true;
  for (const df of [-1, 1]) if (enemy(at(kf + df, kr + (white ? 1 : -1)), "P")) return true;
  for (const [df, dr] of [[1,0],[-1,0],[0,1],[0,-1],[1,1],[1,-1],[-1,1],[-1,-1]]) {
    const kinds = df && dr ? "BQ" : "RQ";
    for (let k = 1; k < 8; k++) {
      const p = at(kf + df * k, kr + dr * k);
      if (p === null) break;
      if (p) { if ([...kinds].some(t => enemy(p, t)) || (k === 1 && enemy(p, "K"))) return true; break; }
    }
  }
  return false;
}
function arrow(uci, files, ranks) {
  const sq = sqPx(), c = s => [(files.indexOf(s[0]) + .5) * sq, (ranks.indexOf(s[1]) + .5) * sq];
  const [x1, y1] = c(uci.slice(0, 2)), [x2, y2] = c(uci.slice(2, 4));
  const L = Math.hypot(x2 - x1, y2 - y1), ux = (x2 - x1) / L, uy = (y2 - y1) / L, hw = sq * .22, hl = sq * .36, sw = sq * .16;
  const bx = x2 - ux * hl, by = y2 - uy * hl, sx = x1 + ux * sq * .2, sy = y1 + uy * sq * .2;
  const col = "rgba(150,190,75,.82)";
  return `<svg id="arrows" width="${8 * sq}" height="${8 * sq}"><line x1="${sx}" y1="${sy}" x2="${bx}" y2="${by}" stroke="${col}" stroke-width="${sw}"/>
    <polygon points="${x2},${y2} ${bx - uy * hw},${by + ux * hw} ${bx + uy * hw},${by - ux * hw}" fill="${col}"/></svg>`;
}
function renderBars(pos) {
  const cnt = {}; for (const p of Object.values(pos)) cnt[p] = (cnt[p] || 0) + 1;
  const start = {P:8, N:2, B:2, R:2, Q:1};
  const capsBy = side => ["P", "N", "B", "R", "Q"].map(k => G[k].repeat(Math.max(0, start[k] - (cnt[side === "white" ? k.toLowerCase() : k] || 0)))).join("");
  let wm = 0, bm = 0; for (const [p, n] of Object.entries(cnt)) { const v = VAL[p.toUpperCase()] * n; if (p === p.toUpperCase()) wm += v; else bm += v; }
  const think = side => { let t = 0; for (let i = 0; i < view; i++) if (sideOf(i) === side) t += S.moves[i].think || 0; return t; };
  const bar = side => {
    const adv = side === "white" ? wm - bm : bm - wm, p = S.players[side];
    const on = S.status === "playing" && S.mode === "live" && S.turn === side && view === S.moves.length;
    const rating = S.ratings[side] ? `<span class="elo">(${S.ratings[side]})</span>` : "";
    const t = think(side), clock = p.kind === "human" && !t ? "—" : (t < 60 ? t.toFixed(1) + " s" : Math.floor(t / 60) + ":" + String(Math.floor(t % 60)).padStart(2, "0"));
    const txt = on && S.thinking ? '<span class="dots">thinking…</span>' : on && S.paused && S.engine_game ? '<span class="dots">paused</span>' : on && S.human_turn ? '<span class="dots">your move</span>' : clock;
    return `<div class="avatar ${side[0]}">${p.kind === "human" ? "☺" : G.N}</div><div class="pinfo"><div class="pname">${S.names[side]}${rating}</div>
      <div class="caps" style="color:${side === "white" ? "#555" : "#ddd"}; text-shadow:${side === "white" ? "none" : "0 0 1px #000"}">${capsBy(side)}${adv > 0 ? `<span class="adv">+${adv}</span>` : ""}</div></div>
      <div class="clock ${on ? "on" : ""}" title="thinking time used so far">${txt}</div>`;
  };
  $("ptop").innerHTML = bar(flipped ? "white" : "black"); $("pbot").innerHTML = bar(flipped ? "black" : "white");
}
function renderEvalBar(ev) {
  const wp = winp(ev), bar = $("evalbar"), w = bar.querySelector(".w"), lab = bar.querySelector(".lab");
  const pct = wp === null ? 50 : wp;
  w.style.top = flipped ? "0" : ""; w.style.bottom = flipped ? "" : "0"; w.style.height = pct + "%";
  lab.textContent = ev ? fmtEval(ev).replace("+", "") : "";
  const whiteAhead = pct >= 50, atBottom = whiteAhead !== flipped;
  lab.style.color = whiteAhead ? "#302e2b" : "#e8e6e1";
  lab.style.bottom = atBottom ? "4px" : ""; lab.style.top = atBottom ? "" : "4px";
}
function renderMoves() {
  const box = $("moves"), w0 = turnOf(S.start_fen) === "white";
  let html = "", i = 0, n = +S.start_fen.split(" ")[5];
  const cell = j => {
    if (j >= S.moves.length) return "<span></span>";
    const m = S.moves[j], a = A[j];
    const bd = a && ["best", "inaccuracy", "mistake", "blunder"].includes(a.cls) ? `<span class="bd" style="color:${CLS[a.cls].c}">${CLS[a.cls].s}</span>` : "";
    const t = m.by === "engine" ? `<span class="t">${m.think.toFixed(2)}s</span>` : m.by === "book" ? `<span class="t" style="color:var(--book)">book</span>` : "";
    return `<span class="mv ${view === j + 1 ? "cur" : ""}" data-ply="${j + 1}">${m.san}${bd}${t}</span>`;
  };
  if (!w0 && S.moves.length) { html += `<div class="mrow"><span class="n">${n}.</span><span class="mv">…</span>${cell(0)}</div>`; i = 1; n++; }
  for (; i < S.moves.length; i += 2, n++) html += `<div class="mrow"><span class="n">${n}.</span>${cell(i)}${cell(i + 1)}</div>`;
  const keep = box.scrollTop, nearBottom = box.scrollHeight - box.clientHeight - keep < 40;
  box.innerHTML = html || `<div class="mute" style="padding:12px 16px">No moves yet.</div>`;
  const cur = box.querySelector(".mv.cur");
  if (view === S.moves.length && nearBottom) box.scrollTop = box.scrollHeight;
  else if (cur) { const r = cur.offsetTop - box.offsetTop;
    box.scrollTop = (r < keep || r > keep + box.clientHeight - 30) ? r - box.clientHeight / 2 : keep; }
  else box.scrollTop = keep;
}
function renderStatus() {
  let t;
  if (S.mode === "review") t = "Review · " + (S.status === "playing" ? "unfinished" : S.text);
  else if (S.status === "playing") {
    t = S.paused && S.engine_game ? "Paused" : S.thinking ? short(S.names[S.turn]) + " is thinking…" :
        S.human_turn ? "Your move" : S.text;
  } else t = S.text + (S.saved ? " · saved" : "");
  if (S.opening) t += " · " + S.opening;
  $("status").textContent = t;
}
function renderCoach(a) {
  const box = $("coach");
  if (view === 0) { box.innerHTML = `<span class="mute">Start position. Step through the game with ← → or click a move.</span>`; return; }
  const m = S.moves[view - 1], ev = S.evals[view], num = Math.floor((view - 1 + (turnOf(S.start_fen) === "white" ? 0 : 1)) / 2) + +S.start_fen.split(" ")[5];
  const label = `${num}${sideOf(view - 1) === "white" ? "." : "…"} ${m.san}`;
  if (!a) { box.innerHTML = `<span class="mute"><b>${label}</b> · Stockfish is analysing…</span>`; return; }
  const c = CLS[a.cls];
  let t = `<b>${label}</b> is ${c.t}`;
  if (!["book", "best"].includes(a.cls) && a.best_san) t += `. Best was <b>${a.best_san}</b>`;
  if (a.drop !== undefined && a.drop >= 2) t += ` <span class="mute">(−${a.drop.toFixed(0)}% win chance)</span>`;
  box.innerHTML = `<div class="ic" style="background:${c.c}">${c.s}</div><div style="flex:1">${t}</div><div style="font-weight:700">${fmtEval(ev)}</div>`;
}
function renderReview() {
  const n = S.moves.length, svg = $("graph"), W = svg.clientWidth || 368, H = svg.clientHeight || 90;
  const xs = i => n ? i / n * W : 0, ys = wp => (100 - wp) / 100 * H;
  const pts = []; for (let i = 0; i <= n; i++) { const wp = winp(S.evals[i]); if (wp !== null) pts.push([xs(i), ys(wp)]); }
  let html = "";
  if (pts.length > 1) html += `<path d="M${pts[0][0]},${H} ${pts.map(p => `L${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(" ")} L${pts[pts.length - 1][0].toFixed(1)},${H} Z" fill="#f0f0f0"/>`;
  html += `<line x1="0" x2="${W}" y1="${H / 2}" y2="${H / 2}" stroke="#8a8780" stroke-width="1" stroke-dasharray="3 3"/>`;
  html += `<line x1="${xs(view)}" x2="${xs(view)}" y1="0" y2="${H}" stroke="#81b64c" stroke-width="2"/>`;
  A.forEach((a, i) => { if (a && ["inaccuracy", "mistake", "blunder"].includes(a.cls)) {
    const wp = winp(S.evals[i + 1]); if (wp !== null) html += `<circle cx="${xs(i + 1)}" cy="${ys(wp)}" r="3.8" fill="${CLS[a.cls].c}" stroke="#222" stroke-width="1"/>`; } });
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`); svg.innerHTML = html;
  $("anstat").textContent = S.analysing ? `Stockfish (depth ${S.sf_depth}) is analysing · ${S.analysing} position${S.analysing > 1 ? "s" : ""} left` :
    `Stockfish analysis at depth ${S.sf_depth}. Click the graph to jump to a move.`;
  const agg = {white:{n:0, acc:0, cpl:0, c:{}}, black:{n:0, acc:0, cpl:0, c:{}}};
  A.forEach((a, i) => { if (!a) return; const g = agg[sideOf(i)]; g.c[a.cls] = (g.c[a.cls] || 0) + 1;
    if (a.cls !== "book") { g.n++; g.acc += a.acc; g.cpl += a.cpl; } });
  const acc = s => agg[s].n ? (agg[s].acc / agg[s].n).toFixed(1) : "–", cpl = s => agg[s].n ? Math.round(agg[s].cpl / agg[s].n) : "–";
  let t = `<tr class="hd"><td></td><td title="${S.names.white}">${short(S.names.white)}</td><td></td><td title="${S.names.black}">${short(S.names.black)}</td></tr>`;
  t += `<tr class="acc"><td style="font-size:13px;font-weight:400">Accuracy</td><td><span class="accbox" style="background:#e8e6e1;color:#302e2b">${acc("white")}</span></td><td></td><td><span class="accbox" style="background:#1b1a18;border:1px solid #4a4844">${acc("black")}</span></td></tr>`;
  t += `<tr><td>Avg. centipawn loss</td><td>${cpl("white")}</td><td></td><td>${cpl("black")}</td></tr>`;
  for (const k of ORDER) t += `<tr><td style="color:${CLS[k].c}">${k[0].toUpperCase() + k.slice(1)}</td><td>${agg.white.c[k] || 0}</td>
    <td style="text-align:center;color:${CLS[k].c};font-weight:800">${CLS[k].s}</td><td>${agg.black.c[k] || 0}</td></tr>`;
  $("revtable").innerHTML = t;
}
function renderSeries() {
  const box = $("seriesbox"), log = S.series_log || [];
  if (!S.series && !log.length) { box.style.display = "none"; return; }
  const pts = {}; for (const g of log) {
    const w = short(g.white), b = short(g.black); pts[w] = pts[w] || 0; pts[b] = pts[b] || 0;
    if (g.result === "1-0") pts[w] += 1; else if (g.result === "0-1") pts[b] += 1; else { pts[w] += .5; pts[b] += .5; } }
  const score = Object.entries(pts).map(([k, v]) => `<b>${k}</b> ${String(v).replace(".5", "½").replace(/^0½/, "½")}`).join(" – ");
  box.style.display = "block";
  box.innerHTML = `<div style="font-weight:700;margin-bottom:4px">Series${S.series ? "" : " (stopped)"} · ${log.length} game${log.length === 1 ? "" : "s"} finished</div>
    <div style="margin-bottom:4px">${score || '<span class="mute">first game in progress</span>'}</div>
    ${log.slice(-8).reverse().map(g => `<div class="mute">${g.result.replace("1/2-1/2", "½-½")} · ${short(g.white)} – ${short(g.black)}${g.opening ? " · " + g.opening : ""}</div>`).join("")}`;
}

// ---- input: click-click and drag-and-drop
function ownPiece(p) { return p && (S.turn === "white" ? p === p.toUpperCase() : p === p.toLowerCase()); }
function sqAt(x, y) { const el = document.elementFromPoint(x, y); const d = el && el.closest && el.closest(".sq"); return d ? d.dataset.sq : null; }
$("board").addEventListener("pointerdown", e => {
  const d = e.target.closest(".sq"); if (!d || !S) return;
  const sq = d.dataset.sq, p = parseFen(fens()[view])[sq];
  if (!(view === S.moves.length && S.human_turn && !busy)) {
    if (view !== S.moves.length && S.human_turn) err("Go to the latest move (End) to play");
    return;
  }
  if (sel && sel !== sq && S.legal.some(u => u.startsWith(sel + sq))) { tryMove(sel, sq); return; }
  if (ownPiece(p)) {
    sel = sq; drag = {from:sq, moved:false, x:e.clientX, y:e.clientY};
    $("ghost").innerHTML = `<div class="pc ${p === p.toUpperCase() ? "w" : "b"}" style="cursor:grabbing">${G[p.toUpperCase()]}</div>`;
    moveGhost(e); render(); e.preventDefault();
  } else { sel = null; render(); }
});
function moveGhost(e) { const gh = $("ghost"), sq = sqPx(); gh.style.left = (e.clientX - sq / 2) + "px"; gh.style.top = (e.clientY - sq / 2) + "px"; }
window.addEventListener("pointermove", e => {
  if (!drag) return;
  if (!drag.moved && Math.hypot(e.clientX - drag.x, e.clientY - drag.y) > 4) { drag.moved = true; $("ghost").style.display = "block"; render(); }
  if (drag.moved) moveGhost(e);
});
window.addEventListener("pointerup", e => {
  if (!drag) return;
  const dr = drag; drag = null; $("ghost").style.display = "none";
  if (dr.moved) { const to = sqAt(e.clientX, e.clientY);
    if (to && to !== dr.from && S.legal.some(u => u.startsWith(dr.from + to))) { tryMove(dr.from, to); return; } }
  render();
});
async function tryMove(from, to) {
  const opts = S.legal.filter(u => u.startsWith(from + to)); let uci = opts[0];
  if (opts.length > 1) uci = from + to + await choosePromo(S.turn);
  sel = null; busy = true;
  try { setState(await api("/api/move", {uci}), true); } catch (e) { err(e.message); } finally { busy = false; render(); }
}
function choosePromo(side) {
  return new Promise(res => {
    const box = $("promo"), inner = box.firstElementChild; inner.innerHTML = "";
    for (const k of ["q", "n", "r", "b"]) {
      const b = document.createElement("button"); b.innerHTML = `<div class="pc ${side[0]}">${G[k.toUpperCase()]}</div>`;
      b.onclick = () => { box.style.display = "none"; res(k); }; inner.appendChild(b);
    }
    box.style.display = "flex";
  });
}

// ---- state sync
function setState(s, follow) {
  if (!s || s.same) return;
  const newGame = !S || S.id !== s.id, wasEnd = !S || view >= S.moves.length;
  S = s; V = s.v;
  if (newGame) { view = s.moves.length; sel = null;
    flipped = s.players.black.kind === "human" && s.players.white.kind !== "human"; }
  else if (follow || wasEnd) view = s.moves.length;
  view = Math.min(view, s.moves.length);
  render();
}
async function poll() {
  try { setState(await api("/api/state?since=" + V)); } catch (e) {}
  setTimeout(poll, S && (S.thinking || S.analysing || S.series) ? 250 : 800);
}
function go(v) { if (!S) return; view = Math.max(0, Math.min(S.moves.length, v)); sel = null; render(); }

// ---- controls
function fillSetup() {
  const opt = (v, t) => `<option value="${v}">${t}</option>`;
  const players = opt("human", "You") + M.engines.map(e => opt(e.id, e.name)).join("");
  $("wsel").innerHTML = players; $("bsel").innerHTML = players;
  const plies = [2, 3, 4, 5, 6, 7].map(p => opt(p, p + " ply")).join("");
  $("wply").innerHTML = plies; $("bply").innerHTML = plies; $("wply").value = 6; $("bply").value = 6;
  $("opening").innerHTML = opt("random", "Random book opening (new each game)") + opt("standard", "Standard start position") +
    `<optgroup label="Book openings">${M.book.map(b => opt(b, b)).join("")}</optgroup>` + opt("fen", "Custom position (FEN)…");
  $("wsel").value = M.engines[0].id; $("bsel").value = (M.engines[1] || M.engines[0]).id; $("delay").value = "0.8";
  updSetup();
}
function playerDesc(side) {
  const id = $(side[0] + "sel").value, p = +$(side[0] + "ply").value;
  if (id === "human") return "";
  const e = M.engines.find(x => x.id === id), r = e.elo[p];
  const rated = r ? `≈${r[side === "white" ? 0 : 1]} Elo as ${side} at ${p} ply` : `not rated at ${p} ply (rated at ${Object.keys(e.elo).join(" and ")} ply)`;
  return `<b>${e.name}</b>: ${rated}. ${e.about}.`;
}
function updSetup() {
  const wh = $("wsel").value === "human", bh = $("bsel").value === "human";
  $("wply").disabled = wh; $("bply").disabled = bh;
  $("eveopts").style.display = !wh && !bh ? "block" : "none";
  $("fen").style.display = $("opening").value === "fen" ? "block" : "none";
  $("engabout").innerHTML = [playerDesc("white"), playerDesc("black")].filter(Boolean).join("<br>");
}
["wsel", "bsel", "wply", "bply", "opening"].forEach(id => $(id).onchange = updSetup);
$("delay").onchange = () => api("/api/settings", {delay:+$("delay").value}).catch(() => {});
$("start").onclick = async () => {
  const pl = s => $(s[0] + "sel").value === "human" ? {kind:"human"} : {kind:"engine", eid:$(s[0] + "sel").value, plies:+$(s[0] + "ply").value};
  const op = $("opening").value;
  try { setState(await api("/api/new", {white:pl("white"), black:pl("black"), opening:op === "fen" ? "standard" : op,
          fen:op === "fen" ? $("fen").value : "", series:$("series").checked, swap:$("swap").checked, delay:+$("delay").value}), true); }
  catch (e) { err(e.message); }
};
document.querySelectorAll(".tabs button").forEach(b => b.onclick = () => {
  document.querySelectorAll(".tabs button").forEach(x => x.classList.toggle("on", x === b));
  document.querySelectorAll(".tab").forEach(t => t.classList.toggle("on", t.id === "tab-" + b.dataset.tab));
  if (b.dataset.tab === "games") loadGames();
  if (S) render();
});
function showTab(t) { document.querySelector(`.tabs button[data-tab="${t}"]`).click(); }
async function loadGames() {
  const list = await api("/api/games"), box = $("gamelist");
  box.innerHTML = list.length ? list.map(g => `<div class="gitem" data-id="${g.id}"><div><div>${short(g.white || "")} – ${short(g.black || "")}</div>
     <div class="mute">${g.date || ""} · ${g.opening || "Standard start"} · ${Math.ceil((g.plies || 0) / 2)} moves · ${g.reason || ""}</div></div>
     <div class="res">${(g.result || "").replace("1/2-1/2", "½-½")}</div></div>`).join("") : `<div class="mute" style="padding:8px 0">No saved games yet.</div>`;
  box.querySelectorAll(".gitem").forEach(el => el.onclick = async () => {
    try { setState(await api("/api/load", {id:el.dataset.id})); go(0); showTab("review"); } catch (e) { err(e.message); } });
}
$("import").onclick = async () => { try { setState(await api("/api/import", {pgn:$("pgnin").value})); go(0); showTab("review"); } catch (e) { err(e.message); } };
$("moves").addEventListener("click", e => { const m = e.target.closest(".mv[data-ply]"); if (m) go(+m.dataset.ply); });
$("graph").addEventListener("click", e => { if (!S || !S.moves.length) return; const r = $("graph").getBoundingClientRect(); go(Math.round((e.clientX - r.left) / r.width * S.moves.length)); });
$("first").onclick = () => go(0); $("prev").onclick = () => go(view - 1); $("next").onclick = () => go(view + 1); $("last").onclick = () => go(S.moves.length);
$("flip").onclick = () => { flipped = !flipped; render(); };
$("pause").onclick = async () => { try { setState(await api("/api/pause", {paused:!S.paused}), true); } catch (e) { err(e.message); } };
$("undo").onclick = async () => { try { setState(await api("/api/undo", {}), true); } catch (e) { err(e.message); } };
$("fromhere").onclick = async () => { try { setState(await api("/api/truncate", {ply:view}), true); } catch (e) { err(e.message); } };
$("showbest").onchange = render; $("showbadge").onchange = render;
$("pgn").onclick = async () => {
  const t = await (await fetch("/api/pgn")).text(), a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([t], {type:"application/x-chess-pgn"}));
  a.download = (S.saved || "game-" + S.id) + ".pgn"; a.click();
};
document.addEventListener("keydown", e => {
  if (!S || ["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement.tagName)) return;
  if (e.key === "ArrowLeft") { go(view - 1); e.preventDefault(); }
  else if (e.key === "ArrowRight") { go(view + 1); e.preventDefault(); }
  else if (e.key === "Home" || e.key === "ArrowUp") { go(0); e.preventDefault(); }
  else if (e.key === "End" || e.key === "ArrowDown") { go(S.moves.length); e.preventDefault(); }
  else if (e.key === "f") $("flip").click();
  else if (e.key === " " && S.engine_game && S.mode === "live") { $("pause").click(); e.preventDefault(); }
});
(async () => {
  M = await api("/api/meta"); fillSetup(); size();
  if (["#review", "#games"].includes(location.hash)) showTab(location.hash.slice(1));
  setState(await api("/api/state")); poll();
})();
</script></body></html>
"""

GAME = None
ANALYZER = None


def main():
    global GAME, ANALYZER
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--sf-depth", type=int, default=14, help="Stockfish depth for the analysis")
    a = ap.parse_args()
    ANALYZER = Analyzer(a.sf_depth)
    GAME = Game()
    ANALYZER.start()
    threading.Thread(target=engine_loop, daemon=True).start()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    url = f"http://127.0.0.1:{a.port}"
    print(f"Open {url}  (Ctrl+C to stop)")
    if not a.no_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
