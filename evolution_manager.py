"""Co-evolution of a white and a black population with Baldwinian lifetime learning.

Each generation:
  1. every white engine plays `games_per_individual` distinct black engines (and vice versa);
  2. games run in parallel worker processes (one persistent Stockfish per worker);
     an engine plays its games one after another, carrying its *learned* weights
     from game to game (lifetime learning), so it is never in two games at once;
  3. fitness = lifetime game score (Option A, §3.4);
  4. next generation is bred from *birth* genomes (Baldwinian): learned weights are discarded.
"""
from __future__ import annotations

import json
import os
import pickle
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED

import numpy as np

from config import Config
from positions import SEED_GEN0, gen_of, is_seed

SIDES = ("white", "black")

# ============================================================================ worker side

_W = {}


def _worker_init(cfg_dict):
    os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from teacher import Teacher
    cfg = Config(**cfg_dict)
    _W["cfg"] = cfg
    _W["teacher"] = Teacher(cfg.stockfish_path, cfg.sf_depth, cfg.sf_multipv, cfg.sf_hash_mb,
                            cache=cfg.sf_cache)
    _W["off_teacher"] = (Teacher(cfg.stockfish_path, cfg.offline_depth, cfg.sf_multipv, cfg.sf_hash_mb,
                                 cache=cfg.sf_cache) if getattr(cfg, "offline_rows", 0) > 0 else None)
    _warmup(cfg, _W["teacher"])


def _warmup(cfg, teacher):
    """Trigger MLX compilation for the common shapes before any timed game."""
    from engine import Engine, random_genome
    from game import play_game
    rng = np.random.default_rng(12345)
    e = Engine(**random_genome(cfg, rng), cfg=cfg)
    play_game(e, e, teacher, cfg, learning=cfg.learning, max_plies=40)


def _worker_play(task):
    from engine import Engine
    from game import play_game
    cfg, teacher = _W["cfg"], _W["teacher"]
    t_start = time.time()
    sf_calls0, sf_s0, hits0 = teacher.calls, teacher.seconds, teacher.hits
    off = _W.get("off_teacher")
    off_calls0, off_s0 = (off.calls, off.seconds) if off else (0, 0.0)
    reader = None
    if cfg.replay_inherit:
        from positions import Reader
        if _W.get("reader") is None or _W["reader"].dirs != task["pos_dirs"]:
            _W["reader"] = Reader(task["pos_dirs"], cfg)
        reader = _W["reader"]
    w = Engine(task["w_params"], task["w_lr"], cfg, replay=task.get("w_replay"),
               inherited=task.get("w_buf"), reader=reader, opt_state=task.get("w_opt"),
               vreplay=task.get("w_vreplay"), vinherited=task.get("w_vbuf"), lr_p=task.get("w_lr_p"))
    b = Engine(task["b_params"], task["b_lr"], cfg, replay=task.get("b_replay"),
               inherited=task.get("b_buf"), reader=reader, opt_state=task.get("b_opt"),
               vreplay=task.get("b_vreplay"), vinherited=task.get("b_vbuf"), lr_p=task.get("b_lr_p"))
    res = play_game(w, b, teacher, cfg, learning=cfg.learning, sample_plies=cfg.opening_sample_plies,
                    off_teacher=off)
    res.update(
        pid=os.getpid(), t_start=t_start, t_end=time.time(),
        sf_calls=teacher.calls - sf_calls0, sf_s=teacher.seconds - sf_s0,
        sf_cache_hits=teacher.hits - hits0,
        sf_off_calls=(off.calls - off_calls0) if off else 0,
        sf_off_s=(off.seconds - off_s0) if off else 0.0,
        search_s=w.stats["search_s"] + b.stats["search_s"],
        learn_s=w.stats["learn_s"] + b.stats["learn_s"],
        moves=w.stats["moves"] + b.stats["moves"],
        w_stats=w.stats, b_stats=b.stats,
    )
    out = {"res": res, "wi": task["wi"], "bi": task["bi"]}
    if cfg.learning:
        out["w_params"] = w.export_params()
        out["b_params"] = b.export_params()
        if cfg.replay_batch > 1:
            out["w_replay"], out["b_replay"] = w.replay, b.replay
        if cfg.value_replay_batch > 0:
            out["w_vreplay"], out["b_vreplay"] = w.vreplay, b.vreplay
        if cfg.optimizer == "adam":
            out["w_opt"], out["b_opt"] = w.export_opt_state(), b.export_opt_state()
        if cfg.replay_inherit:
            # both engines learned from the same game positions; store them once
            src = w if w.learns else b
            out["positions"] = src.new_rows
            out["vpositions"] = src.new_vrows
    return out


def _worker_sleep(task):
    """Sleep phase for one individual: large-batch updates on its inherited buffer (or on its
    newest positions, task["sleep_ids"])."""
    from engine import Engine
    from positions import Reader
    cfg = _W["cfg"]
    if _W.get("reader") is None or _W["reader"].dirs != task["pos_dirs"]:
        _W["reader"] = Reader(task["pos_dirs"], cfg)
    e = Engine(task["params"], task["lr"], cfg, inherited=task["buf"], reader=_W["reader"],
               vinherited=task["vbuf"], lr_p=task.get("lr_p"))
    st = e.sleep(cfg.sleep_steps, cfg.sleep_batch, cfg.sleep_val, cfg.sleep_eval_every,
                 cfg.sleep_patience, cfg.sleep_warmup, cfg.sleep_bias_correct,
                 ids=task.get("sleep_ids"), epochs=cfg.sleep_epochs)
    return {"params": e.export_params() if st["steps"] else None, "stats": st}


def _worker_label(games):
    """Stockfish-label every position of the given games ((UCI move list, white's result or
    None)) as replay rows with raw labels, plus value-only rows if cfg.value_rows."""
    import bulletchess as bc
    from engine import Features, make_targets, raw_label, value_rows
    cfg, teacher = _W["cfg"], _W["teacher"]
    to_map = (lambda t: t) if cfg.policy_head == "piece_to" else (lambda t: t % 64)
    rows, vrows = [], []
    for line, result in games:
        b = bc.Board()
        teacher.new_game()
        for ply, u in enumerate(line):
            if b in bc.CHECKMATE or b in bc.DRAW:
                break
            f = Features(b)
            an = teacher.analyse(b.fen())
            pt, vt = make_targets(f, an, cfg)
            raw = raw_label(f, an)
            stm = 1 if ply % 2 == 0 else -1
            res = None if result is None else int(round(2 * result - 1))
            raw["res"] = None if res is None else res * stm
            rows.append((f.idx, f.mask, f.fr, to_map(f.to), pt, vt, 1.0, 1.0, raw))
            if cfg.value_rows:
                for r in value_rows(b, f, an, cfg):
                    r[8]["res"] = None if res is None else -res * stm
                    vrows.append(r)
            b.apply(bc.Move.from_uci(u))
    return rows, vrows


def _worker_bench(task):
    """Benchmark game with learning off: engine (fixed colour) vs a fixed opponent."""
    from engine import Engine, RandomPlayer
    from game import play_game
    from teacher import SkillZeroPlayer
    cfg, teacher = _W["cfg"], _W["teacher"]
    eng = Engine(task["params"], 0.0, cfg, learns=False)
    kind = task["opponent"]
    if kind == "random":
        opp = RandomPlayer(task["seed"])
    elif kind == "sf0":
        if "sf0" not in _W:
            _W["sf0"] = SkillZeroPlayer(cfg.stockfish_path, cfg.bench_sf0_nodes)
        opp = _W["sf0"]
    else:  # frozen engine
        opp = Engine(task["opp_params"], 0.0, cfg, learns=False)
    if task["color"] == "white":
        res = play_game(eng, opp, teacher, cfg, learning=False)
        score, acpl = res["result"], res["acpl_white"]
    else:
        res = play_game(opp, eng, teacher, cfg, learning=False)
        score, acpl = 1.0 - res["result"], res["acpl_black"]
    return {**{k: task[k] for k in ("side", "weights", "opponent")},
            "score": score, "acpl": acpl, "plies": res["plies"], "reason": res["reason"]}


# ============================================================================ genetic operators

def _init_stds(cfg):
    from engine import init_std, param_shapes
    return {k: init_std(k, cfg) or 0.02 for k in param_shapes(cfg)}


ACC_ROW_KEYS = ("W2", "Wf", "Wt")   # tensors whose rows belong to accumulator units


def crossover(a, b, cfg, rng):
    pa, pb = a["params"], b["params"]
    child = {k: v.copy() for k, v in pa.items()}
    if cfg.crossover_mode == "neuron":
        # each accumulator unit: input column, bias and outgoing rows from the same parent
        take_b = rng.random(cfg.acc_size) < 0.5
        child["W1"][:, take_b] = pb["W1"][:, take_b]
        child["b1"][take_b] = pb["b1"][take_b]
        for k in ACC_ROW_KEYS:
            child[k][take_b, :] = pb[k][take_b, :]
        # each trunk unit: bias and value weight from the same parent (its incoming W2
        # entries already follow the accumulator units they come from)
        # (with a second trunk layer the same applies to each of its units in turn)
        for bias, out in ((("b2", "W2b"), ("b2b", "w3")) if "W2b" in pa else (("b2", "w3"),)):
            take = rng.random(cfg.trunk_size) < 0.5
            child[bias][take] = pb[bias][take]
            child[out][take, :] = pb[out][take, :]
    else:  # layer / head level
        groups = [("W1", "b1"), ("W2", "b2", "W2b", "b2b", "w3", "b3"), ("Wf", "bf", "Wt", "bt")]
        for g in groups:
            g = [k for k in g if k in pa]
            if rng.random() < 0.5:
                for k in g:
                    child[k] = pb[k].copy()
    lr = a["lr"] if rng.random() < 0.5 else b["lr"]
    out = {"params": child, "lr": lr}
    if "lr_p" in a:
        out["lr_p"] = a["lr_p"] if rng.random() < 0.5 else b["lr_p"]
    return out


def mutate(genome, cfg, rng, stds):
    from engine import PAD, clamp_params
    from engine import POLICY_KEYS
    p = genome["params"]
    pms = getattr(cfg, "policy_mutation_scale", -1.0)
    for k, v in p.items():
        sc = pms if (pms >= 0 and k in POLICY_KEYS) else cfg.mutation_scale
        v += (rng.standard_normal(v.shape, dtype=np.float32) * (sc * stds[k]))
    p["W1"][PAD] = 0.0
    clamp_params(p, cfg)
    lo, hi = cfg.lr_bounds
    genome["lr"] = (cfg.fixed_lr if cfg.fixed_lr > 0 else
                    float(np.clip(genome["lr"] * np.exp(rng.normal(0, cfg.lr_mutation_sigma)), lo, hi)))
    if "lr_p" in genome:
        genome["lr_p"] = float(np.clip(genome["lr_p"] * np.exp(rng.normal(0, cfg.lr_mutation_sigma)),
                                       *cfg.policy_lr_bounds))
    return genome


def copy_genome(g):
    return {"params": {k: v.copy() for k, v in g["params"].items()}} | {k: g[k] for k in ("lr", "lr_p") if k in g}


# ============================================================================ manager

def thermal_state():
    """macOS thermal pressure as reported by pmset (no sudo needed)."""
    try:
        out = subprocess.run(["pmset", "-g", "therm"], capture_output=True, text=True, timeout=5).stdout
    except Exception:
        return None
    state = {}
    for line in out.splitlines():
        if "=" in line:
            k, v = [s.strip() for s in line.split("=", 1)]
            state[k] = v
        elif "No thermal warning" in line or "No performance warning" in line:
            state.setdefault("notes", []).append(line.strip())
    return state


class EvolutionManager:
    def __init__(self, cfg: Config, resume_from: str | None = None):
        from engine import random_genome
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.stds = _init_stds(cfg)
        self.run_dir = os.path.join(cfg.out_dir, cfg.run_name)
        os.makedirs(self.run_dir, exist_ok=True)
        with open(os.path.join(self.run_dir, "config.json"), "w") as f:
            json.dump(cfg.to_dict(), f, indent=2)
        self.generation = 0
        self.next_id = 0
        self.pop = {s: [self._individual(random_genome(cfg, self.rng)) for _ in range(cfg.pop_size)]
                    for s in SIDES}
        self.gen0_champions = None
        self.pos_dir = os.path.join(self.run_dir, "positions")
        self.pos_dirs = [self.pos_dir]          # + the source run's, on resume
        self.heldout = None                     # held-out labelled positions (seed_buffers)
        if cfg.replay_inherit:
            os.makedirs(self.pos_dir, exist_ok=True)
        if resume_from:
            self._load_checkpoint(resume_from)
        elif cfg.seed_dir:
            self._seed_fresh()
        self.heldout_ref = self._heldout_arrays(cfg.heldout_ref) if cfg.heldout_ref else None
        self.executor = ProcessPoolExecutor(
            max_workers=cfg.workers, initializer=_worker_init, initargs=(cfg.to_dict(),))

    def _individual(self, genome, parents=(), parent_fitness=None, rating=(1500.0, 350.0)):
        ind = {"id": self.next_id, "genome": genome, "parents": list(parents),
               "parent_fitness": parent_fitness, "rating": tuple(rating)}
        self.next_id += 1
        return ind

    def close(self):
        self.executor.shutdown(wait=True, cancel_futures=True)

    # ------------------------------------------------------------------ evaluation
    def _schedule(self):
        n, g = self.cfg.pop_size, self.cfg.games_per_individual
        offsets = self.rng.choice(n, size=min(g, n), replace=False)
        sigma = self.rng.permutation(n)
        return [(i, int((sigma[i] + o) % n)) for o in offsets for i in range(n)]

    def _lrs(self, ind):
        """(LR, policy LR) an individual learns with: its genes, under the warm-up cap."""
        lr, lr_p = ind["genome"]["lr"], ind["genome"].get("lr_p")
        cap = self._lr_cap()
        if cap is not None and lr > cap:
            lr_p = None if lr_p is None else lr_p * cap / lr
            lr = cap
        return lr, lr_p

    def sleep_phase(self):
        """policy-bottleneck-plan.md step 5: every individual trains on its inherited buffer
        before its lifetime (after reproduction and mutation), on all workers. The slept weights
        become its birth weights. Stats go to self._sleep_rec for the generation record."""
        cfg = self.cfg
        t0 = time.time()
        inds = [i for s in SIDES for i in self.pop[s]]
        pre = [self._sel_metrics(i["genome"]["params"]) for i in inds] if (
            cfg.log_mutation_effect and self.heldout is not None) else None
        tasks = []
        for i in inds:
            lr = cfg.sleep_lr if cfg.sleep_lr > 0 else i["genome"]["lr"]
            lr_p = None
            if "lr_p" in i["genome"]:
                lr_p = i["genome"]["lr_p"] * (lr / i["genome"]["lr"])
            sids = None
            if cfg.sleep_new_gens > 0:   # only the positions from the last k generations
                g_ = gen_of(i["buf"])
                sids = i["buf"][(g_ >= self.generation - cfg.sleep_new_gens) & (g_ < SEED_GEN0)]
            tasks.append({"params": i["genome"]["params"], "lr": lr, "lr_p": lr_p, "buf": i["buf"],
                          "vbuf": i["vbuf"], "pos_dirs": self.pos_dirs, "sleep_ids": sids})
        outs = list(self.executor.map(_worker_sleep, tasks))
        for i, o in zip(inds, outs):
            if o["params"] is not None:
                i["genome"]["params"] = o["params"]
        st = [o["stats"] for o in outs if o["stats"]["steps"]]
        rec = {"sleep_s": time.time() - t0, "sleep_n": len(st)}
        if st:
            rec["sleep_steps_mean"] = float(np.mean([x["steps"] for x in st]))
            rec["sleep_positions_mean"] = float(np.mean([x.get("positions", 0) for x in st]))
            for j, n in enumerate(("loss", "value", "policy")):
                rec[f"sleep_val_d{n}"] = float(np.mean([x["val_after"][j] - x["val_before"][j] for x in st]))
        if pre is not None:
            d = [[b_ - a_ for a_, b_ in zip(p_, self._sel_metrics(i["genome"]["params"]))]
                 for p_, i in zip(pre, inds)]
            for j, n in enumerate(("value", "policy", "top1", "topk")):
                rec[f"sleep_d{n}"] = float(np.mean([x[j] for x in d]))
            for i in inds:      # lifetime change is then measured from the slept weights
                if "birth_m" in i:
                    i["birth_m"] = self._sel_metrics(i["genome"]["params"])
        self._sleep_rec = rec

    def evaluate(self):
        cfg = self.cfg
        self._sleep_rec = None
        if cfg.sleep_steps > 0 and cfg.replay_inherit and cfg.learning:
            self.sleep_phase()
        for s in SIDES:
            for ind in self.pop[s]:
                ind.update(params=ind["genome"]["params"], score=0.0, games=0, acpl=[], updates=0,
                           replay=[], vreplay=[], opp=[], opt=None, own_rows=[], own_vrows=[],
                           vloss=0.0, ploss=0.0)  # lifetime state starts empty
                ind.setdefault("buf", np.zeros(0, np.int64))           # inherited buffer (ids)
                ind.setdefault("vbuf", np.zeros(0, np.int64))          # inherited value-only rows
        gen_rows = []            # positions learned from this generation (replay_inherit)
        gen_vrows = []           # value-only rows made this generation
        pending = self._schedule()
        busy = set()
        inflight = {}
        games = []
        t0 = time.time()
        while pending or inflight:
            # dispatch every pairing whose two engines are both idle (earliest rounds first)
            still = []
            for wi, bi in pending:
                if len(inflight) < cfg.workers and ("w", wi) not in busy and ("b", bi) not in busy:
                    w, b = self.pop["white"][wi], self.pop["black"][bi]
                    (w_lr, w_lr_p), (b_lr, b_lr_p) = self._lrs(w), self._lrs(b)
                    task = {"wi": wi, "bi": bi, "w_params": w["params"], "w_lr": w_lr,
                            "b_params": b["params"], "b_lr": b_lr,
                            "w_replay": w["replay"], "b_replay": b["replay"],
                            "w_opt": w["opt"], "b_opt": b["opt"],
                            "w_vreplay": w["vreplay"], "b_vreplay": b["vreplay"],
                            "w_lr_p": w_lr_p, "b_lr_p": b_lr_p}
                    if cfg.replay_inherit:
                        task |= {"w_buf": w["buf"], "b_buf": b["buf"], "pos_dirs": self.pos_dirs,
                                 "w_vbuf": w["vbuf"], "b_vbuf": b["vbuf"]}
                    inflight[self.executor.submit(_worker_play, task)] = (wi, bi)
                    busy |= {("w", wi), ("b", bi)}
                else:
                    still.append((wi, bi))
            pending = still
            done, _ = wait(inflight, return_when=FIRST_COMPLETED)
            for fut in done:
                wi, bi = inflight.pop(fut)
                busy -= {("w", wi), ("b", bi)}
                out = fut.result()
                res = out["res"]
                w, b = self.pop["white"][wi], self.pop["black"][bi]
                if cfg.learning:
                    w["params"], b["params"] = out["w_params"], out["b_params"]
                    if "w_replay" in out:
                        w["replay"], b["replay"] = out["w_replay"], out["b_replay"]
                    if "w_vreplay" in out:
                        w["vreplay"], b["vreplay"] = out["w_vreplay"], out["b_vreplay"]
                    if "w_opt" in out:
                        w["opt"], b["opt"] = out["w_opt"], out["b_opt"]
                    if "positions" in out:
                        rows = range(len(gen_rows), len(gen_rows) + len(out["positions"]))
                        gen_rows.extend(out["positions"])
                        w["own_rows"].extend(rows); b["own_rows"].extend(rows)
                        vr = range(len(gen_vrows), len(gen_vrows) + len(out["vpositions"]))
                        gen_vrows.extend(out["vpositions"])
                        w["own_vrows"].extend(vr); b["own_vrows"].extend(vr)
                sc = res["graded"] if cfg.game_score == "graded" else res["result"]
                w["score"] += sc
                b["score"] += 1.0 - sc
                w["opp"].append((bi, sc)); b["opp"].append((wi, 1.0 - sc))
                w["acpl"].append(res["acpl_white"]); b["acpl"].append(res["acpl_black"])
                w["games"] += 1; b["games"] += 1
                w["updates"] += res["w_stats"]["updates"]; b["updates"] += res["b_stats"]["updates"]
                w["vloss"] += res["w_stats"]["value_loss"]; b["vloss"] += res["b_stats"]["value_loss"]
                w["ploss"] += res["w_stats"]["policy_loss"]; b["ploss"] += res["b_stats"]["policy_loss"]
                games.append({k: v for k, v in res.items() if k not in ("w_stats", "b_stats")}
                             | {"wi": wi, "bi": bi})
        wall = time.time() - t0
        if cfg.replay_inherit:
            self._store_positions(gen_rows, gen_vrows)
        if cfg.lr_selection == "head" and cfg.learning:
            self._head_progress()
        self._assign_fitness()
        return games, wall

    # ------------------------------------------------------------------ inherited replay buffers
    def _store_positions(self, gen_rows, gen_vrows=()):
        """Write this generation's positions; each individual's end-of-life buffers become
        inherited ids + the positions it learned from (what its offspring will inherit)."""
        from positions import chunk_path, make_ids, pack, pack_values
        arr, keep = pack(gen_rows)
        np.save(chunk_path(self.pos_dir, self.generation), arr)
        ids = make_ids(self.generation, len(arr))
        row_of = np.cumsum(keep) - 1
        vids = None
        if len(gen_vrows):
            np.save(chunk_path(self.pos_dir, self.generation, value=True), pack_values(gen_vrows))
            vids = make_ids(self.generation, len(gen_vrows), value=True)
        for s in SIDES:
            for ind in self.pop[s]:
                local = np.array([r for r in ind["own_rows"] if keep[r]], dtype=np.int64)
                ind["buf_end"] = np.union1d(ind["buf"], ids[row_of[local]] if len(local) else ids[:0])
                vloc = np.array(ind["own_vrows"], dtype=np.int64)
                ind["vbuf_end"] = (np.union1d(ind["vbuf"], vids[vloc]) if vids is not None and len(vloc)
                                   else ind["vbuf"])
                del ind["own_rows"], ind["own_vrows"]

    def _label(self, games):
        """Label games ((line, white's result)) on all workers -> (policy rows, value rows)."""
        parts = list(self.executor.map(_worker_label, [games[i::self.cfg.workers]
                                                        for i in range(self.cfg.workers)]))
        return [r for p_, _ in parts for r in p_], [r for _, p_ in parts for r in p_]

    def seed_buffers(self, src_dir, gens, heldout=None):
        """Bootstrap inherited buffers on resume: Stockfish-label the source run's last `gens`
        generations of games (the current population's ancestors' games) and give every
        individual a random inherit_capacity subset of them (and value_inherit_capacity of the
        value-only rows, with cfg.value_rows). Labels use the current cfg.sf_depth.
        heldout=(run_dir, gen) takes the held-out set from that run's games instead."""
        from positions import chunk_path, make_ids, pack, pack_values
        games = [json.loads(l) for l in open(os.path.join(src_dir, "games.jsonl"))]
        last = max(g["generation"] for g in games)
        ids, vids = [], []
        t0 = time.time()
        # the generation before the seeded window is a held-out set, never in any buffer
        if heldout:
            h_dir, h_gen = heldout
            lines = [(g["line"], None) for g in map(json.loads, open(os.path.join(h_dir, "games.jsonl")))
                     if g["generation"] == h_gen]
            if not lines:
                raise SystemExit(f"no games of generation {h_gen} in {h_dir}")
        else:
            h_dir, h_gen = src_dir, last - gens
            lines = [(g["line"], None) for g in games if g["generation"] == h_gen]
        held, _ = self._label(lines)
        arr, _ = pack(held)
        np.save(os.path.join(self.run_dir, "heldout.npy"), arr)
        self._load_heldout(self.run_dir)
        print(f"held-out set: {h_dir} generation {h_gen}, depth {self.cfg.sf_depth}, {len(arr)} positions ({time.time() - t0:.0f}s)",
              flush=True)
        for gen in range(last - gens + 1, last + 1):
            rows, vrows = self._label([(g["line"], g.get("result")) for g in games if g["generation"] == gen])
            arr, _ = pack(rows)
            np.save(chunk_path(self.pos_dir, gen), arr)
            ids.append(make_ids(gen, len(arr)))
            if vrows:
                np.save(chunk_path(self.pos_dir, gen, value=True), pack_values(vrows))
                vids.append(make_ids(gen, len(vrows), value=True))
            print(f"seeded generation {gen}: {len(arr)} positions, {len(vrows)} value rows "
                  f"({time.time() - t0:.0f}s)", flush=True)
        for key, got, cap in (("buf", ids, self.cfg.inherit_capacity),
                              ("vbuf", vids, self.cfg.value_inherit_capacity)):
            if not got:
                continue
            got = np.concatenate(got)
            for s in SIDES:
                for ind in self.pop[s]:
                    ind[key] = (got if len(got) <= cap
                                else np.sort(self.rng.choice(got, size=cap, replace=False)))

    def _seed_fresh(self):
        """Fresh run: individual i (whites then blacks) starts with seed ids
        [i x seed_per_lineage, (i+1) x seed_per_lineage) of cfg.seed_dir (seed_gen.py), so
        lineages start disjoint; the seed set's held-out slice becomes the run's heldout.npy."""
        from positions import make_ids
        d = os.path.abspath(self.cfg.seed_dir)
        meta = json.load(open(os.path.join(d, "meta.json")))
        if meta.get("policy_head", self.cfg.policy_head) != self.cfg.policy_head:
            raise SystemExit(f"seed set {d} was made for policy head {meta['policy_head']!r}")
        ids = np.concatenate([make_ids(g, n) for g, n in meta["chunks"]])
        inds = [i for s in SIDES for i in self.pop[s]]
        k = self.cfg.seed_per_lineage
        if len(inds) * k > len(ids):
            raise SystemExit(f"seed set has {len(ids):,} positions, {len(inds)} x {k:,} needed")
        for j, ind in enumerate(inds):
            ind["buf"] = np.sort(ids[j * k:(j + 1) * k])
        self.pos_dirs = [self.pos_dir, d]
        np.save(os.path.join(self.run_dir, "heldout.npy"), np.load(os.path.join(d, "heldout.npy")))
        self._load_heldout(self.run_dir)
        print(f"seeded {len(inds)} individuals with {k:,} positions each from {d} "
              f"(depth {meta['depth']}, k {meta['kmin']}-{meta['kmax']}, |eval| < {meta['max_cp']}); "
              f"held-out {meta['heldout']:,} seed positions", flush=True)

    def _seed_cap(self):
        """Seed positions an inherited buffer may still hold (seed_fade_gens: linear fade)."""
        k, n = self.cfg.seed_per_lineage, self.cfg.seed_fade_gens
        return k if n <= 0 else int(k * max(0.0, 1.0 - self.generation / n))

    def _lr_cap(self):
        """LR warm-up: the cap on the LR used, or None once the warm-up is over."""
        n = self.cfg.lr_warmup_gens
        if n <= 0 or self.generation >= n:
            return None
        s = self.cfg.lr_warmup_start
        return self.cfg.lr_bounds[1] * (s + (1.0 - s) * self.generation / n)

    def _heldout_arrays(self, path):
        """A held-out .npy as the padded MLX arrays engine.heldout_metrics takes."""
        import mlx.core as mx
        from engine import PAD
        from positions import policy_row
        arr = np.load(path)
        n, mp = len(arr), int(arr["nm"].max())
        lm = (np.arange(mp)[None, :] < arr["nm"][:, None]).astype(np.float32)
        idx = arr["idx"].astype(np.int32)
        pt = np.zeros((n, mp), np.float32)
        for i, rec in enumerate(arr):
            r = policy_row(rec, self.cfg, mix=False)
            pt[i, :len(r[4])] = r[4]
        vs = (np.tanh(arr["score"].astype(np.float32) / self.cfg.value_cp_scale)
              if "score" in arr.dtype.names else arr["v"].astype(np.float32))
        cols = (idx, (idx != PAD).astype(np.float32), arr["fr"][:, :mp].astype(np.int32),
                arr["to"][:, :mp].astype(np.int32), lm, pt, vs)
        return [mx.array(np.ascontiguousarray(a)) for a in cols]

    def _load_heldout(self, d):
        """Held-out positions (heldout.npy) as padded MLX arrays for engine.heldout_metrics.
        Policy targets follow the current config; the value reference is always tanh(cp/scale)
        (no game-result mixing), so runs with different value heads or targets compare."""
        import mlx.core as mx
        p = os.path.join(d, "heldout.npy")
        if not os.path.exists(p):
            return
        if d != self.run_dir:
            np.save(os.path.join(self.run_dir, "heldout.npy"), np.load(p))
        self.heldout = self._heldout_arrays(p)
        # every other position: the selection half used by lr_selection="head"
        self.heldout_sel = [mx.array(np.ascontiguousarray(np.array(a)[::2])) for a in self.heldout]

    def _head_progress(self):
        """lr_selection="head": what each individual's lifetime learning did to each head, on
        the selection half of the held-out set: value MSE and policy cross-entropy at birth
        minus at the end of life (positive = improved). The value LR gene is selected on the
        first, the policy LR gene on the second, so neither is credited for the other head's
        learning, nor for game results that come from the inherited weights."""
        import mlx.core as mx
        from engine import heldout_metrics
        if self.heldout is None:
            raise SystemExit('lr_selection "head" needs a held-out set (seed_buffers or a run that has one)')
        k = self.cfg.top_k_root
        for s in SIDES:
            for ind in self.pop[s]:
                b = heldout_metrics({n: mx.array(v) for n, v in ind["genome"]["params"].items()},
                                    *self.heldout_sel, k)
                e = heldout_metrics({n: mx.array(v) for n, v in ind["params"].items()},
                                    *self.heldout_sel, k)
                ind["vprog"], ind["pprog"] = b[0] - e[0], b[1] - e[1]

    def _lr_tournament(self, pop, key):
        idx = self.rng.choice(len(pop), size=self.cfg.tournament_size, replace=False)
        return max((pop[i] for i in idx), key=lambda x: x[key])["genome"]

    def _sel_metrics(self, params):
        """(value MSE, policy CE, top-1, top-k) on the selection half of the held-out set."""
        import mlx.core as mx
        from engine import heldout_metrics
        if self.heldout is None:
            raise SystemExit("log_mutation_effect needs a held-out set")
        return heldout_metrics({k: mx.array(v) for k, v in params.items()}, *self.heldout_sel,
                               self.cfg.top_k_root)

    def _mutation_record(self, pop):
        """Held-out change (selection half; + = loss up) from this generation's mutations
        (children, mutated vs as crossed over) and from lifetime learning (end of life vs
        birth), and weight-space diversity: mean pairwise L2 distance between individuals'
        end-of-life weights, over all tensors and over the policy head alone."""
        from engine import POLICY_KEYS
        out = {}
        mut = [i["mut_d"] for i in pop if "mut_d" in i]
        if mut:
            for j, n in enumerate(("value", "policy", "top1", "topk")):
                out[f"mutation_d{n}"] = float(np.mean([d[j] for d in mut]))
        life = []
        for i in pop:
            b = i.get("birth_m") or self._sel_metrics(i["genome"]["params"])
            life.append([e_ - b_ for b_, e_ in zip(b, self._sel_metrics(i["params"]))])
        for j, n in enumerate(("value", "policy", "top1", "topk")):
            out[f"lifetime_d{n}"] = float(np.mean([d[j] for d in life]))
            out.setdefault(f"mutation_d{n}", float("nan"))
        for name, keys in (("diversity", None), ("diversity_policy", POLICY_KEYS)):
            X = np.stack([np.concatenate([v.ravel() for k, v in sorted(i["params"].items())
                                          if keys is None or k in keys]) for i in pop]).astype(np.float64)
            sq = (X * X).sum(1)
            d2 = np.maximum(sq[:, None] + sq[None, :] - 2 * X @ X.T, 0)
            iu = np.triu_indices(len(pop), 1)
            out[name] = float(np.sqrt(d2[iu]).mean())
        return out

    def _behaviour_diversity(self, pop, n=2000):
        """Do the individuals choose different moves? On the first n positions of the held-out
        selection half: top1_agreement = mean over pairs of individuals of the share of positions
        where their policies' top moves agree (1 = behavioural clones), and distinct_top1 = mean
        number of different top moves per position across the population. Evaluations:
        value_spread = mean over positions of the standard deviation of the individuals' values
        (search scale, -1..1), value_gap = mean over pairs of the mean absolute value difference."""
        import mlx.core as mx
        from engine import heldout_top_moves
        idx, mask, fr, to, lmask = self.heldout_sel[:5]
        sub = [a[:n] for a in (idx, mask, fr, to, lmask)]
        res = [heldout_top_moves({k: mx.array(v) for k, v in i["params"].items()}, *sub, with_value=True)
               for i in pop]
        M = np.stack([r[0] for r in res])                 # individuals x positions
        V = np.stack([r[1] for r in res])
        agree = (M[:, None, :] == M[None, :, :]).mean(axis=2)
        vgap = np.abs(V[:, None, :] - V[None, :, :]).mean(axis=2)
        iu = np.triu_indices(len(pop), 1)
        out = {"top1_agreement": float(agree[iu].mean()),
               "distinct_top1": float(np.mean([len(np.unique(M[:, j])) for j in range(M.shape[1])])),
               "value_spread": float(V.std(axis=0).mean()), "value_gap": float(vgap[iu].mean())}
        if self.cfg.islands > 1:
            isl = np.array([self.island_of(j) for j in range(len(pop))])
            same = (isl[:, None] == isl[None, :])[iu]
            out["top1_agreement_within"] = float(agree[iu][same].mean())
            out["top1_agreement_between"] = float(agree[iu][~same].mean())
            out["value_gap_within"] = float(vgap[iu][same].mean())
            out["value_gap_between"] = float(vgap[iu][~same].mean())
        return out

    def heldout_losses(self, params):
        """(value MSE, policy cross-entropy, top-1 accuracy, top-k recall) on the held-out set;
        k = top_k_root, the moves the search considers at the root."""
        import mlx.core as mx
        from engine import heldout_metrics
        p = {k: mx.array(v) for k, v in params.items()}
        return heldout_metrics(p, *self.heldout, self.cfg.top_k_root)

    def _inherit_buffer(self, parents, key="buf"):
        """Union of the parents' end-of-life buffers ("buf" or the value-only "vbuf"), without
        positions older than inherit_max_age generations, randomly subsampled to capacity."""
        if not self.cfg.replay_inherit:
            return None
        from positions import gen_of
        bufs = [p_[key + "_end"] for p_ in parents]
        buf = bufs[0]
        for b_ in bufs[1:]:
            buf = np.union1d(buf, b_)
        if self.cfg.inherit_max_age > 0:
            # the age cap bounds how many lifetimes can sample a position (§1a)
            buf = buf[gen_of(buf) > self.generation - self.cfg.inherit_max_age]
        if key == "buf":
            # distinct positions before the capacity cut, and how much the parents' buffers share
            # (the shared fraction of the smaller one; NaN for a single parent)
            self._buf_stats = {"union": len(buf), "overlap": float("nan")}
            if len(bufs) == 2 and id(parents[0]) != id(parents[1]) and min(map(len, bufs)):
                self._buf_stats["overlap"] = (len(np.intersect1d(bufs[0], bufs[1], assume_unique=True))
                                              / min(map(len, bufs)))
        if key == "buf" and self.cfg.seed_dir:
            seed = is_seed(buf)
            sc = self._seed_cap()
            if seed.sum() > sc:   # seed scaffolding: at most seed_cap, fading out
                s_ids = self.rng.choice(buf[seed], size=sc, replace=False)
                buf = np.sort(np.concatenate([buf[~seed], s_ids]))
        cap = self.cfg.inherit_capacity if key == "buf" else self.cfg.value_inherit_capacity
        if len(buf) > cap:
            buf = np.sort(self.rng.choice(buf, size=cap, replace=False))
        return buf

    def _set_buffers(self, child, parents):
        child["buf"] = self._inherit_buffer(parents)
        child["vbuf"] = self._inherit_buffer(parents, "vbuf")
        child["buf_union"] = self._buf_stats["union"]
        child["buf_overlap"] = self._buf_stats["overlap"]

    def _prune_positions(self):
        """Delete this run's generation files that no individual's buffer references any more."""
        from positions import VFLAG, gen_of
        live = set()
        for s in SIDES:
            for ind in self.pop[s]:
                for key in ("buf", "vbuf"):
                    b = ind.get(key)
                    if b is not None and len(b):
                        live |= {(int(g), bool(v)) for g, v in
                                 set(zip(gen_of(b).tolist(), ((b & VFLAG) != 0).tolist()))}
        for name in os.listdir(self.pos_dir):
            if name.startswith("gen_") and name.endswith(".npy"):
                key = (int(name[4:9]), name.endswith("_v.npy"))
                if key not in live:
                    os.remove(os.path.join(self.pos_dir, name))

    # ------------------------------------------------------------------ fitness
    def _assign_fitness(self):
        """Selection key per individual. Every component is relative to the opposing population:
          raw score    mean game score (W/D/L or graded),
          shared score competitive fitness sharing: sum_j s_ij / sum_k s_kj,
          rating       persistent Glicko-1 rating, conservative r - k*RD.
        With more than one of {score (raw or shared), rating}, fitness = mean percentile rank."""
        cfg = self.cfg
        if cfg.ratings:
            self._update_ratings()
        for s in SIDES:
            pop, other = self.pop[s], self.pop["black" if s == "white" else "white"]
            # total score taken off each opponent by this side (the sharing divisor)
            taken = np.zeros(len(other))
            for ind in pop:
                for j, sc in ind["opp"]:
                    taken[j] += sc
            for ind in pop:
                acpl = float(np.mean(ind["acpl"])) if ind["acpl"] else 0.0
                ind["mean_acpl"] = acpl
                ind["raw_score"] = ind["score"] / max(1, ind["games"])
                ind["shared_score"] = float(sum(sc / taken[j] for j, sc in ind["opp"] if taken[j] > 0))
                base = ind["shared_score"] if cfg.fitness_sharing else ind["raw_score"]
                ind["base_fitness"] = base - cfg.acpl_tiebreak * acpl
            if cfg.ratings:
                key = np.array([i["rating"][0] - cfg.rating_k * i["rating"][1] for i in pop])
                base = np.array([i["base_fitness"] for i in pop])
                rank = lambda x: np.argsort(np.argsort(x)) / (len(x) - 1)
                fit = (rank(base) + rank(key)) / 2
                for ind, f, k_ in zip(pop, fit, key):
                    ind["fitness"], ind["conservative_rating"] = float(f), float(k_)
            else:
                for ind in pop:
                    ind["fitness"] = ind["base_fitness"]

    def _update_ratings(self):
        """One Glicko-1 rating period over this generation's games, both populations in one pool
        (whites only meet blacks, so they share a single scale). Scores may be graded (0..1)."""
        q = np.log(10) / 400
        g = lambda rd: 1 / np.sqrt(1 + 3 * q * q * rd * rd / np.pi ** 2)
        old = {s: [tuple(i["rating"]) for i in self.pop[s]] for s in SIDES}
        for s in SIDES:
            o = "black" if s == "white" else "white"
            for n, ind in enumerate(self.pop[s]):
                r, rd = old[s][n]
                if not ind["opp"]:
                    continue
                d2inv, delta = 0.0, 0.0
                for j, sc in ind["opp"]:
                    rj, rdj = old[o][j]
                    gj = g(rdj)
                    e = 1 / (1 + 10 ** (-gj * (r - rj) / 400))
                    d2inv += q * q * gj * gj * e * (1 - e)
                    delta += gj * (sc - e)
                denom = 1 / rd ** 2 + d2inv
                ind["rating"] = (float(r + q / denom * delta), float(max(30.0, np.sqrt(1 / denom))))

    # ------------------------------------------------------------------ reproduction
    def _tournament(self, pop):
        if self.cfg.selection == "random":
            return pop[int(self.rng.integers(len(pop)))]
        idx = self.rng.choice(len(pop), size=min(self.cfg.tournament_size, len(pop)), replace=False)
        return max((pop[i] for i in idx), key=lambda x: x["fitness"])

    def _heritable(self, ind):
        """What a parent passes on: birth genome (Baldwinian) or learned weights (Lamarckian)."""
        if self.cfg.inheritance == "lamarckian":
            return {"params": ind["params"]} | {k: ind["genome"][k] for k in ("lr", "lr_p") if k in ind["genome"]}
        if self.cfg.inheritance != "baldwinian":
            raise ValueError(f"unknown inheritance {self.cfg.inheritance!r}")
        return ind["genome"]

    def island_of(self, slot):
        return slot // (self.cfg.pop_size // max(1, self.cfg.islands))

    def migrating(self):
        """Whether this generation's reproduction moves each island's best to the next island."""
        c = self.cfg
        return c.islands > 1 and c.migrate_every > 0 and (self.generation + 1) % c.migrate_every == 0

    def reproduce(self):
        cfg = self.cfg
        n_isl = max(1, cfg.islands)
        if cfg.pop_size % n_isl:
            raise ValueError(f"pop_size {cfg.pop_size} is not divisible by islands {n_isl}")
        size = cfg.pop_size // n_isl
        migrate = self.migrating()
        for s in SIDES:
            groups = [self.pop[s][i * size:(i + 1) * size] for i in range(n_isl)]
            best = [max(g_, key=lambda x: x["fitness"]) for g_ in groups]
            new_all = []
            for isl, members in enumerate(groups):
                migrant = best[(isl - 1) % n_isl] if migrate else None
                new_all += self._reproduce_group(members, size, migrant)
            self.pop[s] = new_all
        self._finish_reproduce()

    def _reproduce_group(self, members, size, migrant=None):
        """Next generation of one island (or of the whole side, without islands): elites,
        an optional migrant from another island (kept unchanged, with its buffer, like an elite),
        then children of tournament-selected parents from this island only."""
        cfg = self.cfg
        if cfg.elitism + (migrant is not None) > size:
            raise ValueError(f"elitism {cfg.elitism} (+ migrant) does not fit an island of {size}")
        if True:   # (body kept at its pre-island indentation)
            if cfg.selection == "random":     # control: elites and parents ignore fitness
                pop = [members[i] for i in self.rng.permutation(len(members))]
            else:
                pop = sorted(members, key=lambda x: x["fitness"], reverse=True)
            new = []
            if migrant is not None:
                r, rd = migrant["rating"]
                new.append(self._individual(copy_genome(self._heritable(migrant)), [migrant["id"]],
                                            migrant["fitness"],
                                            (r, min(350.0, float(np.hypot(rd, cfg.rating_drift))))))
                new[-1]["elite"] = True
                new[-1]["migrant"] = True
                if cfg.replay_inherit:
                    self._set_buffers(new[-1], (migrant,))
            for e in pop[: cfg.elitism]:   # elites: birth weights (Baldwinian) / learned (Lamarckian)
                r, rd = e["rating"]   # same individual: rating carries over, uncertainty drifts up
                new.append(self._individual(copy_genome(self._heritable(e)), [e["id"]], e["fitness"],
                                            (r, min(350.0, float(np.hypot(rd, cfg.rating_drift))))))
                new[-1]["elite"] = True
                if cfg.replay_inherit:
                    self._set_buffers(new[-1], (e,))
            while len(new) < size:
                a = self._tournament(pop)
                buf_par = None
                if self.rng.random() < cfg.crossover_prob:
                    b = self._tournament(pop)
                    g = crossover(self._heritable(a), self._heritable(b), cfg, self.rng)
                    parents, pf = [a["id"], b["id"]], (a["fitness"] + b["fitness"]) / 2
                    par = (a, b)
                else:
                    g, parents, pf = copy_genome(self._heritable(a)), [a["id"]], a["fitness"]
                    par = (a,)
                    if cfg.replay_inherit and cfg.buffer_both_parents:
                        # weights from a alone; the buffer also from a second parent (vertical
                        # transmission only: a selected parent, never a shared pool)
                        b = self._tournament(pop)
                        buf_par = (a, b)
                if cfg.lr_selection == "head" and cfg.learning:
                    # LR genes selected on their own head's lifetime improvement (see _head_progress)
                    g["lr"] = self._lr_tournament(pop, "vprog")["lr"]
                    if "lr_p" in g:
                        g["lr_p"] = self._lr_tournament(pop, "pprog")["lr_p"]
                # child's prior: parents' mean rating, their RD widened for the new genome
                r = float(np.mean([p_["rating"][0] for p_ in par]))
                rd = float(np.sqrt(np.mean([p_["rating"][1] ** 2 for p_ in par]) + cfg.rating_child_rd ** 2))
                pre = self._sel_metrics(g["params"]) if cfg.log_mutation_effect else None
                new.append(self._individual(mutate(g, cfg, self.rng, self.stds), parents, pf,
                                            (r, min(350.0, rd))))
                if pre is not None:
                    new[-1]["birth_m"] = self._sel_metrics(new[-1]["genome"]["params"])
                    new[-1]["mut_d"] = [b_ - a_ for a_, b_ in zip(pre, new[-1]["birth_m"])]
                if cfg.replay_inherit:
                    self._set_buffers(new[-1], buf_par or par)
            return new

    def _finish_reproduce(self):
        cfg = self.cfg
        if cfg.replay_inherit and cfg.retrain_every <= 0:   # retraining reads every stored generation
            self._prune_positions()
        if cfg.ratings:
            # children inherit their (selected) parents' mean rating, which inflates the scale;
            # only rating differences matter, so re-centre the pooled mean on 1500
            shift = 1500.0 - np.mean([i["rating"][0] for s in SIDES for i in self.pop[s]])
            for s in SIDES:
                for i in self.pop[s]:
                    i["rating"] = (i["rating"][0] + shift, i["rating"][1])
        self.generation += 1

    # ------------------------------------------------------------------ periodic offline retraining
    def _retrain_ids(self):
        """Ids of every stored game position (policy rows) in the lineage's position dirs."""
        from positions import chunk_path, make_ids
        where = {}
        for d in self.pos_dirs:
            if not os.path.isdir(d):
                continue
            for n in os.listdir(d):
                if n.startswith("gen_") and n.endswith(".npy") and "_v" not in n:
                    g = int(n[4:-4])
                    if g < SEED_GEN0 and g < self.generation:
                        where.setdefault(g, d)
        gens = sorted(where)
        if self.cfg.retrain_gens > 0:
            gens = gens[-self.cfg.retrain_gens:]
        if not gens:
            return np.zeros(0, np.int64), gens
        ids = np.concatenate([make_ids(g, len(np.load(chunk_path(where[g], g), mmap_mode="r")))
                              for g in gens])
        return ids, gens

    def retrain(self):
        """Train one network offline on all stored positions (the capacity test's recipe: Adam,
        batch retrain_batch, retrain_steps steps) and put it into each side's population in place
        of an island's weakest non-elite child. The network sees the board from the side to move,
        so the same weights enter both sides. Runs in this process between generations."""
        import mlx.core as mx
        from engine import Engine, heldout_metrics, random_genome
        from positions import Reader
        cfg = self.cfg
        t0 = time.time()
        ids, gens = self._retrain_ids()
        if not len(ids):
            return None
        elites = [i for s in SIDES for i in self.pop[s] if i.get("elite")]
        best = max(elites or [i for s in SIDES for i in self.pop[s]],
                   key=lambda i: i.get("parent_fitness") or 0.0)
        rng = np.random.default_rng([cfg.seed, self.generation, 7])
        if cfg.retrain_init == "best":
            P = {k: v.copy() for k, v in best["genome"]["params"].items()}
        elif cfg.retrain_init == "scratch":
            P = random_genome(cfg, rng)["params"]
        else:
            raise ValueError(f"unknown retrain_init {cfg.retrain_init!r}")
        eng = Engine(P, cfg.retrain_lr, cfg, inherited=ids, reader=Reader(self.pos_dirs, cfg))
        eng._rng = rng
        held = [(n, a) for n, a in (("heldout", self.heldout), ("ref", self.heldout_ref)) if a is not None]

        def metrics(params):
            p = {k: mx.array(v) for k, v in params.items()}
            return {n: [float(x) for x in heldout_metrics(p, *a, cfg.top_k_root)] for n, a in held}

        rec = {"generation": self.generation, "positions": int(len(ids)), "gens": [gens[0], gens[-1]],
               "init": cfg.retrain_init, "steps": cfg.retrain_steps,
               "best_id": best["id"], "best": metrics(best["genome"]["params"]), "history": []}
        nb = cfg.retrain_batch
        for step in range(1, cfg.retrain_steps + 1):
            eng.step(eng._sample([], ids, nb), nb)
            if step % cfg.retrain_eval_every == 0 or step == cfg.retrain_steps:
                m = metrics(eng.export_params())
                rec["history"].append({"step": step, **m})
                print(f"   retrain step {step:6d}: " + "  ".join(
                    f"{n} v {x[0]:.4f} p {x[1]:.3f}" for n, x in m.items()), flush=True)
        params = eng.export_params()
        out = os.path.join(self.run_dir, "retrained")
        os.makedirs(out, exist_ok=True)
        np.savez(os.path.join(out, f"gen_{self.generation:04d}.npz"), **params)

        n_isl = max(1, cfg.islands)
        size = cfg.pop_size // n_isl
        k = self.generation // cfg.retrain_every
        targets = range(n_isl) if cfg.retrain_islands == "all" else [k % n_isl]
        rec["islands"] = list(targets)
        rec["replaced"] = {}
        for s in SIDES:
            for isl in targets:
                slots = range(isl * size, (isl + 1) * size)
                cands = [j for j in slots if not self.pop[s][j].get("elite") and not self.pop[s][j].get("migrant")]
                if not cands:
                    continue
                j = min(cands, key=lambda j: self.pop[s][j].get("parent_fitness") or 0.0)
                donor = max((self.pop[s][x] for x in slots), key=lambda i: i.get("parent_fitness") or 0.0)
                genome = {"params": {kk: v.copy() for kk, v in params.items()}}
                genome |= {g: donor["genome"][g] for g in ("lr", "lr_p") if g in donor["genome"]}
                new = self._individual(genome, [], donor.get("parent_fitness"), (donor["rating"][0], 350.0))
                new["retrained"] = True
                if cfg.replay_inherit:      # lifetime learning starts from the island best's buffer
                    new["buf"], new["vbuf"] = donor.get("buf"), donor.get("vbuf")
                rec["replaced"].setdefault(s, []).append(self.pop[s][j]["id"])
                self.pop[s][j] = new
        rec["final"] = rec["history"][-1] if rec["history"] else None
        rec["seconds"] = time.time() - t0
        self._append("retrain.jsonl", rec)
        return rec

    # ------------------------------------------------------------------ benchmark (§3.1)
    def benchmark(self):
        cfg = self.cfg
        best = {s: max(self.pop[s], key=lambda x: x["fitness"]) for s in SIDES}
        if self.gen0_champions is None:
            self.gen0_champions = {s: copy_genome(best[s]["genome"]) for s in SIDES}
        tasks = []
        for s in SIDES:
            other = "black" if s == "white" else "white"
            for wname, params in (("birth", best[s]["genome"]["params"]),
                                  ("learned", best[s]["params"])):
                base = {"side": s, "color": s, "weights": wname, "params": params}
                for k in range(cfg.bench_games_random):
                    tasks.append(base | {"opponent": "random", "seed": int(self.rng.integers(1 << 30))})
                for _ in range(cfg.bench_games_sf0):
                    tasks.append(base | {"opponent": "sf0"})
                tasks.append(base | {"opponent": "gen0", "opp_params": self.gen0_champions[other]["params"]})
        results = list(self.executor.map(_worker_bench, tasks))
        summary = {}
        for r in results:
            key = f'{r["side"]}/{r["weights"]}/{r["opponent"]}'
            d = summary.setdefault(key, {"games": 0, "score": 0.0, "acpl": []})
            d["games"] += 1; d["score"] += r["score"]; d["acpl"].append(r["acpl"])
        for d in summary.values():
            d["score_rate"] = d["score"] / d["games"]
            d["acpl"] = float(np.mean(d["acpl"]))
        return summary

    # ------------------------------------------------------------------ saving engines
    def save_engines(self, sub, top=3, learned=True):
        """Save the top engines per side: birth genome (+ end-of-life learned weights)."""
        out = os.path.join(self.run_dir, sub)
        os.makedirs(out, exist_ok=True)
        meta = []
        for s in SIDES:
            ranked = sorted(self.pop[s], key=lambda x: x["fitness"], reverse=True)[:top]
            for rank, ind in enumerate(ranked):
                name = f"{s}_rank{rank}"
                np.savez_compressed(os.path.join(out, name + "_birth.npz"), **ind["genome"]["params"])
                if learned and self.cfg.learning:
                    np.savez_compressed(os.path.join(out, name + "_learned.npz"), **ind["params"])
                meta.append({"name": name, "side": s, "rank": rank, "id": ind["id"],
                             "generation": self.generation, "fitness": ind["fitness"],
                             "score": ind["score"], "games": ind["games"],
                             "mean_acpl": ind["mean_acpl"], "lr": ind["genome"]["lr"],
                             "lr_p": ind["genome"].get("lr_p")})
        with open(os.path.join(out, "meta.json"), "w") as f:
            json.dump({"config": self.cfg.to_dict(), "engines": meta}, f, indent=2)
        return out

    # ------------------------------------------------------------------ logging
    def generation_record(self, games, wall):
        cfg = self.cfg
        rec = {"generation": self.generation, "wall_s": wall, "games": len(games),
               "plies": int(sum(g["plies"] for g in games)), "time": time.time()}
        rec["plies_per_s"] = rec["plies"] / wall if wall else 0.0
        if self._lr_cap() is not None:
            rec["lr_cap"] = self._lr_cap()
        if cfg.seed_dir:
            rec["seed_cap"] = self._seed_cap()
        if getattr(self, "_sleep_rec", None):
            rec.update(self._sleep_rec)
        sf_calls = sum(g["sf_calls"] for g in games)
        rec["sf_ms_per_call"] = 1000 * sum(g["sf_s"] for g in games) / max(1, sf_calls)
        hits = sum(g.get("sf_cache_hits", 0) for g in games)
        rec["sf_cache_hit_rate"] = hits / max(1, hits + sf_calls)
        if cfg.offline_rows > 0:
            off_calls = sum(g.get("sf_off_calls", 0) for g in games)
            rec["offline_rows"] = int(sum(g.get("offline_rows", 0) for g in games))
            rec["sf_off_ms_per_call"] = 1000 * sum(g.get("sf_off_s", 0.0) for g in games) / max(1, off_calls)
            rec["sf_off_s_share"] = (sum(g.get("sf_off_s", 0.0) for g in games)
                                     / max(1e-9, sum(g["sf_s"] + g.get("sf_off_s", 0.0) for g in games)))
        moves = sum(g["moves"] for g in games)
        rec["search_ms_per_move"] = 1000 * sum(g["search_s"] for g in games) / max(1, moves)
        rec["learn_ms_per_update"] = 1000 * sum(g["learn_s"] for g in games) / max(1, 2 * sf_calls)
        rec["game_s_mean"] = float(np.mean([g["seconds"] for g in games]))
        rec["worker_utilisation"] = sum(g["seconds"] for g in games) / (wall * cfg.workers)
        rec["results"] = {r: sum(1 for g in games if g["reason"] == r)
                          for r in ("checkmate", "draw", "adjudicated")}
        rec["white_score"] = float(np.mean([g["result"] for g in games]))
        if all("graded" in g for g in games):
            rec["white_graded"] = float(np.mean([g["graded"] for g in games]))
        # opening diversity: distinct move sequences over the first n plies, as a fraction of games
        if all("line" in g for g in games):
            rec["distinct_lines"] = {n: len({tuple(g["line"][:n]) for g in games}) / len(games)
                                     for n in (4, 8, 16, 24)}
        for s in SIDES:
            pop = self.pop[s]
            fit = np.array([i["fitness"] for i in pop])
            lrs = np.array([i["genome"]["lr"] for i in pop])
            rec[s] = {
                "fitness_mean": float(fit.mean()), "fitness_max": float(fit.max()),
                "fitness_min": float(fit.min()), "fitness_std": float(fit.std()),
                "acpl_mean": float(np.mean([i["mean_acpl"] for i in pop])),
                "lr_mean": float(lrs.mean()), "lr_median": float(np.median(lrs)),
                **({"lr_p_median": float(np.median([i["genome"]["lr_p"] for i in pop]))}
                   if "lr_p" in pop[0]["genome"] else {}),
                **({"value_progress_mean": float(np.mean([i["vprog"] for i in pop])),
                    "policy_progress_mean": float(np.mean([i["pprog"] for i in pop]))}
                   if "vprog" in pop[0] else {}),
                "log10_lr_mean": float(np.log10(lrs).mean()),
                "score_mean": float(np.mean([i["raw_score"] for i in pop])),
                "score_std": float(np.std([i["raw_score"] for i in pop])),
                "shared_mean": float(np.mean([i["shared_score"] for i in pop])),
                "rating_mean": float(np.mean([i["rating"][0] for i in pop])),
                "rating_max": float(np.max([i["rating"][0] for i in pop])),
                "rd_mean": float(np.mean([i["rating"][1] for i in pop])),
            }
            upd = sum(i["updates"] for i in pop)
            if upd:   # training loss on the minibatches the engines learned from
                rec[s]["train_value_loss"] = sum(i["vloss"] for i in pop) / upd
                rec[s]["train_policy_loss"] = sum(i["ploss"] for i in pop) / upd
            if cfg.replay_inherit:
                rec[s]["inherited_mean"] = float(np.mean([len(i["buf"]) for i in pop]))
                if cfg.seed_dir:   # share of inherited positions that are seed scaffolding
                    rec[s]["seed_frac_mean"] = float(np.mean([is_seed(i["buf"]).mean() if len(i["buf"])
                                                              else 0.0 for i in pop]))
                if all("buf_union" in i for i in pop):
                    rec[s]["buf_union_mean"] = float(np.mean([i["buf_union"] for i in pop]))
                    ov = [i["buf_overlap"] for i in pop if not np.isnan(i["buf_overlap"])]
                    rec[s]["buf_overlap_mean"] = float(np.mean(ov)) if ov else float("nan")
            if self.heldout is not None:
                # end-of-life weights (what Lamarckian offspring inherit); best = top fitness
                hl = [self.heldout_losses(i["params"]) for i in pop]
                best = int(np.argmax([i["fitness"] for i in pop]))
                for j, name in enumerate(("value", "policy", "top1", "topk")):
                    rec[s][f"heldout_{name}_mean"] = float(np.mean([h[j] for h in hl]))
                    rec[s][f"heldout_{name}_best"] = hl[best][j]
            if self.heldout_ref is not None:
                from engine import heldout_metrics
                import mlx.core as mx
                hr = [heldout_metrics({k: mx.array(v) for k, v in i["params"].items()},
                                      *self.heldout_ref, cfg.top_k_root) for i in pop]
                for j, name in enumerate(("value", "policy", "top1", "topk")):
                    rec[s][f"ref_heldout_{name}_mean"] = float(np.mean([h[j] for h in hr]))
            if self.heldout is not None:
                rec[s].update(self._behaviour_diversity(pop))
            if cfg.log_mutation_effect and self.heldout is not None:
                rec[s].update(self._mutation_record(pop))
            deltas = [i["fitness"] - i["parent_fitness"] for i in pop
                      if i["parent_fitness"] is not None and not i.get("elite")]
            if deltas:
                rec[s]["child_minus_parent"] = float(np.mean(deltas))
        rec["thermal"] = thermal_state()
        return rec

    def checkpoint(self):
        path = os.path.join(self.run_dir, "checkpoint.pkl")
        with open(path + ".tmp", "wb") as f:
            pickle.dump({"generation": self.generation, "next_id": self.next_id,
                         "rng": self.rng.bit_generator.state,
                         "pop": {s: [{k: ind[k] for k in ("id", "genome", "parents", "parent_fitness", "elite", "rating", "buf", "vbuf") if k in ind}
                                     for ind in self.pop[s]] for s in SIDES},
                         "gen0_champions": self.gen0_champions, "pos_dirs": self.pos_dirs}, f)
        os.replace(path + ".tmp", path)

    def _load_checkpoint(self, src_dir):
        """Continue from another run's checkpoint (population, RNG, gen counter, gen-0 champions).

        The checkpoint is written after reproduce(), so it holds the next, not-yet-evaluated
        generation. History (generations/benchmark logs, champion snapshots) is copied over so
        plots of the new run cover the whole lineage.
        """
        import shutil
        with open(os.path.join(src_dir, "checkpoint.pkl"), "rb") as f:
            ck = pickle.load(f)
        self.generation, self.next_id = ck["generation"], ck["next_id"]
        self.rng.bit_generator.state = ck["rng"]
        self.pop = ck["pop"]
        for s in SIDES:
            for ind in self.pop[s]:
                ind.setdefault("rating", (1500.0, 350.0))   # checkpoints from before ratings
                if self.cfg.policy_lr_gene and "lr_p" not in ind["genome"]:
                    from engine import init_policy_lr
                    ind["genome"]["lr_p"] = init_policy_lr(ind["genome"]["lr"], self.cfg)
                if self.cfg.value_head == "wdl":             # scalar value head -> WDL (§3)
                    from engine import to_wdl_head
                    to_wdl_head(ind["genome"]["params"])
        if self.cfg.value_head == "wdl" and ck["gen0_champions"]:
            from engine import to_wdl_head
            for g in ck["gen0_champions"].values():
                to_wdl_head(g["params"])
        self.gen0_champions = ck["gen0_champions"]
        # stored positions referenced by inherited buffers stay in the source run's directories
        self.pos_dirs = [self.pos_dir] + [d for d in ck.get("pos_dirs", []) if d != self.pos_dir]
        self._load_heldout(src_dir)
        if os.path.abspath(src_dir) != os.path.abspath(self.run_dir):
            for name in ("generations.jsonl", "benchmark.jsonl"):
                if os.path.exists(os.path.join(src_dir, name)):
                    shutil.copy(os.path.join(src_dir, name), os.path.join(self.run_dir, name))
            if os.path.isdir(os.path.join(src_dir, "champions")):
                shutil.copytree(os.path.join(src_dir, "champions"),
                                os.path.join(self.run_dir, "champions"), dirs_exist_ok=True)
        with open(os.path.join(self.run_dir, "config.json"), "w") as f:
            json.dump(self.cfg.to_dict() | {"resumed_from": os.path.abspath(src_dir),
                                            "resumed_at_generation": self.generation}, f, indent=2)

    def _append(self, name, rec):
        with open(os.path.join(self.run_dir, name), "a") as f:
            f.write(json.dumps(rec) + "\n")

    # ------------------------------------------------------------------ main loop
    def run(self, generations=None, benchmark=True, on_generation=None, games_log=False,
            save_final=False, time_budget=None):
        """time_budget (s): stop after the first generation that ends past it (the generation
        count is then an upper bound); used to give a control the same wall-clock as a fork."""
        generations = generations or self.cfg.generations
        t_start = time.time()
        for n in range(generations):
            rt = None
            if self.cfg.retrain_every > 0 and self.generation > 0 and self.generation % self.cfg.retrain_every == 0:
                print(f"retraining a network offline on the stored positions (gen {self.generation})", flush=True)
                rt = self.retrain()
            games, wall = self.evaluate()
            rec = self.generation_record(games, wall)
            if rt:
                rec["retrain_s"] = rt["seconds"]
                rec["retrain_positions"] = rt["positions"]
                rec["retrain_islands"] = rt["islands"]
            if self.cfg.islands > 1:
                rec["migrated"] = self.migrating()      # this generation's reproduction migrates
            last = n == generations - 1 or (time_budget and time.time() - t_start >= time_budget)
            final = save_final and last
            if benchmark and (self.generation % self.cfg.benchmark_every == 0 or final):
                t0 = time.time()
                rec["benchmark"] = self.benchmark()
                rec["benchmark_s"] = time.time() - t0
                self._append("benchmark.jsonl", {"generation": self.generation, **rec["benchmark"]})
                self.save_engines(f"champions/gen_{self.generation:03d}", top=1, learned=False)
            self._append("generations.jsonl", rec)
            # pedigree: who was in each slot (games.jsonl wi / bi index these lists) and their parents
            self._append("pedigree.jsonl", {"generation": self.generation, **{
                s: [{"id": i["id"], "parents": i["parents"], "fitness": float(i["fitness"]),
                     "elite": bool(i.get("elite")), "migrant": bool(i.get("migrant")),
                     "retrained": bool(i.get("retrained")),
                     "island": self.island_of(j), "lr": float(i["genome"]["lr"])}
                    for j, i in enumerate(self.pop[s])]
                for s in SIDES}})
            if games_log:
                for g in games:
                    self._append("games.jsonl", {"generation": self.generation, **g})
            if on_generation:
                on_generation(rec)
            if final:
                self.save_engines("best")
            self.reproduce()
            self.checkpoint()
            if last:
                break
