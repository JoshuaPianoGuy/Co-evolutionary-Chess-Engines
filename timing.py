"""Time back-to-back generations under full parallel load to expose thermal throttling.

The fixed-depth Stockfish call is a near-constant amount of work, so its ms/call is a clean
speed probe: if it climbs over the run while the work stays the same, the CPU is being
throttled. Network search/learn ms per move is a second probe.

    python timing.py --generations 5 --workers 10
    python timing.py --minutes 10          # keep going until 10 minutes have passed
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from config import Config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--generations", type=int, default=5)
    ap.add_argument("--minutes", type=float, default=0.0, help="if set, run until this much time passed")
    ap.add_argument("--workers", type=int, default=Config().workers)
    ap.add_argument("--pop", type=int, default=Config.pop_size)
    ap.add_argument("--games", type=int, default=Config.games_per_individual)
    ap.add_argument("--run-name", default=f"timing_{time.strftime('%Y%m%d_%H%M%S')}")
    a = ap.parse_args()

    cfg = Config(run_name=a.run_name, workers=a.workers, pop_size=a.pop, games_per_individual=a.games)
    from evolution_manager import EvolutionManager, thermal_state
    print(f"workers={cfg.workers} pop={cfg.pop_size}/side games/ind={cfg.games_per_individual} "
          f"sf_depth={cfg.sf_depth} multipv={cfg.sf_multipv} max_plies={cfg.max_plies}")
    print("thermal at start:", thermal_state())
    t_setup = time.time()
    mgr = EvolutionManager(cfg)
    # warm-up: spawn workers + MLX compile, so generation 0 isn't charged for it
    list(mgr.executor.map(_noop, range(cfg.workers)))
    print(f"setup {time.time() - t_setup:.1f}s")

    probe = Probe(cfg.stockfish_path)
    hdr = (f'{"gen":>3} {"elapsed":>8} {"wall_s":>7} {"games":>5} {"plies":>6} {"ply/s":>6} '
           f'{"sf_ms":>6} {"search_ms":>9} {"learn_ms":>8} {"game_s":>6} {"util":>5} '
           f'{"probe_knps":>10}  thermal')
    print(hdr)
    t0 = time.time()
    rows = []

    def report(rec):
        th = rec["thermal"] or {}
        th_s = ",".join(f"{k}={v}" for k, v in th.items() if k != "notes") or "no warning"
        rec["probe_knps"] = probe.run()
        rec["elapsed_s"] = time.time() - t0
        with open(os.path.join(cfg.out_dir, cfg.run_name, "timing.jsonl"), "a") as f:
            f.write(json.dumps({k: rec[k] for k in (
                "generation", "elapsed_s", "wall_s", "games", "plies", "plies_per_s", "sf_ms_per_call",
                "search_ms_per_move", "learn_ms_per_update", "game_s_mean", "worker_utilisation",
                "probe_knps", "thermal")}) + "\n")
        print(f'{rec["generation"]:>3} {time.time() - t0:>8.1f} {rec["wall_s"]:>7.1f} {rec["games"]:>5} '
              f'{rec["plies"]:>6} {rec["plies_per_s"]:>6.0f} {rec["sf_ms_per_call"]:>6.2f} '
              f'{rec["search_ms_per_move"]:>9.2f} {rec["learn_ms_per_update"]:>8.2f} '
              f'{rec["game_s_mean"]:>6.2f} {rec["worker_utilisation"]:>5.2f} '
              f'{rec["probe_knps"]:>10.0f}  {th_s}', flush=True)
        rows.append(rec)

    try:
        gen = 0
        while True:
            gen += 1
            last = (time.time() - t0 >= a.minutes * 60 - walls_estimate(rows)) if a.minutes \
                else gen >= a.generations
            # the final generation also runs one benchmark pass, timed separately
            mgr.cfg.benchmark_every = 1 if last else 10**9
            mgr.run(generations=1, benchmark=last, on_generation=report, games_log=True)
            if last:
                break
        bench_s = rows[-1].get("benchmark_s", float("nan"))
    finally:
        mgr.close()
        probe.close()

    total = time.time() - t0
    walls = np.array([r["wall_s"] for r in rows])
    sf = np.array([r["sf_ms_per_call"] for r in rows])
    kn = np.array([r["probe_knps"] for r in rows])
    pps = np.array([r["plies_per_s"] for r in rows])
    k = max(1, len(rows) // 4)
    print(f"\n{len(rows)} generations in {total:.1f}s (mean {walls.mean():.1f}s/gen, "
          f"benchmark pass {bench_s:.1f}s)")
    print(f"first {k} gen(s): {pps[:k].mean():.0f} ply/s, sf {sf[:k].mean():.2f} ms/call")
    print(f"last  {k} gen(s): {pps[-k:].mean():.0f} ply/s, sf {sf[-k:].mean():.2f} ms/call")
    print(f"probe: first {kn[:k].mean():.0f} knps, last {kn[-k:].mean():.0f} knps "
          f"({100 * (kn[-k:].mean() / kn[:k].mean() - 1):+.1f}%)")
    print("thermal at end:", thermal_state())
    print("logs:", os.path.join(cfg.out_dir, cfg.run_name))


def walls_estimate(rows):
    return rows[-1]["wall_s"] if rows else 0.0


class Probe:
    """Fixed single-thread Stockfish workload run from the (otherwise idle) main process
    between generations (same work every time, so falling knps = a slower, throttled chip)."""
    FENS = ["r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
            "r2q1rk1/pp2bppp/2n1pn2/3p4/3P4/2NBPN2/PP3PPP/R2Q1RK1 w - - 0 10"]
    NODES = 400_000

    def __init__(self, path):
        from teacher import UCIEngine
        self.eng = UCIEngine(path, {"Threads": 1, "Hash": 16})

    def run(self):
        t = time.perf_counter()
        for fen in self.FENS:
            self.eng.new_game()
            self.eng._send("position fen " + fen)
            self.eng._send(f"go nodes {self.NODES}")
            self.eng._until("bestmove")
        return len(self.FENS) * self.NODES / (time.perf_counter() - t) / 1000

    def close(self):
        self.eng.close()


def _noop(_):
    time.sleep(0.5)   # forces every worker to start (and run its warm-up) before timing
    return os.getpid()


if __name__ == "__main__":
    main()
