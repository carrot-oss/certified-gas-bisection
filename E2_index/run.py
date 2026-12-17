"""E2: classical cost of the confidence index (Section IV-H, Proposition 2, Fig. 6).

Two ways to evaluate gamma_t (Eq. 14) for the silent history H at one pivot:
  recompute     the max over M = 1..N of the product over the whole history, recomputed after
                every query: O(N t^2) per pivot
  incremental   a log-likelihood vector over M = 1..N updated once per query: O(N) per query

Part A  decisions  certification time t* and sum_t j_t at the final pivot, n = 4..28,
                   s in {8, 16, 32, 1024}, eta = 0 and eta = R(j) * 1e-9 (n <= 16, R(j) from E1).
Part B  timing     wall-clock of both evaluations along the certifying history (s = 1024),
                   incremental for n = 4..28, recompute for n <= 16.

Usage: python run.py [A,B]
Output: Result/e2_decisions.csv, Result/e2_timing.csv
"""
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from gascert.env import ensure_hashseed                        # noqa: E402
ensure_hashseed()

import pandas as pd                                            # noqa: E402

from gascert.config import DELTA, EPS_ROT                      # noqa: E402
from gascert.index import ConfidenceIndex, confidence_for_N_legacy  # noqa: E402
from gascert.schedule import base_schedule, j_max_for          # noqa: E402

OUT = os.path.join(HERE, 'Result')
E1 = os.path.join(os.path.dirname(HERE), 'E1_synthesis', 'Result', 'e1_resources.csv')
PARTS = sys.argv[1].split(',') if len(sys.argv) > 1 else ['A', 'B']
NODES = list(range(4, 29))   # the index holds one value per M: N = C(28, 14) = 4.0e7 at n = 28
RECOMPUTE_MAX_N = 16
SHOTS_LIST = [8, 16, 32, 1024]


def Nof(n):
    return math.comb(n, math.ceil(n / 2))


def rotations_per_n():
    """Mean R0, R1 per n from E1 (R(j) = R0 + j R1)."""
    r = pd.read_csv(E1)
    r = r[r.eps_rot == r.eps_rot.max()].groupby(['node_num', 'j']).rotations.mean().unstack()
    return {n: (row[0], row[1] - row[0]) for n, row in r.iterrows()}


# ------------------------------------------------------------------------------------- Part A
def certify(index, J0, t_cap=200):
    sj, t = 0, 0
    while t < t_cap:
        j = J0[t % len(J0)]
        t += 1
        sj += j
        if index.update(j) >= 1 - DELTA:
            return t, sj
    return None, sj


def part_a():
    Rn = rotations_per_n()
    rows = []
    for n in NODES:
        N = Nof(n)
        for s in SHOTS_LIST:
            J0 = base_schedule(N, DELTA, s)
            for eta_mode in ('ideal', 'robust_1e-9'):
                if eta_mode == 'robust_1e-9':
                    if n not in Rn:
                        continue
                    R0, R1 = Rn[n]
                    ef = lambda j, R0=R0, R1=R1: (R0 + j * R1) * EPS_ROT
                else:
                    ef = None
                t, sj = certify(ConfidenceIndex(N, s, eta=ef), J0)
                rows.append({'node_num': n, 'N': N, 'shots': s, 'eta': eta_mode, 'j_min': J0[0],
                             'j_max': j_max_for(N), 't_star': t, 'sumj': sj})
        print(f"[A] n={n} done", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, 'e2_decisions.csv'), index=False)


# ------------------------------------------------------------------------------------- Part B
def timed(f, reps=3):
    best = math.inf
    for _ in range(reps):
        t = time.perf_counter()
        f()
        best = min(best, time.perf_counter() - t)
    return best


def part_b():
    rows = []
    s = 1024
    for n in NODES:
        N = Nof(n)
        J0 = base_schedule(N, DELTA, s)
        ex = ConfidenceIndex(N, s)                       # the certifying history (at most 8)
        hist = []
        for k in range(8):
            hist.append(J0[k % len(J0)])
            if ex.update(hist[-1]) >= 1 - DELTA:
                break
        t_len = len(hist)
        rec = {'node_num': n, 'N': N, 'history': str(hist), 't': t_len}

        def run_incremental():
            e = ConfidenceIndex(N, s)
            for j in hist:
                e.update(j)
        rec['sec_incremental_total'] = timed(run_incremental, reps=1 if n >= 25 else 3)
        if n <= RECOMPUTE_MAX_N:
            def run_recompute():
                g = confidence_for_N_legacy(N, s)
                for t in range(1, t_len + 1):
                    g(hist[:t])
            rec['sec_recompute_total'] = timed(run_recompute, reps=1)
        rows.append(rec)
        print(f"[B] n={n} N={N:,} t={t_len} "
              f"incremental {rec['sec_incremental_total']*1e3:.2f} ms  "
              f"recompute {rec.get('sec_recompute_total', float('nan'))*1e3:.2f} ms", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, 'e2_timing.csv'), index=False)


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    for p, f in (('A', part_a), ('B', part_b)):
        if p in PARTS:
            f()
    print(f"E2 finished in {time.time() - t0:.0f}s")
