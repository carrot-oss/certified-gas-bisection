"""S1 - choice of the escalation factor after 2 j_min (Section IV-D, sensitivity of Eq. 21).

For each n and each factor lam, build the schedule j_min, 2 j_min, then
j <- max(j + 1, floor(lam j + 1/2)) up to j_max, followed by the bisection tail
(lam = 2 is the doubling schedule), and play silent queries through the index (14)
(gascert.index.ConfidenceIndex, n = 12..28) until gamma >= 1 - delta. The index depends only on
(N, s, history), so no circuit is needed. Reports queries t*, sum_t j_t and peak j_t.

Usage:  python S1_lambda/run.py
Output: Result/s1_lambda.csv
"""
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import pandas as pd                                                  # noqa: E402
from gascert.index import ConfidenceIndex                            # noqa: E402
from gascert.schedule import (BISECTION_DEPTH, base_schedule_r1,  # noqa: E402
                              j_max_for, j_min_for_delta)

OUT = os.path.join(HERE, 'Result')
os.makedirs(OUT, exist_ok=True)
S, DELTA, T_CAP = 1024, 0.01, 60
PHI = (1 + 5 ** 0.5) / 2
LAMBDAS = [1.2, 1.25, 1.3, 1.35, 1.4, 1.5, PHI, 1.7, 1.8, 1.9, 2.0]


def schedule(N, lam):
    jmax = j_max_for(N)
    jmin = min(j_min_for_delta(N, DELTA, S), jmax)
    js, seen = [], set()

    def push(j):
        j = int(max(1, min(jmax, j)))
        if j not in seen:
            seen.add(j)
            js.append(j)

    push(jmin)
    j = min(2 * jmin, jmax)
    push(j)
    while j < jmax:
        j = max(j + 1, math.floor(lam * j + 0.5))
        push(j)
    push(jmax)
    for d in range(1, BISECTION_DEPTH + 1):
        for m in range(1, 2 ** d, 2):
            push(jmax * m / 2 ** d)
    return js


def certify(N, J):
    idx, hist = ConfidenceIndex(N, S), []          # index (14)
    for t in range(1, T_CAP + 1):
        j = J[(t - 1) % len(J)]
        hist.append(j)
        if idx.update(j) >= 1 - DELTA:
            return t, hist
    return None, hist


def main():
    rows, t0 = [], time.time()
    for n in range(12, 29):                       # one value per M: n <= 28
        N = math.comb(n, math.ceil(n / 2))
        assert schedule(N, 2.0) == base_schedule_r1(N, DELTA, S)      # lam = 2 is doubling
        for lam in LAMBDAS:
            t, h = certify(N, schedule(N, lam))
            rows.append(dict(node_num=n, N=N, lam=round(lam, 6), j_min=h[0], j_max=j_max_for(N),
                             t_star=t, sum_j=sum(h), peak_j=max(h),
                             peak_over_jmax=max(h) / j_max_for(N), history=str(h)))
        print(f'n={n} [{time.time() - t0:.0f}s]', flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(OUT, 's1_lambda.csv'), index=False)


if __name__ == '__main__':
    main()
