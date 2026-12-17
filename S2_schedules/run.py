"""S2 - three schedules side by side: doubling, x1.3 only, and Eq. (21) (third entry g + x1.3).
Backs the peak-cost prediction beyond the simulated range (Section VI-B).

Silent queries are played through the index (14) until gamma >= 1 - delta (no circuit is
needed: the index depends only on N, s and the history). Two grids:
  * s = 1024, delta = 1 %, n = 12..28 (the paper's operating point);
  * the calibration grid s in {8, 16, 32}, delta in {0.5, 0.2, 0.1, 0.05, 0.01}, n in {6, 8, 10, 12}.
Output: Result/s2_schedules.csv
"""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import pandas as pd                                                  # noqa: E402
from gascert.index import ConfidenceIndex                            # noqa: E402
from gascert.schedule import (BISECTION_DEPTH, base_schedule, base_schedule_r1,  # noqa: E402
                              j_max_for, j_min_for_delta)

OUT = os.path.join(HERE, 'Result')
os.makedirs(OUT, exist_ok=True)


def x13(N, d, s):
    jmax = j_max_for(N)
    jmin = min(j_min_for_delta(N, d, s), jmax)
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
        j = max(j + 1, math.floor(1.3 * j + 0.5))
        push(j)
    push(jmax)
    for dd in range(1, BISECTION_DEPTH + 1):
        for m in range(1, 2 ** dd, 2):
            push(jmax * m / 2 ** dd)
    return js


def certify(N, s, d, J, cap=200):
    idx, h = ConfidenceIndex(N, s), []
    for t in range(1, cap + 1):
        j = J[(t - 1) % len(J)]
        h.append(j)
        if idx.update(j) >= 1 - d:
            return t, h
    return None, h


def main():
    rows = []
    grid = [(n, 1024, 0.01) for n in range(12, 29)]
    grid += [(n, s, d) for n in (6, 8, 10, 12) for s in (8, 16, 32)
             for d in (0.5, 0.2, 0.1, 0.05, 0.01)]
    for n, s, d in grid:
        N = math.comb(n, math.ceil(n / 2))
        jmax = j_max_for(N)
        for name, J in (('doubling', base_schedule_r1(N, d, s)), ('x1.3', x13(N, d, s)),
                        ('eq21', base_schedule(N, d, s))):
            t, h = certify(N, s, d, J)
            rows.append(dict(node_num=n, N=N, shots=s, delta=d, schedule=name, j_min=J[0],
                             j_max=jmax, t_star=t, sum_j=sum(h), peak_j=max(h),
                             peak_over_jmax=max(h) / jmax, history=str(h)))
        print(n, s, d, flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, 's2_schedules.csv'), index=False)


if __name__ == '__main__':
    main()
