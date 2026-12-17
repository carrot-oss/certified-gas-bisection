"""E4 extension: a schedule that starts with one unamplified round (j = 0), against the base
schedule (21), on the Table 6 instances (Section VI-G, "An extension: letting the controller
choose").

Both schedules run Algorithm 1 with the synthesis-robust index on outcomes drawn from the exact
Grover law (simulate.GroverLawSampler). Resource approximation: the Clifford+T counts and the
rotation count R(j) of each size n are taken from graph 0 of that size and used for all 30
graphs (the T-count of a query hardly depends on the pivot or the weights). The main sweep
(E3) and the baselines (E4 run.py) count every graph's own circuit instead.

Usage:  python E4_baselines/prototype_hybrid.py E4_baselines/Result/prototype_hybrid.csv 4,5,...,14
Output: one row per (schedule, n, graph): correct, status, queries q, sum_t j_t sj, max j,
        total T-count over all shots totT, peak T-count peakT.
"""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from gascert.env import ensure_hashseed                           # noqa: E402
ensure_hashseed()

import pandas as pd                                               # noqa: E402

from gascert import seeds                                         # noqa: E402
from gascert.algorithm import run_certified, summarize            # noqa: E402
from gascert.circuits import dicke_query                          # noqa: E402
from gascert.config import (DELTA, EDGE_PROB, EPS_ROT, SHOTS,     # noqa: E402
                            WEIGHT_MAX, WEIGHT_MIN)
from gascert.graphs import (brute_force_half_weights, random_weighted_graph,  # noqa: E402
                            total_weight)
from gascert.index import ConfidenceIndex                         # noqa: E402
from gascert.resources import metrics_gridsynth                   # noqa: E402
from gascert.schedule import base_schedule                        # noqa: E402
from gascert.simulate import GroverLawSampler                     # noqa: E402

GRAPHS = 30


def size_metrics(n):
    """Per-j resources of graph 0 of size n, computed once per j."""
    G0 = random_weighted_graph(n, EDGE_PROB, WEIGHT_MIN, WEIGHT_MAX, seeds.graph_seed(n, 0))
    cost = {}

    def M(j):
        if j not in cost:
            cost[j] = metrics_gridsynth(dicke_query(G0, total_weight(G0), j, measure=False), EPS_ROT)
        return cost[j]
    return M


def run_size(n):
    M = size_metrics(n)
    N = math.comb(n, math.ceil(n / 2))
    base = base_schedule(N, DELTA, SHOTS)
    rows = []
    for s in range(GRAPHS):
        G = random_weighted_graph(n, EDGE_PROB, WEIGHT_MIN, WEIGHT_MAX, seeds.graph_seed(n, s))
        truth, _ = brute_force_half_weights(G, math.ceil(n / 2))
        law = GroverLawSampler(G, 'dicke')
        for name, sched in (('base', base), ('hybrid', [0] + base)):
            r = run_certified(
                G, delta=DELTA, shots=SHOTS, N=N, M_max=N, schedule=sched,
                index_factory=lambda NN, sh, Mm: ConfidenceIndex(
                    NN, sh, Mm, eta=lambda j: M(j)['rotations'] * EPS_ROT),
                sim_seed=lambda q, s=s: seeds.derive('HYB', n, s, q),
                metrics=lambda G_, pivot, j: M(j), sampler=law.counts)
            a = summarize(r)
            rows.append(dict(sched=name, n=n, s=s, correct=r['best_weight'] == truth,
                             status=r['status'], q=a['queries'], sj=a['grover_iterations'],
                             maxj=a['max_j'], totT=a.get('total_t_count', 0) * SHOTS,
                             peakT=a.get('peak_t_count', 0)))
    return rows


def main():
    out = sys.argv[1]
    nodes = [int(x) for x in sys.argv[2].split(',')]
    rows = []
    for n in nodes:
        rows += run_size(n)
        print(n, flush=True)
        pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == '__main__':
    main()
