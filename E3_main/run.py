"""E3: main sweep (Table 6, Fig. 8; Section VI-B).

Per graph: Algorithm 1 with
  * stopping index  = confidence index (14) on the synthesis-robust likelihood (26),
                      eta_j = R(j) * EPS_ROT with R(j) counted on this graph's own circuit;
  * resources       = Ross-Selinger Clifford+T at EPS_ROT = 1e-9 for every executed circuit.

Usage: python run.py [n_list] [graphs_per_size] [tag]
       python run.py 4,5,6,7,8,9,10,11,12,13,14 30 main
       python run.py 15,16 10 stretch
Output: Result/e3_<tag>_runs.csv (one row per graph), Result/e3_<tag>_queries.csv (one row per
        query), Result/hardware_<tag>.json
"""
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from gascert.env import ensure_hashseed, environment             # noqa: E402
ensure_hashseed()

import pandas as pd                                               # noqa: E402

from gascert import seeds                                         # noqa: E402
from gascert.algorithm import run_certified, summarize            # noqa: E402
from gascert.circuits import dicke_query                          # noqa: E402
from gascert.config import (DELTA, EDGE_PROB, EPS_ROT, SHOTS,     # noqa: E402
                            WEIGHT_MAX, WEIGHT_MIN)
from gascert.graphs import brute_force_half_weights, random_weighted_graph, total_weight  # noqa: E402
from gascert.index import ConfidenceIndex                         # noqa: E402
from gascert.io import ResumableCSV, drop_orphan_rows            # noqa: E402
from gascert.resources import MetricCache, metrics_gridsynth      # noqa: E402

OUT = os.path.join(HERE, 'Result')
NODES = [int(x) for x in sys.argv[1].split(',')] if len(sys.argv) > 1 else list(range(4, 15))
GRAPHS = int(sys.argv[2]) if len(sys.argv) > 2 else 30
TAG = sys.argv[3] if len(sys.argv) > 3 else 'main'
Q_MAX = 60

RUN_COLS = ['node_num', 'sample', 'graph_seed', 'num_edges', 'sum_weight', 'search_space',
            'target_min', 'num_optima', 'w_x0', 'found_weight', 'correct', 'status', 'certified',
            'gamma', 'log10_lambda_final',
            'queries', 'pivots', 'grover_iterations', 'oracle_calls', 'max_j', 'num_qubits',
            'peak_depth', 'peak_t_count', 'peak_t_depth', 'total_depth', 'total_t_count',
            'total_t_depth', 'shot_t_count', 'infeasible_frac', 'R_peak', 'eps_circuit_peak',
            'eta_peak', 'time_sec']
Q_COLS = ['node_num', 'sample', 'query', 'pivot', 'j', 'outcome', 'pivot_after', 'gamma',
          'log10_lambda', 'argmax_M', 'feasible_shots',
          'distinct_outcomes', 'num_qubits', 'depth', 't_count', 't_depth', 'rotations']


def run_graph(n, s):
    G = random_weighted_graph(n, EDGE_PROB, WEIGHT_MIN, WEIGHT_MAX, seeds.graph_seed(n, s))
    half = math.ceil(n / 2)
    truth, lookup = brute_force_half_weights(G, half)
    metrics = MetricCache(dicke_query, method=lambda qc: metrics_gridsynth(qc, EPS_ROT),
                          tag=f'rs{EPS_ROT:g}')
    R_of_j = {}

    def eta(j):
        # rotation count does not depend on the pivot (pivot only sets X gates), so count once
        if j not in R_of_j:
            R_of_j[j] = metrics(G, total_weight(G), j)['rotations']
        return R_of_j[j] * EPS_ROT

    r = run_certified(G, delta=DELTA, shots=SHOTS, q_max=Q_MAX,
                      index_factory=lambda N, sh, Mm: ConfidenceIndex(N, sh, Mm, eta=eta),
                      sim_seed=lambda q: seeds.sim_seed(n, s, q), metrics=metrics)
    a = summarize(r)
    tr = r['trace']
    silent = [t for t in tr if t['outcome'] == 'silent']
    last = silent[-1] if silent else {}
    peak = max(tr, key=lambda t: t['t_count']) if tr else {}
    row = {'node_num': n, 'sample': s, 'graph_seed': seeds.graph_seed(n, s),
           'num_edges': G.number_of_edges(), 'sum_weight': total_weight(G),
           'search_space': math.comb(n, half), 'target_min': truth,
           'num_optima': sum(1 for w in lookup.values() if w == truth), 'w_x0': r['w_x0'],
           'found_weight': r['best_weight'], 'correct': r['best_weight'] == truth,
           'status': r['status'], 'certified': r['certified'], 'gamma': r['gamma'],
           'log10_lambda_final': last.get('log10_lambda'),
           'queries': a['queries'], 'pivots': a['pivots'],
           'grover_iterations': a['grover_iterations'], 'oracle_calls': a['oracle_calls'],
           'max_j': a['max_j'], 'num_qubits': a.get('num_qubits'),
           'peak_depth': a.get('peak_depth', 0), 'peak_t_count': a.get('peak_t_count', 0),
           'peak_t_depth': a.get('peak_t_depth', 0), 'total_depth': a.get('total_depth', 0),
           'total_t_count': a.get('total_t_count', 0), 'total_t_depth': a.get('total_t_depth', 0),
           'shot_t_count': a.get('total_t_count', 0) * SHOTS,
           'infeasible_frac': a['infeasible_frac'],
           'R_peak': peak.get('rotations'),
           'eps_circuit_peak': (peak.get('rotations') or 0) * EPS_ROT,
           'eta_peak': (peak.get('rotations') or 0) * EPS_ROT, 'time_sec': r['time']}
    qrows = [{'node_num': n, 'sample': s, **{k: t.get(k) for k in Q_COLS[2:]}} for t in tr]
    return row, qrows


def main():
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f'hardware_{TAG}.json'), 'w') as f:
        json.dump({**environment(), 'argv': sys.argv, 'experiment': f'E3 {TAG}',
                   'eps_rot': EPS_ROT, 'delta': DELTA, 'shots': SHOTS, 'q_max': Q_MAX}, f, indent=2)
    runs = ResumableCSV(os.path.join(OUT, f'e3_{TAG}_runs.csv'), RUN_COLS, ['node_num', 'sample'])
    qcsv = os.path.join(OUT, f'e3_{TAG}_queries.csv')
    if not os.path.exists(qcsv):
        pd.DataFrame(columns=Q_COLS).to_csv(qcsv, index=False)
    drop_orphan_rows(qcsv, runs, ['node_num', 'sample'])   # rows of an interrupted run
    t_all = time.time()
    for n in NODES:
        t_n = time.time()
        for s in range(GRAPHS):
            if runs.is_done(node_num=n, sample=s):
                continue
            row, qrows = run_graph(n, s)
            if qrows:                      # zero queries when x0 already satisfies B <= w_min
                pd.DataFrame(qrows)[Q_COLS].to_csv(qcsv, mode='a', header=False, index=False)
            runs.append(row)
            print(f"  n={n:2d} s={s:2d} {row['status']:15s} correct={row['correct']} "
                  f"q={row['queries']} sumj={row['grover_iterations']} peakT={row['peak_t_count']:,} "
                  f"{row['time_sec']:.1f}s", flush=True)
        print(f"n={n} done in {time.time() - t_n:.0f}s (total {time.time() - t_all:.0f}s)", flush=True)
    print(f"E3 {TAG} finished in {time.time() - t_all:.0f}s")


if __name__ == '__main__':
    main()
