"""E5: one-factor-at-a-time robustness grid (Table 8, Section VI-E; characteristic graphs, VI-F).

Base = Erdos-Renyi p = 0.5, weights U{1..5} (the Table 6 instances). Each family changes exactly
one factor (gascert.graphs.E5_FAMILIES):
  density    p0.2, p0.8
  weights    w_unit, w_u100 (U{1..100}), w_pow2 (2^U{0..6}, heavy tailed)
  structure  reg3 (random 3-regular), sbm (planted bisection, p_in 0.7 / p_out 0.1), ladder (2 x n/2)
plus the characteristic graphs K, S, P (unit weights) at n = 8..12 (Sec. VI-F), and
S_perm, P_perm = the same graphs with random vertex labels (with natural labels x_0 is optimal
for P). sbm and ladder are randomly relabelled for the same reason (gascert.graphs).

Method per graph = E3: Algorithm 1, confidence index (14) on the synthesis-robust
likelihood (eta_j = R(j) eps_rot), Ross-Selinger at eps_rot = 1e-9, Aer sampling. 'base' uses the E3 graph and Aer seeds, so its rows must equal E3 (regression).

Usage: python run.py FAMILIES N_LIST GRAPHS      e.g. python run.py all 6,8,10,12 10
       python run.py chars 8,9,10,11,12 1
Output: Result/e5_runs.csv, Result/e5_queries.csv, Result/hardware_<tag>.json
"""
import json
import math
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from gascert.env import ensure_hashseed, environment             # noqa: E402
ensure_hashseed()

import networkx as nx                                             # noqa: E402
import pandas as pd                                               # noqa: E402

from gascert import seeds                                         # noqa: E402
from gascert.algorithm import run_certified, summarize            # noqa: E402
from gascert.circuits import dicke_query                          # noqa: E402
from gascert.config import DELTA, EPS_ROT, SHOTS                  # noqa: E402
from gascert.graphs import (E5_FAMILIES, brute_force_half_weights,  # noqa: E402
                            characteristic_graph, family_graph, permute_labels, total_weight)
from gascert.index import ConfidenceIndex                         # noqa: E402
from gascert.io import ResumableCSV, drop_orphan_rows            # noqa: E402
from gascert.resources import MetricCache, metrics_gridsynth      # noqa: E402

OUT = os.path.join(HERE, 'Result')
Q_MAX = 60
FAM_IDS = {f: i for i, f in enumerate(list(E5_FAMILIES) + ['K', 'S', 'P', 'S_perm', 'P_perm'])}
CHARS = ('K', 'S', 'P', 'S_perm', 'P_perm')

RUN_COLS = ['family', 'node_num', 'sample', 'graph_seed', 'attempts', 'num_edges', 'sum_weight',
            'w_min', 'w_max', 'search_space', 'distinct_cuts', 'target_min', 'num_optima',
            'optima_fraction', 'w_x0', 'found_weight', 'correct', 'status', 'certified', 'gamma',
            'queries', 'pivots', 'grover_iterations',
            'oracle_calls', 'max_j', 'num_qubits', 'peak_depth', 'peak_t_count', 'peak_t_depth',
            'total_t_count', 'shot_t_count', 'R_peak', 'time_sec']
Q_COLS = ['family', 'node_num', 'sample', 'query', 'pivot', 'j', 'outcome', 'pivot_after',
          'gamma', 'log10_lambda', 'argmax_M', 'feasible_shots',
          'distinct_outcomes', 'num_qubits', 'depth', 't_count', 't_depth', 'rotations']


def make_graph(fam, n, s):
    if fam in ('K', 'S', 'P'):
        return characteristic_graph(fam, n), None, 1
    if fam in ('S_perm', 'P_perm'):         # same graph, random vertex labels (x_0 not special)
        gseed = seeds.derive('E6-graph', FAM_IDS[fam], n, s)
        return permute_labels(characteristic_graph(fam[0], n), random.Random(gseed)), gseed, 1
    gseed = seeds.graph_seed(n, s) if fam == 'base' else seeds.derive('E6-graph', FAM_IDS[fam], n, s)
    G, attempts = family_graph(fam, n, gseed)
    return G, gseed, attempts


def sim_seed_fn(fam, n, s):
    if fam == 'base':
        return lambda q: seeds.sim_seed(n, s, q)          # identical to E3
    return lambda q: seeds.derive('E6', FAM_IDS[fam], n, s, q)


def run_graph(fam, n, s):
    G, gseed, attempts = make_graph(fam, n, s)
    assert nx.is_connected(G)
    half = math.ceil(n / 2)
    truth, lookup = brute_force_half_weights(G, half)
    metrics = MetricCache(dicke_query, method=lambda qc: metrics_gridsynth(qc, EPS_ROT),
                          tag=f'rs{EPS_ROT:g}')
    R_of_j = {}

    def eta(j):
        if j not in R_of_j:
            R_of_j[j] = metrics(G, total_weight(G), j)['rotations']
        return R_of_j[j] * EPS_ROT

    r = run_certified(G, delta=DELTA, shots=SHOTS, q_max=Q_MAX,
                      index_factory=lambda N, sh, Mm: ConfidenceIndex(N, sh, Mm, eta=eta),
                      sim_seed=sim_seed_fn(fam, n, s), metrics=metrics)
    a = summarize(r)
    tr = r['trace']
    silent = [t for t in tr if t['outcome'] == 'silent']
    last = silent[-1] if silent else {}
    peak = max(tr, key=lambda t: t['t_count']) if tr else {}
    ws = [d['weight'] for *_, d in G.edges(data=True)]
    n_opt = sum(1 for w in lookup.values() if w == truth)
    row = {'family': fam, 'node_num': n, 'sample': s, 'graph_seed': gseed, 'attempts': attempts,
           'num_edges': G.number_of_edges(), 'sum_weight': total_weight(G), 'w_min': min(ws),
           'w_max': max(ws), 'search_space': len(lookup),
           'distinct_cuts': len(set(lookup.values())), 'target_min': truth, 'num_optima': n_opt,
           'optima_fraction': n_opt / len(lookup), 'w_x0': r['w_x0'],
           'found_weight': r['best_weight'], 'correct': r['best_weight'] == truth,
           'status': r['status'], 'certified': r['certified'], 'gamma': r['gamma'],
           'queries': a['queries'], 'pivots': a['pivots'],
           'grover_iterations': a['grover_iterations'], 'oracle_calls': a['oracle_calls'],
           'max_j': a['max_j'], 'num_qubits': a.get('num_qubits'),
           'peak_depth': a.get('peak_depth', 0), 'peak_t_count': a.get('peak_t_count', 0),
           'peak_t_depth': a.get('peak_t_depth', 0), 'total_t_count': a.get('total_t_count', 0),
           'shot_t_count': a.get('total_t_count', 0) * SHOTS, 'R_peak': peak.get('rotations'),
           'time_sec': r['time']}
    qrows = [{'family': fam, 'node_num': n, 'sample': s, **{k: t.get(k) for k in Q_COLS[3:]}}
             for t in tr]
    return row, qrows


def main():
    fams = sys.argv[1]
    fams = list(E5_FAMILIES) if fams == 'all' else list(CHARS) if fams == 'chars' \
        else fams.split(',')
    nodes = [int(x) for x in sys.argv[2].split(',')]
    graphs = int(sys.argv[3])
    os.makedirs(OUT, exist_ok=True)
    tag = sys.argv[1].replace(',', '-')
    with open(os.path.join(OUT, f'hardware_{tag}.json'), 'w') as f:
        json.dump({**environment(), 'argv': sys.argv, 'experiment': 'E5', 'eps_rot': EPS_ROT,
                   'delta': DELTA, 'shots': SHOTS, 'q_max': Q_MAX}, f, indent=2)
    runs = ResumableCSV(os.path.join(OUT, 'e5_runs.csv'), RUN_COLS,
                        ['family', 'node_num', 'sample'])
    qcsv = os.path.join(OUT, 'e5_queries.csv')
    if not os.path.exists(qcsv):
        pd.DataFrame(columns=Q_COLS).to_csv(qcsv, index=False)
    drop_orphan_rows(qcsv, runs, ['family', 'node_num', 'sample'])   # rows of an interrupted run
    t_all = time.time()
    for n in nodes:                        # by size first: every family is covered early
        for fam in fams:
            t_c = time.time()
            for s in range(graphs):
                if runs.is_done(family=fam, node_num=n, sample=s):
                    continue
                row, qrows = run_graph(fam, n, s)
                if qrows:
                    pd.DataFrame(qrows)[Q_COLS].to_csv(qcsv, mode='a', header=False, index=False)
                runs.append(row)
            print(f"{fam:7s} n={n:2d} done in {time.time() - t_c:6.0f}s "
                  f"(total {time.time() - t_all:.0f}s)", flush=True)
    print(f"E5 {tag} finished in {time.time() - t_all:.0f}s", flush=True)


if __name__ == '__main__':
    main()
