"""E4: end-to-end comparison at a matched error target (Table 12, Fig. 13, Section VI-G) and
the BBHT controller (Fig. 10, Section VI-D).

Arms (all adaptive; certified arms use Algorithm 1, delta = 1 %, s = 1024, synthesis-robust index
(14) at eps_rot = 1e-9, same x_0 start):
  proposed     Dicke-subspace certified GAS            (= the E3 main sweep; not rerun here)
  full_qubit   full-space certified GAS, qubit-optimised oracle   N = 2^n, M <= C(n, n/2)
  full_depth   full-space certified GAS, depth-optimised oracle   N = 2^n
  sample_dicke sampling only from the Dicke state (j = 0), certified    N = C(n, n/2)
  sample_full  sampling only, uniform bitstrings (j = 0), certified     N = 2^n
  bbht         BBHT controller on the Dicke circuit (no certificate)

Simulation: 'aer' = statevector of the circuit (default; every published row), or 'law' = exact
Grover-law sampling (simulate.GroverLawSampler, validated against Aer state by state in
tests/test_sampler.py; faster, recorded as a separate dataset because sim is part of the key).
Resources are always counted on the compiled circuit (Ross-Selinger, eps_rot = 1e-9).

Usage: python run.py ARMS N_LIST GRAPHS [SIM]        e.g.  python run.py full_qubit 4,5,6 30 aer
Output: Result/e4_runs.csv (one row per run); summary.py then writes Result/e4_summary.csv
"""
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from gascert.env import ensure_hashseed, environment               # noqa: E402
ensure_hashseed()

import pandas as pd                                                 # noqa: E402

from gascert import seeds                                           # noqa: E402
from gascert.algorithm import run_bbht, run_certified, summarize    # noqa: E402
from gascert.circuits import (dicke_query, fullspace_query_depth_opt,  # noqa: E402
                              fullspace_query_qubit_opt, uniform_query)
from gascert.config import (DELTA, EDGE_PROB, EPS_ROT, SHOTS,       # noqa: E402
                            WEIGHT_MAX, WEIGHT_MIN)
from gascert.graphs import brute_force_half_weights, random_weighted_graph, total_weight  # noqa: E402
from gascert.index import ConfidenceIndex                           # noqa: E402
from gascert.io import ResumableCSV                                 # noqa: E402
from gascert.resources import MetricCache, metrics_gridsynth        # noqa: E402
from gascert.schedule import base_schedule                          # noqa: E402
from gascert.simulate import GroverLawSampler                       # noqa: E402

OUT = os.path.join(HERE, 'Result')
ARM_IDS = {'proposed': 1, 'full_qubit': 2, 'full_depth': 3, 'sample_dicke': 4,
           'sample_full': 5, 'bbht': 6}
ARMS = {
    'proposed':     dict(builder=dicke_query, space='dicke', sampling=False),
    'full_qubit':   dict(builder=fullspace_query_qubit_opt, space='full', sampling=False),
    'full_depth':   dict(builder=fullspace_query_depth_opt, space='full', sampling=False),
    'sample_dicke': dict(builder=dicke_query, space='dicke', sampling=True),
    'sample_full':  dict(builder=uniform_query, space='full', sampling=True),
    'bbht':         dict(builder=dicke_query, space='dicke', sampling=False),
}
Q_MAX_AMPLIFIED, Q_MAX_SAMPLING = 60, 20000

COLS = ['arm', 'node_num', 'sample', 'sim', 'N', 'target_min', 'w_x0', 'found_weight', 'correct',
        'status', 'certified', 'gave_up', 'gamma', 'queries', 'pivots', 'grover_iterations',
        'oracle_calls', 'shots_total', 'max_j', 'num_qubits', 'peak_depth', 'peak_t_count',
        'peak_t_depth', 'total_t_count', 'shot_t_count', 'infeasible_frac', 'R_peak',
        'time_sec']


def run_one(arm, n, s, sim):
    cfg = ARMS[arm]
    G = random_weighted_graph(n, EDGE_PROB, WEIGHT_MIN, WEIGHT_MAX, seeds.graph_seed(n, s))
    half = math.ceil(n / 2)
    truth, _ = brute_force_half_weights(G, half)
    Nd = math.comb(n, half)
    N = Nd if cfg['space'] == 'dicke' else 2 ** n
    metrics = MetricCache(cfg['builder'], method=lambda qc: metrics_gridsynth(qc, EPS_ROT),
                          tag=f'{arm}-rs{EPS_ROT:g}')
    sampler = None
    if sim == 'law':
        law = GroverLawSampler(G, cfg['space'])
        sampler = law.counts
    sim_seed = lambda q: seeds.derive('E5', ARM_IDS[arm], n, s, q)
    R = {}

    def eta(j):
        if j not in R:
            R[j] = metrics(G, total_weight(G), j)['rotations']
        return R[j] * EPS_ROT

    t0 = time.time()
    if arm == 'bbht':
        r = run_bbht(G, builder=cfg['builder'], N=N, sim_seed=sim_seed, metrics=metrics,
                     sampler=sampler, seed=seeds.derive('E5-bbht', n, s))
        r['status'] = 'NO-CERTIFICATE'
        r['certified'] = False
        r['gamma'] = None
    else:
        kw = dict(schedule=[0], j_floor=0) if cfg['sampling'] else {}
        if not cfg['sampling']:
            kw['schedule'] = base_schedule(N, DELTA, SHOTS)
        r = run_certified(G, delta=DELTA, shots=SHOTS, builder=cfg['builder'], N=N, M_max=Nd,
                          q_max=Q_MAX_SAMPLING if cfg['sampling'] else Q_MAX_AMPLIFIED,
                          index_factory=lambda NN, sh, Mm: ConfidenceIndex(NN, sh, Mm, eta=eta),
                          sim_seed=sim_seed, metrics=metrics, sampler=sampler, **kw)
    a = summarize(r)
    tr = r['trace']
    peak = max(tr, key=lambda t: t.get('t_count', 0)) if tr else {}
    return {'arm': arm, 'node_num': n, 'sample': s, 'sim': sim, 'N': N, 'target_min': truth,
            'w_x0': None if arm == 'bbht' else r.get('w_x0'), 'found_weight': r['best_weight'],
            'correct': r['best_weight'] == truth, 'status': r['status'],
            'certified': r['certified'], 'gave_up': r.get('gave_up'), 'gamma': r['gamma'],
            'queries': a['queries'], 'pivots': a['pivots'],
            'grover_iterations': a['grover_iterations'], 'oracle_calls': a['oracle_calls'],
            'shots_total': SHOTS * a['queries'], 'max_j': a['max_j'],
            'num_qubits': a.get('num_qubits'), 'peak_depth': a.get('peak_depth', 0),
            'peak_t_count': a.get('peak_t_count', 0), 'peak_t_depth': a.get('peak_t_depth', 0),
            'total_t_count': a.get('total_t_count', 0),
            'shot_t_count': SHOTS * a.get('total_t_count', 0),
            'infeasible_frac': a['infeasible_frac'], 'R_peak': peak.get('rotations'),
            'time_sec': time.time() - t0}


def main():
    arms = sys.argv[1].split(',')
    nodes = [int(x) for x in sys.argv[2].split(',')]
    graphs = int(sys.argv[3])
    sim = sys.argv[4] if len(sys.argv) > 4 else 'aer'
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f"hardware_{'-'.join(arms)}.json"), 'w') as f:
        json.dump({**environment(), 'argv': sys.argv, 'experiment': 'E4', 'eps_rot': EPS_ROT,
                   'delta': DELTA, 'shots': SHOTS}, f, indent=2)
    csv = ResumableCSV(os.path.join(OUT, 'e4_runs.csv'), COLS, ['arm', 'node_num', 'sample', 'sim'])
    for arm in arms:
        for n in nodes:
            t_n = time.time()
            for s in range(graphs):
                if csv.is_done(arm=arm, node_num=n, sample=s, sim=sim):
                    continue
                row = run_one(arm, n, s, sim)
                csv.append(row)
            print(f"{arm} n={n} done in {time.time() - t_n:.0f}s", flush=True)
    print("E4 finished")


if __name__ == '__main__':
    main()
