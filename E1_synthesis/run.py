"""E1: Ross-Selinger synthesis, error budget, and the synthesis-robust confidence index
(Section V-A, Lemma 3, Fig. 7, Table 6).

Part A  sk_error      operator error achieved by a Solovay-Kitaev (recursion degree 0)
                      pass on every distinct non-Clifford angle in the circuits.
Part B  resources     Clifford+T depth / T-count / T-depth / rotation count R(j) of the query
                      circuits (n = 4..16, j = 0, 1, 2), Ross-Selinger at eps_rot = 1e-2 .. 1e-12.
Part C  robust        cost of the robust index: certification time t* of the final pivot when
                      beta(j,M) = min(1, 1 - P_hit + eta_j)^s with eta_j = R(j) * eps_rot,
                      versus the ideal index (eta = 0).
Part D  index_effect  change of gamma itself: d_gamma = gamma - gamma~ and the inflation
                      rho = (1-gamma~)/(1-gamma) of the false-certification bound at the
                      certifying history (the precision-selection criterion).
Parts C and D read Part B's output.

Usage:  python run.py [A,B,C,D] [graphs_per_size]       (default: all four parts, 10 graphs)
Output: Result/e1_sk_error.csv (A), e1_resources.csv (B), e1_robust.csv (C),
        e1_index_effect.csv and e1_index_steps.csv (D)
"""
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from gascert.env import ensure_hashseed, write_environment     # noqa: E402
ensure_hashseed()

import numpy as np                                              # noqa: E402
import pandas as pd                                             # noqa: E402
from qiskit import QuantumCircuit                               # noqa: E402
from qiskit.quantum_info import Operator                        # noqa: E402
from qiskit.transpiler import PassManager                       # noqa: E402
from qiskit.transpiler.passes import SolovayKitaev              # noqa: E402

from gascert import seeds                                       # noqa: E402
from gascert.circuits import dicke_query                        # noqa: E402
from gascert.config import DELTA, EDGE_PROB, SHOTS, WEIGHT_MAX, WEIGHT_MIN  # noqa: E402
from gascert.graphs import random_weighted_graph, total_weight  # noqa: E402
from gascert.index import ConfidenceIndex                       # noqa: E402
from gascert.io import ResumableCSV                             # noqa: E402
from gascert.resources import (_clifford_t_rz, metrics_gridsynth,  # noqa: E402
                               rotation_compiled)
from gascert.schedule import base_schedule                      # noqa: E402

OUT = os.path.join(HERE, 'Result')
EPS = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10, 1e-11, 1e-12]
NODES = list(range(4, 17))
JS = (0, 1, 2)
PARTS = sys.argv[1].split(',') if len(sys.argv) > 1 else ['A', 'B', 'C', 'D']
GRAPHS = int(sys.argv[2]) if len(sys.argv) > 2 else 10


def graph(n, s):
    return random_weighted_graph(n, EDGE_PROB, WEIGHT_MIN, WEIGHT_MAX, seeds.graph_seed(n, s))


def phase_dist(U, V):
    a = np.mod(np.angle(np.linalg.eigvals(U.conj().T @ V)), 2 * np.pi)
    s = np.sort(a)
    gaps = np.diff(np.concatenate([s, [s[0] + 2 * np.pi]]))
    return 2 * np.sin((2 * np.pi - gaps.max()) / 4)


# --------------------------------------------------------------------------------------- Part A
def part_a():
    """Distinct non-Clifford angles over all Part-B circuits -> SK(0) operator error."""
    angles = set()
    for n in NODES:
        for s in range(min(GRAPHS, 3)):
            G = graph(n, s)
            tr = rotation_compiled(dicke_query(G, total_weight(G), 1))
            for inst in tr.data:
                if inst.operation.name == 'rz':
                    th = float(inst.operation.params[0])
                    if _clifford_t_rz(th) is None:
                        angles.add(round(th % (2 * math.pi), 12))
    sk = SolovayKitaev(recursion_degree=0)
    rows = []
    for th in sorted(angles):
        qc = QuantumCircuit(1)
        qc.rz(th, 0)
        approx = PassManager([sk]).run(qc)
        err = phase_dist(Operator(qc).data, Operator(approx).data)
        ops = approx.count_ops()
        rows.append({'theta': th, 'sk0_error': err, 'sk0_t': ops.get('t', 0) + ops.get('tdg', 0),
                     'sk0_len': sum(ops.values())})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, 'e1_sk_error.csv'), index=False)
    print(f"[A] {len(df)} distinct angles; SK(0) operator error: mean {df.sk0_error.mean():.4f}, "
          f"median {df.sk0_error.median():.4f}, max {df.sk0_error.max():.4f}", flush=True)


# --------------------------------------------------------------------------------------- Part B
B_COLS = ['node_num', 'sample', 'j', 'eps_rot', 'num_qubits', 'rotations', 'eps_circuit',
          'depth', 't_count', 't_depth', 'sec']


def part_b():
    csv = ResumableCSV(os.path.join(OUT, 'e1_resources.csv'), B_COLS, ['node_num', 'sample', 'j'])
    for n in NODES:
        t_n = time.time()
        for s in range(GRAPHS):
            G = graph(n, s)
            for j in JS:
                if csv.is_done(node_num=n, sample=s, j=j):
                    continue
                t0 = time.time()
                qc = dicke_query(G, total_weight(G), j)
                tr = rotation_compiled(qc)
                rows = [metrics_gridsynth(qc, e, compiled=tr) for e in EPS]
                for e, m in zip(EPS, rows):
                    csv.append({'node_num': n, 'sample': s, 'j': j, 'eps_rot': e,
                                'num_qubits': m['num_qubits'], 'rotations': m['rotations'],
                                'eps_circuit': m['eps_circuit'], 'depth': m['depth'],
                                't_count': m['t_count'], 't_depth': m['t_depth'],
                                'sec': time.time() - t0})
        print(f"[B] n={n:2d} done in {time.time() - t_n:6.1f}s", flush=True)


# --------------------------------------------------------------------------------------- Part C
def certification_time(N, R_of_j, eps, t_cap=200):
    """t* and sum j on the final pivot (all queries silent) with eta_j = R(j)*eps."""
    J0 = base_schedule(N, DELTA, SHOTS)
    idx = ConfidenceIndex(N, SHOTS, eta=(lambda j: R_of_j(j) * eps) if eps else None)
    sj = 0
    for t in range(1, t_cap + 1):
        j = J0[(t - 1) % len(J0)]
        sj += j
        if idx.update(j) >= 1 - DELTA:
            return t, sj, idx.gamma
    return None, sj, idx.gamma


def part_c():
    res = pd.read_csv(os.path.join(OUT, 'e1_resources.csv'))
    R = (res[res.eps_rot == EPS[0]].pivot_table(index=['node_num', 'sample'], columns='j',
                                                 values='rotations'))
    rows = []
    for (n, s), r in R.iterrows():
        R0, R1 = float(r[0]), float(r[1] - r[0])
        lin = abs(r[2] - (R0 + 2 * R1)) < 1e-9
        Rj = lambda j, R0=R0, R1=R1: R0 + j * R1
        N = math.comb(int(n), math.ceil(n / 2))
        t0, sj0, g0 = certification_time(N, Rj, 0.0)
        for e in EPS:
            t, sj, g = certification_time(N, Rj, e)
            rows.append({'node_num': n, 'sample': s, 'eps_rot': e, 'R0': R0, 'R_per_iter': R1,
                         'R_linear': lin, 'eta_j1': Rj(1) * e, 'eta_j2': Rj(2) * e,
                         't_star_ideal': t0, 'sumj_ideal': sj0, 't_star_robust': t,
                         'sumj_robust': sj, 'extra_queries': (t - t0) if t else None,
                         'certifies': t is not None})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, 'e1_robust.csv'), index=False)
    print(f"[C] {len(df)} rows; R(j) linear in j for {df.R_linear.mean():.0%} of graphs", flush=True)


# --------------------------------------------------------------------------------------- Part D
def part_d():
    """Effect of synthesis error on the confidence index itself (log domain, no underflow).

    For every graph and eps_rot, run the ideal and the robust index side by side along the
    final-pivot history (all queries silent) until the ideal index certifies, and record per step t
        log10_lam, log10_lam_rob   log10 of 1-gamma_t and 1-gamma~_t (max_M Lambda_t(M))
        rho_t = (1-gamma~_t)/(1-gamma_t)   inflation of the false-certification bound.
    Summaries:
        rho_pre    max rho_t over steps where the ideal bound is still >= delta (the steps at
                   which the stopping decision is actually being made)
        log10_cert log10(1-gamma~) at the step where the ideal index certifies (margin vs delta)
        same_t     robust index certifies at the same step as the ideal one."""
    res = pd.read_csv(os.path.join(OUT, 'e1_resources.csv'))
    R = (res[res.eps_rot == EPS[0]].pivot_table(index=['node_num', 'sample'], columns='j',
                                                 values='rotations'))
    rows, steps = [], []
    for (n, s), r in R.iterrows():
        R0, R1 = float(r[0]), float(r[1] - r[0])
        Rj = lambda j, R0=R0, R1=R1: R0 + j * R1
        N = math.comb(int(n), math.ceil(n / 2))
        J0 = base_schedule(N, DELTA, SHOTS)
        for e in EPS:
            ideal = ConfidenceIndex(N, SHOTS)
            rob = ConfidenceIndex(N, SHOTS, eta=lambda j, e=e: Rj(j) * e)
            rho_pre, t = 1.0, 0
            while t < 200:
                j = J0[t % len(J0)]
                t += 1
                ideal.update(j); rob.update(j)
                li, lr = ideal.log_lam.max() / math.log(10), rob.log_lam.max() / math.log(10)
                steps.append({'node_num': n, 'sample': s, 'eps_rot': e, 't': t, 'j': j,
                              'log10_lam': li, 'log10_lam_rob': lr, 'rho': 10 ** (lr - li)})
                if 10 ** li >= DELTA:
                    rho_pre = max(rho_pre, 10 ** (lr - li))
                if 10 ** li < DELTA:          # ideal index certifies at this step
                    break
            rows.append({'node_num': n, 'sample': s, 'eps_rot': e, 't_cert': t,
                         'eta_max': max(Rj(J0[k % len(J0)]) * e for k in range(t)),
                         'rho_pre': rho_pre, 'log10_cert_ideal': li, 'log10_cert_rob': lr,
                         'same_t': 10 ** lr < DELTA})
    pd.DataFrame(rows).to_csv(os.path.join(OUT, 'e1_index_effect.csv'), index=False)
    pd.DataFrame(steps).to_csv(os.path.join(OUT, 'e1_index_steps.csv'), index=False)
    print(f"[D] {len(rows)} rows", flush=True)


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    write_environment(OUT, {'experiment': 'E1 synthesis', 'eps_grid': EPS, 'graphs': GRAPHS})
    t0 = time.time()
    if 'B' in PARTS:
        part_b()
    if 'C' in PARTS:
        part_c()
    if 'D' in PARTS:
        part_d()
    if 'A' in PARTS:
        part_a()
    print(f"E1 finished in {time.time() - t0:.0f}s")
