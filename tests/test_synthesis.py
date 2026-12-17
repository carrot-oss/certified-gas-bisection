"""Ross-Selinger synthesis checks (E1)."""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from qiskit import QuantumCircuit                                     # noqa: E402
from qiskit.quantum_info import Operator                              # noqa: E402

from gascert import seeds                                             # noqa: E402
from gascert.circuits import dicke_query, fullspace_query_qubit_opt   # noqa: E402
from gascert.graphs import random_weighted_graph                      # noqa: E402
from gascert.resources import (_clifford_t_rz, gridsynth_word,        # noqa: E402
                               metrics_gridsynth, rotation_compiled, t_metrics_from)


def phase_dist(U, V):
    """min_phi || U - e^{i phi} V ||_op for unitaries (exact formula via eigen-phases)."""
    a = np.angle(np.linalg.eigvals(U.conj().T @ V))
    spread = np.max(a) - np.min(a)
    # smallest arc containing all eigen-phases
    s = np.sort(np.mod(a, 2 * np.pi))
    gaps = np.diff(np.concatenate([s, [s[0] + 2 * np.pi]]))
    arc = 2 * np.pi - gaps.max()
    return 2 * np.sin(arc / 4)


def word_circuit(word):
    """Gate word -> 1-qubit circuit. Words are operator products, leftmost applied last."""
    qc = QuantumCircuit(1)
    for ch in reversed(word):
        if ch == 'H': qc.h(0)
        elif ch == 'S': qc.s(0)
        elif ch == 'T': qc.t(0)
        elif ch == 'X': qc.x(0)
        elif ch == 'W': qc.global_phase += math.pi / 4
    return qc


def rz(theta):
    return np.diag([np.exp(-1j * theta / 2), np.exp(1j * theta / 2)])


@pytest.mark.parametrize("theta", [0.3926990817, 2.7488935719, 0.123456789, -1.234])
@pytest.mark.parametrize("eps", [1e-3, 1e-6, 1e-9])
def test_word_approximates_rz_within_eps(theta, eps):
    U = Operator(word_circuit(gridsynth_word(theta, eps))).data
    assert phase_dist(rz(theta), U) <= eps


@pytest.mark.parametrize("k", range(8))
def test_clifford_angles_exact(k):
    tc, length = _clifford_t_rz(k * math.pi / 4)
    qc = QuantumCircuit(1)
    for _ in range(k):
        qc.t(0)
    assert Operator(qc).data.shape == (2, 2)
    assert tc == (k % 2)


def substitute(tr, eps):
    """Build the real Clifford+T circuit by replacing each non-Clifford rz by its word."""
    out = QuantumCircuit(*tr.qregs, *tr.cregs)
    for inst in tr.data:
        op = inst.operation
        if op.name == 'rz':
            th = float(op.params[0])
            ex = _clifford_t_rz(th)
            k = int(round(th / (math.pi / 4))) % 8 if ex else None
            if ex is not None:
                # exact: Rz(k pi/4) ~ T^k  -> T (odd) + S^(k//2) ... use the canonical short form
                sub = QuantumCircuit(1)
                seq = {0: '', 1: 't', 2: 's', 3: 'st', 4: 'z', 5: 'zt', 6: 'sdg', 7: 'tdg'}[k]
                for g in seq:
                    pass
                for name in {0: [], 1: ['t'], 2: ['s'], 3: ['s', 't'], 4: ['z'], 5: ['z', 't'],
                             6: ['sdg'], 7: ['tdg']}[k]:
                    getattr(sub, name)(0)
            else:
                sub = word_circuit(gridsynth_word(th, eps))
            out.compose(sub, qubits=inst.qubits, inplace=True)
        else:
            out.append(op, inst.qubits, inst.clbits)
    return out


@pytest.mark.parametrize("builder,n,j", [(dicke_query, 4, 1), (dicke_query, 5, 1),
                                         (dicke_query, 6, 2), (fullspace_query_qubit_opt, 4, 1)])
def test_fast_metrics_equal_qiskit_on_substituted_circuit(builder, n, j):
    G = random_weighted_graph(n, .5, 1, 5, seeds.graph_seed(n, 0))
    W = int(sum(d['weight'] for *_, d in G.edges(data=True)))
    qc = builder(G, W, j)
    tr = rotation_compiled(qc)
    eps = 1e-4
    fast = metrics_gridsynth(qc, eps, compiled=tr)
    real = t_metrics_from(qc, substitute(tr, eps))
    assert (fast['depth'], fast['t_count'], fast['t_depth']) == \
           (real['depth'], real['t_count'], real['t_depth'])


@pytest.mark.parametrize("eps", [1e-3, 1e-5])
def test_circuit_error_within_R_eps(eps):
    n = 4
    G = random_weighted_graph(n, .5, 1, 5, seeds.graph_seed(n, 0))
    W = int(sum(d['weight'] for *_, d in G.edges(data=True)))
    qc = dicke_query(G, W, 1, measure=False)
    tr = rotation_compiled(qc)
    m = metrics_gridsynth(qc, eps, compiled=tr)
    U = Operator(tr).data
    V = Operator(substitute(tr, eps)).data
    assert phase_dist(U, V) <= m['rotations'] * eps
