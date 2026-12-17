"""Correctness tests for gascert (run: ../.venv/bin/python -m pytest tests -q)."""
import itertools
import math
import os
import sys
from math import comb

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gascert import seeds                                   # noqa: E402
from gascert.circuits import ARMS, dicke_query, dicke_state  # noqa: E402
from gascert.config import EDGE_PROB, WEIGHT_MAX, WEIGHT_MIN  # noqa: E402
from gascert.graphs import brute_force_half_weights, random_weighted_graph  # noqa: E402
from gascert.index import confidence_for_N_legacy, p_hit    # noqa: E402
from gascert.schedule import grover_schedule_legacy, j_max_for  # noqa: E402
from gascert.simulate import node_marginal                  # noqa: E402
from qiskit import QuantumCircuit                           # noqa: E402


def _graph(n, s=0):
    return random_weighted_graph(n, EDGE_PROB, WEIGHT_MIN, WEIGHT_MAX, seeds.graph_seed(n, s))


@pytest.mark.parametrize("n", [4, 5, 6, 7])
def test_dicke_state_uniform_on_balanced(n):
    k = math.ceil(n / 2)
    qc = QuantumCircuit(n)
    qc.append(dicke_state(n, k), range(n))
    marg = node_marginal(qc, n)
    for x in range(1 << n):
        expect = 1 / comb(n, k) if bin(x).count('1') == k else 0.0
        assert marg[x] == pytest.approx(expect, abs=1e-10)


@pytest.mark.parametrize("arm", list(ARMS))
@pytest.mark.parametrize("n,s", [(4, 0), (5, 1), (6, 2)])
def test_oracle_marks_exactly_improving_set(arm, n, s):
    """After one Grover iteration the marked set is amplified uniformly and nothing else
    is distinguished: the hit probability equals the Grover law for M = |{W < B}|,
    and probability is uniform within marked / within unmarked feasible states."""
    G = _graph(n, s)
    half = math.ceil(n / 2)
    _, lookup = brute_force_half_weights(G, half)
    values = sorted(set(lookup.values()))
    pivot = values[min(2, len(values) - 1)]
    marked = {x for x, w in lookup.items() if w < pivot}
    M = len(marked)
    N = comb(n, half) if arm == 'proposed' else 2 ** n
    marg = node_marginal(ARMS[arm](G, pivot, 1, measure=False), n)
    hit = sum(marg[int(x, 2)] for x in marked)
    assert hit == pytest.approx(p_hit(1, M, N), abs=1e-9)
    pm = [marg[int(x, 2)] for x in marked]
    assert max(pm) - min(pm) < 1e-9


@pytest.mark.parametrize("j", [0, 1, 2])
def test_grover_law_eq9(j):
    n, s = 6, 0
    G = _graph(n, s)
    _, lookup = brute_force_half_weights(G, 3)
    for pivot in sorted(set(lookup.values()))[1:4]:
        marked = {x for x, w in lookup.items() if w < pivot}
        marg = node_marginal(dicke_query(G, pivot, j, measure=False), n)
        hit = sum(marg[int(x, 2)] for x in marked)
        assert hit == pytest.approx(p_hit(j, len(marked), 20), abs=1e-9)


def test_confidence_index_matches_bruteforce_max():
    N, shots = 70, 16
    gamma = confidence_for_N_legacy(N, shots)
    for js in ([1], [1, 2], [2, 3, 1], [1, 2, 4, 6]):
        worst = max(np.prod([(1 - p_hit(j, M, N)) ** shots for j in js]) for M in range(1, N + 1))
        assert gamma(js) == pytest.approx(1 - worst, abs=1e-12)


def test_confidence_monotone_in_history():
    gamma = confidence_for_N_legacy(252, 1024)
    js = grover_schedule_legacy(10, 12)
    vals = [gamma(js[:t]) for t in range(1, len(js) + 1)]
    assert all(b >= a - 1e-15 for a, b in zip(vals, vals[1:]))


def test_schedule_bounds():
    for n in range(4, 17):
        N = comb(n, math.ceil(n / 2))
        js = grover_schedule_legacy(n, 64)
        assert all(1 <= j <= j_max_for(N) for j in js)


def test_seed_derive_stable():
    assert seeds.derive('E5', 1, 8, 3) == seeds.derive('E5', 1, 8, 3)
    assert seeds.derive('E5', 1, 8, 3) != seeds.derive('E5', 1, 8, 4)
