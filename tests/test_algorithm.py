"""Tests for the Algorithm 1 controller, the schedule and the incremental index."""
import math
import os
import sys
from math import comb

import networkx as nx
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gascert import seeds                                             # noqa: E402
from gascert.algorithm import (CERTIFIED_DELTA, CERTIFIED_EXACT,      # noqa: E402
                               UNCERTIFIED, initial_incumbent, run_certified)
from gascert.config import EDGE_PROB, WEIGHT_MAX, WEIGHT_MIN          # noqa: E402
from gascert.graphs import (brute_force_half_weights, calculate_cut_weight,  # noqa: E402
                            characteristic_graph, random_weighted_graph)
from gascert.index import ConfidenceIndex, confidence_for_N_legacy   # noqa: E402
from gascert.schedule import (base_schedule, base_schedule_r1,  # noqa: E402
                               grover_schedule_legacy, j_max_for)


def _graph(n, s=0):
    return random_weighted_graph(n, EDGE_PROB, WEIGHT_MIN, WEIGHT_MAX, seeds.graph_seed(n, s))


@pytest.mark.parametrize("n", range(4, 17))
def test_periodic_schedule_equals_submitted(n):
    """base_schedule_r1 (the doubling schedule) equals the legacy implementation."""
    N = comb(n, math.ceil(n / 2))
    J0 = base_schedule_r1(N)
    assert [J0[k % len(J0)] for k in range(68)] == grover_schedule_legacy(n, 68)


@pytest.mark.parametrize("n", range(4, 29))
@pytest.mark.parametrize("shots", [8, 16, 32, 1024])
def test_schedule_keeps_first_two_entries(n, shots):
    """Eq. (21) differs from the doubling schedule only from the third entry on."""
    N = comb(n, math.ceil(n / 2))
    assert base_schedule(N, shots=shots)[:2] == base_schedule_r1(N, shots=shots)[:2]


@pytest.mark.parametrize("n", range(4, 29))
def test_schedule_well_formed(n):
    N = comb(n, math.ceil(n / 2))
    J0, jmax = base_schedule(N), j_max_for(N)
    assert len(J0) == len(set(J0))                       # deduplicated
    assert all(1 <= j <= jmax for j in J0) and jmax in J0
    assert set(base_schedule_r1(N)) <= set(J0) | set(range(1, jmax + 1))


@pytest.mark.parametrize("N,shots", [(20, 8), (70, 1024), (252, 16), (924, 1024)])
def test_incremental_index_equals_legacy(N, shots):
    legacy = confidence_for_N_legacy(N, shots)
    idx = ConfidenceIndex(N, shots)
    hist = []
    for j in [1, 2, 4, 3, 1, 5, 2]:
        hist.append(j)
        g = idx.update(j)
        assert g == pytest.approx(legacy(hist), abs=1e-12)


def test_index_reset_forgets_history():
    idx = ConfidenceIndex(70, 1024)
    idx.update(1); idx.update(2)
    idx.reset()
    assert idx.gamma == 0.0 and idx.history == []
    assert idx.update(1) == pytest.approx(confidence_for_N_legacy(70, 1024)([1]), abs=1e-12)


def test_initial_incumbent_is_feasible():
    for n in range(2, 12):
        x0 = initial_incumbent(n)
        assert len(x0) == n and x0.count('1') == math.ceil(n / 2)


def test_path_graph_certifies_exact_without_queries():
    # x0 = first half of a path cuts exactly one unit edge = w_min
    G = characteristic_graph('P', 8)
    r = run_certified(G, sim_seed=lambda q: q)
    assert r['status'] == CERTIFIED_EXACT and r['queries'] == 0 and r['best_weight'] == 1


def test_disconnected_graph_rejected():
    G = nx.Graph()
    G.add_edge(0, 1, weight=1); G.add_edge(2, 3, weight=1)
    with pytest.raises(ValueError):
        run_certified(G, sim_seed=lambda q: q)


def test_budget_exhaustion_returns_uncertified_with_valid_incumbent():
    n, s = 8, 3
    G = _graph(n, s)
    r = run_certified(G, q_max=1, sim_seed=lambda q: seeds.sim_seed(n, s, q))
    assert r['queries'] == 1
    if r['status'] == UNCERTIFIED:
        assert r['x_best'].count('1') == 4
        assert calculate_cut_weight(G, r['x_best']) == r['best_weight']


@pytest.mark.parametrize("n,s", [(5, 0), (6, 1), (7, 2), (8, 0)])
def test_certified_runs_are_correct(n, s):
    G = _graph(n, s)
    truth, _ = brute_force_half_weights(G, math.ceil(n / 2))
    r = run_certified(G, sim_seed=lambda q: seeds.sim_seed(n, s, q))
    assert r['status'] in (CERTIFIED_DELTA, CERTIFIED_EXACT)
    assert r['best_weight'] == truth
    assert calculate_cut_weight(G, r['x_best']) == truth


def test_sampling_only_schedule_runs():
    n, s = 6, 0
    G = _graph(n, s)
    r = run_certified(G, j_floor=0, schedule=[0], sim_seed=lambda q: seeds.sim_seed(n, s, q))
    assert all(t['j'] == 0 for t in r['trace'])
    assert r['certified']


@pytest.mark.parametrize("n", range(14, 25))
def test_greedy_third_certifies_without_raising_the_peak(n):
    """At s = 1024: if [j_min, 2 j_min] does not certify, the greedy third entry lies in
    (j_min, 2 j_min) and certifies, so the peak iteration count stays 2 j_min."""
    N = comb(n, math.ceil(n / 2))
    J0 = base_schedule(N)
    idx = ConfidenceIndex(N, 1024)
    g = [idx.update(j) for j in J0[:3]]
    if g[1] < 0.99:                                     # two queries do not suffice
        assert J0[0] < J0[2] < J0[1]
        assert g[2] >= 0.99
