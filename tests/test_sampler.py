"""Grover-law sampler == Aer statevector, state by state (E4)."""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gascert import seeds                                            # noqa: E402
from gascert.circuits import ARMS                                    # noqa: E402
from gascert.graphs import brute_force_half_weights, random_weighted_graph  # noqa: E402
from gascert.simulate import GroverLawSampler, node_marginal         # noqa: E402

CASES = [(arm, n, s) for arm in ARMS for n, s in ((4, 0), (5, 1), (6, 2), (7, 3))]


@pytest.mark.parametrize("arm,n,s", CASES)
def test_sampler_matches_statevector(arm, n, s):
    G = random_weighted_graph(n, .5, 1, 5, seeds.graph_seed(n, s))
    _, lookup = brute_force_half_weights(G, math.ceil(n / 2))
    pivots = sorted(set(lookup.values()))
    space = 'dicke' if arm == 'proposed' else 'full'
    smp = GroverLawSampler(G, space)
    worst = 0.0
    for pivot in (pivots[0], pivots[min(1, len(pivots) - 1)], pivots[len(pivots) // 2], pivots[-1] + 1):
        for j in (0, 1, 2, 3):
            exact = node_marginal(ARMS[arm](G, pivot, j, measure=False), n)
            p, _ = smp.probabilities(pivot, j)
            law = np.zeros(1 << n)
            for st, pr in zip(smp.strings, p):
                law[int(st, 2)] = pr
            worst = max(worst, np.abs(exact - law).max())
    assert worst < 1e-9, worst
