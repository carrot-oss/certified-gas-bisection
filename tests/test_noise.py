import math

import numpy as np

from gascert.index import ConfidenceIndex
from gascert.noise import NoiseAwareIndex, fidelity_lower_bound


def test_fidelity_one_equals_plain_index():
    a, b = ConfidenceIndex(70, 64), NoiseAwareIndex(70, 64, lambda j: 1.0)
    for j in (1, 2, 4, 1):
        assert abs(a.update(j) - b.update(j)) < 1e-15


def test_lower_fidelity_is_more_conservative():
    a, b = ConfidenceIndex(252, 32), NoiseAwareIndex(252, 32, lambda j: 0.7 ** (j + 1))
    for j in (1, 2, 4, 8, 3):
        assert b.update(j) <= a.update(j) + 1e-15


def test_fidelity_bound():
    assert abs(fidelity_lower_bound(10, 5, 1e-3, 1e-2) - (1 - 1e-3) ** 10 * (1 - 1e-2) ** 5) < 1e-15
    assert fidelity_lower_bound(0, 0, 0.1, 0.1) == 1.0
