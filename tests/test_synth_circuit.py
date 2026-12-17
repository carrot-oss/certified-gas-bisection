import math

import numpy as np
import pytest
from qiskit.circuit.library import RZGate
from qiskit.quantum_info import Operator

from gascert.synth_circuit import phase_distance, word_circuit
from gascert.resources import gridsynth_word


@pytest.mark.parametrize('theta', [0.3, -1.1, 2.7, 0.0123])
@pytest.mark.parametrize('eps', [1e-2, 1e-4, 1e-9])
def test_word_approximates_rz(theta, eps):
    U = Operator(word_circuit(gridsynth_word(theta, eps))).data
    assert phase_distance(U, RZGate(theta).to_matrix()) <= eps * 1.000001
