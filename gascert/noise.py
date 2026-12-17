"""Gate-level noise and the noise-aware confidence index (E7, Section VI-H).

Fidelity decomposition.  For any stochastic Pauli gate noise (depolarizing included), each gate
g applies the identity with probability >= 1 - lambda_g. The output state of the whole query is
therefore a mixture
        rho_noisy = F rho_ideal + (1 - F) sigma,   F >= prod_g (1 - lambda_g) =: F_j,
with sigma an unknown state. Measurement probabilities are linear in the state, so
        P~_hit(j, M) >= F_j * P_hit(j, M)          (for every pivot and every M).
Replacing P_hit by F_j P_hit in beta keeps beta~ >= the true silence probability, so the index
built on it (NoiseAwareIndex) bounds false certification by delta under that noise, whatever
sigma is. Depolarizing with Aer's parameter lambda keeps the identity with probability
1 - lambda (1 - 4^-k) >= 1 - lambda, so prod (1 - lambda_g) is a valid (conservative) F_j.
"""
import math

import numpy as np
from qiskit import transpile

from .config import TRANSPILE_SEED
from .index import ConfidenceIndex

NOISE_BASIS = ['cx', 'rz', 'sx', 'x']


def physical(qc):
    """Transpile to the physical basis used by the noise model (seeded)."""
    return transpile(qc, basis_gates=NOISE_BASIS, optimization_level=1,
                     seed_transpiler=TRANSPILE_SEED)


def gate_counts(tr):
    ops = tr.count_ops()
    return sum(ops.get(k, 0) for k in ('rz', 'sx', 'x')), ops.get('cx', 0)


def fidelity_lower_bound(n1, n2, lam1, lam2):
    """F_j = (1 - lam1)^n1 (1 - lam2)^n2 (log-safe)."""
    return math.exp(n1 * math.log1p(-lam1) + n2 * math.log1p(-lam2))


def noise_model(lam1, lam2):
    from qiskit_aer.noise import NoiseModel, depolarizing_error
    nm = NoiseModel()
    nm.add_all_qubit_quantum_error(depolarizing_error(lam2, 2), ['cx'])
    nm.add_all_qubit_quantum_error(depolarizing_error(lam1, 1), ['rz', 'sx', 'x'])
    return nm


def noisy_node_distribution(tr, n, lam1, lam2, trajectories, seed):
    """Average output distribution of the n node qubits under gate-level depolarizing noise,
    estimated from `trajectories` Aer noise trajectories (exact probabilities per trajectory)."""
    from qiskit_aer import AerSimulator
    c = tr.copy()
    c.save_probabilities(label='p')
    sim = AerSimulator(method='statevector', noise_model=noise_model(lam1, lam2),
                       seed_simulator=seed)
    pr = np.asarray(sim.run(c, shots=trajectories).result().data()['p'])
    marg = np.zeros(1 << n)
    np.add.at(marg, np.arange(pr.size) & ((1 << n) - 1), pr)
    return marg / marg.sum()


class NoiseAwareIndex(ConfidenceIndex):
    """Robust index with the per-shot hit probability lowered to F_j * P_hit (see module doc).
    `fid(j)` returns F_j; `eta(j)` is the synthesis term of E1 (optional)."""

    def __init__(self, N, shots, fid, M_max=None, eta=None):
        self.fid = fid
        super().__init__(N, shots, M_max=M_max, eta=eta)

    def miss_prob(self, j):
        p = self.fid(j) * np.sin((2 * j + 1) * self.theta) ** 2
        q = 1.0 - p
        if self.eta is not None:
            q = np.minimum(1.0, q + self.eta(j))
        return np.clip(q, 0.0, 1.0)
