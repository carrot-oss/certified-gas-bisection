"""Aer sampling and exact (statevector) hit probabilities."""
import numpy as np
from qiskit import transpile
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator

from .config import TRANSPILE_SEED

_BACKEND = None


def backend():
    global _BACKEND
    if _BACKEND is None:
        _BACKEND = AerSimulator()
    return _BACKEND


def sample_counts(qc, shots, seed):
    """Transpile (seeded) and sample on the default AerSimulator. [legacy protocol]"""
    be = backend()
    tqc = transpile(qc, backend=be, seed_transpiler=TRANSPILE_SEED)
    return be.run(tqc, shots=shots, seed_simulator=seed).result().get_counts()


def node_marginal(qc_no_measure, n, method='aer'):
    """Exact distribution over the n node qubits (low n bits of the index).
    method='aer' uses Aer's statevector simulator (fast, double precision); 'qi' uses
    qiskit.quantum_info.Statevector (pure Python, slow; used by the submitted code)."""
    if method == 'aer':
        qc = qc_no_measure.copy()
        qc.save_statevector()
        be = AerSimulator(method='statevector')
        tqc = transpile(qc, backend=be, seed_transpiler=TRANSPILE_SEED)
        probs = np.abs(np.asarray(be.run(tqc).result().get_statevector())) ** 2
    else:
        probs = np.abs(np.asarray(Statevector.from_instruction(qc_no_measure))) ** 2
    idx = np.arange(probs.size)
    marg = np.zeros(1 << n)
    np.add.at(marg, idx & ((1 << n) - 1), probs)
    return marg


def exact_p_hit(builder, G, pivot, j, improving, n):
    """Exact one-shot probability of landing on an improving state.
    `improving` holds Qiskit-ordered strings; int(s, 2) is the node-register index."""
    qc = builder(G, pivot, j, measure=False)
    marg = node_marginal(qc, n, method='qi')
    return float(sum(marg[int(s, 2)] for s in improving))


# =============================================================================== Grover-law sampler
class GroverLawSampler:
    """Exact noiseless output distribution of a Grover query, sampled without a statevector.

    For a start state uniform over a space S of size N (Dicke: balanced strings; full: all 2^n),
    an oracle marking A = {x in S : x feasible, W(x) < B} with |A| = M, and the matching
    diffuser, j iterations give
        P(x) = sin^2((2j+1) theta) / M        for x in A,
        P(x) = cos^2((2j+1) theta) / (N - M)  for x in S \\ A,   theta = arcsin sqrt(M/N),
    (uniform over S when M = 0). This is the exact law the circuits implement; it is validated
    state by state against Aer statevector simulation in tests/test_sampler.py.
    Counts are returned as Qiskit-ordered bitstrings, like AerSimulator.get_counts()."""

    def __init__(self, G, space='dicke'):
        import itertools
        import math
        from .graphs import calculate_cut_weight
        n = G.number_of_nodes()
        half = math.ceil(n / 2)
        self.n, self.half = n, half
        if space == 'dicke':
            strings = [''.join(b) for b in itertools.product('01', repeat=n) if b.count('1') == half]
        else:
            strings = [''.join(b) for b in itertools.product('01', repeat=n)]
        self.strings = np.array(strings)
        self.feasible = np.array([s.count('1') == half for s in strings])
        self.W = np.array([calculate_cut_weight(G, s) for s in strings])
        self.N = len(strings)

    def probabilities(self, pivot, j):
        marked = self.feasible & (self.W < pivot)
        M = int(marked.sum())
        if M == 0:
            return np.full(self.N, 1.0 / self.N), M
        th = np.arcsin(np.sqrt(M / self.N))
        p_in = np.sin((2 * j + 1) * th) ** 2
        p = np.where(marked, p_in / M, (1 - p_in) / max(1, self.N - M))
        return p / p.sum(), M

    def counts(self, pivot, j, shots, seed):
        p, _ = self.probabilities(pivot, j)
        k = np.random.default_rng(seed).multinomial(shots, p)
        nz = np.nonzero(k)[0]
        return {str(self.strings[i]): int(k[i]) for i in nz}
