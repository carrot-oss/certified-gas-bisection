"""Confidence index gamma_t (Eq. 14).

gamma_t = 1 - max_{1<=M<=N} prod_i (1 - sin^2((2 j_i + 1) theta_M))^s
"""
import math
from math import asin, comb, exp, log, sin, sqrt

import numpy as np


def p_hit(j, M, N):
    """Exact Grover measurement law (Eq. 9)."""
    return sin((2 * j + 1) * asin(sqrt(M / N))) ** 2


def confidence_for_N_legacy(N, shots):
    """gamma(js) with the exhaustive max over M = 1..N, early-abandon pruning. [legacy]"""
    def beta(j, M):
        p = sin((2 * j + 1) * asin(sqrt(M / N))) ** 2
        return 0.0 if p >= 1.0 else exp(shots * log(1.0 - p))

    def gamma(js):
        if not js:
            return 0.0
        worst = 0.0
        for M in range(1, N + 1):
            prod = 1.0
            for j in js:
                prod *= beta(j, M)
                if prod <= worst:
                    break
            if prod > worst:
                worst = prod
        return 1.0 - worst

    gamma.N = N
    gamma.beta = beta
    gamma.p_hit = lambda j, M: p_hit(j, M, N)
    return gamma


class ConfidenceIndex:
    """Incremental exact gamma_t (Eq. 14) for one pivot.

    Keeps log Lambda_t(M) = sum_i s*log(1 - P_hit(j_i, M)) for every M in 1..M_max as a
    vector, so each silent query costs O(M_max) and the history never has to be
    re-scanned (the submitted code recomputed the full product each time: O(M_max t^2)
    per pivot). `M_max` defaults to N; a full-space arm may pass the number of feasible
    states, since the oracle can never mark more than that.

    `eta(j)` (optional) inflates the per-shot miss probability, 1 - P_hit + eta_j, for the
    synthesis-robust index of E1; eta = 0 gives Eq. 14 exactly.
    """

    def __init__(self, N, shots, M_max=None, eta=None):
        self.N, self.shots = N, shots
        self.M = np.arange(1, (M_max or N) + 1, dtype=float)
        self.theta = np.arcsin(np.sqrt(self.M / N))
        self.eta = eta
        self.reset()

    def reset(self):
        self.log_lam = np.zeros_like(self.M)
        self.history = []
        self.gamma = 0.0

    def miss_prob(self, j):
        p = np.sin((2 * j + 1) * self.theta) ** 2
        q = 1.0 - p
        if self.eta is not None:
            q = np.minimum(1.0, q + self.eta(j))
        return np.clip(q, 0.0, 1.0)

    def update(self, j):
        """Record a silent query at j; return the new gamma."""
        with np.errstate(divide='ignore'):
            self.log_lam += self.shots * np.log(self.miss_prob(j))
        self.history.append(j)
        worst = float(np.exp(self.log_lam.max()))
        self.gamma = 1.0 - worst
        return self.gamma

    def argmax_M(self):
        return int(self.M[int(np.argmax(self.log_lam))])


def make_confidence_index_legacy(n, shots):
    """Main-experiment entry point: N = C(n, ceil(n/2)). [legacy]"""
    return confidence_for_N_legacy(comb(n, math.ceil(n / 2)), shots)
