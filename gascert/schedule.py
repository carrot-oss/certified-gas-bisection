"""delta-tuned Grover schedule J (Section IV-D)."""
import functools
import math
from math import comb, log

from .config import DELTA, SHOTS


def j_max_for(N):
    """Standard Grover optimum for M = 1 (floor)."""
    return max(1, math.floor(math.pi / 4 * math.sqrt(N)))


def j_min_for_delta(N, delta=DELTA, shots=SHOTS):
    """Smallest j whose silence alone can clear delta at M = 1 (small-angle form)."""
    return max(1, math.ceil((math.sqrt(N * log(1 / delta) / shots) - 1) / 2))


BISECTION_DEPTH = 10      # denominators 2, 4, ..., 2^10 = 1024
ESCALATION_FACTOR = 1.3   # growth factor after the second entry (see base_schedule)


@functools.lru_cache(maxsize=None)
def _base_schedule(N, delta, shots, j_floor):
    jmax = j_max_for(N)
    jmin = min(j_min_for_delta(N, delta, shots), jmax)
    js, seen = [], set()

    def push(j):
        j = int(max(j_floor, min(jmax, j)))
        if j not in seen:
            seen.add(j)
            js.append(j)

    push(jmin)
    j2 = min(2 * jmin, jmax)
    push(j2)
    g = greedy_third(N, delta, shots, jmin, j2)
    if g is not None:
        push(g)
    j = j2
    while j < jmax:                                   # fallback escalation (x1.3)
        j = max(j + 1, math.floor(ESCALATION_FACTOR * j + 0.5))
        push(j)
    push(jmax)
    for d in range(1, BISECTION_DEPTH + 1):
        for m in range(1, 2**d, 2):
            push(jmax * m / 2**d)
    return tuple(js)


def greedy_third(N, delta, shots, jmin, j2):
    """Smallest j with j_min < j < 2 j_min that certifies after the silent history
    [j_min, 2 j_min] under the index (14) with the ideal likelihood, or None.
    The scan holds one value per M, so memory grows with N; the paper reports n <= 28
    (N = C(28, 14) = 4.0e7), and larger N raises ValueError.

    Depends only on (N, s, delta), never on measured outcomes, so the schedule is fixed in
    advance and Proposition 1 applies unchanged. Restricting j to (j_min, 2 j_min) keeps the
    third query no deeper than the second, so the peak iteration count stays 2 j_min."""
    import numpy as np
    from .index import ConfidenceIndex as Index
    if N > math.comb(28, 14):
        raise ValueError('greedy_third: N beyond C(28, 14), outside the range of the paper')
    if j2 - jmin < 2:
        return None
    base = Index(N, shots)
    for j in (jmin, j2):
        if base.update(j) >= 1 - delta:
            return None                               # certifies within two queries
    # Pre-filter (exact, only discards): Lambda* >= Lambda(M) for every M, so a candidate whose
    # likelihood exceeds delta at some sampled M cannot certify. Sample: M = 1..200 and the
    # integers next to every resonance of j_min and 2 j_min.
    ms = set(range(1, min(N, 200) + 1))
    for jj in (jmin, j2):
        c = 2 * jj + 1
        for k in range(1, jj + 1):
            mr = N * math.sin(k * math.pi / c) ** 2
            for m in (math.floor(mr) - 1, math.floor(mr), math.ceil(mr), math.ceil(mr) + 1):
                if 1 <= m <= N:
                    ms.add(m)
    th = np.arcsin(np.sqrt(np.array(sorted(ms), dtype=float) / N))

    def loglik(j):
        return shots * np.log(np.clip(np.cos((2 * j + 1) * th) ** 2, 1e-300, 1.0))

    hist = loglik(jmin) + loglik(j2)
    target = math.log(delta)
    for j in range(jmin + 1, j2):
        if float((hist + loglik(j)).max()) > target:
            continue                                  # some sampled M already exceeds delta
        idx = Index(N, shots)
        idx.update(jmin)
        idx.update(j2)
        if idx.update(j) >= 1 - delta:
            return j
    return None


def base_schedule(N, delta=DELTA, shots=SHOTS, j_floor=1):
    """J_0, the base period of the schedule (Eq. 21 of the paper).

    1. j_min and 2 j_min.
    2. Third entry g: the smallest j in (j_min, 2 j_min) that would certify after the
       silent history [j_min, 2 j_min] (index (14), ideal likelihood); omitted if none.
    3. Fallback escalation from 2 j_min: j <- max(j + 1, floor(1.3 j + 1/2)) up to j_max.
    4. The unchanged bisection tail.
    Every value is clamped to [j_floor, j_max] and only its first occurrence is kept.

    Why not integer multiples of j_min (doubling at every step): if (2 j_min + 1) theta_M ~ k pi,
    then (2 m j_min + 1) theta_M ~ m k pi - (m - 1) theta_M, resonant again for small theta_M,
    so such an M can stay silent for many queries."""
    return list(_base_schedule(N, delta, shots, j_floor))


def base_schedule_r1(N, delta=DELTA, shots=SHOTS, j_floor=1):
    """The doubling schedule [j_min, 2 j_min, 4 j_min, ..., j_max, bisection tail] of the first
    submission, kept for the comparisons of S1 and S2 (Section IV-D)."""
    jmax = j_max_for(N)
    jmin = min(j_min_for_delta(N, delta, shots), jmax)
    js, seen = [], set()

    def push(j):
        j = int(max(j_floor, min(jmax, j)))
        if j not in seen:
            seen.add(j)
            js.append(j)

    push(jmin)
    j = jmin
    while j < jmax:
        j = max(j + 1, j * 2)
        push(j)
    push(jmax)
    for d in range(1, BISECTION_DEPTH + 1):
        for m in range(1, 2**d, 2):
            push(jmax * m / 2**d)
    return js


def schedule_at(J0, k):
    """k-th entry (0-based) of the infinite schedule J = J_0, J_0, J_0, ... (periodic)."""
    return J0[k % len(J0)]


def grover_schedule_legacy(n, length=64, delta=DELTA, shots=SHOTS):
    """Schedule exactly as submitted: j_min, geometric escalation to j_max, bisection
    spread of [0, j_max], then cyclic padding to `length`. [legacy]"""
    N = comb(n, math.ceil(n / 2))
    jmax = j_max_for(N)
    jmin = min(j_min_for_delta(N, delta, shots), jmax)

    js, seen = [], set()

    def push(j):
        j = int(max(1, min(jmax, j)))
        if j not in seen:
            seen.add(j)
            js.append(j)

    push(jmin)
    j = jmin
    while j < jmax:
        j = max(j + 1, j * 2)
        push(j)
    push(jmax)
    denom = 2
    while len(js) < length and denom <= 1024:
        for num in range(1, denom):
            if num % 2 == 1 or denom == 2:
                push(jmax * num / denom)
        denom *= 2
    while len(js) < length:
        js.append(js[len(js) % max(1, len(seen))])
    return js[:length]
