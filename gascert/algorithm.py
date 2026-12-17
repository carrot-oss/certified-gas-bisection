"""Controllers.

run_certified_legacy  Algorithm 1 exactly as submitted (B0 = sum of weights, cyclic schedule,
                      hard stop at max_queries). Regression gate only.
run_bbht_legacy       BBHT controller exactly as submitted.
run_certified         Algorithm 1 of the paper (feasible incumbent, explicit budget and
                      output, periodic schedule J_0, incremental index, arm-agnostic).
"""
import math
import random
import time
from math import comb

import networkx as nx
import numpy as np

from . import seeds
from .circuits import dicke_query
from .config import BBHT_LAMBDA, DELTA, MAX_QUERIES_LEGACY, SHOTS
from .graphs import brute_force_half_weights, calculate_cut_weight, is_exact_half
from .index import ConfidenceIndex, make_confidence_index_legacy
from .resources import MetricCache
from .schedule import base_schedule, grover_schedule_legacy, schedule_at
from .simulate import sample_counts


def _best_improvement(counts, G, half, pivot):
    improved = None
    for state in counts:
        if not is_exact_half(state, half):
            continue
        w = calculate_cut_weight(G, state)
        if w < pivot and (improved is None or w < improved[1]):
            improved = (state, w)
    return improved


def run_certified_legacy(G, n, sample, delta=DELTA, shots=SHOTS, max_queries=MAX_QUERIES_LEGACY,
                         metrics=None, sim_seed=None):
    """Submitted Algorithm 1. `metrics(G, pivot, j)` -> dict or None to skip."""
    t0 = time.time()
    sim_seed = sim_seed or (lambda q: seeds.sim_seed(n, sample, q))
    half = math.ceil(n / 2)
    confidence = make_confidence_index_legacy(n, shots)

    weights = [d.get("weight", 1) for _, _, d in G.edges(data=True)]
    pivot = int(sum(weights))
    min_edge = min(weights)

    best_state, best_weight = None, None
    js_at_pivot, trace = [], []
    schedule, sched_pos = grover_schedule_legacy(n, max_queries + 8, delta, shots), 0
    certified, gamma = False, 0.0

    while len(trace) < max_queries:
        j = schedule[sched_pos % len(schedule)]
        sched_pos += 1
        qidx = len(trace)
        qc = dicke_query(G, pivot, j)
        counts = sample_counts(qc, shots, sim_seed(qidx))
        m = metrics(G, pivot, j) if metrics else {
            'num_qubits': qc.num_qubits, 'depth': 0, 't_count': 0, 't_depth': 0}
        trace.append({'query': qidx + 1, 'pivot': pivot, 'j': j, **m})

        improved = _best_improvement(counts, G, half, pivot)
        if improved is not None:
            best_state, best_weight = improved
            pivot = best_weight
            js_at_pivot = []
            sched_pos = 0
            gamma = 0.0
            if pivot <= min_edge:
                certified = True
                break
        else:
            js_at_pivot.append(j)
            gamma = confidence(js_at_pivot)
            if gamma >= 1 - delta:
                certified = True
                break

    depths = [r['depth'] for r in trace]
    tcounts = [r['t_count'] for r in trace]
    tdepths = [r['t_depth'] for r in trace]
    return {
        'best_state': best_state,
        'best_weight': best_weight if best_weight is not None else pivot,
        'certified': certified, 'gamma': gamma, 'delta': delta,
        'queries': len(trace),
        'grover_iterations': sum(r['j'] for r in trace),
        'max_j': max((r['j'] for r in trace), default=0),
        'qubits': trace[0]['num_qubits'] if trace else 0,
        'peak_depth': max(depths) if depths else 0,
        'peak_t_count': max(tcounts) if tcounts else 0,
        'peak_t_depth': max(tdepths) if tdepths else 0,
        'total_depth': sum(depths), 'total_t_count': sum(tcounts),
        'total_t_depth': sum(tdepths), 'shot_t_count': sum(tcounts) * shots,
        'mean_depth': float(np.mean(depths)) if depths else 0.0,
        'time': time.time() - t0, 'trace': trace,
    }


def run_bbht_legacy(G, n, sample, lam=BBHT_LAMBDA, shots=SHOTS, max_queries=400, metrics=None):
    """Submitted BBHT controller (gives up once m > sqrt(N))."""
    t0 = time.time()
    half = math.ceil(n / 2)
    N = comb(n, half)
    sqrtN = math.sqrt(N)
    rng = random.Random(seeds.bbht_seed(n, sample))

    w_true, _ = brute_force_half_weights(G, half)
    pivot = int(sum(d['weight'] for _, _, d in G.edges(data=True)))
    queries = total_j = max_j = 0
    m = 1.0
    gave_up = False
    while True:
        if m > sqrtN:
            gave_up = True
            break
        if queries >= max_queries:
            break
        j = rng.randint(0, max(0, math.ceil(m) - 1))
        counts = sample_counts(dicke_query(G, pivot, j), shots, seeds.sim_seed(n, sample, queries))
        queries += 1
        total_j += j
        max_j = max(max_j, j)
        improved = _best_improvement(counts, G, half, pivot)
        if improved is not None:
            pivot = improved[1]
            m = 1.0
        else:
            m *= lam
    peak = metrics(G, pivot, max_j) if metrics else {
        'num_qubits': 0, 'depth': 0, 't_count': 0, 't_depth': 0}
    return {'target_min': w_true, 'found_weight': pivot, 'correct': bool(pivot == w_true),
            'gave_up': gave_up, 'queries': queries, 'grover_iterations': total_j,
            'max_j': max_j, 'num_qubits': peak['num_qubits'], 'peak_depth': peak['depth'],
            'peak_t_count': peak['t_count'], 'peak_t_depth': peak['t_depth'],
            'time_sec': time.time() - t0}


def legacy_metric_cache():
    return MetricCache(dicke_query)


# =============================================================================== Algorithm 1
CERTIFIED_EXACT = 'CERTIFIED-EXACT'
CERTIFIED_DELTA = 'CERTIFIED-DELTA'
UNCERTIFIED = 'UNCERTIFIED'


def initial_incumbent(n):
    """x_0: nodes 0..ceil(n/2)-1 on side 1 (Qiskit string, node 0 rightmost)."""
    half = math.ceil(n / 2)
    return '0' * (n - half) + '1' * half


def run_certified(G, *, delta=DELTA, shots=SHOTS, q_max=60, builder=dicke_query,
                  N=None, M_max=None, j_floor=1, schedule=None, index_factory=None,
                  sim_seed, metrics=None, x0=None, sampler=None):
    """Algorithm 1 of the paper.

    Require  G connected, n >= 2, 0 < delta < 1, shots >= 1, query budget q_max >= 1.
    Ensure   (x_best, B, status, gamma) with status in
             {CERTIFIED-EXACT, CERTIFIED-DELTA, UNCERTIFIED}.

     1  x_best <- x_0 (first ceil(n/2) vertices); B <- W(x_0); w_min <- min_e w(e)
     2  if B <= w_min: return x_best, B, CERTIFIED-EXACT          (no query needed)
     3  J_0 <- base schedule (geometric escalation + bisection tail); k <- 0; reset index
     4  for q = 1..q_max:
     5      j <- J_0[k mod |J_0|]; k <- k + 1
     6      run the query circuit at (B, j) for `shots` shots
     7      C <- feasible outcomes with W(x) < B
     8      if C nonempty: x_best <- argmin_C W; B <- W(x_best); k <- 0; reset index
     9          if B <= w_min: return x_best, B, CERTIFIED-EXACT
    10      else: gamma <- index.update(j)
    11          if gamma >= 1 - delta: return x_best, B, CERTIFIED-DELTA
    12  return x_best, B, UNCERTIFIED                              (budget exhausted)

    Parameters
    ----------
    builder        query-circuit builder (G, pivot, j) -> QuantumCircuit (arm)
    N              size of the space the arm searches (default C(n, ceil(n/2)))
    M_max          largest possible marked count (default N)
    j_floor        1 for amplified arms; 0 together with schedule=[0] for sampling-only
    schedule       explicit J_0 (default base_schedule(N, delta, shots, j_floor))
    index_factory  callable(N, shots, M_max) -> ConfidenceIndex-like (default exact index)
    sim_seed       callable(q) -> Aer seed of query q (0-based)
    metrics        callable(G, pivot, j) -> resource dict, or None
    sampler        optional callable(pivot, j, shots, seed) -> counts (exact Grover-law
                   sampling, simulate.GroverLawSampler); default: Aer statevector of the circuit
    """
    if not nx.is_connected(G):
        raise ValueError("Algorithm 1 requires a connected graph (B <= w_min exit)")
    n = G.number_of_nodes()
    if n < 2:
        raise ValueError("n >= 2 required")
    t0 = time.time()
    half = math.ceil(n / 2)
    N = N or comb(n, half)
    J0 = schedule or base_schedule(N, delta, shots, j_floor)
    index = (index_factory or ConfidenceIndex)(N, shots, M_max)

    w_min = min(d.get('weight', 1) for _, _, d in G.edges(data=True))
    x_best = x0 or initial_incumbent(n)
    B = calculate_cut_weight(G, x_best)
    trace, k, status = [], 0, UNCERTIFIED

    if B <= w_min:
        status = CERTIFIED_EXACT
    else:
        for q in range(q_max):
            j = schedule_at(J0, k)
            k += 1
            if sampler is None:
                qc = builder(G, B, j)
                counts = sample_counts(qc, shots, sim_seed(q))
                m = metrics(G, B, j) if metrics else {'num_qubits': qc.num_qubits}
            else:
                counts = sampler(B, j, shots, sim_seed(q))
                m = metrics(G, B, j) if metrics else {}
            rec = {'query': q + 1, 'pivot': B, 'j': j, **m,
                   'feasible_shots': sum(c for s, c in counts.items() if is_exact_half(s, half)),
                   'distinct_outcomes': len(counts)}
            improved = _best_improvement(counts, G, half, B)
            if improved is not None:
                x_best, B = improved
                k = 0
                index.reset()
                rec.update(outcome='improved', pivot_after=B, gamma=0.0)
                trace.append(rec)
                if B <= w_min:
                    status = CERTIFIED_EXACT
                    break
            else:
                g = index.update(j)
                rec.update(outcome='silent', pivot_after=B, gamma=g,
                           argmax_M=index.argmax_M())
                if hasattr(index, 'log_lam'):                 # log10 of Lambda*_t, Eq. (14)
                    rec['log10_lambda'] = float(index.log_lam.max()) / math.log(10)
                trace.append(rec)
                if g >= 1 - delta:
                    status = CERTIFIED_DELTA
                    break

    return {'x_best': x_best, 'best_weight': B, 'status': status,
            'certified': status != UNCERTIFIED, 'gamma': index.gamma,
            'x0': x0 or initial_incumbent(n), 'w_x0': calculate_cut_weight(G, x0 or initial_incumbent(n)),
            'queries': len(trace), 'trace': trace, 'time': time.time() - t0, 'N': N,
            'schedule': J0}


def summarize(r, shots=SHOTS):
    """Aggregate per-run resources from a run_certified trace."""
    tr = r['trace']
    out = {'queries': len(tr),
           'grover_iterations': sum(t['j'] for t in tr),
           'oracle_calls': shots * sum(t['j'] for t in tr),
           'max_j': max((t['j'] for t in tr), default=0),
           'pivots': 1 + sum(t['outcome'] == 'improved' for t in tr),
           'infeasible_frac': (1 - sum(t['feasible_shots'] for t in tr) / (shots * len(tr))) if tr else 0.0}
    for key in ('depth', 't_count', 't_depth'):
        vals = [t[key] for t in tr if key in t]
        if vals:
            out[f'peak_{key}'] = max(vals)
            out[f'total_{key}'] = sum(vals)
    if tr and 'num_qubits' in tr[0]:
        out['num_qubits'] = tr[0]['num_qubits']
    return out


def run_bbht(G, *, shots=SHOTS, lam=BBHT_LAMBDA, builder=dicke_query, N=None, q_max=400,
             sim_seed, metrics=None, x0=None, sampler=None, seed=0):
    """BBHT controller: same feasible start x_0 as Algorithm 1, j drawn uniformly from
    [0, ceil(m) - 1], m *= lam after a silent query, m = 1 after an improvement, gives up when
    m > sqrt(N). It has no certificate: 'gave_up' is the only stopping signal."""
    t0 = time.time()
    n = G.number_of_nodes()
    half = math.ceil(n / 2)
    N = N or comb(n, half)
    rng = random.Random(seed)
    x_best = x0 or initial_incumbent(n)
    B = calculate_cut_weight(G, x_best)
    m, trace, gave_up = 1.0, [], False
    while len(trace) < q_max:
        if m > math.sqrt(N):
            gave_up = True
            break
        j = rng.randint(0, max(0, math.ceil(m) - 1))
        q = len(trace)
        if sampler is None:
            qc = builder(G, B, j)
            counts = sample_counts(qc, shots, sim_seed(q))
        else:
            counts = sampler(B, j, shots, sim_seed(q))
        mm = metrics(G, B, j) if metrics else {}
        rec = {'query': q + 1, 'pivot': B, 'j': j, **mm,
               'feasible_shots': sum(c for s, c in counts.items() if is_exact_half(s, half))}
        improved = _best_improvement(counts, G, half, B)
        if improved is not None:
            x_best, B = improved
            m = 1.0
            rec['outcome'] = 'improved'
        else:
            m *= lam
            rec['outcome'] = 'silent'
        trace.append(rec)
    return {'x_best': x_best, 'best_weight': B, 'gave_up': gave_up, 'trace': trace,
            'queries': len(trace), 'time': time.time() - t0, 'N': N}
