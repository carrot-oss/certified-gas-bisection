"""E6: statistical calibration of the delta guarantee (Section VI-C, Fig. 9).

Part A  per-pivot calibration.
        Fixed suboptimal pivot, t* = first t at which t silent queries of the schedule (21) certify
        under the robust index (eta_j = R(j) eps_rot). One adversarial pivot (largest realised
        silence probability) and two natural pivots (smallest M) per (graph, s, delta). P_hit(j)
        is computed from the circuit's statevector (Aer), compared with sin^2((2j+1) theta_M), and
        the false-certification event (all t* queries silent) is drawn TRIALS times.
Part B  end-to-end calibration. The complete Algorithm 1 (pivot updates, index reset,
        schedule restart, B <= w_min exit, Q_max) is run TRIALS times per configuration, from x_0
        and from an adversarial start state, with outcomes drawn from the exact Grover law
        (simulate.GroverLawSampler, validated against Aer). Counts certified-but-wrong runs.
Part C  synthesis check. P_hit of the explicit Clifford+T circuit (every rotation replaced by
        its Ross-Selinger word) against the ideal circuit, for eps_rot in 1e-2 .. 1e-9:
        verifies |P~ - P| <= eta_j = R(j) eps_rot, the premise of the robust index.

Grid: n in {6, 8, 10, 12} (base family, 5 graphs) and the eight other E5 families at n in
{8, 10} (3 graphs each); s in {8, 16, 32}; delta in {0.5, 0.2, 0.1, 0.05, 0.01}; 20,000 trials.

Usage: python run.py A|B|C
Output: Result/e6a_perpivot.csv, e6b_endtoend.csv, e6c_synthesis.csv, hardware_<part>.json
"""
import json
import math
import os
import sys
import time
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from gascert.env import ensure_hashseed, environment             # noqa: E402
ensure_hashseed()

import numpy as np                                                # noqa: E402
import pandas as pd                                               # noqa: E402
from scipy.stats import beta as beta_dist                         # noqa: E402

from gascert import seeds                                         # noqa: E402
from gascert.algorithm import initial_incumbent                   # noqa: E402
from gascert.circuits import dicke_query                          # noqa: E402
from gascert.config import EPS_ROT                                # noqa: E402
from gascert.graphs import (E5_FAMILIES, brute_force_half_weights,  # noqa: E402
                            family_graph, total_weight)
from gascert.index import ConfidenceIndex                         # noqa: E402
from gascert.resources import _clifford_t_rz, rotation_compiled   # noqa: E402
from gascert.schedule import base_schedule                        # noqa: E402
from gascert.simulate import GroverLawSampler, node_marginal      # noqa: E402

OUT = os.path.join(HERE, 'Result')
SHOTS_LIST = [8, 16, 32]
DELTAS = [0.5, 0.2, 0.1, 0.05, 0.01]
TRIALS = 20000
WORKERS = os.cpu_count() or 1    # rows are independent and seeded per job: results do not depend on it
Q_MAX = 60
FAM_LIST = list(E5_FAMILIES)


def instances():
    out = [('base', n, s) for n in (6, 8, 10, 12) for s in range(5)]
    out += [(f, n, s) for f in FAM_LIST if f != 'base' for n in (8, 10) for s in range(3)]
    return out


def make_graph(fam, n, s):
    gseed = seeds.graph_seed(n, s) if fam == 'base' else \
        seeds.derive('E6-graph', FAM_LIST.index(fam), n, s)
    return family_graph(fam, n, gseed)[0]


_R_CACHE = {}


def rotations(G, key, j):
    """R(j): non-Clifford rz count of the Clifford+rz transpilation (pivot-independent)."""
    if (key, j) not in _R_CACHE:
        tr = rotation_compiled(dicke_query(G, total_weight(G), j, measure=False))
        _R_CACHE[(key, j)] = sum(1 for i in tr.data if i.operation.name == 'rz'
                                 and _clifford_t_rz(float(i.operation.params[0])) is None)
    return _R_CACHE[(key, j)]


def t_star(N, s, d, eta):
    """Certifying history under the robust index; also t* of the plain index."""
    js = base_schedule(N, d, s)
    rob, ex = ConfidenceIndex(N, s, eta=eta), ConfidenceIndex(N, s)
    t_rob = t_ex = None
    for t, j in enumerate(js, 1):
        if t_ex is None and ex.update(j) >= 1 - d:
            t_ex = t
        if rob.update(j) >= 1 - d:
            t_rob = t
            break
    return (js[:t_rob] if t_rob else None), t_ex, (1 - rob.gamma)


def cp(k, n, alpha=0.05):
    lo = 0.0 if k == 0 else beta_dist.ppf(alpha / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta_dist.ppf(1 - alpha / 2, k + 1, n - k)
    return float(lo), float(hi)


def lam(N, s, hist, M, eta=None):
    th = math.asin(math.sqrt(M / N))
    out = 1.0
    for j in hist:
        q = 1 - math.sin((2 * j + 1) * th) ** 2 + (eta(j) if eta else 0.0)
        out *= min(1.0, q) ** s
    return out


# ================================================================================ Part A
def part_a():
    rows = []
    t0 = time.time()
    for fam, n, gi in instances():
        G = make_graph(fam, n, gi)
        h = math.ceil(n / 2)
        N = math.comb(n, h)
        wmin, lookup = brute_force_half_weights(G, h)
        key = (fam, n, gi)
        eta = lambda j, G=G, key=key: rotations(G, key, j) * EPS_ROT   # noqa: E731
        cands = []
        for v in sorted(set(lookup.values())):
            M = sum(1 for w in lookup.values() if w < v)
            if M >= 1:
                cands.append((v, M))
        phit = {}
        for s in SHOTS_LIST:
            for d in DELTAS:
                hist, t_ex, lam_star = t_star(N, s, d, eta)
                if hist is None:
                    continue
                adv = max(cands, key=lambda vm: lam(N, s, hist, vm[1]))
                pivots = [(adv[0], adv[1], 'adversarial')]
                pivots += [(v, M, 'natural') for v, M in sorted(cands, key=lambda vm: vm[1])[:2]
                           if v != adv[0]]
                for pivot, M, regime in pivots:
                    imp = [int(x, 2) for x, w in lookup.items() if w < pivot]
                    for j in set(hist):
                        if (pivot, j) not in phit:
                            marg = node_marginal(dicke_query(G, pivot, j, measure=False), n)
                            phit[(pivot, j)] = float(marg[imp].sum())
                    ph = [phit[(pivot, j)] for j in hist]
                    th = math.asin(math.sqrt(M / N))
                    theory = [math.sin((2 * j + 1) * th) ** 2 for j in hist]
                    sil = np.array([(1 - p) ** s for p in ph])
                    rng = np.random.default_rng(seeds.derive('E7A', FAM_LIST.index(fam), n, gi,
                                                             pivot, s, int(d * 1000)))
                    k = int((rng.random((TRIALS, len(hist))) < sil).all(axis=1).sum())
                    lo, hi = cp(k, TRIALS)
                    rows.append(dict(family=fam, node_num=n, sample=gi, N=N, regime=regime,
                                     pivot=pivot, M=M, optimum=wmin, shots=s, delta=d,
                                     t_star=len(hist), t_star_plain=t_ex, history=str(hist),
                                     max_j=max(hist), lambda_star_robust=lam_star,
                                     analytic_rate=float(np.prod(sil)),
                                     max_phit_dev=max(abs(a - b) for a, b in zip(ph, theory)),
                                     false_certs=k, trials=TRIALS, observed_rate=k / TRIALS,
                                     ci_lo=lo, ci_hi=hi, tightness=float(np.prod(sil)) / d))
        print(f"A {fam:7s} n={n:2d} g={gi} rows={len(rows)} [{time.time() - t0:.0f}s]",
              flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(OUT, 'e6a_perpivot.csv'), index=False)


# ================================================================================ Part B
def _fast_alg1(law, cdf_cache, hist, s, start_B, wmin, rng):
    """Algorithm 1 with a fixed per-pivot certifying history (index reset + schedule restart
    on every improvement make the certification time after a pivot change deterministic)."""
    B, k, q, pivots = start_B, 0, 0, 1
    while q < Q_MAX:
        if B <= wmin:
            return B, 'CERTIFIED-EXACT', q, pivots
        j = hist[k]
        key = (B, j)
        if key not in cdf_cache:
            p, _ = law.probabilities(B, j)
            cdf_cache[key] = np.cumsum(p)
        idx = np.searchsorted(cdf_cache[key], rng.random(s) * cdf_cache[key][-1], side='right')
        idx = np.minimum(idx, len(law.W) - 1)
        q += 1
        w = law.W[idx].min()
        if w < B:
            B, k, pivots = int(w), 0, pivots + 1
            if B <= wmin:
                return B, 'CERTIFIED-EXACT', q, pivots
        else:
            k += 1
            if k == len(hist):
                return B, 'CERTIFIED-DELTA', q, pivots
    return B, 'UNCERTIFIED', q, pivots


def _b_job(args):
    fam, n, gi = args
    G = make_graph(fam, n, gi)
    h = math.ceil(n / 2)
    N = math.comb(n, h)
    wmin_true, lookup = brute_force_half_weights(G, h)
    law = GroverLawSampler(G, 'dicke')
    w_edge = min(d['weight'] for *_, d in G.edges(data=True))
    w_x0 = lookup[initial_incumbent(n)]
    key = (fam, n, gi)
    eta = lambda j: rotations(G, key, j) * EPS_ROT                 # noqa: E731
    vals = sorted(set(lookup.values()))
    Ms = {v: sum(1 for w in lookup.values() if w < v) for v in vals}
    rows, cdf = [], {}
    for s in SHOTS_LIST:
        for d in DELTAS:
            hist, _, lam_star = t_star(N, s, d, eta)
            if hist is None:
                continue
            adv = max((v for v in vals if Ms[v] >= 1), key=lambda v: lam(N, s, hist, Ms[v]))
            for start, B0 in (('x0', w_x0), ('adversarial', adv)):
                rng = np.random.default_rng(seeds.derive('E7B', FAM_LIST.index(fam), n, gi, s,
                                                         int(d * 1000), start == 'x0'))
                res = [_fast_alg1(law, cdf, hist, s, B0, w_edge, rng) for _ in range(TRIALS)]
                B = np.array([r[0] for r in res])
                st = np.array([r[1] for r in res])
                cert = st != 'UNCERTIFIED'
                wrong = cert & (B != wmin_true)
                k = int(wrong.sum())
                lo, hi = cp(k, TRIALS)
                rows.append(dict(family=fam, node_num=n, sample=gi, N=N, shots=s, delta=d,
                                 start=start, start_B=B0, start_M=Ms[B0], optimum=wmin_true,
                                 t_star=len(hist), lambda_star_robust=lam_star,
                                 trials=TRIALS, false_certs=k, observed_rate=k / TRIALS,
                                 ci_lo=lo, ci_hi=hi, uncertified=int((~cert).sum()),
                                 exact_certs=int((st == 'CERTIFIED-EXACT').sum()),
                                 mean_queries=float(np.mean([r[2] for r in res])),
                                 mean_pivots=float(np.mean([r[3] for r in res])),
                                 max_pivots=int(max(r[3] for r in res))))
    return rows


def part_b():
    jobs = instances()
    jobs.sort(key=lambda x: -x[1])               # big n first for load balance
    rows, t0 = [], time.time()
    with Pool(WORKERS) as pool:
        for i, r in enumerate(pool.imap_unordered(_b_job, jobs), 1):
            rows += r
            print(f"B {i}/{len(jobs)} {r[0]['family'] if r else ''} n={r[0]['node_num'] if r else ''}"
                  f" [{time.time() - t0:.0f}s]", flush=True)
            pd.DataFrame(rows).to_csv(os.path.join(OUT, 'e6b_endtoend.csv'), index=False)


# ================================================================================ Part C
def part_c():
    from gascert.synth_circuit import clifford_t_circuit
    rows, t0 = [], time.time()
    for n, gis in ((6, range(3)), (8, range(3)), (10, range(2))):
        for gi in gis:
            G = make_graph('base', n, gi)
            h = math.ceil(n / 2)
            N = math.comb(n, h)
            _, lookup = brute_force_half_weights(G, h)
            vals = sorted(set(lookup.values()))
            for pivot in (vals[1], vals[len(vals) // 2], vals[-1]):   # small, medium, large M
                imp = [int(x, 2) for x, w in lookup.items() if w < pivot]
                for j in (1, 2):
                    qc = dicke_query(G, pivot, j, measure=False)
                    p = float(node_marginal(qc, n)[imp].sum())
                    for eps in (1e-2, 1e-3, 1e-4, 1e-6, 1e-9):
                        ct, R = clifford_t_circuit(qc, eps)
                        pt = float(node_marginal(ct, n)[imp].sum())
                        rows.append(dict(node_num=n, sample=gi, N=N, pivot=pivot, M=len(imp),
                                         j=j, eps_rot=eps, R=R, gates=ct.size(), p_ideal=p,
                                         p_compiled=pt, abs_dev=abs(pt - p), eta=R * eps,
                                         within_eta=abs(pt - p) <= R * eps,
                                         dev_over_eta=abs(pt - p) / (R * eps)))
            print(f"C n={n} g={gi} rows={len(rows)} [{time.time() - t0:.0f}s]", flush=True)
            pd.DataFrame(rows).to_csv(os.path.join(OUT, 'e6c_synthesis.csv'), index=False)


# ================================================================================ Part D
def exact_false_cert(law, hist, s, wmin_true, w_edge):
    """Exact end-to-end false-certification probability f(B) of Algorithm 1 from every pivot B
    (Q_max ignored: Part B never reached it). With index reset and schedule restart, the queries
    at a pivot follow `hist` until a non-silent query; the next pivot is the minimum weight of
    the s shots, P(min >= w) = P(W >= w)^s under the exact Grover law. Recursion from the
    optimum upward:
        f(B) = prod_k S_k + sum_k prod_{i<k} S_i * sum_{w' < B} P_k(min = w') f(w'),
    with f(B) = 0 for B = optimum or B <= w_edge (both certify correctly)."""
    vals = sorted(set(law.W[law.feasible].tolist()))
    f = {}
    for B in vals:
        if B <= wmin_true or B <= w_edge:
            f[B] = 0.0
            continue
        lower = [v for v in vals if v < B]
        total, alive = 0.0, 1.0
        for j in hist:
            p, _ = law.probabilities(B, j)
            ge = np.array([p[law.W >= v].sum() for v in lower] + [p[law.W >= B].sum()])
            tail = np.minimum(ge, 1.0) ** s               # P(min >= v) for v in lower, then B
            pm = tail[:-1] - tail[1:]                     # P(min = v), v < B
            total += alive * float(np.dot(pm, [f[v] for v in lower]))
            alive *= tail[-1]                             # silent
        f[B] = total + alive
    return f


def _d_job(args):
    fam, n, gi = args
    G = make_graph(fam, n, gi)
    h = math.ceil(n / 2)
    N = math.comb(n, h)
    wmin_true, lookup = brute_force_half_weights(G, h)
    law = GroverLawSampler(G, 'dicke')
    w_edge = min(d['weight'] for *_, d in G.edges(data=True))
    w_x0 = lookup[initial_incumbent(n)]
    key = (fam, n, gi)
    eta = lambda j: rotations(G, key, j) * EPS_ROT                 # noqa: E731
    vals = sorted(set(lookup.values()))
    Ms = {v: sum(1 for w in lookup.values() if w < v) for v in vals}
    rows = []
    for s in SHOTS_LIST:
        for d in DELTAS:
            hist, _, lam_star = t_star(N, s, d, eta)
            if hist is None:
                continue
            f = exact_false_cert(law, hist, s, wmin_true, w_edge)
            adv = max((v for v in vals if Ms[v] >= 1), key=lambda v: lam(N, s, hist, Ms[v]))
            worst = max(vals, key=lambda v: f[v])
            per = {v: (lam(N, s, hist, Ms[v]) if v > wmin_true and v > w_edge else 0.0)
                   for v in vals}
            rows.append(dict(family=fam, node_num=n, sample=gi, N=N, shots=s, delta=d,
                             t_star=len(hist), lambda_star_robust=lam_star,
                             exact_x0=f[w_x0], exact_adv=f[adv], exact_worst=f[worst],
                             worst_B=worst, worst_M=Ms[worst], perpivot_worst=per[worst],
                             perpivot_max=max(per.values()), pivots=len(vals)))
    return rows


def part_d():
    rows, t0 = [], time.time()
    with Pool(WORKERS) as pool:
        for i, r in enumerate(pool.imap_unordered(_d_job, instances()), 1):
            rows += r
            print(f"D {i} [{time.time() - t0:.0f}s]", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, 'e6d_exact.csv'), index=False)


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    part = sys.argv[1]
    with open(os.path.join(OUT, f'hardware_{part}.json'), 'w') as f:
        json.dump({**environment(), 'argv': sys.argv, 'experiment': f'E6{part}',
                   'trials': TRIALS, 'shots': SHOTS_LIST, 'deltas': DELTAS, 'eps_rot': EPS_ROT,
                   'q_max': Q_MAX}, f, indent=2)
    {'A': part_a, 'B': part_b, 'C': part_c, 'D': part_d}[part]()
    print(f"E6{part} finished", flush=True)
