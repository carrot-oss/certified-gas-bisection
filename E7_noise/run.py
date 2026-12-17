"""E7: depolarizing noise (Section VI-H, Proposition 3, Fig. 14).

Part A  analytic (rigorous). For gate-level depolarizing noise with rates lam1 (1-qubit) and
        lam2 (CX), the query at j succeeds without any error with probability
        F_j >= (1-lam1)^{n1(j)} (1-lam2)^{n2(j)}  (gascert.noise), so P~_hit >= F_j P_hit.
        For n = 4..16 (Table 6 graph s = 0; physical gate counts n1, n2 on the transpiled
        circuit, linear in j for j >= 1, checked at j = 3) and lam2 in 1e-7..1e-3 (lam1 =
        lam2/10), s = 1024, delta = 1 %:
          * noise-aware stopping time t*(lam) and sum j (NoiseAwareIndex; None = cannot certify
            within Q_max = 60 silent queries);
          * worst-case false-certification risk of the noise-UNaware rule (the noiseless t*
            history evaluated with F_j P_hit), and the same under the global-depolarizing
            model P~ = F P + (1-F) M/2^n.
Part B  gate-level Aer simulation (depolarizing on every cx / rz / sx / x), n = 6 (3 graphs) and
        n = 8 (1 graph), lam2 in {1e-5, 1e-4}, 300 noise trajectories per circuit:
          * P~_hit vs P_hit vs F_j P_hit vs global model, and the unbalanced (out-of-subspace)
            output mass, for every pivot and j used;
          * end-to-end Algorithm 1 (E6 fast simulator on the noisy output distributions), noise-
            unaware vs noise-aware index, s in {8, 32, 1024}, delta in {0.1, 0.01}, adversarial
            and x_0 starts, 20,000 trials (2,000 at s = 1024): false certifications, uncertified
            runs, queries.

Usage: python run.py A | B
Output: Result/e7a_analytic.csv, e7b_phit.csv, e7b_endtoend.csv, fig_e7a_*.png
"""
import json
import math
import os
import sys
import time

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
from gascert.config import EDGE_PROB, WEIGHT_MAX, WEIGHT_MIN      # noqa: E402
from gascert.graphs import (brute_force_half_weights, random_weighted_graph,  # noqa: E402
                            total_weight)
from gascert.index import ConfidenceIndex                         # noqa: E402
from gascert.noise import (NoiseAwareIndex, fidelity_lower_bound,  # noqa: E402
                           gate_counts, noisy_node_distribution, physical)
from gascert.schedule import base_schedule                        # noqa: E402
from gascert.simulate import node_marginal                        # noqa: E402

OUT = os.path.join(HERE, 'Result')
Q_MAX = 60
LAM2_GRID = [10 ** (-7 + k / 4) for k in range(17)]               # 1e-7 .. 1e-3


def graph(n, s):
    return random_weighted_graph(n, EDGE_PROB, WEIGHT_MIN, WEIGHT_MAX, seeds.graph_seed(n, s))


def certify(index, N, s, d, js):
    """Feed silent queries along the cyclic schedule; return (t*, history) or (None, hist)."""
    hist = []
    for t in range(Q_MAX):
        j = js[t % len(js)]
        hist.append(j)
        if index.update(j) >= 1 - d:
            return t + 1, hist
    return None, hist


def worst_risk(N, s, hist, fid, mixed_hits=False, n=None):
    M = np.arange(1, N + 1, dtype=float)
    th = np.arcsin(np.sqrt(M / N))
    log = np.zeros_like(M)
    for j in hist:
        P = np.sin((2 * j + 1) * th) ** 2
        Pn = fid(j) * P + ((1 - fid(j)) * M / 2 ** n if mixed_hits else 0.0)
        with np.errstate(divide='ignore'):
            log += s * np.log(np.clip(1 - Pn, 0, 1))
    return float(np.exp(log.max()))


# ================================================================================ Part A
def part_a():
    rows, t0 = [], time.time()
    s, d = 1024, 0.01
    for n in range(4, 17):
        G = graph(n, 0)
        h = math.ceil(n / 2)
        N = math.comb(n, h)
        c = {j: gate_counts(physical(dicke_query(G, total_weight(G), j, measure=False)))
             for j in (1, 2, 3)}
        d1 = (c[2][0] - c[1][0], c[2][1] - c[1][1])
        model = lambda j: (c[1][0] + (j - 1) * d1[0], c[1][1] + (j - 1) * d1[1])   # noqa: E731
        lin_ok = model(3) == c[3]
        js = base_schedule(N, d, s)
        t0_ideal, hist0 = certify(ConfidenceIndex(N, s), N, s, d, js)
        for lam2 in [0.0] + LAM2_GRID:
            lam1 = lam2 / 10
            fid = (lambda j, l1=lam1, l2=lam2: fidelity_lower_bound(*model(j), l1, l2))
            ta, hista = certify(NoiseAwareIndex(N, s, fid), N, s, d, js)
            rows.append(dict(node_num=n, N=N, lam2=lam2, lam1=lam1, n1_j1=model(1)[0],
                             n2_j1=model(1)[1], dn2_per_j=d1[1], linear_model_exact=lin_ok,
                             F_j1=fid(1), F_jmax_hist0=min(fid(j) for j in hist0),
                             t_ideal=t0_ideal, sumj_ideal=sum(hist0),
                             t_aware=ta, sumj_aware=sum(hista) if ta else None,
                             unaware_risk_ub=worst_risk(N, s, hist0, fid),
                             unaware_risk_global=worst_risk(N, s, hist0, fid, True, n)))
        print(f"A n={n} [{time.time() - t0:.0f}s] linear={lin_ok}", flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(OUT, 'e7a_analytic.csv'), index=False)
    figures_a(pd.DataFrame(rows))


def thresholds(df):
    """Per n: largest grid lam2 below which the aware rule always certifies, and the smallest
    grid lam2 at which the unaware rule's worst-case risk exceeds delta (quarter-decade grid)."""
    out = []
    for n, g in df[df.lam2 > 0].sort_values('lam2').groupby('node_num'):
        ok = g.t_aware.notna().values
        k = len(ok) if ok.all() else int(np.argmin(ok))
        lam_aware = g.lam2.values[k - 1] if k > 0 else None
        bad = g[g.unaware_risk_ub > 0.01]
        out.append(dict(node_num=n, n2_j1=int(g.n2_j1.iloc[0]),
                        lam2_aware_max=lam_aware,
                        F_j1_at_aware_max=g.F_j1.values[k - 1] if k > 0 else None,
                        lam2_unaware_unsafe=bad.lam2.min() if len(bad) else None))
    return pd.DataFrame(out)


def figures_a(df):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ramp = ['#9ec5f4', '#6da7ec', '#3987e5', '#2a78d6', '#1c5cab', '#104281', '#0d366b']
    ns = [4, 6, 8, 10, 12, 14, 16]
    th = thresholds(df)
    th.to_csv(os.path.join(OUT, 'e7a_thresholds.csv'), index=False)
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.9), gridspec_kw={'width_ratios': [1.25, 1]})
    for col, n in zip(ramp, ns):
        g = df[(df.node_num == n) & (df.lam2 > 0)]
        a.plot(g.lam2, g.unaware_risk_ub.clip(lower=1e-30), lw=2, color=col, label=f'n = {n}')
    a.axhline(0.01, color='#eb6834', lw=1.2, ls='--')
    a.text(1.2e-7, 0.03, r'$\delta = 0.01$', color='#333', fontsize=9)
    a.set_xscale('log'); a.set_yscale('log'); a.set_ylim(1e-31, 10)
    a.set_xlabel(r'CX depolarizing rate $\lambda_2$ ($\lambda_1 = \lambda_2/10$)')
    a.set_ylabel('worst-case false-certification risk')
    a.set_title('(a) noise-unaware rule, noiseless stopping time', fontsize=10)
    a.grid(alpha=.25)
    a.legend(fontsize=8, frameon=False, loc='center left', bbox_to_anchor=(1.0, 0.5))
    b.plot(th.node_num, th.lam2_aware_max, lw=2, marker='o', ms=5, color='#2a78d6',
           label='noise-aware rule still certifies')
    b.plot(th.node_num, th.lam2_unaware_unsafe, lw=2, marker='s', ms=5, color='#eb6834',
           label='noise-unaware risk first exceeds $\\delta$')
    b.set_yscale('log')
    b.set_xlabel('n (vertices)')
    b.set_ylabel(r'CX depolarizing rate $\lambda_2$')
    b.set_title('(b) noise budget per query (s = 1024, $\\delta$ = 1 %)', fontsize=10)
    b.grid(alpha=.25); b.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'fig_e7a_noise.png'), dpi=200, facecolor='white')
    print(th.to_string(index=False))


# ================================================================================ Part B
B_SET = [(6, 0), (6, 1), (6, 2), (8, 0)]
B_LAM2 = [1e-5, 1e-4]
TRAJ = 300
J_CAP = 3
CONFIGS = [(8, 0.1), (8, 0.01), (32, 0.1), (32, 0.01), (1024, 0.01)]


def cp(k, n, alpha=0.05):
    lo = 0.0 if k == 0 else beta_dist.ppf(alpha / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta_dist.ppf(1 - alpha / 2, k + 1, n - k)
    return float(lo), float(hi)


def fast_alg1(cdfs, Wfull, hist, s, B0, wedge, rng):
    """Algorithm 1 on arbitrary output distributions over all 2^n node strings, given as their
    cumulative sums cdfs[(B, j)]; Wfull = cut weight for balanced strings, +inf otherwise
    (discarded as infeasible)."""
    B, k, q = B0, 0, 0
    while q < Q_MAX:
        if B <= wedge:
            return B, 'CERTIFIED-EXACT', q
        cdf = cdfs[(B, hist[k])]
        idx = np.minimum(np.searchsorted(cdf, rng.random(s) * cdf[-1], side='right'),
                         len(cdf) - 1)
        q += 1
        w = Wfull[idx].min()
        if w < B:
            B, k = int(w), 0
            if B <= wedge:
                return B, 'CERTIFIED-EXACT', q
        else:
            k += 1
            if k == len(hist):
                return B, 'CERTIFIED-DELTA', q
    return B, 'UNCERTIFIED', q


def part_b():
    prow, erow, t0 = [], [], time.time()
    for n, gi in B_SET:
        G = graph(n, gi)
        h = math.ceil(n / 2)
        N = math.comb(n, h)
        wopt, lookup = brute_force_half_weights(G, h)
        Wfull = np.full(1 << n, np.inf)
        for x, w in lookup.items():
            Wfull[int(x, 2)] = w
        wedge = min(dd['weight'] for *_, dd in G.edges(data=True))
        vals = sorted(set(lookup.values()))
        Ms = {v: sum(1 for w in lookup.values() if w < v) for v in vals}
        pivots = [v for v in vals if Ms[v] >= 1]
        qpivots = [v for v in vals if v > wedge]   # every pivot a run can query at (incl. optimum)
        phys = {}

        def tr(B, j):
            if (B, j) not in phys:
                phys[(B, j)] = physical(dicke_query(G, B, j, measure=False))
            return phys[(B, j)]

        for lam2 in B_LAM2:
            lam1 = lam2 / 10
            fidB = {}

            def fid(j):             # conservative over pivots (pivot changes only X gates)
                if j not in fidB:
                    fidB[j] = min(fidelity_lower_bound(*gate_counts(tr(B, j)), lam1, lam2)
                                  for B in pivots)
                return fidB[j]
            plans = {}
            for s, d in CONFIGS:
                js = base_schedule(N, d, s)
                for name, idx in (('unaware', ConfidenceIndex(N, s)),
                                  ('aware', NoiseAwareIndex(N, s, fid))):
                    t, hist = certify(idx, N, s, d, js)
                    if t is None or max(hist) > J_CAP:
                        erow.append(dict(node_num=n, sample=gi, lam2=lam2, shots=s, delta=d,
                                         index=name, skipped='never certifies' if t is None
                                         else f'needs j={max(hist)} > {J_CAP}'))
                        continue
                    plans[(s, d, name)] = hist
            need = sorted({(B, j) for hist in plans.values() for j in hist for B in qpivots})
            dist, cdfs = {}, {}
            for B, j in need:
                qc = dicke_query(G, B, j, measure=False)
                ideal = node_marginal(qc, n)
                noisy = noisy_node_distribution(tr(B, j), n, lam1, lam2, TRAJ,
                                                seeds.derive('E8B', n, gi, B, j, int(lam2 * 1e7)))
                dist[(B, j)] = noisy
                cdfs[(B, j)] = np.cumsum(noisy)
                imp = [int(x, 2) for x, w in lookup.items() if w < B]
                bal = [int(x, 2) for x in lookup]
                F = fidelity_lower_bound(*gate_counts(tr(B, j)), lam1, lam2)
                P, Pn = float(ideal[imp].sum()), float(noisy[imp].sum())
                prow.append(dict(node_num=n, sample=gi, lam2=lam2, pivot=B, M=Ms[B], j=j,
                                 F=F, P_ideal=P, P_noisy=Pn, F_times_P=F * P,
                                 global_model=F * P + (1 - F) * Ms[B] / 2 ** n,
                                 unbalanced=1 - float(noisy[bal].sum()),
                                 bound_holds=Pn >= F * P))
            for (s, d, name), hist in plans.items():
                risk = {B: math.prod((1 - dist[(B, j)][[int(x, 2) for x, w in lookup.items()
                                                        if w < B]].sum()) ** s for j in hist)
                        for B in pivots}
                adv = max(pivots, key=lambda B: risk[B])
                trials = 2000 if s == 1024 else 20000
                for start, B0 in (('adversarial', adv), ('x0', lookup[initial_incumbent(n)])):
                    rng = np.random.default_rng(seeds.derive('E8B-run', n, gi, int(lam2 * 1e7),
                                                             s, int(d * 1000), name, start))
                    res = [fast_alg1(cdfs, Wfull, hist, s, B0, wedge, rng) for _ in range(trials)]
                    st = np.array([r[1] for r in res])
                    Bf = np.array([r[0] for r in res])
                    cert = st != 'UNCERTIFIED'
                    k = int((cert & (Bf != wopt)).sum())
                    lo, hi = cp(k, trials)
                    erow.append(dict(node_num=n, sample=gi, lam2=lam2, shots=s, delta=d,
                                     index=name, start=start, start_B=B0, t_star=len(hist),
                                     history=str(hist), adv_risk_noisy=risk[adv],
                                     trials=trials, false_certs=k, observed_rate=k / trials,
                                     ci_lo=lo, ci_hi=hi, certified=int(cert.sum()),
                                     uncertified=int((~cert).sum()),
                                     correct=int((Bf == wopt).sum()),
                                     mean_queries=float(np.mean([r[2] for r in res]))))
            print(f"B n={n} g={gi} lam2={lam2:g}: {len(need)} circuits [{time.time() - t0:.0f}s]",
                  flush=True)
            pd.DataFrame(prow).to_csv(os.path.join(OUT, 'e7b_phit.csv'), index=False)
            pd.DataFrame(erow).to_csv(os.path.join(OUT, 'e7b_endtoend.csv'), index=False)


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    part = sys.argv[1]
    with open(os.path.join(OUT, f'hardware_{part}.json'), 'w') as f:
        json.dump({**environment(), 'argv': sys.argv, 'experiment': f'E7{part}'}, f, indent=2)
    if part == 'Afig':
        figures_a(pd.read_csv(os.path.join(OUT, 'e7a_analytic.csv')))
    else:
        {'A': part_a, 'B': part_b}[part]()
    print(f"E7{part} finished", flush=True)
