"""Build the data figures of the paper from the experiment result files.

Run:  python figures/make_figures.py [names]
      names: any of confidence index synthesis scaling bbht k8 endtoend copies (default: all)
Writes PNGs into figures/output/:
  fig04_confidence.png  Fig. 4   likelihood of silence and accumulated confidence (n = 10)
  fig06_index.png       Fig. 6   classical cost of the index (E2)
  fig07_synthesis.png   Fig. 7   synthesis precision (E1)
  fig08_scaling.png     Fig. 8   main sweep (E3)
  fig09_calibration.png Fig. 9   delta calibration (E6, drawn by E6_calibration/figures.py)
  fig10_bbht.png        Fig. 10  BBHT controller (E4)
  fig11_K8_dist.png     Fig. 11  K_8 outcome distributions (circuit sampling)
  fig13_endtoend.png    Fig. 13  end-to-end comparison (E4)
  fig14_noise.png       Fig. 14  noise budget (E7, drawn by E7_noise/run.py)
  fig15_example_*.png   Fig. 15  worked example (E8, drawn by E8_example/run.py)
Figures 1-3, 5 and 12 are diagrams and are not generated here.
"""
import math
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
OUT = os.path.join(HERE, 'output')
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, EXP)
from gascert.env import ensure_hashseed                           # noqa: E402
ensure_hashseed()

import matplotlib                                                 # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                   # noqa: E402
import numpy as np                                                # noqa: E402
import pandas as pd                                               # noqa: E402

plt.rcParams.update({'font.size': 9, 'axes.titlesize': 9, 'legend.fontsize': 8,
                     'axes.spines.top': False, 'axes.spines.right': False})
BLUE, ORANGE, GREEN, PURPLE, BROWN, GRAY = ('#2a78d6', '#eb6834', '#2f9e6f', '#8a63c9',
                                             '#a0522d', '#6b6b6b')
ARM = {'proposed': ('proposed (Dicke GAS)', BLUE, 'o'),
       'full_qubit': ('full space, qubit-opt.', ORANGE, 's'),
       'full_depth': ('full space, depth-opt.', BROWN, 'D'),
       'sample_dicke': ('sampling, Dicke', GREEN, '^'),
       'sample_full': ('sampling, full space', PURPLE, 'v'),
       'bbht': ('BBHT (no certificate)', GRAY, 'x')}


def res(exp, f):
    return os.path.join(EXP, exp, 'Result', f)


def save(fig, name):
    from matplotlib.ticker import MaxNLocator
    for a in fig.axes:
        if a.get_xlabel() == 'n':
            a.xaxis.set_major_locator(MaxNLocator(integer=True))
    fig.savefig(os.path.join(OUT, name), dpi=220, facecolor='white', bbox_inches='tight')
    plt.close(fig)
    print('wrote', name)


# ----------------------------------------------------------------------------- E1 synthesis
def fig_synthesis():
    r = pd.read_csv(res('E1_synthesis', 'e1_resources.csv'))
    b = pd.read_csv(res('E1_synthesis', 'e1_robust.csv'))
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
    cols = plt.cm.Blues(np.linspace(0.45, 1.0, 6))
    for c, n in zip(cols, [6, 8, 10, 12, 14, 16]):
        d = r[(r.node_num == n) & (r.j == 2)].groupby('eps_rot').t_count.mean()
        ax[0].plot(d.index, d.values, marker='o', ms=3, color=c, label=f'n = {n}')
        e = b[b.node_num == n].groupby('eps_rot').apply(
            lambda g: (g.t_star_robust - g.t_star_ideal).mean() if g.certifies.all() else np.nan,
            include_groups=False)
        ax[1].plot(e.index, e.values, marker='o', ms=3, color=c, label=f'n = {n}')
    for a in ax:
        a.set_xscale('log')
        a.invert_xaxis()
        a.axvline(1e-9, color=ORANGE, ls='--', lw=1)
        a.set_xlabel(r'per-rotation synthesis error $\varepsilon_{\mathrm{rot}}$')
        a.grid(alpha=.25)
    ax[0].text(1e-9, ax[0].get_ylim()[0] * 1.15 if False else 4e4, r' operating point $10^{-9}$',
               color=ORANGE, fontsize=8)
    ax[0].set_yscale('log')
    ax[0].set_ylabel('T-count of one $j = 2$ query')
    ax[0].set_title('(a) Ross–Selinger T-count')
    ax[1].set_ylabel('extra queries to certify')
    ax[1].set_title('(b) cost of the robust index (gap = never certifies)')
    ax[1].legend(ncol=2, frameon=False, loc='upper right')
    fig.tight_layout()
    save(fig, 'fig07_synthesis.png')


# ----------------------------------------------------------------------------- E3 scaling
def fig_scaling():
    r = pd.concat([pd.read_csv(res('E3_main', 'e3_main_runs.csv')),
                   pd.read_csv(res('E3_main', 'e3_stretch_runs.csv'))])
    g = r.groupby('node_num')
    n = np.array(sorted(r.node_num.unique()))
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.6))
    ax[0].errorbar(n, g.queries.mean(), yerr=g.queries.std(), color=BLUE, marker='o', ms=3,
                   capsize=2, label='queries')
    ax[0].errorbar(n, g.grover_iterations.mean(), yerr=g.grover_iterations.std(), color=ORANGE,
                   marker='s', ms=3, capsize=2, label=r'$\sum_t j_t$')
    ax[0].set_title('(a) cost per run')
    ax[0].legend(frameon=False)
    ax[1].plot(n, g.peak_depth.max(), color=BLUE, marker='o', ms=3, label='peak Clifford+T depth')
    ax[1].plot(n, g.peak_t_count.max(), color=ORANGE, marker='s', ms=3, label='peak T-count')
    ax[1].plot(n, g.peak_t_depth.max(), color=GREEN, marker='^', ms=3, label='peak T-depth')
    ax[1].set_yscale('log')
    ax[1].set_title(r'(b) peak resources, $\varepsilon_{\mathrm{rot}}=10^{-9}$')
    ax[1].legend(frameon=False, loc='upper left')
    from gascert.index import ConfidenceIndex
    from gascert.schedule import base_schedule
    pred = []
    for k in n:
        N = math.comb(int(k), math.ceil(k / 2))
        jmin = base_schedule(N, 0.01, 1024)[0]
        jmax = max(1, int(math.pi / 4 * math.sqrt(N)))
        g1 = ConfidenceIndex(N, 1024).update(jmin)
        pred.append(jmin if g1 >= 0.99 else min(2 * jmin, jmax))
    ax[2].plot(n, pred, color=GRAY, lw=4, alpha=.35, label='closed-form prediction')
    ax[2].plot(n, g.max_j.max(), color=BLUE, marker='o', ms=3, ls='none', label=r'observed $\max_t j_t$')
    ax[2].set_title('(c) peak iteration count')
    ax[2].legend(frameon=False)
    for a in ax:
        a.set_xlabel('n')
        a.grid(alpha=.25)
    fig.tight_layout()
    save(fig, 'fig08_scaling.png')


# ----------------------------------------------------------------------------- E4 comparisons
def fig_endtoend():
    s = pd.read_csv(res('E4_baselines', 'e4_summary.csv'))
    fig, ax = plt.subplots(1, 4, figsize=(9.0, 2.6))
    for arm in ['proposed', 'full_qubit', 'full_depth', 'sample_dicke', 'sample_full', 'bbht']:
        d = s[s.arm == arm]
        lab, c, m = ARM[arm]
        ax[0].plot(d.node_num, d.q, color=c, marker=m, ms=3, label=lab)
        if arm != 'sample_full':
            ax[1].plot(d.node_num, d.totT, color=c, marker=m, ms=3)
        ax[2].plot(d.node_num, d.qb, color=c, marker=m, ms=3)
        ax[3].plot(d.node_num, 100 * d.inf, color=c, marker=m, ms=3)
    ax[0].set_yscale('log')
    ax[0].set_title('(a) queries to terminate')
    ax[1].set_yscale('log')
    ax[1].set_title('(b) total T over all shots')
    ax[2].set_title('(c) qubits')
    ax[3].set_title('(d) infeasible outcomes (%)')
    for a in ax:
        a.set_xlabel('n')
        a.grid(alpha=.25)
    h, lab = ax[0].get_legend_handles_labels()
    fig.legend(h, lab, loc='lower center', ncol=6, frameon=False)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    save(fig, 'fig13_endtoend.png')


def fig_bbht():
    s = pd.read_csv(res('E4_baselines', 'e4_summary.csv'))
    p = s[s.arm == 'proposed'].set_index('node_num')
    b = s[s.arm == 'bbht'].set_index('node_num')
    n = b.index.values
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.5))
    for a, col, t in ((ax[0], 'q', '(a) queries'), (ax[1], 'sj', r'(b) Grover iterations $\sum_t j_t$')):
        a.plot(n, b[col], color=GRAY, marker='x', label='BBHT')
        a.plot(n, p.loc[n, col], color=BLUE, marker='o', ms=3, label='confidence index')
        a.set_title(t)
    ax[1].set_yscale('log')
    from matplotlib.ticker import FixedLocator, NullLocator
    ax[1].yaxis.set_major_locator(FixedLocator([1, 2, 5, 10, 20, 50]))
    ax[1].yaxis.set_minor_locator(NullLocator())
    ax[1].set_yticklabels(['1', '2', '5', '10', '20', '50'])
    ax[0].legend(frameon=False)
    ax[2].plot(n, b.pkT / p.loc[n, 'pkT'], color=ORANGE, marker='s', ms=3, label='peak T')
    ax[2].plot(n, b.totT / p.loc[n, 'totT'], color=GREEN, marker='^', ms=3, label='total T')
    ax[2].axhline(1, color=GRAY, lw=.8, ls=':')
    ax[2].set_title('(c) BBHT / confidence index')
    ax[2].legend(frameon=False)
    for a in ax:
        a.set_xlabel('n')
        a.grid(alpha=.25)
    fig.tight_layout()
    save(fig, 'fig10_bbht.png')


# ----------------------------------------------------------------------------- K8 distributions
def fig_k8():
    from gascert import seeds
    from gascert.circuits import dicke_query
    from gascert.graphs import (E5_FAMILIES, brute_force_half_weights, calculate_cut_weight,
                                characteristic_graph)
    from gascert.simulate import sample_counts
    G = characteristic_graph('K', 8)
    _, lookup = brute_force_half_weights(G, 4)
    fid = list(E5_FAMILIES).index('base') + len(E5_FAMILIES)       # = FAM_IDS['K'] in E5
    fig, ax = plt.subplots(2, 1, figsize=(3.5, 3.8), sharex=True)
    for a, q, j, gtxt in ((ax[0], 0, 1, r'$\gamma_1 = 0.4616$'),
                          (ax[1], 1, 2, r'$\gamma_2 = 1 - 3.6\times10^{-134}$')):
        c = sample_counts(dicke_query(G, 16, j), 1024, seeds.derive('E6', fid, 8, 0, q))
        top = sorted(c.items(), key=lambda kv: -kv[1])[:40]
        cols = [GREEN if calculate_cut_weight(G, x) < 16 else
                (ORANGE if x.count('1') == 4 else 'red') for x, _ in top]
        a.bar(range(len(top)), [v for _, v in top], color=cols, width=.8)
        a.set_title(f'query {q + 1}: $j = {j}$, pivot $B = 16$ (silent); {gtxt}')
        a.set_ylabel('counts')
        a.grid(alpha=.25, axis='y')
    ax[1].set_xlabel('40 most frequent of the 70 outcomes')
    ax[1].set_xticks([])
    fig.tight_layout()
    save(fig, 'fig11_K8_dist.png')


def fig_index():
    """Fig. 6: classical cost of evaluating the index (E2 part B), n <= 28.

    (a) time per certified pivot: recomputing the product at every query vs the incremental
    scan; (b) classical work per query (N) vs quantum work (sum_t j_t per shot)."""
    import ast
    t = pd.read_csv(res('E2_index', 'e2_timing.csv'))
    t = t[t.node_num <= 28]
    t['sumj'] = t.history.apply(lambda h: sum(ast.literal_eval(h)))
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for col, lab, c, m in (('sec_recompute_total', r'recompute every query, $O(Nt^2)$', BLUE, 's'),
                           ('sec_incremental_total', r'incremental, $O(N)$ per query', ORANGE, 'o')):
        d = t.dropna(subset=[col])
        ax[0].plot(d.N, 1e3 * d[col], color=c, marker=m, ms=3, label=lab)
    ax[0].set_xscale('log')
    ax[0].set_yscale('log')
    ax[0].set_xlabel(r'$N = \binom{n}{\lceil n/2\rceil}$')
    ax[0].set_ylabel('classical time per pivot (ms)')
    ax[0].set_title('(a) time to evaluate the index')
    ax[1].plot(t.node_num, t.N, color=GREEN, ls=':', label=r'$N$: classical work per query')
    ax[1].plot(t.node_num, t.sumj, color=BLUE, marker='o', ms=3,
               label=r'$\sum_t j_t$ to certify ($s = 1024$)')
    ax[1].set_yscale('log')
    ax[1].set_xlabel('n')
    ax[1].set_title('(b) classical vs. quantum work')
    for a in ax:
        a.grid(alpha=.25)
        a.legend(frameon=False, loc='upper left')
    fig.tight_layout()
    save(fig, 'fig06_index.png')


def fig_confidence():
    """Fig. 4: likelihood of silence and accumulated confidence at n = 10 (Eqs. 11, 14).

    Same content as the submitted figure; panel (b) now follows the schedule (21), whose
    entries at n = 10 are 1, 2, 3, 4, ... (the submitted figure showed 1, 2, 4, 8)."""
    from gascert.index import ConfidenceIndex
    from gascert.schedule import base_schedule
    n, s, d = 10, 1024, 0.01
    N = math.comb(n, n // 2)
    Mc = np.linspace(0, N, 20001)
    th = np.arcsin(np.sqrt(Mc / N))
    fig, ax = plt.subplots(2, 1, figsize=(6.0, 6.3))
    for j, c in ((1, 'tab:blue'), (2, 'tab:red'), (4, 'tab:green')):
        beta = np.clip(1 - np.sin((2 * j + 1) * th) ** 2, 1e-300, 1) ** s
        ax[0].plot(Mc, beta, color=c, label=f'$j = {j}$')
    ax[0].axhline(d, color='k', ls=':', lw=1.2)
    ax[0].text(5, d * 3, r'$\delta = 0.01$', fontsize=10)
    ax[0].annotate('resonance\n$M = 189$', xy=(189, 1), xytext=(110, 1e-9), fontsize=10,
                   arrowprops=dict(arrowstyle='->', color='k'))
    ax[0].set_yscale('log')
    ax[0].set_ylim(1e-20, 5)
    ax[0].set_xlabel('number of improving solutions $M$')
    ax[0].set_ylabel(r'$\beta(j, M)$')
    ax[0].set_title(r'(a) likelihood of silence, $n = 10$', fontsize=10)
    ax[0].legend(loc='lower right')
    ax[0].grid(alpha=.3)
    js = base_schedule(N, d, s)[:4]
    idx = ConfidenceIndex(N, s)
    g = [idx.update(j) for j in js]
    t = np.arange(1, len(js) + 1)
    ax[1].plot(t, g, color='tab:blue', marker='o', ms=7, lw=2)
    ax[1].axhline(1 - d, color='red', ls='--', lw=1.5)
    ax[1].text(2.5, 1 - d - 0.03, r'$1 - \delta$', color='red', ha='center', va='top', fontsize=10)
    for ti, gi, j in zip(t, g, js):
        ax[1].text(ti, gi - 0.05, f'$j = {j}$', ha='center', va='top', fontsize=10)
    ax[1].set_xticks(t)
    ax[1].set_ylim(-0.08, 1.12)
    ax[1].set_xlabel('silent queries $t$')
    ax[1].set_ylabel(r'$\gamma_t$')
    ax[1].set_title(r'(b) confidence accumulates, $n = 10$', fontsize=10)
    ax[1].grid(alpha=.3)
    for a in ax:
        a.spines['top'].set_visible(True)
        a.spines['right'].set_visible(True)
    fig.tight_layout()
    save(fig, 'fig04_confidence.png')


def copies():
    for src, dst in ((res('E6_calibration', 'fig_e6_calibration.png'), 'fig09_calibration.png'),
                     (res('E7_noise', 'fig_e7a_noise.png'), 'fig14_noise.png'),
                     (res('E8_example', 'fig_e8_graph.png'), 'fig15_example_graph.png'),
                     (res('E8_example', 'fig_e8_lambda.png'), 'fig15_example_lambda.png')):
        shutil.copy(src, os.path.join(OUT, dst))
        print('copied', dst)


if __name__ == '__main__':
    ALL = dict(synthesis=fig_synthesis, scaling=fig_scaling, endtoend=fig_endtoend,
               bbht=fig_bbht, k8=fig_k8, index=fig_index, confidence=fig_confidence,
               copies=copies)
    for name in (sys.argv[1:] or list(ALL)):
        ALL[name]()
