"""E8: worked example of Algorithm 1 on one n = 6 instance (Table 13, Fig. 15, Section VI-I).

Instance: Table 6 graph n = 6, sample 13. This is the only n = 6 run that shows every feature
of the algorithm: two improvements, then a silent j = 1 query and a silent j = 2 query that
certify. Every query of the E3 run is replayed with the same circuit and the same Aer seed, so
the counts are the ones the E3 run saw (checked: the pivot updates must match the E3 trace).

Output (Result/):
  e8_trace.csv           one row per query: B, j, true M, P_hit, improving shots, best outcome,
                         B after, gamma (synthesis-robust index), argmax M, resources
  e8_trace.tex           the same as a LaTeX table body
  e8_lambda.csv          log10 Lambda_t(M) for every M after each silent query
  fig_e8_graph.png       the instance, x_0 and the certified optimum
  fig_e8_lambda.png      log10 Lambda_t(M) vs M after each silent query, with log10 delta
"""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from gascert.env import ensure_hashseed                           # noqa: E402
ensure_hashseed()

import matplotlib                                                 # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                   # noqa: E402
import networkx as nx                                             # noqa: E402
import numpy as np                                                # noqa: E402
import pandas as pd                                               # noqa: E402

from gascert import seeds                                         # noqa: E402
from gascert.algorithm import initial_incumbent                   # noqa: E402
from gascert.circuits import dicke_query                          # noqa: E402
from gascert.config import DELTA, EDGE_PROB, EPS_ROT, SHOTS, WEIGHT_MAX, WEIGHT_MIN  # noqa: E402
from gascert.graphs import (brute_force_half_weights, calculate_cut_weight,  # noqa: E402
                            random_weighted_graph)
from gascert.index import ConfidenceIndex                         # noqa: E402
from gascert.simulate import sample_counts                        # noqa: E402

OUT = os.path.join(HERE, 'Result')
E3Q = os.path.join(os.path.dirname(HERE), 'E3_main', 'Result', 'e3_main_queries.csv')
N_NODES, SAMPLE = 6, 13
BLUE, ORANGE, GRAY = '#2a78d6', '#eb6834', '#8a8984'


def main():
    os.makedirs(OUT, exist_ok=True)
    n, smp = N_NODES, SAMPLE
    G = random_weighted_graph(n, EDGE_PROB, WEIGHT_MIN, WEIGHT_MAX, seeds.graph_seed(n, smp))
    h = math.ceil(n / 2)
    N = math.comb(n, h)
    wopt, lookup = brute_force_half_weights(G, h)
    tr = pd.read_csv(E3Q)
    tr = tr[(tr.node_num == n) & (tr['sample'] == smp)].sort_values('query')

    # eta_j as in E3 (rotation count of this graph's circuit at j, times eps_rot)
    R = dict(zip(tr.j, tr.rotations))
    idx = ConfidenceIndex(N, SHOTS, eta=lambda j: R[j] * EPS_ROT)
    rows, lam_rows = [], []
    x0 = initial_incumbent(n)
    for _, t in tr.iterrows():
        B, j, q = int(t.pivot), int(t.j), int(t['query'])
        counts = sample_counts(dicke_query(G, B, j), SHOTS, seeds.sim_seed(n, smp, q - 1))
        feas = {x: c for x, c in counts.items() if x.count('1') == h}
        imp = {x: c for x, c in feas.items() if calculate_cut_weight(G, x) < B}
        M = sum(1 for w in lookup.values() if w < B)
        th = math.asin(math.sqrt(M / N)) if M else 0.0
        best = min((calculate_cut_weight(G, x) for x in imp), default=None)
        B_after = best if best is not None else B
        assert B_after == int(t.pivot_after), (q, B_after, t.pivot_after)
        if imp:
            idx.reset()
            gamma, arg = None, None
            l_ex = None
        else:
            gamma = idx.update(j)
            arg = idx.argmax_M()
            l_ex = float(idx.log_lam.max()) / math.log(10)
            for Mv, ll in zip(idx.M.astype(int), idx.log_lam / math.log(10)):
                lam_rows.append({'after_query': q, 'history': str(idx.history), 'M': Mv,
                                 'log10_lambda': ll})
        rows.append({'query': q, 'B': B, 'j': j, 'M_true': M,
                     'P_hit': math.sin((2 * j + 1) * th) ** 2 if M else 0.0,
                     'improving_shots': sum(imp.values()), 'distinct_outcomes': len(counts),
                     'best_outcome': best, 'B_after': B_after,
                     'outcome': 'improved' if imp else 'silent',
                     'gamma': gamma, 'log10_lambda': l_ex, 'argmax_M': arg, 'qubits': int(t.num_qubits), 't_count': int(t.t_count),
                     't_depth': int(t.t_depth), 'rotations': int(t.rotations)})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, 'e8_trace.csv'), index=False)
    lam = pd.DataFrame(lam_rows)
    lam.to_csv(os.path.join(OUT, 'e8_lambda.csv'), index=False)

    # LaTeX body
    with open(os.path.join(OUT, 'e8_trace.tex'), 'w') as f:
        for r in rows:
            ge = '--' if r['log10_lambda'] is None else f"{r['log10_lambda']:.1f}"
            f.write(f"{r['query']} & {r['B']} & {r['j']} & {r['M_true']} & {r['P_hit']:.3f} & "
                    f"{r['improving_shots']} & {r['best_outcome'] if r['best_outcome'] is not None else '--'} & "
                    f"{r['B_after']} & {ge} & {r['t_count']:,} \\\\\n")

    # ------------------------------------------------------------- figure: instance
    fig, ax = plt.subplots(figsize=(4.2, 3.4))
    x_opt = next(x for x, w in lookup.items() if w == wopt)
    side = {i: x_opt[::-1][i] for i in range(n)}
    pos = {}
    for sd, x in (('1', -1.0), ('0', 1.0)):          # two staggered columns, one per side
        for k, i in enumerate(sorted(i for i in G if side[i] == sd)):
            pos[i] = (x + (0.45 if k % 2 else 0.0) * (1 if sd == '1' else -1), -k)
    cut = [(u, v) for u, v in G.edges() if side[u] != side[v]]
    keep = [(u, v) for u, v in G.edges() if side[u] == side[v]]
    nx.draw_networkx_edges(G, pos, edgelist=keep, width=1.5, edge_color=GRAY, ax=ax)
    nx.draw_networkx_edges(G, pos, edgelist=cut, width=2.2, edge_color=ORANGE, style='dashed',
                           ax=ax)
    nx.draw_networkx_nodes(G, pos, node_color=[BLUE if side[i] == '1' else 'white' for i in G],
                           edgecolors=BLUE, linewidths=2, node_size=520, ax=ax)
    nx.draw_networkx_labels(G, pos, font_color='black', font_size=10,
                            labels={i: str(i) for i in G}, ax=ax)
    for i in G:
        if side[i] == '1':
            ax.text(*pos[i], str(i), color='white', ha='center', va='center', fontsize=10)
    nx.draw_networkx_edge_labels(G, pos, edge_labels=nx.get_edge_attributes(G, 'weight'),
                                 font_size=9, label_pos=0.3, ax=ax)
    ax.set_title(f'n = 6 instance: certified optimum W* = {wopt}\n(filled / open = the two sides; dashed = cut edges)', fontsize=9)
    ax.axis('off')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'fig_e8_graph.png'), dpi=200, facecolor='white')

    # ------------------------------------------------------------- figure: Lambda_t(M)
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    colors = [BLUE, ORANGE]
    offsets = [(30, -22), (-150, -4)]
    for c, off, (qq, d) in zip(colors, offsets, lam.groupby('after_query')):
        y = d.log10_lambda.clip(lower=-250)
        ax.plot(d.M, y, marker='o', ms=4, lw=2, color=c,
                label=f'after silent query {qq}, history {d.history.iloc[0]}')
        k = d.log10_lambda.idxmax()
        ax.annotate(f'max at M = {int(d.M[k])}: {d.log10_lambda[k]:.0f}', (d.M[k], y[k]),
                    textcoords='offset points', xytext=off, fontsize=8, color='#333',
                    arrowprops=dict(arrowstyle='-', color='#999', lw=0.8))
    ax.axhline(math.log10(DELTA), color=GRAY, lw=1, ls='--')
    ax.text(N + 0.3, math.log10(DELTA), r'$\log_{10}\delta$', va='center', fontsize=9,
            color='#555')
    ax.set_xlabel('number of improving states M (hypothesis)')
    ax.set_ylabel(r'$\log_{10}\Lambda_t(M)$ (clipped at $-250$)')
    ax.set_xlim(0.5, N + 2.5)
    ax.grid(alpha=.25)
    ax.legend(fontsize=8, frameon=False, loc='center left')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'fig_e8_lambda.png'), dpi=200, facecolor='white')

    print(df.to_string(index=False))
    print('x0 =', x0, 'W(x0) =', lookup[x0], ' optimum =', wopt, ' N =', N)


if __name__ == '__main__':
    main()
