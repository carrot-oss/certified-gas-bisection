"""Per-family, per-size summary of the robustness grid (Table 8, Section VI-E/F).

Reads Result/e5_runs.csv; writes Result/e5_summary.csv with columns
G graphs, ok correct, cert certified, ex exact exits (B <= w_min), att mean generator attempts,
E mean edges, Mopt / Mmin mean / min number of optima, dc mean distinct cut values,
q / qmax mean / max queries, sj mean sum_t j_t, maxj max j, qb qubits, pT peak T-count,
t mean seconds.
Usage: python E5_robustness/summary.py
"""
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'Result')
ORDER = ['base', 'p0.2', 'p0.8', 'w_unit', 'w_u100', 'w_pow2', 'reg3', 'K', 'S', 'P', 'sbm',
         'ladder', 'S_perm', 'P_perm']


def main():
    r = pd.read_csv(os.path.join(OUT, 'e5_runs.csv'))
    g = r.groupby(['family', 'node_num'])
    s = pd.DataFrame({
        'G': g.size(), 'ok': g.correct.sum(), 'cert': g.certified.sum(),
        'ex': g.status.apply(lambda x: int((x == 'CERTIFIED-EXACT').sum())),
        'att': g.attempts.mean(), 'E': g.num_edges.mean(), 'Mopt': g.num_optima.mean(),
        'Mmin': g.num_optima.min(), 'dc': g.distinct_cuts.mean(), 'q': g.queries.mean(),
        'qmax': g.queries.max(), 'sj': g.grover_iterations.mean(), 'maxj': g.max_j.max(),
        'qb': g.num_qubits.max(), 'pT': g.peak_t_count.max(), 't': g.time_sec.mean()}).reset_index()
    s = s.rename(columns={'family': 'fam'})
    s['fam'] = pd.Categorical(s.fam, ORDER, ordered=True)
    s = s.sort_values(['node_num', 'fam'])
    s.to_csv(os.path.join(OUT, 'e5_summary.csv'), index=False)
    print(s.to_string(index=False))


if __name__ == '__main__':
    main()
