"""Per-arm, per-size summary of the end-to-end comparison (Table 12, Figs. 10, 13).

Reads Result/e4_runs.csv and, for the proposed arm, ../E3_main/Result/e3_main_runs.csv
(the proposed method is the E3 main sweep). Writes Result/e4_summary.csv with columns
G graphs, ok correct, cert certified, q mean queries, sj mean sum_t j_t, orc mean oracle calls,
shots mean shots, qmax max queries, maxj max j, qb qubits, pkT / pkTd peak T-count / T-depth,
totT mean total T-count over all shots, inf mean infeasible-shot fraction, t mean seconds.
Usage: python E4_baselines/summary.py
"""
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'Result')
E3 = os.path.join(os.path.dirname(HERE), 'E3_main', 'Result', 'e3_main_runs.csv')
SHOTS = 1024
ARMS = ['proposed', 'full_qubit', 'full_depth', 'sample_dicke', 'sample_full', 'bbht']


def main():
    p = pd.read_csv(E3).assign(arm='proposed')       # infeasible_frac measured by E3
    p['shots_total'] = p.queries * SHOTS
    r = pd.concat([p, pd.read_csv(os.path.join(OUT, 'e4_runs.csv'))], ignore_index=True)
    g = r.groupby(['arm', 'node_num'])
    s = pd.DataFrame({
        'G': g.size(), 'ok': g.correct.sum(), 'cert': g.certified.sum(), 'q': g.queries.mean(),
        'sj': g.grover_iterations.mean(), 'orc': g.oracle_calls.mean(),
        'shots': g.shots_total.mean(), 'qmax': g.queries.max(), 'maxj': g.max_j.max(),
        'qb': g.num_qubits.max(), 'pkT': g.peak_t_count.max(), 'pkTd': g.peak_t_depth.max(),
        'totT': g.shot_t_count.mean(), 'inf': g.infeasible_frac.mean(),
        't': g.time_sec.mean()}).reset_index()
    s['arm'] = pd.Categorical(s.arm, ARMS, ordered=True)
    s = s.sort_values(['node_num', 'arm'])
    s.to_csv(os.path.join(OUT, 'e4_summary.csv'), index=False)
    print(s.to_string(index=False))


if __name__ == '__main__':
    main()
