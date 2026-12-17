"""Per-size summary of the main sweep (the columns behind Table 6).

Reads Result/e3_main_runs.csv; writes Result/e3_main_table6.csv.
Usage: python E3_main/table6.py
"""
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'Result')


def main():
    r = pd.read_csv(os.path.join(OUT, 'e3_main_runs.csv'))
    g = r.groupby('node_num')
    t = pd.DataFrame({
        'graphs': g.size(), 'correct': g.correct.sum(), 'certified': g.certified.sum(),
        'exact_exits': g.status.apply(lambda s: int((s == 'CERTIFIED-EXACT').sum())),
        'queries': g.queries.mean(), 'grover_iterations': g.grover_iterations.mean(),
        'oracle_calls': g.oracle_calls.mean(), 'max_j': g.max_j.max(),
        'qubits': g.num_qubits.max(), 'peak_depth': g.peak_depth.max(),
        'peak_t': g.peak_t_count.max(), 'peak_t_depth': g.peak_t_depth.max(),
        'R_peak': g.R_peak.max(), 'mean_total_t': g.total_t_count.mean(),
        'sec': g.time_sec.mean(), 'eps_circuit_peak': g.eps_circuit_peak.max()}).reset_index()
    t.to_csv(os.path.join(OUT, 'e3_main_table6.csv'), index=False)
    print(t.to_string(index=False))


if __name__ == '__main__':
    main()
