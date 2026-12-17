"""E7 Part B follow-up: recheck the circuits where the 300-trajectory estimate gave P~ < F*P.

Each flagged circuit is re-simulated with TRAJ_HI trajectories (new seeds). The result
reports P~ with its trajectory standard error (from TRAJ_HI independent single-trajectory
probabilities) and the z-score of P~ - F*P.
Output: Result/e7b_recheck.csv
"""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from gascert.env import ensure_hashseed                           # noqa: E402
ensure_hashseed()

import numpy as np                                                # noqa: E402
import pandas as pd                                               # noqa: E402
from qiskit_aer import AerSimulator                               # noqa: E402

from gascert import seeds                                         # noqa: E402
from gascert.circuits import dicke_query                          # noqa: E402
from gascert.graphs import brute_force_half_weights               # noqa: E402
from gascert.noise import fidelity_lower_bound, gate_counts, noise_model, physical  # noqa: E402

import importlib.util                                             # noqa: E402
spec = importlib.util.spec_from_file_location('e8run', os.path.join(HERE, 'run.py'))
e8 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e8)

OUT = os.path.join(HERE, 'Result')
TRAJ_HI = 3000


def main():
    p = pd.read_csv(os.path.join(OUT, 'e7b_phit.csv'))
    flagged = p[~p.bound_holds]
    rows = []
    for r in flagged.itertuples():
        n = int(r.node_num)
        G = e8.graph(n, int(r.sample))
        _, lookup = brute_force_half_weights(G, math.ceil(n / 2))
        imp = [int(x, 2) for x, w in lookup.items() if w < r.pivot]
        tr = physical(dicke_query(G, int(r.pivot), int(r.j), measure=False))
        lam2 = float(r.lam2)
        F = fidelity_lower_bound(*gate_counts(tr), lam2 / 10, lam2)
        c = tr.copy()
        c.save_probabilities(qubits=list(range(n)), label='p', pershot=True)  # node qubits
        sim = AerSimulator(method='statevector', noise_model=noise_model(lam2 / 10, lam2),
                           seed_simulator=seeds.derive('E8B-recheck', n, int(r.sample),
                                                       int(r.pivot), int(r.j)))
        pr = np.asarray(sim.run(c, shots=TRAJ_HI).result().data()['p'])   # (TRAJ_HI, 2^q)
        per = pr[:, imp].sum(axis=1)
        Pn, se = float(per.mean()), float(per.std(ddof=1) / math.sqrt(TRAJ_HI))
        rows.append(dict(node_num=n, sample=r.sample, lam2=lam2, pivot=r.pivot, M=r.M, j=r.j,
                         F=F, P_ideal=r.P_ideal, F_times_P=F * r.P_ideal,
                         P_noisy_300=r.P_noisy, P_noisy_hi=Pn, se_hi=se,
                         z=(Pn - F * r.P_ideal) / se, trajectories=TRAJ_HI))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, 'e7b_recheck.csv'), index=False)
    print('E7 recheck finished', flush=True)


if __name__ == '__main__':
    main()
