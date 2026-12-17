# Certified Termination for Grover Adaptive Search on Balanced Graph Bipartitioning

Code, seeds and results for the paper

> W. Ponsawat and K. Suksen, "Certified Termination for Grover Adaptive Search on Balanced Graph
> Bipartitioning."

Archived on Zenodo: [doi:10.5281/zenodo.25314547](https://doi.org/10.5281/zenodo.25314547)
(release v1.0.0; [10.5281/zenodo.25314546](https://doi.org/10.5281/zenodo.25314546) always
resolves to the latest release).

`gascert/` is the shared library: the Dicke-subspace circuits, the confidence index (Eq. 14),
Algorithm 1, the schedule (Eq. 21), Ross–Selinger resource counting and the noise model. Each
experiment is a folder with a `run.py` driver that writes its results to `Result/`.

## Experiments and where they appear in the paper

| Folder | What it computes | Paper |
|---|---|---|
| `E1_synthesis` | Solovay–Kitaev(0) error; Ross–Selinger resources at ε_rot = 10⁻² … 10⁻¹²; the synthesis-robust index | §V-A, Lemma 3, Fig. 7, Table 6 |
| `E2_index` | certification time per (n, s); cost of the index, incremental vs. recomputed, n ≤ 28 | §IV-H, Proposition 2, Fig. 6 |
| `E3_main` | main sweep, n = 4–14 (30 graphs each) and n = 15–16 (10 each); `table6.py` aggregates it | §VI-B, Table 6, Fig. 8 |
| `E4_baselines` | end-to-end comparison: full-space circuits, sampling-only search, BBHT; `prototype_hybrid.py`; `summary.py` | §VI-D, §VI-G, Table 12, Figs. 10, 13 |
| `E5_robustness` | nine graph families; characteristic graphs K, S, P; `summary.py` | §VI-E, §VI-F, Table 8 |
| `E6_calibration` | δ calibration per pivot (A), per run (B), on explicit Clifford+T circuits (C), exactly (D) | §VI-C, Fig. 9 |
| `E7_noise` | analytic noise budget (A), gate-level Aer simulation (B), 3,000-trajectory recheck | §VI-H, Proposition 3, Fig. 14 |
| `E8_example` | the worked example, query by query | §VI-I, Table 13, Fig. 15 |
| `S1_lambda` | escalation factors 1.2–2.0 after 2j_min, n = 12–28 | §IV-D |
| `S2_schedules` | doubling vs. ×1.3 vs. Eq. (21), n = 12–28 and the calibration grid | §IV-D, §VI-B |
| `figures/make_figures.py` | the data figures (Figs. 4, 6–11, 13–15) from the result files | — |

Figures 1–3, 5 and 12 are diagrams and are not generated here.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt     # Python 3.13.3
.venv/bin/python -m pytest tests -q           # 274 tests, about 15 min
```

## Running

Each driver resumes where it stopped (rows already in `Result/` are skipped), so delete a
`Result/` file to recompute it. The commands that produced the published results:

```bash
python E1_synthesis/run.py A,B,C,D
python E2_index/run.py A,B
python E3_main/run.py 4,5,6,7,8,9,10,11,12,13,14 30 main
python E3_main/run.py 15,16 10 stretch
python E3_main/table6.py
python E4_baselines/run.py sample_dicke,sample_full 4,5,6,7,8,9,10,11,12,13,14 30 aer
python E4_baselines/run.py full_qubit 4,5,6,7,8,9,10 30 aer
python E4_baselines/run.py full_depth 4,5,6,7,8 30 aer
python E4_baselines/run.py bbht 4,5,6,7,8,9,10,11,12 30 aer
python E4_baselines/prototype_hybrid.py E4_baselines/Result/prototype_hybrid.csv 4,5,6,7,8,9,10,11,12,13,14
python E4_baselines/summary.py          # needs E3's run file
python E5_robustness/run.py all 6,8,10,12 10
python E5_robustness/run.py chars 8,9,10,11,12 1
python E5_robustness/summary.py
python E6_calibration/run.py A          # likewise B, C, D; then E6_calibration/figures.py
python E7_noise/run.py A                # then Afig, B; then E7_noise/recheck.py
python E8_example/run.py                # needs E3's query file
python S1_lambda/run.py
python S2_schedules/run.py
python figures/make_figures.py          # writes figures/output/
```

On one Apple M2 (8 cores, 16 GB) the slowest parts are E3 at n = 15–16 (about 1–1.5 h per
graph), BBHT at n = 12 in E4 (about 40 min per graph) and E6 part A (about 9 h).

Memory: the confidence index holds one value per solution count M, so at n = 28
(N = C(28, 14) = 4.0 × 10⁷) E2, S1 and S2 need about 3 GB of RAM. For the same reason the
schedule `base_schedule` (Eq. 21) is implemented for n ≤ 28, the range the paper reports.

## Seeds and determinism

* Every random stream derives from `MASTER_SEED = 20260822` (`gascert/config.py`): graph
  instances via `seeds.graph_seed(n, s)`, Aer sampling via `seeds.sim_seed(n, s, q)`, other
  streams via `seeds.derive(tag, ...)` (SHA-256, independent of Python's hash randomisation).
* Qiskit's transpiler iterates hash-ordered containers, so compiled circuits can differ
  between Python processes. Every driver that builds circuits therefore re-executes itself
  with `PYTHONHASHSEED=0` (`gascert.env.ensure_hashseed`); the scripts that only read results
  or evaluate the index do not need to.
* Measurement outcomes come from Aer with fixed seeds, so the query sequence, the certificate
  and every resource count are reproducible; only wall-clock times differ between runs.

## Results

`*/Result/*.csv` are the results reported in the paper. Column names follow the drivers;
`gamma` is the confidence index γ_t and `log10_lambda` is log₁₀ Λ*_t (Eq. 14).

### Reproducing the results

Rerunning a driver on the same software versions reproduces its result file exactly, apart from
the wall-clock columns (`time_sec`, `sec_*`, and `t` in the summaries). On another platform the
decisions, certificates, query counts and resource counts are identical; floating-point columns
(probabilities, log-likelihoods) can differ in the last one or two digits because the numerical
libraries differ.

## License

MIT; see `LICENSE`.
