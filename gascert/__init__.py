"""gascert -- shared code for the certified Dicke-subspace GAS experiments.

Modules
-------
config     experiment-wide constants (seeds, defaults)
seeds      every seed derivation in one place
graphs     instance generators, cut weights, brute-force ground truth
circuits   Dicke-subspace query circuit and the two full-space baselines
schedule   delta-tuned Grover schedule
index      confidence index gamma_t
resources  Clifford+T resource estimation
simulate   Aer sampling and exact statevector hit probabilities
algorithm  controllers: certified GAS, BBHT
env        hardware / software provenance written next to every result
io         resumable CSV output

Functions suffixed ``_legacy`` reproduce the code of the first submission of the
manuscript (doubling schedule, index recomputed after every query, Solovay-Kitaev
resource counts). They serve as reference implementations in tests/ and in E2 and
are not used to produce the paper's results.
"""
