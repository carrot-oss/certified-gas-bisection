"""Experiment-wide constants."""

MASTER_SEED = 20260822          # single root of all randomness
TRANSPILE_SEED = 12345          # pins Qiskit's transpiler

DELTA = 0.01
SHOTS = 1024
EDGE_PROB = 0.5
WEIGHT_MIN, WEIGHT_MAX = 1, 5
MAX_QUERIES_LEGACY = 60
BBHT_LAMBDA = 1.2

CLIFFORD_T_BASIS = ['h', 's', 'sdg', 't', 'tdg', 'x', 'y', 'z', 'cx']

# Synthesis operating point (E1, Section V-A): tolerance kappa = 1 % on the
# false-certification bound at every decision step -> per-rotation Ross-Selinger precision
EPS_ROT = 1e-9
