"""Clifford+T resource estimation.

`metrics_sk0_legacy` is the submitted methodology (Solovay-Kitaev, recursion degree 0,
~7% operator error per rotation). It is retained only for the regression gate and for
side-by-side comparison; the paper's numbers come from the Ross-Selinger path (E1).
"""
from qiskit import transpile
from qiskit.transpiler import PassManager
from qiskit.transpiler.passes import SolovayKitaev

from .config import CLIFFORD_T_BASIS, TRANSPILE_SEED
from .graphs import graph_key

_SKD0 = None


def t_metrics_from(qc, transpiled):
    ops = transpiled.count_ops()
    t_count = ops.get('t', 0) + ops.get('tdg', 0)
    t_depth = transpiled.depth(filter_function=lambda instr: instr.operation.name in ('t', 'tdg'))
    return {'num_qubits': qc.num_qubits, 'depth': transpiled.depth(),
            't_count': t_count, 't_depth': t_depth}


def metrics_sk0_legacy(qc):
    """transpile -> SolovayKitaev(degree 0) -> transpile to Clifford+T. [legacy]"""
    global _SKD0
    if _SKD0 is None:
        _SKD0 = SolovayKitaev(recursion_degree=0)
    step1 = transpile(qc, basis_gates=['cx', 'h', 's', 'sdg', 'x', 'y', 'z', 'rz', 'ry', 'rx'],
                      optimization_level=1, seed_transpiler=TRANSPILE_SEED)
    step2 = PassManager([_SKD0]).run(step1)
    tr = transpile(step2, basis_gates=CLIFFORD_T_BASIS,
                   optimization_level=1, seed_transpiler=TRANSPILE_SEED)
    return t_metrics_from(qc, tr)


class MetricCache:
    """Caches metrics per (arm, graph, pivot, j, method)."""

    def __init__(self, builder, method=metrics_sk0_legacy, tag='sk0'):
        self.builder, self.method, self.tag = builder, method, tag
        self._c = {}

    def __call__(self, G, pivot, j):
        key = (G.number_of_nodes(), graph_key(G), int(pivot), int(j), self.tag)
        if key not in self._c:
            self._c[key] = self.method(self.builder(G, pivot, j))
        return self._c[key]


# =============================================================================== Ross-Selinger
import math as _math

ROT_BASIS = ['cx', 'h', 's', 'sdg', 't', 'tdg', 'x', 'y', 'z', 'rz']
_GS_CACHE = {}


def _gridsynth(theta, eps):
    """Ross-Selinger (pygridsynth) word for Rz(theta) at operator-norm error <= eps, up to
    global phase. Cached per (theta, eps). Returns (t_count, clifford_count, length)."""
    key = (round(theta, 15), eps)
    if key not in _GS_CACHE:
        import mpmath
        from pygridsynth.gridsynth import gridsynth_gates
        word = gridsynth_gates(theta=mpmath.mpf(repr(theta)), epsilon=mpmath.mpf(repr(eps)),
                               up_to_phase=True)
        g = word.replace('W', '')           # W = global phase omega, not a gate
        _GS_CACHE[key] = (g.count('T'), len(g) - g.count('T'), len(g), word)
    return _GS_CACHE[key][:3]


def _clifford_t_rz(theta, tol=1e-9):
    """Exact Clifford+T cost of Rz at a multiple of pi/4: (t_count, length), else None."""
    k = theta / (_math.pi / 4)
    if abs(k - round(k)) > tol:
        return None
    k = int(round(k)) % 8
    # Rz(k pi/4) = T^k up to phase: k odd -> one T/Tdg (+ S/Z/Sdg); k even -> S, Z or Sdg (or I)
    table = {0: (0, 0), 1: (1, 1), 2: (0, 1), 3: (1, 2), 4: (0, 1), 5: (1, 2), 6: (0, 1), 7: (1, 1)}
    return table[k]


def rotation_compiled(qc):
    """Transpile to Clifford + rz (seeded) -- the circuit whose rotations get synthesized."""
    return transpile(qc, basis_gates=ROT_BASIS, optimization_level=1,
                     seed_transpiler=TRANSPILE_SEED)


def metrics_gridsynth(qc, eps_rot, compiled=None):
    """Clifford+T resources with every non-Clifford Rz synthesized by Ross-Selinger at
    per-rotation operator-norm error eps_rot.

    Depth, T-count and T-depth are computed exactly as if each rz were replaced by its
    gate word (a word acts on one qubit, so it adds its length to that qubit's depth and its
    T-count to that qubit's T-depth); barriers add no depth but synchronise, as in Qiskit.
    Returns also the number R of synthesized rotations, so that the circuit-level error is
    at most R * eps_rot (triangle inequality, errors up to global phase)."""
    tr = compiled if compiled is not None else rotation_compiled(qc)
    qidx = {q: i for i, q in enumerate(tr.qubits)}
    cidx = {c: i for i, c in enumerate(tr.clbits)}
    d = [0] * (len(qidx) + len(cidx))       # clbits participate in depth like Qiskit does
    td = [0] * len(qidx)
    off = len(qidx)
    t_count = rotations = 0
    for inst in tr.data:
        name = inst.operation.name
        qs = [qidx[q] for q in inst.qubits]
        cs = [off + cidx[c] for c in inst.clbits]
        if name == 'barrier':        # adds no depth but synchronises its qubits (Qiskit semantics)
            lvl = max(d[i] for i in qs)
            tl = max(td[i] for i in qs)
            for i in qs:
                d[i], td[i] = lvl, tl
            continue
        if name == 'rz':
            theta = float(inst.operation.params[0])
            ex = _clifford_t_rz(theta)
            if ex is not None:
                tc, length = ex
            else:
                tc, _, length = _gridsynth(theta, eps_rot)
                rotations += 1
            q = qs[0]
            if length:
                d[q] += length
            td[q] += tc
            t_count += tc
            continue
        lvl = max(d[i] for i in qs + cs) + 1
        for i in qs + cs:
            d[i] = lvl
        tl = max(td[i] for i in qs) + (1 if name in ('t', 'tdg') else 0)
        for i in qs:
            td[i] = tl
        if name in ('t', 'tdg'):
            t_count += 1
    return {'num_qubits': qc.num_qubits, 'depth': max(d) if d else 0, 't_count': t_count,
            't_depth': max(td) if td else 0, 'rotations': rotations, 'eps_rot': eps_rot,
            'eps_circuit': rotations * eps_rot}


def gridsynth_word(theta, eps):
    _gridsynth(theta, eps)
    return _GS_CACHE[(round(theta, 15), eps)][3]
