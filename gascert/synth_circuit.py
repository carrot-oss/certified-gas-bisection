"""Explicit Clifford+T circuit: every rz of the Clifford+rz transpilation replaced by its
Ross-Selinger word (E6 part C: measure the synthesis error instead of bounding it)."""
import math

import numpy as np
from qiskit import QuantumCircuit

from .resources import _clifford_t_rz, gridsynth_word, rotation_compiled

_GATE = {'H': 'h', 'T': 't', 'S': 's', 'X': 'x', 'Y': 'y', 'Z': 'z'}


def word_circuit(word):
    """1-qubit circuit for a gridsynth word. Words are operator products (leftmost acts last),
    so letters are applied right to left; 'W' (global phase) is dropped."""
    qc = QuantumCircuit(1)
    for ch in reversed(word):
        if ch == 'W':
            continue
        getattr(qc, _GATE[ch])(0)
    return qc


def _pi4_circuit(theta):
    """Rz(k pi/4) up to global phase as T^k (exact)."""
    k = int(round(theta / (math.pi / 4))) % 8
    qc = QuantumCircuit(1)
    for _ in range(k):
        qc.t(0)
    return qc


def clifford_t_circuit(qc, eps):
    """Return (circuit in {Clifford, T}, number of synthesized rotations)."""
    tr = rotation_compiled(qc)
    out = QuantumCircuit(*tr.qregs, *tr.cregs)
    R = 0
    cache = {}
    for inst in tr.data:
        op = inst.operation
        if op.name == 'rz':
            th = float(op.params[0])
            key = round(th, 15)
            if key not in cache:
                if _clifford_t_rz(th) is not None:
                    cache[key] = (_pi4_circuit(th), False)
                else:
                    cache[key] = (word_circuit(gridsynth_word(th, eps)), True)
            sub, synth = cache[key]
            R += synth
            out.compose(sub, qubits=list(inst.qubits), inplace=True)
        else:
            out.append(op, inst.qubits, inst.clbits)
    return out, R


def phase_distance(U, V):
    """min_phi ||U - e^{i phi} V||_op for 2x2 unitaries."""
    tr = np.trace(V.conj().T @ U)
    ph = tr / abs(tr) if abs(tr) > 0 else 1.0
    return float(np.linalg.norm(U - ph * V, 2))
