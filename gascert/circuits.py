"""Query circuits, ported verbatim from the submitted notebooks.

dicke_query                 proposed arm (Dicke init + k subspace Grover iterations)
fullspace_query_qubit_opt   full 2^n baseline, shared counter (6 arithmetic passes)
fullspace_query_depth_opt   full 2^n baseline, separate counters (4 arithmetic passes)

All three take (G, pivot, k) and mark exactly {x : |x| = ceil(n/2) and W(x) < pivot}.
"""
import math

import networkx as nx
import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit.circuit.library import RYGate


# ============================================================================ proposed arm
def dicke_state(n, k):
    """Dicke state |D^n_k> via the SCS construction (Baertschi-Eidenbenz)."""
    qr = QuantumRegister(n)
    qc = QuantumCircuit(qr, name=f"Dicke({n},{k})")
    for i in range(n - k, n):
        qc.x(i)

    def apply_scs(circuit, qubits, n_val, k_val):
        circuit.cx(qubits[-2], qubits[-1])
        theta_i = 2 * np.arccos(np.sqrt(1 / n_val))
        circuit.append(RYGate(theta_i).control(1), [qubits[-1], qubits[-2]])
        circuit.cx(qubits[-2], qubits[-1])
        for l in range(2, k_val + 1):
            c1, c2, tg = qubits[-l - 1], qubits[-l], qubits[-1]
            circuit.cx(c1, tg)
            theta_ii = 2 * np.arccos(np.sqrt(l / n_val))
            circuit.append(RYGate(theta_ii).control(2), [tg, c2, c1])
            circuit.cx(c1, tg)

    for l in range(n, k, -1):
        apply_scs(qc, list(range(l - k - 1, l)), l, k)
    for l in range(k, 1, -1):
        apply_scs(qc, list(range(0, l)), l, l - 1)
    return qc.to_gate()


def edge_counter_gate(num_nodes, num_counter_qubits, num_ancilla, edges):
    """In-place two's-complement cut accumulator."""
    q_node = QuantumRegister(num_nodes, 'node')
    q_counter = QuantumRegister(num_counter_qubits, 'counter')
    q_ancilla = QuantumRegister(num_ancilla, 'ancilla')
    qc = QuantumCircuit(q_node, q_counter, q_ancilla, name="Edge_Counter")
    full_counter = list(q_counter) + list(q_ancilla)
    total_bits = len(full_counter)
    for (u, v, weight) in edges:
        bw = bin(int(weight["weight"]))[2:]
        for index, binary in enumerate(bw):
            if binary == "1":
                base_pos = len(bw) - 1 - index
                for i in range(total_bits - base_pos - 1):
                    tgt = total_bits - 1 - i
                    ctrl = full_counter[base_pos:tgt]
                    qc.mcx([q_node[u]] + ctrl, full_counter[tgt])
                    qc.mcx([q_node[v]] + ctrl, full_counter[tgt])
                qc.cx(q_node[u], full_counter[base_pos])
                qc.cx(q_node[v], full_counter[base_pos])
    return qc.to_gate()


def dicke_diffuser(n, dicke_gate):
    """Subspace-confined diffuser U_D (2|0><0| - I) U_D^dag.
    (The submitted code took an unused third argument; dropped.)"""
    qc = QuantumCircuit(n)
    qc.append(dicke_gate.inverse(), range(n))
    qc.x(range(n))
    qc.h(n - 1)
    qc.mcx(list(range(n - 1)), n - 1)
    qc.h(n - 1)
    qc.x(range(n))
    qc.append(dicke_gate, range(n))
    return qc.to_gate()


def _ensure_weights(G):
    if "weight" not in list(G.edges(data=True))[0][2]:
        nx.set_edge_attributes(G, 1, "weight")


def dicke_query(G, pivot, k, measure=True):
    """One query circuit: Dicke init + k Grover iterations (+ measure).
    Formerly `graph_bipartition_with_edge(G, minimum_edge, k)`; the second argument
    always was the pivot B, renamed accordingly."""
    _ensure_weights(G)
    node_num = G.number_of_nodes()
    edge = G.edges(data=True)
    edge_weight = int(sum(d["weight"] for _, _, d in G.edges(data=True)))
    half = math.ceil(node_num / 2)
    edge_counter = len(bin(edge_weight)[2:])
    k_pivot = (2**(edge_counter + 1)) - pivot
    pivot_binary = bin(k_pivot)[2:]

    q_node = QuantumRegister(node_num, "node")
    q_counter = QuantumRegister(edge_counter, "edge_counter")
    q_ancilla = QuantumRegister(1, "comparator_ancilla")
    q_feasible = QuantumRegister(1, "feasible")
    classical = ClassicalRegister(node_num, "Classical")
    qc = QuantumCircuit(q_node, q_counter, q_ancilla, q_feasible, classical)

    dicke_gate = dicke_state(node_num, half)
    counter_gate = edge_counter_gate(node_num, edge_counter, 1, edge)
    diffuser = dicke_diffuser(node_num, dicke_gate)

    qc.append(dicke_gate, q_node)
    full_counter = list(q_counter) + list(q_ancilla)
    for i, num in enumerate(pivot_binary[::-1]):
        if num == "1":
            qc.x(full_counter[i])
    qc.x(q_feasible)
    qc.h(q_feasible)
    qc.barrier()

    for _ in range(k):
        qc.append(counter_gate, list(q_node) + list(q_counter) + list(q_ancilla))
        qc.barrier()
        qc.cx(q_ancilla, q_feasible)
        qc.barrier()
        qc.append(counter_gate.inverse(), list(q_node) + list(q_counter) + list(q_ancilla))
        qc.barrier()
        qc.append(diffuser, q_node)
        qc.barrier()

    if measure:
        qc.measure(q_node, classical)
    return qc


# ============================================================================ full-space baselines
def node_counter_gate(num_nodes, num_counter_qubits, num_ancilla):
    q_node = QuantumRegister(num_nodes, 'node')
    q_counter = QuantumRegister(num_counter_qubits, 'counter')
    q_ancilla = QuantumRegister(num_ancilla, 'ancilla')
    qc = QuantumCircuit(q_node, q_counter, q_ancilla, name="Node_Counter")
    for i in range(num_nodes):
        for j in range(num_counter_qubits):
            control_qubits = [q_node[i]] + list(q_counter[:num_counter_qubits - j - 1])
            target_qubit = [q_counter[num_counter_qubits - j - 1]]
            qc.mcx(control_qubits, target_qubit)
    for i in range(num_counter_qubits):
        qc.cx(q_counter[i], q_ancilla[i])
        qc.x(q_ancilla[i])
    return qc.to_gate()


def edge_counter_gate_baseline(num_nodes, num_counter_qubits, num_ancilla, edges, pivot):
    q_node = QuantumRegister(num_nodes, 'node')
    q_counter = QuantumRegister(num_counter_qubits, 'counter')
    q_ancilla = QuantumRegister(num_ancilla, 'ancilla')
    qc = QuantumCircuit(q_node, q_counter, q_ancilla, name="Edge_Counter")
    full_counter = list(q_counter) + list(q_ancilla)
    total_bits = len(full_counter)
    for i, num in enumerate(pivot[::-1]):
        if num == "1":
            qc.x(full_counter[i])
    for (u, v, weight) in edges:
        bin_weight = bin(int(weight["weight"]))[2:]
        bit_length = len(bin_weight)
        for index, binary in enumerate(bin_weight):
            if binary == "1":
                base_pos = bit_length - 1 - index
                for i in range(total_bits - base_pos - 1):
                    target_idx = total_bits - 1 - i
                    control_qubits = full_counter[base_pos:target_idx]
                    qc.mcx([q_node[u]] + control_qubits, full_counter[target_idx])
                    qc.mcx([q_node[v]] + control_qubits, full_counter[target_idx])
                qc.cx(q_node[u], full_counter[base_pos])
                qc.cx(q_node[v], full_counter[base_pos])
    return qc.to_gate()


def standard_diffuser(n):
    qc = QuantumCircuit(n)
    qc.h(range(n))
    qc.x(range(n))
    qc.h(n - 1)
    qc.mcx(list(range(n - 1)), n - 1)
    qc.h(n - 1)
    qc.x(range(n))
    qc.h(range(n))
    return qc.to_gate(label="Diffuser")


def _baseline_sizes(G, pivot):
    _ensure_weights(G)
    node_num = G.number_of_nodes()
    edge_weight = int(sum(d["weight"] for _, _, d in G.edges(data=True)))
    half = math.ceil(node_num / 2)
    node_counter = len(bin(node_num)[2:])
    edge_counter = len(bin(edge_weight)[2:])
    pivot_binary = bin((2**(edge_counter + 1)) - pivot)[2:]
    return node_num, half, node_counter, edge_counter, pivot_binary


def fullspace_query_qubit_opt(G, pivot, k, measure=True):
    """Full-space baseline, shared counter register (qubit-optimised). [verbatim]"""
    node_num, half, node_counter, edge_counter, pivot_binary = _baseline_sizes(G, pivot)
    edge = G.edges(data=True)
    bin_half = bin(half)[2:]
    counter = max(node_counter, edge_counter)

    q_node = QuantumRegister(node_num, "node")
    q_counter = QuantumRegister(counter, "counter")
    q_node_ancilla = QuantumRegister(node_counter, "node_comparater_ancilla")
    q_edge_ancilla = QuantumRegister(1, "edge_comparator_ancilla")
    q_node_feasible = QuantumRegister(1, "node_feasible")
    q_edge_feasible = QuantumRegister(1, "edge_feasible")
    q_feasible = QuantumRegister(1, "feasible")
    classical = ClassicalRegister(node_num, "Classical")
    qc = QuantumCircuit(q_node, q_counter, q_edge_ancilla, q_node_ancilla, q_node_feasible,
                        q_edge_feasible, q_feasible, classical)

    n_counter_gate = node_counter_gate(node_num, node_counter, node_counter)
    e_counter_gate = edge_counter_gate_baseline(node_num, edge_counter, 1, edge, pivot_binary)
    diffuser = standard_diffuser(node_num)
    nc_q = list(q_node) + list(q_counter)[:node_counter] + list(q_node_ancilla)
    ec_q = list(q_node) + list(q_counter)[:edge_counter] + list(q_edge_ancilla)

    qc.h(q_node)
    for i, num in enumerate(bin_half[::-1]):
        if num == "1":
            qc.x(q_node_ancilla[i])
    qc.x(q_feasible)
    qc.h(q_feasible)
    qc.barrier()

    for _ in range(k):
        qc.append(n_counter_gate, nc_q); qc.barrier()
        qc.mcx(q_node_ancilla, q_node_feasible); qc.barrier()
        qc.append(n_counter_gate.inverse(), nc_q); qc.barrier()
        qc.append(e_counter_gate, ec_q); qc.barrier()
        qc.cx(q_edge_ancilla, q_edge_feasible); qc.barrier()
        qc.mcx(list(q_node_feasible) + list(q_edge_feasible), q_feasible); qc.barrier()
        qc.cx(q_edge_ancilla, q_edge_feasible); qc.barrier()
        qc.append(e_counter_gate.inverse(), ec_q); qc.barrier()
        qc.append(n_counter_gate, nc_q); qc.barrier()
        qc.mcx(q_node_ancilla, q_node_feasible); qc.barrier()
        qc.append(n_counter_gate.inverse(), nc_q); qc.barrier()
        qc.append(diffuser, q_node); qc.barrier()

    if measure:
        qc.measure(q_node, classical)
    return qc


def fullspace_query_depth_opt(G, pivot, k, measure=True):
    """Full-space baseline, separate node/edge counters (depth-optimised). [verbatim]"""
    node_num, half, node_counter, edge_counter, pivot_binary = _baseline_sizes(G, pivot)
    edge = G.edges(data=True)
    bin_half = bin(half)[2:]

    q_node = QuantumRegister(node_num, "node")
    q_node_counter = QuantumRegister(node_counter, "node_counter")
    q_node_ancilla = QuantumRegister(node_counter, "node_comparater_ancilla")
    q_edge_counter = QuantumRegister(edge_counter, "edge_counter")
    q_edge_ancilla = QuantumRegister(1, "edge_comparator_ancilla")
    q_node_feasible = QuantumRegister(1, "node_feasible")
    q_edge_feasible = QuantumRegister(1, "edge_feasible")
    q_feasible = QuantumRegister(1, "feasible")
    classical = ClassicalRegister(node_num, "Classical")
    qc = QuantumCircuit(q_node, q_node_counter, q_node_ancilla, q_node_feasible, q_edge_counter,
                        q_edge_ancilla, q_edge_feasible, q_feasible, classical)

    n_counter_gate = node_counter_gate(node_num, node_counter, node_counter)
    e_counter_gate = edge_counter_gate_baseline(node_num, edge_counter, 1, edge, pivot_binary)
    diffuser = standard_diffuser(node_num)
    nc_q = list(q_node) + list(q_node_counter) + list(q_node_ancilla)
    ec_q = list(q_node) + list(q_edge_counter) + list(q_edge_ancilla)

    qc.h(q_node)
    for i, num in enumerate(bin_half[::-1]):
        if num == "1":
            qc.x(q_node_ancilla[i])
    qc.x(q_feasible)
    qc.h(q_feasible)
    qc.barrier()

    for _ in range(k):
        qc.append(n_counter_gate, nc_q); qc.barrier()
        qc.mcx(q_node_ancilla, q_node_feasible); qc.barrier()
        qc.append(e_counter_gate, ec_q); qc.barrier()
        qc.cx(q_edge_ancilla, q_edge_feasible); qc.barrier()
        qc.mcx(list(q_node_feasible) + list(q_edge_feasible), q_feasible); qc.barrier()
        qc.cx(q_edge_ancilla, q_edge_feasible); qc.barrier()
        qc.append(e_counter_gate.inverse(), ec_q); qc.barrier()
        qc.mcx(q_node_ancilla, q_node_feasible); qc.barrier()
        qc.append(n_counter_gate.inverse(), nc_q); qc.barrier()
        qc.append(diffuser, q_node); qc.barrier()

    if measure:
        qc.measure(q_node, classical)
    return qc


ARMS = {
    'proposed': dicke_query,
    'qubit_optimized': fullspace_query_qubit_opt,
    'depth_optimized': fullspace_query_depth_opt,
}


def uniform_query(G, pivot, k, measure=True):
    """Sampling-only full-space query (k must be 0): H on the n node qubits, measure.
    Equal in distribution to any full-space arm at k = 0 (ancillas are idle), but without the
    ancilla register, so it stays simulable at n = 14 (n instead of ~30 qubits). Clifford only."""
    if k != 0:
        raise ValueError("uniform_query is the j = 0 (sampling-only) query")
    n = G.number_of_nodes()
    q = QuantumRegister(n, "node")
    c = ClassicalRegister(n, "Classical")
    qc = QuantumCircuit(q, c)
    qc.h(q)
    if measure:
        qc.measure(q, c)
    return qc
