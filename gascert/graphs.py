"""Instance generators and classical ground truth.

Bitstring convention: Qiskit prints classical bit 0 rightmost and node i is measured
into classical bit i, so ``bitstring[::-1][i]`` is node i's side.
"""
import itertools
import math
import random

import networkx as nx


# ----------------------------------------------------------------------------- generators
def random_weighted_graph(n, p, wmin, wmax, seed):
    """Connected Erdos-Renyi graph with integer weights, fully determined by `seed`. [legacy]"""
    r = random.Random(seed)
    while True:
        G = nx.gnp_random_graph(n, p, seed=r.randint(0, 10**9))
        if nx.is_connected(G):
            break
    for u, v in G.edges():
        G[u][v]["weight"] = r.randint(wmin, wmax)
    return G


def characteristic_graph(fam, n, weight=1):
    """K = complete, S = star, P = path, unit weights. [legacy]"""
    if fam == 'K':
        G = nx.complete_graph(n)
    elif fam == 'S':
        G = nx.star_graph(n - 1)
    elif fam == 'P':
        G = nx.path_graph(n)
    else:
        raise ValueError(f"unknown family {fam!r}")
    assert G.number_of_nodes() == n
    nx.set_edge_attributes(G, weight, 'weight')
    return G


# ----------------------------------------------------------------------------- objective
def calculate_cut_weight(G, bitstring):
    """Cut weight of a Qiskit-ordered bitstring. [legacy]"""
    bits = bitstring[::-1]
    return sum(d.get('weight', 1) for u, v, d in G.edges(data=True) if bits[u] != bits[v])


def is_exact_half(bitstring, half):
    return bitstring.count('1') == half


def brute_force_half_weights(G, half):
    """Ground truth over exactly-half partitions -> (min_weight, {state: weight}). [legacy]"""
    n = G.number_of_nodes()
    lookup = {}
    for bits in itertools.product('01', repeat=n):
        s = ''.join(bits)
        if s.count('1') == half:
            lookup[s] = calculate_cut_weight(G, s)
    return min(lookup.values()), lookup


def count_marked(lookup, pivot):
    """M = number of feasible states the oracle marks at this pivot (W < pivot)."""
    return sum(1 for w in lookup.values() if w < pivot)


def graph_key(G):
    return tuple(sorted((min(u, v), max(u, v), d.get('weight', 1))
                        for u, v, d in G.edges(data=True)))


def total_weight(G):
    return int(sum(d.get('weight', 1) for _, _, d in G.edges(data=True)))


def half_of(n):
    return math.ceil(n / 2)


# ----------------------------------------------------------------------------- E5 families
# One-factor-at-a-time robustness grid (Section VI-E). Base = Erdos-Renyi p = 0.5, weights U{1..5};
# each family changes exactly one factor. Every generator is deterministic in `seed` and
# returns a connected graph on n nodes (resampling the structure if needed).
E5_FAMILIES = {
    # name        (structure, structure param, weight law)
    'base':      ('er', 0.5, 'u5'),
    'p0.2':      ('er', 0.2, 'u5'),
    'p0.8':      ('er', 0.8, 'u5'),
    'w_unit':    ('er', 0.5, 'unit'),
    'w_u100':    ('er', 0.5, 'u100'),
    'w_pow2':    ('er', 0.5, 'pow2'),
    'reg3':      ('reg3', None, 'u5'),
    'sbm':       ('sbm', (0.7, 0.1), 'u5'),
    'ladder':    ('ladder', None, 'u5'),
}


def _weight(r, law):
    if law == 'u5':
        return r.randint(1, 5)
    if law == 'unit':
        return 1
    if law == 'u100':
        return r.randint(1, 100)
    if law == 'pow2':                       # heavy tailed: 2^k, k ~ U{0..6} -> 1..64
        return 2 ** r.randint(0, 6)
    raise ValueError(law)


def family_graph(family, n, seed):
    """Graph of an E5 family -> (G, attempts). 'base' with seed = graph_seed(n, s) is exactly
    the Table 6 instance (same generator as random_weighted_graph)."""
    struct, par, law = E5_FAMILIES[family]
    r = random.Random(seed)
    attempts = 0
    while True:
        attempts += 1
        sub = r.randint(0, 10**9)
        if struct == 'er':
            G = nx.gnp_random_graph(n, par, seed=sub)
        elif struct == 'reg3':
            G = nx.random_regular_graph(3, n, seed=sub)
        elif struct == 'sbm':
            h = n // 2
            G = nx.stochastic_block_model([h, n - h], [[par[0], par[1]], [par[1], par[0]]],
                                          seed=sub)
            G = nx.Graph(G)                 # drop block metadata
        elif struct == 'ladder':
            if n % 2:
                raise ValueError(f'ladder family needs even n (got n = {n})')
            G = nx.convert_node_labels_to_integers(nx.ladder_graph(n // 2))
        else:
            raise ValueError(struct)
        if nx.is_connected(G):
            break
    if G.number_of_nodes() != n:
        raise ValueError(f'{struct} generator returned {G.number_of_nodes()} vertices, expected {n}')
    if struct in ('sbm', 'ladder'):
        # structured generators label vertices by block/rail; x_0 (first ceil(n/2) vertices)
        # would then coincide with the planted cut. Random relabelling removes that bias.
        G = permute_labels(G, r)
    for u, v in G.edges():
        G[u][v]['weight'] = _weight(r, law)
    return G, attempts


def permute_labels(G, r):
    """Relabel the vertices of G by a random permutation drawn from random.Random r."""
    perm = list(G.nodes())
    r.shuffle(perm)
    return nx.relabel_nodes(G, dict(zip(G.nodes(), perm)), copy=True)
