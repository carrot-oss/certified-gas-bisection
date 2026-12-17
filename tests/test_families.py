import networkx as nx
import pytest

from gascert import seeds
from gascert.config import EDGE_PROB, WEIGHT_MAX, WEIGHT_MIN
from gascert.graphs import E5_FAMILIES, family_graph, graph_key, random_weighted_graph


@pytest.mark.parametrize('fam', list(E5_FAMILIES))
@pytest.mark.parametrize('n', [6, 8, 10, 12])
def test_family_connected_and_deterministic(fam, n):
    G, _ = family_graph(fam, n, 123 + n)
    H, _ = family_graph(fam, n, 123 + n)
    assert G.number_of_nodes() == n and nx.is_connected(G)
    assert graph_key(G) == graph_key(H)
    assert all(d['weight'] >= 1 for *_, d in G.edges(data=True))


def test_base_family_is_table6_instance():
    for n in (6, 10):
        for s in range(3):
            G, _ = family_graph('base', n, seeds.graph_seed(n, s))
            H = random_weighted_graph(n, EDGE_PROB, WEIGHT_MIN, WEIGHT_MAX, seeds.graph_seed(n, s))
            assert graph_key(G) == graph_key(H)


def test_family_properties():
    G, _ = family_graph('reg3', 10, 1)
    assert all(d == 3 for _, d in G.degree())
    G, _ = family_graph('ladder', 8, 1)
    assert G.number_of_edges() == 3 * 8 // 2 - 2
    G, _ = family_graph('w_unit', 8, 1)
    assert {d['weight'] for *_, d in G.edges(data=True)} == {1}
    G, _ = family_graph('w_pow2', 12, 1)
    assert {d['weight'] for *_, d in G.edges(data=True)} <= {1, 2, 4, 8, 16, 32, 64}
