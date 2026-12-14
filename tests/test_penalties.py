import json
from pathlib import Path

import networkx as nx
import numpy as np
import pytest

from max_k_cut.penalties import (
    conjectured_qubo_penalty,
    conjectured_rqubo_penalty,
    interpolated_qubo_penalty,
    interpolated_rqubo_penalty,
    naive_qubo_penalty,
    naive_rqubo_penalty,
    tight_qubo_penalty,
    tight_rqubo_penalty,
)

INSTANCES = Path(__file__).resolve().parents[1] / "data" / "instances"


def load_instance(i):
    rec = json.loads((INSTANCES / f"graph_{i:02d}.json").read_text())
    G = nx.Graph()
    G.add_nodes_from(range(rec["num_nodes"]))
    G.add_weighted_edges_from(rec["edges"])
    return G, rec["k"]


def mixed_sign_graph():
    # d+ and d- per vertex: 0: (4, -2), 1: (3, 0), 2: (1, -2), 3: (0, 0), 4: (0, -4).
    G = nx.Graph()
    G.add_nodes_from(range(5))
    G.add_weighted_edges_from([(0, 1, 3), (0, 2, 1), (2, 4, -2), (0, 4, -2)])
    return G


@pytest.mark.parametrize("penalty", [naive_qubo_penalty, naive_rqubo_penalty])
@pytest.mark.parametrize("graph_index, expected", [(6, 24), (9, 27)])
def test_naive_penalty_is_max_of_n_over_k_and_k_times_m(penalty, graph_index, expected):
    G, k = load_instance(graph_index)
    assert G.number_of_edges() * k == expected
    np.testing.assert_allclose(penalty(G, k), expected * np.ones(G.number_of_nodes()))


@pytest.mark.parametrize("penalty", [naive_qubo_penalty, naive_rqubo_penalty])
def test_naive_penalty_uses_n_over_k_when_larger(penalty):
    G = nx.Graph()
    G.add_nodes_from(range(9))
    G.add_edge(0, 1, weight=1)
    np.testing.assert_allclose(penalty(G, 2), 4.5 * np.ones(9))


def test_tight_qubo_penalty_is_theorem_1():
    G = mixed_sign_graph()
    k = 3
    # Theorem 1: max{d+/k, -3/2 d-}
    expected = [max(4 / k, 3.0), max(3 / k, 0.0), max(1 / k, 3.0), 0.0, max(0.0, 6.0)]
    np.testing.assert_allclose(tight_qubo_penalty(G, k), expected)


def test_tight_rqubo_penalty_is_theorem_2():
    G = mixed_sign_graph()
    # Theorem 2: d+ - 2 d-
    expected = [4 + 4, 3, 1 + 4, 0, 8]
    np.testing.assert_allclose(tight_rqubo_penalty(G, 3), expected)


def test_conjectured_penalties_keep_old_forms():
    G = mixed_sign_graph()
    k = 3
    np.testing.assert_allclose(
        conjectured_qubo_penalty(G, k),
        [max(4 / k, 1.0), 1.0, max(1 / k, 1.0), 0.0, 2.0])
    np.testing.assert_allclose(conjectured_rqubo_penalty(G, k), [6, 3, 3, 0, 4])


@pytest.mark.parametrize("graph_index", range(10))
def test_positive_weights_tight_penalties_unchanged(graph_index):
    # With d- = 0 the theorem and conjecture forms agree, so the t = 0 results stand.
    G, k = load_instance(graph_index)
    np.testing.assert_allclose(tight_qubo_penalty(G, k), conjectured_qubo_penalty(G, k))
    np.testing.assert_allclose(tight_rqubo_penalty(G, k), conjectured_rqubo_penalty(G, k))


def test_interpolation_endpoints():
    G, k = load_instance(6)
    np.testing.assert_allclose(interpolated_qubo_penalty(G, k, 0), tight_qubo_penalty(G, k))
    np.testing.assert_allclose(interpolated_qubo_penalty(G, k, 1), naive_qubo_penalty(G, k))
    np.testing.assert_allclose(interpolated_rqubo_penalty(G, k, 0.5),
                               0.5 * tight_rqubo_penalty(G, k) + 0.5 * naive_rqubo_penalty(G, k))
