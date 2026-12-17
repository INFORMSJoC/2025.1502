"""Penalty coefficients for the QUBO and R-QUBO reformulations of max k-cut.

For vertex v, d_v^+ is the sum of the positive edge weights at v and d_v^- the
sum of the negative ones (so d_v^- <= 0). The tight functions return the
per-vertex thresholds of Theorems 1 and 2; the theorems guarantee exactness
for penalties strictly greater than these values.
"""
import numpy as np


def _degree_split(graph, v):
    weights = [graph.edges[v, u]["weight"] for u in graph.neighbors(v)]
    dv_plus = sum(w for w in weights if w > 0)
    dv_minus = sum(w for w in weights if w <= 0)
    return dv_plus, dv_minus


def _naive_penalty(graph, k):
    """max{n/k, k m} for every vertex (eq. 6), with m the number of edges."""
    num_nodes = graph.number_of_nodes()
    return max(num_nodes / k, k * graph.number_of_edges()) * np.ones(num_nodes)


# Penalties for the BQO constraints
# ==============================================================================
def tight_qubo_penalty(graph, k):
    """Theorem 1 threshold for the QUBO: c_v = max{d_v^+ / k, -3/2 d_v^-}.

    The QUBO is exact for penalties strictly greater than these values.
    """
    c = np.zeros(graph.number_of_nodes())
    for v in graph.nodes():
        dv_plus, dv_minus = _degree_split(graph, v)
        c[v] = max(dv_plus / k, -1.5 * dv_minus)
    return c


def conjectured_qubo_penalty(graph, k):
    """Conjecture 1 threshold for the QUBO: c_v = max{d_v^+ / k, -1/2 d_v^-}."""
    c = np.zeros(graph.number_of_nodes())
    for v in graph.nodes():
        dv_plus, dv_minus = _degree_split(graph, v)
        c[v] = max(dv_plus / k, -0.5 * dv_minus)
    return c


def naive_qubo_penalty(graph, k):
    """Naive QUBO penalty max{n/k, k m} for every vertex (eq. 6)."""
    return _naive_penalty(graph, k)


def interpolated_qubo_penalty(graph, k, t):
    """
    Interpolated penalty function between tight and naive penalties.
    t = 0 -> tight penalty
    t = 1 -> naive penalty
    """
    if t < 0 or t > 1:
        raise ValueError("t must be between 0 and 1.")

    tight_pen = tight_qubo_penalty(graph, k)
    naive_pen = naive_qubo_penalty(graph, k)

    return (1 - t) * tight_pen + t * naive_pen


# Penalties for the R-BQO constraints
# ==============================================================================
def tight_rqubo_penalty(graph, k):
    """Theorem 2 threshold for the R-QUBO: c_v = d_v^+ - 2 d_v^-.

    The R-QUBO is exact for penalties strictly greater than these values.
    """
    c = np.zeros(graph.number_of_nodes())
    for v in graph.nodes():
        dv_plus, dv_minus = _degree_split(graph, v)
        c[v] = dv_plus - 2 * dv_minus
    return c


def conjectured_rqubo_penalty(graph, k):
    """Conjecture 2 threshold for the R-QUBO: c_v = d_v^+ - d_v^-."""
    c = np.zeros(graph.number_of_nodes())
    for v in graph.nodes():
        dv_plus, dv_minus = _degree_split(graph, v)
        c[v] = dv_plus - dv_minus
    return c


def naive_rqubo_penalty(graph, k):
    """Naive R-QUBO penalty max{n/k, k m} for every vertex (eq. 6)."""
    return _naive_penalty(graph, k)


def interpolated_rqubo_penalty(graph, k, t):
    '''
    Interpolated penalty function between tight and naive R-BQO penalties.
    t = 0 -> tight penalty
    t = 1 -> naive penalty
    '''
    if t < 0 or t > 1:
        raise ValueError("t must be between 0 and 1.")

    tight_pen = tight_rqubo_penalty(graph, k)
    naive_pen = naive_rqubo_penalty(graph, k)

    return (1 - t) * tight_pen + t * naive_pen
