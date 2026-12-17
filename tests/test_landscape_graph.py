import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_landscape_graph_is_the_four_vertex_graph_of_figure_7():
    rec = json.loads((ROOT / "data" / "instances" / "landscape_graph.json").read_text())
    assert rec["num_nodes"] == 4 and rec["k"] == 3
    edges = {(min(u, v), max(u, v)): w for u, v, w in rec["edges"]}
    # Outer triangle of weight M = 5, spokes to vertex 3 of weight 1.
    assert edges == {(0, 1): 5, (1, 2): 5, (0, 2): 5, (0, 3): 1, (1, 3): 1, (2, 3): 1}
