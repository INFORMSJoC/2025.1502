import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "generate_instances", ROOT / "scripts" / "generate_instances.py")
generate_instances = importlib.util.module_from_spec(spec)
spec.loader.exec_module(generate_instances)


def test_instance_matches_stored_format():
    rec = generate_instances.draw_instance(
        instance=0, num_nodes=5, k=3, edge_probability=0.5, heavy_weight=10, seed=1)
    stored = json.loads((ROOT / "data" / "instances" / "graph_00.json").read_text())
    assert set(rec) == set(stored)
    assert rec["num_nodes"] == 5 and rec["k"] == 3


def test_one_heavy_edge_and_unit_weights():
    rec = generate_instances.draw_instance(
        instance=0, num_nodes=5, k=3, edge_probability=0.5, heavy_weight=10, seed=3)
    weights = [w for _, _, w in rec["edges"]]
    assert weights.count(10) == 1
    assert all(w in (1, 10) for w in weights)


def test_seed_reproduces_instance():
    a = generate_instances.draw_instance(0, 5, 3, 0.5, 10, seed=7)
    b = generate_instances.draw_instance(0, 5, 3, 0.5, 10, seed=7)
    assert a == b
