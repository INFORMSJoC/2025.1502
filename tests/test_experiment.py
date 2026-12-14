import pickle
from pathlib import Path

import numpy as np
import pytest
from qiskit_aer.primitives import Sampler as AerSampler
from qiskit_algorithms.optimizers import COBYLA

from max_k_cut.experiment import (
    PENALIZED_MODELS,
    build_optimizers,
    load_instances,
    rerun_penalized_models,
)
from max_k_cut.penalties import naive_qubo_penalty

ROOT = Path(__file__).resolve().parents[1]
INSTANCES = ROOT / "data" / "instances"
NPZ = ROOT / "results" / "Noisy_Results_P1_random_init_10_graphs_cvar_violations.npz"
PKL = ROOT / "results" / "raw_samples_Noisy_P1_random_init_10_graphs_cvar.pkl"


def test_load_instances_matches_pickle_graphs():
    graphs, k = load_instances(INSTANCES)
    assert k == 3 and len(graphs) == 10
    with open(PKL, "rb") as f:
        raw = pickle.load(f)
    for g, G in enumerate(graphs):
        stored = {(min(u, v), max(u, v), a["weight"]) for u, v, a in raw[(g, "graph_edges", None)]}
        assert {(min(u, v), max(u, v), w) for u, v, w in G.edges(data="weight")} == stored
        assert G.number_of_nodes() == 5


def test_naive_penalty_changes_on_graphs_6_and_9():
    graphs, k = load_instances(INSTANCES)
    assert naive_qubo_penalty(graphs[6], k)[0] == 24
    assert naive_qubo_penalty(graphs[9], k)[0] == 27


def test_rerun_replaces_only_requested_entries():
    graphs, k = load_instances(INSTANCES)
    data = dict(np.load(NPZ))
    with open(PKL, "rb") as f:
        raw = pickle.load(f)
    sampler = AerSampler(run_options=dict(shots=64, seed=1))
    optimizers = build_optimizers(sampler, num_nodes=5, k=k, reps=1,
                                  initial_point=np.array([0.3, 0.4]),
                                  cvar_alpha=0.25, optimizer=COBYLA(maxiter=2))
    new_data, new_raw = rerun_penalized_models(
        data, raw, graphs[:1], k, optimizers, t_indices=[2], graph_indices=[0])

    for raw_name, prefix, _, _ in PENALIZED_MODELS:
        # Rerun entry is new; every other entry is the stored one.
        assert new_raw[(0, raw_name, 2)]["x"].shape[0] <= 64
        assert new_raw[(1, raw_name, 2)] is raw[(1, raw_name, 2)]
        assert new_raw[(0, raw_name, 0)] is raw[(0, raw_name, 0)]
        for suffix in ("EXP_VALS", "FEASIBILITY", "EXP_VIOLATION_INFEAS"):
            np.testing.assert_array_equal(new_data[f"{prefix}_{suffix}"][1:], data[f"{prefix}_{suffix}"][1:])
            np.testing.assert_array_equal(new_data[f"{prefix}_{suffix}"][0, :2], data[f"{prefix}_{suffix}"][0, :2])
        assert 0 <= new_data[f"{prefix}_FEASIBILITY"][0, 2] <= 1
        assert np.isclose(new_data[f"{prefix}_VIOLATION_PMF"][0, 2].sum(), 1)
    for key in ("XY_MIXER_EXP_VALS", "XY_MIXER_NO_AGG_FEASIBILITY", "penalty_list"):
        np.testing.assert_array_equal(new_data[key], data[key])
    # Inputs are not modified in place.
    np.testing.assert_array_equal(data["QUBO_EXP_VALS"], np.load(NPZ)["QUBO_EXP_VALS"])


def test_penalized_means_reproduce_quoted_paper_values():
    from max_k_cut.experiment import penalized_means
    means = penalized_means(dict(np.load(NPZ)))
    # Values the paper quotes from the stored results (Hamid's Dec 12 list).
    assert round(means["QUBO"]["ratio"][2], 2) == 0.63
    assert round(means["RQUBO"]["ratio"][2], 2) == 0.62
    assert round(means["DICKE_RQUBO"]["ratio"][2], 2) == 0.70
    assert [round(v, 2) for v in means["RQUBO"]["feasibility"]] == [0.41, 0.30, 0.47]
    assert set(means) == {prefix for _, prefix, _, _ in PENALIZED_MODELS}
    assert len(means["QUBO"]["violation"]) == 3
