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
    rerun_xy_mixer_baselines,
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


def test_penalized_means_average_over_graphs():
    from max_k_cut.experiment import penalized_means
    data = {}
    for _, prefix, _, _ in PENALIZED_MODELS:
        data[f"{prefix}_EXP_VALS"] = np.array([[0.6, 0.5, 0.4], [0.8, 0.7, 0.6]])
        data[f"{prefix}_FEASIBILITY"] = np.array([[0.1, 0.2, 0.3], [0.3, 0.4, 0.5]])
        data[f"{prefix}_EXP_VIOLATION_INFEAS"] = np.array([[1.0, np.nan, 2.0], [3.0, 1.5, 4.0]])
    means = penalized_means(data)
    assert set(means) == {prefix for _, prefix, _, _ in PENALIZED_MODELS}
    np.testing.assert_allclose(means["QUBO"]["ratio"], [0.7, 0.6, 0.5])
    np.testing.assert_allclose(means["QUBO"]["feasibility"], [0.2, 0.3, 0.4])
    # Graphs with no infeasible samples (nan) are left out of E[d | d > 0].
    np.testing.assert_allclose(means["QUBO"]["violation"], [2.0, 1.5, 3.0])


def test_stored_feasibility_matches_violation_pmf():
    # P(feasible) is the probability of distance 0 to the feasible set.
    data = dict(np.load(NPZ))
    prefixes = [prefix for _, prefix, _, _ in PENALIZED_MODELS] + ["XY_MIXER", "XY_MIXER_NO_AGG"]
    for prefix in prefixes:
        np.testing.assert_allclose(data[f"{prefix}_FEASIBILITY"],
                                   data[f"{prefix}_VIOLATION_PMF"][..., 0], atol=1e-9)


def test_xy_rerun_replaces_only_requested_graph():
    graphs, k = load_instances(INSTANCES)
    data = dict(np.load(NPZ))
    with open(PKL, "rb") as f:
        raw = pickle.load(f)
    sampler = AerSampler(run_options=dict(shots=64, seed=1))
    optimizers = build_optimizers(sampler, num_nodes=5, k=k, reps=1,
                                  initial_point=np.array([0.3, 0.4]),
                                  cvar_alpha=0.25, optimizer=COBYLA(maxiter=2))
    new_data, new_raw = rerun_xy_mixer_baselines(data, raw, graphs[:1], k, optimizers,
                                                 graph_indices=[0])
    for raw_name, prefix in (("XY Mixer", "XY_MIXER"), ("XY Mixer (No Agg)", "XY_MIXER_NO_AGG")):
        assert new_raw[(0, raw_name, None)]["x"].shape[0] <= 64
        assert new_raw[(1, raw_name, None)] is raw[(1, raw_name, None)]
        for suffix in ("EXP_VALS", "FEASIBILITY", "EXP_VIOLATION_INFEAS", "VIOLATION_PMF"):
            np.testing.assert_array_equal(new_data[f"{prefix}_{suffix}"][1:], data[f"{prefix}_{suffix}"][1:])
        assert 0 <= new_data[f"{prefix}_FEASIBILITY"][0] <= 1
        assert np.isclose(new_data[f"{prefix}_VIOLATION_PMF"][0].sum(), 1)
    for _, prefix, _, _ in PENALIZED_MODELS:
        np.testing.assert_array_equal(new_data[f"{prefix}_EXP_VALS"], data[f"{prefix}_EXP_VALS"])
    # Inputs are not modified in place.
    np.testing.assert_array_equal(data["XY_MIXER_EXP_VALS"], np.load(NPZ)["XY_MIXER_EXP_VALS"])
