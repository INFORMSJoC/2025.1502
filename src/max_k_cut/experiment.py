"""Rerun the penalized QAOA models of the noisy experiments on the stored instances.

The models and settings follow scripts/notebooks/generate_results.ipynb. The
functions here rebuild the penalized models (QUBO, R-QUBO, Dicke QUBO, Dicke
R-QUBO and Penalty+Mixer QUBO) at chosen penalty levels t and merge the new
results into the stored results, leaving every other entry as stored.
"""
import contextlib
import copy
import io
import json
from pathlib import Path

import networkx as nx
import numpy as np
from qiskit.circuit import Parameter
from qiskit_algorithms import QAOA
from qiskit_optimization.algorithms import MinimumEigenOptimizer

from .helpers import (
    create_dicke_initial_state,
    create_reduced_dicke_initial_state,
    create_ring_xy_mixer,
    expected_value,
    feasibility_filter,
    hamming_distance_to_feasibility,
)
from .models import docplex_QUBO, docplex_QUBO_no_constraints, docplex_RQUBO
from .penalties import interpolated_qubo_penalty, interpolated_rqubo_penalty
from .qaoa import run_qaoa_extract_samples

# (raw-samples name, results prefix, formulation, optimizer key)
PENALIZED_MODELS = [
    ("QUBO", "QUBO", "QUBO", "penalty"),
    ("RQUBO", "RQUBO", "RQUBO", "penalty"),
    ("Dicke QUBO", "DICKE_QUBO", "QUBO", "dicke_qubo"),
    ("Dicke RQUBO", "DICKE_RQUBO", "RQUBO", "dicke_rqubo"),
    ("Penalty+Mixer QUBO", "PENALTY_MIXER_QUBO", "QUBO", "xy_mixer"),
]


def load_instances(instances_dir):
    """Read data/instances/graph_*.json; return the graphs (by instance index) and k."""
    paths = sorted(Path(instances_dir).glob("graph_*.json"))
    records = sorted((json.loads(p.read_text()) for p in paths), key=lambda r: r["instance"])
    graphs = []
    for rec in records:
        G = nx.Graph()
        G.add_nodes_from(range(rec["num_nodes"]))
        G.add_weighted_edges_from(rec["edges"])
        graphs.append(G)
    ks = {rec["k"] for rec in records}
    assert len(ks) == 1, f"instances mix values of k: {ks}"
    return graphs, ks.pop()


def build_optimizers(sampler, num_nodes, k, reps, initial_point, cvar_alpha, optimizer):
    """The QAOA set-ups of generate_results.ipynb: four for the penalized models and
    the XY-mixer baseline without CVaR aggregation."""
    def qaoa(**kwargs):
        return MinimumEigenOptimizer(QAOA(
            sampler=sampler, optimizer=optimizer, reps=reps,
            initial_point=initial_point, aggregation=cvar_alpha, **kwargs))

    beta = Parameter("β")
    mixer = create_ring_xy_mixer(num_nodes, k, beta)
    dicke = create_dicke_initial_state(num_nodes, k)
    return {
        "penalty": qaoa(),
        "dicke_qubo": qaoa(initial_state=dicke),
        "dicke_rqubo": qaoa(initial_state=create_reduced_dicke_initial_state(num_nodes, k)),
        "xy_mixer": qaoa(initial_state=dicke, mixer=mixer),
        # XY-mixer baseline without CVaR aggregation (standard expectation value).
        "xy_mixer_no_agg": MinimumEigenOptimizer(QAOA(
            sampler=sampler, optimizer=optimizer, reps=reps, initial_point=initial_point,
            initial_state=dicke, mixer=mixer)),
    }


def pack_samples(samples):
    return {
        "x": np.stack([np.asarray(s.x) for s in samples]).astype(np.uint8),
        "fval": np.array([s.fval for s in samples], dtype=float),
        "prob": np.array([s.probability for s in samples], dtype=float),
    }


def _summarize(G, k, samples, label):
    viol = hamming_distance_to_feasibility(G, k, samples, label)
    with contextlib.redirect_stdout(io.StringIO()):
        filtered, feas = feasibility_filter(G, k, samples, label)
    assert np.isclose(viol["feasibility_probability"], feas)
    return expected_value(filtered), feas, viol["pmf"], viol["expected_distance_infeasible"]


def rerun_penalized_models(data, raw, graphs, k, optimizers, t_indices, graph_indices):
    """Rerun the penalized models on `graphs` at penalty_list[t] for t in t_indices.

    `data` is the stored results (dict of arrays) and `raw` the stored raw samples;
    `graph_indices[i]` is the results index of `graphs[i]`. Returns new copies of
    both with the rerun entries replaced.
    """
    new_data = {key: np.array(val, copy=True) for key, val in data.items()}
    new_raw = copy.copy(raw)
    penalty_list = new_data["penalty_list"]
    for G, g in zip(graphs, graph_indices):
        for ti in t_indices:
            t = float(penalty_list[ti])
            models = {
                "QUBO": docplex_QUBO(G, k, interpolated_qubo_penalty(G, k, t), "Max-K-Cut"),
                "RQUBO": docplex_RQUBO(G, k, interpolated_rqubo_penalty(G, k, t), "Max-K-Cut"),
            }
            for raw_name, prefix, form, opt_key in PENALIZED_MODELS:
                label = f"{form} (Interpolated)"
                with contextlib.redirect_stdout(io.StringIO()):
                    result = run_qaoa_extract_samples([models[form]], [label],
                                                      optimizer=optimizers[opt_key])
                samples = result[label]["samples"]
                new_raw[(g, raw_name, ti)] = pack_samples(samples)
                exp_val, feas, pmf, exp_viol = _summarize(G, k, samples, label)
                new_data[f"{prefix}_EXP_VALS"][g, ti] = exp_val
                new_data[f"{prefix}_FEASIBILITY"][g, ti] = feas
                new_data[f"{prefix}_VIOLATION_PMF"][g, ti] = pmf
                new_data[f"{prefix}_EXP_VIOLATION_INFEAS"][g, ti] = exp_viol
                print(f"graph {g}, t={t:.2f}, {raw_name}: ratio={exp_val:.4f}, "
                      f"P_feas={feas:.4f}, E[d|d>0]={exp_viol:.4f}", flush=True)
    return new_data, new_raw


XY_BASELINES = [
    ("XY Mixer", "XY_MIXER", "xy_mixer"),
    ("XY Mixer (No Agg)", "XY_MIXER_NO_AGG", "xy_mixer_no_agg"),
]


def rerun_xy_mixer_baselines(data, raw, graphs, k, optimizers, graph_indices):
    """Rerun the XY-mixer baselines (no penalty, so one run per graph) on `graphs`.

    Same conventions as rerun_penalized_models; returns new copies of `data` and `raw`.
    """
    new_data = {key: np.array(val, copy=True) for key, val in data.items()}
    new_raw = copy.copy(raw)
    for G, g in zip(graphs, graph_indices):
        model = docplex_QUBO_no_constraints(G, k, "Max-K-Cut")
        for raw_name, prefix, opt_key in XY_BASELINES:
            with contextlib.redirect_stdout(io.StringIO()):
                result = run_qaoa_extract_samples([model], [raw_name],
                                                  optimizer=optimizers[opt_key])
            samples = result[raw_name]["samples"]
            new_raw[(g, raw_name, None)] = pack_samples(samples)
            exp_val, feas, pmf, exp_viol = _summarize(G, k, samples, "QUBO (XY Mixer)")
            new_data[f"{prefix}_EXP_VALS"][g] = exp_val
            new_data[f"{prefix}_FEASIBILITY"][g] = feas
            new_data[f"{prefix}_VIOLATION_PMF"][g] = pmf
            new_data[f"{prefix}_EXP_VIOLATION_INFEAS"][g] = exp_viol
            print(f"graph {g}, {raw_name}: ratio={exp_val:.4f}, "
                  f"P_feas={feas:.4f}, E[d|d>0]={exp_viol:.4f}", flush=True)
    return new_data, new_raw


def penalized_means(data):
    """Means over graphs, per penalty level, of the approximation ratio, the
    feasibility probability and E[d | d > 0] (NaN runs skipped) for each
    penalized model."""
    return {
        prefix: {
            "ratio": data[f"{prefix}_EXP_VALS"].mean(axis=0),
            "feasibility": data[f"{prefix}_FEASIBILITY"].mean(axis=0),
            "violation": np.nanmean(data[f"{prefix}_EXP_VIOLATION_INFEAS"], axis=0),
        }
        for _, prefix, _, _ in PENALIZED_MODELS
    }


def raw_samples_to_arrays(raw):
    """Flatten the raw-samples dict into plain arrays (np.savez without pickle).

    Entry i has key (keys_graph[i], keys_model[i], keys_pen[i]), with keys_pen = -1
    standing for None. Sample entries are stored as x_i, fval_i and prob_i; the
    "graph_edges" entries as edges_i, an (m, 3) array of (u, v, weight).
    """
    arrays = {"keys_graph": [], "keys_model": [], "keys_pen": []}
    for i, ((g, model, pen), entry) in enumerate(raw.items()):
        arrays["keys_graph"].append(g)
        arrays["keys_model"].append(model)
        arrays["keys_pen"].append(-1 if pen is None else pen)
        if model == "graph_edges":
            arrays[f"edges_{i}"] = np.array([(u, v, d["weight"]) for u, v, d in entry], dtype=float)
        else:
            for field in ("x", "fval", "prob"):
                arrays[f"{field}_{i}"] = entry[field]
    arrays["keys_graph"] = np.array(arrays["keys_graph"], dtype=int)
    arrays["keys_model"] = np.array(arrays["keys_model"], dtype=str)
    arrays["keys_pen"] = np.array(arrays["keys_pen"], dtype=int)
    return arrays


def arrays_to_raw_samples(arrays):
    """Inverse of raw_samples_to_arrays."""
    raw = {}
    keys = zip(arrays["keys_graph"], arrays["keys_model"], arrays["keys_pen"])
    for i, (g, model, pen) in enumerate(keys):
        key = (int(g), str(model), None if pen == -1 else int(pen))
        if model == "graph_edges":
            raw[key] = [(int(u), int(v), {"weight": w}) for u, v, w in arrays[f"edges_{i}"]]
        else:
            raw[key] = {field: arrays[f"{field}_{i}"] for field in ("x", "fval", "prob")}
    return raw
