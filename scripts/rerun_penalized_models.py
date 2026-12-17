"""Rerun the penalized models of generate_results.ipynb at t = 0.5 and t = 1 (default).

The naive penalty changed to max(n/k, k*m) after review (Hamid Validi, Dec 2026),
so every interpolated run with t > 0 changes; the t = 0 (tight penalty) runs and
the XY-mixer baselines do not. This script reruns QUBO, R-QUBO, Dicke QUBO,
Dicke R-QUBO and Penalty+Mixer QUBO on the stored instances in data/instances/,
replaces those entries in the stored results, and prints the means the paper
quotes.

Noisy runs use the ibm_boston noise model. Either fetch it with a saved IBM
Quantum account (it is then saved to results/ so later reruns need no account):

    python scripts/rerun_penalized_models.py --account <your-saved-account>

or load a saved snapshot:

    python scripts/rerun_penalized_models.py --noise-model results/noise_model_ibm_boston.pkl

Use --noiseless for a quick check without any noise model. Results are written
after each graph, so an interrupted run can continue with --graphs.

To put every stored result on the same settings (shots, Qiskit version, noise
model), rerun the tight penalty and the XY-mixer baselines as well:

    python scripts/rerun_penalized_models.py --noise-model results/noise_model_ibm_boston.pkl --t 0 --xy-baselines
"""

import argparse
import pickle
from pathlib import Path

import numpy as np
from qiskit_aer.noise import NoiseModel
from qiskit_aer.primitives import Sampler as AerSampler
from qiskit_algorithms.optimizers import COBYLA

from max_k_cut.experiment import (
    build_optimizers,
    load_instances,
    penalized_means,
    raw_samples_to_arrays,
    rerun_penalized_models,
    rerun_xy_mixer_baselines,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "Noisy_Results_P1_random_init_10_graphs_cvar_violations.npz"
RAW = ROOT / "results" / "raw_samples_Noisy_P1_random_init_10_graphs_cvar.pkl"

# Settings of generate_results.ipynb.
REPS = 1
CVAR_ALPHA = 0.25
SHOTS = int(5000 / CVAR_ALPHA)
SEED = 42


def save_noise_model(noise_model, path):
    """Pickle the noise model (exact; NoiseModel.to_dict/from_dict is lossy)."""
    with open(path, "wb") as f:
        pickle.dump(noise_model, f)


def load_noise_model(path):
    with open(path, "rb") as f:
        noise_model = pickle.load(f)
    assert isinstance(noise_model, NoiseModel), f"{path} does not hold a NoiseModel"
    return noise_model


def make_sampler(args):
    run_options = dict(shots=args.shots, seed=args.seed)
    if args.noiseless:
        return AerSampler(run_options=run_options)
    if args.noise_model:
        noise_model = load_noise_model(args.noise_model)
    else:
        from qiskit_ibm_runtime import QiskitRuntimeService
        service = QiskitRuntimeService(name=args.account)
        noise_model = NoiseModel.from_backend(service.backend(args.backend))
        snapshot = ROOT / "results" / f"noise_model_{args.backend}.pkl"
        save_noise_model(noise_model, snapshot)
        print(f"Saved the {args.backend} noise model to {snapshot}", flush=True)
    return AerSampler(backend_options=dict(noise_model=noise_model), run_options=run_options)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--account", help="name of a saved IBM Quantum account")
    source.add_argument("--noise-model", help="noise model saved by an earlier run (.pkl)")
    source.add_argument("--noiseless", action="store_true", help="no noise (for checks only)")
    parser.add_argument("--backend", default="ibm_boston")
    parser.add_argument("--shots", type=int, default=SHOTS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--maxiter", type=int, default=None,
                        help="COBYLA iteration cap (default: COBYLA's own default, as in the paper)")
    parser.add_argument("--graphs", type=int, nargs="+", default=None,
                        help="instance indices to rerun (default: all)")
    parser.add_argument("--t", type=float, nargs="+", default=[0.5, 1.0],
                        help="penalty levels t to rerun (default: 0.5 1)")
    parser.add_argument("--xy-baselines", action="store_true",
                        help="also rerun the XY-mixer baselines (with and without CVaR)")
    parser.add_argument("--results", default=str(RESULTS))
    parser.add_argument("--raw", default=str(RAW))
    parser.add_argument("--out-results", default=None, help="default: overwrite --results")
    parser.add_argument("--out-raw", default=None, help="default: overwrite --raw")
    return parser.parse_args(argv)


def print_means(data):
    t_values = data["penalty_list"]
    print(f"\nMeans over the {data['QUBO_EXP_VALS'].shape[0]} graphs "
          "(approximation ratio, P(feasible), E[d | d > 0]):")
    for prefix, means in penalized_means(data).items():
        for ti, t in enumerate(t_values):
            print(f"  {prefix:20s} t={t:.2f}: ratio={means['ratio'][ti]:.3f}, "
                  f"P_feas={means['feasibility'][ti]:.3f}, "
                  f"E[d|d>0]={means['violation'][ti]:.3f}")
    for prefix in ("XY_MIXER", "XY_MIXER_NO_AGG"):
        print(f"  {prefix:20s}       : ratio={data[f'{prefix}_EXP_VALS'].mean():.3f}, "
              f"P_feas={data[f'{prefix}_FEASIBILITY'].mean():.3f}, "
              f"E[d|d>0]={np.nanmean(data[f'{prefix}_EXP_VIOLATION_INFEAS']):.3f}")


def main(argv=None):
    args = parse_args(argv)
    out_results = Path(args.out_results or args.results)
    out_raw = Path(args.out_raw or args.raw)

    graphs, k = load_instances(ROOT / "data" / "instances")
    data = dict(np.load(args.results))
    with open(args.raw, "rb") as f:
        raw = pickle.load(f)

    # Seed before drawing the initial point, so every run starts from the same one.
    np.random.seed(args.seed)
    initial_point = np.random.rand(2 * REPS) * np.pi / 2
    optimizer = COBYLA() if args.maxiter is None else COBYLA(maxiter=args.maxiter)
    optimizers = build_optimizers(make_sampler(args), graphs[0].number_of_nodes(), k,
                                  REPS, initial_point, CVAR_ALPHA, optimizer)

    penalty_list = list(data["penalty_list"])
    unknown = [t for t in args.t if not np.isclose(penalty_list, t).any()]
    assert not unknown, f"--t {unknown} not in the stored penalty levels {penalty_list}"
    t_indices = [i for i, t in enumerate(penalty_list) if np.isclose(args.t, t).any()]
    for g in args.graphs if args.graphs is not None else range(len(graphs)):
        if args.xy_baselines:
            data, raw = rerun_xy_mixer_baselines(data, raw, [graphs[g]], k, optimizers,
                                                 graph_indices=[g])
        data, raw = rerun_penalized_models(data, raw, [graphs[g]], k, optimizers,
                                           t_indices=t_indices, graph_indices=[g])
        np.savez(out_results, **data)
        with open(out_raw, "wb") as f:
            pickle.dump(raw, f)
        print(f"Saved results after graph {g}", flush=True)
    # Pickle-free copy of the raw samples (see scripts/export_raw_samples.py).
    np.savez_compressed(out_raw.with_suffix(".npz"), **raw_samples_to_arrays(raw))
    print_means(data)


if __name__ == "__main__":
    main()
