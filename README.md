[![INFORMS Journal on Computing Logo](https://INFORMSJoC.github.io/logos/INFORMS_Journal_on_Computing_Header.jpg)](https://pubsonline.informs.org/journal/ijoc)

# Characterizing QUBO reformulations of the max k-cut problem for quantum computing

This archive is distributed in association with the [INFORMS Journal on
Computing](https://pubsonline.informs.org/journal/ijoc) under the [MIT License](LICENSE).

The software and data in this repository are a snapshot of the software and data
that were used in the research reported on in the paper
[Characterizing QUBO reformulations of the max k-cut problem for quantum computing](https://doi.org/10.1287/ijoc.2025.1502)
by A. Harkness, H. Validi, R. Fakhimi, I. V. Hicks, S. Stein, T. Terlaky, and L. F. Zuluaga.
The snapshot is based on
[this SHA](https://github.com/AdrianHarkness/Max_K_Cut/commit/4ad2b384d2d32fde1ed541f04fa2f3c2051851ff)
in the development repository.

**Important: This code is being developed on an on-going basis at
https://github.com/AdrianHarkness/Max_K_Cut. Please go there if you would like to
get a more recent version or would like support**

## Cite

To cite the contents of this repository, please cite both the paper and this repo, using their respective DOIs.

https://doi.org/10.1287/ijoc.2025.1502

https://doi.org/10.1287/ijoc.2025.1502.cd

Below is the BibTex for citing this snapshot of the repository.

```
@misc{Harkness2026MaxKCut,
  author =        {A. Harkness and H. Validi and R. Fakhimi and I. V. Hicks and S. Stein and T. Terlaky and L. F. Zuluaga},
  publisher =     {INFORMS Journal on Computing},
  title =         {{Characterizing QUBO reformulations of the max k-cut problem for quantum computing}},
  year =          {2026},
  doi =           {10.1287/ijoc.2025.1502.cd},
  url =           {https://github.com/INFORMSJoC/2025.1502},
  note =          {Available for download at https://github.com/INFORMSJoC/2025.1502},
}
```

## Description

This repository contains the code and data used to evaluate QUBO and R-QUBO
reformulations of the max k-cut problem with the Quantum Approximate
Optimization Algorithm (QAOA). The package implements:

- the binary quadratic optimization (BQO) model and its QUBO reformulation;
- the reduced BQO (R-BQO) model, with k-1 binary variables per vertex, and its R-QUBO reformulation;
- the tight penalty coefficients characterized in the paper for the QUBO and
  R-QUBO reformulations, a naive penalty, and the interpolation between them
  used in the experiments;
- Dicke-state initial states for the QUBO and R-QUBO models, and the XY-mixer
  formulation that enforces the one-hot constraints in the mixer;
- scripts that run QAOA under noisy simulation and produce the figures of the paper.

## Originality

The authors wrote all code and scripts in this repository, and generated all
data, instances and results in it, for this project; none of it comes from
another project. The open-source Python packages the code depends on are listed
in `pyproject.toml` and `requirements.txt`; they are installed from PyPI and are
not included in this repository.

## Requirements

- Python 3.10 or 3.11 (CPLEX publishes wheels only through 3.11).
- The Python dependencies pinned in `pyproject.toml` and `uv.lock`, and listed
  with exact versions in `requirements.txt`
  (Qiskit 1.4.x, qiskit-aer 0.15.1, qiskit-algorithms 0.3.1,
  qiskit-optimization 0.6.1, qiskit-ibm-runtime 0.44.1, docplex, cplex,
  networkx, numpy, matplotlib).
- An IBM Quantum account is needed only to rerun the noisy simulations, which
  build their noise model from the `ibm_boston` backend properties. The stored
  results in `results/` regenerate every figure without an account.

## Building

With [uv](https://docs.astral.sh/uv/):

```
uv sync
```

With pip, using the exact package versions in `requirements.txt` (Python 3.11):

```
pip install -r requirements.txt
pip install -e .
```

To run the unit tests:

```
uv run pytest
```

## Data

The experiments use 10 random graphs with n = 5 vertices and k = 3: each graph
is an Erdős–Rényi graph with edge probability 0.5 and unit weights, in which one existing edge, chosen uniformly at random, is
reweighted to 10. The exact instances are in `data/instances/graph_00.json` to
`graph_09.json`, each with the fields `num_nodes`, `k`, `edge_probability` and
`edges` (a list of `[u, v, weight]`); `max_k_cut.experiment.load_instances`
reads them. `data/instances/landscape_graph.json` is the 4-vertex graph used for
the cost landscape and the QAOA depth sweep.

The same graphs are also stored, together with every QAOA sample, in
`results/raw_samples_Noisy_P1_random_init_10_graphs_cvar.pkl`;
`max_k_cut.resources.rebuild_experiment_graphs` reads them from there.

The instances were drawn for this project by an earlier version of
`generate_results.ipynb`, which now loads them from `data/instances/`.
`scripts/generate_instances.py` draws new instances with the same procedure:

```
python scripts/generate_instances.py new_instances --num-graphs 10 --seed 0
```

That earlier version drew its graphs without a fixed seed, so the script
reproduces the procedure and not the 10 stored graphs.

## Results

All results come from noisy simulation of QAOA with p = 1, a CVaR objective with
alpha = 0.25, COBYLA, and a noise model built from the `ibm_boston` backend.

How the stored results in `results/Noisy_Results_P1_random_init_10_graphs_cvar_violations.npz`
were produced:

- Every stored result (the five penalized models at t = 0, 0.5 and 1, and both
  XY-mixer variants) was rerun with `scripts/rerun_penalized_models.py` after the
  naive penalty was set to max{n/k, km}, as in the paper. All runs used 20,000
  shots, Qiskit 1.4.6, qiskit-aer 0.15.1, seed 42 for the optimizer's initial
  point, and the same `ibm_boston` noise model, saved in
  `results/noise_model_ibm_boston.pkl`.

The `.npz` files load with `numpy.load`, and the `.pkl` file loads with `pickle`
(NumPy must be installed). The raw samples are also stored without pickle in
`results/raw_samples_Noisy_P1_random_init_10_graphs_cvar.npz` (written by
`scripts/export_raw_samples.py`), which
`max_k_cut.experiment.arrays_to_raw_samples` turns back into the same dictionary:

```python
import pickle
import numpy as np

res = np.load("results/Noisy_Results_P1_random_init_10_graphs_cvar_violations.npz")
print(res.files)  # names of the stored arrays
with open("results/raw_samples_Noisy_P1_random_init_10_graphs_cvar.pkl", "rb") as f:
    raw = pickle.load(f)

from max_k_cut.experiment import arrays_to_raw_samples
raw = arrays_to_raw_samples(dict(np.load(
    "results/raw_samples_Noisy_P1_random_init_10_graphs_cvar.npz")))
```

The pickle is a dictionary keyed by `(graph index, model name, penalty index)`.
The key `(g, "graph_edges", None)` holds the edges of graph `g`, and each model
key holds the sampled bitstrings `x`, objective values `fval` and probabilities
`prob`. `max_k_cut.resources.rebuild_experiment_graphs` rebuilds the graphs from
the pickle, and `scripts/plot_penalty_interpolation.py` and
`scripts/plot_cost_landscape.py` show how the `.npz` arrays are read.

| File | Contents |
|---|---|
| `results/Noisy_Results_P1_random_init_10_graphs_cvar_violations.npz` | Approximation ratio, feasibility probability and constraint-violation statistics per graph and penalty level for every model |
| `results/raw_samples_Noisy_P1_random_init_10_graphs_cvar.pkl` | The graphs and the sampled bitstrings, objective values and probabilities |
| `results/raw_samples_Noisy_P1_random_init_10_graphs_cvar.npz` | The same raw samples as plain arrays (no pickle) |
| `results/noise_model_ibm_boston.pkl` | The `ibm_boston` noise model used for every stored result |
| `results/cost_landscape_cvar_a0.25.npz` | CVaR objective on a 1000 x 1000 grid of (gamma, beta) for each model, with the grid maxima |
| `results/qaoa_p_sweep_ibm_boston.npz` | Expected cost and feasibility as the QAOA depth p grows (supplementary, not in the paper) |

The figures in `results/figures/` map to the paper as follows:

| File | Figure |
|---|---|
| [`penalty_interpolation.pdf`](results/figures/penalty_interpolation.pdf) | Paper, Figure 6 |
| [`cost_landscape_cvar_a0.25.pdf`](results/figures/cost_landscape_cvar_a0.25.pdf) | Paper, Figure 7 |
| [`violation_distance_Noisy_Results_P1_random_init_10_graphs_cvar_violations.pdf`](results/figures/violation_distance_Noisy_Results_P1_random_init_10_graphs_cvar_violations.pdf) | Online Supplement, Figure 3 |
| [`resource_stacked_bars_Noisy_Results_P1_random_init_10_graphs_cvar_violations.pdf`](results/figures/resource_stacked_bars_Noisy_Results_P1_random_init_10_graphs_cvar_violations.pdf) | Online Supplement, Figure 4 |
| [`resource_pareto_Noisy_Results_P1_random_init_10_graphs_cvar_violations.pdf`](results/figures/resource_pareto_Noisy_Results_P1_random_init_10_graphs_cvar_violations.pdf) | Online Supplement, Figure 5 |
| [`resource_scaling_Noisy_Results_P1_random_init_10_graphs_cvar_violations.pdf`](results/figures/resource_scaling_Noisy_Results_P1_random_init_10_graphs_cvar_violations.pdf), [`resource_interaction_graphs_Noisy_Results_P1_random_init_10_graphs_cvar_violations.pdf`](results/figures/resource_interaction_graphs_Noisy_Results_P1_random_init_10_graphs_cvar_violations.pdf) | Supplementary, not in the paper |

The penalty-interpolation figure reports the approximation ratio and the
feasibility probability for each formulation as the penalty coefficients move
from the tight value (t = 0) to the naive value (t = 1). Shaded bands are one
standard deviation over the 10 graphs.

Figure: [`results/figures/penalty_interpolation.pdf`](results/figures/penalty_interpolation.pdf)

The cost-landscape figure reports the CVaR objective (alpha = 0.25) of the QAOA
p = 1 circuit over (gamma, beta) for each model; the star marks the grid maximum.

Figure: [`results/figures/cost_landscape_cvar_a0.25.pdf`](results/figures/cost_landscape_cvar_a0.25.pdf)

All figures are stored as PDF.

## Replicating

To regenerate the two main figures from the stored results:

```
uv run python scripts/plot_penalty_interpolation.py \
    results/Noisy_Results_P1_random_init_10_graphs_cvar_violations.npz \
    results/figures/penalty_interpolation
uv run python scripts/plot_cost_landscape.py \
    results/cost_landscape_cvar_a0.25.npz \
    results/figures/cost_landscape_cvar_a0.25
```

To reproduce the stored results (the runs behind Figure 6 and the
violation-distance figure) with the saved noise model, run the script twice:
once for t = 0.5 and t = 1, and once for t = 0 and the XY-mixer baselines.

```
uv run python scripts/rerun_penalized_models.py --noise-model results/noise_model_ibm_boston.pkl
uv run python scripts/rerun_penalized_models.py --noise-model results/noise_model_ibm_boston.pkl --t 0 --xy-baselines
```

With a saved IBM Quantum account in place of `--noise-model`
(`--account <your-saved-account>`), the script fetches the current `ibm_boston`
noise model instead.

The notebooks in `scripts/notebooks/` import the installed `max_k_cut` package
(install it first with `uv sync` or `pip install -e .`), are run from that
folder, and read and write `results/`:

- `generate_results.ipynb` runs the noisy QAOA experiments. It needs an IBM
  Quantum account for the noise model; the token is prompted for at run time and
  stored outside the repository. It runs on the paper's instances in
  `data/instances/`.
- `visualize_results.ipynb` draws the violation-distance figure (and an earlier,
  color-only version of the penalty-interpolation figure).
- `resource_estimation.ipynb` draws the resource-estimate figures
  (`resource_scaling` and `resource_interaction_graphs` are supplementary and
  not in the paper).
- `cost_landscape.ipynb` recomputes the cost landscapes from scratch on the
  4-vertex example graph (slow at the default 1000 x 1000 grid).
  `scripts/export_landscape_cache.py` converts its CVaR cache into the `.npz`
  format read by `plot_cost_landscape.py`.
- `qaoa_p_sweep.ipynb` runs the depth sweep with the `ibm_boston` noise model
  (supplementary, not in the paper).

`visualize_results.ipynb` and `resource_estimation.ipynb` are saved with their
outputs. `generate_results.ipynb` and `qaoa_p_sweep.ipynb` need an IBM Quantum
account, and `cost_landscape.ipynb` takes many hours at the default grid, so
these three are saved without outputs; the files they write are in `results/`.

`scripts/export_instances.py` writes `data/instances/` from the raw-samples file, and
`scripts/basic_usage.py` shows the package API on a small example.

## Ongoing Development

This code is being developed on an on-going basis at the author's
[GitHub site](https://github.com/AdrianHarkness/Max_K_Cut).

## Support

For support in using this software, submit an
[issue](https://github.com/AdrianHarkness/Max_K_Cut/issues/new).
