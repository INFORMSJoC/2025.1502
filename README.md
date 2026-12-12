[![INFORMS Journal on Computing Logo](https://INFORMSJoC.github.io/logos/INFORMS_Journal_on_Computing_Header.jpg)](https://pubsonline.informs.org/journal/ijoc)

# Characterizing QUBO Reformulations of the Max-k-Cut Problem for Quantum Computing

This archive is distributed in association with the [INFORMS Journal on
Computing](https://pubsonline.informs.org/journal/ijoc) under the [MIT License](LICENSE).

The software and data in this repository are a snapshot of the software and data
that were used in the research reported on in the paper
[Characterizing QUBO Reformulations of the Max-k-Cut Problem for Quantum Computing](https://doi.org/10.1287/ijoc.2025.1502)
by A. Harkness, H. Validi, R. Fakhimi, I. V. Hicks, S. Stein, T. Terlaky, and L. F. Zuluaga.
The snapshot is based on
[this SHA](https://github.com/AdrianHarkness/Max_K_Cut/commit/7bfe538702b057fa81d1e3bf3c420e989fff3229)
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
  title =         {{Characterizing QUBO Reformulations of the Max-k-Cut Problem for Quantum Computing}},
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

## Requirements

- Python 3.10 or 3.11 (CPLEX publishes wheels only through 3.11).
- The Python dependencies pinned in `pyproject.toml` and `uv.lock`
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

With pip:

```
pip install -e .
```

To run the unit tests:

```
uv run pytest
```

## Data

The experiments use 10 random graphs with n = 5 vertices and k = 3: each graph
is an Erdős–Rényi graph with edge probability 0.5 and unit edge weights, plus one
edge of weight 10. The exact instances are in `data/instances/graph_00.json` to
`graph_09.json`, each with the fields `num_nodes`, `k`, `edge_probability` and
`edges` (a list of `[u, v, weight]`).

The same graphs are also stored, together with every QAOA sample, in
`results/raw_samples_Noisy_P1_random_init_10_graphs_cvar.pkl`;
`max_k_cut.resources.rebuild_experiment_graphs` reads them from there.

## Results

All results come from noisy simulation of QAOA with p = 1, a CVaR objective with
alpha = 0.25, COBYLA, and a noise model built from the `ibm_boston` backend.

| File | Contents |
|---|---|
| `results/Noisy_Results_P1_random_init_10_graphs_cvar_violations.npz` | Approximation ratio, feasibility probability and constraint-violation statistics per graph and penalty level for every model |
| `results/raw_samples_Noisy_P1_random_init_10_graphs_cvar.pkl` | The graphs and the sampled bitstrings, objective values and probabilities |
| `results/cost_landscape_cvar_a0.25.npz` | CVaR objective on a 1000 x 1000 grid of (gamma, beta) for each model, with the grid maxima |
| `results/qaoa_p_sweep_ibm_boston.npz` | Expected cost and feasibility as the QAOA depth p grows |

The penalty-interpolation figure reports the approximation ratio and the
feasibility probability for each formulation as the penalty coefficients move
from the tight value (t = 0) to the naive value (t = 1). Shaded bands are one
standard deviation over the 10 graphs.

![Penalty interpolation](results/figures/penalty_interpolation.png)

The cost-landscape figure reports the CVaR objective (alpha = 0.25) of the QAOA
p = 1 circuit over (gamma, beta) for each model; the star marks the grid maximum.

![CVaR cost landscape](results/figures/cost_landscape_cvar_a0.25.png)

The remaining figures in `results/figures/` (violation distance and resource
estimates) are the supplementary figures.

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

The notebooks in `scripts/notebooks/` are run from that folder and read and write
`results/`:

- `generate_results.ipynb` runs the noisy QAOA experiments. It needs an IBM
  Quantum account for the noise model; the token is prompted for at run time and
  stored outside the repository. The graphs are drawn at random on each run, so
  a rerun gives new instances; the instances used in the paper are in `data/`.
- `visualize_results.ipynb` draws the violation-distance figure (and an earlier,
  color-only version of the penalty-interpolation figure).
- `resource_estimation.ipynb` draws the resource-estimate figures.
- `cost_landscape.ipynb` recomputes the cost landscapes from scratch on the
  4-vertex example graph (slow at the default 1000 x 1000 grid).
  `scripts/export_landscape_cache.py` converts its CVaR cache into the `.npz`
  format read by `plot_cost_landscape.py`.
- `qaoa_p_sweep.ipynb` runs the depth sweep against `ibm_boston`.

`scripts/export_instances.py` writes `data/instances/` from the raw-samples file, and
`scripts/basic_usage.py` shows the package API on a small example.

## Ongoing Development

This code is being developed on an on-going basis at the author's
[Github site](https://github.com/AdrianHarkness/Max_K_Cut).

## Support

For support in using this software, submit an
[issue](https://github.com/AdrianHarkness/Max_K_Cut/issues/new).
