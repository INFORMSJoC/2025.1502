"""Draw random max k-cut instances with the procedure used in the experiments.

Each instance is an Erdos-Renyi graph G(n, p) with unit edge weights, after
which one edge chosen uniformly at random gets weight `heavy_weight`. This is
the construction in `scripts/notebooks/generate_results.ipynb` (functions
`generate_graph` and `add_a_weighted_edge`). The notebook drew its graphs
without a fixed seed, so this script reproduces the procedure and not the
stored graphs; the graphs used in the paper are in `data/instances/`.

Usage:
    python scripts/generate_instances.py OUTDIR [--num-graphs 10] [--num-nodes 5]
        [--k 3] [--edge-probability 0.5] [--heavy-weight 10] [--seed 0]

Instance i is drawn with seed `seed + i` and written to OUTDIR/graph_<i>.json
in the format of `data/instances/`.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from max_k_cut.helpers import generate_graph


def draw_instance(instance, num_nodes, k, edge_probability, heavy_weight, seed):
    G = generate_graph(num_nodes, edge_probability, weighted=False, seed=seed)
    edges = sorted(G.edges())
    rng = np.random.default_rng(seed)
    heavy = edges[rng.integers(len(edges))]
    return {
        "instance": instance,
        "num_nodes": num_nodes,
        "k": k,
        "edge_probability": edge_probability,
        "edges": [[int(u), int(v), heavy_weight if (u, v) == heavy else 1]
                  for u, v in edges],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("outdir")
    parser.add_argument("--num-graphs", type=int, default=10)
    parser.add_argument("--num-nodes", type=int, default=5)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--edge-probability", type=float, default=0.5)
    parser.add_argument("--heavy-weight", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    for i in range(args.num_graphs):
        rec = draw_instance(i, args.num_nodes, args.k, args.edge_probability,
                            args.heavy_weight, args.seed + i)
        path = outdir / f"graph_{i:02d}.json"
        path.write_text(json.dumps(rec, indent=1))
        print("wrote", path)


if __name__ == "__main__":
    main()
