# Instances

`instances/graph_00.json` to `instances/graph_09.json` are the 10 graphs used in
the noisy QAOA experiments (k = 3). Each graph has 5 vertices and was drawn as an
Erdős–Rényi graph with edge probability 0.5; one existing edge, chosen uniformly
at random, is reweighted to 10; all other weights are 1.

Fields:

- `instance`: index of the graph in the results files (axis 0 of every array in
  `results/Noisy_Results_P1_random_init_10_graphs_cvar_violations.npz`)
- `num_nodes`, `k`, `edge_probability`
- `edges`: list of `[u, v, weight]`, vertices numbered from 0

`instances/landscape_graph.json` is the 4-vertex graph (k = 3) used for the
cost landscape (paper Figure 7) and the QAOA depth sweep: a triangle on vertices
0, 1, 2 with edge weight 5, and vertex 3 joined to each of them with weight 1.
It has the same `num_nodes`, `k` and `edges` fields.

Load one with networkx:

```python
import json, networkx as nx
g = json.load(open("data/instances/graph_00.json"))
G = nx.Graph()
G.add_nodes_from(range(g["num_nodes"]))
G.add_weighted_edges_from(g["edges"])
```

`max_k_cut.experiment.load_instances("data/instances")` returns the 10
experiment graphs (in `instance` order) and k.
