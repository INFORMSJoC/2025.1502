# Instances

`instances/graph_00.json` to `instances/graph_09.json` are the 10 graphs used in
the noisy QAOA experiments (k = 3). Each graph has 5 vertices, was drawn as an
Erdős–Rényi graph with edge probability 0.5 and unit weights, and has one extra
edge of weight 10.

Fields:

- `instance`: index of the graph in the results files (axis 0 of every array in
  `results/Noisy_Results_P1_random_init_10_graphs_cvar_violations.npz`)
- `num_nodes`, `k`, `edge_probability`
- `edges`: list of `[u, v, weight]`, vertices numbered from 0

Load one with networkx:

```python
import json, networkx as nx
g = json.load(open("data/instances/graph_00.json"))
G = nx.Graph()
G.add_nodes_from(range(g["num_nodes"]))
G.add_weighted_edges_from(g["edges"])
```
