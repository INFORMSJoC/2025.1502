"""Write the experiment graphs from the raw-samples pickle to data/instances/*.json.

Usage: python scripts/export_instances.py results/raw_samples_Noisy_P1_random_init_10_graphs_cvar.pkl data/instances
"""
import pickle, sys, json, os
src, outdir = sys.argv[1], sys.argv[2]
K = 3
with open(src,'rb') as f: d=pickle.load(f)
os.makedirs(outdir, exist_ok=True)
graphs = sorted(k[0] for k in d if k[1]=='graph_edges')
for g in graphs:
    edges = d[(g,'graph_edges',None)]
    nvars = d[(g,'XY Mixer',None)]['x'].shape[-1]
    n = nvars // K
    rec = {"instance": g, "num_nodes": n, "k": K, "edge_probability": 0.5,
           "edges": [[int(u), int(v), int(a['weight'])] for u,v,a in edges]}
    with open(os.path.join(outdir, f"graph_{g:02d}.json"),'w') as f: json.dump(rec, f, indent=1)
    print(g, n, len(edges), [e[2] for e in rec["edges"]])
