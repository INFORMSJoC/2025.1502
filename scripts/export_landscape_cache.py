"""Convert the notebook's CVaR landscape pickle into a compressed npz (float32)."""
import pickle, sys
import numpy as np

src, dst = sys.argv[1], sys.argv[2]
with open(src, "rb") as f:
    c = pickle.load(f)
out = {"alpha": np.float64(c["alpha"]),
       "gamma_vals": np.linspace(0, 2 * np.pi, 1000),
       "beta_vals": np.linspace(0, np.pi, 1000)}
for label, land in c["landscapes"].items():
    k = label.replace(" ", "_").replace("(", "").replace(")", "")
    out[f"landscape_{k}"] = land.astype(np.float32)
    out[f"optimum_{k}"] = np.array(c["optima"][label], dtype=float)
np.savez_compressed(dst, **out)
print("wrote", dst)
