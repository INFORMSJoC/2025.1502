"""Write the raw-samples pickle as a plain .npz that loads without pickle.

    python scripts/export_raw_samples.py \
        results/raw_samples_Noisy_P1_random_init_10_graphs_cvar.pkl \
        results/raw_samples_Noisy_P1_random_init_10_graphs_cvar.npz

Read it back with max_k_cut.experiment.arrays_to_raw_samples(dict(np.load(path))).
"""

import pickle
import sys

import numpy as np

from max_k_cut.experiment import raw_samples_to_arrays


def export(pkl_path, npz_path):
    with open(pkl_path, "rb") as f:
        raw = pickle.load(f)
    np.savez_compressed(npz_path, **raw_samples_to_arrays(raw))


if __name__ == "__main__":
    export(sys.argv[1], sys.argv[2])
