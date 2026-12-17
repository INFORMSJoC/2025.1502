import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np

from max_k_cut.experiment import arrays_to_raw_samples, raw_samples_to_arrays

ROOT = Path(__file__).resolve().parents[1]
PKL = ROOT / "results" / "raw_samples_Noisy_P1_random_init_10_graphs_cvar.pkl"


def _same(a, b):
    assert a.keys() == b.keys()
    for key in a:
        if isinstance(a[key], dict):
            assert a[key].keys() == b[key].keys()
            for field in a[key]:
                np.testing.assert_array_equal(a[key][field], b[key][field])
                assert a[key][field].dtype == b[key][field].dtype
        else:
            assert sorted((u, v, d["weight"]) for u, v, d in a[key]) == \
                sorted((u, v, d["weight"]) for u, v, d in b[key])


def test_arrays_round_trip_to_the_pickle():
    with open(PKL, "rb") as f:
        raw = pickle.load(f)
    arrays = raw_samples_to_arrays(raw)
    assert all(isinstance(v, np.ndarray) and v.dtype != object for v in arrays.values())
    _same(raw, arrays_to_raw_samples(arrays))


def test_export_script_writes_npz_that_loads_without_pickle(tmp_path):
    out = tmp_path / "raw.npz"
    proc = subprocess.run([sys.executable, str(ROOT / "scripts" / "export_raw_samples.py"),
                           str(PKL), str(out)], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    with np.load(out, allow_pickle=False) as data:
        arrays = dict(data)
    with open(PKL, "rb") as f:
        raw = pickle.load(f)
    _same(raw, arrays_to_raw_samples(arrays))
