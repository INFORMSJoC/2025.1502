import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "rerun_penalized_models.py"
NPZ = ROOT / "results" / "Noisy_Results_P1_random_init_10_graphs_cvar_violations.npz"
PKL = ROOT / "results" / "raw_samples_Noisy_P1_random_init_10_graphs_cvar.pkl"


def run_script(tmp_path, *extra):
    out_npz, out_pkl = tmp_path / "results.npz", tmp_path / "raw.pkl"
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--noiseless", "--graphs", "0",
         "--shots", "64", "--maxiter", "2",
         "--out-results", str(out_npz), "--out-raw", str(out_pkl), *extra],
        capture_output=True, text=True, cwd=ROOT)
    assert proc.returncode == 0, proc.stderr
    return proc.stdout, dict(np.load(out_npz)), out_pkl


def test_noiseless_smoke_run_updates_graph_0_at_t_half_and_one(tmp_path):
    stdout, new, out_pkl = run_script(tmp_path)
    old = dict(np.load(NPZ))
    assert set(new) == set(old)
    # t = 0 column and the other graphs are untouched.
    np.testing.assert_array_equal(new["QUBO_EXP_VALS"][:, 0], old["QUBO_EXP_VALS"][:, 0])
    np.testing.assert_array_equal(new["QUBO_EXP_VALS"][1:], old["QUBO_EXP_VALS"][1:])
    with open(out_pkl, "rb") as f:
        raw = pickle.load(f)
    assert raw[(0, "QUBO", 1)]["x"].shape[0] <= 64
    from max_k_cut.experiment import arrays_to_raw_samples
    exported = arrays_to_raw_samples(dict(np.load(tmp_path / "raw.npz", allow_pickle=False)))
    np.testing.assert_array_equal(exported[(0, "QUBO", 1)]["x"], raw[(0, "QUBO", 1)]["x"])
    assert "Means over the 10 graphs" in stdout
    assert "t=0.50" in stdout and "t=1.00" in stdout


def test_tight_and_baseline_rerun_updates_only_t_zero_and_xy(tmp_path):
    stdout, new, out_pkl = run_script(tmp_path, "--t", "0", "--xy-baselines")
    old = dict(np.load(NPZ))
    with open(PKL, "rb") as f:
        old_raw = pickle.load(f)
    with open(out_pkl, "rb") as f:
        raw = pickle.load(f)
    # t = 0 and the XY baselines of graph 0 are rerun.
    assert raw[(0, "QUBO", 0)]["x"].shape[0] <= 64
    assert raw[(0, "XY Mixer", None)]["x"].shape[0] <= 64
    assert raw[(0, "XY Mixer (No Agg)", None)]["x"].shape[0] <= 64
    # t = 0.5 and t = 1, and the other graphs, keep the stored results.
    np.testing.assert_array_equal(raw[(0, "QUBO", 1)]["x"], old_raw[(0, "QUBO", 1)]["x"])
    np.testing.assert_array_equal(new["QUBO_EXP_VALS"][:, 1:], old["QUBO_EXP_VALS"][:, 1:])
    np.testing.assert_array_equal(new["QUBO_EXP_VALS"][1:], old["QUBO_EXP_VALS"][1:])
    np.testing.assert_array_equal(new["XY_MIXER_EXP_VALS"][1:], old["XY_MIXER_EXP_VALS"][1:])
    assert "XY Mixer" in stdout


def test_runs_are_reproducible_with_the_same_seed(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    _, first, _ = run_script(tmp_path / "a")
    _, second, _ = run_script(tmp_path / "b")
    for key in first:
        np.testing.assert_array_equal(first[key], second[key])


def test_noise_model_snapshot_round_trips_exactly(tmp_path):
    from qiskit_aer.noise import NoiseModel
    from qiskit_ibm_runtime.fake_provider import FakeManilaV2
    sys.path.insert(0, str(ROOT / "scripts"))
    import rerun_penalized_models as rpm
    nm = NoiseModel.from_backend(FakeManilaV2())
    path = tmp_path / "noise.pkl"
    rpm.save_noise_model(nm, path)
    assert rpm.load_noise_model(path) == nm
