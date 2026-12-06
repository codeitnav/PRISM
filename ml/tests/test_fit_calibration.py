import json

import numpy as np

from app import confidence as c
from scripts import fit_calibration as f


def _synthetic(n=300, seed=0):
    rng = np.random.default_rng(seed)
    agr = rng.random(n)
    mar = rng.random(n)
    cos = rng.random(n)
    y = (rng.random(n) < agr).astype(float)  # label driven by agreement only
    return np.stack([cos, mar, agr], axis=1), y


def test_fit_recovers_the_informative_component_and_beats_baseline():
    x, y = _synthetic()
    r = f.fit(x, y)
    assert r["gamma"] >= 0.8
    assert r["log_loss"] < r["baseline_log_loss"]
    assert abs(r["alpha"] + r["beta"] + r["gamma"] - 1) < 1e-6


def test_fit_handles_missing_cos_sim():
    x, y = _synthetic()
    x[:, 0] = np.nan
    assert f.fit(x, y)["alpha"] >= 0  # no crash, NaN term dropped


def test_load_calibration_reads_file_and_ignores_bad_ones(tmp_path):
    good = tmp_path / "g.json"
    good.write_text(json.dumps({"alpha": 0.1, "beta": 0.2, "gamma": 0.7, "temperature": 1.5}))
    assert c.load_calibration(good)["temperature"] == 1.5
    assert c.load_calibration(tmp_path / "missing.json") == {}
    bad = tmp_path / "b.json"
    bad.write_text("{not json")
    assert c.load_calibration(bad) == {}
