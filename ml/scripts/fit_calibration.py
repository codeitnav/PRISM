"""Fit confidence weights (alpha/beta/gamma) and temperature from labelled examples.

Input: JSONL, one object per reconstruction:
  {"cos_sim": 0.62|null, "retrieval_margin": 0.03, "component_agreement": 0.4, "label": 1}
`label` is 1/0 (or a value in [0, 1]) for "was this a good reconstruction"; how
you define that is up to you. cos_sim is the rescaled [0, 1] value as reported
in the API's `confidence.components`.

Output: JSON with alpha/beta/gamma/temperature, written to
models/confidence_calibration.json by default, which app.confidence loads
on startup. Minimises log loss by grid search (weights on a simplex, then T).

  python -m scripts.fit_calibration data/confidence_labels.jsonl
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from app.confidence import MARGIN_SCALE, _EPS

DEFAULT_OUT = Path(__file__).resolve().parent.parent / "models" / "confidence_calibration.json"
TEMPS = np.round(np.arange(0.25, 4.01, 0.05), 2)


def _raw(x: np.ndarray, w: tuple[float, float, float]) -> np.ndarray:
    """Weighted mean of (cos, margin_norm, agreement); NaN cos drops that term."""
    wa, wb, wg = w
    cos, mar, agr = x[:, 0], x[:, 1], x[:, 2]
    has = ~np.isnan(cos)
    num = wb * mar + wg * agr + np.where(has, wa * np.nan_to_num(cos), 0.0)
    den = wb + wg + np.where(has, wa, 0.0)
    return np.clip(num / np.maximum(den, _EPS), 0.0, 1.0)


def _scaled(raw: np.ndarray, t: float) -> np.ndarray:
    p = np.clip(raw, _EPS, 1 - _EPS)
    return 1.0 / (1.0 + np.exp(-np.log(p / (1 - p)) / t))


def log_loss(p: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def fit(x: np.ndarray, y: np.ndarray, step: float = 0.1) -> dict:
    n = round(1 / step)
    best = None
    for i, j in itertools.product(range(n + 1), repeat=2):
        if i + j > n:
            continue
        w = (i * step, j * step, (n - i - j) * step)
        raw = _raw(x, w)
        for t in TEMPS:
            loss = log_loss(_scaled(raw, float(t)), y)
            if best is None or loss < best[0]:
                best = (loss, w, float(t))
    loss, (a, b, g), t = best
    base = log_loss(np.full_like(y, y.mean()), y)
    return {"alpha": round(a, 4), "beta": round(b, 4), "gamma": round(g, 4), "temperature": t,
            "log_loss": round(loss, 4), "baseline_log_loss": round(base, 4), "n": int(len(y))}


def load_rows(path: Path) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        cos = r.get("cos_sim")
        xs.append([np.nan if cos is None else cos,
                   min(max(r["retrieval_margin"] / MARGIN_SCALE, 0.0), 1.0),
                   r["component_agreement"]])
        ys.append(float(r["label"]))
    return np.array(xs, dtype=float), np.array(ys, dtype=float)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("labels", type=Path)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    x, y = load_rows(args.labels)
    if len(y) < 30:
        raise SystemExit(f"need at least 30 labelled examples, got {len(y)}")
    result = fit(x, y)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
