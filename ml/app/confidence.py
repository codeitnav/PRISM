"""Confidence score for a reconstruction (see docs/schema/confidence.schema.json).

    raw   = alpha*cos_sim + beta*margin_norm + gamma*component_agreement
    score = sigmoid(logit(raw) / T)

The weights and temperature are fixed defaults, not fitted values, so the
score is a heuristic ranking signal rather than a calibrated probability
until a fitted parameter file exists (see `scripts/fit_calibration.py`). If
`models/confidence_calibration.json` (or $CONF_CALIBRATION_PATH) is present, its
alpha/beta/gamma/temperature replace the defaults; explicit CONF_* env vars win.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Optional, Sequence

from app.component_eval import normalize, tokenize

CALIBRATION_PATH = Path(
    os.getenv("CONF_CALIBRATION_PATH", Path(__file__).resolve().parent.parent / "models" / "confidence_calibration.json")
)


def load_calibration(path: Path = CALIBRATION_PATH) -> dict:
    """Fitted {alpha, beta, gamma, temperature} from disk, or {} if absent/invalid."""
    try:
        data = json.loads(Path(path).read_text())
        return {k: float(data[k]) for k in ("alpha", "beta", "gamma", "temperature")}
    except (OSError, ValueError, KeyError, TypeError):
        return {}


_CAL = load_calibration()
ALPHA = float(os.getenv("CONF_ALPHA", _CAL.get("alpha", 0.5)))
BETA = float(os.getenv("CONF_BETA", _CAL.get("beta", 0.2)))
GAMMA = float(os.getenv("CONF_GAMMA", _CAL.get("gamma", 0.3)))
TEMPERATURE = float(os.getenv("CONF_TEMPERATURE", _CAL.get("temperature", 1.0)))

# Practical range of CLIP image-text cosine similarity, rescaled to [0, 1].
CLIP_COS_LOW = 0.15
CLIP_COS_HIGH = 0.35

# Retrieval margins are small in practice; the raw margin is divided by this
# before weighting. The reported component stays raw.
MARGIN_SCALE = 0.10

AGREEMENT_TOP_K = 5

_TYPED_FIELDS = ["style", "medium", "lighting", "tone"]
_EPS = 1e-6


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


def flatten_fields(fields: dict) -> str:
    """Render structured fields as one prompt-like string for CLIP to embed."""
    parts = [fields.get("subject")]
    parts += [fields.get(f) for f in ("style", "medium", "lighting", "tone")]
    parts += list(fields.get("modifiers") or [])
    return ", ".join(p for p in parts if p)


def scale_cos_sim(raw_cosine: float) -> float:
    """Map a raw CLIP image-text cosine onto [0, 1]."""
    return _clamp01((raw_cosine - CLIP_COS_LOW) / (CLIP_COS_HIGH - CLIP_COS_LOW))


def retrieval_margin(similarities: Sequence[float]) -> float:
    """top-1 minus top-2 similarity (0.0 if fewer than two neighbours)."""
    if len(similarities) < 2:
        return 0.0
    ordered = sorted(similarities, reverse=True)
    return _clamp01(ordered[0] - ordered[1])


def _containment(pred_tokens: list[str], ref_tokens: list[str]) -> float:
    """Share of the predicted tokens that appear in the reference."""
    if not pred_tokens:
        return 0.0
    ref = set(ref_tokens)
    return sum(t in ref for t in pred_tokens) / len(pred_tokens)


def _token_f1(a: list[str], b: list[str]) -> float:
    if not a or not b:
        return 0.0
    common = sum(min(a.count(t), b.count(t)) for t in set(a))
    if common == 0:
        return 0.0
    p, r = common / len(a), common / len(b)
    return 2 * p * r / (p + r)


def component_agreement(fields: dict, candidates: Sequence[dict], top_k: int = AGREEMENT_TOP_K) -> float:
    """Agreement between the decomposition and the retrieved neighbours, in [0, 1].

    Neighbours are weighted by retrieval similarity. Per-field terms are averaged
    over those that can be judged: subject token containment and modifier
    presence in the neighbour's prompt, and token F1 for style, medium,
    lighting and tone against the neighbour's labelled field. Returns 0.0
    when there are no neighbours.
    """
    top = list(candidates)[:top_k]
    if not top:
        return 0.0

    weights = [max(float(c.get("similarity", 0.0)), _EPS) for c in top]
    terms: list[float] = []

    def weighted(scores: list[Optional[float]]) -> Optional[float]:
        pairs = [(s, w) for s, w in zip(scores, weights) if s is not None]
        if not pairs:
            return None
        return sum(s * w for s, w in pairs) / sum(w for _, w in pairs)

    subj = tokenize(fields.get("subject"))
    if subj:
        v = weighted([_containment(subj, tokenize(c.get("prompt"))) for c in top])
        if v is not None:
            terms.append(v)

    for name in _TYPED_FIELDS:
        pred = tokenize(fields.get(name))
        if not pred:
            continue
        per_cand: list[Optional[float]] = []
        for c in top:
            ref = tokenize((c.get("structured_fields") or {}).get(name))
            per_cand.append(_token_f1(pred, ref) if ref else None)
        v = weighted(per_cand)
        if v is not None:
            terms.append(v)

    mods = [normalize(m) for m in (fields.get("modifiers") or []) if normalize(m)]
    if mods:
        per_cand = []
        for c in top:
            prompt = normalize(c.get("prompt") or "")
            per_cand.append(sum(m in prompt for m in mods) / len(mods))
        v = weighted(per_cand)
        if v is not None:
            terms.append(v)

    return _clamp01(sum(terms) / len(terms)) if terms else 0.0


def temperature_scale(p: float, temperature: float = TEMPERATURE) -> float:
    """sigmoid(logit(p) / T). T == 1 is the identity; T > 1 pulls toward 0.5."""
    p = min(max(p, _EPS), 1 - _EPS)
    return 1.0 / (1.0 + math.exp(-math.log(p / (1 - p)) / temperature))


def compute_confidence(
    cos_sim: Optional[float],
    margin: float,
    agreement: float,
    *,
    alpha: float = ALPHA,
    beta: float = BETA,
    gamma: float = GAMMA,
    temperature: float = TEMPERATURE,
) -> dict:
    """Combine the components into a Confidence payload.

    cos_sim is the rescaled [0, 1] value, or None if unavailable, in which case
    the remaining weights are renormalised. Reported weights are those used.
    """
    margin_norm = _clamp01(margin / MARGIN_SCALE)
    terms = [(beta, margin_norm), (gamma, agreement)]
    if cos_sim is not None:
        terms.append((alpha, cos_sim))
    total_w = sum(w for w, _ in terms)
    raw = sum(w * v for w, v in terms) / total_w if total_w else 0.0

    used = {"alpha": alpha if cos_sim is not None else 0.0, "beta": beta, "gamma": gamma}
    used = {k: round(v / total_w, 4) for k, v in used.items()} if total_w else used

    return {
        "score": round(temperature_scale(_clamp01(raw), temperature), 4),
        "components": {
            "cos_sim": None if cos_sim is None else round(cos_sim, 4),
            "retrieval_margin": round(margin, 4),
            "component_agreement": round(agreement, 4),
        },
        "weights": used,
    }
