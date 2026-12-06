"""Similarity graph payload for the frontend (see docs/schema/graph.schema.json)."""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

NEIGHBOURS_PER_CANDIDATE = 2
LABEL_MAX_CHARS = 40


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def _label(prompt: str) -> str:
    text = " ".join(prompt.split())
    if not text:
        return "Candidate"
    return text if len(text) <= LABEL_MAX_CHARS else text[: LABEL_MAX_CHARS - 1].rstrip() + "…"


def _style_cluster(candidate: dict) -> Optional[str]:
    """Layout grouping key: the candidate's style, else its medium."""
    sf = candidate.get("structured_fields") or {}
    for key in ("style", "medium"):
        value = sf.get(key)
        if value:
            return str(value).strip().lower()
    return None


def build_graph(
    candidates: Sequence[dict],
    pairwise: Optional[np.ndarray] = None,
    neighbours_per_candidate: int = NEIGHBOURS_PER_CANDIDATE,
) -> dict:
    """Build a Graph payload from ranked candidates.

    pairwise is an optional (N, N) candidate cosine matrix aligned with
    `candidates`; without it only input edges are emitted. Each candidate
    keeps its strongest `neighbours_per_candidate` links to avoid a dense
    graph of near-identical edges.
    """
    nodes = [{"id": "input", "type": "input", "label": "Input", "prompt": None,
              "thumbnail_url": None, "style_cluster": None}]
    edges = []
    seen_ids: set[str] = set()
    kept: list[dict] = []

    for c in candidates:
        if c["id"] in seen_ids or c["id"] == "input":
            continue  # node ids must be unique and 'input' is reserved
        seen_ids.add(c["id"])
        kept.append(c)
        nodes.append({
            "id": c["id"],
            "type": "candidate",
            "label": _label(c["prompt"]),
            "prompt": c["prompt"],
            "thumbnail_url": c.get("thumbnail_url"),
            "style_cluster": _style_cluster(c),
        })
        edges.append({"source": "input", "target": c["id"], "weight": round(_clamp01(c["similarity"]), 4)})

    if pairwise is not None and len(kept) > 1:
        pos: dict[str, int] = {}
        for i, c in enumerate(candidates):
            if c["id"] in seen_ids:
                pos.setdefault(c["id"], i)
        chosen: set[tuple[int, int]] = set()
        for a, ca in enumerate(kept):
            ia = pos[ca["id"]]
            scored = [(float(pairwise[ia, pos[cb["id"]]]), b) for b, cb in enumerate(kept) if b != a]
            for _, b in sorted(scored, reverse=True)[:neighbours_per_candidate]:
                chosen.add((min(a, b), max(a, b)))
        for a, b in sorted(chosen):
            ia, ib = pos[kept[a]["id"]], pos[kept[b]["id"]]
            edges.append({
                "source": kept[a]["id"],
                "target": kept[b]["id"],
                "weight": round(_clamp01(pairwise[ia, ib]), 4),
            })

    return {"nodes": nodes, "edges": edges}
