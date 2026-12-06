from fastapi import APIRouter

from app.graph import build_graph
from app.schemas.candidate import Candidate
from app.schemas.graph import Graph

router = APIRouter()


@router.post("/internal/graph", response_model=Graph)
async def graph(candidates: list[Candidate]) -> dict:
    """Build the similarity graph from `/internal/retrieve` output."""
    cands = [c.model_dump() for c in candidates]
    pairwise = None
    if len(cands) > 1:
        try:
            from app.retrieval import candidate_similarity_matrix

            pairwise = candidate_similarity_matrix([c["id"] for c in cands])
        except Exception:
            pairwise = None  # fall back to input edges only
    return build_graph(cands, pairwise)
