import json

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app.confidence import (
    component_agreement,
    compute_confidence,
    flatten_fields,
    retrieval_margin,
    scale_cos_sim,
)
from app.schemas.candidate import Candidate
from app.schemas.confidence import Confidence
from app.schemas.structured_fields import StructuredFields

router = APIRouter()


@router.post("/internal/confidence", response_model=Confidence)
async def confidence(
    image: UploadFile = File(...),
    structured_fields: str = Form(...),
    candidates: str = Form(...),
) -> dict:
    """Score a reconstruction. `structured_fields` and `candidates` are JSON strings."""
    try:
        fields = StructuredFields.model_validate_json(structured_fields).model_dump()
        cands = [Candidate.model_validate(c).model_dump() for c in json.loads(candidates)]
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"invalid payload: {e}")

    margin = retrieval_margin([c["similarity"] for c in cands])
    agreement = component_agreement(fields, cands)

    # cos_sim is optional: if CLIP is unavailable the score is still returned.
    try:
        from app.embed import embed_clip_texts, embed_images

        img_vec = embed_images([await image.read()])[0]
        txt_vec = embed_clip_texts([flatten_fields(fields)])[0]
        cos = scale_cos_sim(float(img_vec @ txt_vec))
    except Exception:
        cos = None

    return compute_confidence(cos, margin, agreement)
