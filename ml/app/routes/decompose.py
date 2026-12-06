import os

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app.decompose import decompose_reliably
from app.schemas.structured_fields import StructuredFields
from app.sft import render_input

router = APIRouter()

# "lora": the Qwen2.5-VL adapter (accurate, but minutes per image on CPU).
# "fast": rule-based, instant, no model - subject from the caption, the other
# fields parsed from the top retrieved prompts. Use "lora" on a GPU.
DECOMPOSER_MODE = os.getenv("DECOMPOSER_MODE", "lora")
FAST_NEIGHBOURS = 3
FAST_MAX_MODIFIERS = 8


def fast_decompose(request: "DecomposeRequest") -> StructuredFields:
    from app.weak_label import weak_label

    neighbours = ", ".join(request.retrieved_prompts[:FAST_NEIGHBOURS])
    parsed = weak_label(neighbours) if neighbours else StructuredFields(subject="unspecified subject")
    return StructuredFields(
        subject=request.caption.strip(),
        style=parsed.style,
        medium=parsed.medium,
        lighting=parsed.lighting,
        modifiers=parsed.modifiers[:FAST_MAX_MODIFIERS],
        tone=parsed.tone,
        negative_constraints=[],
    )


class DecomposeRequest(BaseModel):
    """Evidence for one image, assembled by the caller from captioning and
    retrieval - mirrors the input app.sft renders training examples from.
    """

    caption: str
    retrieved_prompts: list[str] = []
    pez_prompt: str | None = None


@router.post("/internal/decompose", response_model=StructuredFields)
async def decompose(request: DecomposeRequest) -> StructuredFields:
    if not request.caption.strip():
        raise HTTPException(status_code=422, detail="caption must not be empty")
    if DECOMPOSER_MODE == "fast":
        return fast_decompose(request)
    input_text = render_input(request.caption, request.retrieved_prompts, request.pez_prompt)
    try:
        return decompose_reliably([input_text])[0]
    except Exception as e:
        # Genuinely unavailable: model load failure, out of memory. A failed
        # parse never reaches here - decompose_reliably guarantees a result.
        raise HTTPException(status_code=503, detail=f"decomposition unavailable: {e}")
