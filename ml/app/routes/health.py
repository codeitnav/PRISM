import os
from datetime import datetime, timezone

from fastapi import APIRouter

router = APIRouter()


@router.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "service": "ml",
        "decomposer_mode": os.getenv("DECOMPOSER_MODE", "lora"),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
