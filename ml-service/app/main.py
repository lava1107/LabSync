from typing import Literal
from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile, status

from app.config import Settings, get_settings
from app.schemas import (
    DocumentExtractionResponse,
    ExplainLabsRequest,
    ExplainLabsResponse,
    InteractionCheckRequest,
    InteractionCheckResponse,
)
from app.services.confidence import apply_confidence_gate
from app.services.explainer import explain_lab_trends
from app.services.extractor import extract_with_vlm
from app.services.interactions import check_medication_interactions
from app.services.normalizer import normalize_extraction
from app.services.preprocessor import preprocess_document


app = FastAPI(
    title="Clinical Document Extraction & Safety Service",
    version="1.0.0",
    description=(
        "Confidence-gated prescription and lab report extraction paired with "
        "deterministic RxNorm/OpenFDA interaction checks."
    ),
)


@app.get("/health")
def health_check(settings: Settings = Depends(get_settings)) -> dict[str, str]:
    """Simple liveness endpoint."""
    return {
        "status": "ok",
        "model": settings.gemini_model,
    }


@app.post("/extract-document", response_model=DocumentExtractionResponse)
async def extract_document(
    file: UploadFile = File(...),
    document_type_hint: Literal["prescription", "lab_report", "auto"] = Form("auto"),
    settings: Settings = Depends(get_settings),
) -> DocumentExtractionResponse:
    """Extract medications or biomarkers from an image/PDF and apply confidence gating."""
    raw_bytes = await file.read()
    try:
        page_images = preprocess_document(
            raw_bytes,
            filename=file.filename or "",
            content_type=file.content_type or "",
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    try:
        raw_extraction = await extract_with_vlm(
            page_images=page_images,
            settings=settings,
            document_type_hint=document_type_hint,
        )
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Document extraction failed: {exc}",
        ) from exc

    normalized = await normalize_extraction(raw_extraction, settings=settings)
    return apply_confidence_gate(normalized, threshold=settings.confidence_threshold)


@app.post("/check-interactions", response_model=InteractionCheckResponse)
async def check_interactions(
    payload: InteractionCheckRequest,
    settings: Settings = Depends(get_settings),
) -> InteractionCheckResponse:
    """Check verified medications against deterministic drug-drug and drug-food rules."""
    return await check_medication_interactions(payload, settings=settings)


@app.post("/explain-labs", response_model=ExplainLabsResponse)
async def explain_labs(
    payload: ExplainLabsRequest,
    settings: Settings = Depends(get_settings),
) -> ExplainLabsResponse:
    """Generate a plain-language summary of longitudinal lab biomarker readings."""
    return await explain_lab_trends(payload, settings=settings)
