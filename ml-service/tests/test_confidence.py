import pytest

from app.config import Settings
from app.schemas import (
    DocumentExtractionResponse,
    ExtractedBiomarker,
    ExtractedMedication,
)
from app.services.confidence import apply_confidence_gate
from app.services.normalizer import normalize_extraction


@pytest.mark.asyncio
async def test_indian_brand_normalization_and_clean_pass():
    extraction = DocumentExtractionResponse(
        document_type="prescription",
        document_date="2026-11-28",
        medications=[
            ExtractedMedication(
                raw_name="Tab. Dolo 650",
                generic_name=None,
                rxcui=None,
                dose="650 mg",
                frequency="1-0-1",
                timing_tags=["morning", "night", "after_food"],
                duration_days=5,
                confidence=0.94,
            )
        ],
    )
    normalized = await normalize_extraction(
        extraction, Settings(gemini_api_key="test"), allow_remote=False
    )
    gated = apply_confidence_gate(normalized, threshold=0.80)

    med = gated.medications[0]
    assert med.generic_name == "Acetaminophen"
    assert med.rxcui == "161"
    assert med.needs_review is False
    assert gated.overall_needs_review is False


@pytest.mark.asyncio
async def test_low_confidence_and_missing_dose_trigger_review():
    extraction = DocumentExtractionResponse(
        document_type="prescription",
        medications=[
            ExtractedMedication(
                raw_name="Tab. Glycomet",
                generic_name="Metformin",
                rxcui=None,
                dose="500 mg",
                frequency="1-0-1",
                confidence=0.62,
                review_reason="Smudged dosage",
            ),
            ExtractedMedication(
                raw_name="Tab. UnknownX",
                generic_name="UnknownX",
                rxcui=None,
                dose="",
                frequency="0-0-1",
                confidence=0.91,
            ),
        ],
    )
    normalized = await normalize_extraction(
        extraction, Settings(gemini_api_key="test"), allow_remote=False
    )
    gated = apply_confidence_gate(normalized, threshold=0.80)

    assert gated.overall_needs_review is True
    assert gated.medications[0].rxcui == "6809"
    assert gated.medications[0].needs_review is True
    assert "0.62" in (gated.medications[0].review_reason or "")
    assert gated.medications[1].needs_review is True
    assert "Missing medication dosage" in (gated.medications[1].review_reason or "")
    assert "RxCUI" in (gated.medications[1].review_reason or "")


@pytest.mark.asyncio
async def test_biomarker_canonicalization_and_bounds_check():
    extraction = DocumentExtractionResponse(
        document_type="lab_report",
        biomarkers=[
            ExtractedBiomarker(
                raw_name="Glycosylated Hemoglobin (HbA1c)",
                canonical_name="Glycosylated Hemoglobin",
                value=8.2,
                unit="%",
                ref_low=4.0,
                ref_high=5.6,
                flag="normal",  # Intentionally stale to test deterministic recompute
                confidence=0.96,
            ),
            ExtractedBiomarker(
                raw_name="HbA1c",
                canonical_name="HbA1c",
                value=88.0,  # Implausible value
                unit="%",
                confidence=0.95,
            ),
        ],
    )
    normalized = await normalize_extraction(
        extraction, Settings(gemini_api_key="test"), allow_remote=False
    )
    gated = apply_confidence_gate(normalized, threshold=0.80)

    assert gated.biomarkers[0].canonical_name == "HbA1c"
    assert gated.biomarkers[0].flag == "high"
    assert gated.biomarkers[0].needs_review is False

    assert gated.biomarkers[1].needs_review is True
    assert "plausible" in (gated.biomarkers[1].review_reason or "").lower()
    assert gated.overall_needs_review is True
