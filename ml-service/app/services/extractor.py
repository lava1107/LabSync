from typing import Literal
from google import genai
from google.genai import types

from app.config import Settings
from app.schemas import DocumentExtractionResponse


EXTRACTION_SYSTEM_PROMPT = """
You are a precision clinical document data extractor.
Extract structured data from the attached prescription or laboratory report images.

Rules:
1. Classify `document_type` accurately as "prescription" or "lab_report".
2. Extract `document_date` in YYYY-MM-DD format if visible, otherwise null.
3. For prescriptions, extract every medication into `medications`:
   - `raw_name`: exact text written on the prescription (e.g. "Tab. Dolo 650").
   - `generic_name`: active ingredient if known (e.g. "Acetaminophen"), else null.
   - `rxcui`: leave null (resolved downstream deterministically).
   - `dose`: strength/dosage (e.g. "650 mg"). If illegible or missing, return "" and lower confidence.
   - `frequency`: dosing pattern (e.g. "1-0-1", "once daily") or "" if unclear.
   - `timing_tags`: list from ["morning", "afternoon", "night", "before_food", "after_food", "bedtime"] when stated or implied by 1-0-1 notation.
   - `duration_days`: integer days if specified, else null.
4. For lab reports, extract every test row into `biomarkers`:
   - `raw_name`: exact test name printed on the report.
   - `canonical_name`: standard short name (e.g. "HbA1c", "LDL", "Fasting Glucose", "Creatinine").
   - `value`: numeric test result.
   - `unit`: measurement unit (e.g. "%", "mg/dL").
   - `ref_low` / `ref_high`: numeric reference range bounds if printed, else null.
   - `flag`: "normal", "high", "low", or "critical".
5. Confidence calibration:
   - Score `confidence` between 0.0 and 1.0 honestly per item.
   - Use < 0.75 whenever handwriting is smudged, digits are ambiguous, scan contrast is poor, or units/doses are partially cut off.
   - Set `needs_review: true` and provide a concise `review_reason` explaining what needs human confirmation whenever uncertain.
   - Never guess or invent missing numbers.
""".strip()


def _is_configured_key(api_key: str) -> bool:
    """Return True if a non-placeholder Gemini API key is present."""
    cleaned = api_key.strip()
    return bool(cleaned) and cleaned != "your_gemini_api_key_here"


async def extract_with_vlm(
    page_images: list[bytes],
    settings: Settings,
    document_type_hint: Literal["prescription", "lab_report", "auto"] = "auto",
) -> DocumentExtractionResponse:
    """Run Gemini Vision structured extraction on preprocessed PNG page bytes."""
    if not _is_configured_key(settings.gemini_api_key):
        raise RuntimeError(
            "GEMINI_API_KEY is not configured in ml-service/.env. "
            "Set a valid key to run live extraction."
        )

    hint_instruction = (
        f"Document type hint from uploader: '{document_type_hint}'."
        if document_type_hint != "auto"
        else "Automatically detect whether this is a 'prescription' or 'lab_report'."
    )

    parts: list[types.Part] = [
        types.Part.from_text(text=f"{EXTRACTION_SYSTEM_PROMPT}\n\n{hint_instruction}")
    ]
    for img_bytes in page_images:
        parts.append(types.Part.from_bytes(data=img_bytes, mime_type="image/png"))

    client = genai.Client(api_key=settings.gemini_api_key)
    response = await client.aio.models.generate_content(
        model=settings.gemini_model,
        contents=parts,
        config=types.GenerateContentConfig(
            temperature=0.1,
            response_mime_type="application/json",
            response_schema=DocumentExtractionResponse,
        ),
    )

    if response.parsed is not None and isinstance(response.parsed, DocumentExtractionResponse):
        return response.parsed

    if not response.text:
        raise RuntimeError("Vision extractor returned an empty response.")

    return DocumentExtractionResponse.model_validate_json(response.text)
