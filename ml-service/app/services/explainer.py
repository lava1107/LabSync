from collections import defaultdict
from google import genai
from google.genai import types

from app.config import Settings
from app.schemas import (
    BiomarkerTrendItem,
    ExplainLabsRequest,
    ExplainLabsResponse,
    LabReadingInput,
    TrendDirection,
)
from app.services.extractor import _is_configured_key
from app.services.normalizer import BIOMARKER_DATA


EXPLAINER_SYSTEM_PROMPT = """
You are a patient-friendly health literacy assistant.
Rewrite the provided laboratory trend data into clear, calm, plain English.

Strict clinical safety rules:
1. NEVER diagnose a disease or prescribe/adjust any medication dose.
2. NEVER contradict the numeric values or direction ("improving", "worsening", "stable") supplied.
3. Keep explanations concise (1-2 sentences per biomarker).
4. Provide 2-3 practical, respectful questions the patient can ask their doctor.
5. Always preserve the non-diagnostic disclaimer.
""".strip()


def _distance_outside_range(value: float, ref_low: float | None, ref_high: float | None) -> float:
    if ref_low is not None and value < ref_low:
        return ref_low - value
    if ref_high is not None and value > ref_high:
        return value - ref_high
    return 0.0


def _compute_direction(series: list[LabReadingInput], canonical_name: str) -> TrendDirection:
    if len(series) < 2:
        return "stable"

    prev_reading = series[-2]
    latest_reading = series[-1]
    defaults = BIOMARKER_DATA.get("defaults", {}).get(canonical_name, {})
    ref_low = defaults.get("ref_low")
    ref_high = defaults.get("ref_high")

    if ref_low is not None or ref_high is not None:
        prev_dist = _distance_outside_range(prev_reading.value, ref_low, ref_high)
        latest_dist = _distance_outside_range(latest_reading.value, ref_low, ref_high)
        if prev_dist == 0.0 and latest_dist == 0.0:
            return "stable"
        if abs(latest_dist - prev_dist) <= 1e-6:
            return "stable"
        return "improving" if latest_dist < prev_dist else "worsening"

    if prev_reading.flag != "normal" and latest_reading.flag == "normal":
        return "improving"
    if prev_reading.flag == "normal" and latest_reading.flag != "normal":
        return "worsening"
    return "stable"


def _build_deterministic_explanation(payload: ExplainLabsRequest) -> ExplainLabsResponse:
    if not payload.readings:
        return ExplainLabsResponse(
            summary="No verified lab readings are available yet to summarize.",
            trends=[],
            doctor_questions=[
                "Which baseline blood tests should we track at my next checkup?"
            ],
        )

    grouped: dict[str, list[LabReadingInput]] = defaultdict(list)
    for reading in payload.readings:
        grouped[reading.canonical_name].append(reading)

    trends: list[BiomarkerTrendItem] = []
    abnormal_names: list[str] = []
    questions: list[str] = []

    for canon_name, items in grouped.items():
        ordered = sorted(items, key=lambda r: r.report_date)
        latest = ordered[-1]
        direction = _compute_direction(ordered, canon_name)
        defaults = BIOMARKER_DATA.get("defaults", {}).get(canon_name, {})
        ref_low = defaults.get("ref_low")
        ref_high = defaults.get("ref_high")
        range_text = (
            f" (typical reference {ref_low}–{ref_high} {latest.unit})"
            if ref_low is not None and ref_high is not None
            else ""
        )

        if len(ordered) >= 2:
            prev = ordered[-2]
            comparison = (
                f"compared to your previous {prev.value:g} {prev.unit} reading on {prev.report_date}"
            )
        else:
            comparison = f"recorded on {latest.report_date}"

        status_phrase = (
            "within the typical reference range"
            if latest.flag == "normal"
            else f"marked {latest.flag}{range_text}"
        )

        explanation = (
            f"Your latest {canon_name} is {latest.value:g} {latest.unit}, {status_phrase}, "
            f"{comparison}."
        )

        trends.append(
            BiomarkerTrendItem(
                canonical_name=canon_name,
                direction=direction,
                latest_value=latest.value,
                unit=latest.unit,
                plain_explanation=explanation,
            )
        )

        if latest.flag != "normal":
            abnormal_names.append(f"{canon_name} ({latest.value:g} {latest.unit})")
            questions.append(
                f"My {canon_name} is {latest.value:g} {latest.unit} ({direction}) — "
                "what target range and lifestyle or follow-up steps do you recommend?"
            )

    if abnormal_names:
        summary = (
            f"For {payload.patient_name}, the latest results show elevated/out-of-range "
            f"readings for {', '.join(abnormal_names)}."
        )
    else:
        summary = (
            f"For {payload.patient_name}, all tracked readings in this review are within "
            "typical reference ranges."
        )

    if not questions:
        questions.append(
            "My recent readings are within normal ranges — how often should I repeat these tests?"
        )

    return ExplainLabsResponse(
        summary=summary,
        trends=trends,
        doctor_questions=questions[:3],
    )


async def explain_lab_trends(
    payload: ExplainLabsRequest,
    settings: Settings,
    use_llm: bool = True,
) -> ExplainLabsResponse:
    """Compute deterministic trends and optionally polish phrasing with Gemini."""
    baseline = _build_deterministic_explanation(payload)
    if not payload.readings or not use_llm or not _is_configured_key(settings.gemini_api_key):
        return baseline

    trend_context = "\n".join(
        f"- {t.canonical_name}: latest={t.latest_value:g} {t.unit}, direction={t.direction}"
        for t in baseline.trends
    )
    prompt = (
        f"{EXPLAINER_SYSTEM_PROMPT}\n\n"
        f"Patient: {payload.patient_name}\n"
        f"Computed Trends:\n{trend_context}\n"
        f"Raw baseline notes:\n{baseline.summary}"
    )

    try:
        client = genai.Client(api_key=settings.gemini_api_key)
        response = await client.aio.models.generate_content(
            model=settings.gemini_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.2,
                response_mime_type="application/json",
                response_schema=ExplainLabsResponse,
            ),
        )
        if response.parsed is not None and isinstance(response.parsed, ExplainLabsResponse):
            parsed = response.parsed
        elif response.text:
            parsed = ExplainLabsResponse.model_validate_json(response.text)
        else:
            return baseline

        # Preserve deterministic trend numbers & directions regardless of phrasing
        baseline_map = {t.canonical_name: t for t in baseline.trends}
        for trend in parsed.trends:
            if trend.canonical_name in baseline_map:
                ref = baseline_map[trend.canonical_name]
                trend.direction = ref.direction
                trend.latest_value = ref.latest_value
                trend.unit = ref.unit
        if not parsed.trends:
            parsed.trends = baseline.trends
        return parsed
    except Exception:
        return baseline
