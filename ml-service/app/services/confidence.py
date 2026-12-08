import re
from typing import Optional

from app.schemas import (
    BiomarkerFlag,
    DocumentExtractionResponse,
    ExtractedBiomarker,
    ExtractedMedication,
)
from app.services.normalizer import BIOMARKER_DATA


DOSE_PATTERN = re.compile(
    r"(\d+(?:\.\d+)?)\s*(mg|mcg|ug|g|ml|iu|units?|%|drops?|tabs?|tablets?|caps?|capsules?)\b",
    re.IGNORECASE,
)


def _validate_medication(med: ExtractedMedication, threshold: float) -> ExtractedMedication:
    reasons: list[str] = []
    if med.review_reason:
        reasons.append(med.review_reason)

    if med.confidence < threshold:
        reasons.append(
            f"Low extraction confidence ({med.confidence:.2f} < {threshold:.2f})."
        )

    dose_clean = med.dose.strip()
    if not dose_clean:
        reasons.append("Missing medication dosage.")
    else:
        match = DOSE_PATTERN.search(dose_clean)
        if not match:
            reasons.append(f"Unrecognized dosage format '{dose_clean}'.")
        else:
            numeric_val = float(match.group(1))
            unit = match.group(2).lower()
            if numeric_val <= 0 or (unit == "mg" and numeric_val > 5000):
                reasons.append(f"Unusual dosage value '{dose_clean}'; please double-check.")

    if not med.frequency.strip():
        reasons.append("Missing dosing frequency.")

    if not med.generic_name or not med.rxcui:
        reasons.append("Could not resolve standard RxCUI drug code; please confirm drug name.")

    if reasons:
        med.needs_review = True
        med.review_reason = "; ".join(dict.fromkeys(reasons))
    else:
        med.needs_review = False
        med.review_reason = None

    return med


def _compute_flag(bio: ExtractedBiomarker) -> BiomarkerFlag:
    if bio.ref_low is not None and bio.value < bio.ref_low:
        return "critical" if bio.flag == "critical" else "low"
    if bio.ref_high is not None and bio.value > bio.ref_high:
        return "critical" if bio.flag == "critical" else "high"
    if bio.ref_low is not None or bio.ref_high is not None:
        return "normal"
    return bio.flag


def _validate_biomarker(bio: ExtractedBiomarker, threshold: float) -> ExtractedBiomarker:
    reasons: list[str] = []
    if bio.review_reason:
        reasons.append(bio.review_reason)

    if bio.confidence < threshold:
        reasons.append(
            f"Low extraction confidence ({bio.confidence:.2f} < {threshold:.2f})."
        )

    if not bio.unit.strip():
        reasons.append("Missing measurement unit.")

    defaults = BIOMARKER_DATA.get("defaults", {}).get(bio.canonical_name, {})
    min_p = defaults.get("min_plausible")
    max_p = defaults.get("max_plausible")
    if bio.value < 0 or (
        min_p is not None and max_p is not None and not (min_p <= bio.value <= max_p)
    ):
        reasons.append(
            f"Value {bio.value} {bio.unit} falls outside plausible clinical bounds."
        )

    bio.flag = _compute_flag(bio)

    if reasons:
        bio.needs_review = True
        bio.review_reason = "; ".join(dict.fromkeys(reasons))
    else:
        bio.needs_review = False
        bio.review_reason = None

    return bio


def apply_confidence_gate(
    extraction: DocumentExtractionResponse,
    threshold: float = 0.80,
) -> DocumentExtractionResponse:
    """Apply deterministic confidence thresholds and clinical sanity rules."""
    extraction.medications = [
        _validate_medication(med, threshold) for med in extraction.medications
    ]
    extraction.biomarkers = [
        _validate_biomarker(bio, threshold) for bio in extraction.biomarkers
    ]
    extraction.overall_needs_review = any(
        med.needs_review for med in extraction.medications
    ) or any(bio.needs_review for bio in extraction.biomarkers)
    return extraction
