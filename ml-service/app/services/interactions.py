import json
import re
from itertools import combinations
from pathlib import Path
from typing import Any, Optional
from urllib.parse import quote
import httpx

from app.config import Settings
from app.schemas import (
    DrugDrugInteraction,
    DrugFoodWarning,
    InteractionCheckRequest,
    InteractionCheckResponse,
)
from app.services.normalizer import _lookup_local_brand


DATA_DIR = Path(__file__).resolve().parents[2] / "data"
OPENFDA_LABEL_URL = "https://api.fda.gov/drug/label.json"

_openfda_cache: dict[str, Optional[dict[str, Any]]] = {}


def _load_interactions_seed() -> dict[str, list[dict[str, Any]]]:
    with open(DATA_DIR / "interactions_seed.json", "r", encoding="utf-8") as fh:
        return json.load(fh)


INTERACTIONS_SEED = _load_interactions_seed()


def _canonical_generic(name: str) -> str:
    cleaned = name.strip()
    local_hit = _lookup_local_brand(cleaned, cleaned)
    if local_hit:
        return local_hit[0]
    return cleaned.title()


def _find_seeded_pair(drug_a: str, drug_b: str) -> Optional[DrugDrugInteraction]:
    target = {drug_a.lower(), drug_b.lower()}
    for entry in INTERACTIONS_SEED.get("drug_drug", []):
        pair = {item.lower() for item in entry["pair"]}
        if pair == target:
            return DrugDrugInteraction(
                drug_a=drug_a,
                drug_b=drug_b,
                severity=entry["severity"],
                summary=entry["summary"],
                recommendation=entry["recommendation"],
                source=entry["source"],
                citation_url=entry.get("citation_url"),
            )
    return None


async def _fetch_openfda_label(
    generic_name: str,
    settings: Settings,
) -> Optional[dict[str, Any]]:
    key = generic_name.strip().lower()
    if key in _openfda_cache:
        return _openfda_cache[key]

    params: dict[str, str | int] = {
        "search": f'openfda.generic_name:"{key}"',
        "limit": 1,
    }
    if settings.openfda_api_key.strip():
        params["api_key"] = settings.openfda_api_key.strip()

    try:
        async with httpx.AsyncClient(timeout=settings.http_timeout_seconds) as client:
            resp = await client.get(OPENFDA_LABEL_URL, params=params)
            if resp.status_code == 200:
                results = resp.json().get("results", [])
                if results:
                    _openfda_cache[key] = results[0]
                    return results[0]
    except httpx.HTTPError:
        return None

    _openfda_cache[key] = None
    return None


def _extract_relevant_sentence(text_blocks: list[str], target_drug: str) -> Optional[str]:
    joined = " ".join(text_blocks)
    if not joined:
        return None
    pattern = re.compile(rf"\b{re.escape(target_drug)}\b", re.IGNORECASE)
    if not pattern.search(joined):
        return None

    sentences = re.split(r"(?<=[.!?])\s+", joined)
    for sentence in sentences:
        if pattern.search(sentence):
            clean = re.sub(r"\s+", " ", sentence).strip()
            return clean[:277] + "..." if len(clean) > 280 else clean
    return None


async def _check_openfda_pair(
    drug_a: str,
    drug_b: str,
    settings: Settings,
) -> Optional[DrugDrugInteraction]:
    """Check OpenFDA drug label sections deterministically for drug_a vs drug_b."""
    label_a = await _fetch_openfda_label(drug_a, settings)
    if label_a:
        citation = f"{OPENFDA_LABEL_URL}?search=openfda.generic_name:{quote(drug_a.lower())}"
        contra = _extract_relevant_sentence(label_a.get("contraindications", []), drug_b)
        if contra:
            return DrugDrugInteraction(
                drug_a=drug_a,
                drug_b=drug_b,
                severity="major",
                summary=contra,
                recommendation="Contraindication noted on official FDA label; consult your physician immediately.",
                source="OpenFDA Drug Label",
                citation_url=citation,
            )
        inter = _extract_relevant_sentence(label_a.get("drug_interactions", []), drug_b)
        if inter:
            return DrugDrugInteraction(
                drug_a=drug_a,
                drug_b=drug_b,
                severity="moderate",
                summary=inter,
                recommendation="Potential interaction documented in FDA labeling; verify with your prescribing doctor or pharmacist.",
                source="OpenFDA Drug Label",
                citation_url=citation,
            )

    label_b = await _fetch_openfda_label(drug_b, settings)
    if label_b:
        citation = f"{OPENFDA_LABEL_URL}?search=openfda.generic_name:{quote(drug_b.lower())}"
        contra = _extract_relevant_sentence(label_b.get("contraindications", []), drug_a)
        if contra:
            return DrugDrugInteraction(
                drug_a=drug_a,
                drug_b=drug_b,
                severity="major",
                summary=contra,
                recommendation="Contraindication noted on official FDA label; consult your physician immediately.",
                source="OpenFDA Drug Label",
                citation_url=citation,
            )
        inter = _extract_relevant_sentence(label_b.get("drug_interactions", []), drug_a)
        if inter:
            return DrugDrugInteraction(
                drug_a=drug_a,
                drug_b=drug_b,
                severity="moderate",
                summary=inter,
                recommendation="Potential interaction documented in FDA labeling; verify with your prescribing doctor or pharmacist.",
                source="OpenFDA Drug Label",
                citation_url=citation,
            )
    return None


async def check_medication_interactions(
    payload: InteractionCheckRequest,
    settings: Settings,
    allow_remote: bool = True,
) -> InteractionCheckResponse:
    """Deterministically evaluate drug-drug and drug-food interactions."""
    seen: dict[str, str] = {}
    for med in payload.medications:
        canonical = _canonical_generic(med.generic_name)
        if canonical:
            seen.setdefault(canonical.lower(), canonical)

    unique_drugs = list(seen.values())
    drug_drug: list[DrugDrugInteraction] = []
    drug_food: list[DrugFoodWarning] = []

    for drug_a, drug_b in combinations(unique_drugs, 2):
        hit = _find_seeded_pair(drug_a, drug_b)
        if not hit and allow_remote:
            hit = await _check_openfda_pair(drug_a, drug_b, settings)
        if hit:
            drug_drug.append(hit)

    for drug in unique_drugs:
        drug_lower = drug.lower()
        for entry in INTERACTIONS_SEED.get("drug_food", []):
            if entry["drug"].lower() == drug_lower:
                drug_food.append(
                    DrugFoodWarning(
                        drug=drug,
                        food_or_substance=entry["food_or_substance"],
                        severity=entry["severity"],
                        summary=entry["summary"],
                        source=entry["source"],
                    )
                )

    has_major = any(item.severity == "major" for item in drug_drug) or any(
        item.severity == "major" for item in drug_food
    )

    return InteractionCheckResponse(
        checked_count=len(unique_drugs),
        has_major_interaction=has_major,
        drug_drug_interactions=drug_drug,
        drug_food_warnings=drug_food,
    )
