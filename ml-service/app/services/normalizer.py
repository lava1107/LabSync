import json
import re
from pathlib import Path
from typing import Any, Optional
import httpx

from app.config import Settings
from app.schemas import DocumentExtractionResponse


DATA_DIR = Path(__file__).resolve().parents[2] / "data"
RXNORM_BASE_URL = "https://rxnav.nlm.nih.gov/REST"

_rxnorm_cache: dict[str, tuple[Optional[str], Optional[str]]] = {}


def _load_json(filename: str) -> dict[str, Any]:
    with open(DATA_DIR / filename, "r", encoding="utf-8") as fh:
        return json.load(fh)


INDIAN_BRANDS: dict[str, dict[str, str]] = _load_json("indian_brands.json")
BIOMARKER_DATA: dict[str, Any] = _load_json("biomarker_aliases.json")


def _clean_drug_query(name: str) -> str:
    """Strip dosage forms (Tab., Cap.) and trailing strength tokens for lookup."""
    cleaned = name.strip().lower()
    cleaned = re.sub(r"^(tab\.?|tablet|cap\.?|capsule|syp\.?|syrup|inj\.?|drops?)\s+", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _lookup_local_brand(raw_name: str, generic_name: Optional[str]) -> Optional[tuple[str, str]]:
    """Match against curated Indian brand and common generic seed dictionary."""
    candidates: list[str] = []
    if raw_name:
        cleaned_raw = _clean_drug_query(raw_name)
        candidates.append(cleaned_raw)
        # Also try stripping trailing strength e.g. "dolo 650" -> "dolo", "brufen 400" -> "brufen"
        no_strength = re.sub(r"\s+\d+(?:\.\d+)?\s*(?:mg|mcg|g|ml|iu)?$", "", cleaned_raw).strip()
        if no_strength and no_strength != cleaned_raw:
            candidates.append(no_strength)
    if generic_name:
        candidates.append(_clean_drug_query(generic_name))

    for candidate in candidates:
        if candidate in INDIAN_BRANDS:
            entry = INDIAN_BRANDS[candidate]
            return entry["generic_name"], entry["rxcui"]
    return None


async def _lookup_rxnorm_api(
    term: str,
    timeout_seconds: float,
) -> tuple[Optional[str], Optional[str]]:
    """Query NLM RxNorm API with in-memory caching and safe fallback."""
    cache_key = term.strip().lower()
    if not cache_key:
        return None, None
    if cache_key in _rxnorm_cache:
        return _rxnorm_cache[cache_key]

    try:
        async with httpx.AsyncClient(timeout=timeout_seconds) as client:
            resp = await client.get(
                f"{RXNORM_BASE_URL}/rxcui.json",
                params={"name": cache_key, "search": 1},
            )
            if resp.status_code == 200:
                ids = resp.json().get("idGroup", {}).get("rxnormId", [])
                if ids:
                    rxcui = str(ids[0])
                    result = (term.strip().title(), rxcui)
                    _rxnorm_cache[cache_key] = result
                    return result

            approx_resp = await client.get(
                f"{RXNORM_BASE_URL}/approximateTerm.json",
                params={"term": cache_key, "maxEntries": 1},
            )
            if approx_resp.status_code == 200:
                candidates = (
                    approx_resp.json()
                    .get("approximateGroup", {})
                    .get("candidate", [])
                )
                if candidates:
                    top = candidates[0]
                    rxcui = str(top.get("rxcui", "")) or None
                    resolved_name = top.get("name") or term.strip().title()
                    if rxcui:
                        result = (resolved_name, rxcui)
                        _rxnorm_cache[cache_key] = result
                        return result
    except httpx.HTTPError:
        # Network issues should trigger human review rather than crashing extraction.
        return None, None

    _rxnorm_cache[cache_key] = (None, None)
    return None, None


async def resolve_medication(
    raw_name: str,
    generic_name: Optional[str],
    settings: Settings,
    allow_remote: bool = True,
) -> tuple[Optional[str], Optional[str]]:
    """Resolve generic drug name and RxCUI via local brand map then RxNorm API."""
    local_hit = _lookup_local_brand(raw_name, generic_name)
    if local_hit:
        return local_hit

    if not allow_remote:
        return generic_name, None

    for query_term in filter(None, [generic_name, _clean_drug_query(raw_name)]):
        resolved_name, rxcui = await _lookup_rxnorm_api(
            query_term, settings.http_timeout_seconds
        )
        if rxcui:
            return generic_name or resolved_name, rxcui

    return generic_name, None


def canonicalize_biomarker(
    raw_name: str,
    canonical_name: str,
) -> tuple[str, dict[str, Any]]:
    """Map biomarker aliases to canonical names and return reference metadata."""
    aliases: dict[str, str] = BIOMARKER_DATA.get("aliases", {})
    defaults: dict[str, dict[str, Any]] = BIOMARKER_DATA.get("defaults", {})

    for candidate in (canonical_name, raw_name):
        key = candidate.strip().lower()
        if key in aliases:
            canon = aliases[key]
            return canon, defaults.get(canon, {})

    resolved = canonical_name.strip() or raw_name.strip()
    return resolved, defaults.get(resolved, {})


async def normalize_extraction(
    extraction: DocumentExtractionResponse,
    settings: Settings,
    allow_remote: bool = True,
) -> DocumentExtractionResponse:
    """Normalize medication generics/RxCUIs and biomarker canonical names."""
    for med in extraction.medications:
        resolved_generic, resolved_rxcui = await resolve_medication(
            med.raw_name,
            med.generic_name,
            settings,
            allow_remote=allow_remote,
        )
        if resolved_generic:
            med.generic_name = resolved_generic
        if resolved_rxcui:
            med.rxcui = resolved_rxcui

    for bio in extraction.biomarkers:
        canon, meta = canonicalize_biomarker(bio.raw_name, bio.canonical_name)
        bio.canonical_name = canon
        if not bio.unit and meta.get("unit"):
            bio.unit = meta["unit"]
        if bio.ref_low is None and meta.get("ref_low") is not None:
            bio.ref_low = float(meta["ref_low"])
        if bio.ref_high is None and meta.get("ref_high") is not None:
            bio.ref_high = float(meta["ref_high"])

    return extraction
