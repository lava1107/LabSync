import pytest

from app.config import Settings
from app.schemas import InteractionCheckRequest, MedicationInput
from app.services import interactions as interactions_module
from app.services.interactions import check_medication_interactions


@pytest.mark.asyncio
async def test_seeded_major_drug_drug_and_food_warnings():
    payload = InteractionCheckRequest(
        medications=[
            MedicationInput(generic_name="Warfarin", rxcui="11289", dose="5 mg"),
            MedicationInput(generic_name="Tab. Brufen 400", rxcui="5640", dose="400 mg"),
            MedicationInput(generic_name="Metformin", rxcui="6809", dose="500 mg"),
        ]
    )
    result = await check_medication_interactions(
        payload, Settings(gemini_api_key="test"), allow_remote=False
    )

    assert result.checked_count == 3
    assert result.has_major_interaction is True
    assert len(result.drug_drug_interactions) == 1
    pair = result.drug_drug_interactions[0]
    assert {pair.drug_a, pair.drug_b} == {"Warfarin", "Ibuprofen"}
    assert pair.severity == "major"
    assert "OpenFDA" in pair.source

    food_drugs = {(w.drug, w.food_or_substance) for w in result.drug_food_warnings}
    assert ("Metformin", "Alcohol") in food_drugs
    assert ("Ibuprofen", "Empty Stomach") in food_drugs


@pytest.mark.asyncio
async def test_openfda_fallback_match(monkeypatch):
    async def fake_fetch(generic_name: str, settings: Settings):
        if generic_name.lower() == "drugalpha":
            return {
                "contraindications": [],
                "drug_interactions": [
                    "Co-administration with DrugBeta increases plasma concentration by 3-fold."
                ],
            }
        return None

    monkeypatch.setattr(interactions_module, "_fetch_openfda_label", fake_fetch)

    payload = InteractionCheckRequest(
        medications=[
            MedicationInput(generic_name="DrugAlpha", dose="10 mg"),
            MedicationInput(generic_name="DrugBeta", dose="20 mg"),
        ]
    )
    result = await check_medication_interactions(
        payload, Settings(gemini_api_key="test"), allow_remote=True
    )

    assert result.checked_count == 2
    assert result.has_major_interaction is False
    assert len(result.drug_drug_interactions) == 1
    hit = result.drug_drug_interactions[0]
    assert hit.severity == "moderate"
    assert "DrugBeta" in hit.summary
    assert hit.source == "OpenFDA Drug Label"
