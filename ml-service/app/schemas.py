from typing import Literal, Optional
from pydantic import BaseModel, Field


DocumentType = Literal["prescription", "lab_report"]
BiomarkerFlag = Literal["normal", "high", "low", "critical"]
InteractionSeverity = Literal["major", "moderate", "minor"]
TrendDirection = Literal["improving", "worsening", "stable"]


class ExtractedMedication(BaseModel):
    """Single medication extracted from a prescription."""

    raw_name: str
    generic_name: Optional[str] = None
    rxcui: Optional[str] = None
    dose: str = ""
    frequency: str = ""
    timing_tags: list[str] = Field(default_factory=list)
    duration_days: Optional[int] = None
    confidence: float = Field(ge=0.0, le=1.0)
    needs_review: bool = False
    review_reason: Optional[str] = None


class ExtractedBiomarker(BaseModel):
    """Single biomarker extracted from a laboratory report."""

    raw_name: str
    canonical_name: str
    value: float
    unit: str = ""
    ref_low: Optional[float] = None
    ref_high: Optional[float] = None
    flag: BiomarkerFlag = "normal"
    confidence: float = Field(ge=0.0, le=1.0)
    needs_review: bool = False
    review_reason: Optional[str] = None


class DocumentExtractionResponse(BaseModel):
    """Unified response contract for POST /extract-document."""

    document_type: DocumentType
    document_date: Optional[str] = None
    medications: list[ExtractedMedication] = Field(default_factory=list)
    biomarkers: list[ExtractedBiomarker] = Field(default_factory=list)
    overall_needs_review: bool = False


class MedicationInput(BaseModel):
    """Medication item sent to POST /check-interactions."""

    generic_name: str
    rxcui: Optional[str] = None
    dose: str = ""


class InteractionCheckRequest(BaseModel):
    """Request payload for POST /check-interactions."""

    medications: list[MedicationInput] = Field(default_factory=list)


class DrugDrugInteraction(BaseModel):
    """Deterministic drug-drug interaction finding."""

    drug_a: str
    drug_b: str
    severity: InteractionSeverity
    summary: str
    recommendation: str
    source: str
    citation_url: Optional[str] = None


class DrugFoodWarning(BaseModel):
    """Deterministic drug-food or administration warning."""

    drug: str
    food_or_substance: str
    severity: InteractionSeverity
    summary: str
    source: str


class InteractionCheckResponse(BaseModel):
    """Response contract for POST /check-interactions."""

    checked_count: int
    has_major_interaction: bool
    drug_drug_interactions: list[DrugDrugInteraction] = Field(default_factory=list)
    drug_food_warnings: list[DrugFoodWarning] = Field(default_factory=list)
    disclaimer: str = (
        "Informational safety check only. Consult a licensed physician or "
        "pharmacist before starting, stopping, or changing any medication."
    )


class LabReadingInput(BaseModel):
    """Single historical lab reading for trend explanation."""

    canonical_name: str
    value: float
    unit: str = ""
    flag: BiomarkerFlag = "normal"
    report_date: str


class ExplainLabsRequest(BaseModel):
    """Request payload for POST /explain-labs."""

    patient_name: str = "Patient"
    readings: list[LabReadingInput] = Field(default_factory=list)


class BiomarkerTrendItem(BaseModel):
    """Plain-language summary for a single biomarker trend."""

    canonical_name: str
    direction: TrendDirection
    latest_value: float
    unit: str
    plain_explanation: str


class ExplainLabsResponse(BaseModel):
    """Response contract for POST /explain-labs."""

    summary: str
    trends: list[BiomarkerTrendItem] = Field(default_factory=list)
    doctor_questions: list[str] = Field(default_factory=list)
    disclaimer: str = (
        "This summary is for educational clarity only and is not a medical "
        "diagnosis. Always review lab results with your doctor."
    )
