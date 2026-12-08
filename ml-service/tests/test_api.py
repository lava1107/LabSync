import io
import fitz
from fastapi.testclient import TestClient
from PIL import Image

from app import main as main_module
from app.schemas import DocumentExtractionResponse, ExtractedMedication


client = TestClient(main_module.app)


def _sample_png_bytes() -> bytes:
    img = Image.new("RGB", (320, 200), color="white")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _sample_pdf_bytes() -> bytes:
    doc = fitz.open()
    page = doc.new_page(width=300, height=200)
    page.insert_text((30, 50), "Tab. Dolo 650 - 1-0-1 x 5 days")
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def test_health_endpoint():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_extract_document_rejects_invalid_file():
    resp = client.post(
        "/extract-document",
        files={"file": ("broken.txt", b"not an image", "text/plain")},
    )
    assert resp.status_code == 400


def test_extract_document_image_and_pdf_pipeline(monkeypatch):
    async def fake_vlm(page_images, settings, document_type_hint="auto"):
        assert len(page_images) == 1
        return DocumentExtractionResponse(
            document_type="prescription",
            document_date="2026-11-28",
            medications=[
                ExtractedMedication(
                    raw_name="Tab. Dolo 650",
                    dose="650 mg",
                    frequency="1-0-1",
                    timing_tags=["morning", "night"],
                    duration_days=5,
                    confidence=0.95,
                )
            ],
        )

    async def fake_rxnorm(term, timeout_seconds):
        return None, None

    monkeypatch.setattr(main_module, "extract_with_vlm", fake_vlm)
    monkeypatch.setattr("app.services.normalizer._lookup_rxnorm_api", fake_rxnorm)

    for filename, payload, ctype in [
        ("rx.png", _sample_png_bytes(), "image/png"),
        ("rx.pdf", _sample_pdf_bytes(), "application/pdf"),
    ]:
        resp = client.post(
            "/extract-document",
            files={"file": (filename, payload, ctype)},
            data={"document_type_hint": "prescription"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["document_type"] == "prescription"
        assert body["medications"][0]["generic_name"] == "Acetaminophen"
        assert body["medications"][0]["rxcui"] == "161"
        assert body["overall_needs_review"] is False


def test_check_interactions_endpoint():
    resp = client.post(
        "/check-interactions",
        json={
            "medications": [
                {"generic_name": "Warfarin", "rxcui": "11289", "dose": "5 mg"},
                {"generic_name": "Ibuprofen", "rxcui": "5640", "dose": "400 mg"},
            ]
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["has_major_interaction"] is True
    assert len(body["drug_drug_interactions"]) == 1


def test_explain_labs_deterministic_endpoint():
    resp = client.post(
        "/explain-labs",
        json={
            "patient_name": "Asha",
            "readings": [
                {
                    "canonical_name": "HbA1c",
                    "value": 8.2,
                    "unit": "%",
                    "flag": "high",
                    "report_date": "2026-11-25",
                },
                {
                    "canonical_name": "HbA1c",
                    "value": 7.4,
                    "unit": "%",
                    "flag": "high",
                    "report_date": "2026-12-01",
                },
            ],
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["trends"][0]["canonical_name"] == "HbA1c"
    assert body["trends"][0]["direction"] == "improving"
    assert body["trends"][0]["latest_value"] == 7.4
    assert len(body["doctor_questions"]) >= 1
    assert "not a medical diagnosis" in body["disclaimer"].lower()
