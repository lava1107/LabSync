# Smart Multimodal Lab Report & Prescription Guard — Project Context

> **Contributor Guidelines:** Read this document before implementing or modifying any module. Keep all API schemas, service boundaries, and clinical safety rules aligned with this specification.

---

## 1. Real-World Problem & Product Goal
Elderly and chronic-care patients frequently struggle to read handwritten/printed prescriptions and multi-page blood test panels, leading to dosage errors, missed follow-ups, or dangerous drug-drug / drug-food interactions.

**Core Solution Loop:**
1. Patient or caregiver uploads a prescription photo or lab report PDF/image.
2. The Vision-Language Model (VLM) pipeline extracts structured data with **per-field confidence scores**.
3. **Human-in-the-Loop Gate:** Any blurry, ambiguous, or unmapped field (`needs_review: true`) **blocks saving** until a human confirms/edits it side-by-side with the original document image.
4. Confirmed medications are checked **deterministically** against **RxNorm + OpenFDA + local DDInter interaction data** (never model memory).
5. Confirmed lab biomarkers populate **longitudinal trend charts** with plain-language explanations and trigger **automated caregiver email alerts** when abnormal thresholds or major drug interactions occur.

---

## 2. Tech Stack (MERN + Python Extraction Microservice)
- **Frontend (`client/`):** React (Vite) + Tailwind CSS + Recharts (for longitudinal biomarker charts)
- **App Backend & Database (`server/`):** Node.js + Express + MongoDB (Mongoose) + JWT Auth/RBAC + Nodemailer (caregiver email alerts)
- **Extraction & Clinical Safety Service (`ml-service/`):** Python 3.11+ + FastAPI + Pydantic + Gemini Flash Vision API + `httpx` (RxNorm & OpenFDA APIs) + local seeded DDInter CSV/JSON interaction table

---

## 3. Repository Layout & Strict Member Ownership

```text
/
├── CONTEXT.md                 # Shared project specification (updated via PR)
├── REFER.md                   # Quick workspace reference pointing to CONTEXT.md
├── .gitignore
├── .env.example
├── docs/
│   └── mock_samples/          # Shared JSON fixtures matching API contracts
│       ├── mock_prescription.json
│       ├── mock_lab_report.json
│       ├── mock_safety_check.json
│       └── mock_explain_labs.json
├── client/                    # [Member B] React + Vite + Recharts
├── server/                    # [Member B] Express + MongoDB + Auth + Email Alerts
└── ml-service/                # [Member A] Python FastAPI + VLM + RxNorm/OpenFDA
```

### Ownership Rules
- **Member A (Extraction & Safety Layer):** Owns `ml-service/` and evaluation test docs.
- **Member B (Full-Stack App & Analytics):** Owns `client/` and `server/`.
- **Shared:** `CONTEXT.md` and `docs/mock_samples/` — **never rename or remove JSON keys without updating these files and notifying the other member.**

---

## 4. Architecture & Service Communication
`React (client :5173)` ──► `Express (server :5000)` ──► `FastAPI (ml-service :8000)`

- React **never** calls `ml-service` directly; Express proxies extraction/safety/explanation calls so auth, MongoDB persistence, and alert triggers stay centralized.
- Until `ml-service` endpoints are ready, Express can return fixtures from `docs/mock_samples/` via a `USE_MOCK_EXTRACTION=true` environment flag.

---

## 5. FastAPI (`ml-service`) ↔ Express (`server`) API Contracts

### 5.1 `POST /extract-document`
- **Input:** `multipart/form-data` with `file` (image/PDF) and optional `document_type_hint` (`"prescription" | "lab_report" | "auto"`).
- **Output:** Must match `docs/mock_samples/mock_prescription.json` or `mock_lab_report.json`:
  - `document_type`: `"prescription" | "lab_report"`
  - `document_date`: `"YYYY-MM-DD"` (or `null`)
  - `medications`: array of `{ raw_name, generic_name, rxcui, dose, frequency, timing_tags, duration_days, confidence, needs_review, review_reason }`
  - `biomarkers`: array of `{ raw_name, canonical_name, value, unit, ref_low, ref_high, flag, confidence, needs_review, review_reason }`
  - `overall_needs_review`: `boolean` (`true` if any item has `needs_review: true`)

### 5.2 `POST /check-interactions`
- **Input:** `{ "medications": [{ "generic_name": string, "rxcui": string | null, "dose": string }] }`
- **Output:** Must match `docs/mock_samples/mock_safety_check.json`:
  - `checked_count`: `number`
  - `has_major_interaction`: `boolean`
  - `drug_drug_interactions`: array of `{ drug_a, drug_b, severity, summary, recommendation, source, citation_url }`
  - `drug_food_warnings`: array of `{ drug, food_or_substance, severity, summary, source }`
  - `disclaimer`: `string`

### 5.3 `POST /explain-labs`
- **Input:** `{ "patient_name": string, "readings": [{ "canonical_name": string, "value": number, "unit": string, "flag": string, "report_date": string }] }`
- **Output:** Must match `docs/mock_samples/mock_explain_labs.json`:
  - `summary`: `string`
  - `trends`: array of `{ canonical_name, direction, latest_value, unit, plain_explanation }`
  - `doctor_questions`: `string[]`
  - `disclaimer`: `string`

---

## 6. MongoDB Collections (Owned by Member B in `server/`)
1. **`users`:** `name`, `email`, `passwordHash`, `role` (`"patient" | "caregiver"`), `createdAt`
2. **`caregiverLinks`:** `patientId`, `caregiverId`, `caregiverEmail`, `alertThresholds` (e.g. `{ "HbA1c": 8.0, "LDL": 160 }`)
3. **`documents`:** `patientId`, `uploadedBy`, `type` (`"prescription" | "lab_report"`), `filePath`, `status` (`"pending_review" | "verified"`), `rawExtraction`, `verifiedAt`, `verifiedBy`
4. **`medications`:** `patientId`, `documentId`, `rawName`, `genericName`, `rxcui`, `dose`, `frequency`, `timingTags`, `durationDays`, `isActive`, `verifiedByUser`
5. **`biomarkerReadings`:** `patientId`, `documentId`, `canonicalName`, `value`, `unit`, `refLow`, `refHigh`, `flag`, `reportDate`
6. **`alerts`:** `patientId`, `caregiverId`, `type` (`"abnormal_lab" | "major_interaction"`), `severity`, `message`, `emailSent`, `createdAt`

---

## 7. Non-Negotiable Clinical & Engineering Guardrails
1. **Confidence Gate:** Any field with `confidence < 0.80`, missing units/dosage, or failed RxCUI resolution must set `needs_review: true`. Unverified documents **cannot** trigger medication scheduling or final lab charting until confirmed.
2. **No Model-Hallucinated Interactions:** `POST /check-interactions` must query deterministic sources only (local seeded interaction table + RxNorm + OpenFDA `/drug/label.json`). Never rely on generative model memory for drug interactions.
3. **Non-Diagnostic Language:** Plain-language explanations must never diagnose diseases or advise stopping prescribed drugs; always include a doctor consultation disclaimer.
4. **No Secrets or Real PHI in Git:** Never commit `.env` files, API keys, or un-anonymized patient reports.

---

## 8. 4-Week Milestone Checklist
- [x] **Day 0:** `CONTEXT.md`, `REFER.md`, `.gitignore`, `.env.example`, and `docs/mock_samples/` created
- [ ] **Week 1:** MERN Auth/RBAC + Upload UI (with mocks) & FastAPI `/extract-document` prototype
- [ ] **Week 2:** Hybrid Confidence Gate + Side-by-Side "Confirm this Pill/Dose" UI + Real Express↔FastAPI integration
- [ ] **Week 3:** Deterministic RxNorm/OpenFDA `/check-interactions` + Biomarker Recharts + Pill Schedule Calendar + `/explain-labs`
- [ ] **Week 4:** Automated Caregiver Email Alerts + 15-doc accuracy evaluation + Deployment & Demo polish
