from fastapi.testclient import TestClient

from src.api import app
from src.config import JOBS_DIR, RESUMES_DIR
from src.extractor import parse_job_description, parse_resume_text
from src.pdf_parser import extract_text_from_pdf


def test_pdf_extraction_and_skill_parsing():
    pdf_path = RESUMES_DIR / "ananya_sharma_ml_nlp.pdf"
    text = extract_text_from_pdf(pdf_path)
    parsed = parse_resume_text(text, filename=pdf_path.name)

    assert parsed.name == "Ananya Sharma"
    assert parsed.email == "ananya.sharma@example.com"
    assert parsed.years_experience >= 5.0
    assert "PyTorch" in parsed.skills
    assert "FastAPI" in parsed.skills
    assert "experience" in parsed.sections


def test_job_description_required_vs_preferred():
    jd_text = (JOBS_DIR / "backend_mlops_platform.txt").read_text(encoding="utf-8")
    job = parse_job_description(jd_text, job_id="backend_mlops_platform")

    assert job.min_years_experience == 4.0
    assert "FastAPI" in job.required_skills
    assert "Kubernetes" in job.required_skills
    assert "Spark" in job.preferred_skills


def test_fastapi_endpoints():
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json() == {"status": "ok"}

    pdf_path = RESUMES_DIR / "rohan_patel_data_scientist.pdf"
    with open(pdf_path, "rb") as f:
        parse_resp = client.post(
            "/parse-resume",
            files={"file": (pdf_path.name, f, "application/pdf")},
        )
    assert parse_resp.status_code == 200
    assert parse_resp.json()["name"] == "Rohan Patel"

    jd_text = (JOBS_DIR / "ml_fraud_data_scientist.txt").read_text(encoding="utf-8")
    with open(pdf_path, "rb") as f:
        match_resp = client.post(
            "/match",
            files={"file": (pdf_path.name, f, "application/pdf")},
            data={"job_description": jd_text},
        )
    assert match_resp.status_code == 200
    body = match_resp.json()
    assert body["match"]["overall_score"] > 60.0
    assert "XGBoost" in body["match"]["matched_skills"]
