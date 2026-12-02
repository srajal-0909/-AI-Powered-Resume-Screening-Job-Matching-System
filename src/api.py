from dataclasses import asdict
from functools import lru_cache

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from src.config import RESUMES_DIR
from src.extractor import parse_job_description, parse_resume_text
from src.matcher import ResumeJobMatcher
from src.pdf_parser import extract_text_from_pdf

app = FastAPI(
    title="Resume Screening & Job Matching API",
    version="1.0.0",
    description="Extracts skills and experience from PDF resumes and ranks candidates using semantic similarity.",
)


@lru_cache(maxsize=1)
def get_matcher() -> ResumeJobMatcher:
    return ResumeJobMatcher()


class SamplePoolRequest(BaseModel):
    job_description: str = Field(..., min_length=20)
    job_id: str = "custom_job"


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/parse-resume")
async def parse_resume_endpoint(file: UploadFile = File(...)) -> dict:
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only .pdf files are supported.")
    raw_bytes = await file.read()
    text = extract_text_from_pdf(raw_bytes)
    if not text.strip():
        raise HTTPException(status_code=422, detail="Could not extract text from PDF.")
    parsed = parse_resume_text(text, filename=file.filename)
    return asdict(parsed)


@app.post("/match")
async def match_single_resume(
    file: UploadFile = File(...),
    job_description: str = Form(...),
) -> dict:
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only .pdf files are supported.")
    raw_bytes = await file.read()
    text = extract_text_from_pdf(raw_bytes)
    if not text.strip():
        raise HTTPException(status_code=422, detail="Could not extract text from PDF.")

    resume = parse_resume_text(text, filename=file.filename)
    job = parse_job_description(job_description, job_id="uploaded_jd")
    matcher = get_matcher()
    result = matcher.rank_candidates([resume], job)[0]
    return {"job": asdict(job), "match": result.to_dict()}


@app.post("/rank-candidates")
async def rank_uploaded_candidates(
    files: list[UploadFile] = File(...),
    job_description: str = Form(...),
) -> dict:
    resumes = []
    for f in files:
        if not f.filename or not f.filename.lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail=f"Unsupported file: {f.filename}")
        raw_bytes = await f.read()
        text = extract_text_from_pdf(raw_bytes)
        if text.strip():
            resumes.append(parse_resume_text(text, filename=f.filename))

    if not resumes:
        raise HTTPException(status_code=422, detail="No readable PDF resumes provided.")

    job = parse_job_description(job_description, job_id="uploaded_jd")
    matcher = get_matcher()
    ranked = matcher.rank_candidates(resumes, job)
    return {
        "job_title": job.title,
        "required_skills": job.required_skills,
        "preferred_skills": job.preferred_skills,
        "min_years_experience": job.min_years_experience,
        "candidates": [r.to_dict() for r in ranked],
    }


@app.post("/rank-sample-pool")
def rank_sample_pool(payload: SamplePoolRequest) -> dict:
    pdf_paths = sorted(RESUMES_DIR.glob("*.pdf"))
    if not pdf_paths:
        raise HTTPException(status_code=404, detail="No sample PDFs found in data/resumes.")

    resumes = [
        parse_resume_text(extract_text_from_pdf(p), filename=p.name)
        for p in pdf_paths
    ]
    job = parse_job_description(payload.job_description, job_id=payload.job_id)
    matcher = get_matcher()
    ranked = matcher.rank_candidates(resumes, job)
    return {
        "job_title": job.title,
        "required_skills": job.required_skills,
        "preferred_skills": job.preferred_skills,
        "min_years_experience": job.min_years_experience,
        "candidates": [r.to_dict() for r in ranked],
    }
