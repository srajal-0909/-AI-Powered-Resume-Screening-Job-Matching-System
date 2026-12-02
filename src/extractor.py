import re
from dataclasses import dataclass, field
from datetime import datetime
from functools import lru_cache

from src.config import SKILL_TAXONOMY
from src.pdf_parser import split_resume_sections

EMAIL_RE = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")
PHONE_RE = re.compile(r"(?:\+?\d{1,3}[\s\-]?)?(?:\(?\d{3}\)?[\s\-]?)\d{3}[\s\-]?\d{4}")
URL_RE = re.compile(r"(?:https?://)?(?:www\.)?(?:github\.com|linkedin\.com)/[^\s|,;]+", re.I)
EXPLICIT_YEARS_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\s+(?:of\s+)?(?:[a-zA-Z\-]+\s+){0,3}experience",
    re.I,
)
DATE_RANGE_RE = re.compile(r"\b(20\d{2}|19\d{2})\s*[-\u2013]\s*(20\d{2}|present|current)\b", re.I)
DEGREE_RE = re.compile(
    r"\b(Ph\.?D\.?|M\.?S\.?|M\.?Tech|MBA|B\.?S\.?|B\.?Tech|B\.?E\.?|Bachelor(?:'s)?|Master(?:'s)?)\b[^\n]*",
    re.I,
)


@lru_cache(maxsize=1)
def _get_spacy_nlp():
    try:
        import spacy

        return spacy.load("en_core_web_sm")
    except Exception:
        return None


def _compile_skill_patterns() -> dict[str, re.Pattern]:
    patterns = {}
    for canonical, aliases in SKILL_TAXONOMY.items():
        escaped = [re.escape(a) for a in sorted(aliases, key=len, reverse=True)]
        # Use non-alphanumeric boundaries so 'py' or 'sql' won't match inside words
        patterns[canonical] = re.compile(
            r"(?<![a-zA-Z0-9])(?:" + "|".join(escaped) + r")(?![a-zA-Z0-9])",
            re.IGNORECASE,
        )
    return patterns


SKILL_PATTERNS = _compile_skill_patterns()


def extract_skills(text: str) -> list[str]:
    """Extract canonical skills from text using taxonomy boundary matching."""
    if not text:
        return []
    found = [skill for skill, pat in SKILL_PATTERNS.items() if pat.search(text)]
    return sorted(found)


def extract_years_experience(
    full_text: str,
    experience_text: str = "",
    current_year: int | None = None,
) -> float:
    """
    Estimate years of experience from explicit mentions (e.g., '5+ years experience')
    and employment date ranges within the Experience section.
    """
    if current_year is None:
        current_year = datetime.now().year

    explicit_matches = [float(m) for m in EXPLICIT_YEARS_RE.findall(full_text)]
    max_explicit = max(explicit_matches) if explicit_matches else 0.0

    span_source = experience_text or full_text
    intervals: list[tuple[int, int]] = []
    for start_s, end_s in DATE_RANGE_RE.findall(span_source):
        start_y = int(start_s)
        end_y = current_year if end_s.lower() in {"present", "current"} else int(end_s)
        if 1980 <= start_y <= end_y <= current_year + 1:
            intervals.append((start_y, end_y))

    merged_years = 0.0
    if intervals:
        intervals.sort()
        merged: list[list[int]] = [[intervals[0][0], intervals[0][1]]]
        for s, e in intervals[1:]:
            if s <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], e)
            else:
                merged.append([s, e])
        merged_years = float(sum(e - s for s, e in merged))

    return round(max(max_explicit, merged_years), 1)


def extract_candidate_name(header_text: str, fallback_filename: str = "Candidate") -> str:
    """Identify candidate name from header lines using spaCy PERSON NER or top-line heuristic."""
    lines = [ln.strip() for ln in header_text.splitlines() if ln.strip()]
    top_block = "\n".join(lines[:3])

    nlp = _get_spacy_nlp()
    if nlp is not None and top_block:
        doc = nlp(top_block)
        for ent in doc.ents:
            if ent.label_ == "PERSON" and 2 <= len(ent.text.split()) <= 4:
                return ent.text.strip()

    for ln in lines[:2]:
        if not EMAIL_RE.search(ln) and not URL_RE.search(ln) and 2 <= len(ln.split()) <= 4:
            return ln
    return fallback_filename


@dataclass
class ParsedResume:
    filename: str
    name: str
    email: str | None
    phone: str | None
    links: list[str]
    years_experience: float
    education: list[str]
    skills: list[str]
    sections: dict[str, str]
    raw_text: str


@dataclass
class ParsedJob:
    job_id: str
    title: str
    min_years_experience: float
    required_skills: list[str]
    preferred_skills: list[str]
    all_skills: list[str] = field(default_factory=list)
    raw_text: str = ""


def parse_resume_text(text: str, filename: str = "resume.pdf") -> ParsedResume:
    """Parse raw resume text into structured candidate metadata, skills, and sections."""
    sections = split_resume_sections(text)
    header_text = sections.get("header", text[:400])
    experience_text = sections.get("experience", "")
    education_text = sections.get("education", "")

    email_m = EMAIL_RE.search(text)
    phone_m = PHONE_RE.search(text)
    links = sorted(set(URL_RE.findall(text)))

    edu_lines = [m.group(0).strip() for m in DEGREE_RE.finditer(education_text or text)]
    skills = extract_skills(text)
    years_exp = extract_years_experience(text, experience_text=experience_text)

    return ParsedResume(
        filename=filename,
        name=extract_candidate_name(header_text, fallback_filename=filename),
        email=email_m.group(0) if email_m else None,
        phone=phone_m.group(0) if phone_m else None,
        links=links,
        years_experience=years_exp,
        education=edu_lines[:3],
        skills=skills,
        sections=sections,
        raw_text=text,
    )


def parse_job_description(text: str, job_id: str = "job_1") -> ParsedJob:
    """
    Extract role title, minimum experience requirement, and required vs. preferred
    skills from a job description.
    """
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    title = lines[0] if lines else job_id

    pref_split = re.split(
        r"\b(?:preferred|nice[\s\-]+to[\s\-]+have|bonus)\s*(?:qualifications|skills)?\s*:",
        text,
        maxsplit=1,
        flags=re.IGNORECASE,
    )
    req_block = pref_split[0]
    pref_block = pref_split[1] if len(pref_split) > 1 else ""

    req_skills = extract_skills(req_block)
    pref_skills = [s for s in extract_skills(pref_block) if s not in req_skills]
    all_skills = sorted(set(req_skills) | set(pref_skills))

    years_matches = [float(m) for m in EXPLICIT_YEARS_RE.findall(text)]
    min_years = max(years_matches) if years_matches else 0.0

    return ParsedJob(
        job_id=job_id,
        title=title,
        min_years_experience=min_years,
        required_skills=req_skills,
        preferred_skills=pref_skills,
        all_skills=all_skills,
        raw_text=text,
    )
