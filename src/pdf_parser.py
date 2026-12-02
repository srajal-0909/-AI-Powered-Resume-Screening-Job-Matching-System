import io
import re
from pathlib import Path

from pypdf import PdfReader

SECTION_ALIASES = {
    "summary": {"summary", "professional summary", "profile", "about", "objective"},
    "experience": {
        "experience",
        "work experience",
        "professional experience",
        "employment",
        "employment history",
    },
    "skills": {"skills", "technical skills", "core competencies", "technologies"},
    "education": {"education", "academic background"},
    "projects": {"projects", "selected projects"},
    "certifications": {"certifications", "licenses & certifications"},
}


def extract_text_from_pdf(source: Path | str | bytes) -> str:
    """Extract normalized text from a PDF file path or raw PDF bytes."""
    if isinstance(source, (bytes, bytearray)):
        reader = PdfReader(io.BytesIO(source))
    else:
        reader = PdfReader(str(source))

    pages: list[str] = []
    for page in reader.pages:
        raw = page.extract_text() or ""
        cleaned_lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in raw.splitlines()]
        page_text = "\n".join(ln for ln in cleaned_lines if ln)
        if page_text:
            pages.append(page_text)
    return "\n\n".join(pages)


def split_resume_sections(text: str) -> dict[str, str]:
    """Segment extracted resume text into canonical sections."""
    sections: dict[str, list[str]] = {"header": []}
    current = "header"

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        normalized = re.sub(r"[:\-]+$", "", line).strip().lower()
        matched_section = None
        if len(normalized) <= 35:
            for canonical, aliases in SECTION_ALIASES.items():
                if normalized in aliases:
                    matched_section = canonical
                    break
        if matched_section is not None:
            current = matched_section
            sections.setdefault(current, [])
        else:
            sections.setdefault(current, []).append(line)

    return {k: "\n".join(v).strip() for k, v in sections.items() if v}
