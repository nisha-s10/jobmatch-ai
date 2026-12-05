"""Resume parsing: PDF -> clean text -> LLM -> validated CandidateProfile."""
from __future__ import annotations

import io
import re

from pypdf import PdfReader

from app.llm import ChatClient, generate_structured
from app.schemas import CandidateProfile

SYSTEM_PROMPT = """You are an expert technical recruiter who extracts structured data from resumes.
Rules:
- Use only information present in the resume. Never invent details.
- Use null for missing scalar fields and [] for missing lists.
- Normalise skill names (e.g. 'pytorch' -> 'PyTorch', 'ML' -> 'Machine Learning').
- Include skills mentioned in projects and experience, not only the skills section.
- total_experience_months: sum professional roles only (not education or projects).
- preferred_roles: 2-4 job titles that fit this candidate's profile."""

MAX_CHARS = 15_000  # keeps the prompt small; resumes are rarely longer


def extract_text_from_pdf(pdf_bytes: bytes) -> str:
    reader = PdfReader(io.BytesIO(pdf_bytes))
    pages = [page.extract_text() or "" for page in reader.pages]
    return clean_text("\n".join(pages))


def clean_text(text: str) -> str:
    text = text.replace(" ", " ")
    text = re.sub(r"[ \t]+", " ", text)        # collapse spaces
    text = re.sub(r"\n\s*\n+", "\n\n", text)   # collapse blank lines
    return text.strip()[:MAX_CHARS]


def parse_resume_text(text: str, client: ChatClient) -> CandidateProfile:
    if not text.strip():
        raise ValueError("Resume text is empty (is the PDF a scanned image?)")
    return generate_structured(
        client,
        CandidateProfile,
        SYSTEM_PROMPT,
        f"Extract the candidate profile from this resume:\n\n{text}",
    )


def parse_resume_pdf(pdf_bytes: bytes, client: ChatClient) -> CandidateProfile:
    return parse_resume_text(extract_text_from_pdf(pdf_bytes), client)
