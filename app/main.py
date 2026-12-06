"""FastAPI app. Run with:  uvicorn app.main:app --reload"""
import logging
from functools import lru_cache

from fastapi import Depends, FastAPI, File, HTTPException, Query, UploadFile

from app.db import connect, search_jobs
from app.embeddings import get_embedder, profile_to_text
from app.jobs import JobResult
from app.llm import ChatClient, OpenAICompatibleClient, StructuredOutputError
from app.resume_parser import parse_resume_pdf
from app.schemas import CandidateProfile

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

app = FastAPI(title="JobMatch AI", version="0.2.0")

MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MB


@lru_cache
def get_llm_client() -> ChatClient:
    return OpenAICompatibleClient()


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


async def _read_pdf(file: UploadFile) -> bytes:
    if file.content_type != "application/pdf":
        raise HTTPException(400, "Please upload a PDF file")
    data = await file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File too large (max 5 MB)")
    return data


def _parse(data: bytes, client: ChatClient) -> CandidateProfile:
    try:
        return parse_resume_pdf(data, client)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    except StructuredOutputError as e:
        raise HTTPException(502, str(e)) from e
    except Exception as e:  # LLM API errors: timeout, wrong model, bad key, rate limit
        name = type(e).__name__
        if name in {"APITimeoutError", "NotFoundError", "AuthenticationError",
                    "RateLimitError", "APIConnectionError", "BadRequestError"}:
            raise HTTPException(502, f"LLM API error ({name}): {e}") from e
        raise


@app.post("/resumes/parse", response_model=CandidateProfile)
async def parse_resume(
    file: UploadFile = File(...),
    client: ChatClient = Depends(get_llm_client),
) -> CandidateProfile:
    """Step 1: resume PDF -> structured profile."""
    return _parse(await _read_pdf(file), client)


@app.get("/jobs/search", response_model=list[JobResult])
def search(
    q: str = Query(..., min_length=2, description="e.g. 'NLP job with transformers'"),
    k: int = Query(5, ge=1, le=50),
) -> list[JobResult]:
    """Step 2: semantic search. Finds jobs by MEANING, not exact keywords."""
    query_vec = get_embedder().embed_one(q)
    with connect() as conn:
        return search_jobs(conn, query_vec, k)


@app.post("/resumes/match", response_model=list[JobResult])
async def match_resume(
    file: UploadFile = File(...),
    k: int = Query(5, ge=1, le=50),
    client: ChatClient = Depends(get_llm_client),
) -> list[JobResult]:
    """Step 2: resume -> profile -> embedding -> closest jobs (vector search only;
    Step 3 adds re-ranking on top)."""
    profile = _parse(await _read_pdf(file), client)
    query_vec = get_embedder().embed_one(profile_to_text(profile))
    with connect() as conn:
        return search_jobs(conn, query_vec, k)
