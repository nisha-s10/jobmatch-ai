"""FastAPI app. Run with:  uvicorn app.main:app --reload"""
from functools import lru_cache

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile

from app.llm import ChatClient, OpenAICompatibleClient, StructuredOutputError
from app.resume_parser import parse_resume_pdf
from app.schemas import CandidateProfile

app = FastAPI(title="JobMatch AI", version="0.1.0")

MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MB


@lru_cache
def get_llm_client() -> ChatClient:
    return OpenAICompatibleClient()


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/resumes/parse", response_model=CandidateProfile)
async def parse_resume(
    file: UploadFile = File(...),
    client: ChatClient = Depends(get_llm_client),
) -> CandidateProfile:
    if file.content_type != "application/pdf":
        raise HTTPException(400, "Please upload a PDF file")
    data = await file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File too large (max 5 MB)")
    try:
        return parse_resume_pdf(data, client)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    except StructuredOutputError as e:
        raise HTTPException(502, str(e)) from e
