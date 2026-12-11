# JobMatch AI: LLM-Powered Career Agent 🚧 *In Progress*

An AI career agent that reads your resume, finds matching jobs using semantic search, explains why you fit, and helps tailor your resume.

## Architecture

```
            ┌──────────────┐
 Resume PDF │ Resume Parser│  LLM + Pydantic schema
 ─────────► │ (structured  │  + self-repair retries
            │  outputs)    │
            └──────┬───────┘
                   │ CandidateProfile (JSON)
                   ▼
            ┌──────────────┐      ┌───────────────────┐
            │ Embeddings   │◄────►│ PostgreSQL +      │
            │ (sentence-   │      │ pgvector job index│
            │ transformers)│      └───────────────────┘
            └──────┬───────┘
                   │ top-K candidates
                   ▼
            ┌──────────────┐
            │ Re-ranker    │  skill overlap + experience fit
            └──────┬───────┘
                   ▼
            ┌──────────────┐
            │ Agent        │  tools: search_jobs, explain_fit,
            │ (tool use +  │  tailor_resume; remembers prefs
            │  memory)     │
            └──────────────┘
                   ▲
            Evaluation: Precision@K, MRR, LLM-as-judge
```

## Roadmap

- [x] **Step 1:** Resume parser with schema-validated structured outputs
- [x] **Step 2:** Jobs dataset + embeddings stored in pgvector (semantic search)
- [x] **Step 3:** Two-stage matching: vector retrieval + re-ranking
- [x] **Step 4:** Tool-using agent with short- and long-term memory
- [ ] **Step 5:** Evaluation pipeline (Precision@K, MRR, LLM-as-judge)
- [ ] **Step 6:** Docker + cloud deployment

## Step 1: Resume parser

`POST /resumes/parse` takes a PDF and returns a validated `CandidateProfile`:
name, contact, normalised skills, education, experience, projects,
certifications, total experience in months, and suggested roles.

**How structured outputs work here** (`app/llm.py`):
1. The Pydantic model's JSON Schema is put in the system prompt, and the API is called in JSON mode.
2. The reply is validated with Pydantic.
3. If validation fails, the exact errors are sent back to the model so it can fix its own output (self-repair), up to `LLM_MAX_RETRIES` times.

The LLM client sits behind a small `ChatClient` interface, so tests use a fake
client and run offline. It works with **Gemini** (free tier, through its
OpenAI-compatible endpoint) or **OpenAI**.

## Step 2: Embeddings + semantic search

Each job is turned into an **embedding**, a list of 384 numbers that captures its meaning,
using the local `all-MiniLM-L6-v2` model (free, no API key). Embeddings are stored in
**PostgreSQL + pgvector** with an **HNSW index** for fast nearest-neighbour search.

- `GET /jobs/search?q=...` finds jobs by meaning. For example, "NLP job using BERT" finds
  transformer jobs even though the words differ.
- `POST /resumes/match` parses a resume (Step 1), embeds the profile, and returns the closest jobs.

`data/jobs_sample.json` holds 20 **synthetic** job postings with fictional companies, for development.

```bash
docker compose up -d                    # start PostgreSQL + pgvector
python -m scripts.embedding_playground  # see embeddings & similarity scores
python -m scripts.load_jobs             # embed jobs and store them
uvicorn app.main:app --reload
```

## Step 3: Re-ranking

`POST /resumes/match` now searches in two stages:
1. **Retrieval:** pgvector returns the 20 jobs closest in meaning.
2. **Re-ranking** (`app/reranker.py`): each is re-scored as
   `0.5 × semantic + 0.35 × skill overlap + 0.15 × experience fit`.

Every result explains itself: `matched_skills`, `missing_skills` and each score part.

## Step 4: AI agent

The agent (`app/agent.py`) is an LLM that chooses tools in a loop until it can answer:
`get_profile`, `search_jobs`, `explain_fit`, `save_preference` (`app/tools.py`).

- **Short-term memory:** the chat messages of a session.
- **Long-term memory:** profile + preferences per user in `data/memory/` (`app/memory.py`, git-ignored).

```bash
python -m scripts.chat --user nisha --resume path/to/resume.pdf   # first time
python -m scripts.chat --user nisha                                # afterwards
```

API: `PUT /users/{user_id}/profile`, `GET /users/{user_id}/memory`, `POST /agent/chat`.

## Run locally

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env              # then add your API key
uvicorn app.main:app --reload
```

Open http://localhost:8000/docs, choose `POST /resumes/parse`, and upload a resume PDF.

## Tests

```bash
pytest -q
```

## Tech stack

Python · FastAPI · Pydantic · OpenAI / Gemini API · pypdf · Sentence-Transformers · PostgreSQL + pgvector · Docker
