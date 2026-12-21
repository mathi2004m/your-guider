# Hybrid RAG: ask your company's documents

A production-style retrieval-augmented generation app. It answers questions from internal documents, **cites its sources, and checks every citation** against the text it points to.

**Stack:** Python · FastAPI · LangChain · ChromaDB · BM25 · FlashRank cross-encoder · React + TypeScript (Vite) · Docker

```
 upload (PDF/MD/TXT)                       question
        │                                      │
        ▼                                      ▼
 structure-aware chunking            (follow-up? rewrite to standalone)
 + context headers                             │
        │                         ┌────────────┴────────────┐
        ▼                         ▼                         ▼
 ChromaDB (vectors) ──────▶ dense search (BGE)      BM25 keyword search
 BM25 index (rebuilt)             └───── Reciprocal Rank Fusion ─────┘
                                              │ top 15
                                              ▼
                                  cross-encoder rerank → top 5
                                              │
                          score < threshold? ─┴─▶ "not in the documents" (no LLM call)
                                              │
                                              ▼
                       LLM answers with [n] citations (Groq / Gemini / Claude / GPT-4o)
                                              │
                                              ▼
                      citation verifier: ids exist · numbers match · claim ≈ passage
                                              │
                                              ▼
                  answer + per-source "verified" badges + retrieval trace in the UI
```

## The production problems it solves

| Problem | What this project does |
|---|---|
| Dense vectors miss exact identifiers (`POL-4471`, `ERR-5021`) | **Hybrid search**: dense + BM25, merged with Reciprocal Rank Fusion, so scores from different scales are never mixed |
| Fixed-size chunking cuts sections in half | **Structure-aware chunking**: Markdown split on headings first, then recursive splitting; every chunk carries a `document › section` header that both indexes see |
| Bi-encoders are imprecise | **Cross-encoder reranking** of the fused shortlist |
| LLMs answer even when nothing relevant was found | **Relevance gate**: below a rerank threshold the app refuses without calling the LLM |
| LLMs cite things the source never said | **Citation verification**: invalid `[n]` removed; numbers in a claim must appear in the cited text; claim must be lexically or semantically supported. Failures are *flagged in the UI*, not hidden |
| Prompt injection via documents | Passages are labelled untrusted in the system prompt |
| Follow-up questions ("and how many carry over?") | Standalone-question rewrite before retrieval |
| Free LLM quotas on a public demo | Per-IP rate limit, upload size and count caps, protected sample documents |

The verifier is a fast deterministic guard, not an entailment proof. `generation/citations.py` isolates the scoring so an NLI model or LLM judge can replace it.

## Run locally

```bash
cp .env.example .env          # add GROQ_API_KEY (free at console.groq.com) or another provider key

# backend  (first run downloads ~100 MB of models)
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
uvicorn app.main:app --reload            # http://localhost:8000/api/health

# frontend (second terminal)
cd frontend && npm install && npm run dev   # http://localhost:5173 (proxies /api)

# tests: offline, no models or keys needed
cd backend && pytest
```

Or everything in one container: `docker compose up --build` → http://localhost:8000.

### Switching the LLM

Set `LLM_PROVIDER` to `groq` (default), `google`, `anthropic` or `openai` plus that provider's key (`GROQ_API_KEY`, `GOOGLE_API_KEY`, `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`). `LLM_MODEL` overrides the default model. Defaults are in `backend/app/generation/llm.py`; model names change, so check your provider if one is rejected.

### Tuning (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `MIN_RERANK_SCORE` | `0.02` | Cross-encoder score (0–1) below which the question is refused. **Tune on your own documents** |
| `LEXICAL_MIN` / `SEMANTIC_MIN` | `0.5` / `0.72` | Citation-verifier thresholds |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `900` / `120` | Characters |
| `DENSE_K` / `SPARSE_K` / `FUSED_K` / `RERANK_TOP_N` | `20` / `20` / `15` / `5` | Candidates per stage |
| `ALLOW_UPLOADS` | `true` | Set `false` for a read-only public demo |
| `MAX_USER_DOCUMENTS`, `MAX_UPLOAD_MB`, `CHAT_RATE_PER_MINUTE` | `10`, `5`, `15` | Demo guard rails |

## Deploy it live for free

No free host gives you managed, always-on hosting with no trade-off. The app is one Docker image (API + UI), the sample index is baked in so cold starts are fast, and uploads are in-memory demo data that reset on redeploy. Facts below were checked in December 2026 and free tiers change, so confirm on each provider's pricing page.

| Option | Always on? | Notes |
|---|---|---|
| **Render free web service** | Sleeps after 15 min idle; wakes in ~1 min | 512 MB RAM, 0.1 CPU, 750 free hours/month. A single service pinged every 5 min stays awake. **Easiest.** |
| **Koyeb free instance** | Scales to zero after 1 h with no traffic | 512 MB RAM, 0.1 vCPU. Regular pings keep it up |
| **Oracle Cloud Always Free VM** | Yes, a real VM | Currently 2 OCPU / 12 GB Arm (reduced from 4 / 24 in June 2026); needs a card for verification; `docker compose up -d` |
| Hugging Face Spaces | n/a | Docker Spaces now appear to require a paid plan, so it is not used here |

### Render + UptimeRobot (recommended)

1. Push this folder to a GitHub repo.
2. Render → **New → Blueprint** → select the repo. `render.yaml` configures everything. Enter `GROQ_API_KEY` when asked.
3. When the build finishes you get `https://<name>.onrender.com`.
4. Create a free [UptimeRobot](https://uptimerobot.com) HTTP monitor on `https://<name>.onrender.com/api/health` every 5 minutes. This keeps the instance from idling, so it stays live around the clock.

The frontend shows "Waking the server up…" and retries automatically if the host was asleep.

**Memory:** 512 MB is tight for ONNX models plus ChromaDB. If the instance is killed for memory, switch to `RERANK_MODEL=ms-marco-TinyBERT-L-2-v2` (smaller, slightly less accurate), move to Koyeb/Oracle, or use a paid 2 GB instance.

### Any VM (Oracle, a VPS)

```bash
git clone <your repo> && cd <repo> && cp .env.example .env   # add your key
docker compose up -d --build
```
Put Caddy or nginx in front for HTTPS (`caddy reverse-proxy --from your.domain --to :8000`).

## API

| Method | Path | |
|---|---|---|
| GET | `/api/health` | index stats, LLM label and readiness |
| GET / POST | `/api/documents` | list / upload (PDF, MD, TXT; content-hash dedupe) |
| DELETE | `/api/documents/{id}` | delete an uploaded document (samples are protected) |
| POST | `/api/chat` | `{question, history[]}` → answer, citations with verification and retrieval trace |

## Layout

```
backend/app/
  ingestion/   loaders.py (PDF/MD/TXT) · chunking.py (structure-aware)
  retrieval/   bm25.py · hybrid.py (RRF) · reranker.py · knowledge_base.py (Chroma + BM25)
  generation/  prompts.py · llm.py (provider factory) · citations.py (verifier)
  services/rag.py   the pipeline        main.py   FastAPI app + static UI
backend/tests/      32 offline tests (fake embeddings, reranker and LLM)
frontend/src/       React + TS: document panel, chat, source cards with verification badges
```

## Known limitations and next steps

- Scanned (image-only) PDFs are rejected; add OCR for those.
- BM25 is rebuilt in memory after each upload: fine for thousands of chunks, not millions. Qdrant's hybrid mode or OpenSearch is the upgrade path.
- Uploads are shared across all visitors and not persisted on free hosts. Real multi-tenant use needs auth and per-user collections.
- Add an evaluation set (question → expected source) and track hit-rate@k and faithfulness before changing chunking or thresholds.
