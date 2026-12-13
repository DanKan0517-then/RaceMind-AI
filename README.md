# RaceMind AI

**Live:** https://racemind-ai-atzt.onrender.com

An agentic RAG assistant for the FIA 2027 Formula 1 Technical Regulations. Ask it anything about the car rules ("how does the rear wing adjuster work?", "what's the minimum mass and how is it checked?") and it answers from the 277-page FIA document with article and page citations.

It isn't a plain "embed, fetch top-k, answer" pipeline. A LangGraph agent decides what to search for, checks whether what it found is actually useful, searches again if it isn't, and verifies its own answer against the regulation text before replying.

<img width="1498" height="822" alt="RaceMind AI web app" src="https://github.com/user-attachments/assets/a3efbd37-6c6c-4f63-bb34-dd6c04d3db1f" />

## How the agent works

```
               ┌──────────────── re-retrieve (nothing relevant found) ───────────────┐
               ▼                                                                      │
question → RESEARCH (ReAct loop) ⇄ TOOLS → GRADE chunks ──────────────────────────────┘
                                              │ relevant chunks
                                              ▼
                                         GENERATE (cited) → CHECK grounding → answer
                                              ▲                    │
                                              └── unsupported ─────┘  (one regeneration)
```

It's built as a LangGraph state graph:

1. **Research (ReAct loop).** The LLM splits multi-part questions into sub-questions, rewrites casual wording into regulation language ("DRS" becomes "Rear Wing Adjuster System", "car weight" becomes "minimum mass"), and calls tools until it has enough text. It's capped at 6 tool calls.
   - `search_regulations(query)` does semantic search over the ChromaDB index.
   - `lookup_article(article)` does an exact lookup by article number (e.g. `C3.11.6`) when the model knows or spots one.
2. **Grade.** Every retrieved chunk is scored for relevance to the original question, and weak chunks are dropped.
3. **Re-retrieve.** If nothing relevant survives grading, the graph loops back to research with feedback so the agent tries different wording or a direct article lookup.
4. **Generate.** The answer is written only from the kept chunks, citing article and page after each fact, e.g. `(C3.11.6, p. 42)`. If the regulations don't cover it, it says so.
5. **Grounding check.** A second pass checks each claim against the chunks. Unsupported claims trigger one regeneration with that feedback. If it still can't verify everything, the answer is flagged instead of passed off as fact.

The web UI shows the cited sources under each answer.

## Stack

- **Agent:** LangGraph (state graph + ReAct tool loop), LangChain tool calling
- **LLM:** Groq (`openai/gpt-oss-120b`)
- **Retrieval:** ChromaDB, `all-MiniLM-L6-v2` embeddings (384-dim, ONNX build)
- **Ingestion:** PyPDF + recursive text splitter (277 pages → 897 chunks)
- **Backend:** FastAPI, served on Render with Docker

## Run locally

```bash
pip install -r requirements.txt
cp .env.example .env        # add your GROQ_API_KEY
python ingest.py            # builds data/chroma from the PDF (one time)
python main.py              # web app at http://localhost:7860
python rag_pipeline.py      # or ask from the terminal
```

**API:** `POST /api/ask` with `{"question": "..."}` returns the answer plus its sources. `GET /health` reports whether the index and API key are present.

## Deployment

Runs on Render's free tier as a Docker web service (config in `render.yaml`).

- Embeddings use the ONNX build of `all-MiniLM-L6-v2` that ships with ChromaDB. It's the same model, so the vectors are the same, but there's no torch dependency, which keeps the app inside Render's 512MB memory limit.
- The Docker build downloads the model and builds the Chroma index from the PDF into the image, so the service starts ready to answer.
- `GROQ_API_KEY` is set as an environment variable in the Render dashboard.
- Every push to `main` redeploys automatically.
- The free tier sleeps after about 15 minutes idle, so the first request after that takes around 30–60 seconds. Agent answers take a few seconds longer than plain RAG because of the extra grading and checking calls.

## Screenshots

<img width="431" height="587" alt="RAG system" src="https://github.com/user-attachments/assets/d82e7524-4ca5-49b6-860d-578232d18769" />
<img width="1034" height="743" alt="Output" src="https://github.com/user-attachments/assets/8d95996b-8a5e-4a0b-8c18-272e4c6b4532" />
