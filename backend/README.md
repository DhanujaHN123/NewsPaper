# Brief backend

FastAPI + SQLite prototype for the Member 3 API/data work. Swagger UI is at `/docs`.

## Run locally

```powershell
cd backend
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn main:app --reload
```

The database is created as `backend/brief.db` on first import. Set `JWT_SECRET` and `CORS_ORIGINS` for a shared/demo environment. For automatic RSS refresh every 30 minutes, set `ENABLE_SCHEDULER=1`; otherwise use `POST /admin/refresh?wait=true` for a synchronous demo refresh, or omit `wait` for a background refresh.

The Member 4 package lives in the project-root `ai/` directory and is imported by the API. To enable the sentence-transformer models and Gemini integration, install `ai/requirements.txt` and set `GEMINI_API_KEY` in a root `.env`. Without those optional packages/key, the AI package uses its hash-embedding and extractive-summary fallbacks.

## API notes

Signup/login return a bearer token and `user_id`; the current prototype accepts `user_id` in endpoint parameters for easy frontend integration. Authentication enforcement is not yet applied to every route. AI classification, summaries, embeddings, clustering, recommendation, preference parsing, grounded Q&A, timelines, and bubble score call Member 4's package. `ai_stub.py` remains as a fallback if the package cannot import. The RSS feed list is configurable in `main.py`; feeds are isolated so one failure does not abort other sources. URLs are unique to prevent duplicates.

Endpoint families include auth, topics, preferences, feed filters, story sources, events/save, tracked topic timelines, time-budget digest, grounded-chat placeholder, stats, and manual RSS refresh.
