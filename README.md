# SmartAssist — AI-Powered Customer Support Chatbot

Educational prototype based on the uploaded 15-day project brief.

## Included
- FastAPI backend and web chat interface
- 32 sample FAQ articles
- Sentence Transformers (`all-MiniLM-L6-v2`) embeddings and ChromaDB semantic retrieval
- Optional Gemini or OpenAI API response generation
- Rule-based intent recognition
- SQLite conversation history and feedback
- Escalation records for complaints, human-agent requests, and low-confidence retrieval
- Admin metrics and add-article form

## Run on Windows
1. Install Python 3.11.
2. Open PowerShell in this project folder.
3. Run:
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
```
4. Add your Gemini or OpenAI API key to `.env`. Set `LLM_PROVIDER=none` to use FAQ retrieval without an LLM.
5. Start:
```powershell
uvicorn app.main:app --reload
```
6. Open http://127.0.0.1:8000 . API docs: http://127.0.0.1:8000/docs

The first startup downloads the embedding model and may take several minutes.

## Main endpoints
- `POST /chat` — send a message (`message`, `session_id`)
- `GET /history/{session_id}` — retrieve conversation history
- `POST /feedback` — save `helpful` or `not_helpful`
- `GET /admin/knowledge` and `POST /admin/knowledge` — list/add FAQ articles
- `GET /admin/metrics` — usage metrics
- `GET /health` — health check

## Important limitations
This is a student demo, not a production support service. Escalation creates a database record only; it does not contact a real agent. Admin routes are not authenticated. Replace generic FAQ answers with approved organization policies. Protect API keys and never commit `.env`. Add authentication, rate limiting, privacy controls, prompt-injection testing, automated tests, and a real ticketing integration before production use.
