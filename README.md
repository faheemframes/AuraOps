# AuraOps — Autonomous Agentic Receptionist & Operations Platform

**AuraOps** is an enterprise-grade conversational AI receptionist and operations orchestrator designed for service-oriented businesses (clinics, salons, wellness studios, and co-working spaces). Built with **LangChain**, a **Qdrant Vector Database RAG** pipeline, **FastAPI**, **React**, and **Scikit-Learn**, AuraOps blends real-time semantic knowledge retrieval with multi-step tool-calling agents to automate calendar bookings, customer relationship management, and predictive no-show mitigation.

---

## UI Preview (No Setup Required)

View the rendered frontend directly here or download the printable 4-page deck: **[`docs/AuraOps_UI_Preview.pdf`](docs/AuraOps_UI_Preview.pdf)**.

### Landing Page
![AuraOps Landing Page](docs/screenshots/landing-page.png)

### Floating AI Chat Widget *(demo conversation)*
Showcases multi-turn natural language booking with visible tool-invocation tags (`faq_lookup`, `calendar_list_slots`, `calendar_create_event`, `db_log_booking`, `predict_no_show`).

![AuraOps AI Chat Widget](docs/screenshots/chat-widget.png)

### Admin Authentication & Operations Dashboard *(seeded sample data)*
Protected by `X-Admin-API-Key` and backed by live `/admin/stats` and `/admin/bookings/today` queries.

| Admin Sign-In | Operations Dashboard |
|---|---|
| ![AuraOps Admin Login](docs/screenshots/admin-login.png) | ![AuraOps Admin Dashboard](docs/screenshots/admin-dashboard.png) |

---

## 🌟 Key Capabilities (Aligned with Enterprise AI Stack)

1. **RAG Knowledge Base with Qdrant Vector DB**: Semantic search across business policies, operating hours, and service catalogs powered by `qdrant-client` and dense embeddings.
2. **LangChain Tool-Calling Agent**: Dynamic intent routing and multi-step reasoning (`create_tool_calling_agent` + `AgentExecutor`) with OpenAI or any OpenAI-compatible server (set `OPENAI_BASE_URL`, e.g. a local Ollama).
3. **Agentic System & Tool Ecosystem**: 6 specialized tools for real-time Google Calendar scheduling, CRM customer management, audit logging, and risk inference.
4. **Evaluation Harness**: Built-in benchmark suite (`evals/evaluate_agent.py` and `tests/test_eval_harness.py`) measuring tool routing accuracy, end-to-end response latency (mean, p50, p95), and required-fact coverage.
5. **Production Containerization**: Multi-stage `Dockerfile` (Node 20 frontend compilation + Python 3.11 backend) paired with `docker-compose.yml` for unified deployment with PostgreSQL.
6. **Git-based CI/CD**: Automated GitHub Actions workflow (`.github/workflows/ci.yml`) running unit tests, RAG retrieval tests, evaluation-harness tests (mocked model), and frontend and container builds.

---

## Architecture

```
auraops/
├── .github/
│   └── workflows/
│       └── ci.yml               # GitHub Actions CI/CD pipeline
├── app/
│   ├── main.py                  # FastAPI entry‑point & metrics registry
│   ├── core/
│   │   ├── settings.py          # Env configuration (LLM, Qdrant, Calendar, DB)
│   │   └── security.py          # Admin API key auth & in-memory sliding IP rate limiter
│   ├── rag/
│   │   ├── __init__.py          # RAG module exports
│   │   └── vector_store.py      # Qdrant Vector DB store, collections, and embeddings
│   ├── agent/
│   │   ├── agent.py             # LangChain tool‑calling agent with session memory
│   │   └── tools.py             # Tools connected to Qdrant RAG, DB, GCal, and ML
│   ├── db/
│   │   ├── session.py           # Engine + session management
│   │   ├── models.py            # SQLAlchemy models (Customer, Booking)
│   │   └── crud.py              # Optimized query helpers with eager loading
│   ├── ml/
│   │   ├── no_show_model.py     # Production model loader and heuristic fallback
│   │   └── no_show_pipeline.joblib  # Trained model artifact
│   ├── integrations/
│   │   └── google_calendar.py   # Google Calendar v3 API client with stub fallback
│   ├── llm/
│   │   └── chat.py              # Single-turn LCEL chain (legacy/fallback)
│   └── schemas/
│       ├── chat.py              # Pydantic request / response models
│       └── ml.py                # Pydantic ML schemas
├── evals/
│   └── evaluate_agent.py        # Benchmark evaluation harness (accuracy, latency, quality)
├── docs/
│   ├── AuraOps_UI_Preview.pdf   # Printable 4-page frontend UI preview deck
│   └── screenshots/             # Rendered UI screenshots embedded in README
├── frontend/
│   ├── src/
│   │   ├── App.jsx              # React SPA (landing page, chat widget, admin dashboard)
│   │   └── index.css            # Responsive design system
│   ├── vite.config.js           # Vite config with API proxy
│   └── package.json
├── ml/
│   ├── train.py                 # Download, preprocess, and train ML model (110k+ records)
│   └── model_card.md            # ML model details and metrics
├── tests/
│   ├── conftest.py              # In-memory database patcher
│   ├── test_rag.py              # Qdrant Vector DB RAG unit tests
│   ├── test_eval_harness.py     # Agent evaluation harness integration tests
│   ├── test_db.py               # Database and CRUD unit tests
│   ├── test_admin.py            # Admin endpoint integration tests
│   ├── test_ml.py               # ML prediction unit and route tests
│   ├── test_tools.py            # Tool unit tests
│   └── test_google_calendar.py  # Calendar unit + integration tests
├── alembic/                     # Database migrations
├── Dockerfile                   # Multi-stage production container build
├── docker-compose.yml           # App + PostgreSQL orchestration
├── .env.example                 # Configuration template
└── requirements.txt
```

---

## Quick Start

```bash
# 1. Clone & enter the project
cd ai-receptionist

# 2. Create venv & install
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 3. Configure
cp .env.example .env
# → Edit .env: set OPENAI_API_KEY (required)
# → Optionally set Google Calendar variables
# → Set ADMIN_API_KEY to open the admin dashboard

# 4. Optional: retrain the ML model (a trained copy is included)
python -m ml.train

# 5. Initialize Database
alembic upgrade head

# 6. Build frontend & start
cd frontend && npm install && npm run build && cd ..
cp -r frontend/dist/ app/static/
uvicorn app.main:app --reload

# 7. Open http://localhost:8000
```

---

## Frontend

The frontend is a React SPA built with Vite, featuring:

- **Landing page** — explains the product with animated sections
- **Chat widget** — floating button that opens a conversation with the AI agent
- **Admin dashboard** — protected by API key; shows bookings, stats, and breakdowns

### Development mode (hot reload)

```bash
# Terminal 1: Backend
uvicorn app.main:app --reload --port 8000

# Terminal 2: Frontend (proxies API calls to :8000)
cd frontend && npm run dev -- --port 5173
```

### Production mode (unified)

```bash
cd frontend && npm run build && cd ..
cp -r frontend/dist/ app/static/
uvicorn app.main:app --port 8000
# → Visit http://localhost:8000
```

---

## 🧠 Qdrant Vector Database & RAG System

AuraOps uses **Qdrant** for semantic retrieval across the business knowledge base. Rather than relying on rigid keyword matching:
* Knowledge documents (hours, policies, pricing, services, amenities) are indexed into a high-dimensional vector space.
* When a user makes an inquiry, the `faq_lookup` tool performs cosine similarity vector search to extract the most relevant policy document.
* Configure `QDRANT_LOCATION` in `.env` to `:memory:` (default for embedded operation), a local disk path, or a remote Qdrant cluster (`http://localhost:6333`).

---

## 📊 Evaluation Harness (Quality, Latency & Tool Routing)

AuraOps includes an automated benchmark harness to evaluate agent performance across 3 key operational dimensions:
1. **Tool-Routing Accuracy**: Asserts that customer intents are routed to the expected tool (`faq_lookup`, `calendar_list_slots`, `predict_no_show`, etc.).
2. **Execution Latency**: Quantifies response speed with mean, p50, and p95 latency percentiles.
3. **Fact Coverage**: Checks by keyword match that required facts (hours, pricing, cancellation terms) are in the final reply.

Measured on 32 single-turn cases (temperature 0, one run, Apple M4, served by Ollama with `nomic-embed-text` embeddings):

| Model | Correct tool choice | Fact coverage | p50 latency | p95 latency | Failed runs |
|---|---:|---:|---:|---:|---:|
| Qwen 2.5 3B | **28/32 (87.5%)** | 0.97 | 2.1 s | 4.6 s | 0 |
| Llama 3.2 3B | 26/32 (81.2%) | 0.81 | 7.2 s | 9.5 s | 2 |

Both models sometimes answer policy questions without looking them up, and Llama also calls tools for simple greetings. Fact coverage is a keyword match, so it cannot catch every wrong answer. Full outputs are in `evals/report_*.json`.

```bash
# Run the evaluation benchmark (use a throwaway database: the tools write to it)
DATABASE_URL=sqlite:///./eval.db python evals/evaluate_agent.py

# Run all automated tests including the evaluation regression suite
pytest -v tests/
```

---

## Database Setup & Migrations

By default, the application runs on a local **SQLite** database (`receptionist.db`). Tables are automatically created at startup.

### Using PostgreSQL

```env
DATABASE_URL=postgresql://username:password@localhost:5432/dbname
```

### Managing Migrations (Alembic)

```bash
alembic revision --autogenerate -m "Add new column"
alembic upgrade head
```

---

## Google Calendar Setup

### 1. Create a Google Cloud Project

1. Go to [console.cloud.google.com](https://console.cloud.google.com)
2. Enable the **Google Calendar API** under **APIs & Services → Library**

### 2. Create a Service Account

1. **APIs & Services → Credentials → Create Credentials → Service account**
2. Download the JSON key file and save it (e.g. `credentials/service-account.json`)

### 3. Share Your Calendar

1. Open [Google Calendar](https://calendar.google.com)
2. Share the target calendar with the service account's email (`client_email` in the JSON)
3. Set permission to **Make changes to events**

### 4. Configure

```env
GOOGLE_SERVICE_ACCOUNT_FILE=credentials/service-account.json
GOOGLE_CALENDAR_ID=primary
BUSINESS_TIMEZONE=Asia/Karachi
```

> **No credentials?** No problem — the app falls back to stub data automatically.

---

## Configuration Reference

| Variable                      | Default                       | Description                                    |
|-------------------------------|-------------------------------|------------------------------------------------|
| `OPENAI_API_KEY`              | *(required)*                  | OpenAI API key                                 |
| `LLM_MODEL_NAME`              | `gpt-4o-mini`                 | Model name                                     |
| `LLM_TEMPERATURE`             | `0.3`                         | Sampling temperature                           |
| `LOG_LEVEL`                   | `INFO`                        | Python log level                               |
| `DATABASE_URL`                | `sqlite:///./receptionist.db` | Database URL (SQLite or PostgreSQL)             |
| `ADMIN_API_KEY`               | `""`                          | Admin dashboard key (empty = admin closed)     |
| `CHAT_RATE_LIMIT_PER_MINUTE`  | `60`                          | Max chat requests per IP per minute             |
| `GOOGLE_SERVICE_ACCOUNT_FILE` | `""`                          | Path to service account JSON (empty = stubs)   |
| `GOOGLE_CALENDAR_ID`          | `primary`                     | Target calendar ID                             |
| `BUSINESS_TIMEZONE`           | `Asia/Karachi`                | IANA timezone                                  |
| `BUSINESS_HOURS_START`        | `9`                           | Opening hour (24h)                             |
| `BUSINESS_HOURS_END`          | `19`                          | Closing hour (24h)                             |
| `BUSINESS_DAYS`               | `0,1,2,3,4,5`                 | Working days (0=Mon, 6=Sun)                    |
| `BOOKING_BUFFER_MINUTES`      | `15`                          | Gap between appointments                       |
| `DEFAULT_SLOT_WINDOW_DAYS`    | `14`                          | How far ahead to search                        |

---

## Running Tests

```bash
source .venv/bin/activate

# All unit + route tests (no credentials needed, in-memory DB)
python -m pytest tests/ -v -k "not integration"

# Google Calendar integration tests (require real credentials)
python -m pytest tests/test_google_calendar.py -v -m integration
```

---

## API Endpoints

### `GET /health`
Returns `{"status": "ok"}`.

### `POST /chat`

```json
// Request
{"message": "I'd like to book a haircut for tomorrow at 3 PM", "session_id": "optional"}

// Response
{"reply": "I found some available slots...", "tools_called": ["calendar_list_slots"], "usage": null}
```

### `GET /admin/bookings/today`
**Header:** `X-Admin-API-Key: <your key>`

Returns today's bookings with customer details.

### `GET /admin/stats`
**Header:** `X-Admin-API-Key: <your key>`

Returns aggregated booking stats, service breakdown, and system metrics.

### `POST /ml/no_show`

```json
// Request
{"age": 30, "days_until_appointment": 5, "past_no_shows": 1, "appointment_hour": 14, "day_of_week": 1}

// Response
{"no_show_probability": 0.364, "risk_level": "high"}
```

Interactive API docs: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

---

## Docker Deployment

### Docker Compose (recommended)

```bash
# Set your environment variables in .env (POSTGRES_PASSWORD and ADMIN_API_KEY are required)
docker-compose up --build
```

This launches:
1. A **PostgreSQL** database on port `5432`
2. The **unified app** on port `8000` (FastAPI + React SPA)
3. Alembic migrations run automatically on startup

### Cloud Deployment (Render / Railway / VPS)

1. Connect your GitHub repository
2. Select **Docker** as the environment
3. Configure environment variables: `OPENAI_API_KEY`, `ADMIN_API_KEY`, `DATABASE_URL`, `GOOGLE_SERVICE_ACCOUNT_FILE`, `GOOGLE_CALENDAR_ID`
4. Deploy — the Dockerfile compiles the React SPA, runs migrations, and starts the unified app

---

## Security

- **Admin auth**: All `/admin/*` endpoints require `X-Admin-API-Key` header. There is no default key: admin routes return 503 until `ADMIN_API_KEY` is set.
- **Rate limiting**: In-memory per-IP limiter on `/chat` (default: 60 req/min). Exceeding returns HTTP 429.
- **CORS**: Configured to allow all origins in dev. Restrict `allow_origins` in production.
- **Secrets**: All credentials loaded from environment variables, never committed to git.
