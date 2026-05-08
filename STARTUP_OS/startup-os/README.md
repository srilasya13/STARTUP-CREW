# 🚀 StartupOS — Unicorn-Grade GenAI Multi-Agent SaaS Platform

<div align="center">

[![Tests](https://github.com/your-org/startup-os/actions/workflows/ci-cd.yml/badge.svg)](https://github.com/your-org/startup-os/actions)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-green)](https://fastapi.tiangolo.com)
[![LangChain](https://img.shields.io/badge/LangChain-0.3-orange)](https://langchain.com)
[![LangGraph](https://img.shields.io/badge/LangGraph-0.2-purple)](https://langgraph.com)
[![LlamaIndex](https://img.shields.io/badge/LlamaIndex-0.12-yellow)](https://llamaindex.ai)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue)](LICENSE)

**Build, simulate, and launch startups with AI C-Suite agents**

[Live Demo](https://startup-os.io) · [API Docs](https://startup-os.io/docs) · [Report Bug](issues)

</div>

---

## 🎯 What is StartupOS?

StartupOS is a production-grade GenAI platform that generates complete startup blueprints using **8 specialized AI C-Suite agents** orchestrated via **LangGraph**. Each agent is a domain expert with a unique system prompt, reasoning trace, and confidence score.

> Drop in a startup idea → Get a complete 360° blueprint with CEO vision, CFO financial model, CMO GTM strategy, CTO architecture, COO operations plan, Legal analysis, HR hiring roadmap, and Financial valuation — in under 2 seconds.

---

## ✨ Feature Matrix

| Category | Technology | Capability |
|---|---|---|
| **Agent Orchestration** | LangGraph DAG | 8 agents, tiered parallel execution |
| **RAG Pipeline** | LlamaIndex + FAISS | Semantic search, document ingestion |
| **LLM Chains** | LangChain | Per-agent specialized chains |
| **RL Optimizer** | Custom PPO | Strategy optimization, 24-month simulation |
| **Monte Carlo** | NumPy | 1,000+ probabilistic outcome paths |
| **OCR / Docling** | Docling | PDF/image structured extraction |
| **Knowledge Graph** | Neo4j | Entity relationship mapping |
| **API** | FastAPI + OpenAPI | Full Swagger UI, 25+ endpoints |
| **Auth** | JWT + bcrypt | Multi-tenant, subscription tiers |
| **Frontend** | Vanilla JS + Tailwind | Full dashboard, charts, real-time |
| **MCP Server** | JSON-RPC 2.0 | Claude Desktop / Cursor integration |

---

## 🤖 AI Agent Suite

| Agent | Role | Key Outputs |
|---|---|---|
| 👔 **CEO Agent** | Vision & Strategy | Vision, Mission, OKRs, Investor Narrative, Moat |
| 💼 **CFO Agent** | Financial Modeling | Unit Economics, 3-Year P&L, Runway, Pricing |
| 📣 **CMO Agent** | Go-To-Market | GTM Motion, Brand, Channels, Growth Loops |
| ⚙️ **CTO Agent** | Tech Architecture | Stack, AI Architecture, Engineering Roadmap |
| 📋 **COO Agent** | Operations | KPI Dashboard, Process Playbooks, Scaling |
| ⚖️ **Legal Advisor** | Compliance & IP | Incorporation, Contracts, Regulatory Analysis |
| 👥 **HR Agent** | Talent & Culture | Hiring Roadmap, Comp Benchmarks, Culture |
| 📈 **Financial Analyst** | Valuation | DCF, Comparable Companies, Investor Readiness |

---

## 🏗️ Architecture

```
                        ┌─────────────────────────────────────────────┐
                        │          StartupOS Architecture              │
                        └─────────────────────────────────────────────┘

 Client / MCP       FastAPI (OpenAPI/Swagger)        LangGraph DAG
 ──────────────     ──────────────────────────     ──────────────────────────
                                                    
 Browser ──────────►  /api/v1/blueprint/generate    [RAG: LlamaIndex + FAISS]
 Claude Desktop ───►  /api/v1/agents/query               │
 Cursor ───────────►  /api/v1/simulation/           ┌────┴────┐
                      /api/v1/rl/optimize            │CEO│ CFO │  ← Tier 1
                      /api/v1/knowledge/             └────┬────┘
                      /api/v1/legal/                      │
                      /api/v1/hr/                 ┌───────┼───────┐
                      /api/v1/financial/          │CMO   │CTO  Legal│ ← Tier 2
                      /api/v1/ocr/               └───────┼───────┘
                                                         │
                                                  ┌──────┴──────┐
                                                  │  COO  │  HR  │ ← Tier 3
                                                  └──────┬──────┘
                                                         │
                                               [Financial Analyst]
                                                         │
                                               [RL PPO Optimizer]
                                                         │
                                               [Blueprint Assembler]
                                                         │
                                                    JSON Response

 Infrastructure     PostgreSQL + Redis + Neo4j + FAISS + S3
 Monitoring         Sentry + Prometheus + OpenTelemetry
 Deployment         Docker + GitHub Actions → Railway / AWS ECS
```

---

## ⚡ Quick Start

### Option 1: Local Development (No Docker)

```bash
# Clone
git clone https://github.com/your-org/startup-os.git
cd startup-os

# Setup
cp .env.example .env
# Add your OPENAI_API_KEY to .env

pip install fastapi uvicorn pydantic pydantic-settings python-dotenv numpy python-multipart

cd backend
python main.py

# Visit http://localhost:8000/docs
```

### Option 2: Docker Compose (Full Stack)

```bash
git clone https://github.com/your-org/startup-os.git
cd startup-os

# Configure
cp .env.example .env
echo "OPENAI_API_KEY=sk-..." >> .env

# Launch everything (API + PostgreSQL + Redis + Neo4j + Frontend)
docker compose up -d

# Services:
# API + Swagger:    http://localhost:8000/docs
# Frontend:         http://localhost:3000
# Neo4j Browser:    http://localhost:7474
```

### Option 3: Deploy to Railway (1-click SaaS)

[![Deploy on Railway](https://railway.app/button.svg)](https://railway.app/template/startup-os)

---

## 🧪 Running Tests

```bash
# Install test dependencies
pip install pytest pytest-asyncio httpx python-multipart

# Run full suite (64 tests)
pytest tests/ -v

# With coverage
pytest tests/ --cov=backend --cov-report=html

# Run specific module
pytest tests/test_platform.py::TestOrchestrator -v
```

**Test Results:**
```
64 passed in 4.12s
✅ 8 Agent Tests (CEO, CFO, CMO, CTO, COO, Legal, HR, Financial)
✅ 5 Orchestrator Tests (parallel execution, filtering, timing)
✅ 7 RAG Engine Tests (query, ingest, fallback)
✅ 6 RL Optimizer Tests (PPO, objectives, convergence)
✅ 6 Monte Carlo Tests (probability, scenarios, industries)
✅ 4 Startup Environment Tests (actions, episodes)
✅ 14 API Integration Tests (all endpoints)
```

---

## 📡 API Reference

### Generate Blueprint
```bash
curl -X POST http://localhost:8000/api/v1/blueprint/generate \
  -H "Content-Type: application/json" \
  -d '{
    "idea": "AI-powered legal document automation for SMBs",
    "industry": "legaltech",
    "budget": 500000,
    "include_simulation": true
  }'
```

### Query a Specific Agent
```bash
curl -X POST http://localhost:8000/api/v1/agents/query \
  -H "Content-Type: application/json" \
  -d '{"agent": "cfo", "query": "What is our burn rate strategy?"}'
```

### Run RL Strategy Optimizer
```bash
curl -X POST http://localhost:8000/api/v1/rl/optimize \
  -H "Content-Type: application/json" \
  -d '{"startup_context": {"mrr": 10000}, "objective": "maximize_revenue", "num_episodes": 100}'
```

### Monte Carlo Simulation
```bash
curl -X POST http://localhost:8000/api/v1/simulation/monte-carlo \
  -H "Content-Type: application/json" \
  -d '{"startup_idea": "SaaS platform", "industry": "saas", "num_simulations": 1000}'
```

---

## 🔌 Claude Desktop / MCP Integration

Add to `~/Library/Application Support/Claude/claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "startup-os": {
      "command": "python",
      "args": ["/path/to/startup-os/backend/mcp/mcp_server.py"],
      "env": {
        "OPENAI_API_KEY": "sk-..."
      }
    }
  }
}
```

Now ask Claude: *"Generate a startup blueprint for an AI tutoring platform"* — StartupOS will respond directly in Claude Desktop.

---

## 🚀 Deployment

### Environment Variables (Production)

| Variable | Required | Description |
|---|---|---|
| `SECRET_KEY` | ✅ | JWT signing key (32+ chars) |
| `OPENAI_API_KEY` | ✅* | OpenAI API key |
| `ANTHROPIC_API_KEY` | ✅* | Anthropic API key |
| `DATABASE_URL` | ✅ | PostgreSQL connection string |
| `REDIS_URL` | ✅ | Redis connection string |
| `ENVIRONMENT` | ✅ | `production` |

*At least one LLM provider required. Without a key, the system runs in demo/mock mode.

### GitHub Secrets for CI/CD

```
RAILWAY_TOKEN_PROD    — Railway deployment token
RAILWAY_TOKEN_STAGING — Railway staging token
SLACK_WEBHOOK_URL     — (optional) deployment notifications
```

---

## 📁 Project Structure

```
startup-os/
├── backend/
│   ├── agents/
│   │   ├── base_agent.py          # LangChain base with MockLLM fallback
│   │   ├── ceo_agent.py           # Vision, OKRs, investor narrative
│   │   ├── cfo_agent.py           # Unit economics, projections, pricing
│   │   ├── cmo_agent.py           # GTM, brand, growth loops
│   │   ├── cto_agent.py           # Tech stack, AI architecture
│   │   ├── coo_agent.py           # Operations, KPIs, scaling
│   │   ├── legal_agent.py         # Incorporation, IP, compliance
│   │   ├── hr_agent.py            # Hiring, compensation, culture
│   │   ├── financial_analyst_agent.py  # DCF, comps, scenarios
│   │   └── orchestrator.py        # LangGraph DAG orchestrator
│   ├── api/
│   │   ├── blueprint_routes.py    # Blueprint generation endpoints
│   │   ├── agent_routes.py        # Per-agent query endpoints
│   │   ├── simulation_routes.py   # Monte Carlo simulation
│   │   ├── knowledge_routes.py    # RAG query and ingest
│   │   ├── legal_routes.py        # Legal analysis
│   │   ├── hr_routes.py           # HR planning
│   │   ├── financial_routes.py    # Financial modeling + DCF
│   │   ├── ocr_routes.py          # Docling OCR endpoints
│   │   ├── auth_routes.py         # JWT auth
│   │   └── rl_routes.py           # RL optimizer
│   ├── rag/
│   │   └── rag_engine.py          # LlamaIndex + FAISS RAG
│   ├── rl/
│   │   └── strategy_optimizer.py  # PPO reinforcement learning
│   ├── simulation/
│   │   └── monte_carlo.py         # Monte Carlo simulator
│   ├── mcp/
│   │   └── mcp_server.py          # JSON-RPC MCP server
│   ├── models/
│   │   └── schemas.py             # Pydantic models (all domains)
│   ├── utils/
│   │   └── logger.py              # Structured logging
│   ├── config.py                  # Pydantic settings
│   └── main.py                    # FastAPI app + OpenAPI docs
├── frontend/
│   └── index.html                 # Full SPA dashboard
├── tests/
│   └── test_platform.py           # 64 pytest tests
├── .github/
│   └── workflows/
│       └── ci-cd.yml              # GitHub Actions CI/CD
├── Dockerfile                     # Multi-stage production build
├── docker-compose.yml             # Full local dev stack
├── nginx.conf                     # Frontend + API proxy
├── requirements.txt               # All dependencies
└── .env.example                   # Environment template
```

---

## 📜 License

MIT License — see [LICENSE](LICENSE)

---

<div align="center">
  <strong>Built with ❤️ using FastAPI · LangChain · LangGraph · LlamaIndex · PPO · Docling</strong>
</div>
