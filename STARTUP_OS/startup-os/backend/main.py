"""
StartupOS - Unicorn-Grade GenAI Multi-Agent SaaS Platform
==========================================================
FastAPI application with full OpenAPI/Swagger documentation.
"""

import os
import time
import warnings
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.openapi.docs import get_swagger_ui_html, get_redoc_html

from config import settings
from utils.logger import get_logger
from api import (
    blueprint_routes,
    agent_routes,
    simulation_routes,
    knowledge_routes,
    legal_routes,
    hr_routes,
    financial_routes,
    ocr_routes,
    auth_routes,
    rl_routes,
)

logger = get_logger(__name__)

# ── Startup Warnings ─────────────────────────────────────────────────────────
if settings.SECRET_KEY == "dev-secret-key-change-in-production-32chars!!":
    warnings.warn(
        "⚠️  SECRET_KEY is the insecure default. Anyone can forge JWTs! "
        "Set a strong random SECRET_KEY in your .env before deploying.",
        UserWarning,
        stacklevel=1,
    )

if not settings.OPENAI_API_KEY and not settings.ANTHROPIC_API_KEY:
    logger.warning(
        "⚠️  Neither OPENAI_API_KEY nor ANTHROPIC_API_KEY is configured. "
        "All agents will fall back to MockLLM and return placeholder responses. "
        "Set at least one API key in your .env file."
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    logger.info("🚀 StartupOS GenAI Platform starting up...")
    logger.info(f"   Environment  : {settings.ENVIRONMENT}")
    logger.info(f"   LLM Provider : {settings.LLM_PROVIDER}")
    llm_ok = bool(settings.OPENAI_API_KEY or settings.ANTHROPIC_API_KEY)
    logger.info(f"   LLM Key Set  : {'✅ Yes' if llm_ok else '❌ No — using MockLLM'}")
    yield
    logger.info("🛑 StartupOS shutting down...")


app = FastAPI(
    title="StartupOS - GenAI Multi-Agent Platform",
    description="""
## 🚀 StartupOS — Unicorn-Grade AI Startup Builder

Build, simulate, and launch startups with **AI C-Suite agents**, RAG intelligence,
reinforcement learning strategy optimization, and enterprise-grade tooling.

### 🤖 AI Agent Suite
- **CEO Agent** — Vision, strategy, OKRs, investor narrative
- **CFO Agent** — Financial modeling, burn rate, runway, fundraising
- **CMO Agent** — Go-to-market, brand positioning, growth loops
- **CTO Agent** — Tech stack, architecture, engineering roadmap
- **COO Agent** — Operations, processes, KPIs, hiring plan
- **Legal Advisor** — Incorporation, IP, compliance, contracts
- **HR Agent** — Talent strategy, culture, compensation, org design
- **Financial Analyst** — DCF models, scenario analysis, benchmarking

### 🧠 AI/ML Capabilities
- **RAG Pipeline** (LlamaIndex + FAISS) — Context-aware knowledge retrieval
- **Multi-Agent Orchestration** — Tiered parallel DAG execution
- **LangChain Chains** — Specialized reasoning chains per domain
- **Reinforcement Learning** — Strategy optimization via PPO
- **Large Reasoning Model** — Chain-of-thought deep analysis
- **MCP Server** — External tool integrations

### 📄 Document Intelligence
- **Docling OCR** — Extract structured data from PDFs/images
- **Knowledge Graph** — Neo4j-powered entity relationships
- **Monte Carlo Simulation** — Probabilistic startup forecasting

### 🔐 Enterprise SaaS
- JWT authentication & multi-tenancy
- Rate limiting & usage tracking
- Subscription tiers (Starter/Growth/Enterprise)
    """,
    version="2.0.0",
    contact={
        "name": "StartupOS Team",
        "url": "https://startup-os.io",
        "email": "team@startup-os.io",
    },
    license_info={
        "name": "MIT",
        "url": "https://opensource.org/licenses/MIT",
    },
    lifespan=lifespan,
    docs_url=None,
    redoc_url=None,
)

# ── Middleware ────────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(GZipMiddleware, minimum_size=1000)


@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    start_time = time.time()
    response = await call_next(request)
    process_time = time.time() - start_time
    response.headers["X-Process-Time"] = str(process_time)
    response.headers["X-StartupOS-Version"] = "2.0.0"
    return response


# ── Static Assets (CSS/JS/images inside frontend/) ───────────────────────────
# Mount /static to serve any assets co-located under frontend/static/ if present.
_FRONTEND_DIR = os.path.join(os.path.dirname(__file__), "..", "frontend")
_FRONTEND_DIR = os.path.abspath(_FRONTEND_DIR)
_STATIC_DIR   = os.path.join(_FRONTEND_DIR, "static")
if os.path.isdir(_STATIC_DIR):
    app.mount("/static", StaticFiles(directory=_STATIC_DIR), name="static")


# ── Custom Docs ───────────────────────────────────────────────────────────────
@app.get("/docs", include_in_schema=False)
async def custom_swagger_ui():
    return get_swagger_ui_html(
        openapi_url=app.openapi_url,
        title=f"{app.title} - Swagger UI",
        oauth2_redirect_url=app.swagger_ui_oauth2_redirect_url,
        swagger_js_url="https://cdn.jsdelivr.net/npm/swagger-ui-dist@5/swagger-ui-bundle.js",
        swagger_css_url="https://cdn.jsdelivr.net/npm/swagger-ui-dist@5/swagger-ui.css",
        swagger_favicon_url="https://fastapi.tiangolo.com/img/favicon.png",
    )


@app.get("/redoc", include_in_schema=False)
async def redoc_html():
    return get_redoc_html(
        openapi_url=app.openapi_url,
        title=f"{app.title} - ReDoc",
    )


# ── Routers ───────────────────────────────────────────────────────────────────
app.include_router(auth_routes.router,       prefix="/api/v1/auth",       tags=["🔐 Authentication"])
app.include_router(blueprint_routes.router,  prefix="/api/v1/blueprint",  tags=["📋 Blueprint Generator"])
app.include_router(agent_routes.router,      prefix="/api/v1/agents",     tags=["🤖 AI Agents"])
app.include_router(simulation_routes.router, prefix="/api/v1/simulation", tags=["📊 Simulation"])
app.include_router(knowledge_routes.router,  prefix="/api/v1/knowledge",  tags=["🧠 Knowledge Graph"])
app.include_router(legal_routes.router,      prefix="/api/v1/legal",      tags=["⚖️ Legal Advisor"])
app.include_router(hr_routes.router,         prefix="/api/v1/hr",         tags=["👥 HR & Talent"])
app.include_router(financial_routes.router,  prefix="/api/v1/financial",  tags=["💰 Financial Intelligence"])
app.include_router(ocr_routes.router,        prefix="/api/v1/ocr",        tags=["📄 Document Intelligence"])
app.include_router(rl_routes.router,         prefix="/api/v1/rl",         tags=["🎮 Reinforcement Learning"])


# ── Health & System ───────────────────────────────────────────────────────────
@app.get("/health", tags=["System"], summary="Health check")
async def health_check():
    llm_ok = bool(settings.OPENAI_API_KEY or settings.ANTHROPIC_API_KEY)
    return {
        "status": "healthy",
        "environment": settings.ENVIRONMENT,
        "llm_provider": settings.LLM_PROVIDER,
        "llm_configured": llm_ok,
        "mock_llm_active": not llm_ok,
        "features": {
            "rag": True,
            "mcp": True,
            "multi_agent_orchestration": True,
            "llamaindex": True,
            "reinforcement_learning": True,
            "ocr": True,
            "knowledge_graph": True,
            "monte_carlo": True,
        },
    }


# ── Frontend — serve index.html at root (fixes localhost:8000 returning JSON) ─
_INDEX_HTML = os.path.join(_FRONTEND_DIR, "index.html")


@app.get("/", include_in_schema=False)
async def serve_frontend():
    """Serve the frontend SPA. Falls back to JSON if index.html is missing."""
    if os.path.isfile(_INDEX_HTML):
        return FileResponse(_INDEX_HTML, media_type="text/html")
    # Graceful fallback — never breaks the API
    return JSONResponse({
        "platform": "StartupOS",
        "version": "2.0.0",
        "status": "operational",
        "ui": "frontend/index.html not found — open frontend/index.html directly or run via Docker",
        "docs": "/docs",
        "redoc": "/redoc",
        "health": "/health",
    })


# ── Exception Handlers ────────────────────────────────────────────────────────
@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": exc.detail,
            "status_code": exc.status_code,
            "path": str(request.url),
        },
    )


@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled exception: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"error": "Internal server error", "detail": str(exc)},
    )


if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.ENVIRONMENT == "development",
        log_level="info",
    )
