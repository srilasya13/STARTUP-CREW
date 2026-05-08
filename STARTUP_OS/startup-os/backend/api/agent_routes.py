"""StartupOS — Agent Routes (Pydantic-validated)"""
import importlib
import time

from fastapi import APIRouter, HTTPException
from models.schemas import AgentQueryRequest
from utils.logger import get_logger

logger = get_logger(__name__)
router = APIRouter()

_AGENT_MAP = {
    "ceo": ("ceo_agent", "CEOAgent"),
    "cfo": ("cfo_agent", "CFOAgent"),
    "cmo": ("cmo_agent", "CMOAgent"),
    "cto": ("cto_agent", "CTOAgent"),
    "coo": ("coo_agent", "COOAgent"),
    "legal": ("legal_agent", "LegalAgent"),
    "hr": ("hr_agent", "HRAgent"),
    "financial_analyst": ("financial_analyst_agent", "FinancialAnalystAgent"),
}


@router.post("/query", summary="Query a specific AI agent")
async def query_agent(body: AgentQueryRequest):
    """Direct query to a specific C-Suite agent with optional RAG context."""
    entry = _AGENT_MAP.get(body.agent.value)
    if not entry:
        raise HTTPException(status_code=422, detail=f"Unknown agent: {body.agent}")
    mod_name, cls_name = entry
    try:
        mod = importlib.import_module(f"agents.{mod_name}")
        agent = getattr(mod, cls_name)()
        start = time.time()
        response = agent.query(body.query, context=body.context)
        return {
            "agent": body.agent.value,
            "query": body.query,
            "response": response,
            "confidence": 0.85,
            "latency_ms": round((time.time() - start) * 1000, 1),
        }
    except Exception as exc:
        logger.error(f"Agent query failed [{body.agent}]: {exc}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/list", summary="List available agents")
async def list_agents():
    return {
        "agents": [
            {"role": "ceo",              "name": "CEO Agent",          "description": "Vision, strategy, OKRs, investor narrative"},
            {"role": "cfo",              "name": "CFO Agent",          "description": "Financial modeling, fundraising, unit economics"},
            {"role": "cmo",              "name": "CMO Agent",          "description": "GTM strategy, brand, growth loops"},
            {"role": "cto",              "name": "CTO Agent",          "description": "Tech stack, architecture, roadmap"},
            {"role": "coo",              "name": "COO Agent",          "description": "Operations, KPIs, scaling"},
            {"role": "legal",            "name": "Legal Advisor",      "description": "Incorporation, IP, compliance"},
            {"role": "hr",               "name": "HR Agent",           "description": "Talent strategy, compensation, culture"},
            {"role": "financial_analyst","name": "Financial Analyst",  "description": "DCF, comps, scenario analysis"},
        ]
    }
