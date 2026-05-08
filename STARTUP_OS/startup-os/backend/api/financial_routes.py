"""StartupOS — Financial Routes (Pydantic-validated)"""
from fastapi import APIRouter, HTTPException
from models.schemas import FinancialModelRequest
from utils.logger import get_logger

logger = get_logger(__name__)
router = APIRouter()


@router.post("/model", summary="Generate financial model and valuation")
async def generate_financial_model(body: FinancialModelRequest):
    """Generate DCF, unit economics, and 3-year projections for a startup."""
    try:
        from agents.financial_analyst_agent import FinancialAnalystAgent
        result = FinancialAnalystAgent().analyze(
            startup_idea=body.startup_idea,
            industry=body.industry.value,
            context={"budget": body.initial_mrr or 500_000},
        )
        return result.to_dict()
    except Exception as exc:
        logger.error(f"Financial model failed: {exc}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))


@router.post("/dcf", summary="Run DCF valuation")
async def run_dcf(body: dict):
    """Simple DCF calculator — year-3 revenue based terminal value."""
    revenue = body.get("year3_revenue", 5_000_000)
    wacc = body.get("wacc", 0.25)
    terminal_growth = body.get("terminal_growth", 0.03)
    ebitda_margin = body.get("ebitda_margin", 0.25)
    ebitda = revenue * ebitda_margin
    tv = ebitda * (1 + terminal_growth) / (wacc - terminal_growth)
    dcf = sum([
        revenue * 0.10 / (1 + wacc),
        revenue * 0.25 / (1 + wacc) ** 2,
        (revenue * 0.40 + tv) / (1 + wacc) ** 3,
    ])
    return {
        "dcf_valuation": round(dcf, -4),
        "terminal_value": round(tv, -4),
        "wacc": wacc,
        "assumptions": {"year3_revenue": revenue, "ebitda_margin": ebitda_margin},
    }
