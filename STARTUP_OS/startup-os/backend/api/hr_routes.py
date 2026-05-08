"""StartupOS — HR Routes (Pydantic-validated)"""
from fastapi import APIRouter, HTTPException
from models.schemas import HRPlanRequest
from utils.logger import get_logger

logger = get_logger(__name__)
router = APIRouter()


@router.post("/plan", summary="Generate HR and hiring plan")
async def generate_hr_plan(body: HRPlanRequest):
    """Generate a comprehensive HR and talent strategy for a startup."""
    try:
        from agents.hr_agent import HRAgent
        result = HRAgent().analyze(
            startup_idea=body.startup_idea,
            industry=body.industry.value,
            context={
                "budget": body.budget_for_hiring_usd,
                "team_size": 5,
                "stage": body.stage.value,
            },
        )
        return result.to_dict()
    except Exception as exc:
        logger.error(f"HR plan failed: {exc}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/salary-benchmarks", summary="Get salary benchmarks by role and stage")
async def get_benchmarks(stage: str = "seed", industry: str = "saas"):
    benchmarks = {
        "seed":     {"engineer": {"min": 120_000, "max": 160_000}, "head_of_sales": {"min": 100_000, "max": 140_000}, "designer": {"min": 90_000, "max": 120_000}},
        "series_a": {"engineer": {"min": 150_000, "max": 200_000}, "head_of_sales": {"min": 130_000, "max": 180_000}, "designer": {"min": 110_000, "max": 150_000}},
        "series_b": {"engineer": {"min": 180_000, "max": 240_000}, "head_of_sales": {"min": 160_000, "max": 220_000}, "designer": {"min": 130_000, "max": 175_000}},
    }
    return {"stage": stage, "industry": industry, "benchmarks": benchmarks.get(stage, benchmarks["seed"])}
