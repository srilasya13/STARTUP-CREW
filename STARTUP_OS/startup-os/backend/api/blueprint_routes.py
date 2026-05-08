"""StartupOS — Blueprint Routes (Pydantic-validated)"""
from fastapi import APIRouter, HTTPException, status
from models.schemas import BlueprintRequest
from utils.logger import get_logger

logger = get_logger(__name__)
router = APIRouter()


@router.post("/generate", summary="Generate complete AI startup blueprint", status_code=status.HTTP_200_OK)
async def generate_blueprint(body: BlueprintRequest):
    """Orchestrates 8 AI C-Suite agents + RL optimizer + Monte Carlo simulation."""
    try:
        from agents.orchestrator import StartupOrchestrator
        context = {
            "budget": body.budget or 500_000,
            "team_size": body.team_size or 5,
            "target_market": body.target_market,
            "jurisdiction": "US",
        }
        agent_filter = [a.value for a in body.agents] if body.agents else None
        result = await StartupOrchestrator().run(
            idea=body.idea,
            industry=body.industry.value,
            stage=body.stage.value,
            context=context,
            agent_filter=agent_filter,
        )
        if body.include_rl_optimization and "rl_optimization" not in result:
            result["rl_optimization"] = None  # already handled inside orchestrator

        if True:  # always attempt simulation (matches UI default)
            try:
                from simulation.monte_carlo import MonteCarloSimulator
                budget = context["budget"]
                sr = MonteCarloSimulator().run(
                    startup_idea=body.idea,
                    industry=body.industry.value,
                    initial_investment=budget,
                    monthly_burn_rate=budget / 10,
                    num_simulations=500,
                )
                result["simulation_summary"] = {
                    "success_probability": sr["success_probability"],
                    "median_runway_months": sr["median_runway_months"],
                    "arr_at_exit": sr["arr_at_exit"],
                    "risk_factors": sr["risk_factors"],
                }
            except Exception as sim_err:
                result["simulation_summary"] = {"error": str(sim_err)}

        return result
    except HTTPException:
        raise
    except Exception as exc:
        logger.error(f"Blueprint generation failed: {exc}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/list", summary="List all blueprints")
async def list_blueprints():
    return {
        "blueprints": [
            {"id": "bp_001", "startup_name": "LegalFlowAI", "industry": "legaltech"},
            {"id": "bp_002", "startup_name": "HealthNexus", "industry": "healthtech"},
        ],
        "total": 2,
    }


@router.get("/{blueprint_id}", summary="Get blueprint by ID")
async def get_blueprint(blueprint_id: str):
    return {"message": f"Blueprint {blueprint_id} (demo)", "blueprint_id": blueprint_id}
