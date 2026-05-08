"""StartupOS — Simulation Routes (Pydantic-validated)"""
from fastapi import APIRouter, HTTPException
from models.schemas import SimulationRequest
from utils.logger import get_logger

logger = get_logger(__name__)
router = APIRouter()


@router.post("/monte-carlo", summary="Run Monte Carlo simulation")
async def run_simulation(body: SimulationRequest):
    """Run probabilistic startup outcome simulation with 100–10,000 paths."""
    try:
        from simulation.monte_carlo import MonteCarloSimulator
        return MonteCarloSimulator().run(
            startup_idea=body.startup_idea,
            industry=body.industry.value,
            initial_investment=body.initial_investment,
            monthly_burn_rate=body.monthly_burn_rate,
            expected_mrr_growth_rate=body.expected_mrr_growth_rate,
            num_simulations=body.num_simulations,
            time_horizon_months=body.time_horizon_months,
            churn_rate=body.churn_rate,
            customer_acquisition_cost=body.customer_acquisition_cost,
            average_revenue_per_user=body.average_revenue_per_user,
        )
    except Exception as exc:
        logger.error(f"Simulation failed: {exc}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/scenarios", summary="Get pre-built scenario templates")
async def get_scenarios():
    return {
        "scenarios": [
            {"name": "Aggressive Growth",   "monthly_burn_rate": 100_000, "expected_mrr_growth_rate": 0.20, "description": "High burn, high growth"},
            {"name": "Default Growth",      "monthly_burn_rate":  50_000, "expected_mrr_growth_rate": 0.15, "description": "Balanced approach"},
            {"name": "Capital Efficient",   "monthly_burn_rate":  25_000, "expected_mrr_growth_rate": 0.10, "description": "Low burn, steady growth"},
        ]
    }
