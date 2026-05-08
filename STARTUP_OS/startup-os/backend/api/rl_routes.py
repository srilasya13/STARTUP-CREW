"""StartupOS — Reinforcement Learning Routes (Pydantic-validated)"""
from fastapi import APIRouter, HTTPException
from models.schemas import RLOptimizationRequest
from utils.logger import get_logger

logger = get_logger(__name__)
router = APIRouter()


@router.post("/optimize", summary="Run RL strategy optimizer")
async def optimize_strategy(body: RLOptimizationRequest):
    """Run PPO-based strategy optimization to find optimal resource allocation."""
    try:
        from rl.strategy_optimizer import StrategyOptimizer
        return StrategyOptimizer().optimize(
            startup_context=body.startup_context,
            objective=body.objective,
            num_episodes=min(body.num_episodes, 500),
        )
    except Exception as exc:
        logger.error(f"RL optimization failed: {exc}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/objectives", summary="List optimization objectives")
async def list_objectives():
    return {
        "objectives": [
            {"id": "maximize_revenue", "description": "Maximize MRR growth over 24-month horizon"},
            {"id": "minimize_burn",    "description": "Minimize cash burn while maintaining growth"},
            {"id": "maximize_growth",  "description": "Maximize market penetration and customer acquisition"},
        ]
    }
