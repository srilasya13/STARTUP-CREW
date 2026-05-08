"""
StartupOS — Monte Carlo Simulation Engine
Probabilistic startup outcome modeling with 1000+ scenario paths.
"""
import random
import math
import time
from typing import Any, Dict, List, Optional
from utils.logger import get_logger

logger = get_logger(__name__)


class MonteCarloSimulator:
    """
    Simulates startup financial outcomes using Monte Carlo methods.
    Models uncertainty in: growth rate, churn, CAC, market conditions.
    """

    INDUSTRY_PARAMS = {
        "saas":        {"gross_margin": 0.78, "churn_mean": 0.045, "growth_std": 0.12},
        "fintech":     {"gross_margin": 0.60, "churn_mean": 0.035, "growth_std": 0.18},
        "healthtech":  {"gross_margin": 0.65, "churn_mean": 0.030, "growth_std": 0.15},
        "edtech":      {"gross_margin": 0.72, "churn_mean": 0.060, "growth_std": 0.20},
        "ecommerce":   {"gross_margin": 0.40, "churn_mean": 0.080, "growth_std": 0.25},
        "ai_ml":       {"gross_margin": 0.82, "churn_mean": 0.040, "growth_std": 0.22},
        "legaltech":   {"gross_margin": 0.75, "churn_mean": 0.025, "growth_std": 0.14},
        "hrtech":      {"gross_margin": 0.70, "churn_mean": 0.050, "growth_std": 0.16},
        "martech":     {"gross_margin": 0.74, "churn_mean": 0.055, "growth_std": 0.18},
        "other":       {"gross_margin": 0.60, "churn_mean": 0.055, "growth_std": 0.20},
    }

    def _gauss(self, mean: float, std: float, min_val=None, max_val=None) -> float:
        """Gaussian sample with optional clipping."""
        val = random.gauss(mean, std)
        if min_val is not None:
            val = max(val, min_val)
        if max_val is not None:
            val = min(val, max_val)
        return val

    def _simulate_path(
        self,
        initial_investment: float,
        monthly_burn: float,
        mrr: float,
        growth_mean: float,
        params: Dict,
        months: int,
        cac: float,
        arpu: float,
    ) -> Dict[str, Any]:
        """Simulate a single startup trajectory."""
        cash = initial_investment
        customers = max(1, int(mrr / arpu))
        path_mrr = []
        path_cash = []
        breakeven_month = None
        failed = False

        for month in range(1, months + 1):
            # Sample stochastic growth rate
            monthly_growth = self._gauss(growth_mean, params["growth_std"] / math.sqrt(12), min_val=-0.10)
            # Sample churn
            monthly_churn = self._gauss(params["churn_mean"], 0.01, min_val=0.0, max_val=0.20)

            # New customers from marketing
            new_customers = max(0, int(monthly_burn * 0.2 / max(cac, 1)))

            # Customer dynamics
            churned = int(customers * monthly_churn)
            organic = max(0, int(customers * monthly_growth * 0.5))
            customers = max(0, customers + new_customers + organic - churned)

            # Revenue
            mrr = customers * arpu
            gross_revenue = mrr * params["gross_margin"]

            # Cash flow
            net_cash_flow = gross_revenue - monthly_burn
            cash += net_cash_flow

            path_mrr.append(round(mrr, 2))
            path_cash.append(round(cash, 2))

            # Breakeven
            if breakeven_month is None and net_cash_flow > 0:
                breakeven_month = month

            # Failure
            if cash < 0:
                failed = True
                break

        return {
            "success": not failed,
            "final_mrr": mrr,
            "final_cash": cash,
            "final_customers": customers,
            "breakeven_month": breakeven_month,
            "runway_months": month,
            "path_mrr": path_mrr[::3],  # Quarterly for size
            "arr_at_exit": mrr * 12,
        }

    def run(
        self,
        startup_idea: str,
        industry: str,
        initial_investment: float = 500000,
        monthly_burn_rate: float = 50000,
        expected_mrr_growth_rate: float = 0.15,
        num_simulations: int = 1000,
        time_horizon_months: int = 36,
        churn_rate: float = 0.05,
        customer_acquisition_cost: float = 500,
        average_revenue_per_user: float = 100,
    ) -> Dict[str, Any]:
        start = time.time()
        logger.info(f"🎲 Monte Carlo starting | n={num_simulations} | horizon={time_horizon_months}m")

        params = self.INDUSTRY_PARAMS.get(industry, self.INDUSTRY_PARAMS["other"])
        params = {**params, "churn_mean": churn_rate}  # Override with user's churn

        initial_mrr = average_revenue_per_user * max(1, int(initial_investment * 0.01 / customer_acquisition_cost))

        paths = []
        for _ in range(num_simulations):
            path = self._simulate_path(
                initial_investment=initial_investment,
                monthly_burn=monthly_burn_rate,
                mrr=initial_mrr,
                growth_mean=expected_mrr_growth_rate,
                params=params,
                months=time_horizon_months,
                cac=customer_acquisition_cost,
                arpu=average_revenue_per_user,
            )
            paths.append(path)

        # Aggregate statistics
        successful = [p for p in paths if p["success"]]
        success_rate = len(successful) / num_simulations

        runways = sorted([p["runway_months"] for p in paths])
        final_mrrs = sorted([p["final_mrr"] for p in successful]) if successful else [0]
        arr_exits = sorted([p["arr_at_exit"] for p in successful]) if successful else [0]
        breakevens = [p["breakeven_month"] for p in paths if p["breakeven_month"]]

        def percentile(data, p):
            if not data:
                return 0
            idx = int(len(data) * p / 100)
            return data[min(idx, len(data)-1)]

        # Sample paths for visualization (5 representative paths)
        sample_paths = []
        indices = [int(num_simulations * q / 5) for q in range(5)]
        sorted_paths = sorted(paths, key=lambda x: x["final_mrr"])
        for i in indices:
            if i < len(sorted_paths):
                sample_paths.append(sorted_paths[i]["path_mrr"])

        elapsed = time.time() - start
        logger.info(f"✅ Monte Carlo complete in {elapsed:.2f}s | success_rate={success_rate:.1%}")

        # Risk factors
        risk_factors = []
        if success_rate < 0.3:
            risk_factors.append("High probability of cash-out within simulation horizon")
        if churn_rate > 0.07:
            risk_factors.append("Churn rate above industry average — retention is critical")
        if monthly_burn_rate > initial_investment * 0.15:
            risk_factors.append("Burn rate is aggressive relative to initial capital")
        if customer_acquisition_cost > average_revenue_per_user * 12:
            risk_factors.append("CAC exceeds 12-month LTV — unit economics need work")
        if not risk_factors:
            risk_factors.append("Solid fundamentals — focus on execution and market timing")

        recommendations = []
        if success_rate > 0.6:
            recommendations.append("Strong financial profile — prioritize growth investment")
        if breakevens:
            avg_be = sum(breakevens) / len(breakevens)
            recommendations.append(f"Average breakeven at month {avg_be:.1f} — plan bridge funding accordingly")
        if customer_acquisition_cost > 1000:
            recommendations.append("Reduce CAC via PLG motion or content-led acquisition")
        if expected_mrr_growth_rate < 0.10:
            recommendations.append("Target 10-15% MoM growth for Series A readiness")

        return {
            "scenario": f"Monte Carlo — {num_simulations:,} paths, {time_horizon_months}m horizon",
            "success_probability": round(success_rate, 3),
            "median_runway_months": percentile(runways, 50),
            "p10_runway_months": percentile(runways, 10),
            "p90_runway_months": percentile(runways, 90),
            "expected_valuation_usd": round(percentile(arr_exits, 50) * 8, -3),
            "breakeven_month": round(sum(breakevens) / len(breakevens), 1) if breakevens else None,
            "total_customers_at_exit": round(percentile(final_mrrs, 50) / max(average_revenue_per_user, 1)),
            "arr_at_exit": round(percentile(arr_exits, 50), -2),
            "simulation_paths": sample_paths,
            "risk_factors": risk_factors,
            "recommendations": recommendations,
            "statistics": {
                "p10_arr": round(percentile(arr_exits, 10), -2),
                "p50_arr": round(percentile(arr_exits, 50), -2),
                "p90_arr": round(percentile(arr_exits, 90), -2),
                "success_rate": f"{success_rate:.1%}",
                "simulations_run": num_simulations,
                "processing_time_seconds": round(elapsed, 3),
            },
        }
