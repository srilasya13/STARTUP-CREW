"""
StartupOS — Monte Carlo Simulation Engine
Probabilistic startup forecasting with 1000+ simulation paths.
"""
import time
import math
import random
from typing import Any, Dict, List, Optional

from utils.logger import get_logger

logger = get_logger(__name__)


class MonteCarloSimulator:
    """
    Runs Monte Carlo simulations for startup financial forecasting.
    Uses numpy when available, falls back to pure Python.
    """

    def __init__(self):
        self._np = self._load_numpy()

    def _load_numpy(self):
        try:
            import numpy as np
            return np
        except ImportError:
            logger.warning("NumPy not available, using pure Python simulation")
            return None

    def simulate(
        self,
        startup_idea: str,
        industry: str,
        initial_investment: float,
        monthly_burn_rate: float,
        expected_mrr_growth_rate: float,
        num_simulations: int = 1000,
        time_horizon_months: int = 36,
        churn_rate: float = 0.05,
        cac: float = 500.0,
        arpu: float = 100.0,
    ) -> Dict[str, Any]:
        """Run full Monte Carlo simulation."""
        start = time.time()
        logger.info(f"Running {num_simulations} simulations over {time_horizon_months} months...")

        # Industry-specific parameters
        industry_params = self._get_industry_params(industry)

        if self._np is not None:
            results = self._simulate_numpy(
                initial_investment, monthly_burn_rate, expected_mrr_growth_rate,
                num_simulations, time_horizon_months, churn_rate, cac, arpu,
                industry_params,
            )
        else:
            results = self._simulate_python(
                initial_investment, monthly_burn_rate, expected_mrr_growth_rate,
                num_simulations, time_horizon_months, churn_rate, cac, arpu,
                industry_params,
            )

        analysis = self._analyze_results(results, time_horizon_months, initial_investment)
        analysis["processing_time_ms"] = round((time.time() - start) * 1000, 2)
        analysis["simulation_count"] = num_simulations
        analysis["risk_factors"] = self._identify_risk_factors(industry, monthly_burn_rate, churn_rate, cac, arpu)
        analysis["recommendations"] = self._generate_recommendations(analysis, industry)

        logger.info(f"Simulation complete: {analysis['success_probability']:.1%} success probability")
        return analysis

    def _get_industry_params(self, industry: str) -> Dict[str, float]:
        params = {
            "saas":        {"growth_volatility": 0.3, "churn_volatility": 0.5, "market_shock_prob": 0.05},
            "fintech":     {"growth_volatility": 0.4, "churn_volatility": 0.4, "market_shock_prob": 0.08},
            "healthtech":  {"growth_volatility": 0.25, "churn_volatility": 0.3, "market_shock_prob": 0.06},
            "ecommerce":   {"growth_volatility": 0.5, "churn_volatility": 0.6, "market_shock_prob": 0.10},
            "ai_ml":       {"growth_volatility": 0.45, "churn_volatility": 0.45, "market_shock_prob": 0.07},
            "edtech":      {"growth_volatility": 0.35, "churn_volatility": 0.55, "market_shock_prob": 0.05},
            "legaltech":   {"growth_volatility": 0.25, "churn_volatility": 0.3, "market_shock_prob": 0.04},
        }
        return params.get(industry, {"growth_volatility": 0.35, "churn_volatility": 0.45, "market_shock_prob": 0.06})

    def _simulate_numpy(
        self, initial_investment, monthly_burn, growth_rate, n_sims,
        horizon, churn_rate, cac, arpu, params
    ) -> List[Dict[str, Any]]:
        np = self._np
        results = []

        gv = params["growth_volatility"]
        cv = params["churn_volatility"]
        shock_prob = params["market_shock_prob"]

        for _ in range(n_sims):
            cash = initial_investment
            mrr = 0.0
            customers = 0
            runway = 0
            broke = False

            path_mrr = []
            path_cash = []

            for month in range(horizon):
                # Stochastic growth
                monthly_growth = np.random.normal(growth_rate, gv * growth_rate)
                monthly_growth = max(-0.3, min(1.5, monthly_growth))

                # Market shock event
                if np.random.random() < shock_prob:
                    monthly_growth *= np.random.uniform(-0.5, 0.3)

                # New customers via acquisition
                marketing_spend = monthly_burn * 0.25
                new_customers = int(marketing_spend / cac * np.random.normal(1, 0.3))
                new_customers = max(0, new_customers)

                # Churn
                actual_churn = np.random.normal(churn_rate, cv * churn_rate)
                actual_churn = max(0, min(0.5, actual_churn))
                churned = int(customers * actual_churn)

                customers = max(0, customers + new_customers - churned)
                mrr = customers * arpu * (1 + monthly_growth if mrr > 0 else 1)
                mrr = max(0, mrr)

                cash += mrr - monthly_burn
                path_mrr.append(round(mrr, 2))
                path_cash.append(round(cash, 2))

                if cash <= 0 and not broke:
                    runway = month + 1
                    broke = True
                    break

            if not broke:
                runway = horizon

            results.append({
                "runway_months": runway,
                "final_mrr": mrr,
                "final_customers": customers,
                "final_cash": cash,
                "survived": not broke,
                "path_mrr": path_mrr[::3],  # sample every 3 months for bandwidth
                "path_cash": path_cash[::3],
            })

        return results

    def _simulate_python(
        self, initial_investment, monthly_burn, growth_rate, n_sims,
        horizon, churn_rate, cac, arpu, params
    ) -> List[Dict[str, Any]]:
        """Pure Python fallback simulation."""
        import random
        results = []
        gv = params["growth_volatility"]

        def norm(mu, sigma):
            u1 = random.random()
            u2 = random.random()
            z = math.sqrt(-2 * math.log(max(u1, 1e-10))) * math.cos(2 * math.pi * u2)
            return mu + sigma * z

        for _ in range(n_sims):
            cash = initial_investment
            mrr = 0.0
            customers = 0
            runway = 0
            broke = False

            for month in range(horizon):
                monthly_growth = max(-0.3, min(1.5, norm(growth_rate, gv * growth_rate)))
                new_customers = max(0, int(norm(monthly_burn * 0.25 / cac, 1)))
                actual_churn = max(0, min(0.5, norm(churn_rate, 0.02)))
                churned = int(customers * actual_churn)
                customers = max(0, customers + new_customers - churned)
                mrr = max(0, customers * arpu)
                cash += mrr - monthly_burn

                if cash <= 0 and not broke:
                    runway = month + 1
                    broke = True
                    break

            if not broke:
                runway = horizon

            results.append({
                "runway_months": runway,
                "final_mrr": mrr,
                "final_customers": customers,
                "final_cash": cash,
                "survived": not broke,
                "path_mrr": [],
                "path_cash": [],
            })

        return results

    def _analyze_results(
        self, results: List[Dict], horizon: int, initial_investment: float
    ) -> Dict[str, Any]:
        runways = sorted(r["runway_months"] for r in results)
        final_mrrs = sorted(r["final_mrr"] for r in results)
        survived = [r for r in results if r["survived"]]
        n = len(results)

        def percentile(lst, p):
            idx = int(len(lst) * p / 100)
            return lst[min(idx, len(lst) - 1)]

        success_prob = len(survived) / n
        median_runway = percentile(runways, 50)
        p10_runway = percentile(runways, 10)
        p90_runway = percentile(runways, 90)
        median_mrr = percentile(final_mrrs, 50)
        p90_mrr = percentile(final_mrrs, 90)

        # Sample paths for visualization (10 paths)
        sample_paths = []
        step = max(1, n // 10)
        for r in results[::step][:10]:
            if r["path_mrr"]:
                sample_paths.append({"mrr": r["path_mrr"], "cash": r["path_cash"]})

        # Breakeven estimate
        avg_monthly_gain = median_mrr / max(horizon, 1)
        breakeven = None
        if avg_monthly_gain > 0:
            months_to_be = initial_investment / max(avg_monthly_gain, 1)
            breakeven = round(months_to_be, 1) if months_to_be < horizon else None

        return {
            "scenario": "Monte Carlo Simulation",
            "success_probability": round(success_prob, 3),
            "median_runway_months": round(median_runway, 1),
            "p10_runway_months": round(p10_runway, 1),
            "p90_runway_months": round(p90_runway, 1),
            "expected_valuation_usd": round(median_mrr * 12 * 8, -3),  # 8x ARR
            "p90_valuation_usd": round(p90_mrr * 12 * 8, -3),
            "breakeven_month": breakeven,
            "median_mrr_at_exit": round(median_mrr, 2),
            "p90_mrr_at_exit": round(p90_mrr, 2),
            "total_customers_median": round(
                sum(r["final_customers"] for r in results) / n, 0
            ),
            "arr_at_exit": round(median_mrr * 12, 2),
            "simulation_paths": sample_paths,
        }

    def _identify_risk_factors(
        self, industry: str, burn: float, churn: float, cac: float, arpu: float
    ) -> List[str]:
        risks = []
        ltv = arpu / max(churn, 0.01)
        if ltv < cac * 3:
            risks.append(f"⚠️ LTV:CAC ratio is {ltv/cac:.1f}x — needs to be >3x for sustainable growth")
        if burn > 100000:
            risks.append("⚠️ High monthly burn — consider lean operations until PMF")
        if churn > 0.08:
            risks.append(f"⚠️ Monthly churn {churn*100:.1f}% is above industry average — focus on retention")
        if cac > arpu * 12:
            risks.append("⚠️ CAC exceeds 12 months of ARPU — acquisition costs unsustainable")

        industry_risks = {
            "fintech": "Regulatory risk: license requirements can delay launch by 6-18 months",
            "healthtech": "Sales cycle risk: hospital procurement typically 12-18 months",
            "ecommerce": "Logistics and inventory risk: working capital intensive model",
            "ai_ml": "Model cost risk: LLM API costs can erode margins at scale",
        }
        if industry in industry_risks:
            risks.append(industry_risks[industry])

        if not risks:
            risks.append("Unit economics appear healthy — focus on execution")
        return risks

    def _generate_recommendations(self, analysis: Dict, industry: str) -> List[str]:
        recs = []
        sp = analysis["success_probability"]

        if sp < 0.4:
            recs.append("🚨 High failure risk — strongly consider reducing burn rate by 30-40% immediately")
            recs.append("🚨 Extend runway by raising a bridge round or converting some costs to equity")
        elif sp < 0.6:
            recs.append("⚠️ Moderate risk — focus relentlessly on reaching $25K MRR as first milestone")
            recs.append("Consider extending runway by closing 2-3 enterprise deals at higher ACV")
        else:
            recs.append("✅ Strong fundamentals — maintain growth discipline and avoid premature scaling")

        if analysis["median_runway_months"] < 12:
            recs.append("🔴 Median runway under 12 months — begin fundraising immediately")
        elif analysis["median_runway_months"] < 18:
            recs.append("🟡 Start Series A prep at 18 months runway mark — don't wait until desperate")
        else:
            recs.append("🟢 Solid runway — focus on metric quality over quantity for fundraising")

        recs.append(f"Target ${'10K' if analysis['arr_at_exit'] < 500000 else '100K+'} MRR as Series A precondition")
        return recs
