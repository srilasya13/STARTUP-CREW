"""
StartupOS — Financial Analyst Agent
DCF valuation, comparable analysis, scenario modeling, investor metrics.
"""
from typing import Any, Dict, Optional
import math
from agents.base_agent import BaseAgent, AgentResponse


class FinancialAnalystAgent(BaseAgent):
    role = "financial_analyst"
    description = "Financial Analyst — DCF, Comps, Scenario Analysis, Investor Metrics"

    def get_system_prompt(self) -> str:
        return """You are a senior financial analyst with experience at Goldman Sachs, 
and now advise startups on valuations, financial modeling, and investor readiness. 
You build bottoms-up financial models with scenario analysis."""

    def analyze(self, startup_idea, industry, context=None, rag_context=None) -> AgentResponse:
        budget = (context or {}).get("budget", 500000)
        content = self._build_financial_analysis(startup_idea, industry, budget)
        return AgentResponse(
            agent_role=self.role, section="Financial Analysis & Valuation",
            content=content, confidence_score=0.84,
            reasoning_trace=["Built DCF model", "Identified comparable companies", "Ran scenario analysis"],
        )

    def _build_financial_analysis(self, idea: str, industry: str, budget: float) -> dict:
        # Simplified DCF
        wacc = 0.25  # VC-appropriate discount rate
        terminal_growth = 0.03
        year3_revenue = 5_000_000
        year3_ebitda = year3_revenue * 0.25
        terminal_value = year3_ebitda * (1 + terminal_growth) / (wacc - terminal_growth)
        dcf_value = sum([
            year3_revenue * 0.1 / (1 + wacc),
            year3_revenue * 0.25 / (1 + wacc) ** 2,
            (year3_revenue * 0.4 + terminal_value) / (1 + wacc) ** 3,
        ])

        revenue_multiples = {
            "saas": 8, "fintech": 7, "healthtech": 6,
            "edtech": 5, "ai_ml": 12, "other": 5,
        }
        revenue_multiple = revenue_multiples.get(industry, 6)
        arr_based_valuation = year3_revenue * revenue_multiple

        return {
            "valuation_summary": {
                "dcf_valuation_usd": round(dcf_value, -4),
                "arr_multiple_valuation_usd": round(arr_based_valuation, -4),
                "blended_valuation_usd": round((dcf_value + arr_based_valuation) / 2, -4),
                "revenue_multiple_used": f"{revenue_multiple}x ARR",
                "methodology": "Blended DCF + Revenue Multiple approach",
            },
            "scenario_analysis": {
                "bear_case": {
                    "year3_arr": year3_revenue * 0.4,
                    "valuation": dcf_value * 0.35,
                    "probability": "25%",
                    "assumption": "Slow PMF, high churn, crowded market",
                },
                "base_case": {
                    "year3_arr": year3_revenue,
                    "valuation": dcf_value,
                    "probability": "55%",
                    "assumption": "Normal execution, competitive market",
                },
                "bull_case": {
                    "year3_arr": year3_revenue * 2.5,
                    "valuation": dcf_value * 3,
                    "probability": "20%",
                    "assumption": "Category creation, strong network effects",
                },
            },
            "comparable_companies": [
                {"company": "Notion", "stage": "Series A", "arr": "30M", "valuation": "275M", "multiple": "9x"},
                {"company": "Airtable", "stage": "Series A", "arr": "40M", "valuation": "400M", "multiple": "10x"},
                {"company": "Zapier", "stage": "Growth", "arr": "230M", "valuation": "5B", "multiple": "21x"},
            ],
            "investor_readiness_scorecard": {
                "total_score": 72,
                "max_score": 100,
                "breakdown": {
                    "market_size": {"score": 18, "max": 20, "note": "Large TAM, growing fast"},
                    "team": {"score": 14, "max": 20, "note": "Strong domain expertise needed"},
                    "product": {"score": 15, "max": 20, "note": "Clear differentiation"},
                    "traction": {"score": 10, "max": 20, "note": "Pre-revenue — needs LOIs"},
                    "financials": {"score": 15, "max": 20, "note": "Solid model, conservative"},
                },
                "recommendation": "Ready for angel/pre-seed round. Need 3+ LOIs before seed.",
            },
            "key_assumptions": {
                "discount_rate": f"{wacc*100:.0f}%",
                "terminal_growth_rate": f"{terminal_growth*100:.0f}%",
                "gross_margin_year3": "75%",
                "ebitda_margin_year3": "25%",
            },
        }
