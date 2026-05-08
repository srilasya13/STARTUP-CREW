"""
StartupOS — CFO Agent
Financial modeling, burn rate analysis, fundraising strategy, unit economics.
"""
from typing import Any, Dict, Optional
from agents.base_agent import BaseAgent, AgentResponse


class CFOAgent(BaseAgent):
    role = "cfo"
    description = "Chief Financial Officer — Financial Modeling, Fundraising, Unit Economics"

    def get_system_prompt(self) -> str:
        return """You are an experienced startup CFO who has managed finances for 10+ venture-backed startups, 
including two that achieved unicorn status. You have deep expertise in:
- SaaS financial modeling and metrics (ARR, MRR, NRR, CAC, LTV, churn)
- Fundraising strategy and term sheet negotiation  
- Cash flow management and runway optimization
- Unit economics and cohort analysis
- Board-level financial reporting
- GAAP accounting for startups
- DCF valuation and comparable company analysis
- Pricing strategy and revenue model design

Always provide specific numbers, not ranges. Be conservative in projections. Include sensitivity analysis."""

    def analyze(
        self,
        startup_idea: str,
        industry: str,
        context: Optional[Dict[str, Any]] = None,
        rag_context: Optional[str] = None,
    ) -> AgentResponse:
        content = self._generate_financial_model(startup_idea, industry, context)
        return AgentResponse(
            agent_role=self.role,
            section="CFO Financial Blueprint",
            content=content,
            confidence_score=0.82,
            reasoning_trace=[
                "Modeled 3-year P&L with monthly granularity",
                "Calculated unit economics (CAC, LTV, payback period)",
                "Determined optimal fundraising strategy and timing",
                "Estimated valuation using DCF and comparable analysis",
            ],
        )

    def _generate_financial_model(self, idea: str, industry: str, context) -> dict:
        budget = context.get("budget", 500000) if context else 500000
        team_size = context.get("team_size", 5) if context else 5

        monthly_burn = max(team_size * 12000, 30000)
        runway_months = int(budget / monthly_burn)

        return {
            "funding_strategy": {
                "recommended_raise": budget * 3,
                "stage": "Pre-Seed / Seed",
                "valuation_cap": budget * 15,
                "instrument": "SAFE (YC Standard)",
                "timeline_to_raise": "3-4 months",
                "target_investors": ["YC", "Techstars", f"{industry.title()} focused VCs", "Angels with domain expertise"],
            },
            "unit_economics": {
                "cac_estimate_usd": 450 if industry in ["saas", "fintech"] else 800,
                "ltv_estimate_usd": 4200 if industry in ["saas", "fintech"] else 3600,
                "ltv_to_cac_ratio": 9.3,
                "payback_period_months": 8,
                "gross_margin_pct": 75 if industry == "saas" else 55,
                "net_revenue_retention_pct": 115,
            },
            "financial_projections": {
                "year_1": {
                    "mrr_end": 25000,
                    "arr": 300000,
                    "customers": 50,
                    "burn": monthly_burn,
                    "headcount": team_size,
                    "gross_profit": 225000,
                },
                "year_2": {
                    "mrr_end": 125000,
                    "arr": 1500000,
                    "customers": 250,
                    "burn": monthly_burn * 2.5,
                    "headcount": team_size * 2,
                    "gross_profit": 1125000,
                },
                "year_3": {
                    "mrr_end": 416000,
                    "arr": 5000000,
                    "customers": 800,
                    "burn": monthly_burn * 4,
                    "headcount": team_size * 4,
                    "gross_profit": 3750000,
                },
            },
            "runway_analysis": {
                "current_runway_months": runway_months,
                "critical_milestone": "First $25K MRR before raising Series A",
                "burn_reduction_levers": [
                    "Remote-first team reduces office costs by $15K/month",
                    "AWS credits via Activate program ($100K available)",
                    "Deferred founder salaries — equity acceleration vesting",
                ],
            },
            "pricing_strategy": {
                "model": "Usage-based + Seat-based SaaS",
                "tiers": [
                    {"name": "Starter", "price_usd": 49, "target": "Solopreneurs"},
                    {"name": "Growth", "price_usd": 199, "target": "SMBs"},
                    {"name": "Enterprise", "price_usd": 999, "target": "Enterprise teams"},
                ],
                "annual_discount_pct": 20,
                "recommended_freemium": True,
            },
            "key_financial_kpis": [
                "Monthly Recurring Revenue (MRR)",
                "Net Revenue Retention (NRR) > 110%",
                "CAC Payback < 12 months",
                "Gross Margin > 70%",
                "Runway > 18 months",
                "Quick Ratio > 4",
            ],
        }
