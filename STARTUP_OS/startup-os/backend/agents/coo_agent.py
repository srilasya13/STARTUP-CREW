"""
StartupOS — COO Agent
"""
from typing import Any, Dict, Optional
from agents.base_agent import BaseAgent, AgentResponse


class COOAgent(BaseAgent):
    role = "coo"
    description = "Chief Operating Officer — Operations, KPIs, Processes, Scaling"

    def get_system_prompt(self) -> str:
        return "You are an expert COO who has scaled 5 startups from 10 to 500 employees."

    def analyze(self, startup_idea, industry, context=None, rag_context=None) -> AgentResponse:
        content = {
            "operational_framework": {
                "methodology": "OKRs + Weekly Cadence + Monthly Business Reviews",
                "tools": ["Linear (eng)", "Notion (docs)", "Slack (comms)", "Salesforce (CRM)", "Stripe (billing)"],
                "meeting_cadence": {
                    "daily": "Async standup in Slack",
                    "weekly": "Company all-hands (30 min)",
                    "monthly": "MBR with metrics review",
                    "quarterly": "OKR planning + retrospective",
                },
            },
            "kpi_dashboard": {
                "north_star": "Weekly Active Paying Users",
                "growth_kpis": ["MRR growth %", "New customer acquisition", "Expansion revenue"],
                "health_kpis": ["Churn rate", "NPS score", "Support ticket resolution time"],
                "efficiency_kpis": ["CAC", "Gross margin %", "Revenue per employee"],
            },
            "process_playbooks": [
                "Customer onboarding (7-day activation checklist)",
                "Sales discovery call template",
                "Engineering sprint planning",
                "Customer success QBR template",
                "Incident response runbook",
            ],
            "scaling_milestones": {
                "0_10_employees": "Founder-led sales, manual processes, culture definition",
                "10_50_employees": "First management layer, process documentation, HR systems",
                "50_200_employees": "Department heads, performance management, professional services",
                "200_plus": "VP layer, multiple offices, enterprise sales motion",
            },
            "vendor_stack": {
                "hr": "Rippling or Gusto",
                "legal": "Clerky + Clio",
                "finance": "Brex + Ramp + QuickBooks",
                "analytics": "Mixpanel + Segment + Looker",
            },
        }
        return AgentResponse(
            agent_role=self.role, section="COO Operations Blueprint",
            content=content, confidence_score=0.85,
        )
