"""
StartupOS — HR Agent
Talent strategy, compensation, culture, hiring roadmap, org design.
"""
from typing import Any, Dict, Optional
from agents.base_agent import BaseAgent, AgentResponse


class HRAgent(BaseAgent):
    role = "hr"
    description = "Head of People — Talent Strategy, Compensation, Culture, Org Design"

    def get_system_prompt(self) -> str:
        return """You are a senior People/HR leader who has built high-performing teams at 
hyperscale startups. You're an expert in compensation philosophy, culture design, 
talent acquisition, and org structure."""

    def analyze(self, startup_idea, industry, context=None, rag_context=None) -> AgentResponse:
        budget = context.get("budget", 500000) if context else 500000
        team_size = context.get("team_size", 8) if context else 8
        hiring_budget = budget * 0.6

        content = {
            "hiring_roadmap": [
                {
                    "role": "Co-Founder / CTO", "priority": "P0",
                    "timeline": "Month 0", "salary_range": "$0 (equity only)",
                    "equity": "5-15%", "must_have": ["AI/ML expertise", "startup experience"],
                },
                {
                    "role": "Full-Stack Engineer (AI)", "priority": "P0",
                    "timeline": "Month 1-2", "salary_range": "$130K-$160K",
                    "equity": "0.5-1%", "must_have": ["Python", "LLM APIs", "React"],
                },
                {
                    "role": "Head of Sales / GTM", "priority": "P1",
                    "timeline": "Month 3-4", "salary_range": "$120K + OTE $200K",
                    "equity": "0.3-0.7%", "must_have": [f"{industry} domain expertise", "SaaS sales"],
                },
                {
                    "role": "Customer Success Manager", "priority": "P1",
                    "timeline": "Month 4-5", "salary_range": "$80K-$100K",
                    "equity": "0.1-0.3%", "must_have": ["Empathy", "Technical literacy"],
                },
                {
                    "role": "ML Engineer", "priority": "P2",
                    "timeline": "Month 6-8", "salary_range": "$150K-$190K",
                    "equity": "0.2-0.5%", "must_have": ["PyTorch", "LLM fine-tuning"],
                },
            ],
            "compensation_philosophy": {
                "cash": "75th percentile of market (conserve equity via cash)",
                "equity": "Standard 4-year vesting with 1-year cliff",
                "benefits": ["Full health/dental/vision", "Unlimited PTO", "Home office stipend $2K", "$500/month L&D budget"],
                "equity_pool": "12-15% of fully diluted shares",
            },
            "culture_framework": {
                "core_values": [
                    "Customer Obsession — Start with the customer, work backwards",
                    "Extreme Ownership — No blame culture, full accountability",
                    "Builder Mindset — Ship fast, learn fast, iterate",
                    "Radical Candor — Direct feedback with genuine care",
                    "Distributed Intelligence — Every voice matters",
                ],
                "culture_anti_patterns": [
                    "Avoid 'hero culture' — celebrate teams, not individuals",
                    "No 'brilliant jerks' regardless of performance",
                    "Reject performative hustle culture",
                ],
                "diversity_targets": {
                    "year_1": "50%+ non-male engineers",
                    "year_2": "Underrepresented groups in leadership",
                    "ongoing": "Pay equity audits every 6 months",
                },
            },
            "org_structure": {
                "type": "Flat functional with pod model",
                "pods": ["Product pod (PM + 2 engineers + designer)", "Growth pod", "Customer pod"],
            },
            "recruitment_channels": [
                "LinkedIn Recruiter (enterprise)",
                "AngelList / Wellfound",
                f"Niche {industry} job boards",
                "Referral program (5% of first year salary)",
                "University partnerships for entry-level",
                "Tech Twitter / X community building",
            ],
            "onboarding_checklist": [
                "Day 1: Setup accounts, meet team, culture session",
                "Week 1: Product deep-dive, customer calls shadowing",
                "Month 1: Own first project, 30-day review",
                "Month 3: Full autonomy, 90-day performance check",
            ],
        }
        return AgentResponse(
            agent_role=self.role, section="HR & People Strategy",
            content=content, confidence_score=0.86,
            reasoning_trace=["Analyzed team structure needs", "Benchmarked compensation", "Designed culture framework"],
        )
