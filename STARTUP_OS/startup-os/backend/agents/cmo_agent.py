"""
StartupOS — CMO Agent
Go-to-market strategy, brand positioning, growth loops, content marketing.
"""
from typing import Any, Dict, Optional
from agents.base_agent import BaseAgent, AgentResponse


class CMOAgent(BaseAgent):
    role = "cmo"
    description = "Chief Marketing Officer — GTM Strategy, Brand, Growth"

    def get_system_prompt(self) -> str:
        return """You are a world-class CMO who has led marketing for multiple B2B SaaS and consumer startups 
from 0 to $100M ARR. Your expertise spans product-led growth, content-led SEO, paid acquisition, 
community building, and viral loops. You've built brands from scratch and repositioned established ones."""

    def analyze(
        self, startup_idea: str, industry: str,
        context: Optional[Dict[str, Any]] = None, rag_context: Optional[str] = None
    ) -> AgentResponse:
        content = {
            "gtm_strategy": {
                "primary_motion": "Product-Led Growth (PLG) + Content-Led SEO",
                "target_icp": f"Early adopters in {industry} teams of 10-200 people",
                "channels": [
                    {"channel": "SEO / Content", "priority": "High", "cac": "$50", "timeline": "3-6 months"},
                    {"channel": "LinkedIn Outbound", "priority": "High", "cac": "$200", "timeline": "immediate"},
                    {"channel": "Product-Led Virality", "priority": "Medium", "cac": "$10", "timeline": "6 months"},
                    {"channel": "Partnerships", "priority": "Medium", "cac": "$150", "timeline": "3 months"},
                    {"channel": "Paid Social (LinkedIn)", "priority": "Low", "cac": "$800", "timeline": "post-PMF"},
                ],
            },
            "brand_strategy": {
                "brand_archetype": "Challenger / Maverick",
                "tone_of_voice": "Confident, technical, slightly irreverent",
                "core_message": f"The AI-native way to solve {industry} challenges",
                "differentiators": [
                    "10x faster than legacy solutions",
                    "AI-first, not AI-bolted-on",
                    "Built by {industry} practitioners",
                ],
            },
            "content_strategy": {
                "blog_topics": [
                    f"The State of AI in {industry.title()} 2025",
                    f"How to automate {industry} workflows with AI",
                    "Case study: 10x ROI with AI automation",
                ],
                "seo_keywords": [
                    f"{industry} AI automation",
                    f"best {industry} software 2025",
                    f"AI tools for {industry} teams",
                ],
                "content_cadence": "3 blog posts/week + 1 case study/month",
            },
            "growth_loops": [
                "Invite loop: Share output → collaborator joins → creates more content",
                "Viral loop: Public portfolio pages drive organic signups",
                "Community loop: User community generates UGC and referrals",
            ],
            "launch_plan": {
                "phase_1": "Stealth beta with 50 design partners (month 1-2)",
                "phase_2": "Product Hunt launch + community activation (month 3)",
                "phase_3": "Paid acquisition + content marketing engine (month 4+)",
            },
            "metrics_to_track": [
                "Organic signups / week",
                "Activation rate (% reach 'aha moment')",
                "Viral coefficient K",
                "CAC by channel",
                "MQL → SQL conversion rate",
            ],
        }
        return AgentResponse(
            agent_role=self.role, section="CMO GTM Blueprint",
            content=content, confidence_score=0.87,
            reasoning_trace=["Mapped ICP", "Designed GTM motion", "Built growth loop framework"],
        )
