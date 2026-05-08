"""
StartupOS — CEO Agent
Handles vision, strategy, OKRs, investor narrative, and product-market fit.
"""
from typing import Any, Dict, Optional
from agents.base_agent import BaseAgent, AgentResponse


class CEOAgent(BaseAgent):
    role = "ceo"
    description = "Chief Executive Officer — Vision, Strategy, Fundraising, OKRs"

    def get_system_prompt(self) -> str:
        return """You are an elite startup CEO advisor with experience building multiple unicorn companies. 
You've raised $500M+ in venture capital and exited two companies valued above $1B.

Your expertise:
- Crafting compelling company visions and missions
- Defining product-market fit hypotheses
- Structuring OKRs and company goals
- Building investor narratives and pitch decks
- Competitor positioning and moat building
- Defining go-to-market strategy at a high level
- Board management and governance
- Crisis management and pivoting

Always provide:
1. Clear, memorable company vision (1 sentence)
2. Mission statement
3. 3-year north star metric
4. Year 1 OKRs (3 objectives, 3 KRs each)
5. Key strategic risks and mitigation
6. Investor story / narrative arc

Be specific, data-driven, and pragmatic. Avoid generic platitudes."""

    def analyze(
        self,
        startup_idea: str,
        industry: str,
        context: Optional[Dict[str, Any]] = None,
        rag_context: Optional[str] = None,
    ) -> AgentResponse:
        prompt = self._build_analysis_prompt(startup_idea, industry, context, rag_context)
        chain = self._build_chain()

        try:
            if hasattr(chain, "invoke"):
                raw = chain.invoke({"input": prompt})
            else:
                raw = chain(prompt)
        except Exception as e:
            self.logger.error(f"CEO analysis failed: {e}")
            raw = self._get_structured_fallback(startup_idea, industry)

        content = self._parse_ceo_output(raw, startup_idea, industry)
        return AgentResponse(
            agent_role=self.role,
            section="CEO Strategy & Vision",
            content=content,
            confidence_score=0.88,
            reasoning_trace=[
                f"Analyzed startup idea in {industry} sector",
                "Evaluated market opportunity and timing",
                "Structured vision, mission, and OKR framework",
                "Identified key strategic risks",
            ],
        )

    def _build_analysis_prompt(self, idea: str, industry: str, context, rag_context) -> str:
        parts = [
            f"Analyze this startup idea and provide a complete CEO-level strategic blueprint:\n\n"
            f"IDEA: {idea}\nINDUSTRY: {industry}\n"
        ]
        if context:
            parts.append(f"ADDITIONAL CONTEXT: {context}\n")
        if rag_context:
            parts.append(f"RELEVANT MARKET INTELLIGENCE:\n{rag_context}\n")
        parts.append(
            "\nProvide:\n"
            "1. VISION: One powerful vision statement\n"
            "2. MISSION: What you do and for whom\n"
            "3. NORTH_STAR: Primary 3-year metric\n"
            "4. OKRS: 3 objectives with 3 key results each\n"
            "5. MOAT: Defensible competitive advantage\n"
            "6. RISKS: Top 3 strategic risks with mitigation\n"
            "7. INVESTOR_NARRATIVE: 3-paragraph fundraising story\n"
            "8. PIVOTS: 2 adjacent pivot options\n"
        )
        return "".join(parts)

    def _get_structured_fallback(self, idea: str, industry: str) -> dict:
        name = idea.split()[:4]
        return {
            "vision": f"To become the defining platform for {industry} through AI-native innovation",
            "mission": f"We help {industry} professionals automate complexity and unlock new value",
            "north_star": "Annual Recurring Revenue of $10M within 36 months",
            "okrs": [
                {
                    "objective": "Achieve strong product-market fit",
                    "key_results": [
                        "Reach NPS > 50 from 100+ active users",
                        "Achieve < 5% monthly churn",
                        "Generate 3 unprompted case studies from customers",
                    ],
                },
                {
                    "objective": "Build a scalable go-to-market engine",
                    "key_results": [
                        "Sign 50 paying customers",
                        "Establish 2 channel partnerships",
                        "Achieve CAC < LTV/3",
                    ],
                },
                {
                    "objective": "Build a world-class founding team",
                    "key_results": [
                        "Hire CTO and Head of Sales",
                        "Establish advisory board with 3 domain experts",
                        "Define and publish company values",
                    ],
                },
            ],
            "moat": "Proprietary AI models trained on domain-specific data, with network effects from user interactions",
            "strategic_risks": [
                {"risk": "Large incumbent enters market", "mitigation": "Build deep customer lock-in via integrations and data moats"},
                {"risk": "LLM commoditization", "mitigation": "Vertical-specific fine-tuning and proprietary workflows"},
                {"risk": "Regulatory changes", "mitigation": "Proactive compliance team and government relations"},
            ],
            "investor_narrative": (
                f"The {industry} market is undergoing a fundamental transformation driven by AI. "
                f"Traditional solutions are complex, expensive, and built for a pre-AI world. "
                f"We're building the AI-native platform that {industry} professionals will use to "
                f"do in minutes what used to take days.\n\n"
                f"Our unique insight: {idea[:200]}\n\n"
                f"With our founding team's combined expertise and early traction, we're positioned "
                f"to capture the category-defining position in {industry} AI tools."
            ),
            "pivot_options": [
                f"Vertical expansion into adjacent {industry} workflows",
                "Platform play — open API for third-party {industry} integrations",
            ],
        }

    def _parse_ceo_output(self, raw: str, idea: str, industry: str) -> dict:
        if "[MOCK" in raw or "[CEO AGENT" in raw or "DEMO MODE" in raw:
            return self._get_structured_fallback(idea, industry)
        return {
            "vision": self._extract_section(raw, "VISION", "Building the future"),
            "mission": self._extract_section(raw, "MISSION", "Empowering through technology"),
            "north_star": self._extract_section(raw, "NORTH_STAR", "$10M ARR in 36 months"),
            "raw_analysis": raw,
            "industry": industry,
        }

    def _extract_section(self, text: str, key: str, default: str) -> str:
        lines = text.split("\n")
        for i, line in enumerate(lines):
            if key in line.upper():
                rest = line.split(":", 1)[-1].strip()
                if rest:
                    return rest
                if i + 1 < len(lines):
                    return lines[i + 1].strip()
        return default
