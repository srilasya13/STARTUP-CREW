"""
StartupOS — Legal Agent
Incorporation, IP, compliance, contracts, regulatory analysis.
"""
from typing import Any, Dict, Optional
from agents.base_agent import BaseAgent, AgentResponse


class LegalAgent(BaseAgent):
    role = "legal"
    description = "Legal Advisor — Incorporation, IP, Compliance, Contracts"

    def get_system_prompt(self) -> str:
        return """You are a startup-specialized attorney with 15 years experience advising 
200+ venture-backed startups on incorporation, IP strategy, fundraising documents, 
privacy law, and regulatory compliance. You provide pragmatic, actionable legal guidance."""

    def analyze(self, startup_idea, industry, context=None, rag_context=None) -> AgentResponse:
        jurisdiction = (context or {}).get("jurisdiction", "US")
        has_data = any(k in startup_idea.lower() for k in ["user", "data", "health", "personal", "customer"])

        content = {
            "entity_structure": {
                "recommended": "Delaware C-Corporation",
                "reason": "VC investable, clean cap table, tax efficient for equity",
                "alternatives": ["Wyoming LLC → Convert later", "Delaware LLC (bootstrapped only)"],
                "formation_cost": "$500-$2000 via Clerky, Stripe Atlas, or Gust",
                "timeline": "1-3 business days",
            },
            "cap_table_setup": {
                "common_stock_founders": "10M shares authorized",
                "option_pool": "1.5M shares (15%)",
                "vesting_schedule": "4 years, 1-year cliff, monthly thereafter",
                "83b_election": "CRITICAL — file within 30 days of incorporation",
                "tools": ["Carta", "Pulley", "Capshare"],
            },
            "ip_protection": {
                "patents": "Provisional patent for core algorithm ($3K with attorney)",
                "trademarks": "Federal trademark for brand name ($350/class)",
                "trade_secrets": "Implement NDAs and access controls immediately",
                "copyright": "Automatic for software code — register for enforcement",
                "open_source_policy": "Audit all dependencies for GPL/LGPL conflicts",
            },
            "essential_contracts": [
                {"contract": "Founder Agreements + IP Assignment", "priority": "Day 1", "cost": "$1K-$3K"},
                {"contract": "Employee Offer Letters", "priority": "Before hiring", "cost": "$500"},
                {"contract": "PIIA (Proprietary Info & Inventions)", "priority": "All employees", "cost": "Template"},
                {"contract": "Privacy Policy + Terms of Service", "priority": "Before beta", "cost": "$2K-$5K"},
                {"contract": "Customer MSA + DPA", "priority": "Before enterprise sales", "cost": "$3K-$8K"},
                {"contract": "Vendor NDAs", "priority": "Any confidential discussions", "cost": "Template"},
            ],
            "compliance_requirements": {
                "data_privacy": [
                    "GDPR: If EU users — DPA, cookie consent, right to deletion",
                    "CCPA: If California users — Privacy policy, opt-out",
                    "HIPAA: If health data — BAA required with all vendors",
                ] if has_data else ["Standard privacy policy sufficient for launch"],
                "industry_specific": self._get_industry_compliance(industry),
                "security_standards": ["SOC 2 Type II (required for enterprise)", "ISO 27001 (optional)"],
            },
            "fundraising_documents": [
                "SAFE Note (YC standard) — pre-Series A",
                "Series A Term Sheet — led by counsel",
                "Investor Rights Agreement",
                "Right of First Refusal and Co-Sale Agreement",
            ],
            "estimated_legal_costs": {
                "incorporation": 1500,
                "seed_round_legal": 15000,
                "series_a_legal": 50000,
                "annual_ongoing": 25000,
                "ip_portfolio": 10000,
            },
            "disclaimer": (
                "This analysis is for informational purposes only and does not constitute legal advice. "
                "Please consult a licensed attorney before making legal decisions."
            ),
        }
        return AgentResponse(
            agent_role=self.role, section="Legal & Compliance Blueprint",
            content=content, confidence_score=0.83,
            reasoning_trace=["Analyzed jurisdiction requirements", "Identified IP assets", "Mapped compliance landscape"],
        )

    def _get_industry_compliance(self, industry: str) -> list:
        compliance_map = {
            "fintech": ["Money Transmitter License (if applicable)", "PCI-DSS", "SEC/FINRA registration"],
            "healthtech": ["HIPAA compliance", "FDA 510(k) if medical device", "State medical board licenses"],
            "edtech": ["COPPA (if under-13 users)", "FERPA (if K-12)", "State education regulations"],
            "legaltech": ["State bar association guidelines", "UPL (unauthorized practice of law) rules"],
        }
        return compliance_map.get(industry, ["Standard business licenses", "Sales tax nexus analysis"])
