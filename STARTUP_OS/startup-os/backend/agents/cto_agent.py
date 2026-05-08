"""
StartupOS — CTO Agent
"""
from typing import Any, Dict, Optional
from agents.base_agent import BaseAgent, AgentResponse


class CTOAgent(BaseAgent):
    role = "cto"
    description = "Chief Technology Officer — Architecture, Tech Stack, Engineering Roadmap"

    def get_system_prompt(self) -> str:
        return """You are a senior CTO who has built enterprise-grade AI/ML platforms, 
led teams of 50+ engineers, and scaled systems to millions of users. 
You make pragmatic technology decisions with a bias for proven tools over hype."""

    def analyze(
        self, startup_idea: str, industry: str,
        context=None, rag_context=None
    ) -> AgentResponse:
        content = {
            "recommended_stack": {
                "backend": "Python (FastAPI) + Node.js microservices",
                "frontend": "Next.js 14 (App Router) + TailwindCSS + shadcn/ui",
                "ai_ml": "LangChain + LlamaIndex + OpenAI API + FAISS",
                "database": "PostgreSQL (primary) + Redis (cache) + Pinecone (vectors)",
                "infrastructure": "AWS (ECS Fargate + RDS + S3 + CloudFront)",
                "ci_cd": "GitHub Actions → ECR → ECS Blue/Green",
                "monitoring": "Datadog APM + Sentry + PagerDuty",
                "auth": "Auth0 or Clerk.dev",
            },
            "architecture": {
                "pattern": "Microservices with Event-Driven Architecture",
                "api_gateway": "AWS API Gateway + Kong",
                "message_queue": "AWS SQS + EventBridge",
                "caching": "Redis Cluster with TTL policies",
                "cdn": "CloudFront for static assets",
                "security": "WAF + VPC + IAM least-privilege",
            },
            "ai_architecture": {
                "rag_pipeline": "LlamaIndex → FAISS → OpenAI Embeddings",
                "agent_orchestration": "LangGraph multi-agent DAG",
                "model_serving": "AWS Bedrock or SageMaker endpoints",
                "fine_tuning": "LoRA fine-tuning for domain-specific models",
                "evaluation": "RAGAS for RAG, custom evals for agents",
            },
            "roadmap": {
                "month_1_2": ["Core API skeleton", "Auth + multi-tenancy", "Basic AI pipeline", "PostgreSQL schema"],
                "month_3_4": ["RAG implementation", "LangGraph agents", "Admin dashboard", "API rate limiting"],
                "month_5_6": ["Fine-tuning pipeline", "Advanced analytics", "Webhook system", "Mobile-responsive UI"],
                "month_7_12": ["Enterprise SSO", "SOC2 Type II audit", "ML model versioning", "Self-hosting option"],
            },
            "team_requirements": {
                "founding_team": ["1 Full-stack Engineer (AI focus)", "1 Backend Engineer"],
                "series_a_additions": ["2 Backend Engineers", "1 ML Engineer", "1 DevOps / Platform"],
            },
            "technical_debt_risks": [
                "Avoid premature microservices — start monolith, extract services",
                "LLM vendor lock-in — use abstraction layer (LangChain)",
                "GDPR/SOC2 compliance — build in from day 1",
            ],
        }
        return AgentResponse(
            agent_role=self.role, section="CTO Technical Blueprint",
            content=content, confidence_score=0.90,
            reasoning_trace=["Evaluated stack options", "Designed scalable architecture", "Built engineering roadmap"],
        )
