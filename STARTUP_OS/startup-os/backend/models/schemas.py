"""
StartupOS — Pydantic Models & Schemas
"""
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, EmailStr


# ── Enums ──────────────────────────────────────────────────────────────────

class Industry(str, Enum):
    FINTECH = "fintech"
    HEALTHTECH = "healthtech"
    EDTECH = "edtech"
    SAAS = "saas"
    ECOMMERCE = "ecommerce"
    AI_ML = "ai_ml"
    CLEANTECH = "cleantech"
    PROPTECH = "proptech"
    LEGALTECH = "legaltech"
    HRTECH = "hrtech"
    MARTECH = "martech"
    LOGISTICS = "logistics"
    GAMING = "gaming"
    OTHER = "other"


class BusinessStage(str, Enum):
    IDEA = "idea"
    MVP = "mvp"
    SEED = "seed"
    SERIES_A = "series_a"
    SERIES_B = "series_b"
    GROWTH = "growth"
    SCALE = "scale"


class AgentRole(str, Enum):
    CEO = "ceo"
    CFO = "cfo"
    CMO = "cmo"
    CTO = "cto"
    COO = "coo"
    LEGAL = "legal"
    HR = "hr"
    FINANCIAL_ANALYST = "financial_analyst"


class SubscriptionTier(str, Enum):
    STARTER = "starter"
    GROWTH = "growth"
    ENTERPRISE = "enterprise"


# ── Auth ──────────────────────────────────────────────────────────────────

class UserCreate(BaseModel):
    email: EmailStr
    password: str = Field(..., min_length=8)
    full_name: str
    company_name: Optional[str] = None


class UserLogin(BaseModel):
    email: EmailStr
    password: str


class TokenResponse(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"
    expires_in: int


class UserProfile(BaseModel):
    id: str
    email: str
    full_name: str
    company_name: Optional[str]
    subscription_tier: SubscriptionTier
    blueprints_used: int
    created_at: datetime


# ── Blueprint ─────────────────────────────────────────────────────────────

class BlueprintRequest(BaseModel):
    idea: str = Field(..., min_length=10, max_length=2000, description="Your startup idea or concept")
    industry: Industry = Field(..., description="Primary industry vertical")
    stage: BusinessStage = Field(default=BusinessStage.IDEA)
    target_market: Optional[str] = Field(default=None, description="Target customer segment")
    budget: Optional[float] = Field(default=None, description="Initial budget in USD")
    team_size: Optional[int] = Field(default=None, description="Intended team size")
    agents: Optional[List[AgentRole]] = Field(
        default=None, description="Specific agents to engage (default: all)"
    )
    use_reasoning_model: bool = Field(default=False, description="Use O1/deep reasoning model")
    include_rl_optimization: bool = Field(default=True, description="Run RL strategy optimizer")

    class Config:
        json_schema_extra = {
            "example": {
                "idea": "AI-powered legal document automation for SMBs that reduces contract review time by 90%",
                "industry": "legaltech",
                "stage": "idea",
                "target_market": "Small to medium law firms and corporate legal teams",
                "budget": 500000,
                "team_size": 10,
                "use_reasoning_model": True,
                "include_rl_optimization": True,
            }
        }


class AgentOutput(BaseModel):
    agent: AgentRole
    section: str
    content: Dict[str, Any]
    confidence_score: float = Field(ge=0.0, le=1.0)
    reasoning_trace: Optional[List[str]] = None
    sources: Optional[List[str]] = None
    generated_at: datetime = Field(default_factory=datetime.utcnow)


class BlueprintResponse(BaseModel):
    blueprint_id: str
    startup_name: str
    idea: str
    industry: Industry
    stage: BusinessStage
    executive_summary: str
    agents: Dict[str, AgentOutput]
    rl_strategy_score: Optional[float] = None
    rl_recommended_pivots: Optional[List[str]] = None
    simulation_summary: Optional[Dict[str, Any]] = None
    knowledge_graph_nodes: Optional[int] = None
    processing_time_seconds: float
    created_at: datetime = Field(default_factory=datetime.utcnow)


# ── Agent ─────────────────────────────────────────────────────────────────

class AgentQueryRequest(BaseModel):
    agent: AgentRole
    query: str = Field(..., min_length=5, max_length=1000)
    context: Optional[Dict[str, Any]] = None
    startup_id: Optional[str] = None
    use_rag: bool = True
    stream: bool = False


class AgentQueryResponse(BaseModel):
    agent: AgentRole
    query: str
    response: str
    reasoning_steps: Optional[List[str]] = None
    sources: Optional[List[str]] = None
    confidence: float
    tokens_used: int
    latency_ms: float


# ── Simulation ───────────────────────────────────────────────────────────

class SimulationRequest(BaseModel):
    startup_idea: str
    industry: Industry
    initial_investment: float = Field(default=500000, ge=1000)
    monthly_burn_rate: float = Field(default=50000, ge=1000)
    expected_mrr_growth_rate: float = Field(default=0.15, ge=0.0, le=5.0)
    num_simulations: int = Field(default=1000, ge=100, le=10000)
    time_horizon_months: int = Field(default=36, ge=6, le=120)
    churn_rate: float = Field(default=0.05, ge=0.0, le=1.0)
    customer_acquisition_cost: float = Field(default=500, ge=1)
    average_revenue_per_user: float = Field(default=100, ge=1)


class SimulationResult(BaseModel):
    scenario: str
    success_probability: float
    median_runway_months: float
    p10_runway_months: float
    p90_runway_months: float
    expected_valuation_usd: float
    breakeven_month: Optional[float]
    total_customers_at_exit: float
    arr_at_exit: float
    simulation_paths: Optional[List[Dict[str, Any]]] = None
    risk_factors: List[str]
    recommendations: List[str]


# ── Knowledge ────────────────────────────────────────────────────────────

class DocumentUpload(BaseModel):
    title: str
    content: Optional[str] = None
    file_url: Optional[str] = None
    tags: List[str] = []
    document_type: str = "general"


class RAGQueryRequest(BaseModel):
    query: str = Field(..., min_length=3)
    top_k: int = Field(default=5, ge=1, le=20)
    filters: Optional[Dict[str, str]] = None
    include_sources: bool = True


class RAGQueryResponse(BaseModel):
    query: str
    answer: str
    sources: List[Dict[str, Any]]
    confidence: float
    processing_time_ms: float


# ── Legal ────────────────────────────────────────────────────────────────

class LegalAnalysisRequest(BaseModel):
    startup_idea: str
    industry: Industry
    jurisdiction: str = Field(default="US", description="Primary jurisdiction (US, EU, UK, IN, SG)")
    business_model: Optional[str] = None
    data_handling: bool = Field(default=False, description="Does the product handle personal data?")
    international_operations: bool = False
    ip_assets: Optional[List[str]] = None


class LegalAnalysisResponse(BaseModel):
    entity_recommendation: str
    incorporation_steps: List[str]
    ip_strategy: str
    compliance_requirements: List[str]
    key_contracts_needed: List[str]
    regulatory_risks: List[Dict[str, str]]
    gdpr_compliance: Optional[str]
    estimated_legal_cost_usd: Dict[str, float]
    jurisdiction: str
    disclaimer: str


# ── HR & Talent ──────────────────────────────────────────────────────────

class HRPlanRequest(BaseModel):
    startup_idea: str
    industry: Industry
    stage: BusinessStage
    budget_for_hiring_usd: float
    time_horizon_months: int = 12
    key_roles_needed: Optional[List[str]] = None
    remote_first: bool = True
    target_culture_values: Optional[List[str]] = None


class HRPlanResponse(BaseModel):
    hiring_roadmap: List[Dict[str, Any]]
    org_chart: Dict[str, Any]
    compensation_benchmarks: Dict[str, Dict[str, float]]
    culture_framework: Dict[str, Any]
    onboarding_checklist: List[str]
    equity_pool_recommendation: float
    total_headcount_cost_year1: float
    recruitment_channels: List[str]


# ── Financial ────────────────────────────────────────────────────────────

class FinancialModelRequest(BaseModel):
    startup_idea: str
    industry: Industry
    revenue_model: str = Field(description="SaaS, marketplace, transactional, etc.")
    initial_mrr: float = Field(default=0, ge=0)
    target_arr_year3: float = Field(default=1000000, ge=0)
    funding_rounds: Optional[List[Dict[str, Any]]] = None
    operating_expenses: Optional[Dict[str, float]] = None


class FinancialModelResponse(BaseModel):
    three_year_projections: List[Dict[str, Any]]
    unit_economics: Dict[str, float]
    funding_requirements: Dict[str, Any]
    valuation_estimates: Dict[str, float]
    break_even_analysis: Dict[str, Any]
    key_metrics: Dict[str, float]
    investor_readiness_score: float
    dcf_valuation: float
    comparable_companies: List[Dict[str, str]]


# ── OCR / Document ────────────────────────────────────────────────────────

class OCRRequest(BaseModel):
    document_url: Optional[str] = None
    document_base64: Optional[str] = None
    extract_tables: bool = True
    extract_entities: bool = True
    document_type: str = "auto"


class OCRResponse(BaseModel):
    text: str
    tables: Optional[List[Dict[str, Any]]]
    entities: Optional[Dict[str, List[str]]]
    confidence: float
    pages: int
    processing_time_ms: float


# ── Reinforcement Learning ────────────────────────────────────────────────

class RLOptimizationRequest(BaseModel):
    startup_context: Dict[str, Any]
    objective: str = Field(
        description="Optimization goal: maximize_revenue | minimize_burn | maximize_growth"
    )
    constraints: Optional[Dict[str, Any]] = None
    num_episodes: int = Field(default=100, ge=10, le=1000)


class RLOptimizationResponse(BaseModel):
    optimal_strategy: Dict[str, Any]
    strategy_score: float
    recommended_actions: List[Dict[str, str]]
    convergence_episode: int
    reward_curve: List[float]
    strategy_explanation: str
    confidence_interval: Dict[str, float]
