"""StartupOS — Legal Routes (Pydantic-validated)"""
from fastapi import APIRouter, HTTPException
from models.schemas import LegalAnalysisRequest
from utils.logger import get_logger

logger = get_logger(__name__)
router = APIRouter()


@router.post("/analyze", summary="Analyze legal requirements")
async def analyze_legal(body: LegalAnalysisRequest):
    """AI-powered legal analysis covering entity type, IP, compliance, and contracts."""
    try:
        from agents.legal_agent import LegalAgent
        result = LegalAgent().analyze(
            startup_idea=body.startup_idea,
            industry=body.industry.value,
            context={"jurisdiction": body.jurisdiction},
        )
        return result.to_dict()
    except Exception as exc:
        logger.error(f"Legal analysis failed: {exc}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/compliance-checklist", summary="Get compliance checklist by industry")
async def get_checklist(industry: str = "saas"):
    checklists = {
        "saas":       ["Delaware C-Corp", "GDPR/CCPA Privacy Policy", "SOC2 Type II", "SLA agreements", "DPA with vendors"],
        "fintech":    ["Delaware C-Corp", "Money Transmitter License", "PCI-DSS", "KYC/AML", "SEC/FINRA registration"],
        "healthtech": ["Delaware C-Corp", "HIPAA BAA", "FDA considerations", "State medical licenses", "GDPR if EU"],
        "legaltech":  ["Delaware C-Corp", "State Bar compliance", "UPL guardrails", "E-signature compliance (ESIGN)"],
        "edtech":     ["Delaware C-Corp", "COPPA (if under-13)", "FERPA", "Accessibility (ADA/WCAG 2.1)"],
    }
    return {"industry": industry, "checklist": checklists.get(industry, checklists["saas"])}
