"""
StartupOS — Multi-Agent Orchestrator
=====================================
Uses LangGraph StateGraph when available (preferred), falls back to tiered
asyncio.gather() execution when LangGraph is not installed.

Execution tiers (mirrored in LangGraph DAG edges):
  Tier 0 : RAG context fetch
  Tier 1 : CEO + CFO   (parallel)
  Tier 2 : CMO + CTO + Legal (parallel)
  Tier 3 : COO + HR    (parallel)
  Tier 4 : Financial Analyst
  Tier 5 : RL Optimizer
  Tier 6 : Blueprint Assembly
"""
import asyncio
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from utils.logger import get_logger

logger = get_logger(__name__)


# ── LangGraph integration ─────────────────────────────────────────────────────

def _build_langgraph(agents: dict, state: dict):
    """
    Build and return a compiled LangGraph StateGraph for the agent DAG.
    Returns None if langgraph is not installed.
    """
    try:
        from langgraph.graph import StateGraph, END
    except ImportError:
        logger.warning("LangGraph not installed — falling back to asyncio orchestration.")
        return None

    from typing import TypedDict

    class AgentState(TypedDict, total=False):
        idea: str
        industry: str
        stage: str
        context: dict
        rag_context: str
        agent_outputs: dict
        errors: list

    def make_node(role: str, agent):
        def node(s: AgentState) -> AgentState:
            result = _run_agent_sync(agent, s)
            outputs = dict(s.get("agent_outputs", {}))
            outputs[role] = result
            return {**s, "agent_outputs": outputs}
        node.__name__ = f"agent_{role}"
        return node

    def rag_node(s: AgentState) -> AgentState:
        ctx = _fetch_rag_context_sync(s)
        return {**s, "rag_context": ctx}

    graph = StateGraph(AgentState)
    graph.add_node("rag", rag_node)

    # Tier-1 nodes
    tier1 = [r for r in ["ceo", "cfo"] if r in agents]
    for role in tier1:
        graph.add_node(role, make_node(role, agents[role]))
        graph.add_edge("rag", role)

    # Tier-2 nodes
    tier2 = [r for r in ["cmo", "cto", "legal"] if r in agents]
    for role in tier2:
        graph.add_node(role, make_node(role, agents[role]))
        for t1 in tier1:
            graph.add_edge(t1, role)

    # Tier-3 nodes
    tier3 = [r for r in ["coo", "hr"] if r in agents]
    for role in tier3:
        graph.add_node(role, make_node(role, agents[role]))
        for t2 in tier2:
            graph.add_edge(t2, role)

    # Tier-4
    if "financial_analyst" in agents:
        graph.add_node("financial_analyst", make_node("financial_analyst", agents["financial_analyst"]))
        for t3 in tier3:
            graph.add_edge(t3, "financial_analyst")
        graph.add_edge("financial_analyst", END)
    else:
        for t3 in tier3:
            graph.add_edge(t3, END)

    graph.set_entry_point("rag")
    return graph.compile()


# ── Sync helpers (run inside executor) ───────────────────────────────────────

def _run_agent_sync(agent, state: dict) -> dict:
    try:
        result = agent.analyze(
            startup_idea=state["idea"],
            industry=state["industry"],
            context=state.get("context", {}),
            rag_context=state.get("rag_context", ""),
        )
        logger.info(f"✅ {agent.role.upper()} completed")
        return result.to_dict()
    except Exception as exc:
        logger.error(f"❌ {agent.role} failed: {exc}")
        errors = list(state.get("errors", []))
        errors.append(f"{agent.role}: {str(exc)}")
        state["errors"] = errors
        return {"agent": agent.role, "error": str(exc), "content": {}, "confidence_score": 0.0}


def _fetch_rag_context_sync(state: dict) -> str:
    try:
        from rag.rag_engine import RAGEngine
        engine = RAGEngine()
        query = f"{state['idea']} {state['industry']} startup strategy"
        result = engine.query(query, top_k=5)
        logger.info("✅ RAG context fetched")
        return result.get("answer", "")
    except Exception as exc:
        logger.warning(f"RAG skipped: {exc}")
        return ""


def _run_rl_optimizer_sync(state: dict) -> Optional[dict]:
    try:
        from rl.strategy_optimizer import StrategyOptimizer
        return StrategyOptimizer().optimize(
            startup_context={"idea": state["idea"], "industry": state["industry"]},
            objective="maximize_revenue",
        )
    except Exception as exc:
        logger.warning(f"RL optimizer skipped: {exc}")
        return None


# ── Orchestrator class ────────────────────────────────────────────────────────

class StartupOrchestrator:
    """
    Multi-agent orchestrator.
    Prefers LangGraph StateGraph DAG; falls back to tiered asyncio.gather().
    """

    EXECUTION_TIERS = [
        ["ceo", "cfo"],
        ["cmo", "cto", "legal"],
        ["coo", "hr"],
        ["financial_analyst"],
    ]

    def __init__(self):
        self.logger = get_logger("orchestrator")

    def _load_agents(self, agent_filter: Optional[List[str]] = None) -> dict:
        from agents.ceo_agent import CEOAgent
        from agents.cfo_agent import CFOAgent
        from agents.cmo_agent import CMOAgent
        from agents.cto_agent import CTOAgent
        from agents.coo_agent import COOAgent
        from agents.legal_agent import LegalAgent
        from agents.hr_agent import HRAgent
        from agents.financial_analyst_agent import FinancialAnalystAgent

        all_agents = {
            "ceo": CEOAgent(), "cfo": CFOAgent(), "cmo": CMOAgent(),
            "cto": CTOAgent(), "coo": COOAgent(), "legal": LegalAgent(),
            "hr": HRAgent(), "financial_analyst": FinancialAnalystAgent(),
        }
        if agent_filter:
            return {k: v for k, v in all_agents.items() if k in agent_filter}
        return all_agents

    def _assemble_blueprint(self, state: dict) -> dict:
        idea = state["idea"]
        words = [w for w in idea.split() if len(w) > 4 and w.isalpha()]
        p = words[:2] if len(words) >= 2 else ["Venture", "AI"]
        startup_name = f"{p[0].capitalize()}{p[1].capitalize()}"

        outputs = state.get("agent_outputs", {})
        ceo_content = outputs.get("ceo", {}).get("content", {})
        vision = ceo_content.get("vision", idea[:120])

        exec_summary = (
            f"**{startup_name}** is an AI-powered {state['industry']} company. "
            f"Vision: {vision}. "
            f"This 360° blueprint was generated by {len(outputs)} specialized AI C-Suite agents "
            f"covering vision, financials, GTM, technology, legal, HR, and operations."
        )
        return {"startup_name": startup_name, "executive_summary": exec_summary}

    async def _run_with_langgraph(self, agents: dict, state: dict) -> dict:
        """Execute agent DAG via LangGraph (preferred path)."""
        loop = asyncio.get_running_loop()
        compiled = await loop.run_in_executor(None, _build_langgraph, agents, state)
        if compiled is None:
            return await self._run_with_asyncio(agents, state)

        self.logger.info("🔗 Using LangGraph DAG orchestration")
        final_state = await loop.run_in_executor(None, compiled.invoke, state)
        state.update(final_state)
        return state

    async def _run_with_asyncio(self, agents: dict, state: dict) -> dict:
        """Tiered parallel execution via asyncio.gather() (fallback path)."""
        self.logger.info("⚡ Using asyncio tiered orchestration (LangGraph fallback)")
        # Use get_running_loop() — get_event_loop() is deprecated in Python 3.10+
        loop = asyncio.get_running_loop()
        state["rag_context"] = await loop.run_in_executor(None, _fetch_rag_context_sync, state)

        for tier in self.EXECUTION_TIERS:
            tier_agents = {role: agents[role] for role in tier if role in agents}
            if not tier_agents:
                continue
            results = await asyncio.gather(*[
                loop.run_in_executor(None, _run_agent_sync, agent, state)
                for agent in tier_agents.values()
            ])
            for role, result in zip(tier_agents.keys(), results):
                state["agent_outputs"][role] = result
        return state

    async def run(
        self,
        idea: str,
        industry: str,
        stage: str = "idea",
        context: Optional[Dict[str, Any]] = None,
        agent_filter: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        start_time = time.time()
        startup_id = str(uuid.uuid4())
        self.logger.info(f"🚀 Blueprint generation started [{startup_id[:8]}]")

        agents = self._load_agents(agent_filter)

        state: dict = {
            "startup_id": startup_id,
            "idea": idea,
            "industry": industry,
            "stage": stage,
            "context": context or {},
            "rag_context": "",
            "agent_outputs": {},
            "errors": [],
        }

        # Try LangGraph first, fall back to asyncio
        try:
            state = await self._run_with_langgraph(agents, state)
        except Exception as exc:
            self.logger.warning(f"LangGraph execution failed ({exc}), retrying with asyncio")
            state = await self._run_with_asyncio(agents, state)

        # RL Optimizer
        loop = asyncio.get_running_loop()
        rl_result = await loop.run_in_executor(None, _run_rl_optimizer_sync, state)

        # Assemble
        meta = self._assemble_blueprint(state)
        elapsed = time.time() - start_time

        self.logger.info(f"✅ Done in {elapsed:.2f}s | {len(state['agent_outputs'])} agents")
        return {
            "startup_id": startup_id,
            "startup_name": meta["startup_name"],
            "idea": idea,
            "industry": industry,
            "stage": stage,
            "executive_summary": meta["executive_summary"],
            "agents": state["agent_outputs"],
            "rl_optimization": rl_result,
            "errors": state["errors"],
            "processing_time_seconds": round(elapsed, 3),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "orchestration_engine": "langgraph" if _langgraph_available() else "asyncio_tiered",
        }


def _langgraph_available() -> bool:
    try:
        import langgraph  # noqa: F401
        return True
    except ImportError:
        return False
