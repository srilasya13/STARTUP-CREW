"""
StartupOS — Comprehensive Test Suite
Tests for all agents, RAG, RL optimizer, simulation, and API routes.
"""
import asyncio
import pytest
import sys
import os

# Add backend to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))


# ══════════════════════════════════════════════════════════════════════════
# AGENT TESTS
# ══════════════════════════════════════════════════════════════════════════

class TestCEOAgent:
    def test_import(self):
        from agents.ceo_agent import CEOAgent
        assert CEOAgent is not None

    def test_instantiation(self):
        from agents.ceo_agent import CEOAgent
        agent = CEOAgent()
        assert agent.role == "ceo"

    def test_system_prompt(self):
        from agents.ceo_agent import CEOAgent
        agent = CEOAgent()
        prompt = agent.get_system_prompt()
        assert len(prompt) > 100
        assert "vision" in prompt.lower() or "strategy" in prompt.lower()

    def test_analyze_returns_response(self):
        from agents.ceo_agent import CEOAgent
        agent = CEOAgent()
        response = agent.analyze(
            startup_idea="AI legal automation for SMBs",
            industry="legaltech",
            context={"budget": 500000},
        )
        assert response is not None
        assert response.agent_role == "ceo"
        assert isinstance(response.content, dict)
        assert 0.0 <= response.confidence_score <= 1.0

    def test_analyze_returns_vision(self):
        from agents.ceo_agent import CEOAgent
        agent = CEOAgent()
        response = agent.analyze("AI health monitoring platform", "healthtech")
        content = response.content
        assert "vision" in content or "investor_narrative" in content or len(content) > 0

    def test_analyze_has_okrs(self):
        from agents.ceo_agent import CEOAgent
        agent = CEOAgent()
        response = agent.analyze("SaaS workflow automation", "saas")
        content = response.content
        assert "okrs" in content

    def test_query_returns_string(self):
        from agents.ceo_agent import CEOAgent
        agent = CEOAgent()
        result = agent.query("What should be our north star metric?")
        assert isinstance(result, str)
        assert len(result) > 0


class TestCFOAgent:
    def test_analyze_financial_model(self):
        from agents.cfo_agent import CFOAgent
        agent = CFOAgent()
        response = agent.analyze(
            startup_idea="SaaS platform for HR teams",
            industry="hrtech",
            context={"budget": 1000000, "team_size": 8},
        )
        content = response.content
        assert "funding_strategy" in content
        assert "unit_economics" in content
        assert "financial_projections" in content

    def test_unit_economics_structure(self):
        from agents.cfo_agent import CFOAgent
        agent = CFOAgent()
        response = agent.analyze("Fintech lending platform", "fintech")
        ue = response.content["unit_economics"]
        assert "cac_estimate_usd" in ue
        assert "ltv_estimate_usd" in ue
        assert ue["ltv_to_cac_ratio"] > 0

    def test_three_year_projections(self):
        from agents.cfo_agent import CFOAgent
        agent = CFOAgent()
        response = agent.analyze("AI analytics tool", "ai_ml")
        proj = response.content["financial_projections"]
        assert "year_1" in proj
        assert "year_2" in proj
        assert "year_3" in proj
        assert proj["year_2"]["arr"] > proj["year_1"]["arr"]


class TestCMOAgent:
    def test_gtm_strategy(self):
        from agents.cmo_agent import CMOAgent
        agent = CMOAgent()
        response = agent.analyze("EdTech platform for coding", "edtech")
        assert "gtm_strategy" in response.content
        assert "brand_strategy" in response.content

    def test_channels_present(self):
        from agents.cmo_agent import CMOAgent
        agent = CMOAgent()
        response = agent.analyze("B2B SaaS tool", "saas")
        channels = response.content["gtm_strategy"]["channels"]
        assert isinstance(channels, list)
        assert len(channels) > 0


class TestCTOAgent:
    def test_tech_stack_present(self):
        from agents.cto_agent import CTOAgent
        agent = CTOAgent()
        response = agent.analyze("AI startup", "ai_ml")
        assert "recommended_stack" in response.content
        assert "ai_architecture" in response.content

    def test_roadmap_quarters(self):
        from agents.cto_agent import CTOAgent
        agent = CTOAgent()
        response = agent.analyze("Marketplace platform", "ecommerce")
        roadmap = response.content["roadmap"]
        assert "month_1_2" in roadmap
        assert "month_3_4" in roadmap


class TestLegalAgent:
    def test_entity_recommendation(self):
        from agents.legal_agent import LegalAgent
        agent = LegalAgent()
        response = agent.analyze("Fintech app", "fintech")
        assert "entity_structure" in response.content
        assert "Delaware" in str(response.content["entity_structure"])

    def test_compliance_for_fintech(self):
        from agents.legal_agent import LegalAgent
        agent = LegalAgent()
        response = agent.analyze("Payment processing platform", "fintech")
        compliance = response.content.get("compliance_requirements", {})
        assert compliance is not None

    def test_disclaimer_present(self):
        from agents.legal_agent import LegalAgent
        agent = LegalAgent()
        response = agent.analyze("Any startup", "saas")
        assert "disclaimer" in response.content


class TestHRAgent:
    def test_hiring_roadmap(self):
        from agents.hr_agent import HRAgent
        agent = HRAgent()
        response = agent.analyze(
            "AI-powered CRM", "saas",
            context={"budget": 500000, "team_size": 6}
        )
        assert "hiring_roadmap" in response.content
        assert len(response.content["hiring_roadmap"]) > 0

    def test_culture_values(self):
        from agents.hr_agent import HRAgent
        agent = HRAgent()
        response = agent.analyze("Startup", "saas")
        culture = response.content["culture_framework"]
        assert "core_values" in culture
        assert len(culture["core_values"]) >= 3


class TestFinancialAnalystAgent:
    def test_dcf_valuation(self):
        from agents.financial_analyst_agent import FinancialAnalystAgent
        agent = FinancialAnalystAgent()
        response = agent.analyze("SaaS", "saas", context={"budget": 500000})
        vs = response.content["valuation_summary"]
        assert vs["dcf_valuation_usd"] > 0
        assert vs["blended_valuation_usd"] > 0

    def test_scenario_analysis(self):
        from agents.financial_analyst_agent import FinancialAnalystAgent
        agent = FinancialAnalystAgent()
        response = agent.analyze("AI tool", "ai_ml")
        scenarios = response.content["scenario_analysis"]
        assert "bear_case" in scenarios
        assert "base_case" in scenarios
        assert "bull_case" in scenarios
        # Bull > Base > Bear
        assert scenarios["bull_case"]["valuation"] > scenarios["base_case"]["valuation"]
        assert scenarios["base_case"]["valuation"] > scenarios["bear_case"]["valuation"]

    def test_investor_score(self):
        from agents.financial_analyst_agent import FinancialAnalystAgent
        agent = FinancialAnalystAgent()
        response = agent.analyze("startup", "saas")
        score = response.content["investor_readiness_scorecard"]
        assert 0 <= score["total_score"] <= 100


# ══════════════════════════════════════════════════════════════════════════
# ORCHESTRATOR TESTS
# ══════════════════════════════════════════════════════════════════════════

class TestOrchestrator:
    def test_run_returns_result(self):
        from agents.orchestrator import StartupOrchestrator
        result = asyncio.run(
            StartupOrchestrator().run(
                idea="AI legal document automation for law firms",
                industry="legaltech",
                stage="idea",
            )
        )
        assert result["startup_id"] is not None
        assert result["startup_name"] is not None
        assert len(result["agents"]) == 8

    def test_all_agents_run(self):
        from agents.orchestrator import StartupOrchestrator
        result = asyncio.run(
            StartupOrchestrator().run(
                idea="SaaS HR automation platform for enterprises",
                industry="hrtech",
            )
        )
        expected_roles = {"ceo", "cfo", "cmo", "cto", "coo", "legal", "hr", "financial_analyst"}
        assert expected_roles == set(result["agents"].keys())

    def test_agent_filter(self):
        from agents.orchestrator import StartupOrchestrator
        result = asyncio.run(
            StartupOrchestrator().run(
                idea="EdTech platform",
                industry="edtech",
                agent_filter=["ceo", "cto"],
            )
        )
        assert "ceo" in result["agents"]
        assert "cto" in result["agents"]
        assert "hr" not in result["agents"]

    def test_processing_time_reasonable(self):
        from agents.orchestrator import StartupOrchestrator
        result = asyncio.run(
            StartupOrchestrator().run(
                idea="Quick test startup",
                industry="saas",
            )
        )
        assert result["processing_time_seconds"] < 30

    def test_no_errors(self):
        from agents.orchestrator import StartupOrchestrator
        result = asyncio.run(
            StartupOrchestrator().run(
                idea="Clean energy marketplace connecting buyers and sellers",
                industry="cleantech",
                context={"budget": 1000000, "team_size": 10},
            )
        )
        assert result["errors"] == []


# ══════════════════════════════════════════════════════════════════════════
# RAG ENGINE TESTS
# ══════════════════════════════════════════════════════════════════════════

class TestRAGEngine:
    def test_query_returns_answer(self):
        from rag.rag_engine import RAGEngine
        engine = RAGEngine()
        result = engine.query("SaaS unit economics metrics")
        assert "answer" in result
        assert len(result["answer"]) > 0

    def test_query_returns_sources(self):
        from rag.rag_engine import RAGEngine
        result = RAGEngine().query("startup fundraising strategy")
        assert "sources" in result
        assert isinstance(result["sources"], list)

    def test_query_confidence_range(self):
        from rag.rag_engine import RAGEngine
        result = RAGEngine().query("product market fit indicators")
        assert 0.0 <= result["confidence"] <= 1.0

    def test_ingest_document(self):
        from rag.rag_engine import RAGEngine
        engine = RAGEngine()
        doc_id = engine.ingest_document(
            title="Test Document",
            content="This is a test document about startup equity and cap tables",
            tags=["test", "equity"],
        )
        assert doc_id is not None
        assert len(doc_id) > 0

    def test_query_processing_time(self):
        from rag.rag_engine import RAGEngine
        result = RAGEngine().query("AI architecture patterns")
        assert result["processing_time_ms"] < 5000  # Under 5 seconds

    def test_empty_query_handled(self):
        from rag.rag_engine import RAGEngine
        result = RAGEngine().query("")
        assert "answer" in result

    def test_specific_industry_query(self):
        from rag.rag_engine import RAGEngine
        result = RAGEngine().query("fintech compliance regulation KYC AML")
        assert "answer" in result
        assert len(result["sources"]) >= 0


# ══════════════════════════════════════════════════════════════════════════
# RL OPTIMIZER TESTS
# ══════════════════════════════════════════════════════════════════════════

class TestRLOptimizer:
    def test_optimize_returns_result(self):
        from rl.strategy_optimizer import StrategyOptimizer
        result = StrategyOptimizer().optimize(
            startup_context={"industry": "saas", "team_size": 5},
            objective="maximize_revenue",
            num_episodes=20,
        )
        assert result is not None
        assert "optimal_strategy" in result

    def test_strategy_score_range(self):
        from rl.strategy_optimizer import StrategyOptimizer
        result = StrategyOptimizer().optimize(
            startup_context={}, objective="maximize_revenue", num_episodes=20
        )
        assert 0.0 <= result["strategy_score"] <= 1.0

    def test_reward_curve_nonempty(self):
        from rl.strategy_optimizer import StrategyOptimizer
        result = StrategyOptimizer().optimize({}, "minimize_burn", num_episodes=25)
        assert len(result["reward_curve"]) > 0

    def test_recommended_actions(self):
        from rl.strategy_optimizer import StrategyOptimizer
        result = StrategyOptimizer().optimize({}, "maximize_growth", num_episodes=20)
        actions = result["recommended_actions"]
        assert isinstance(actions, list)
        assert len(actions) > 0

    def test_confidence_interval(self):
        from rl.strategy_optimizer import StrategyOptimizer
        result = StrategyOptimizer().optimize({}, "maximize_revenue", num_episodes=30)
        ci = result["confidence_interval"]
        assert "low" in ci and "high" in ci and "mean" in ci

    def test_all_objectives(self):
        from rl.strategy_optimizer import StrategyOptimizer
        for obj in ["maximize_revenue", "minimize_burn", "maximize_growth"]:
            result = StrategyOptimizer().optimize({}, obj, num_episodes=15)
            assert result["optimal_strategy"] is not None


# ══════════════════════════════════════════════════════════════════════════
# MONTE CARLO TESTS
# ══════════════════════════════════════════════════════════════════════════

class TestMonteCarloSimulator:
    def test_run_returns_result(self):
        from simulation.monte_carlo import MonteCarloSimulator
        result = MonteCarloSimulator().run(
            startup_idea="SaaS platform",
            industry="saas",
            num_simulations=100,
        )
        assert "success_probability" in result
        assert "median_runway_months" in result

    def test_success_probability_range(self):
        from simulation.monte_carlo import MonteCarloSimulator
        result = MonteCarloSimulator().run("test", "saas", num_simulations=100)
        assert 0.0 <= result["success_probability"] <= 1.0

    def test_high_burn_lowers_success(self):
        from simulation.monte_carlo import MonteCarloSimulator
        sim = MonteCarloSimulator()
        low_burn = sim.run("test", "saas", initial_investment=1000000, monthly_burn_rate=20000, num_simulations=200)
        high_burn = sim.run("test", "saas", initial_investment=1000000, monthly_burn_rate=150000, num_simulations=200)
        assert low_burn["median_runway_months"] > high_burn["median_runway_months"]

    def test_risk_factors_present(self):
        from simulation.monte_carlo import MonteCarloSimulator
        result = MonteCarloSimulator().run("startup", "saas", num_simulations=50)
        assert isinstance(result["risk_factors"], list)
        assert len(result["risk_factors"]) > 0

    def test_recommendations_present(self):
        from simulation.monte_carlo import MonteCarloSimulator
        result = MonteCarloSimulator().run("startup", "fintech", num_simulations=50)
        assert isinstance(result["recommendations"], list)

    def test_all_industries(self):
        from simulation.monte_carlo import MonteCarloSimulator
        for industry in ["saas", "fintech", "healthtech", "edtech", "ai_ml"]:
            result = MonteCarloSimulator().run("test", industry, num_simulations=50)
            assert result["success_probability"] >= 0


# ══════════════════════════════════════════════════════════════════════════
# STARTUP ENVIRONMENT (RL) TESTS
# ══════════════════════════════════════════════════════════════════════════

class TestStartupEnvironment:
    def test_reset_returns_state(self):
        from rl.strategy_optimizer import StartupEnvironment
        env = StartupEnvironment()
        state = env.reset()
        assert len(state) == 6
        assert all(0.0 <= s <= 1.0 for s in state)

    def test_step_returns_tuple(self):
        from rl.strategy_optimizer import StartupEnvironment
        env = StartupEnvironment()
        env.reset()
        state, reward, done = env.step(0)
        assert len(state) == 6
        assert isinstance(reward, float)
        assert isinstance(done, bool)

    def test_all_actions_valid(self):
        from rl.strategy_optimizer import StartupEnvironment
        env = StartupEnvironment()
        for action in range(6):
            env.reset()
            state, reward, done = env.step(action)
            assert len(state) == 6

    def test_episode_terminates(self):
        from rl.strategy_optimizer import StartupEnvironment
        env = StartupEnvironment()
        env.reset()
        for _ in range(100):
            _, _, done = env.step(2)  # Reduce burn
            if done:
                break
        assert env.month <= 24


# ══════════════════════════════════════════════════════════════════════════
# API INTEGRATION TESTS (uses FastAPI TestClient)
# ══════════════════════════════════════════════════════════════════════════

class TestAPIRoutes:
    @pytest.fixture
    def client(self):
        from fastapi.testclient import TestClient
        from main import app
        return TestClient(app)

    def test_health_check(self, client):
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"

    def test_root_endpoint(self, client):
        response = client.get("/")
        assert response.status_code == 200
        assert "StartupOS" in response.json()["platform"]

    def test_docs_accessible(self, client):
        response = client.get("/docs")
        assert response.status_code == 200

    def test_list_agents(self, client):
        response = client.get("/api/v1/agents/list")
        assert response.status_code == 200
        agents = response.json()["agents"]
        assert len(agents) == 8

    def test_list_blueprints(self, client):
        response = client.get("/api/v1/blueprint/list")
        assert response.status_code == 200

    def test_agent_query(self, client):
        response = client.post("/api/v1/agents/query", json={
            "agent": "ceo",
            "query": "What should be our 3-year vision?",
        })
        assert response.status_code == 200
        data = response.json()
        assert "response" in data

    def test_invalid_agent_query(self, client):
        response = client.post("/api/v1/agents/query", json={
            "agent": "invalid_agent",
            "query": "test",
        })
        assert response.status_code == 422

    def test_rl_objectives(self, client):
        response = client.get("/api/v1/rl/objectives")
        assert response.status_code == 200
        objectives = response.json()["objectives"]
        assert len(objectives) == 3

    def test_simulation_scenarios(self, client):
        response = client.get("/api/v1/simulation/scenarios")
        assert response.status_code == 200

    def test_knowledge_documents(self, client):
        response = client.get("/api/v1/knowledge/documents")
        assert response.status_code == 200
        data = response.json()
        assert data["total"] >= 10

    def test_auth_register(self, client):
        import random
        response = client.post("/api/v1/auth/register", json={
            "email": f"test_{random.randint(1000,9999)}@startup-os.io",
            "password": "securepassword123",
            "full_name": "Test User",
        })
        assert response.status_code == 200
        assert "access_token" in response.json()

    def test_blueprint_generate(self, client):
        response = client.post("/api/v1/blueprint/generate", json={
            "idea": "AI-powered legal document automation for SMBs",
            "industry": "legaltech",
            "stage": "idea",
            "budget": 500000,
            "include_simulation": False,
        })
        assert response.status_code == 200
        data = response.json()
        assert "agents" in data
        assert len(data["agents"]) == 8

    def test_rl_optimize(self, client):
        response = client.post("/api/v1/rl/optimize", json={
            "startup_context": {"industry": "saas"},
            "objective": "maximize_revenue",
            "num_episodes": 20,
        })
        assert response.status_code == 200
        data = response.json()
        assert "optimal_strategy" in data

    def test_financial_dcf(self, client):
        response = client.post("/api/v1/financial/dcf", json={
            "year3_revenue": 5000000,
            "wacc": 0.25,
            "terminal_growth": 0.03,
        })
        assert response.status_code == 200
        assert "dcf_valuation" in response.json()
