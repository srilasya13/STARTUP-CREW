"""
StartupOS — MCP (Model Context Protocol) Server
Exposes StartupOS tools to LLM agents via the MCP protocol.
Compatible with Claude Desktop, Cursor, and any MCP client.
"""
import json
import asyncio
from typing import Any, Dict, List, Optional
from utils.logger import get_logger

logger = get_logger(__name__)


# ── Tool Definitions ──────────────────────────────────────────────────────

MCP_TOOLS = [
    {
        "name": "generate_startup_blueprint",
        "description": "Generate a complete AI-powered startup blueprint with CEO, CFO, CMO, CTO, COO, Legal, HR, and Financial analysis",
        "inputSchema": {
            "type": "object",
            "properties": {
                "idea": {"type": "string", "description": "The startup idea"},
                "industry": {"type": "string", "description": "Industry vertical (saas, fintech, healthtech, etc.)"},
                "budget": {"type": "number", "description": "Initial budget in USD"},
            },
            "required": ["idea", "industry"],
        },
    },
    {
        "name": "query_agent",
        "description": "Query a specific C-Suite AI agent (ceo, cfo, cmo, cto, coo, legal, hr, financial_analyst)",
        "inputSchema": {
            "type": "object",
            "properties": {
                "agent": {"type": "string", "description": "Agent role: ceo|cfo|cmo|cto|coo|legal|hr|financial_analyst"},
                "question": {"type": "string", "description": "Question to ask the agent"},
            },
            "required": ["agent", "question"],
        },
    },
    {
        "name": "run_monte_carlo_simulation",
        "description": "Run probabilistic Monte Carlo simulation for startup financial outcomes",
        "inputSchema": {
            "type": "object",
            "properties": {
                "startup_idea": {"type": "string"},
                "industry": {"type": "string"},
                "initial_investment": {"type": "number", "default": 500000},
                "monthly_burn_rate": {"type": "number", "default": 50000},
                "num_simulations": {"type": "integer", "default": 500},
            },
            "required": ["startup_idea", "industry"],
        },
    },
    {
        "name": "optimize_strategy",
        "description": "Use reinforcement learning to find optimal startup strategy",
        "inputSchema": {
            "type": "object",
            "properties": {
                "startup_context": {"type": "object", "description": "Startup context dict"},
                "objective": {"type": "string", "description": "maximize_revenue|minimize_burn|maximize_growth"},
                "num_episodes": {"type": "integer", "default": 100},
            },
            "required": ["startup_context", "objective"],
        },
    },
    {
        "name": "query_knowledge_base",
        "description": "Search the startup knowledge base using RAG (LlamaIndex)",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Your question about startups, VC, GTM, legal, etc."},
                "top_k": {"type": "integer", "default": 5},
            },
            "required": ["query"],
        },
    },
    {
        "name": "analyze_legal_requirements",
        "description": "Get legal analysis: incorporation, IP, compliance requirements for a startup",
        "inputSchema": {
            "type": "object",
            "properties": {
                "startup_idea": {"type": "string"},
                "industry": {"type": "string"},
                "jurisdiction": {"type": "string", "default": "US"},
            },
            "required": ["startup_idea", "industry"],
        },
    },
    {
        "name": "generate_financial_model",
        "description": "Generate DCF valuation, unit economics, and 3-year financial projections",
        "inputSchema": {
            "type": "object",
            "properties": {
                "startup_idea": {"type": "string"},
                "industry": {"type": "string"},
                "initial_budget": {"type": "number"},
            },
            "required": ["startup_idea", "industry"],
        },
    },
    {
        "name": "generate_hr_plan",
        "description": "Generate hiring roadmap, compensation benchmarks, and culture framework",
        "inputSchema": {
            "type": "object",
            "properties": {
                "startup_idea": {"type": "string"},
                "industry": {"type": "string"},
                "budget": {"type": "number"},
                "team_size": {"type": "integer"},
            },
            "required": ["startup_idea", "industry"],
        },
    },
]


# ── Tool Executor ─────────────────────────────────────────────────────────

class MCPToolExecutor:
    """Executes MCP tool calls by routing to the appropriate StartupOS module."""

    async def execute(self, tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        logger.info(f"MCP tool call: {tool_name}")
        try:
            handler = getattr(self, f"_tool_{tool_name}", None)
            if not handler:
                return {"error": f"Unknown tool: {tool_name}"}
            return await handler(arguments)
        except Exception as e:
            logger.error(f"MCP tool {tool_name} failed: {e}")
            return {"error": str(e), "tool": tool_name}

    async def _tool_generate_startup_blueprint(self, args: Dict) -> Dict:
        from agents.orchestrator import StartupOrchestrator
        return await StartupOrchestrator().run(
            idea=args["idea"],
            industry=args["industry"],
            context={"budget": args.get("budget", 500000)},
        )

    async def _tool_query_agent(self, args: Dict) -> Dict:
        import importlib
        role = args["agent"]
        mod_map = {
            "ceo": "ceo_agent", "cfo": "cfo_agent", "cmo": "cmo_agent",
            "cto": "cto_agent", "coo": "coo_agent", "legal": "legal_agent",
            "hr": "hr_agent", "financial_analyst": "financial_analyst_agent",
        }
        cls_map = {
            "ceo": "CEOAgent", "cfo": "CFOAgent", "cmo": "CMOAgent",
            "cto": "CTOAgent", "coo": "COOAgent", "legal": "LegalAgent",
            "hr": "HRAgent", "financial_analyst": "FinancialAnalystAgent",
        }
        if role not in mod_map:
            return {"error": f"Unknown agent: {role}"}
        mod = importlib.import_module(f"agents.{mod_map[role]}")
        agent = getattr(mod, cls_map[role])()
        response = agent.query(args["question"])
        return {"agent": role, "response": response}

    async def _tool_run_monte_carlo_simulation(self, args: Dict) -> Dict:
        from simulation.monte_carlo import MonteCarloSimulator
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, lambda: MonteCarloSimulator().run(
            startup_idea=args["startup_idea"],
            industry=args["industry"],
            initial_investment=args.get("initial_investment", 500000),
            monthly_burn_rate=args.get("monthly_burn_rate", 50000),
            num_simulations=args.get("num_simulations", 500),
        ))

    async def _tool_optimize_strategy(self, args: Dict) -> Dict:
        from rl.strategy_optimizer import StrategyOptimizer
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, lambda: StrategyOptimizer().optimize(
            startup_context=args["startup_context"],
            objective=args["objective"],
            num_episodes=args.get("num_episodes", 100),
        ))

    async def _tool_query_knowledge_base(self, args: Dict) -> Dict:
        from rag.rag_engine import RAGEngine
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, lambda: RAGEngine().query(
            args["query"], top_k=args.get("top_k", 5)
        ))

    async def _tool_analyze_legal_requirements(self, args: Dict) -> Dict:
        from agents.legal_agent import LegalAgent
        loop = asyncio.get_event_loop()
        agent = LegalAgent()
        result = await loop.run_in_executor(None, lambda: agent.analyze(
            startup_idea=args["startup_idea"],
            industry=args["industry"],
            context={"jurisdiction": args.get("jurisdiction", "US")},
        ))
        return result.to_dict()

    async def _tool_generate_financial_model(self, args: Dict) -> Dict:
        from agents.financial_analyst_agent import FinancialAnalystAgent
        loop = asyncio.get_event_loop()
        agent = FinancialAnalystAgent()
        result = await loop.run_in_executor(None, lambda: agent.analyze(
            startup_idea=args["startup_idea"],
            industry=args["industry"],
            context={"budget": args.get("initial_budget", 500000)},
        ))
        return result.to_dict()

    async def _tool_generate_hr_plan(self, args: Dict) -> Dict:
        from agents.hr_agent import HRAgent
        loop = asyncio.get_event_loop()
        agent = HRAgent()
        result = await loop.run_in_executor(None, lambda: agent.analyze(
            startup_idea=args["startup_idea"],
            industry=args["industry"],
            context={"budget": args.get("budget", 500000), "team_size": args.get("team_size", 5)},
        ))
        return result.to_dict()


# ── MCP Server ────────────────────────────────────────────────────────────

class MCPServer:
    """
    JSON-RPC 2.0 MCP Server compatible with Claude Desktop and Cursor.
    
    To use with Claude Desktop, add to claude_desktop_config.json:
    {
      "mcpServers": {
        "startup-os": {
          "command": "python",
          "args": ["/path/to/startup-os/backend/mcp/mcp_server.py"]
        }
      }
    }
    """

    def __init__(self):
        self.executor = MCPToolExecutor()
        self.server_info = {
            "name": "startup-os",
            "version": "2.0.0",
            "description": "StartupOS GenAI Multi-Agent Platform",
        }

    async def handle_request(self, request: Dict[str, Any]) -> Dict[str, Any]:
        method = request.get("method", "")
        request_id = request.get("id")

        try:
            if method == "initialize":
                result = {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {}},
                    "serverInfo": self.server_info,
                }
            elif method == "tools/list":
                result = {"tools": MCP_TOOLS}
            elif method == "tools/call":
                params = request.get("params", {})
                tool_name = params.get("name")
                arguments = params.get("arguments", {})
                tool_result = await self.executor.execute(tool_name, arguments)
                result = {
                    "content": [
                        {"type": "text", "text": json.dumps(tool_result, indent=2, default=str)}
                    ]
                }
            else:
                return {
                    "jsonrpc": "2.0", "id": request_id,
                    "error": {"code": -32601, "message": f"Method not found: {method}"},
                }

            return {"jsonrpc": "2.0", "id": request_id, "result": result}

        except Exception as e:
            logger.error(f"MCP request failed: {e}")
            return {
                "jsonrpc": "2.0", "id": request_id,
                "error": {"code": -32603, "message": str(e)},
            }

    async def run_stdio(self):
        """Run MCP server over stdin/stdout (Claude Desktop mode)."""
        import sys
        logger.info("🔌 MCP Server started (stdio mode)")

        while True:
            try:
                line = await asyncio.get_event_loop().run_in_executor(None, sys.stdin.readline)
                if not line:
                    break
                request = json.loads(line.strip())
                response = await self.handle_request(request)
                sys.stdout.write(json.dumps(response) + "\n")
                sys.stdout.flush()
            except json.JSONDecodeError as e:
                logger.error(f"Invalid JSON: {e}")
            except EOFError:
                break
            except KeyboardInterrupt:
                break

        logger.info("MCP Server stopped")


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent.parent))
    asyncio.run(MCPServer().run_stdio())
