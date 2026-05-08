"""
StartupOS — Base Agent
All agents inherit from this class. Provides LangChain, RAG, and reasoning capabilities.
"""
import time
import uuid
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any, Dict, List, Optional

from utils.logger import get_logger
from config import settings

logger = get_logger(__name__)


class AgentResponse:
    """Structured response from any agent."""
    def __init__(
        self,
        agent_role: str,
        section: str,
        content: Dict[str, Any],
        confidence_score: float = 0.85,
        reasoning_trace: Optional[List[str]] = None,
        sources: Optional[List[str]] = None,
    ):
        self.agent_role = agent_role
        self.section = section
        self.content = content
        self.confidence_score = min(max(confidence_score, 0.0), 1.0)
        self.reasoning_trace = reasoning_trace or []
        self.sources = sources or []
        self.generated_at = datetime.utcnow()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "agent": self.agent_role,
            "section": self.section,
            "content": self.content,
            "confidence_score": self.confidence_score,
            "reasoning_trace": self.reasoning_trace,
            "sources": self.sources,
            "generated_at": self.generated_at.isoformat(),
        }


class BaseAgent(ABC):
    """
    Abstract base agent. All C-Suite agents inherit from this.
    Provides:
    - LangChain chain initialization
    - RAG context injection
    - Reasoning trace logging
    - Structured output validation
    """

    role: str = "base"
    description: str = "Base Agent"

    def __init__(self):
        self.agent_id = str(uuid.uuid4())
        self.logger = get_logger(f"agent.{self.role}")
        self._llm = None
        self._chain = None

    def _get_llm(self):
        """Lazy-initialize LLM with fallback to mock."""
        if self._llm is not None:
            return self._llm

        try:
            if settings.LLM_PROVIDER == "openai" and settings.OPENAI_API_KEY:
                from langchain_openai import ChatOpenAI
                self._llm = ChatOpenAI(
                    model=settings.LLM_MODEL,
                    temperature=settings.LLM_TEMPERATURE,
                    max_tokens=settings.LLM_MAX_TOKENS,
                    api_key=settings.OPENAI_API_KEY,
                )
                self.logger.info(f"[{self.role}] Initialized OpenAI LLM: {settings.LLM_MODEL}")
            elif settings.LLM_PROVIDER == "anthropic" and settings.ANTHROPIC_API_KEY:
                from langchain_anthropic import ChatAnthropic
                self._llm = ChatAnthropic(
                    model="claude-opus-4-5",
                    temperature=settings.LLM_TEMPERATURE,
                    max_tokens=settings.LLM_MAX_TOKENS,
                    api_key=settings.ANTHROPIC_API_KEY,
                )
                self.logger.info(f"[{self.role}] Initialized Anthropic LLM")
            else:
                self._llm = MockLLM(self.role)
                self.logger.warning(f"[{self.role}] No API key found. Using MockLLM.")
        except Exception as e:
            self.logger.error(f"[{self.role}] LLM init failed: {e}. Falling back to MockLLM.")
            self._llm = MockLLM(self.role)

        return self._llm

    def _build_chain(self):
        """Build a LangChain chain for this agent."""
        try:
            from langchain.prompts import ChatPromptTemplate
            from langchain.schema.output_parser import StrOutputParser

            llm = self._get_llm()
            if isinstance(llm, MockLLM):
                return MockChain(self.role, self.get_system_prompt())

            prompt = ChatPromptTemplate.from_messages([
                ("system", self.get_system_prompt()),
                ("human", "{input}"),
            ])
            return prompt | llm | StrOutputParser()
        except ImportError:
            return MockChain(self.role, self.get_system_prompt())

    @abstractmethod
    def get_system_prompt(self) -> str:
        """Return the system prompt for this agent."""
        pass

    @abstractmethod
    def analyze(
        self,
        startup_idea: str,
        industry: str,
        context: Optional[Dict[str, Any]] = None,
        rag_context: Optional[str] = None,
    ) -> AgentResponse:
        """Core analysis method — each agent implements its own domain."""
        pass

    def query(self, question: str, context: Optional[Dict[str, Any]] = None) -> str:
        """Answer a specific question using this agent's expertise."""
        start = time.time()
        chain = self._build_chain()
        ctx_str = f"\n\nContext: {context}" if context else ""
        try:
            if hasattr(chain, "invoke"):
                result = chain.invoke({"input": question + ctx_str})
            else:
                result = chain(question + ctx_str)
        except Exception as e:
            self.logger.error(f"[{self.role}] Query failed: {e}")
            result = self._fallback_response(question)
        elapsed = (time.time() - start) * 1000
        self.logger.info(f"[{self.role}] Query completed in {elapsed:.0f}ms")
        return result

    def _fallback_response(self, question: str) -> str:
        return f"[{self.role.upper()} Agent] Analysis for: {question[:100]}..."

    def __repr__(self):
        return f"<{self.__class__.__name__} role={self.role} id={self.agent_id[:8]}>"


# ── Mock LLM ──────────────────────────────────────────────────────────────

class MockLLM:
    """Deterministic mock LLM for testing and demo without API keys."""
    def __init__(self, role: str):
        self.role = role

    def invoke(self, messages):
        class MockMessage:
            content = f"[MOCK {self.role.upper()} RESPONSE] Detailed analysis provided."
        return MockMessage()


class MockChain:
    """Mock LangChain chain."""
    def __init__(self, role: str, system_prompt: str):
        self.role = role
        self.system_prompt = system_prompt

    def invoke(self, inputs: Dict[str, Any]) -> str:
        user_input = inputs.get("input", "")
        return self._generate_mock(user_input)

    def __call__(self, user_input: str) -> str:
        return self._generate_mock(user_input)

    def _generate_mock(self, prompt: str) -> str:
        return (
            f"[{self.role.upper()} AGENT — DEMO MODE]\n"
            f"Query: {prompt[:80]}...\n\n"
            f"Note: Configure OPENAI_API_KEY or ANTHROPIC_API_KEY in .env "
            f"for real AI-powered responses."
        )
