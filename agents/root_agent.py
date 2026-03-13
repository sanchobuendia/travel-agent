"""
agents/root_agent.py — Agente orquestrador (root/supervisor).

Responsabilidades:
  1. Aplicar guardrail de INPUT antes de qualquer processamento
  2. Extrair entidades (cidade, país) da query
  3. Decidir quais sub-agentes acionar (weather, RAG, MCP)
  4. Inicializar o estado com informações estruturadas

Usa Structured Output (RouterDecision) para decisões tipadas e auditáveis.
"""

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage
from state import GraphState, RouterDecision
from guardrails.guardrails import input_guardrail
from utils.logger import get_logger
from .prompts.root_system_prompt import ROOT_SYSTEM_PROMPT
from utils.llm import model_aws
logger = get_logger("RootAgent")

async def root_agent(state: GraphState) -> dict:
    """
    Nó root do grafo. Aplica guardrail e toma decisões de roteamento.
    """
    query = state["user_query"]
    logger.info(f"Root Agent processando: '{query[:80]}...'")

    # ── 1. Guardrail de INPUT ────────────────────────────
    guard_result = await input_guardrail(query)
    if not guard_result.passed:
        logger.warning(f"Guardrail bloqueou query: {guard_result.reason}")
        return {
            "router_decision": RouterDecision(
                needs_weather=False,
                needs_rag=False,
                destination_city=None,
                destination_country=None,
                query_intent="blocked",
                guardrail_passed=False,
                rejection_reason=guard_result.reason,
            ),
            "messages": [HumanMessage(content=query)],
        }

    # ── 2. Roteamento via LLM com Structured Output ──────
    llm = model_aws()
    structured_llm = llm.with_structured_output(RouterDecision)

    prompt = ChatPromptTemplate.from_messages([
        ("system", ROOT_SYSTEM_PROMPT),
        ("user", "{query}"),
    ])
    
    chain = prompt | structured_llm

    try:
        decision: RouterDecision = await chain.ainvoke({"query": query})
        decision.guardrail_passed = True
        decision.rejection_reason = None
        logger.info(
            f"Roteamento: weather={decision.needs_weather}, "
            f"rag={decision.needs_rag}, "
            f"city={decision.destination_city}, "
            f"intent={decision.query_intent}"
        )
    except Exception as e:
        logger.error(f"Erro no roteamento LLM: {e} — usando fallback")
        # Fallback: ativa tudo para garantir uma resposta
        decision = RouterDecision(
            needs_weather=True,
            needs_rag=True,
            destination_city=None,
            destination_country=None,
            query_intent="informações_gerais",
            guardrail_passed=True,
            rejection_reason=None,
        )

    return {
        "router_decision": decision,
        "messages": [HumanMessage(content=query)],
        "retry_count": 0,
        "error_log": [],
        "fallback_triggered": False,
        "cache_hit": False,
    }
