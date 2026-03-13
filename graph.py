"""
graph.py — Definição completa do grafo LangGraph.

Arquitetura:
                    ┌─────────────────────────────────┐
                    │         ROOT AGENT              │
                    │  (guardrail + roteamento)       │
                    └──────────────┬──────────────────┘
                                   │
                         guardrail passou?
                        ┌──────────┴──────────┐
                        │ Não                 │ Sim
                        ▼                     │ (fan-out paralelo)
                   ┌─────────┐        ┌───────┴────────┐
                   │ BLOCKED │        │                │
                   │ RESPONSE│   ┌────▼─────────┐  ┌──▼──────────────┐
                   └────┬────┘   │DATA COLLECTOR│  │   RAG AGENT     │
                        │        │(weather+MCP) │  │  (multi-query)  │
                        │        └────┬─────────┘  └──┬──────────────┘
                        │             │               │
                        │             └───────┬───────┘
                        │                     │ (fan-in)
                        │      ┌──────────────▼──────────────────┐
                        │      │       SYNTHESIS AGENT           │
                        │      │   (combina todos os dados)      │
                        │      └──────────────┬──────────────────┘
                        │                     │
                        │      ┌──────────────▼──────────────────┐
                        │      │      REFINEMENT AGENT           │
                        │      │  (melhora qualidade/tom)        │
                        │      └──────────────┬──────────────────┘
                        │                     │
                        │      ┌──────────────▼──────────────────┐
                        │      │      VALIDATION AGENT           │
                        │      │  (guardrail out + LLM judge)    │
                        │      └──────────────┬──────────────────┘
                        │                     │
                        │           aprovado? │ retry < 2?
                        │      ┌──────────────┴──────────────┐
                        │      │ Sim                         │ Não → volta para SYNTHESIS
                        │      ▼                             │      (máx 2 retries)
                        │  ┌───────────────────┐            │
                        │  │   HUMAN REVIEW    │◄───────────┘
                        │  │ (score < 7 → HITL │
                        │  │  caso contrário,  │
                        │  │  entrega direto)  │
                        │  └────────┬──────────┘
                        │           │
                        └─────►  END
"""

import os
from contextlib import AbstractAsyncContextManager
from dotenv import load_dotenv

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langchain_core.messages import AIMessage

from state import GraphState, RouterDecision
from agents.root_agent import root_agent
from agents.data_collector_agent import data_collector_agent
from agents.rag_agent import rag_agent
from agents.synthesis_agent import synthesis_agent, refinement_agent
from agents.validation_agent import validation_agent
from utils.logger import get_logger

load_dotenv()
logger = get_logger("Graph")
compiled_graph = None
_checkpointer_cm: AbstractAsyncContextManager[AsyncPostgresSaver] | None = None


# ─────────────────────────────────────────────────────────────
# Nós wrapper
# ─────────────────────────────────────────────────────────────

async def node_root(state: GraphState) -> dict:
    logger.info("═══ NÓ: root_agent ═══")
    return await root_agent(state)


async def node_data_collector(state: GraphState) -> dict:
    logger.info("═══ NÓ: data_collector ═══")
    return await data_collector_agent(state)


async def node_rag(state: GraphState) -> dict:
    logger.info("═══ NÓ: rag_agent ═══")
    return await rag_agent.run(state)


async def node_synthesis(state: GraphState) -> dict:
    logger.info("═══ NÓ: synthesis_agent ═══")
    return await synthesis_agent(state)


async def node_refinement(state: GraphState) -> dict:
    logger.info("═══ NÓ: refinement_agent ═══")
    return await refinement_agent(state)


async def node_validation(state: GraphState) -> dict:
    logger.info("═══ NÓ: validation_agent ═══")
    return await validation_agent(state)


async def node_human_review(state: GraphState) -> dict:
    logger.info("═══ NÓ: human_review (HITL) ═══")
    logger.info("HITL: Auto-aprovando para demo (em prod, aguardaria input humano)")
    return {"human_approved": True}


def node_blocked_response(state: GraphState) -> dict:
    decision: RouterDecision | None = state.get("router_decision")
    reason = decision.rejection_reason if decision else "Query não permitida."
    logger.warning(f"═══ NÓ: blocked_response — {reason} ═══")
    return {
        "final_response": reason,
        "messages": [AIMessage(content=reason, name="guardrail_block")],
    }


# ─────────────────────────────────────────────────────────────
# Funções de roteamento condicional
# ─────────────────────────────────────────────────────────────

def route_after_root(state: GraphState):
    """
    Roteia após o root:
    - bloqueado -> "blocked"
    - aprovado  -> escolhe dinamicamente entre data_collector, rag ou synthesis

    Esta é a forma mais segura para evitar passar lista dentro do path_map,
    o que gera erro de 'unhashable type: list' em algumas versões do LangGraph.
    """
    decision: RouterDecision | None = state.get("router_decision")
    if not decision or not decision.guardrail_passed:
        return "blocked"

    next_nodes: list[str] = []
    if decision.needs_weather:
        next_nodes.append("data_collector")
    if decision.needs_rag:
        next_nodes.append("rag")

    if not next_nodes:
        logger.info("Root: nenhuma coleta adicional necessária — seguindo direto para synthesis")
        return "synthesis"

    logger.info(f"Root: roteando para {next_nodes}")
    return next_nodes


def route_after_validation(state: GraphState) -> str:
    validation = state.get("validation_result")
    retry_count = state.get("retry_count", 0)

    if validation and validation.approved_for_delivery:
        return "approved"

    if retry_count >= 2:
        logger.warning("Máximo de retries atingido — entregando mesmo assim")
        return "approved"

    logger.info(f"Retry #{retry_count + 1} — reprocessando síntese")
    return "retry"


def should_do_human_review(state: GraphState) -> str:
    validation = state.get("validation_result")

    if validation and validation.quality_score < 7.0 and not state.get("human_approved"):
        return "human_review"

    return "deliver"


# ─────────────────────────────────────────────────────────────
# Construção do grafo
# ─────────────────────────────────────────────────────────────

def _build_graph(checkpointer):
    """
    Monta o grafo com o checkpointer recebido.
    """
    builder = StateGraph(GraphState)

    builder.add_node("root", node_root)
    builder.add_node("blocked", node_blocked_response)
    builder.add_node("data_collector", node_data_collector)
    builder.add_node("rag", node_rag)
    builder.add_node("synthesis", node_synthesis)
    builder.add_node("refinement", node_refinement)
    builder.add_node("validation", node_validation)
    builder.add_node("human_review", node_human_review)

    builder.add_edge(START, "root")

    builder.add_conditional_edges("root", route_after_root)

    builder.add_edge("blocked", END)

    # Fan-in em synthesis
    builder.add_edge("data_collector", "synthesis")
    builder.add_edge("rag", "synthesis")

    builder.add_edge("synthesis", "refinement")
    builder.add_edge("refinement", "validation")

    builder.add_conditional_edges(
        "validation",
        route_after_validation,
        {
            "approved": "human_review",
            "retry": "synthesis",
        },
    )

    builder.add_conditional_edges(
        "human_review",
        should_do_human_review,
        {
            "human_review": "human_review",
            "deliver": END,
        },
    )

    return builder.compile(checkpointer=checkpointer)


def build_graph_with_checkpointer():
    """
    Cria o grafo com checkpointer apropriado:
    """
    db_uri = os.getenv("DB_PATH", "").strip()

    if db_uri:
        raise RuntimeError(
            "Use setup_checkpointer() para inicializar o AsyncPostgresSaver antes de compilar o grafo."
        )

    logger.warning("DB_PATH não definida — usando MemorySaver (sem persistência).")
    return _build_graph(MemorySaver())


async def setup_checkpointer():
    """
    Cria/verifica as tabelas necessárias no PostgreSQL.
    Deve ser chamado no startup da aplicação.

    Não faz nada se estiver usando MemorySaver.
    """
    global compiled_graph, _checkpointer_cm

    if compiled_graph is not None:
        return compiled_graph

    db_uri = os.getenv("DB_PATH", "").strip()

    if db_uri:
        logger.info("Usando AsyncPostgresSaver para persistência no PostgreSQL.")
        _checkpointer_cm = AsyncPostgresSaver.from_conn_string(db_uri)
        checkpointer = await _checkpointer_cm.__aenter__()
        await checkpointer.setup()
        logger.info("Tabelas do checkpointer criadas/verificadas no PostgreSQL.")
    else:
        checkpointer = MemorySaver()
        logger.info("Checkpointer em memória detectado — nenhuma tabela para criar.")

    compiled_graph = _build_graph(checkpointer)
    return compiled_graph


async def shutdown_checkpointer():
    global compiled_graph, _checkpointer_cm

    if _checkpointer_cm is not None:
        await _checkpointer_cm.__aexit__(None, None, None)
        _checkpointer_cm = None

    compiled_graph = None


def get_compiled_graph():
    if compiled_graph is None:
        raise RuntimeError("Graph not initialized. Call setup_checkpointer() first.")
    return compiled_graph
