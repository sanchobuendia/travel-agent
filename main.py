"""
api.py — FastAPI endpoint para o Weather Travel Assistant Multi-Agente.

Como rodar:
  uvicorn main:app --host 0.0.0.0 --port 8000

Endpoints:
  GET  /health
  POST /query
"""

import uuid
from datetime import datetime
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from state import GraphState
from utils.logger import get_logger
from contextlib import asynccontextmanager
import graph

@asynccontextmanager
async def lifespan(app: FastAPI):
    await graph.setup_checkpointer()
    try:
        yield
    finally:
        await graph.shutdown_checkpointer()

load_dotenv()
logger = get_logger("API")

app = FastAPI(
    title="Weather Travel Assistant API",
    version="1.0.0",
    description="API para consultar o grafo multi-agente de viagem e clima",
    lifespan=lifespan
)


# ─── Models ──────────────────────────────────────────────

class QueryRequest(BaseModel):
    query: str = Field(default="Como está o tempo em Paris agora? O que eu devo levar para lá?", 
                       description="Pergunta do usuário")
    thread_id: str | None = Field(
        default=f"thread_id-t1-{datetime.now().strftime('%d/%m/%Y')}",
        description="ID da conversa para manter histórico entre requisições"
    )


class QueryResponse(BaseModel):
    thread_id: str
    response: str
    cache_hit: bool
    fallback_triggered: bool
    error_count: int
    quality_score: float | None = None


# ─── Lógica principal ────────────────────────────────────

async def run_query(query: str, thread_id: str | None = None) -> dict:
    """
    Executa uma query no grafo multi-agente e retorna dados da execução.
    """
    thread_id = thread_id or str(uuid.uuid4())

    initial_state: GraphState = {
        "messages": [],
        "user_query": query,
        "router_decision": None,
        "weather_data": None,
        "comfort_analysis": None,
        "rag_result": None,
        "raw_response": None,
        "refined_response": None,
        "validation_result": None,
        "final_response": None,
        "retry_count": 0,
        "error_log": [],
        "fallback_triggered": False,
        "human_approved": None,
        "cache_hit": False,
    }

    config = {"configurable": {"thread_id": thread_id}}

    logger.info(f"\n{'═'*60}")
    logger.info(f"🚀 INICIANDO: '{query[:70]}...'")
    logger.info(f"Thread ID: {thread_id}")
    logger.info(f"{'═'*60}")

    try:
        final_state = await graph.get_compiled_graph().ainvoke(initial_state, config=config)

        response = final_state.get("final_response", "Sem resposta gerada.")
        cache_hit = final_state.get("cache_hit", False)
        fallback = final_state.get("fallback_triggered", False)
        errors = final_state.get("error_log", [])
        validation = final_state.get("validation_result")

        quality_score = None
        if validation and hasattr(validation, "quality_score"):
            quality_score = validation.quality_score

        logger.info(f"\n{'─'*60}")
        logger.info("📊 MÉTRICAS:")
        logger.info(f"  Cache hit: {cache_hit}")
        logger.info(f"  Fallback: {fallback}")
        logger.info(f"  Erros: {len(errors)}")
        if quality_score is not None:
            logger.info(f"  Quality score: {quality_score:.1f}/10")
        logger.info(f"{'─'*60}\n")

        return {
            "thread_id": thread_id,
            "response": response,
            "cache_hit": cache_hit,
            "fallback_triggered": fallback,
            "error_count": len(errors),
            "quality_score": quality_score,
        }

    except Exception as e:
        logger.error(f"Erro crítico no grafo: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Erro interno: {str(e)}")


# ─── Endpoints ───────────────────────────────────────────

@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/query", response_model=QueryResponse)
async def query_endpoint(payload: QueryRequest):
    if not payload.query.strip():
        raise HTTPException(status_code=400, detail="A query não pode estar vazia.")

    result = await run_query(
        query=payload.query,
        thread_id=payload.thread_id,
    )
    return QueryResponse(**result)
