"""
state.py — Estado compartilhado entre todos os agentes do grafo.
Usa TypedDict para compatibilidade com LangGraph + Pydantic para validação.
"""

from typing import Annotated, Any
from typing_extensions import TypedDict
from pydantic import BaseModel, Field
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage


# ─────────────────────────────────────────────
# Modelos Pydantic para Structured Outputs
# ─────────────────────────────────────────────

class WeatherData(BaseModel):
    """Dados climáticos estruturados retornados pela tool de clima."""
    city: str
    country: str
    temperature_c: float
    feels_like_c: float
    humidity_percent: float
    wind_speed_kmh: float
    condition: str
    uv_index: float | None = None
    forecast_days: list[dict] = Field(default_factory=list)


class ComfortAnalysis(BaseModel):
    """Análise de conforto climático calculada pela tool Python."""
    comfort_score: float = Field(ge=0, le=10, description="Score de 0 a 10")
    comfort_label: str
    clothing_suggestion: str
    activity_suggestions: list[str]
    warnings: list[str] = Field(default_factory=list)


class RAGResult(BaseModel):
    """Resultado do agente RAG com multi-query."""
    queries_used: list[str]
    retrieved_chunks: list[str]
    travel_tips: str
    sources_count: int


class ValidationResult(BaseModel):
    """Resultado da validação final da resposta."""
    is_valid: bool
    quality_score: float = Field(ge=0, le=10)
    issues_found: list[str] = Field(default_factory=list)
    approved_for_delivery: bool


class RouterDecision(BaseModel):
    """Decisão de roteamento do agente root."""
    needs_weather: bool
    needs_rag: bool
    destination_city: str | None = None
    destination_country: str | None = None
    query_intent: str
    guardrail_passed: bool
    rejection_reason: str | None = None


# ─────────────────────────────────────────────
# Estado principal do grafo (GraphState)
# ─────────────────────────────────────────────

class GraphState(TypedDict):
    """
    Estado compartilhado entre todos os nós do LangGraph.
    
    - messages: histórico de mensagens (gerenciado pelo add_messages reducer)
    - Todos os outros campos são sobrescritos pelo último agente que escreveu
    """
    # Mensagens (usa reducer especial do LangGraph para append)
    messages: Annotated[list[BaseMessage], add_messages]

    # Input do usuário
    user_query: str

    # Decisão de roteamento
    router_decision: RouterDecision | None

    # Dados coletados pelas tools/agentes
    weather_data: WeatherData | None
    comfort_analysis: ComfortAnalysis | None
    rag_result: RAGResult | None

    # Respostas intermediárias
    raw_response: str | None       # resposta crua antes do refinamento
    refined_response: str | None   # resposta após refinamento

    # Validação
    validation_result: ValidationResult | None
    final_response: str | None     # resposta aprovada para o usuário

    # Controle de fluxo
    retry_count: int
    error_log: list[str]
    fallback_triggered: bool

    # Human-in-the-loop
    human_approved: bool | None    # None = aguardando, True/False = decisão

    # Cache hit
    cache_hit: bool
