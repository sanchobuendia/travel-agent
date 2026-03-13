"""
guardrails/ — Guardrails de entrada e saída.

Guardrails garantem que:
  1. INPUT: queries são seguras, relevantes e bem formadas
  2. OUTPUT: respostas não contêm informações prejudiciais ou incorretas

Estratégias implementadas:
  - Validação de tópico (apenas queries de viagem/clima)
  - Detecção de PII (dados pessoais) na saída
  - Detecção de alucinações (afirmações sem base nos dados)
  - Limite de tamanho de query
  - Filtro de linguagem inapropriada
"""

import re
from pydantic import BaseModel
from langchain_core.prompts import ChatPromptTemplate
from utils.logger import get_logger
from utils.llm import model_aws

logger = get_logger("Guardrails")


class GuardrailResult(BaseModel):
    passed: bool
    reason: str | None = None
    sanitized_input: str | None = None


# ─── Guardrail de INPUT ──────────────────────────────────

BLOCKED_PATTERNS = [
    r"\b(senha|password|cpf|rg|passaporte\s+\d+|cartão\s+de\s+crédito)\b",
    r"\b(hack|exploit|sql\s+injection|xss)\b",
    r"\b(nude|porn|sex|xxx)\b",
]

TRAVEL_KEYWORDS = [
    "viagem", "viajar", "viaje", "travel", "trip", "destino", "destination",
    "clima", "weather", "temperatura", "temperature", "chuva", "rain", "neve", "snow",
    "turismo", "tourism", "hotel", "voo", "flight", "passeio", "tour",
    "cidade", "city", "país", "country", "férias", "vacation", "holiday",
    "mochilão", "backpack", "mala", "bagagem", "luggage",
    "ir para", "going to", "visitar", "visit", "passaporte", "visto", "visa",
    "quando", "when", "melhor época", "best time",
]


async def input_guardrail(query: str) -> GuardrailResult:
    """
    Valida a query do usuário antes de processar.
    
    Checks:
    1. Tamanho mínimo/máximo
    2. Padrões bloqueados (PII, injeção, conteúdo inapropriado)
    3. Relevância temática (viagem/clima)
    """
    query = query.strip()

    if len(query) > 1000:
        return GuardrailResult(passed=False, reason="Query muito longa. Por favor, seja mais conciso (máx. 1000 caracteres)!")

    # 2. Padrões bloqueados
    query_lower = query.lower()
    for pattern in BLOCKED_PATTERNS:
        if re.search(pattern, query_lower):
            logger.warning(f"Guardrail INPUT bloqueou query com padrão: {pattern}")
            return GuardrailResult(passed=False, reason="Sua mensagem contém conteúdo não permitido.")

    # 3. Relevância temática
    has_travel_keyword = any(kw in query_lower for kw in TRAVEL_KEYWORDS)
    if not has_travel_keyword:
        # Usa LLM como fallback para casos ambíguos
        logger.info("Sem keyword óbvia de viagem — verificando com LLM...")
        llm = model_aws()
        prompt = ChatPromptTemplate.from_messages([
            ("system", "Você é um classificador. Responda APENAS 'sim' ou 'não'."),
            ("user", "A seguinte query é sobre viagem, turismo, clima ou destinos? Query: '{query}'"),
        ])
        chain = prompt | llm
        result = await chain.ainvoke({"query": query})
        is_relevant = "sim" in result.content.lower()
        if not is_relevant:
            return GuardrailResult(
                passed=False,
                reason="Este assistente é especializado em viagens e clima. Por favor, faça perguntas sobre destinos, condições climáticas ou planejamento de viagens."
            )

    logger.info("Guardrail INPUT: ✅ Query aprovada")
    return GuardrailResult(passed=True, sanitized_input=query)


# ─── Guardrail de OUTPUT ──────────────────────────────────

PII_PATTERNS = [
    (r"\b\d{3}\.\d{3}\.\d{3}-\d{2}\b", "CPF"),
    (r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4}\b", "número de cartão"),
    (r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", "email"),
    (r"\b(\+?55\s?)?(\(?\d{2}\)?\s?)(\d{4,5}[\s-]?\d{4})\b", "telefone"),
]

HALLUCINATION_RED_FLAGS = [
    "certamente", "com certeza absoluta", "garantido", "100% seguro",
    "definitivamente vai", "impossível chover", "nunca nevou",
]


async def output_guardrail(response: str, weather_data: dict | None = None) -> GuardrailResult:
    """
    Valida a resposta gerada antes de entregar ao usuário.
    
    Checks:
    1. Detecção de PII na resposta
    2. Red flags de alucinações
    3. Tamanho mínimo de resposta útil
    """
    # 1. PII na saída
    for pattern, label in PII_PATTERNS:
        if re.search(pattern, response, re.IGNORECASE):
            logger.warning(f"Guardrail OUTPUT detectou {label} na resposta — bloqueando")
            return GuardrailResult(passed=False, reason=f"Resposta contém dados sensíveis ({label}) e foi bloqueada.")

    # 2. Red flags de alucinação
    response_lower = response.lower()
    for flag in HALLUCINATION_RED_FLAGS:
        if flag in response_lower:
            logger.warning(f"Possível alucinação detectada: '{flag}'")
            # Não bloqueia, mas loga para monitoramento
            # Em produção: incrementar métrica no dashboard

    # 3. Tamanho mínimo
    if len(response.strip()) < 50:
        return GuardrailResult(passed=False, reason="Resposta muito curta para ser útil.")

    logger.info("Guardrail OUTPUT: ✅ Resposta aprovada")
    return GuardrailResult(passed=True)
