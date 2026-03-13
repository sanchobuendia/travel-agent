"""
agents/synthesis_agent.py — Agente sintetizador de dados coletados.
agents/refinement_agent.py — Agente de refinamento da resposta.

O agente de síntese combina:
  - Dados climáticos (WeatherData)
  - Análise de conforto (ComfortAnalysis)
  - Dicas RAG (RAGResult)
  - Informações do MCP
  Em uma resposta coerente e completa.

O agente de refinamento:
  - Melhora tom, clareza e formatação
  - Mantém o idioma da pergunta do usuário
  - Garante que a resposta seja acionável e amigável
"""

import json
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import AIMessage, ToolMessage
from state import GraphState
from utils.logger import get_logger
from utils.llm import model_aws

logger = get_logger("SynthesisAgent")
logger_ref = get_logger("RefinementAgent")


# ─── Agente de Síntese ───────────────────────────────────

SYNTHESIS_PROMPT = """Você é um assistente especialista em viagens e clima.
                    Combine as informações abaixo em uma resposta clara e útil para o usuário.

                    Dados disponíveis:
                    {data_summary}

                    Pergunta do usuário: {user_query}

                    Instruções:
                    - Responda no mesmo idioma da pergunta do usuário
                    - Seja objetivo mas completo
                    - Use emojis moderadamente para tornar a resposta mais visual
                    - Organize em seções se houver múltiplos tópicos
                    - Sempre termine com 1 dica prática acionável
                    - Se faltar dados, seja transparente sobre isso"""


async def synthesis_agent(state: GraphState) -> dict:
    """
    Combina todos os dados coletados em uma resposta coerente (raw_response).
    """
    logger.info("Sintetizando dados coletados...")

    weather  = state.get("weather_data")
    comfort  = state.get("comfort_analysis")
    rag      = state.get("rag_result")
    query    = state.get("user_query", "")

    # ── Monta sumário dos dados disponíveis ──────────────
    data_parts = []

    if weather:
        data_parts.append(f"""
                        🌡️ CLIMA ATUAL ({weather.city}, {weather.country}):
                        - Temperatura: {weather.temperature_c}°C (sensação: {weather.feels_like_c}°C)
                        - Umidade: {weather.humidity_percent}%
                        - Vento: {weather.wind_speed_kmh} km/h
                        - Condição: {weather.condition}
                        {f'- UV Index: {weather.uv_index}' if weather.uv_index else ''}
                        """)

        if weather.forecast_days:
            forecast_str = "\n".join([
                f"  • {d['date']}: {d['condition']} | {d['min_c']}°C–{d['max_c']}°C | Chuva: {d['rain_mm']}mm"
                for d in weather.forecast_days
            ])
            data_parts.append(f"📅 PREVISÃO 3 DIAS:\n{forecast_str}")

    if comfort:
        data_parts.append(f"""
                        🎯 ANÁLISE DE CONFORTO:
                        - Score: {comfort.comfort_score}/10 ({comfort.comfort_label})
                        - Roupas sugeridas: {comfort.clothing_suggestion}
                        - Atividades ideais: {', '.join(comfort.activity_suggestions[:3])}
                        {('- ⚠️ Alertas: ' + ' | '.join(comfort.warnings)) if comfort.warnings else ''}
                        """)

        if rag and rag.travel_tips:
            data_parts.append(f"""
                                📚 DICAS DE VIAGEM:
                                {rag.travel_tips}
                                """)

    # Pega dados MCP do histórico de mensagens
    for msg in state.get("messages", []):
        if isinstance(msg, ToolMessage) and msg.name == "mcp_get_destination_info":
            try:
                mcp_data = json.loads(msg.content)
                if mcp_data.get("found") and mcp_data.get("tips"):
                    tips_str = "\n".join([f"  • {t}" for t in mcp_data["tips"][:3]])
                    data_parts.append(f"""
                                        🗺️ INFORMAÇÕES DO DESTINO (MCP):
                                        {tips_str}
                                        - Transporte: {mcp_data.get('transport', 'N/A')}
                                        - Moeda: {mcp_data.get('currency', 'N/A')}
                                        - Melhor época: {', '.join(mcp_data.get('best_months', [])) or 'N/A'}
                                        """)
            except Exception:
                pass

    if not data_parts:
        return {
            "raw_response": "Não consegui coletar dados suficientes para responder. Por favor, especifique a cidade de destino.",
            "fallback_triggered": True,
        }

    data_summary = "\n".join(data_parts)
    llm = model_aws()
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYNTHESIS_PROMPT),
        ("user", "{user_query}"),
    ])
    chain = prompt | llm | StrOutputParser()

    raw_response = await chain.ainvoke({
        "data_summary": data_summary,
        "user_query": query,
    })

    logger.info(f"Síntese concluída ({len(raw_response)} chars)")
    return {
        "raw_response": raw_response,
        "messages": [AIMessage(content=raw_response, name="synthesis_agent")],
    }


# ─── Agente de Refinamento ───────────────────────────────

REFINEMENT_PROMPT = """Você é um editor especialista em comunicação clara e amigável.

                        Refine a resposta abaixo mantendo todas as informações, mas melhorando:
                        1. Tom: caloroso, profissional e encorajador
                        2. Clareza: elimine redundâncias e jargões desnecessários
                        3. Estrutura: use formatação clara (títulos, bullets) se ajudar
                        4. Completude: a resposta está completa? Falta algo óbvio?
                        5. Call-to-action: termine com algo que o usuário pode fazer agora

                        RESPOSTA ORIGINAL:
                        {raw_response}

                        PERGUNTA ORIGINAL DO USUÁRIO:
                        {user_query}

                        Retorne APENAS a resposta refinada, sem comentários sobre o que você mudou."""


async def refinement_agent(state: GraphState) -> dict:
    """
    Refina a resposta bruta para melhor qualidade e experiência do usuário.
    """
    raw = state.get("raw_response", "")
    query = state.get("user_query", "")

    if not raw:
        logger_ref.warning("Sem raw_response para refinar")
        return {}

    logger_ref.info("Refinando resposta...")

    try:
        llm = model_aws()
        prompt = ChatPromptTemplate.from_messages([
            ("system", REFINEMENT_PROMPT),
        ])
        chain = prompt | llm | StrOutputParser()
        refined = await chain.ainvoke({"raw_response": raw, "user_query": query})

        logger_ref.info(f"Refinamento concluído ({len(raw)} → {len(refined)} chars)")
        return {
            "refined_response": refined,
            "messages": [AIMessage(content=refined, name="refinement_agent")],
        }

    except Exception as e:
        logger_ref.error(f"Refinamento falhou: {e} — usando raw_response")
        return {
            "refined_response": raw,
            "fallback_triggered": True,
            "error_log": state.get("error_log", []) + [f"Refinement error: {e}"],
        }
