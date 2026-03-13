"""
agents/data_collector_agent.py — Agente coletor de dados.

Executa em paralelo (via fan-out no grafo):
  - Tool de clima (Open-Meteo API)
  - Tool de análise de conforto (Python pura)
  - MCP tool de informações do destino (via mcp.ClientSession)

Este agente usa langchain tools diretamente.
O resultado alimenta o agente de síntese.
"""

import json
import asyncio
import sys
import os
from langchain_core.messages import ToolMessage
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from state import GraphState, WeatherData
from tools.weather_tool import get_weather
from tools.python_tools import analyze_comfort
from utils.logger import get_logger

logger = get_logger("DataCollector")

# Caminho para o servidor MCP — relativo à raiz do projeto
MCP_SERVER_PATH = os.path.join(os.path.dirname(__file__), "..", "mcp_server", "travel_mcp.py")


async def _call_mcp_tool(destination: str) -> dict:
    """
    Chama o servidor MCP real via stdio_client.

    Fluxo:
      1. stdio_client inicia o processo travel_mcp.py como subprocess
      2. ClientSession inicializa o protocolo MCP (handshake)
      3. session.call_tool() chama a tool e aguarda resposta
      4. Processo é encerrado ao sair do context manager
    """
    logger.info(f"MCP: iniciando conexão para consultar '{destination}'")

    server_params = StdioServerParameters(
        command=sys.executable,           # mesmo python do ambiente atual
        args=[MCP_SERVER_PATH],           # script do servidor MCP
        env=None,                         # herda variáveis de ambiente do processo pai
    )

    try:
        async with stdio_client(server_params) as (read, write):
            logger.info("MCP: conexão stdio estabelecida")

            async with ClientSession(read, write) as session:
                await session.initialize()
                logger.info("MCP: sessão inicializada — chamando get_destination_info")

                result = await session.call_tool(
                    "get_destination_info",
                    {"destination": destination},
                )

                # result.content é uma lista de TextContent
                raw = result.content[0].text
                parsed = json.loads(raw)
                logger.info(f"MCP: resposta recebida — found={parsed.get('found')}")
                return parsed

    except Exception as e:
        logger.error(f"MCP falhou: {e}")
        # Fallback: retorna dicas genéricas para não travar o fluxo
        return {
            "found": False,
            "destination": destination,
            "error": str(e),
            "tips": ["Pesquise sobre vistos e vacinas necessárias", "Contrate seguro viagem"],
            "transport": "Verifique opções locais no destino",
            "currency": "Pesquise a moeda local antes de viajar",
        }


async def data_collector_agent(state: GraphState) -> dict:
    """
    Nó coletor de dados. Executa weather + MCP em paralelo.
    """
    decision = state.get("router_decision")
    if not decision:
        return {}

    city    = decision.destination_city or ""
    country = decision.destination_country or ""

    # ── Funções internas de coleta ───────────────────────

    async def fetch_weather():
        if not city:
            logger.info("Sem cidade identificada — pulando weather tool")
            return None
        try:
            logger.info(f"Chamando weather tool para '{city}', '{country}'")
            result = await get_weather.ainvoke({"city": city, "country": country})
            return result
        except Exception as e:
            logger.error(f"Weather tool falhou: {e}")
            return None

    async def fetch_mcp():
        if not city:
            logger.info("Sem cidade identificada — pulando MCP tool")
            return None
        return await _call_mcp_tool(city)

    # ── Execução paralela: weather + MCP ────────────────
    logger.info("Iniciando coleta paralela: weather + MCP")
    weather_result, mcp_result = await asyncio.gather(
        fetch_weather(),
        fetch_mcp(),
        return_exceptions=False,
    )
    logger.info("Coleta paralela concluída")

    updates = {}

    # ── Processa resultado do clima ──────────────────────
    if weather_result and isinstance(weather_result, WeatherData):
        updates["weather_data"] = weather_result
        logger.info(f"Weather: {weather_result.temperature_c}°C, {weather_result.condition}")

        try:
            logger.info("Calculando análise de conforto climático...")
            comfort = analyze_comfort.invoke({"weather": weather_result.model_dump()})
            updates["comfort_analysis"] = comfort
            logger.info(f"Conforto: {comfort.comfort_score}/10 ({comfort.comfort_label})")
        except Exception as e:
            logger.error(f"Análise de conforto falhou: {e}")

    elif weather_result is None and city:
        logger.warning("Weather não retornou resultado — fallback triggered")
        updates["fallback_triggered"] = True

    # ── Armazena resultado MCP no estado ─────────────────
    if mcp_result:
        logger.info(f"MCP: armazenando resultado no estado (found={mcp_result.get('found')})")
        updates["messages"] = [
            ToolMessage(
                content=json.dumps(mcp_result, ensure_ascii=False),
                tool_call_id="mcp_destination_info",
                name="mcp_get_destination_info",
            )
        ]

    return updates