"""
mcp_server/travel_mcp.py — Servidor MCP local para base de conhecimento de viagens.
"""

import json
import sys
import asyncio
import logging
import time
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp import types

# ─── Logger ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] MCP → %(message)s",
    datefmt="%H:%M:%S",
    stream=sys.stderr,
)
logger = logging.getLogger("TravelMCP")

def log_request(tool: str, arguments: dict):
    """Loga a entrada de uma requisição."""
    logger.info("─" * 50)
    logger.info(f"📥 REQUISIÇÃO RECEBIDA")
    logger.info(f"   Tool     : {tool}")
    logger.info(f"   Arguments: {json.dumps(arguments, ensure_ascii=False)}")

def log_response(tool: str, result: dict, elapsed_ms: float):
    """Loga a saída de uma requisição."""
    found = result.get("found", "n/a")
    status = "✅ encontrado" if found is True else "⚠️  não encontrado" if found is False else "✅ ok"
    logger.info(f"📤 RESPOSTA ENVIADA")
    logger.info(f"   Tool    : {tool}")
    logger.info(f"   Status  : {status}")
    logger.info(f"   Tempo   : {elapsed_ms:.1f}ms")
    logger.info("─" * 50)

app = Server("travel-knowledge-mcp")

# ─── Base de conhecimento ─────────────────────────────────────────────────────
TRAVEL_KB = {
    "paris": {
        "best_months": ["Abril", "Maio", "Setembro", "Outubro"],
        "avoid_months": ["Julho", "Agosto"],
        "currency": "Euro (EUR)",
        "language": "Francês (inglês aceito em turismo)",
        "emergency": "112",
        "transport": "Metrô (passes diários disponíveis), RER para aeroportos",
        "tips": [
            "Visite o Louvre às terças pela manhã para menos filas",
            "Cartão Paris Museum Pass vale a pena para múltiplas atrações",
            "Gorjeta não é obrigatória na França, mas é apreciada",
            "Museus nacionais são gratuitos no primeiro domingo do mês",
        ],
        "neighborhoods": ["Marais (bohemio)", "Montmartre (artístico)", "Saint-Germain (elegante)"],
    },
    "tokyo": {
        "best_months": ["Março", "Abril", "Outubro", "Novembro"],
        "avoid_months": ["Julho", "Agosto"],
        "currency": "Iene Japonês (JPY)",
        "language": "Japonês (inglês limitado fora do turismo)",
        "emergency": "110 (polícia), 119 (bombeiros/ambulância)",
        "transport": "JR Pass para turistas, IC Card (Suica/Pasmo) para transporte local",
        "tips": [
            "Retire dinheiro nos caixas do 7-Eleven e Lawson (aceitam cartões internacionais)",
            "Evite comer caminhando — é considerado rude",
            "Trem bala (Shinkansen) é a melhor forma de viajar entre cidades",
            "Reserve restaurantes famosos com antecedência — filas enormes",
        ],
        "neighborhoods": ["Shibuya (jovem)", "Asakusa (tradicional)", "Shinjuku (agitado)"],
    },
    "new york": {
        "best_months": ["Setembro", "Outubro", "Abril", "Maio"],
        "avoid_months": ["Janeiro", "Fevereiro"],
        "currency": "Dólar Americano (USD)",
        "language": "Inglês (cidade muito multilíngue)",
        "emergency": "911",
        "transport": "Metrô 24h (MetroCard), táxi/Uber disponíveis",
        "tips": [
            "CityPASS ou NY Pass para múltiplas atrações com desconto",
            "Times Square é lindo mas evite restaurantes da área — caros e ruins",
            "Gorjeta de 18-20% é praticamente obrigatória em restaurantes",
            "Compre ingresso antecipado para Statue of Liberty e Empire State",
        ],
        "neighborhoods": ["Manhattan", "Brooklyn (hipster)", "Queens (diversidade culinária)"],
    },
    "são paulo": {
        "best_months": ["Maio", "Junho", "Julho", "Agosto"],
        "avoid_months": ["Janeiro", "Fevereiro"],
        "currency": "Real Brasileiro (BRL)",
        "language": "Português",
        "emergency": "190 (polícia), 192 (SAMU), 193 (bombeiros)",
        "transport": "Metrô + CPTM (eficiente), Uber amplamente disponível",
        "tips": [
            "Vila Madalena e Pinheiros são ótimos para bares e gastronomia",
            "Mercadão Municipal (Mercado Central) — visita obrigatória",
            "Paulistanos valorizam pontualidade em reuniões de negócios",
            "Use aplicativo de transporte à noite por segurança",
        ],
        "neighborhoods": ["Jardins (sofisticado)", "Vila Madalena (boêmio)", "Liberdade (japonês)"],
    },
}

GENERIC_TIPS = [
    "Sempre contrate seguro viagem antes de embarcar",
    "Guarde cópias digitais de documentos importantes na nuvem",
    "Informe seu banco sobre a viagem para evitar bloqueio do cartão",
    "Baixe mapas offline do Google Maps antes de sair",
    "Respeite as leis e costumes locais — pesquise antes de viajar",
]


# ─── Tools MCP ────────────────────────────────────────────────────────────────

@app.list_tools()
async def list_tools() -> list[types.Tool]:
    logger.info("🔍 list_tools() chamado — cliente consultando ferramentas disponíveis")
    return [
        types.Tool(
            name="get_destination_info",
            description="Retorna informações detalhadas sobre um destino de viagem: melhor época, dicas, transporte, moeda.",
            inputSchema={
                "type": "object",
                "properties": {
                    "destination": {"type": "string", "description": "Nome da cidade destino"},
                },
                "required": ["destination"],
            },
        ),
        types.Tool(
            name="get_travel_checklist",
            description="Retorna um checklist de preparação para viagem personalizado.",
            inputSchema={
                "type": "object",
                "properties": {
                    "destination": {"type": "string"},
                    "duration_days": {"type": "integer", "description": "Duração da viagem em dias"},
                    "climate": {"type": "string", "description": "Clima esperado: frio, quente, chuvoso, temperado"},
                },
                "required": ["destination", "duration_days"],
            },
        ),
    ]


@app.call_tool()
async def call_tool(name: str, arguments: dict) -> list[types.TextContent]:
    start = time.perf_counter()
    log_request(name, arguments)

    try:
        if name == "get_destination_info":
            dest = arguments["destination"].lower().strip()
            info = None
            for key in TRAVEL_KB:
                if key in dest or dest in key:
                    info = TRAVEL_KB[key]
                    break

            if info:
                result = {"destination": arguments["destination"], "found": True, **info, "generic_tips": GENERIC_TIPS[:3]}
            else:
                logger.warning(f"   ⚠️  Destino '{dest}' não encontrado na base — usando dicas genéricas")
                result = {
                    "destination": arguments["destination"],
                    "found": False,
                    "message": "Destino não encontrado na base local. Dicas genéricas abaixo.",
                    "generic_tips": GENERIC_TIPS,
                }

            elapsed = (time.perf_counter() - start) * 1000
            log_response(name, result, elapsed)
            return [types.TextContent(type="text", text=json.dumps(result, ensure_ascii=False, indent=2))]

        elif name == "get_travel_checklist":
            dest    = arguments.get("destination", "destino")
            days    = arguments.get("duration_days", 7)
            climate = arguments.get("climate", "temperado")

            checklist = {
                "destination": dest,
                "duration_days": days,
                "documents": ["Passaporte válido (6+ meses)", "Visto se necessário", "Seguro viagem", "Cartão de vacinação"],
                "money": ["Cartão de crédito internacional", f"Moeda local ({days * 50} USD equivalente sugerido)", "Cartão backup"],
                "health": ["Medicamentos pessoais", "Kit primeiros socorros básico", "Protetor solar" if climate in ["quente", "temperado"] else ""],
                "tech": ["Adaptador de tomada universal", "Power bank", "Câmera/smartphone carregado", "Fones de ouvido"],
                "clothing_count": {
                    "tops": max(3, days // 2),
                    "bottoms": max(2, days // 3),
                    "underwear": days + 1,
                    "shoes": 2 if days <= 7 else 3,
                },
            }

            if climate == "frio":
                checklist["extra_clothing"] = ["Casaco de inverno", "Luvas", "Gorro", "Cachecol", "Roupas térmicas"]
            elif climate == "chuvoso":
                checklist["extra_clothing"] = ["Capa de chuva", "Guarda-chuva compacto", "Botas impermeáveis"]

            elapsed = (time.perf_counter() - start) * 1000
            log_response(name, checklist, elapsed)
            return [types.TextContent(type="text", text=json.dumps(checklist, ensure_ascii=False, indent=2))]

        # tool não encontrada
        logger.error(f"❌ Tool '{name}' não existe")
        return [types.TextContent(type="text", text=json.dumps({"error": f"Tool '{name}' não encontrada"}))]

    except Exception as e:
        elapsed = (time.perf_counter() - start) * 1000
        logger.error(f"💥 ERRO na tool '{name}' após {elapsed:.1f}ms: {e}", exc_info=True)
        return [types.TextContent(type="text", text=json.dumps({"error": str(e)}))]


# ─── Entry point ──────────────────────────────────────────────────────────────

async def main():
    logger.info("=" * 50)
    logger.info("🚀 Servidor MCP 'travel-knowledge-mcp' iniciando...")
    logger.info(f"   Destinos carregados : {len(TRAVEL_KB)} ({', '.join(TRAVEL_KB.keys())})")
    logger.info(f"   Tools disponíveis   : get_destination_info, get_travel_checklist")
    logger.info("   Aguardando conexões via stdio...")
    logger.info("=" * 50)

    try:
        async with stdio_server() as streams:
            logger.info("🔗 Conexão stdio estabelecida — servidor pronto")
            await app.run(streams[0], streams[1], app.create_initialization_options())
    except Exception as e:
        logger.error(f"💥 Erro fatal: {e}", exc_info=True)
        sys.exit(1)
    finally:
        logger.info("🛑 Servidor MCP encerrado.")


if __name__ == "__main__":
    asyncio.run(main())