"""
tools/weather_tool.py — Tool que faz request na API pública de clima (Open-Meteo).
Inclui: retry com exponential backoff, fallback, cache e geocoding via Open-Meteo.

API usada: https://open-meteo.com/ (100% gratuita, sem API key)
Geocoding: https://geocoding-api.open-meteo.com/
"""

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from langchain_core.tools import tool
from state import WeatherData
from utils.cache import weather_cache
from utils.logger import get_logger

logger = get_logger("WeatherTool")

# ─── Constantes ────────────────────────────────────────
GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
WEATHER_URL   = "https://api.open-meteo.com/v1/forecast"
TIMEOUT       = 10.0

WMO_CODES = {
    0: "Céu limpo", 1: "Principalmente limpo", 2: "Parcialmente nublado",
    3: "Nublado", 45: "Neblina", 48: "Neblina com geada",
    51: "Garoa leve", 53: "Garoa moderada", 55: "Garoa intensa",
    61: "Chuva leve", 63: "Chuva moderada", 65: "Chuva forte",
    71: "Neve leve", 73: "Neve moderada", 75: "Neve forte",
    80: "Pancadas de chuva leve", 81: "Pancadas de chuva moderada",
    82: "Pancadas de chuva forte", 95: "Trovoada", 99: "Trovoada com granizo",
}


# ─── Funções internas com retry ─────────────────────────

@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    retry=retry_if_exception_type((httpx.TimeoutException, httpx.ConnectError)),
    reraise=True
)
async def _geocode(city: str, country: str | None = None) -> tuple[float, float, str, str]:
    """Converte cidade em coordenadas via Open-Meteo Geocoding API."""
    query = f"{city},{country}" if country else city
    async with httpx.AsyncClient(timeout=TIMEOUT) as client:
        resp = await client.get(GEOCODING_URL, params={"name": query, "count": 1, "language": "pt"})
        resp.raise_for_status()
        data = resp.json()

    if not data.get("results"):
        raise ValueError(f"Cidade não encontrada: {city}")

    result = data["results"][0]
    return (
        result["latitude"],
        result["longitude"],
        result.get("name", city),
        result.get("country", country or ""),
    )


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    retry=retry_if_exception_type((httpx.TimeoutException, httpx.ConnectError)),
    reraise=True
)
async def _fetch_weather(lat: float, lon: float) -> dict:
    """Busca dados climáticos atuais e previsão de 3 dias."""
    params = {
        "latitude": lat,
        "longitude": lon,
        "current": [
            "temperature_2m", "apparent_temperature", "relative_humidity_2m",
            "wind_speed_10m", "weather_code", "uv_index"
        ],
        "daily": ["weather_code", "temperature_2m_max", "temperature_2m_min", "precipitation_sum"],
        "timezone": "auto",
        "forecast_days": 3,
    }
    async with httpx.AsyncClient(timeout=TIMEOUT) as client:
        resp = await client.get(WEATHER_URL, params=params)
        resp.raise_for_status()
        return resp.json()


# ─── Tool principal ──────────────────────────────────────

@tool
async def get_weather(city: str, country: str = "") -> WeatherData | dict:
    """
    Busca dados climáticos atuais e previsão para uma cidade.
    
    Args:
        city: Nome da cidade (ex: 'São Paulo', 'Paris', 'Tokyo')
        country: Código ou nome do país (opcional, melhora precisão)
    
    Returns:
        WeatherData com temperatura, umidade, vento, condição e previsão 3 dias.
    """
    cache_key = f"weather:{city}:{country}".lower()
    cached = weather_cache.get(cache_key)
    if cached:
        return cached

    try:
        logger.info(f"Buscando clima para: {city}, {country or 'sem país'}")
        lat, lon, resolved_city, resolved_country = await _geocode(city, country)
        raw = await _fetch_weather(lat, lon)

        current = raw["current"]
        daily   = raw.get("daily", {})

        forecast = []
        for i in range(min(3, len(daily.get("time", [])))):
            forecast.append({
                "date":     daily["time"][i],
                "max_c":    daily["temperature_2m_max"][i],
                "min_c":    daily["temperature_2m_min"][i],
                "rain_mm":  daily["precipitation_sum"][i],
                "condition": WMO_CODES.get(daily["weather_code"][i], "Desconhecido"),
            })

        result = WeatherData(
            city=resolved_city,
            country=resolved_country,
            temperature_c=current["temperature_2m"],
            feels_like_c=current["apparent_temperature"],
            humidity_percent=current["relative_humidity_2m"],
            wind_speed_kmh=current["wind_speed_10m"],
            condition=WMO_CODES.get(current["weather_code"], "Desconhecido"),
            uv_index=current.get("uv_index"),
            forecast_days=forecast,
        )

        weather_cache.set(cache_key, result)
        logger.info(f"Clima obtido: {result.temperature_c}°C, {result.condition}")
        return result

    except ValueError as e:
        # Fallback: retorna dados mockados para demo
        logger.warning(f"Fallback ativado para clima: {e}")
        fallback = WeatherData(
            city=city, country=country or "Desconhecido",
            temperature_c=22.0, feels_like_c=21.0, humidity_percent=65.0,
            wind_speed_kmh=15.0, condition="Dados indisponíveis (fallback)",
            uv_index=None, forecast_days=[]
        )
        return fallback

    except Exception as e:
        logger.error(f"Erro ao buscar clima após retries: {e}")
        raise
