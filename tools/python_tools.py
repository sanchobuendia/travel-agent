"""
tools/python_tools.py — Tools com lógica Python pura.
Demonstra como encapsular funções de negócio como LangChain Tools.

Inclui:
  - Análise de conforto climático (Heat Index, Wind Chill, etc.)
  - Conversão de unidades
  - Calculadora de melhor época para visitar
"""

import math
from langchain_core.tools import tool
from state import WeatherData, ComfortAnalysis
from utils.logger import get_logger

logger = get_logger("PythonTools")


# ─── Funções auxiliares de cálculo ───────────────────────

def _heat_index(temp_c: float, humidity: float) -> float:
    """
    Calcula o Heat Index (sensação térmica por calor + umidade).
    Fórmula de Rothfusz adaptada para Celsius.
    """
    t = temp_c * 9 / 5 + 32  # Celsius → Fahrenheit
    rh = humidity
    hi = (-42.379 + 2.04901523 * t + 10.14333127 * rh
          - 0.22475541 * t * rh - 0.00683783 * t ** 2
          - 0.05481717 * rh ** 2 + 0.00122874 * t ** 2 * rh
          + 0.00085282 * t * rh ** 2 - 0.00000199 * t ** 2 * rh ** 2)
    return (hi - 32) * 5 / 9  # Fahrenheit → Celsius


def _wind_chill(temp_c: float, wind_kmh: float) -> float:
    """
    Calcula Wind Chill (sensação de frio com vento).
    Fórmula da Environment Canada.
    """
    if temp_c > 10 or wind_kmh < 4.8:
        return temp_c
    v = wind_kmh ** 0.16
    return 13.12 + 0.6215 * temp_c - 11.37 * v + 0.3965 * temp_c * v


def _comfort_score(temp_c: float, humidity: float, wind_kmh: float) -> tuple[float, str]:
    """
    Calcula score de conforto de 0 a 10.
    Ideal: 20-24°C, 40-60% umidade, vento < 20 km/h
    """
    # Score de temperatura (ideal: 22°C)
    temp_score = max(0, 10 - abs(temp_c - 22) * 0.5)

    # Score de umidade (ideal: 50%)
    hum_score = max(0, 10 - abs(humidity - 50) * 0.1)

    # Score de vento (ideal: < 15 km/h)
    wind_score = max(0, 10 - max(0, wind_kmh - 15) * 0.3)

    score = (temp_score * 0.5 + hum_score * 0.3 + wind_score * 0.2)
    score = round(min(10, max(0, score)), 1)

    label = (
        "Muito desconfortável" if score < 3 else
        "Desconfortável"       if score < 5 else
        "Razoável"             if score < 6.5 else
        "Confortável"          if score < 8.5 else
        "Excelente"
    )
    return score, label


# ─── Tool principal ──────────────────────────────────────

@tool
def analyze_comfort(weather: dict) -> ComfortAnalysis:
    """
    Analisa o conforto climático baseado nos dados de clima.
    Calcula Heat Index, Wind Chill, score de conforto e sugestões.

    Args:
        weather: Dicionário com os dados do WeatherData (temperature_c, 
                 humidity_percent, wind_speed_kmh, condition, etc.)

    Returns:
        ComfortAnalysis com score, label, sugestão de roupas e atividades.
    """
    temp     = weather.get("temperature_c", 22.0)
    humidity = weather.get("humidity_percent", 50.0)
    wind     = weather.get("wind_speed_kmh", 10.0)
    uv       = weather.get("uv_index") or 0

    logger.info(f"Analisando conforto: {temp}°C, {humidity}% umidade, {wind} km/h vento")

    score, label = _comfort_score(temp, humidity, wind)
    warnings = []

    # Sensação térmica real
    if temp >= 27 and humidity >= 60:
        feels = _heat_index(temp, humidity)
        warnings.append(f"Heat Index elevado: sensação de {feels:.1f}°C com a umidade")
    elif temp <= 10 and wind >= 15:
        feels = _wind_chill(temp, wind)
        warnings.append(f"Wind Chill: sensação de {feels:.1f}°C com o vento")

    # Alertas UV
    if uv >= 8:
        warnings.append(f"UV muito alto ({uv:.0f}) — use protetor solar FPS 50+")
    elif uv >= 6:
        warnings.append(f"UV moderado-alto ({uv:.0f}) — recomendado protetor solar")

    # Alertas de umidade
    if humidity >= 85:
        warnings.append("Umidade muito alta — pode causar desconforto e sensação abafada")
    elif humidity <= 20:
        warnings.append("Ar muito seco — mantenha-se hidratado")

    # Sugestões de roupa
    if temp >= 28:
        clothing = "Roupas leves e respiráveis (algodão/linho). Chapéu e óculos de sol."
    elif temp >= 20:
        clothing = "Roupas leves. Leve uma camisa extra para variações do dia."
    elif temp >= 12:
        clothing = "Jaqueta leve ou moletom. Calças compridas à noite."
    elif temp >= 5:
        clothing = "Casaco, calça e camadas. Cachecol recomendado."
    else:
        clothing = "Casaco de inverno, luvas e gorro. Roupas em camadas essenciais."

    # Sugestões de atividades
    activities = []
    if score >= 7:
        activities = ["Passeios ao ar livre", "Turismo urbano", "Caminhadas", "Piquenique"]
    elif score >= 5:
        activities = ["Museus e atrações internas", "Passeios curtos", "Cafés e restaurantes"]
    else:
        if temp < 10:
            activities = ["Atividades internas", "Spas e termas", "Galerias de arte", "Teatro"]
        else:
            activities = ["Atividades internas", "Shopping", "Cinema", "Restaurantes"]

    return ComfortAnalysis(
        comfort_score=score,
        comfort_label=label,
        clothing_suggestion=clothing,
        activity_suggestions=activities,
        warnings=warnings,
    )


@tool
def convert_temperature(value: float, from_unit: str, to_unit: str) -> dict:
    """
    Converte temperatura entre Celsius, Fahrenheit e Kelvin.
    
    Args:
        value: Valor numérico da temperatura
        from_unit: Unidade origem ('C', 'F', ou 'K')
        to_unit: Unidade destino ('C', 'F', ou 'K')
    
    Returns:
        Dict com o valor convertido e a fórmula usada.
    """
    conversions = {
        ("C", "F"): (lambda c: c * 9/5 + 32,       "°C × 9/5 + 32"),
        ("C", "K"): (lambda c: c + 273.15,           "°C + 273.15"),
        ("F", "C"): (lambda f: (f - 32) * 5/9,       "(°F − 32) × 5/9"),
        ("F", "K"): (lambda f: (f - 32) * 5/9 + 273.15, "(°F − 32) × 5/9 + 273.15"),
        ("K", "C"): (lambda k: k - 273.15,            "K − 273.15"),
        ("K", "F"): (lambda k: (k - 273.15) * 9/5 + 32, "(K − 273.15) × 9/5 + 32"),
    }

    key = (from_unit.upper(), to_unit.upper())
    if from_unit.upper() == to_unit.upper():
        return {"result": value, "formula": "sem conversão necessária", "from": from_unit, "to": to_unit}

    if key not in conversions:
        raise ValueError(f"Conversão {from_unit} → {to_unit} não suportada. Use C, F ou K.")

    fn, formula = conversions[key]
    result = round(fn(value), 2)
    logger.info(f"Conversão: {value}°{from_unit} → {result}°{to_unit}")
    return {"result": result, "formula": formula, "from": from_unit, "to": to_unit}
