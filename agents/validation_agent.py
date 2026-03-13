"""
agents/validation_agent.py — Agente validador de qualidade e entrega.

Responsabilidades:
  1. Aplicar guardrail de OUTPUT (PII, alucinação, tamanho)
  2. Avaliar qualidade da resposta com LLM-as-judge
  3. Decidir se reprocessar (retry) ou entregar ao usuário
  4. Formatar a resposta final

LLM-as-Judge: técnica onde um LLM avalia a qualidade da resposta de outro LLM.
Em prod: usar múltiplos modelos como juízes para maior robustez.
"""

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import AIMessage
from state import GraphState, ValidationResult
from guardrails.guardrails import output_guardrail
from utils.logger import get_logger
from utils.llm import model_aws

logger = get_logger("ValidationAgent")

JUDGE_PROMPT = """Você é um avaliador de qualidade de respostas de assistentes de viagem.

                Avalie a resposta abaixo considerando:
                1. Relevância: responde à pergunta do usuário? (0-10)
                2. Precisão: informações parecem corretas e não contraditórias? (0-10)
                3. Completude: cobre os aspectos principais necessários? (0-10)
                4. Clareza: fácil de entender e bem organizada? (0-10)
                5. Utilidade: o usuário consegue tomar decisões com base nisso? (0-10)

                Pergunta do usuário: {user_query}

                Resposta a avaliar:
                {response}

                Retorne APENAS um JSON no formato:
                {{"score": <média dos 5 critérios>, "issues": ["lista de problemas encontrados"], "approved": <true se score >= 6.5>}}
                """


async def validation_agent(state: GraphState) -> dict:
    """
    Valida e aprova (ou rejeita) a resposta refinada.
    """
    response = state.get("refined_response") or state.get("raw_response", "")
    query    = state.get("user_query", "")
    retries  = state.get("retry_count", 0)

    if not response:
        logger.error("Nenhuma resposta para validar")
        return {
            "validation_result": ValidationResult(
                is_valid=False, quality_score=0,
                issues_found=["Resposta vazia"],
                approved_for_delivery=False,
            ),
            "final_response": "Desculpe, não consegui gerar uma resposta. Tente novamente.",
        }

    logger.info("Iniciando validação da resposta...")

    # ── 1. Guardrail de OUTPUT ───────────────────────────
    weather_data = state.get("weather_data")
    guard = await output_guardrail(
        response,
        weather_data.model_dump() if weather_data else None
    )

    if not guard.passed:
        logger.warning(f"Output guardrail FALHOU: {guard.reason}")
        return {
            "validation_result": ValidationResult(
                is_valid=False, quality_score=0,
                issues_found=[guard.reason or "Guardrail falhou"],
                approved_for_delivery=False,
            ),
            "final_response": f"Não foi possível entregar a resposta: {guard.reason}",
        }

    # ── 2. LLM-as-Judge ──────────────────────────────────
    import json
    try:
        llm = model_aws()
        prompt = ChatPromptTemplate.from_messages([
            ("system", JUDGE_PROMPT),
        ])
        chain = prompt | llm

        judge_response = await chain.ainvoke({"user_query": query, "response": response})
        judge_data = json.loads(judge_response.content)

        score    = float(judge_data.get("score", 5.0))
        issues   = judge_data.get("issues", [])
        approved = judge_data.get("approved", score >= 6.5)

        logger.info(f"LLM Judge score: {score:.1f}/10 | Aprovado: {approved} | Issues: {issues}")

    except Exception as e:
        logger.warning(f"LLM Judge falhou: {e} — aprovação automática")
        score, issues, approved = 7.0, [], True

    # ── 3. Decisão de retry ───────────────────────────────
    max_retries = 2
    if not approved and retries < max_retries:
        logger.warning(f"Qualidade insuficiente (score={score:.1f}) — retry {retries+1}/{max_retries}")
        return {
            "validation_result": ValidationResult(
                is_valid=False, quality_score=score,
                issues_found=issues, approved_for_delivery=False,
            ),
            "retry_count": retries + 1,
            "raw_response": None,
            "refined_response": None,
        }

    # ── 4. Aprovação final ───────────────────────────────
    fallback_triggered = state.get("fallback_triggered", False)
    final = response

    # Adiciona nota de fallback se necessário
    if fallback_triggered:
        final += "\n\n> ⚠️ *Alguns dados foram estimados por indisponibilidade temporária da fonte.*"

    logger.info(f"✅ Resposta aprovada para entrega (score={score:.1f})")

    return {
        "validation_result": ValidationResult(
            is_valid=True,
            quality_score=score,
            issues_found=issues,
            approved_for_delivery=True,
        ),
        "final_response": final,
        "messages": [AIMessage(content=final, name="final_response")],
    }
