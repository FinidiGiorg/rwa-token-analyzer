from typing import Any, Dict, Optional
import os
import json

from dotenv import load_dotenv
from langchain_ollama import OllamaLLM

load_dotenv()


def _get_ollama_model() -> OllamaLLM:
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    model = os.getenv("OLLAMA_MODEL", "qwen3:8b")
    return OllamaLLM(base_url=base_url, model=model)


_PROMPT_TEMPLATE = """
Eres un asistente experto en análisis de datos on-chain de tokens RWA.

Recibirás una pregunta en lenguaje natural del usuario relacionada con análisis de tokens RWA.
Debes extraer y devolver, en formato JSON estricto, los siguientes campos:

- question: la pregunta original (string)
- blockchain: el nombre de la blockchain objetivo en minúsculas (por ejemplo: "xrpl", "ethereum"), o null si no está claro
- token: el símbolo o nombre del token objetivo, o null si no se especifica
- time_range: un descriptor de rango temporal normalizado (por ejemplo: "this_week", "last_7_days", "last_30_days"), o null si no puede inferirse
- analysis_type: tipo principal de análisis (por ejemplo: "volume_trend", "fees_and_volume", "active_wallets", "rwa_overview")

Responde SOLO con un JSON válido, sin texto adicional, sin markdown, sin bloques de código.

Ejemplo:
{{
  "question": "Analyze RWA tokens on XRPL this week",
  "blockchain": "xrpl",
  "token": null,
  "time_range": "this_week",
  "analysis_type": "rwa_overview"
}}

Pregunta del usuario:
\"\"\"{question}\"\"\"
"""


def run_agent(question: str) -> Dict[str, Optional[str]]:
    llm = _get_ollama_model()
    prompt = _PROMPT_TEMPLATE.format(question=question)
    raw_response = llm.invoke(prompt)

    # Limpiar posibles bloques markdown del modelo
    clean = raw_response.strip()
    if clean.startswith("```"):
        clean = clean.split("```")[1]
        if clean.startswith("json"):
            clean = clean[4:]
    clean = clean.strip()

    try:
        parsed: Dict[str, Any] = json.loads(clean)
    except json.JSONDecodeError:
        return {
            "question": question,
            "blockchain": "xrpl",
            "token": None,
            "time_range": "last_7_days",
            "analysis_type": "rwa_overview",
        }

    def _str(key: str) -> Optional[str]:
        value = parsed.get(key)
        if value is None:
            return None
        return str(value).strip() or None

    return {
        "question": _str("question") or question,
        "blockchain": _str("blockchain"),
        "token": _str("token"),
        "time_range": _str("time_range"),
        "analysis_type": _str("analysis_type"),
    }


__all__ = ["run_agent"]