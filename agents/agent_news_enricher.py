from __future__ import annotations

from typing import Any, Dict, List

import os
from datetime import datetime, timedelta

from dotenv import load_dotenv
from ddgs import DDGS
from langchain_ollama import OllamaLLM


load_dotenv()


def _get_ollama_model() -> OllamaLLM:
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    model = os.getenv("OLLAMA_MODEL", "qwen3:8b")
    return OllamaLLM(base_url=base_url, model=model)


def _build_search_query(analysis_output: Dict[str, Any], query_struct: Dict[str, Any]) -> str:
    blockchain = query_struct.get("blockchain") or ""
    token = query_struct.get("token") or "RWA"
    analysis_type = query_struct.get("analysis_type") or "rwa_overview"

    base_terms = [token, blockchain, "RWA", "on-chain"]
    extra = []
    if "volume" in str(analysis_type):
        extra.append("trading volume")
    if "fees" in str(analysis_type):
        extra.append("fees")
    if "active_wallets" in str(analysis_output.get("kpis", "")):
        extra.append("adoption users wallets")

    terms = " ".join(t for t in base_terms + extra if t)
    return terms.strip() or "RWA token blockchain news"


def _search_news(query: str, max_results: int = 5) -> List[Dict[str, str]]:
    results: List[Dict[str, str]] = []
    # Filtro aproximado a noticias recientes (~último mes)
    min_date = datetime.utcnow() - timedelta(days=30)

    with DDGS() as ddgs:
        for r in ddgs.news(query, max_results=max_results):
            title = r.get("title") or ""
            url = r.get("url") or ""
            # algunos resultados incluyen fecha en 'date' o 'published'
            summary = r.get("body") or r.get("excerpt") or ""
            if not (title and url):
                continue
            results.append(
                {
                    "title": title,
                    "url": url,
                    "summary": summary,
                }
            )
    return results


def _build_enrichment_prompt(
    analysis_output: Dict[str, Any],
    query_struct: Dict[str, Any],
    news_list: List[Dict[str, str]],
) -> str:
    return f"""
Eres un analista que combina datos on-chain con noticias off-chain para tokens RWA.

Contexto de análisis on-chain:
- Pregunta del usuario: {query_struct.get("question")}
- Blockchain: {query_struct.get("blockchain")}
- Token: {query_struct.get("token")}
- Rango temporal: {query_struct.get("time_range")}
- Tipo de análisis: {query_struct.get("analysis_type")}

KPIs calculados (JSON):
{analysis_output.get("kpis")}

Anomalías detectadas (JSON):
{analysis_output.get("anomalies")}

Análisis narrativo on-chain:
{analysis_output.get("narrative")}

Noticias relevantes encontradas:
{news_list}

Escribe un texto narrativo de 10-15 líneas que:
- Conecte las principales noticias con lo que se observa en los datos on-chain.
- Destaque si las subidas/bajadas de volumen, cambios en wallets activas o fees parecen correlacionarse con anuncios, listados, regulaciones u otros eventos.
- Señale de forma prudente las hipótesis (usa expresiones como "podría estar relacionado con", "es posible que").
- Mantenga un tono analítico y neutral.

Responde solo con el texto del análisis enriquecido, sin listas ni numeraciones.
""".strip()


def run_agent(analysis_output: Dict[str, Any], query_struct: Dict[str, Any]) -> Dict[str, Any]:
    """
    Busca noticias recientes relacionadas con el token/blockchain y
    genera una narrativa enriquecida combinando on-chain y off-chain.
    """
    search_query = _build_search_query(analysis_output, query_struct)
    news_list = _search_news(search_query, max_results=5)

    llm = _get_ollama_model()
    prompt = _build_enrichment_prompt(analysis_output, query_struct, news_list)
    enriched_narrative = llm.invoke(prompt)

    return {
        "enriched_narrative": str(enriched_narrative),
        "news_list": news_list,
    }


__all__ = ["run_agent"]

