from __future__ import annotations

from typing import Any, Dict
import os

from dotenv import load_dotenv
import pandas as pd

from agents import (
    agent_query_builder,
    agent_xrpl_extractor,
    agent_data_quality,
    agent_data_analyst,
    agent_news_enricher,
)

load_dotenv()


def run_pipeline(question: str) -> Dict[str, Any]:
    results: Dict[str, Any] = {"question": question}

    # Agent 1: Query Builder
    print("Running Agent 1 (Query Builder)...")
    query_struct = agent_query_builder.run_agent(question)
    results["query_struct"] = query_struct

    # Agent 2: XRPL Extractor
    try:
        print("Running Agent 2 (XRPL Extractor)...")
        df: pd.DataFrame = agent_xrpl_extractor.run_agent(query_struct)
        results["raw_dataframe"] = df
    except agent_xrpl_extractor.XRPLQueryError as e:
        print(f"Error en Agent 2 (XRPL Extractor): {e}")
        results["error"] = f"XRPL extractor failed: {e}"
        return results

    # Agent 3: Data Quality
    try:
        print("Running Agent 3 (Data Quality)...")
        clean_df, quality_score, quality_report = agent_data_quality.run_agent(df)
        results["clean_dataframe"] = clean_df
        results["quality_score"] = quality_score
        results["quality_report"] = quality_report
    except agent_data_quality.DataQualityError as e:
        print(f"Data quality too low, stopping pipeline: {e}")
        results["clean_dataframe"] = df
        results["quality_score"] = 0
        results["quality_report"] = str(e)
        results["error"] = "Data quality too low, pipeline stopped."
        return results
    except Exception as e:
        print(f"Unexpected error in Agent 3: {e}")
        results["error"] = f"Data quality agent failed: {e}"
        return results

    # Agent 4: Data Analyst
    try:
        print("Running Agent 4 (Data Analyst)...")
        analysis_output = agent_data_analyst.run_agent(clean_df, query_struct)
        results["analysis_output"] = analysis_output
    except Exception as e:
        print(f"Unexpected error in Agent 4: {e}")
        results["error"] = f"Data analyst agent failed: {e}"
        return results

    # Agent 5: News Enricher
    try:
        print("Running Agent 5 (News Enricher)...")
        news_output = agent_news_enricher.run_agent(analysis_output, query_struct)
        results["news_output"] = news_output
    except Exception as e:
        print(f"Unexpected error in Agent 5: {e}")
        results["error"] = f"News enricher agent failed: {e}"
        return results

    return results


def main() -> None:
    question = os.getenv("RWA_DEFAULT_QUESTION")
    if not question:
        question = input("Introduce tu pregunta sobre tokens RWA: ")

    results = run_pipeline(question)
    print("Pipeline terminado.")
    if "error" in results:
        print(f"Estado final con error: {results['error']}")
    else:
        print(f"Calidad de datos: {results.get('quality_score')}")
        for kpi in results.get("analysis_output", {}).get("kpis", []):
            print(f" - {kpi.get('name')}: {kpi.get('value')} {kpi.get('unit')}")
        for news in results.get("news_output", {}).get("news_list", []):
            print(f" - {news.get('title')} ({news.get('url')})")


if __name__ == "__main__":
    main()