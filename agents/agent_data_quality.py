from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple

import os
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from langchain_ollama import OllamaLLM


load_dotenv()


class DataQualityError(RuntimeError):
    """Error que indica que la calidad de los datos es demasiado baja para continuar."""


@dataclass
class DataQualityResult:
    dataframe: pd.DataFrame
    quality_score: int
    quality_report: str


def _get_ollama_model() -> OllamaLLM:
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    model = os.getenv("OLLAMA_MODEL", "qwen3:8b")
    return OllamaLLM(base_url=base_url, model=model)


def _compute_quality_metrics(df: pd.DataFrame) -> Dict[str, Any]:
    row_count = len(df)
    col_count = len(df.columns)

    nulls_per_col = df.isna().sum().to_dict()
    null_ratio_per_col = {c: (int(nulls) / row_count if row_count else 0.0) for c, nulls in nulls_per_col.items()}

    duplicate_rows = int(df.duplicated().sum())

    # Tipos de datos básicos
    dtypes = {c: str(t) for c, t in df.dtypes.items()}

    # Outliers simples usando IQR sobre columnas numéricas
    numeric_cols = df.select_dtypes(include=[np.number])
    outlier_counts: Dict[str, int] = {}
    if not numeric_cols.empty:
        for col in numeric_cols.columns:
            series = numeric_cols[col].dropna()
            if series.empty:
                outlier_counts[col] = 0
                continue
            q1 = series.quantile(0.25)
            q3 = series.quantile(0.75)
            iqr = q3 - q1
            if iqr == 0:
                outlier_counts[col] = 0
                continue
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            outliers = series[(series < lower) | (series > upper)]
            outlier_counts[col] = int(len(outliers))

    metrics: Dict[str, Any] = {
        "row_count": row_count,
        "col_count": col_count,
        "nulls_per_col": nulls_per_col,
        "null_ratio_per_col": null_ratio_per_col,
        "duplicate_rows": duplicate_rows,
        "dtypes": dtypes,
        "outlier_counts": outlier_counts,
    }

    return metrics


def _estimate_quality_score(metrics: Dict[str, Any]) -> int:
    if metrics["row_count"] == 0 or metrics["col_count"] == 0:
        return 10

    score = 100.0

    avg_null_ratio = (
        sum(metrics["null_ratio_per_col"].values()) / len(metrics["null_ratio_per_col"])
        if metrics["null_ratio_per_col"]
        else 0.0
    )
    score -= avg_null_ratio * 50.0

    dup_ratio = metrics["duplicate_rows"] / metrics["row_count"] if metrics["row_count"] else 0.0
    score -= dup_ratio * 40.0

    total_outliers = sum(metrics["outlier_counts"].values())
    if metrics["row_count"] > 0:
        outlier_ratio = total_outliers / metrics["row_count"]
        score -= min(outlier_ratio * 20.0, 20.0)

    score = max(0.0, min(100.0, score))
    return int(round(score))


def _build_quality_prompt(metrics: Dict[str, Any], quality_score: int) -> str:
    return f"""
Eres un analista de datos on-chain especializado en calidad de datos.

Se han calculado las siguientes métricas de calidad sobre un DataFrame procedente de Dune:

- Filas: {metrics['row_count']}
- Columnas: {metrics['col_count']}
- Nulos por columna: {metrics['nulls_per_col']}
- Ratio de nulos por columna: {metrics['null_ratio_per_col']}
- Filas duplicadas: {metrics['duplicate_rows']}
- Tipos de datos: {metrics['dtypes']}
- Outliers por columna numérica (IQR): {metrics['outlier_counts']}

Score de calidad estimado (0-100): {quality_score}

Redacta un breve informe (máximo 6-8 líneas) en lenguaje claro que:
- Resuma el estado general de la calidad de los datos.
- Destaque los principales problemas (muchos nulos, duplicados, outliers, pocos datos, etc.).
- Sugiera, de forma general, si los datos parecen suficientemente fiables para análisis de alto nivel.

Responde solo con el informe en texto plano, sin listas numeradas ni viñetas.
""".strip()


def run_agent(df: pd.DataFrame) -> Tuple[pd.DataFrame, int, str]:
    """
    Evalúa la calidad del DataFrame, genera un informe usando Ollama
    y devuelve (dataframe, quality_score, quality_report).

    Si quality_score < 40 lanza DataQualityError para detener el pipeline.
    """
    metrics = _compute_quality_metrics(df)
    score = _estimate_quality_score(metrics)

    llm = _get_ollama_model()
    prompt = _build_quality_prompt(metrics, score)
    report = llm.invoke(prompt)

    result = DataQualityResult(dataframe=df, quality_score=score, quality_report=str(report))

    if result.quality_score < 40:
        raise DataQualityError(
            f"Calidad de datos insuficiente (score={result.quality_score}). "
            f"Informe: {result.quality_report}"
        )

    return result.dataframe, result.quality_score, result.quality_report


__all__ = ["run_agent", "DataQualityError", "DataQualityResult"]

