from __future__ import annotations

from typing import Any, Dict, List, Tuple
import os
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from langchain_ollama import OllamaLLM

load_dotenv()

TIME_KEYWORDS = ("date", "time", "timestamp", "day", "block")


def _get_ollama_model() -> OllamaLLM:
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    model = os.getenv("OLLAMA_MODEL", "qwen3:8b")
    return OllamaLLM(base_url=base_url, model=model)


def _is_time_col(name: str) -> bool:
    return any(k in name.lower() for k in TIME_KEYWORDS)


def _infer_time_column(df: pd.DataFrame) -> str | None:
    for c in df.columns:
        if _is_time_col(c):
            return c
    return None


def _infer_volume_column(df: pd.DataFrame) -> str | None:
    numeric_cols = [c for c in df.select_dtypes(include=[np.number]).columns if not _is_time_col(c)]
    for name in numeric_cols:
        if any(k in name.lower() for k in ("volume", "amount", "usd", "value", "balance")):
            return name
    return numeric_cols[0] if numeric_cols else None


def _infer_fee_column(df: pd.DataFrame) -> str | None:
    numeric_cols = [c for c in df.select_dtypes(include=[np.number]).columns if not _is_time_col(c)]
    for name in numeric_cols:
        if "fee" in name.lower():
            return name
    return None


def _infer_wallet_column(df: pd.DataFrame) -> str | None:
    for name in df.columns:
        if any(k in name.lower() for k in ("wallet", "account", "address", "user")):
            return name
    return None


def _compute_kpis(df: pd.DataFrame, query_struct: Dict[str, Any]) -> Tuple[List[Dict], List[Dict]]:
    kpis: List[Dict] = []
    anomalies: List[Dict] = []

    if df.empty:
        return kpis, anomalies

    time_col   = _infer_time_column(df)
    volume_col = _infer_volume_column(df)
    fee_col    = _infer_fee_column(df)
    wallet_col = _infer_wallet_column(df)

    if volume_col:
        kpis.append({"name": "Total Volume",   "value": float(df[volume_col].sum()),  "unit": "units", "column": volume_col})
        kpis.append({"name": "Average Volume", "value": float(df[volume_col].mean()), "unit": "units", "column": volume_col})
        kpis.append({"name": "Max Volume",     "value": float(df[volume_col].max()),  "unit": "units", "column": volume_col})

    if fee_col:
        kpis.append({"name": "Total Fees",  "value": float(df[fee_col].sum()),  "unit": "XRP", "column": fee_col})
        kpis.append({"name": "Average Fee", "value": float(df[fee_col].mean()), "unit": "XRP", "column": fee_col})

    if wallet_col:
        kpis.append({"name": "Active Wallets", "value": int(df[wallet_col].nunique()), "unit": "wallets", "column": wallet_col})

    # Pareto info si existe
    if "pct_of_supply" in df.columns and "balance" in df.columns:
        supply_by_wallet = df.drop_duplicates(subset=["account"])[["account", "balance", "pct_of_supply"]]
        top10_pct = float(supply_by_wallet.nlargest(10, "balance")["pct_of_supply"].sum())
        kpis.append({"name": "Top 10 Wallets Supply %", "value": round(top10_pct, 2), "unit": "%", "column": "pct_of_supply"})

    # Anomalías por volumen
    if volume_col and time_col:
        try:
            df_t = df.copy()
            df_t[time_col] = pd.to_datetime(df_t[time_col], errors="coerce", unit="s")
            df_t = df_t.dropna(subset=[time_col])
            if not df_t.empty:
                daily = df_t.groupby(df_t[time_col].dt.date)[volume_col].sum().sort_index()
                if len(daily) >= 2:
                    mean = float(daily.mean())
                    std  = float(daily.std() or 0.0)
                    if std > 0:
                        for day, val in daily.items():
                            if float(val) > mean + 2 * std:
                                anomalies.append({"type": "high_volume", "date": str(day), "value": float(val), "mean": mean})
                            elif float(val) < max(0.0, mean - 2 * std):
                                anomalies.append({"type": "low_volume",  "date": str(day), "value": float(val), "mean": mean})
        except Exception:
            pass

    return kpis, anomalies


def run_agent(df: pd.DataFrame, query_struct: Dict[str, Any]) -> Dict[str, Any]:
    kpis, anomalies = _compute_kpis(df, query_struct)

    prompt = f"""
Eres un analista de datos on-chain especializado en tokens RWA en XRPL.

Pregunta: {query_struct.get("question")}
Token: {query_struct.get("token")}
Blockchain: {query_struct.get("blockchain")}

KPIs calculados: {kpis}
Anomalías detectadas: {anomalies}

Escribe un análisis narrativo de 8-12 líneas explicando el comportamiento del token,
concentración de wallets, fees y cualquier anomalía relevante.
Responde solo con el texto, sin listas ni viñetas.
""".strip()

    llm = _get_ollama_model()
    narrative = llm.invoke(prompt)

    return {
        "kpis":      kpis,
        "anomalies": anomalies,
        "narrative": str(narrative),
    }


__all__ = ["run_agent"]