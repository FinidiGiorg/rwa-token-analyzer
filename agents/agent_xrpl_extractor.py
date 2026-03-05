from __future__ import annotations

from typing import Any, Dict, List
import pandas as pd
import requests
import time


class XRPLQueryError(RuntimeError):
    """Error al extraer datos de XRPL."""


BASE_XRPSCAN    = "https://api.xrpscan.com/api/v1"
BASE_XRPLEDGER  = "https://xrplcluster.com"

# Issuer oficial de RLUSD en XRPL (Ripple)
RLUSD_ISSUER   = "rMxCKbEDwqr76QuheSUMdEGf4B9xJ8m5De"
RLUSD_CURRENCY = "524C555344000000000000000000000000000000"  # hex de RLUSD


def _find_token_issuer(token: str) -> tuple[str, str]:
    """Busca el issuer y currency code de un token en XRPScan."""
    try:
        url = f"{BASE_XRPSCAN}/assets"
        resp = requests.get(url, timeout=30)
        if resp.status_code == 200:
            assets = resp.json()
            if isinstance(assets, list):
                for asset in assets:
                    currency = str(asset.get("currency", "")).upper()
                    name = str(asset.get("name", "")).upper()
                    if token.upper() in currency or token.upper() in name:
                        return asset.get("issuer", RLUSD_ISSUER), asset.get("currency", RLUSD_CURRENCY)
    except Exception:
        pass
    # Fallback a RLUSD por defecto
    return RLUSD_ISSUER, RLUSD_CURRENCY


def _get_token_holders(issuer: str, currency: str, limit: int = 400) -> pd.DataFrame:
    """Obtiene todos los holders del token via JSON-RPC."""
    payload = {
        "method": "account_lines",
        "params": [{
            "account": issuer,
            "limit": limit,
        }]
    }
    resp = requests.post(BASE_XRPLEDGER, json=payload, timeout=30)
    if resp.status_code >= 400:
        raise XRPLQueryError(f"Error obteniendo holders: {resp.status_code}")

    data = resp.json()
    lines = data.get("result", {}).get("lines", [])
    if not lines:
        return pd.DataFrame()

    rows = []
    for line in lines:
        balance = abs(float(line.get("balance", 0)))
        if balance > 0:
            rows.append({
                "account":  line.get("account"),
                "balance":  balance,
                "currency": line.get("currency"),
                "limit":    float(line.get("limit_peer", 0)),
            })

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    # Ordenar por balance descendente
    df = df.sort_values("balance", ascending=False).reset_index(drop=True)
    return df


def _apply_pareto(df: pd.DataFrame, balance_col: str = "balance") -> pd.DataFrame:
    """
    Aplica el principio de Pareto (80/20):
    devuelve las wallets que acumulan el 80% del supply total.
    """
    if df.empty:
        return df

    total = df[balance_col].sum()
    df = df.copy()
    df["cumulative_pct"] = df[balance_col].cumsum() / total * 100
    pareto_df = df[df["cumulative_pct"] <= 80].copy()

    # Si el filtro es demasiado agresivo, devolver top 20%
    if len(pareto_df) == 0:
        top_n = max(1, int(len(df) * 0.2))
        pareto_df = df.head(top_n).copy()

    pareto_df["pareto_rank"] = range(1, len(pareto_df) + 1)
    pareto_df["pct_of_supply"] = (pareto_df[balance_col] / total * 100).round(4)
    return pareto_df


def _get_wallet_transactions(account: str, limit: int = 50) -> List[Dict]:
    """Obtiene las últimas transacciones de una wallet."""
    payload = {
        "method": "account_tx",
        "params": [{
            "account": account,
            "limit": limit,
            "forward": False,
        }]
    }
    try:
        resp = requests.post(BASE_XRPLEDGER, json=payload, timeout=20)
        if resp.status_code == 200:
            txs = resp.json().get("result", {}).get("transactions", [])
            rows = []
            for tx in txs:
                t = tx.get("tx", {})
                meta = tx.get("meta", {})
                rows.append({
                    "account":      account,
                    "hash":         t.get("hash"),
                    "date": int(t.get("date", 0)) + 946684800 if t.get("date") else None,
                    "type":         t.get("TransactionType"),
                    "fee_xrp":      int(t.get("Fee", 0)) / 1_000_000,
                    "ledger_index": t.get("ledger_index"),
                    "result":       meta.get("TransactionResult"),
                })
            return rows
    except Exception:
        pass
    return []


def _get_network_stats() -> pd.DataFrame:
    """Obtiene métricas generales de la red XRPL."""
    url = f"{BASE_XRPSCAN}/metrics"
    resp = requests.get(url, timeout=30)
    if resp.status_code >= 400:
        raise XRPLQueryError(f"Error métricas XRPScan: {resp.status_code}")
    data = resp.json()
    return pd.DataFrame([data]) if isinstance(data, dict) else pd.DataFrame(data)


def run_agent(query_struct: Dict[str, Any]) -> pd.DataFrame:
    """
    Estrategia completa para RLUSD u otros tokens RWA en XRPL:
    1. Encuentra el issuer del token
    2. Extrae todos los holders posibles
    3. Aplica Pareto para quedarse con wallets top (80% del supply)
    4. Enriquece con transacciones recientes de las top 10 wallets
    """
    token         = query_struct.get("token") or "RLUSD"
    analysis_type = (query_struct.get("analysis_type") or "rwa_overview").lower()

    # Análisis de red pura
    if "metric" in analysis_type or "network" in analysis_type:
        return _get_network_stats()

    print(f"  → Buscando issuer para {token}...")
    issuer, currency = _find_token_issuer(token)
    print(f"  → Issuer encontrado: {issuer}")

    print(f"  → Extrayendo holders de {token}...")
    holders_df = _get_token_holders(issuer, currency, limit=400)

    if holders_df.empty:
        print("  → No se encontraron holders, usando métricas de red...")
        return _get_network_stats()

    print(f"  → Total holders extraídos: {len(holders_df)}")

    # Aplicar Pareto
    pareto_df = _apply_pareto(holders_df)
    print(f"  → Wallets Pareto (80% supply): {len(pareto_df)} wallets")

    # Enriquecer top 10 con transacciones recientes
    top_wallets = pareto_df["account"].head(10).tolist()
    print(f"  → Extrayendo transacciones de top {len(top_wallets)} wallets...")

    all_txs = []
    for i, wallet in enumerate(top_wallets):
        txs = _get_wallet_transactions(wallet, limit=30)
        all_txs.extend(txs)
        time.sleep(0.3)  # respetar rate limit

    if all_txs:
        txs_df = pd.DataFrame(all_txs)
        # Añadir info de balance desde pareto
        merged = txs_df.merge(
            pareto_df[["account", "balance", "pct_of_supply", "pareto_rank"]],
            on="account",
            how="left"
        )
        print(f"  → Total transacciones extraídas: {len(merged)}")
        return merged

    # Si no hay transacciones, devolver holders con Pareto
    return pareto_df


__all__ = ["run_agent", "XRPLQueryError"]