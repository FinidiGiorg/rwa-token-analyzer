# XRPL RWA Intelligence Pipeline

An autonomous data pipeline that monitors the **XRP Ledger** for Real World Asset (RWA) activity, enriches on-chain metrics with real-time market news, and generates structured analysis using a **local LLM** (no API key required).

---

## What it does

1. **Fetches live on-chain data** from the XRPL — transaction volumes, active wallets, fee distribution, wallet concentration
2. **Enriches the data** with real-time RWA/XRPL news via automated web search
3. **Runs local LLM inference** (Qwen3 via Ollama) to generate structured natural language analysis
4. **Scores data quality** automatically (93/100 on live data)
5. **Serves an interactive dashboard** via Streamlit

---

## Sample output

```
Pipeline complete.
Data Quality Score: 93

── On-Chain KPIs ──────────────────────────────
Total Volume:      1,906,266,052 units
Average Volume:        6,354,220 units/tx
Total Fees:                0.0716 XRP
Average Fee:              0.000239 XRP
Active Wallets:                  10
Top-10 Wallet Supply:         99.81%

── Latest RWA News ────────────────────────────
· XRP Ledger Surpasses Solana in RWA Tokenization
· Soil Launches First Compliant RWA-Backed Yield Protocol on XRPL
· RWA Yield Farming: 20% APY Tokens to Stack
```

---

## Stack

| Layer | Technology |
|---|---|
| On-chain data | XRPL public APIs (`xrpl-py`) |
| News enrichment | `ddgs` (DuckDuckGo Search) |
| LLM inference | Ollama · Qwen3:8b (local, no API key) |
| Dashboard | Streamlit + Plotly |
| Data processing | Python · pandas |
| Environment | python-dotenv |

---

## Architecture

```
main.py
  ├── xrpl_fetcher.py      ← pulls on-chain metrics from XRPL
  ├── news_fetcher.py      ← fetches real-time RWA news
  ├── analyzer.py          ← Ollama LLM generates analysis
  ├── quality_scorer.py    ← scores data completeness & validity
  └── results.json         ← persistent output consumed by dashboard

dashboard.py               ← Streamlit app reads results.json
```

The pipeline and dashboard are fully decoupled — run `main.py` first, then `dashboard.py`.

---

## Quickstart

### 1. Prerequisites

- Python 3.10+
- [Ollama](https://ollama.com) installed and running locally

```bash
ollama pull qwen3:8b
```

### 2. Clone and install

```bash
git clone https://github.com/FinidiGiorg/rwa-token-analyzer
cd rwa-token-analyzer
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Mac/Linux
pip install -r requirements.txt
```

### 3. Configure environment

Rename `.env.example` to `.env` and set:

```
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=qwen3:8b
```

### 4. Run

```bash
# Run the pipeline
python main.py

# Launch the dashboard
streamlit run dashboard.py
```

---

## Why this project

RWA tokenisation is a rapidly growing sector — tokenised US Treasuries alone surpassed $3B in 2024. The XRPL is one of the leading blockchains for RWA issuance due to its low fees and native DEX.

This pipeline demonstrates how **AI-augmented on-chain analytics** can automate the research workflows currently done manually by analysts — combining blockchain data, real-time news and local LLM reasoning into a single, reproducible system.

---

## Related work

- [XRPL vs HBAR — Comparative On-Chain Analysis](./notebooks/comparacionledyer.ipynb): Historical comparison of XRPL and HBAR transaction patterns from each network's genesis through February 2026, using BitQuery GraphQL API and Amazon S3.

---

## Author

**Daniel Ávila** · Data Analyst | AI Agents | Blockchain & RWA  
[LinkedIn](https://linkedin.com/in/danielavilahrdataanalyst-scientist) · [GitHub](https://github.com/FinidiGiorg)
