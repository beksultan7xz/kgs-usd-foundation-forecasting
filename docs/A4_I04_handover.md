# **Handover and Reproducibility Guide (D14) — Task A4**

| Field | Specification   |
| :---- | :---- |
| **Study Title** | KGS Exchange-Rate Forecasting with Time-Series Foundation Models |
| **Author / Intern** | Akmatbek uulu Beksultan (Intern ID: I04) |
| **Supervisor / Track** | Tauheed Khan — Track A (Task A4) |
| **Handover Date / Release** | December 31, 2026 \| Target Git Release: v1.0 |
| **Primary Code Repository** | beksultan7xz/kgs-usd-foundation-forecasting |

## **1\. Executive Summary and Key Benchmark Findings**

This project benchmarks zero-shot time-series foundation models (Amazon Chronos-Bolt and Google TimesFM 2.5) against classical econometric baselines (Naive\_RW, Auto\_ARIMA, Auto\_ETS) and a locally trained two-layer Direct GRU on the official daily USD/KGS exchange rate from the National Bank of the Kyrgyz Republic (NBKR), filtered strictly to 2,074 business days (2019-01-01 to 2026-12-11).

| Horizon | Best Model | MAE (KGS) | RMSE (KGS) | DM vs. RW | p-value   |
| :---- | :---- | ----: | ----: | ----: | ----- |
| **h \= 1 day (N \= 247\)** | Naive\_RW (TimesFM 2.5 at parity) | 0.00109 (0.00135) | 0.00392 (0.00401) | — (+0.148) | — (0.8828) |
| **h \= 5 days (N \= 243\)** | Naive\_RW (TSFMs at parity) | 0.00220 | 0.00675 | — | — |
| **h \= 20 days (N \= 228\)** | TimesFM\_2\_5 (-38.1% MAE vs. RW) | 0.00255 | 0.00710 | \-1.241 | 0.2160 |

Empirical 80% prediction interval coverage (\[q10, q90\]) without fine-tuning spans 76.5% (h=1), 70.8% (h=5), and 90.4% (h=20) for TimesFM 2.5, and 87.9% (h=1), 92.6% (h=5), and 93.0% (h=20) for Chronos-Bolt. Conversely, the locally trained GRU suffers severe historical depreciation drift extrapolation in 2026 (h=20 MAE \= 0.17590 KGS, MASE \= 1.2905, DM \= \+10.882, p \< 0.0001).

## **2\. Repository Layout**

kgs-usd-foundation-forecasting/  
├── config.yaml                          \# Global split dates, horizons \[1,5,20\], context=256, seed=42  
├── requirements.txt                     \# Python package dependencies  
├── README.md                            \# Project overview, benchmark table, quickstart  
├── data/  
│   ├── raw/kgz-usd-19-26.ods            \# Original NBKR OpenDocument archive  
│   └── processed/kgs\_usd.csv            \# Cleaned Mon-Fri dataset (2,074 rows)  
├── src/  
│   ├── prepare\_data.py                  \# ODS parsing, deduplication, Mon-Fri filter  
│   └── metrics.py                       \# MAE, RMSE, MASE, Bartlett-HAC HLN DM test  
├── notebooks/  
│   ├── 02\_classical\_baselines.ipynb     \# Naive\_RW, Auto\_ARIMA, Auto\_ETS (CPU)  
│   ├── 03\_gru\_baseline.ipynb            \# Direct GRU walk-forward (T4 GPU / CPU)  
│   ├── 04\_foundation\_models.ipynb       \# Zero-shot Chronos-Bolt & TimesFM 2.5 (T4 GPU)  
│   └── 05\_evaluation\_and\_plots.ipynb    \# Consolidated evaluation \+ 300 dpi figures  
├── results/  
│   ├── preds\_classical.csv              \# 2,154 rows (3 models x 718 pairs)  
│   ├── preds\_gru.csv                    \# 718 rows  
│   ├── preds\_foundation.csv             \# 1,436 rows (2 models x 718 pairs)  
│   ├── final\_metrics\_table.csv          \# Master 18-row summary (6 models x 3 horizons)  
│   └── figures/  
│       ├── fig1\_horizon\_error\_comparison.png  
│       └── fig2\_trajectory\_h20.png  
├── report/  
│   └── manuscript\_section.md            \# Final 1,500-word English manuscript section  
└── docs/  
    ├── data\_card.md                     \# NBKR dataset card (D3)  
    └── handover.md                      \# Reproducibility & handover guide (D14)

## **3\. Step-by-Step Reproduction Instructions**

> 1. **Stage 1 — Data & Metrics Verification (CPU, \<10 sec):** Clone the repository and inspect data/processed/kgs\_usd.csv. Confirm exactly 2,074 business-day rows spanning 2019-01-01 to 2026-12-11 (1,827 train rows strictly before 2026-01-01; 247 test rows).  
> 2. **Stage 2 — Classical Baselines (Colab CPU, \~6 min):** Open notebooks/02\_classical\_baselines.ipynb. Fits Naive(), AutoARIMA(season\_length=1), and AutoETS(season\_length=1) across 247 expanding origins with refit every 20 trading days. Verify preds\_classical.csv contains 2,154 rows.  
> 3. **Stage 3 — Local Direct GRU (Colab T4 GPU, \~30 sec):** Open notebooks/03\_gru\_baseline.ipynb with T4 GPU enabled. Runs 2-layer DirectGRU (hidden\_dim=64, dropout=0.2, SEQ\_LEN=30, HuberLoss delta=1.0, SEED=42) with inside-window standardization and refit every 20 days. Verify preds\_gru.csv contains 718 rows.  
> 4. **Stage 4 — Zero-Shot Foundation Models (Colab T4 GPU, \~2 min):** Open notebooks/04\_foundation\_models.ipynb with T4 GPU enabled. Installs chronos-forecasting\>=2.0 and timesfm\[torch\], runs amazon/chronos-bolt-base and google/timesfm-2.5-200m-pytorch using trailing 256-day contexts (no gradient updates), logs 80% PI coverage, and writes preds\_foundation.csv (1,436 rows).  
> 5. **Stage 5 — Consolidation & Plots (Colab CPU, \~15 sec):** Run notebooks/05\_evaluation\_and\_plots.ipynb. Asserts exactly 4,308 total forecast rows, outputs results/final\_metrics\_table.csv, and regenerates fig1\_horizon\_error\_comparison.png and fig2\_trajectory\_h20.png at 300 dpi.

## **4\. Artifact Checksum and Expected Output Table**

| File Artifact | Expected Rows | Stage / Release Tag   |
| :---- | ----: | :---- |
| data/processed/kgs\_usd.csv | 2,074 | stage-1-data-metrics |
| results/preds\_classical.csv | 2,154 | stage-2-classical |
| results/preds\_gru.csv | 718 | stage-3-gru |
| results/preds\_foundation.csv | 1,436 | stage-4-foundation |
| results/final\_metrics\_table.csv | 18 | stage-5-final / v1.0 |

## **5\. Known Limitations and Future Work**

> * **Univariate Scope:** Exogenous macro-financial covariates (remittance flows, policy rates, FX interventions, regional peers such as KZT/RUB) are excluded.  
> * **Single Test Regime:** The 2026 evaluation window reflects tightly smoothed low-volatility FX management; stress-testing zero-shot adaptation during depreciation shocks (e.g., 2020 or 2022\) via rolling retrospective cutoffs is a recommended extension.  
> * **Limited Finite-Sample HAC Power at h \= 20:** Overlapping 20-day windows over 228 forecasts correspond to roughly 11.4 non-overlapping monthly blocks, explaining why 38.1% MAE reductions yield conservative two-sided p-values (p \= 0.2160).  
> * **Zero-Shot Only:** Lightweight parameter-efficient fine-tuning (LoRA) across Central Asian currencies and context-length ablations (e.g., 128 vs. 256 vs. 512 days) remain promising next steps.

## **6\. Deliverable Ownership Map (D1–D14)**

| Deliverables | Artifact Name | Primary Storage Location   |
| :---- | :---- | :---- |
| D1, D2 (Lit), D3 (Data Card) | Proposal, Literature Table, NBKR Data Card | Google Drive (/Proposal, /Literature, /Draft) \+ docs/data\_card.md |
| D4, D7, D13, D14 | final\_metrics\_table.csv, 300 dpi figures, Release v1.0, docs/A4_I04_handover.md | GitHub: beksultan7xz/kgs-usd-foundation-forecasting |
| D5, D11, D12 | Lightning Talk slides, Research Poster (A1 PDF), Final Defense slides | Google Drive (/Slides, /Poster) |
| D6, D8, D9, D10 | Daily\_Log, Methods draft, Peer-Review checklist, 1,500-word manuscript | Internship Tracking Sheet \+ Google Drive (/Draft) \+ report/manuscript\_section.md |

