# KGS Exchange-Rate Forecasting with Time-Series Foundation Models (Task A4)

Zero-shot evaluation of **Amazon Chronos-Bolt (Base)** and **Google TimesFM 2.5 (200M)** against classical econometric benchmarks (`Naive_RW`, `Auto_ARIMA`, `Auto_ETS`) and a locally trained **DirectGRU** (`GRU`) on official daily NBKR **USD/KGS** spot fixings (2019–2026).

- **Author:** Akmatbek uulu Beksultan (Intern ID: I04)
- **Supervisor:** Tauheed Khan
- **Release:** `v1.0` (frozen benchmark, RNG seed `42`)

## Data & Evaluation Protocol

- **Series:** Official NBKR daily nominal USD/KGS fixing (`data/raw/kgz-usd-19-26.ods` → `data/processed/kgs_usd.csv`).
- **Calendar filter:** Mon–Fri trading days only — **2,074 business days** (`2019-01-01` to `2026-12-11`), removing ~28.6% weekend/holiday forward-fills.
- **Chronological split:** Initial training window `2019-01-01`–`2025-12-31` (**1,827 days**); walk-forward test window `2026-01-01`–`2026-12-11` (**247 days**).
- **Zero-leakage setup:** Classical models and `DirectGRU` (`SEQ_LEN=30`, `hidden_dim=64`, `num_layers=2`, `dropout=0.2`, `HuberLoss(delta=1.0)`, standardized inside-window differences) expand from index `0` and refit every 20 trading days; zero-shot TSFMs receive only the trailing **256** trading days.
- **Aligned pairs:** `N = 247` (`h=1`), `N = 243` (`h=5`), `N = 228` (`h=20`) — **4,308 total forecasts** across 6 models.
- **Metrics:** MAE, RMSE, MASE (in-sample 2019–2025 1-step naive MAE = `0.1363` KGS/day), HLN-corrected Diebold–Mariano test vs. `Naive_RW` (Bartlett HAC, lag `L = h − 1`), and empirical 80% PI coverage (`[q10, q90]`).

## Main Results (`results/final_metrics_table.csv`, Tag `v1.0`)

| Horizon | Model | MAE (KGS) | RMSE (KGS) | MASE | DM-HLN | p-value | 80% PI Cov. |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| h = 1 (N=247) | **Naive_RW** ★ | 0.00109 | 0.00392 | 0.0080 | — | — | — |
| h = 1 (N=247) | Auto_ETS | 0.00114 | 0.00398 | 0.0084 | +1.065 | 0.2879 | — |
| h = 1 (N=247) | Auto_ARIMA | 0.00123 | 0.00402 | 0.0090 | +1.229 | 0.2204 | — |
| h = 1 (N=247) | TimesFM_2_5 | 0.00135 | 0.00401 | 0.0099 | +0.148 | 0.8828 | 76.5% |
| h = 1 (N=247) | Chronos_Bolt | 0.00195 | 0.00444 | 0.0143 | +2.447 | 0.0151* | 87.9% |
| h = 1 (N=247) | GRU (DirectGRU) | 0.00930 | 0.01147 | 0.0682 | +12.799 | <0.0001* | — |
| h = 5 (N=243) | **Naive_RW** ★ | 0.00220 | 0.00675 | 0.0162 | — | — | — |
| h = 5 (N=243) | Auto_ETS | 0.00245 | 0.00699 | 0.0180 | +2.095 | 0.0372* | — |
| h = 5 (N=243) | TimesFM_2_5 | 0.00246 | 0.00696 | 0.0180 | +0.168 | 0.8668 | 70.8% |
| h = 5 (N=243) | Auto_ARIMA | 0.00247 | 0.00694 | 0.0181 | +1.746 | 0.0820 | — |
| h = 5 (N=243) | Chronos_Bolt | 0.00289 | 0.00692 | 0.0212 | +0.191 | 0.8488 | 92.6% |
| h = 5 (N=243) | GRU (DirectGRU) | 0.04269 | 0.04605 | 0.3132 | +11.626 | <0.0001* | — |
| h = 20 (N=228) | **TimesFM_2_5** ★ | 0.00255 | 0.00710 | 0.0187 | −1.241 | 0.2160 | 90.4% |
| h = 20 (N=228) | Chronos_Bolt | 0.00341 | 0.00786 | 0.0250 | −1.141 | 0.2551 | 93.0% |
| h = 20 (N=228) | Naive_RW | 0.00412 | 0.01026 | 0.0303 | — | — | — |
| h = 20 (N=228) | Auto_ARIMA | 0.00423 | 0.01044 | 0.0310 | +1.037 | 0.3008 | — |
| h = 20 (N=228) | Auto_ETS | 0.00443 | 0.01079 | 0.0325 | +1.215 | 0.2258 | — |
| h = 20 (N=228) | GRU (DirectGRU) | 0.17590 | 0.17971 | 1.2905 | +10.882 | <0.0001* | — |

★ = lowest MAE at horizon. `*` = two-sided Student-t `p < 0.05` vs. `Naive_RW`.

**Headline takeaway:** `Naive_RW` wins short horizons (`h=1, 5`), while zero-shot **TimesFM 2.5** cuts monthly (`h=20`) MAE by **38.1%** and RMSE by **30.8%** relative to `Naive_RW`, with zero-shot `[q10, q90]` intervals requiring no recalibration.

## Repository Structure

```text
config.yaml                          # Split dates, horizons [1,5,20], context=256, seed=42
requirements.txt                     # Python dependencies
data/raw/kgz-usd-19-26.ods           # Raw NBKR archive
data/processed/kgs_usd.csv           # Cleaned Mon–Fri series (2,074 rows)
src/prepare_data.py                  # ODS parsing & weekend filtering
src/metrics.py                       # MAE, RMSE, MASE, Bartlett-HAC HLN DM test
notebooks/                           # 02_classical, 03_gru, 04_foundation, 05_eval_plots
results/                             # Prediction CSVs, final_metrics_table.csv, figures/
report/manuscript_section.md         # Manuscript section (~1,500 words)
docs/data_card.md                    # NBKR dataset card (D3)
docs/A4_I04_handover.md                     # Handover & reproducibility guide (D14)
