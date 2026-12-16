# Data Card: Official Daily USD/KGS Exchange Rate (2019–2026)

- **Source:** National Bank of the Kyrgyz Republic (NBKR) Official Foreign Exchange Rates Bulletin
- **Processed File:** `data/processed/kgs_usd.csv`
- **Currency Pair:** USD/KGS (Kyrgyzstani som per 1 US dollar, nominal official rate)
- **Date Range:** `2019-01-01` to `2026-12-11` (**2,074 business days**, Monday–Friday only)
- **Calendar Filtering:** Weekend forward-filled quotes (Sat/Sun) removed (`dayofweek < 5`) to avoid artificial zero-return inflation (~28.6% of calendar rows) and lag misalignment.
- **Train / Test Split (Expanding-Window Walk-Forward):**
  - Initial Train (`< 2026-01-01`): **1,827 business days** (`2019-01-01` to `2025-12-31`, in-sample 1-step naive MAE = `0.1363` KGS/day).
  - Out-of-Sample Test (`>= 2026-01-01`): **247 business days** (`2026-01-01` to `2026-12-11`), yielding `N = 247` (`h = 1`), `N = 243` (`h = 5`), and `N = 228` (`h = 20`).
