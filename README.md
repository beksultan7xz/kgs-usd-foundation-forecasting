# Zero-Shot Foundation Models vs. ARIMA, ETS & GRU on KGS/USD

**Research Question:** Do zero-shot pretrained forecasters (Chronos / TimesFM) match ARIMA, ETS, and GRU on daily official KGS/USD exchange rates under rolling-origin walk-forward evaluation?

Extends the MSc KGS exchange-rate forecasting preprint using official daily trading-day rates from the National Bank of the Kyrgyz Republic (NBKR).

## Mandatory Scope
- **Series:** Official NBKR daily `USD/KGS` (publication/trading days only; no weekend forward-filling).
- **Models:** Naive Random Walk, Auto-ARIMA, Auto-ETS, GRU (preprint architecture), Chronos (zero-shot), TimesFM (zero-shot), and 1 fine-tuned foundation model.
- **Metrics:** MAE, RMSE, MASE, and two-sided Diebold-Mariano (DM) tests with Harvey-Leybourne-Newbold (HLN) correction.

## Progress Tracker
- [ ] Stage 1 (Days 1–3): Data preparation & metrics/DM-test module
- [ ] Stage 2 (Days 4–6): Classical baselines (Naive RW, Auto-ARIMA, Auto-ETS)
- [ ] Stage 3 (Days 7–9): Local GRU walk-forward
- [ ] Stage 4 (Days 10–12): Zero-shot Chronos & TimesFM
- [ ] Stage 5 (Days 13–15): Fine-tuning, DM tests & Results Notebook
- [ ] Stage 6 (Days 16–20): 1,500-word manuscript section & Google Drive report
