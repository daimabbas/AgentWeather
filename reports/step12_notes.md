# Step 12 — Supervised forecasting preparation
- Inputs: Step 11 cloud historical feature group (or explicit local-only mode), historical ERA5/CAMS estimates only.
- Target: each origin maps to hourly raw label values at +1 through +24. No imputed labels; missing precipitation produces missing rain-event target. Rain event threshold: 0.1 mm/hour.
- Last 24 history rows are reserved without labels in this run. They are not assumed current or suitable for operational inference.
- Use complete feature vectors and chronological 70/15/15 candidate partitions, then purge origins whose 24-hour labels reach the next partition. Feature list is explicit; label sources are not model inputs.
- Baseline: previous-day same valid hour, i.e. observation at valid_at minus 24h. Rain probability baseline is deterministic prior-day event (0 or 1). Wind MAE/RMSE/R² use unit vectors; circular angular MAE also reported. R² unavailable for constant outcomes. Horizon 0 means pooled 1–24.
- CSV split manifest provides cutoffs and exact feature names for the later model trainer. Baseline scores are reference results, not selected champions. Source-shift and live UV/recent-input limitations remain.
- Default execution uploads actual targets and scores to Step 11 Feature Store groups with readback verification. No API keys or raw provider data in the package. Keep generated datasets private.
