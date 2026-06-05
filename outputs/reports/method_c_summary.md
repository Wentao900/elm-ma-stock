# Method C — Paper Evidence Summary

## Primary (17 stocks, 2024 test, full ELM-MA + LLM)

- Universe: 17 curated A-shares (cninfo announcements + LLM)
- IC_cs: **0.07517** | RankIC: **0.06082**
- Direction ACC: **54.0%** | MCC: **0.07311**
- Sharpe: **4.961** | MDD: **0.07726**
- Decile spread: **0.00523** | L/S Sharpe: **1.287**
- vs numeric_only Δ L/S Sharpe: **0.8687**

## Robustness (CSI300 numeric rolling, 2015+)

- Symbols: **647** | Windows: **13**
- Mean window IC_cs: **0.01647966292931495** (ACT LightGBM ref: 0.036)
- Pooled Sharpe (signal / decile L-S): **-0.34720590013337255** / **0.33157373563325787**
- Buy & Hold Sharpe: **0.37132993904070727**

## Supported claims

- IC_cs=0.075 on 2024 test (comparable to ACT CSI300 ref ~0.069).
- Direction ACC=54.0%, MCC=0.073 (StockMem ref ~57%/0.13).
- L/S alpha Sharpe=1.29 vs numeric_only 0.42.
- Ablation: removing memory agent collapses L/S alpha (see table3/table11).

## Do NOT claim

- Do NOT claim CSI300 rolling Sharpe leadership.
- Do NOT claim StockMem-level ACC/MCC without matching their 4-stock protocol exactly.
- Do NOT cite 17-stock Sharpe (~5) as production-ready without longer OOS.

## Limitations

- Primary evaluation uses 17 liquid A-shares with cninfo LLM events, not full CSI300.
- LLM structuring was not run on all 647 CSI300 members (cost/time).
- CSI300 rolling uses numeric LightGBM only; ELM-MA multi-agent not extrapolated to full universe.
- CSI300 mean IC_cs=0.01647966292931495 is below ACT LightGBM ref (0.036); do not claim broad-market SOTA.
- Regime bear bucket has very few days on 17-stock test; regime Sharpe is noisy.
- Paper claim should be: event-driven multi-agent gain on curated universe + honest CSI300 numeric robustness.

## Tables to cite

- `outputs/tables/table9_mini_benchmark.md` — ACT/StockMem metrics
- `outputs/tables/table11_decile_alpha.md` — decile / L-S alpha
- `outputs/tables/table3_ablation.md` — agent ablation
- `outputs/tables/table10_rolling_benchmark.md` — CSI300 robustness
