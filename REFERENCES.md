# Code References

This file is maintained per Section 10.2 of `AI代码开发规范_含ELM-MA实验开发思想.md`.
Every module below is **reference-only** unless explicitly stated. No source code is copied
verbatim from any GPL/AGPL/unlicensed project. Commit hashes are pinned at the time of last
audit; rerun `pip show <package>` to verify the version actually installed.

---

## 1. LLM Client (OpenAI-compatible)

- Module: `src/llm/llm_client.py`
- Reference Repository: `openai/openai-python`
- URL: https://github.com/openai/openai-python
- Commit: pin via `openai>=1.30,<2.0` in `requirements.txt`
- File Path (in reference): `src/openai/resources/chat/completions.py`
- License: Apache-2.0
- Usage Type: **Reference only** (we import the public `OpenAI` class; no source code copied)
- Adaptation:
  - Wrapped in `LLMClient` that reads `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` from env.
  - Added JSONL caching keyed by `sha256(prompt + model + temperature)`.
  - Added rule-based fallback so the pipeline still runs offline.

## 2. JSON Schema Validation

- Module: `src/llm/event_schema.py`
- Reference Repository: `pydantic/pydantic`
- URL: https://github.com/pydantic/pydantic
- Commit: pin via `pydantic>=2.5,<3.0`
- License: MIT
- Usage Type: Standard public API (`BaseModel`, `Field`, `field_validator`)

## 3. Quant Research Workflow (data layout & feature philosophy)

- Module: `src/data/build_price_features.py`, `src/eval/trading_metrics.py`
- Reference Repository: `microsoft/qlib`
- URL: https://github.com/microsoft/qlib
- License: MIT
- Usage Type: **Reference only** — we adopt qlib's data-table convention
  (`datetime`, `instrument`, feature-columns) and its "shift the signal" rule.
  No qlib source is copied; we use plain pandas.

## 4. Price Data Source

- Module: `src/data/fetch_prices.py`
- Reference Repository: `akfamily/akshare`
- URL: https://github.com/akfamily/akshare
- License: MIT
- Usage Type: Standard public API only (`ak.stock_zh_a_hist`, `ak.stock_zh_index_daily`).

## 5. Gradient-Boosted Numerical Models

- Module: `src/models/lightgbm_model.py`, `src/models/xgb_model.py`
- Reference Repository: `microsoft/LightGBM`, `dmlc/xgboost`
- URLs: https://github.com/microsoft/LightGBM ・ https://github.com/dmlc/xgboost
- Licenses: MIT (LightGBM), Apache-2.0 (XGBoost)
- Usage Type: Standard scikit-learn-style public API.

## 6. Multi-Agent Financial Framework (organisational thinking only)

- Module: `src/agents/coordinator_agent.py` and sibling agents
- Reference Repository: `TauricResearch/TradingAgents`
- URL: https://github.com/TauricResearch/TradingAgents
- License: Apache-2.0
- Usage Type: **Reference only — no code copied.**
- Adaptation:
  - We do **not** reproduce its role hierarchy. ELM-MA uses 4 evidence-decoupled
    agents (numerical / event / memory-lag / risk) + 1 coordinator.
  - We replace free-form debate with the structured `AgentMessage` dataclass
    defined in `src/communication/message_schema.py`.
  - We add conflict-aware aggregation and risk-constrained position sizing
    (formulas defined in spec §6.2.6).

## 7. Backtest Convention

- Module: `src/eval/trading_metrics.py`, `scripts/07_run_backtest.py`
- Reference Repository: `polakowo/vectorbt`
- URL: https://github.com/polakowo/vectorbt
- License: Apache-2.0
- Usage Type: **Reference only** — we adopt the `signal.shift(1) * future_return - cost`
  convention. We deliberately do **not** depend on `mementum/backtrader`
  (GPLv3, license-incompatible per spec §3.3.4).

## 8. Metric Formulas

- Module: `src/eval/prediction_metrics.py`, `src/eval/trading_metrics.py`
- Reference Repository: `scikit-learn/scikit-learn`, `quantopian/empyrical`
- URLs: https://github.com/scikit-learn/scikit-learn ・ https://github.com/quantopian/empyrical
- Licenses: BSD-3-Clause, Apache-2.0
- Usage Type: sklearn standard API; Sharpe / MDD / Sortino formulas reimplemented
  in plain numpy to avoid an extra heavy dependency.

## 9. Technical Indicators

- Module: `src/data/build_price_features.py`
- Reference Repository: `bukosabino/ta`
- URL: https://github.com/bukosabino/ta
- License: MIT
- Usage Type: Optional dependency. When `ta` is unavailable we fall back to
  hand-written rolling-mean / RSI / MACD using pandas.

## 10. PatchTST (V2)

- Module: `src/models/patchtst_model.py`
- Reference Repository: `yuqinie98/PatchTST`
- URL: https://github.com/yuqinie98/PatchTST
- Paper: Nie et al., "A Time Series is Worth 64 Words: Long-term Forecasting
  with Transformers" (ICLR 2023, https://arxiv.org/abs/2211.14730)
- License: Apache-2.0
- Usage Type: **Reference only — no code copied.**
- Adaptation:
  - Re-implemented the two key ideas: (a) channel-independent processing
    and (b) patch embedding, using only `torch.nn` public APIs.
  - Sequence-to-one regression head (we predict one return value, not a long
    output series).
  - Lightweight defaults tuned for stock feature windows (T≈30, F≈10).

## 11. LSTM (V2)

- Module: `src/models/lstm_model.py`
- Reference Repository: `pytorch/pytorch` (`nn.LSTM` official documentation)
- URL: https://github.com/pytorch/pytorch
- License: BSD-3-Clause
- Usage Type: Standard public API only.

## 12. Event Embedder (V2)

- Module: `src/llm/event_embedder.py`
- Reference Repositories:
  - Default backend: `scikit-learn/scikit-learn` `TfidfVectorizer` (BSD-3)
  - Optional backend: `UKPLab/sentence-transformers`
    (https://github.com/UKPLab/sentence-transformers), Apache-2.0
- Default ST model id: `paraphrase-multilingual-MiniLM-L12-v2` (118MB,
  multilingual)
- Usage Type: standard public APIs only; auto-fallback from ST to TF-IDF
  when ST is not installed.

## 13. Embedding Index (V2)

- Module: `src/memory/embedding_index.py`
- Reference: numpy (BSD-3) brute-force cosine. We deliberately do NOT depend
  on `facebookresearch/faiss` (MIT) at V2 because faiss has heavy build
  requirements on Windows and our memory bank size (10²–10⁴ events) is well
  within brute-force range. faiss is planned for V3 only.

## 14. Lag Classifier (V2)

- Module: `src/agents/lag_classifier.py`
- Reference Repository: `microsoft/LightGBM` (MIT) — standard
  `LGBMClassifier` multiclass API; no source copied.

## 15. Multi-Horizon Model (V3)

- Module: `src/models/multi_horizon_model.py`
- Reference Repositories: `microsoft/LightGBM` (MIT), `dmlc/xgboost` (Apache-2.0)
- Usage Type: **Reference only — no code copied.**
- Adaptation: We train ONE independent regressor per horizon and provide a
  blended scalar signal (inverse-horizon weights by default). This keeps every
  per-horizon model interpretable AND lets the V3 ablation runner toggle
  horizons cleanly.

## 16. LLM-Structuring Quality Evaluation (V3)

- Module: `src/eval/llm_quality.py`
- Reference Repository: `scikit-learn/scikit-learn` (BSD-3)
- Usage Type: Standard public APIs only —
  `precision_recall_fscore_support`, `cohen_kappa_score`,
  `classification_report`, `mean_absolute_error`.
- Notes: Cohen's kappa is reported in addition to accuracy to control for
  imbalanced class priors common in financial event categorisation.

## 17. Latency / Cost Instrumentation (V3)

- Module: `src/utils/timing.py`, `src/eval/latency_metrics.py`
- Reference: Python stdlib `time.perf_counter`, `contextlib.contextmanager`
- License: PSF (stdlib)
- Usage Type: Stdlib only. p50 / p95 / max aggregations are computed via
  `numpy.percentile` (BSD-3). No third-party tracing library is introduced
  to keep the project deployable in air-gapped settings.

## 18. Portfolio Backtest with Sector Caps (V3)

- Module: `src/eval/portfolio_backtest.py`, `src/eval/sector_metrics.py`
- Reference: same as §7 (vectorbt convention for shift / cost). The
  sector-cap rebalancing rule (`scale by cap / observed_share`) is
  self-implemented — no third-party rebalancer used.
- Industry classification: hand-curated YAML, following the 公开 申万一级行业
  conventions; no library dependency.

## 19. LaTeX Table Export (V3)

- Module: `scripts/08_make_tables.py` (`--latex` flag)
- Reference: `pandas.DataFrame.to_latex` (BSD-3) — standard public API.

## 20. 巨潮资讯 — 公告数据

- Module: `src/data/fetch_news.py::fetch_announcements_cninfo`
- Reference: 巨潮资讯网（http://www.cninfo.com.cn），上交所 / 深交所指定
  信披平台。akshare 通过 `stock_zh_a_disclosure_report_cninfo` 公开接口
  拉取。
- 许可：免费公开访问，**个人研究 OK**，商用须另签 license。代码侧加
  `sleep_seconds` 限速、不并发、不绕过限频。

## 21. 东方财富 — 个股新闻 / 7×24 电报

- Module: `src/data/fetch_news.py::{fetch_news_em, fetch_news_cls}`
- Reference: 东方财富 / 财联社公开查询接口，akshare 透传。
- 许可：免费公开，**仅供个人研究**。`stock_news_em` 仅返回最近约 100 条 /
  股，适合上线后增量。

## 22. FNSPID — 公开金融新闻数据集

- Module: `src/data/load_public_news.py::load_fnspid`
- Reference: Dong, Z. et al. *FNSPID: A Comprehensive Financial News Dataset
  in Time Series* (KDD 2024).
- Repo:  https://github.com/Zdong104/FNSPID_Financial_News_Dataset
- Data:  https://huggingface.co/datasets/Zihan1004/FNSPID
- License: Apache-2.0；论文中**必须**引用原文。
- 适用：美股 ticker，2000-2023 共 29.7M 行新闻 + 价格对齐。

## 23. Astock — A 股新闻数据集

- Module: `src/data/load_public_news.py::load_astock`
- Reference: Zou, J. et al. *Astock: A New Dataset and Automated Stock
  Trading based on Stock-specific News Analyzing Model* (arXiv:2206.06606).
- Repo: https://github.com/JinanZou/Astock
- License: 研究用途；论文必须引用原文。
- 适用：3600 只 A 股，1.6M 文章。

## 24. 其它可选公开数据集（仅在 `data/raw/news/README.md` 中文档化）

| 数据集 | License | 备注 |
|---|---|---|
| EDT (TradeTheEvent) | CC-BY-4.0 | 美股事件标注 |
| CMIN-CN | Research-only | 中文金融多模态 |
| StockNet | Research-only | 美股 + 推特 |

未提供自动加载器；用户可通过 `load_generic(column_map=...)` 自行映射。

## 25. Configuration & I/O

- YAML: `yaml/pyyaml`, MIT — standard `safe_load` / `safe_dump`.
- Parquet: `apache/arrow` via `pyarrow`, Apache-2.0 — standard `pandas.to_parquet`.
- Logging: Python `logging` stdlib (PSF License).

---

## Compatibility checklist

| Dep | Minimum | Tested in this skeleton | License | Risk |
|---|---|---|---|---|
| python | 3.10 | 3.10 / 3.11 | PSF | low |
| pandas | 2.0 | 2.2 | BSD-3 | low |
| numpy | 1.24 | 1.26 | BSD-3 | low |
| pydantic | 2.5 | 2.7 | MIT | low |
| openai | 1.30 | 1.40 | Apache-2.0 | low |
| akshare | 1.12 | 1.13 | MIT | low |
| lightgbm | 4.0 | 4.3 | MIT | low |
| xgboost | 2.0 | 2.0 | Apache-2.0 | low |
| scikit-learn | 1.3 | 1.4 | BSD-3 | low |
| pyarrow | 14 | 15 | Apache-2.0 | low |
| pyyaml | 6.0 | 6.0 | MIT | low |
| tqdm | 4.66 | 4.66 | MIT/MPL | low |
| **torch** (V2 only)               | 2.1 | 2.3 | BSD-3 | low — optional extra |
| **sentence-transformers** (V2 only) | 2.2 | 2.7 | Apache-2.0 | low — optional extra |
| joblib | 1.3 | 1.4 | BSD-3 | low |

> No GPL/AGPL dependency is introduced. `backtrader` (GPLv3) is intentionally excluded.
> `faiss` (MIT) is deferred to a future iteration; at V3 the in-memory
> brute-force `EmbeddingIndex` is still sufficient for the curated universe
> (< 10⁴ events). The V3 hooks (`src/memory/embedding_index.py` interface) are
> already compatible with a drop-in faiss replacement.
