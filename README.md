# ELM-MA: Event-Lag-Memory Multi-Agent Stock Forecasting

> **事件滞后记忆增强的多智能体股票时间序列预测框架**
>
> LLM Event Structuring + Multi-Agent Evidence Decoupling + Event-Lag Memory + Conflict-Aware Coordination + Risk-Constrained Backtest.

This repository implements the V1 → V2 → V3 staged pipeline defined in `AI代码开发规范_含ELM-MA实验开发思想.md` §16:

- **V1**: rule-based / reproducible minimum viable pipeline (single-agent + multi-agent baselines).
- **V2**: neural baselines (LSTM, PatchTST), event embedding (TF-IDF / SBERT), lag classifier.
- **V3 (current)**: multi-stock / sector universe, multi-horizon prediction, LLM-structuring quality eval, latency / cost SLA, portfolio-level backtest, LaTeX table export.

It follows the development discipline mandated by that spec:

- Every module declares its real-world reference in `REFERENCES.md`.
- LLM outputs are cached as JSONL and validated by a Pydantic schema.
- All agents produce a structured `AgentMessage` — no free-form chat decides predictions.
- The coordinator aggregates evidence by explicit formulas (conflict-aware, risk-constrained).
- The backtest shifts signals by 1 bar and subtracts transaction cost to prevent look-ahead.

## 1. Quickstart

```bash
# 0) install
pip install -r requirements.txt

# 1) copy env template and (optionally) fill LLM keys
cp .env.example .env

# 2a) 价格 (akshare 自动拉 A 股日线)
python scripts/00_prepare_data.py --config configs/data.yaml

# 2b) 新闻 / 公告 — 三选一
#   选项 A (推荐): 用 akshare 拉巨潮公告 + 东方财富个股新闻
python scripts/00b_fetch_news.py --config configs/news.yaml \
    --universe configs/universe.yaml
#   选项 B: 载入公开学术数据集 (FNSPID / Astock / 通用 CSV)
python scripts/00c_load_public_news.py --dataset fnspid \
    --input  data/raw/news/public/fnspid.parquet \
    --output data/raw/news/news_raw.parquet
#   选项 C: 自己已有 parquet,直接放到 data/raw/news/news_raw.parquet
#   详见 data/raw/news/README.md 的合规与数据集列表

# 3) LLM 事件结构化(无 LLM key 时自动回退规则结构化)
python scripts/01_llm_structure_events.py \
    --input  data/raw/news/news_raw.parquet \
    --output data/processed/event_table_llm.parquet \
    --cache  data/cache/llm_event_structured.jsonl \
    --config configs/llm.yaml

# 4) 训练数值基线
python scripts/02_train_numeric_baselines.py --config configs/model.yaml

# 5) 构建历史事件记忆库
python scripts/03_build_memory_bank.py --config configs/agent.yaml

# 6) 运行多 Agent
python scripts/05_run_multi_agent.py --config configs/agent.yaml --horizon 5

# 7) 消融
python scripts/06_run_ablation.py --config configs/ablation.yaml

# 8) 回测 + 论文表格
python scripts/07_run_backtest.py --config configs/backtest.yaml
python scripts/08_make_tables.py   --metrics_dir outputs/metrics --output_dir outputs/tables
```

### V2 增强（spec §16.2）

`pip install -e .[v2]` 后可启用：

```bash
# 9) 事件 embedding (默认 TF-IDF;装了 sentence-transformers 自动切换为语义模型)
python scripts/09_build_embeddings.py --config configs/embedding.yaml

# 10) 训练 Lag Classifier (LightGBM 多分类预测影响窗口)
python scripts/10_train_lag_classifier.py --config configs/lag.yaml

# 11) 训练 PatchTST / LSTM 神经基线 (需要 torch)
python scripts/11_train_neural_baselines.py --config configs/model.yaml

# 12) 重跑 multi-agent —— 自动检测 V2 artefacts 并启用 embedding 检索 + 预测的滞后窗口
python scripts/05_run_multi_agent.py --config configs/agent.yaml --horizon 5
```

V2 设计原则：**所有 V2 artefacts 都是可选的**。若 `outputs/models/lag_classifier.joblib` 或 `data/processed/event_embeddings.parquet` 不存在，runner 会静默回退到 V1 行为，不抛错。

### V3 论文完整版（spec §16.3）

V3 在 V2 基础上加入：(a) 多股票 / 行业 universe，(b) 多 horizon 联合预测，
(c) LLM 结构化质量评估，(d) 端到端延迟 / 成本 SLA，(e) 组合级回测（行业暴露 + 多空），
(f) 论文表格 LaTeX 输出。

```bash
# 13) 多 horizon 联合训练（一个 horizon 一个 LightGBM，统一接口）
python scripts/13_run_multi_horizon.py --backbone lightgbm

# 14) 组合回测（行业敞口受 configs/universe.yaml 约束，模式可选 long_only / long_short）
python scripts/14_run_portfolio_backtest.py \
    --prediction outputs/predictions/elm_ma_h5.parquet \
    --mode long_short

# 12) LLM 结构化质量评估 (需要人工标注的 gold parquet)
python scripts/12_evaluate_llm_quality.py \
    --predicted data/processed/event_table_llm.parquet \
    --gold      data/processed/event_table_gold.parquet

# 15) 重新生成全部论文表格 (V1 Table 1-4 + V3 Table 5-8 + LaTeX)
python scripts/08_make_tables.py --latex
```

V3 设计原则与 V2 一致：**所有 V3 artefacts 都是可选的**。`configs/universe.yaml`
缺失时回退到 V1 的 5 只股票；`data/processed/event_table_gold.parquet` 缺失时
质量评估脚本跳过；`outputs/metrics/latency_*.json` 缺失时表格 6 留空。

## 2. Project layout

The directory tree matches Section 5.2 of the spec. See `REFERENCES.md` for the GitHub provenance of every module.

## 3. Reproducibility guarantees

- **Seed pinning** via `src/utils/seed.py` (numpy / random / torch / lightgbm / xgboost).
- **LLM caching** via JSONL (`data/cache/llm_event_structured.jsonl`); identical input → identical output.
- **No look-ahead** enforced in `src/data/align_events_to_prices.py` (news.publish_time ≤ prediction_time) and in `src/eval/trading_metrics.py` (`signal.shift(1)`).
- **Structured AgentMessage** (`src/communication/message_schema.py`) — every agent emits the same dataclass; no free-form text feeds the coordinator.

## 4. License

This project is released under the MIT License. Third-party references retain their own licenses; see `REFERENCES.md`.
