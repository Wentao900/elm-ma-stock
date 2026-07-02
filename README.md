# ELM-MA: Event-Lag-Memory Multi-Agent Stock Forecasting

ELM-MA（Event-Lag-Memory Multi-Agent）是一个面向事件驱动股票预测的多智能体框架。项目关注的问题不是单纯用价格序列拟合未来收益，而是研究新闻、公告、政策等非结构化事件如何通过结构化、历史类比、滞后建模和冲突协调，转化为可用于预测与交易决策的信号。

核心思想可以概括为：

> 原始事件文本 → LLM 事件结构化 → 事件向量与历史记忆检索 → 滞后影响估计 → 多源证据解耦 → 冲突感知协调 → 风险约束仓位与回测

本仓库包含从数据准备、事件结构化、模型训练、多智能体推理到组合回测和论文表格生成的完整实验代码。

## 方法概览

ELM-MA 针对事件驱动股票预测中的四类不确定性进行建模。


## 当前主线实验架构

当前仓库已经收敛出一条用于论文主结果的主线实验：

`residual_rank_counterfactual_case_proto_eventmeta_qg_plus_l200`

这条线的核心思想不是继续堆更重的 token-level transformer，而是把历史 counterfactual retrieval 结果压缩成稳定的 prototype 特征，再通过质量门控和不确定性建模，把检索证据以可控方式注入 residual rank 学习。

### 主线架构图

```text
                     当前主线方案：proto_qg_plus

┌──────────────────────┐
│ 1. 基线预测样本      │
│ residual_memory_...  │
│ parquet              │
│                      │
│ 主要字段：           │
│ datetime             │
│ instrument           │
│ target               │
│ y_pred / qlib_pred   │
└──────────┬───────────┘
           │
           │ 按 [datetime, instrument] 对齐合并
           ▼
┌──────────────────────┐
│ 2. 价格因子特征      │
│ alpha158_like_...    │
│ parquet              │
│                      │
│ 数值因子示例：       │
│ 收益、波动、RSI 等   │
└──────────┬───────────┘
           │
           ▼
┌────────────────────────────────────────────────────┐
│ 3. 统一样本面板构建                                 │
│ build_panel()                                      │
│ src/models/residual_rank_deep.py                   │
│                                                    │
│ 生成字段：                                         │
│ base_pred                                          │
│ qlib_rank_score                                    │
│ target_rank                                        │
│ residual_rank_target                               │
│ sample_quality_score                               │
│ 各类 scope 标记                                    │
└──────────┬─────────────────────────────────────────┘
           │
           │ 读取离线 counterfactual 检索缓存
           ▼
┌────────────────────────────────────────────────────┐
│ 4. Counterfactual 检索分片缓存                      │
│ artifacts/.../cfcase_gatefull_shards              │
│                                                    │
│ 每个样本对应的 top-k 案例 token：                  │
│ cf_case_support_*                                  │
│ cf_case_contradict_*                               │
│ cf_case_control_*                                  │
└──────────┬─────────────────────────────────────────┘
           │
           │ 将高维 token 压缩成低维结构化特征
           ▼
┌────────────────────────────────────────────────────┐
│ 5. Prototype 特征压缩模块                          │
│ build_counterfactual_case_prototype_features()     │
│ src/memory/counterfactual_memory.py                │
│                                                    │
│ 输出低维特征示例：                                 │
│ cf_proto_support_ret_mean                          │
│ cf_proto_support_conf                              │
│ cf_proto_support_minus_contradict                  │
│ cf_proto_disagreement_abs                          │
│ cf_proto_support_weight_entropy                    │
│ cf_proto_net_edge                                  │
│ cf_proto_event_edge                                │
│ ...                                                │
└──────────┬─────────────────────────────────────────┘
           │
           │ 加入事件元信息
           ▼
┌────────────────────────────────────────────────────┐
│ 6. 事件元信息特征                                  │
│ _add_event_meta_features()                         │
│                                                    │
│ event_type__*                                      │
│ impact_direction__*                                │
│ impact_horizon__*                                  │
└──────────┬─────────────────────────────────────────┘
           │
           │ 按样本质量决定是否强用检索特征
           ▼
┌────────────────────────────────────────────────────┐
│ 7. 质量门控（Quality Gate）                        │
│ sample_quality_score -> threshold                  │
│                                                    │
│ 高质量样本：                                       │
│   保留 prototype 检索特征                          │
│                                                    │
│ 低质量样本：                                       │
│   弱化 / 置零 prototype 特征                       │
│   回退到紧凑事件记忆特征                           │
└──────────┬─────────────────────────────────────────┘
           │
           │ 构造最终模型输入
           ├──────────────────────────────┐
           │                              │
           ▼                              ▼
┌──────────────────────┐        ┌──────────────────────┐
│ 8A. 价格序列流       │        │ 8B. 上下文特征流     │
│ seq_len 天价格因子   │        │ 紧凑特征 +           │
│ 时间序列             │        │ prototype + eventmeta│
└──────────┬───────────┘        └──────────┬───────────┘
           │                               │
           └──────────────┬────────────────┘
                          ▼
┌────────────────────────────────────────────────────┐
│ 9. 主干模型：TCN                                   │
│                                                    │
│ 负责学习“相对基线排序应该如何修正”的残差结构       │
└──────────┬─────────────────────────────────────────┘
           │
           ▼
┌────────────────────────────────────────────────────┐
│ 10. 训练目标                                       │
│ residual_rank_target =                             │
│     target_rank - qlib_rank_score                  │
│                                                    │
│ 即：学习基线排序之上的 residual rank correction    │
└──────────┬─────────────────────────────────────────┘
           │
           │ 与基线分数按固定 lambda 融合
           ▼
┌────────────────────────────────────────────────────┐
│ 11. 最终分数融合                                   │
│ final_score = base_score + lambda * residual       │
│ 当前最优 lambda = 2.0                              │
└──────────┬─────────────────────────────────────────┘
           │
           ▼
┌────────────────────────────────────────────────────┐
│ 12. 评估                                            │
│ purged walk-forward                                │
│ frozen 2024                                        │
│                                                    │
│ 评估 scope：                                       │
│ scope_all                                          │
│ scope_event                                        │
│ scope_reliable_event                               │
│                                                    │
│ 核心指标：delta_rankic_mean                        │
└────────────────────────────────────────────────────┘
```

### 主线最关键的模块

- `价格流`：建模价格因子的时序变化。
- `检索流`：将历史 counterfactual 案例从 `cf_case_*` 压缩成 `cf_proto_*`。
- `事件流`：补充事件类型、方向、期限等元信息。
- `质量控制流`：决定检索特征是否强介入。
- `融合流`：模型只学习 residual rank correction，最后叠加回基线排序。

### 当前主线的最佳配置

- TCN backbone
- Counterfactual prototype retrieval
- Event metadata features
- Quality gate
- Retrieval uncertainty / disagreement features

对应实验名：

`residual_rank_counterfactual_case_proto_eventmeta_qg_plus_l200`

### 论文结果入口

当前主线的论文结果汇总文档包括：

- `results/csi300/paper_experiment_suite_paper_main_h5.md`
- `results/csi300/paper_main_results_summary_zh.md`
- `results/csi300/paper_tables_1_2_3_zh.md`

### 1. 事件语义不确定性

新闻、公告和政策文本不能直接进入传统数值模型。ELM-MA 使用 LLM Event Structuring 将文本转为结构化字段：

- `event_type`
- `impact_direction`
- `impact_horizon`
- `relevance_score`
- `importance_score`
- `confidence`
- `event_summary`
- `evidence_span`
- `evidence_chain`
- `causal_rationale`
- `evidence_coverage_score`

其中 `evidence_chain` 用于记录结构化判断对应的原文证据片段，增强事件解释的可追溯性。

### 2. 事件滞后不确定性

事件影响并不一定在当天或次日完全反映。ELM-MA 使用 Event-Lag Memory 检索历史相似事件，并观察其后续多个 horizon 的 realized returns。

当前 memory retrieval 同时考虑：

- event similarity：事件语义或事件类型/方向相似度；
- pattern similarity：事件前价格形态相似度；
- state similarity：事件发生时市场状态相似度；
- time decay：历史案例随时间衰减；
- sector consistency：行业一致性；
- regime consistency：市场状态一致性；
- robust outcome aggregation：用加权方向一致性、收益离散度和 effective sample size 降低极端收益污染。

这使历史记忆不只是简单 nearest-neighbor 检索，而是带上下文约束的历史事件类比。

### 3. 多源证据冲突不确定性

ELM-MA 将预测证据拆分为多个 agent：

| Agent | 作用 |
|---|---|
| Numerical Agent | 基于价格和技术指标输出数值趋势证据 |
| Event Agent | 基于结构化事件输出事件方向证据 |
| Memory-Lag Agent | 基于历史相似事件输出滞后记忆证据 |
| Risk Agent | 基于波动率、回撤等指标输出风险证据 |
| Coordinator | 聚合多源证据，处理冲突和风险，输出最终仓位 |

Coordinator 默认使用 conflict-aware aggregation：

```text
S = sum_i w_i * confidence_i * score_i
S_final = S * (1 - lambda_conflict * Conflict) * (1 - mu_risk * Risk)
Position = clip(S_final, -p_max, p_max)
```

项目还提供可选的 validation-calibrated coordinator，用验证集学习 raw evidence、conflict、risk 和 agreement 到最终 score 的映射，减少纯手工融合参数带来的方法风险。

### 4. 交易风险不确定性

预测误差不等于交易价值。ELM-MA 使用 shifted signal、transaction cost、position cap、portfolio-level exposure control 和 risk-constrained backtest 检查信号是否能转化为可交易表现。

## 项目结构

```text
configs/                 配置文件
scripts/                 端到端实验脚本
src/
  agents/                numerical/event/memory/risk/coordinator agents
  communication/         AgentMessage 与 conflict detector
  data/                  价格、新闻、目标和特征构建
  eval/                  预测、交易、组合、LLM 质量评估
  llm/                   事件结构化 prompt/schema/client/fallback/calibration
  memory/                memory bank、embedding index、case retrieval
  models/                LightGBM/XGBoost/神经网络模型封装
outputs/                 模型、预测、指标和论文表格输出
data/                    原始数据、处理中间结果和缓存
tests/                   单元测试与 smoke tests
```

## 环境安装

```bash
pip install -r requirements.txt
```

如需使用 LLM 事件结构化，复制环境变量模板并填写兼容 OpenAI API 的服务信息：

```bash
cp .env.example .env
```

LLM 不可用时，事件结构化脚本可回退到规则结构化，但效果和结构化覆盖会受到限制。

## 基础运行流程

以下命令对应默认小规模 A 股实验配置。

### 1. 准备价格数据

```bash
python scripts/00_prepare_data.py --config configs/data.yaml
```

### 2. 获取或导入新闻/公告

使用 akshare 拉取新闻和公告：

```bash
python scripts/00b_fetch_news.py --config configs/news.yaml --universe configs/universe.yaml
```

或导入公开数据集：

```bash
python scripts/00c_load_public_news.py \
  --dataset fnspid \
  --input data/raw/news/public/fnspid.parquet \
  --output data/raw/news/news_raw.parquet
```

### 3. LLM 事件结构化

```bash
python scripts/01_llm_structure_events.py \
  --input data/raw/news/news_raw.parquet \
  --output data/processed/event_table_llm.parquet \
  --cache data/cache/llm_event_structured.jsonl \
  --config configs/llm.yaml
```

可选：对公告类事件进行规则校准，降低 `other` 类比例。

```bash
python scripts/01b_calibrate_events.py --config configs/llm_quality.yaml
```

### 4. 训练数值基线

```bash
python scripts/02_train_numeric_baselines.py --config configs/model.yaml
```

### 5. 构建 Event-Lag Memory

```bash
python scripts/03_build_memory_bank.py --config configs/agent.yaml --data_config configs/data.yaml
```

### 6. 构建事件 embedding

```bash
python scripts/09_build_embeddings.py --config configs/embedding.yaml
```

### 7. 训练 Lag Classifier

```bash
python scripts/10_train_lag_classifier.py --config configs/lag.yaml
```

Lag Classifier 使用 memory bank 中不同 horizon 的 realized returns 构造监督标签。当前版本支持 dominance-margin 过滤，当多个 horizon 的收益强度接近时将标签设为 `unclear`，以降低滞后窗口标签噪声。

### 8. 运行 ELM-MA 多智能体推理

```bash
python scripts/05_run_multi_agent.py --config configs/agent.yaml --data_config configs/data.yaml --horizon 5
```

输出：

```text
outputs/predictions/elm_ma_h5.parquet
outputs/agent_logs/elm_ma_h5.parquet
```

### 9. 回测

```bash
python scripts/07_run_backtest.py --config configs/backtest.yaml --prediction_dir outputs/predictions
```

### 10. 生成论文表格

```bash
python scripts/08_make_tables.py --latex
```

## Coordinator 校准

默认 coordinator 使用固定公式，便于解释和消融。若需要启用 validation-calibrated coordinator，先在验证集时间段运行 multi-agent，得到 prediction 和 agent log，然后训练校准器：

```bash
python scripts/15_train_coordinator_calibrator.py \
  --config configs/agent.yaml \
  --prediction outputs/predictions/elm_ma_h5_val.parquet \
  --agent-log outputs/agent_logs/elm_ma_h5_val.parquet \
  --horizon 5
```

然后在 `configs/agent.yaml` 中启用：

```yaml
agents:
  coordinator:
    calibration:
      enable: true
```

校准器只应用于推理阶段，不应在 test 区间上训练，以避免数据泄漏。

## CSI300 配置

项目提供 CSI300 相关配置和脚本：

```bash
python scripts/00e_prepare_csi300_universe.py --config configs/data_csi300.yaml
python scripts/00f_fetch_csi300_news.py --config configs/news_csi300.yaml
python scripts/20_run_csi300_llm_pipeline.py
```

对应配置文件包括：

```text
configs/data_csi300.yaml
configs/news_csi300.yaml
configs/agent_csi300.yaml
configs/embedding_csi300.yaml
configs/lag_csi300.yaml
configs/model_csi300.yaml
configs/universe_csi300.yaml
```

## 多 Horizon 与组合回测

训练多 horizon 模型：

```bash
python scripts/13_run_multi_horizon.py --backbone lightgbm
```

组合级回测：

```bash
python scripts/14_run_portfolio_backtest.py \
  --config configs/backtest.yaml \
  --universe configs/universe.yaml \
  --prediction outputs/predictions/elm_ma_h5.parquet \
  --mode long_short \
  --allow-unknown-sector
```

## LLM 结构化质量评估

如有人工标注 gold parquet，可评估事件结构化质量：

```bash
python scripts/12_evaluate_llm_quality.py --config configs/llm_quality.yaml
```

评估内容包括：

- event type accuracy / macro-F1；
- impact direction accuracy / macro-F1；
- impact horizon accuracy；
- relevance / importance / confidence MAE；
- evidence chain coverage；
- source span hit rate；
- evidence coverage score。

## 测试

如果当前环境已安装 `pytest`：

```bash
pytest tests -q
```

常用 targeted tests：

```bash
pytest tests/test_memory_retrieval.py tests/test_memory_embedding_retrieval.py -q
pytest tests/test_lag_classifier.py -q
pytest tests/test_event_schema.py tests/test_llm_quality.py -q
```

如果环境中没有 `pytest`，至少可以运行 Python 编译检查：

```bash
python -m py_compile \
  src/memory/retrieve_cases.py \
  src/agents/coordinator_agent.py \
  src/agents/coordinator_calibrator.py \
  src/agents/lag_classifier.py \
  src/llm/event_schema.py
```

## 复现与防泄漏设计

项目中的关键防泄漏设计包括：

- 事件与价格对齐时使用 `publish_time <= prediction_time`；
- memory retrieval 使用 `as_of` 过滤未来事件；
- backtest 中对信号执行 shift，避免当期信号直接交易当期收益；
- LLM 结果缓存为 JSONL，便于复现实验；
- 所有 agent 输出结构化 `AgentMessage`，coordinator 不消费自由文本；
- coordinator calibrator 应只使用 validation prediction 训练，不能使用 test 区间。

## 方法边界

ELM-MA 更适合事件信息充分的中短期、低频、事件驱动预测场景。它不是高频交易系统，也不声称能够识别严格因果效应。Event-Lag Memory 提供的是历史类比证据，而不是事件因果效应估计。LLM event structuring 的可靠性仍依赖模型、prompt 和人工/规则校验质量。

## 输出目录

常见输出包括：

```text
outputs/models/          训练后的模型与校准器
outputs/predictions/     单股票或多股票预测结果
outputs/agent_logs/      agent-level evidence 日志
outputs/metrics/         预测、交易、延迟、校准指标
outputs/tables/          Markdown / LaTeX 论文表格
```

## License

This project is released under the MIT License. Third-party references retain their own licenses; see `REFERENCES.md` if available.
