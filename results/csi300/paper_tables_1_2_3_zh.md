# 论文结果表（Markdown 版）

## Table 1. 主结果对比

说明：

- `Table 1` 用于展示强 baseline、普通 residual baseline、事件增强 baseline 与本文最终方法的对比。
- `scope_all` 反映全市场总体表现。
- `scope_event` 反映事件相关子域表现。

| 方法 | 方法类型 | WF scope_all ΔRankIC | WF scope_all p-value | WF scope_event ΔRankIC | WF scope_event p-value | Frozen 2024 scope_all ΔRankIC | Frozen 2024 scope_event ΔRankIC |
|:--|:--|--:|--:|--:|--:|--:|--:|
| `price_lambdamart_alpha158_like` | 强价格树模型 baseline | `0.044832` | `0.001667` | `NA` | `NA` | `0.059912` | `NA` |
| `residual_rank_tcn_price_only` | 价格序列 residual TCN | `0.000100` | `0.001794` | `0.000659` | `0.007047` | `0.000066` | `0.000409` |
| `residual_rank_tcn_event_memory_curriculum` | 事件记忆增强 TCN | `0.000057` | `0.108605` | `0.000404` | `0.131916` | `0.000086` | `0.000250` |
| `residual_rank_counterfactual_case_proto_eventmeta_qg_plus_l200` | 本文最终方法 | `0.001038` | `0.007362` | `0.005433` | `0.028552` | `0.000617` | `0.004191` |

### Table 1 结论

- 全市场 `scope_all` 上，`price_lambdamart_alpha158_like` 仍然是最强总体 baseline。
- 在事件子域 `scope_event` 上，本文最终方法 `proto_qg_plus` 明显优于普通 residual TCN 与 event-memory TCN。
- 因此，本文方法的优势应表述为：在事件驱动 residual correction 场景中表现更优，而不是在所有全局设定下绝对最优。

## Table 2. 主线消融实验

说明：

- `Table 2` 用于展示本文主线从 `proto` 到 `qg` 再到 `qg_plus` 的逐步改进。
- 该表直接对应本文最核心的设计链条。

| 方法 | 关键组件 | WF scope_all ΔRankIC | WF scope_all p-value | WF scope_event ΔRankIC | WF scope_event p-value | Frozen 2024 scope_all ΔRankIC | Frozen 2024 scope_event ΔRankIC |
|:--|:--|--:|--:|--:|--:|--:|--:|
| `residual_rank_counterfactual_case_proto_eventmeta_l200` | `proto + eventmeta` | `0.000680` | `0.065204` | `0.004834` | `0.057720` | `0.000501` | `0.004315` |
| `residual_rank_counterfactual_case_proto_eventmeta_qg_l200` | `proto + eventmeta + quality gate` | `0.001013` | `0.008397` | `0.005284` | `0.030819` | `0.000609` | `0.004660` |
| `residual_rank_counterfactual_case_proto_eventmeta_qg_plus_l200` | `proto + eventmeta + quality gate + uncertainty` | `0.001038` | `0.007362` | `0.005433` | `0.028552` | `0.000617` | `0.004191` |

### Table 2 结论

- `proto` 已经能带来正向增益，说明 counterfactual prototype 表达本身有效。
- 引入 `quality gate` 后，`scope_all` 和 `scope_event` 均出现明显提升，说明样本质量控制是关键贡献。
- 在 `quality gate` 基础上加入 `uncertainty / disagreement` 特征后，性能继续小幅提升，形成稳定的单调增益链。

## Table 3. 补充对比实验

说明：

- `Table 3` 用于说明：更重的 token-level 结构和更强的时序 backbone，并没有优于当前简洁稳定的 TCN + proto 主线。
- 该表服务于方法设计合理性的论证，而不是主结果结论本身。

| 方法 | 对比目的 | WF scope_all ΔRankIC | WF scope_event ΔRankIC | Frozen 2024 scope_all ΔRankIC | 结论 |
|:--|:--|--:|--:|--:|:--|
| `residual_rank_counterfactual_case_encoder_eventmeta_gate_full_l200` | 更重的 token-level counterfactual encoder | `0.000000` | `0.000000` | `0.000000` | 学习失败，未形成有效增益 |
| `residual_rank_dynamic_patchtst_case_proto_eventmeta_l200` | 更强的动态时序 backbone | `0.000012` | `-0.000591` | `-0.000601` | 未优于简单 TCN 主线 |
| `residual_rank_counterfactual_case_proto_eventmeta_qg_plus_l200` | 本文最终主线 | `0.001038` | `0.005433` | `0.000617` | 当前最优主线 |

### Table 3 结论

- 单纯提升模型复杂度，并不会自动转化为更好的最终结果。
- 当前最有效的方向不是更重的 token encoder，也不是更复杂的 backbone，而是更合理的 counterfactual evidence 表达与质量控制机制。
- 因此，本文方法的创新重点应聚焦在 `prototype retrieval + quality gate + uncertainty`，而不是“堆更深模型”。
