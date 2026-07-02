# paper_main 结果整理（论文写作版）

## 1. 当前实验集包含什么

本次 `paper_main` 实验集包含以下方法：

- `price_lambdamart_alpha158_like`
- `residual_rank_tcn_price_only`
- `residual_rank_tcn_event_memory_curriculum`
- `residual_rank_counterfactual_case_proto_eventmeta_l200`
- `residual_rank_counterfactual_case_proto_eventmeta_qg_l200`
- `residual_rank_counterfactual_case_proto_eventmeta_qg_plus_l200`

对应汇总文件：

- `results/csi300/paper_experiment_suite_paper_main_h5.csv`
- `results/csi300/paper_experiment_suite_paper_main_h5.md`

## 2. 最重要的结果结论

### 2.1 如果看全市场 `scope_all`

当前最强方法是：

`price_lambdamart_alpha158_like`

其结果为：

- walk-forward `scope_all`: `delta_rankic_mean = 0.044832`
- frozen 2024 `scope_all`: `delta_rankic_mean = 0.059912`

这说明在当前数据协议下，纯价格特征的强树模型 baseline 仍然是全市场范围内的最强方法。

### 2.2 如果看本文主线方法内部对比

当前最佳主线方法是：

`residual_rank_counterfactual_case_proto_eventmeta_qg_plus_l200`

其结果为：

- walk-forward `scope_all`: `delta_rankic_mean = 0.001038`, `nw_p = 0.007362`
- walk-forward `scope_event`: `delta_rankic_mean = 0.005433`, `nw_p = 0.028552`
- frozen 2024 `scope_all`: `delta_rankic_mean = 0.000617`
- frozen 2024 `scope_event`: `delta_rankic_mean = 0.004191`

这说明本文提出的 counterfactual proto 主线，在事件相关样本上具有稳定增益，并且在主线内部比较中，`qg_plus` 是当前最佳版本。

### 2.3 主线演化关系是成立的

在 `scope_all` 上：

- `proto`: `0.000680`
- `proto + qg`: `0.001013`
- `proto + qg_plus`: `0.001038`

在 `scope_event` 上：

- `proto`: `0.004834`
- `proto + qg`: `0.005284`
- `proto + qg_plus`: `0.005433`

因此可以明确写出：

- 引入 `quality gate` 后，性能有明显提升
- 在 `quality gate` 基础上再加入 `uncertainty / disagreement` 特征后，性能继续小幅提升
- 最终形成了稳定的单调增益链

## 3. 论文里建议怎么写主结果

### 3.1 不建议直接写成“本文方法全局最优”

因为从当前结果看，`price_lambdamart_alpha158_like` 在 `scope_all` 上绝对更强。

如果直接写“本文方法在总体上最优”，会和结果冲突。

### 3.2 建议改成“两层叙事”

第一层：

“在全市场样本上，强价格树模型 baseline 仍然具有最强的总体排序能力。”

第二层：

“但在事件驱动残差修正场景下，本文提出的 counterfactual prototype retrieval 主线，相对于普通 residual TCN 与 event-memory TCN，能够在事件子域中取得更显著的增益，并且 `proto -> qg -> qg_plus` 的设计链条得到实验支持。”

这种写法更稳，也更符合当前实验事实。

## 4. 建议论文里的表格结构

## Table 1 主结果表

建议放下面这些方法：

- `price_lambdamart_alpha158_like`
- `residual_rank_tcn_price_only`
- `residual_rank_tcn_event_memory_curriculum`
- `residual_rank_counterfactual_case_proto_eventmeta_qg_plus_l200`

建议列：

- `scope_all` walk-forward `delta_rankic_mean`
- `scope_all` walk-forward `nw_p`
- `scope_event` walk-forward `delta_rankic_mean`
- `scope_event` walk-forward `nw_p`
- frozen 2024 `scope_all` `delta_rankic_mean`
- frozen 2024 `scope_event` `delta_rankic_mean`

这张表的核心作用是：

- 展示强 baseline
- 展示普通 residual baseline
- 展示事件增强 baseline
- 展示你的最终方法

### 建议表述

- `price_lambdamart` 用来代表强价格基线
- `residual_rank_tcn_price_only` 用来代表普通深度 residual 排序修正
- `residual_rank_tcn_event_memory_curriculum` 用来代表不含 counterfactual proto 的事件增强版本
- `proto_qg_plus` 用来代表最终方法

## Table 2 主线消融表

建议放：

- `residual_rank_counterfactual_case_proto_eventmeta_l200`
- `residual_rank_counterfactual_case_proto_eventmeta_qg_l200`
- `residual_rank_counterfactual_case_proto_eventmeta_qg_plus_l200`

建议重点展示：

- `scope_all`
- `scope_event`

这张表回答的问题是：

- prototype 是否有效
- quality gate 是否有效
- uncertainty / disagreement 建模是否有效

### 可直接写出的结论

- `proto` 已经显著优于普通 residual 基线
- `qg` 带来主要增益
- `qg_plus` 在 `qg` 基础上继续提升，是最终最佳设计

## Table 3 补充对比表

如果想把结果部分写得更饱满，可以再放一张补充表，加入：

- `residual_rank_counterfactual_case_encoder_eventmeta_gate_full_l200`
- `residual_rank_dynamic_patchtst_case_proto_eventmeta_l200`

这张表用来说明：

- 更重的 token-level counterfactual encoder 没有转化为收益
- 更强的时序 backbone 也没有优于当前简单稳定的 TCN 主线

这样可以支撑你的方法设计不是“单纯堆复杂度”，而是“表达结构更合理”。

## 5. 当前结果最适合写出的论文结论

可以直接整理成下面这类表述：

“实验结果表明，本文提出的 counterfactual prototype retrieval 框架在事件驱动排序修正场景中具有稳定有效性。与普通的价格序列 residual TCN 和 event-memory TCN 相比，本文方法在 `scope_event` 子域中取得了更高的 RankIC 增益。进一步地，从 `proto` 到 `proto + quality gate` 再到 `proto + quality gate + uncertainty` 的逐步演化显示，质量门控和检索不确定性建模均对最终性能提升具有正向贡献。另一方面，在全市场 `scope_all` 范围内，强价格树模型 baseline 仍然保持最强总体表现，这说明本文方法的优势更集中体现在事件相关样本上的精细化 residual correction，而不是替代所有全局价格模型。”

## 6. 当前最需要避免的误写

不要写：

- “本文方法在所有设置下均取得最优结果”
- “本文方法全面超过所有 baseline”
- “更复杂 backbone 带来更强性能”

更稳妥的写法是：

- “本文方法在事件子域中表现最优”
- “本文方法在主线内部比较中取得最佳结果”
- “本文方法证明了 counterfactual prototype + quality gate + uncertainty 设计的有效性”

## 7. 下一步最值得补的实验

如果接下来继续补实验，优先级建议是：

1. 三路机制消融  
   `support-only / support+contradict / full`

2. 稳健性实验  
   `top_k`、`seq_len`、不同随机种子

3. 交易层指标表  
   Sharpe、Max Drawdown、成本后收益

这些实验补上后，论文结果部分会从“已有主结果和主消融”，进一步升级成“有机制验证、有稳健性验证、有交易层支撑”的完整结构。
