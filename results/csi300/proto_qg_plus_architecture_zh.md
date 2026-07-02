# proto_qg_plus 主线架构图（中文版）

下面是当前实验主线 `proto_qg_plus` 的中文架构图，按数据流从左到右组织。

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

## 简化模块关系图

```text
基线预测样本
   + 价格因子
   + 离线检索分片缓存
          ↓
      样本面板构建
          ↓
   retrieval token 压缩
          ↓
    prototype 结构化特征
          ↓
      事件元信息拼接
          ↓
        质量门控
          ↓
 [价格序列输入] + [上下文特征输入]
          ↓
           TCN
          ↓
      residual 排序分数
          ↓
   与基线排序分数按 lambda 融合
          ↓
         最终排序分数
          ↓
 walk-forward / frozen 评估
```

## 各条流的含义

- `价格流`：价格因子序列，负责学习时序变化。
- `检索流`：历史 counterfactual 案例，先是 `cf_case_*`，后被压缩成 `cf_proto_*`。
- `事件流`：事件类型、影响方向、影响期限等元信息。
- `质量控制流`：决定检索特征该不该强介入。
- `融合流`：模型只学习 residual，最后叠加回基线排序。

## 当前最优版本

当前最佳实验配置为：

`residual_rank_counterfactual_case_proto_eventmeta_qg_plus_l200`

其核心组合为：

- TCN 主干
- Counterfactual retrieval prototype 特征
- Event meta 特征
- Quality gate
- Retrieval uncertainty / disagreement 特征
