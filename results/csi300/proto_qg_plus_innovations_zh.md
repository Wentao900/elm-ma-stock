# proto_qg_plus 主线创新点总结

当前实验主线的最佳版本是：

`residual_rank_counterfactual_case_proto_eventmeta_qg_plus_l200`

这条线最重要的创新，不在于简单替换一个 backbone，而在于把“历史案例检索”真正变成了一个可以稳定训练、可控注入、可解释分析的结构化增益模块。

## 创新点一：把高维 counterfactual case token 压缩成可学习的 prototype 结构特征

原始的 counterfactual 检索结果是 `cf_case_*` 形式的 top-k 案例 token。它们信息量大，但也有三个问题：

- 维度高，直接喂给大模型容易训练不稳
- 噪声重，不同样本的检索质量差异很大
- token 级检索结果难以直接形成稳定的跨样本归纳

当前主线没有继续沿着“更重的 token-level transformer 编码器”硬推，而是把检索结果压缩成一组低维 prototype 特征，即 `cf_proto_*`。

这一步的核心不是普通 pooling，而是把历史案例重新表达为几类结构化统计量：

- 收益响应统计：如均值、波动、绝对值强度
- 相似度统计：如 mean、max、std
- 事件一致性统计：如 same_event、same_direction、same_regime
- 结构对比统计：如 support minus contradict、support minus control
- 排序支持强度：如 rank decay、confidence 聚合

这样做的意义在于：

- 把“离散历史案例”转成“连续可学习证据”
- 把高方差 retrieval token 变成低方差 prototype 表达
- 让模型学到的不是某几个具体历史片段，而是“哪类历史证据组合会推动排序修正”

这使 counterfactual 信息第一次真正从检索结果，变成了主模型可以稳定利用的特征空间。

## 创新点二：把历史证据拆成 support / contradict / control 三路反事实结构，而不是单路相似案例召回

传统相似案例检索通常只回答一个问题：过去有没有类似情况。

这条主线回答的是三个问题：

- support：过去有哪些案例支持当前信号继续成立
- contradict：过去有哪些案例提示当前信号可能失效或反转
- control：过去有哪些中性或基准案例，可作为背景参照

这不是简单多召回几路样本，而是把历史证据组织成一个反事实决策结构。

模型最终看到的不是“有多少相似案例”，而是：

- 支持证据是否强于反驳证据
- 当前样本是否只是和基准背景相似，而不是和有效事件相似
- 正反两类历史证据之间是否存在显著张力

因此主线中的很多关键特征，本质上都不是单点统计，而是证据差：

- `support_minus_contradict`
- `support_minus_control`
- `contradict_minus_control`
- 各类 confidence gap
- 各类 event edge / net edge

这个设计把 retrieval 从“相似样本补充器”提升成了“历史证据裁决器”。  
对排序修正任务而言，这比单纯增加更多时序容量更接近真正的创新点。

## 创新点三：引入 quality gate 与不确定性建模，让检索特征按样本质量自适应介入

历史检索最大的实际问题不是“有没有信息”，而是“什么时候这些信息可信”。

如果把所有 retrieval 特征无差别注入模型，常见结果是：

- 高质量样本受益
- 低质量样本被噪声拖累
- 模型整体学成保守解，甚至直接放弃使用 retrieval

当前主线通过两层机制解决了这个问题。

第一层是 quality gate。

模型先根据 `sample_quality_score` 判断当前样本是否适合强使用 retrieval prototype：

- 高质量样本：保留并强化检索特征
- 低质量样本：弱化或置零相关 prototype 特征，回退到更稳的紧凑事件记忆特征

这一步的本质，是把“是否相信检索”变成显式建模，而不是交给模型自己在噪声里盲学。

第二层是不确定性与分歧建模。

即使样本通过了质量门控，检索结果内部仍可能存在冲突。因此主线继续构造了一组 reliability 特征，例如：

- 熵：检索权重是否过于分散
- sign conflict：历史收益方向是否互相打架
- disagreement：support 与 contradict 是否同时很强
- confidence gap：不同证据流之间置信度差距是否足够明显
- uncertainty / edge：当前历史证据净优势是否明确

这让模型不只知道“检索到了什么”，还知道“这些检索结果内部是否一致、是否可靠、是否值得推动更强的 residual 修正”。

这一步非常关键，因为它把 retrieval 从静态特征输入，提升成了带置信控制的条件化证据模块。

## 三个创新点之间的关系

这条主线不是三个孤立技巧，而是一套串联结构：

1. 先把高维案例 token 压缩成稳定的 prototype 表达
2. 再把历史证据组织成 support / contradict / control 三路反事实结构
3. 最后用质量门控和不确定性建模，决定这些证据该以多大强度介入

因此它解决的不是单点性能问题，而是一个完整问题链：

- 检索结果太重，怎么变成稳定特征
- 历史案例不止有“像不像”，怎么表达“支持还是反驳”
- 检索本身有噪声，怎么控制它对主模型的副作用

## 为什么这条线比“直接上更重 transformer”更有创新价值

实验上已经验证，重型 case-token encoder 与 retrieval gate 的路线虽然更复杂，但没有转化成有效收益，甚至出现学习塌缩。

当前最优主线反而说明：

- 堆更重的 transformer，并不自动等于更强实验
- 关键不在于把 token 编码得更复杂
- 关键在于把历史证据表达成更适合排序修正任务的结构

因此这条线的创新重点，应该定义为：

“面向 residual rank correction 的 counterfactual prototype retrieval framework”

而不是：

“又设计了一个更深的时序网络”

## 一句话概括

这条主线最核心的创新，是把历史 counterfactual 检索从一个高噪声、难训练的案例匹配过程，重构成了一个带有正反证据对比、质量门控和不确定性控制的结构化原型推理模块，并将其稳定注入 residual rank 学习流程。
