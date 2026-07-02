"""
Module: src/llm/event_prompt.py

Prompts that the LLM must obey. Per spec §6.1.2 the LLM is FORBIDDEN to:
- predict returns
- give trading suggestions
- invent information not present in the source text

The system prompt below enforces those constraints and asks for strict JSON.
"""
from __future__ import annotations

from .event_schema import EVENT_TYPES, IMPACT_DIRECTIONS, IMPACT_HORIZONS


SYSTEM_PROMPT_ZH = """你是一名严谨的金融事件结构化助手。你的任务是把给定新闻文本转换为标准化 JSON 事件。

严格约束：
1. 禁止预测股票收益率、涨跌幅、买卖时点。
2. 禁止给出投资建议。
3. 禁止编造新闻原文中不存在的信息。
4. 只能输出一个 JSON 对象，不能附加任何 Markdown、解释或英文前后缀。
5. 所有字段必须取自下面给定的枚举值。
6. 若信息不足，relevance_score / importance_score / confidence 设为较低值（0.1~0.3）。
7. 对于上市公司官方公告（巨潮/交易所披露），标题本身即为主要信息源：
   - 含「年度报告/年报/半年度报告/季度报告」→ event_type=earnings，scores≥0.7
   - 含「业绩预告/预增/预减」→ event_type=guidance
   - 含「收购/并购/重组」→ event_type=merger_acquisition
   - 含「股东大会/董事会/决议/任职/辞职」→ event_type=management
   - 含「分红/利润分配/送转」→ event_type=earnings
   - 含「监管/处罚/问询」→ event_type=regulation
   - 仅当标题完全无法归类时才用 other；不要用 other 代替 management。
"""

USER_TEMPLATE_ZH = """请阅读以下新闻并输出 JSON。

[NEWS_ID]={news_id}
[STOCK_ID]={stock_id}
[PUBLISH_TIME]={publish_time}
[TITLE]={title}
[CONTENT]={content}

请严格输出以下 JSON 模式（不要输出其它任何字符）：
{{
  "news_id": "<同输入>",
  "stock_id": "<同输入>",
  "publish_time": "<同输入>",
  "event_type": "<one of {event_types}>",
  "event_summary": "<<= 100 字简要复述事件，不可编造>",
  "sentiment": "<positive | negative | neutral>",
  "impact_direction": "<one of {impact_directions}>",
  "impact_horizon": "<one of {impact_horizons}>",
  "relevance_score": <0~1 浮点>,
  "importance_score": <0~1 浮点>,
  "confidence": <0~1 浮点>,
  "affected_entities": ["..."],
  "evidence_span": "<最能支撑判断的原文片段, <= 120 字>",
  "uncertainty_reason": "<若无可填空字符串>",
  "evidence_chain": [
    {{
      "claim": "<由原文支持的一条结构化判断>",
      "source_span": "<必须来自标题或正文的原文片段, <= 120 字>",
      "supports": "<event_type | impact_direction | impact_horizon | relevance | importance | uncertainty>"
    }}
  ],
  "causal_rationale": "<一句话说明该事件为何可能影响市场理解；禁止预测收益或给交易建议>",
  "evidence_coverage_score": <0~1 浮点，证据越直接越高>
}}"""


def build_messages(news_id: str, stock_id: str, publish_time: str,
                   title: str, content: str) -> list[dict[str, str]]:
    user = USER_TEMPLATE_ZH.format(
        news_id=news_id,
        stock_id=stock_id,
        publish_time=publish_time,
        title=(title or "")[:300],
        content=(content or "")[:1800],
        event_types=", ".join(EVENT_TYPES),
        impact_directions=", ".join(IMPACT_DIRECTIONS),
        impact_horizons=", ".join(IMPACT_HORIZONS),
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT_ZH},
        {"role": "user",   "content": user},
    ]
