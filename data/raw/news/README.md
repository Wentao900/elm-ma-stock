# 新闻 / 公告数据获取指南

本目录的目标文件是 **`news_raw.parquet`**，schema 必须是
`[news_id, stock_id, publish_time, title, content, source]`。
下游 `scripts/01_llm_structure_events.py` 会把它转成结构化事件。

## 1. 推荐路径 — A 股研究

### 1.1 巨潮公告（首选，历史完整、官方、合规）

```bash
# 装 akshare（已在 requirements.txt 中）
pip install akshare

# 在 configs/news.yaml 中开启 cninfo_announcements，然后:
python scripts/00b_fetch_news.py --config configs/news.yaml \
    --universe configs/universe.yaml
```

巨潮资讯（cninfo.com.cn）是上交所 / 深交所指定的官方信披平台，
公告内容公开免费、可商用引用、可长期回溯。
akshare 通过其公开搜索接口拉取，无需登录。

**预计产出**：
- 时间窗 2020-01-01 ~ 2024-12-31
- universe 18 只股票
- 每只股 ~300–1500 条公告，合计 1 万 ~ 3 万行

### 1.2 东方财富个股新闻（补充近期）

同样在 `configs/news.yaml` 中开启 `eastmoney_news`。
**注意**：东方财富 `stock_news_em` 接口只返回每只股最近 ~100 条，
适合做"上线后实时增量"，**不适合**做几年的回测历史。

### 1.3 财联社电报（市场宽信息，默认关）

`stock_zh_a_alerts_cls` 拉所有市场电报，不区分个股。
打开后下游 LLM 会基于标题/正文自动识别相关股票。SNR 低，默认关。

---

## 2. 推荐路径 — 美股或论文复现

### 2.1 FNSPID（**Apache-2.0，强推**）

> Dong, Z. et al. *FNSPID: A Comprehensive Financial News Dataset in Time
> Series*. KDD 2024.
> Repo: https://github.com/Zdong104/FNSPID_Financial_News_Dataset
> Data: https://huggingface.co/datasets/Zihan1004/FNSPID

下载后：

```bash
python scripts/00c_load_public_news.py --dataset fnspid \
    --input  data/raw/news/public/fnspid_2023.csv \
    --output data/raw/news/news_raw.parquet
```

### 2.2 Astock（A 股，研究用途）

> Zou, J. et al. *Astock: A New Dataset and Automated Stock Trading based
> on Stock-specific News Analyzing Model*. arXiv:2206.06606, 2022.
> Repo: https://github.com/JinanZou/Astock

License 限学术研究用途，发表论文需引用原文。

```bash
python scripts/00c_load_public_news.py --dataset astock \
    --input  data/raw/news/public/astock_news.parquet \
    --output data/raw/news/news_raw.parquet
```

### 2.3 其它公开数据集

| 名称 | 范围 | License | 链接 |
|---|---|---|---|
| EDT (Event-Driven Trading) | 美股新闻 + 事件标注 | CC-BY-4.0 | https://github.com/Zhihan1996/TradeTheEvent |
| CMIN-CN | 中文金融新闻多模态 | 研究用途 | https://github.com/BigRoddy/CMIN-Dataset |
| Bloomberg/Reuters Replication | 美股 | 研究用途 | https://github.com/philipperemy/financial-news-dataset |
| StockNet | 美股 + 推特 | 研究用途 | https://github.com/yumoxu/stocknet-dataset |

---

## 3. 自定义来源 — 通用 CSV / Parquet

如果你已有内部数据库 / 商业数据源（Wind / 同花顺 / Tushare Pro 等），
导出成 CSV 后用 `--dataset generic` 加列名映射即可：

```bash
python scripts/00c_load_public_news.py --dataset generic \
    --input  my_export.csv --output data/raw/news/news_raw.parquet \
    --column_map '{"日期":"publish_time","代码":"stock_id","标题":"title","正文":"content","来源":"source"}'
```

---

## 4. 合规要点（请务必阅读）

1. **不要爬被禁的源头**：任何要求登录、付费墙、明确 `robots.txt: Disallow`
   的接口，本仓库都不提供抓取代码。akshare 走的都是各家公开的对外查询
   接口；但**最终责任在使用者**——请遵守对方 ToS。
2. **限速**：`configs/news.yaml` 默认 `sleep_seconds: 1.0`，请勿调到 0。
3. **不可商用**：免费数据源（akshare / 巨潮 / 东方财富 / 财联社）
   **仅供个人研究**。商用必须找对方签数据 license。
4. **数据集引用**：使用 FNSPID / Astock / EDT 等学术数据集时，**必须**
   在论文中按上游要求引用原文 + 数据集 DOI。

---

## 5. 一切就绪后

```bash
# 1) 价格（用 akshare 自动拉）
python scripts/00_prepare_data.py --config configs/data.yaml

# 2) 新闻 / 公告（任选 2a 或 2b）
# 2a) 直接抓
python scripts/00b_fetch_news.py --config configs/news.yaml \
    --universe configs/universe.yaml

# 2b) 加载公开数据集
python scripts/00c_load_public_news.py --dataset fnspid \
    --input data/raw/news/public/fnspid.parquet \
    --output data/raw/news/news_raw.parquet

# 3) LLM 结构化（无 key 自动走规则回退）
python scripts/01_llm_structure_events.py \
    --input  data/raw/news/news_raw.parquet \
    --output data/processed/event_table_llm.parquet \
    --config configs/llm.yaml
```
