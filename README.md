# 🏦 金融 RAG 知识库（交付版）

一个从零手写、面向私有化交付的 RAG 知识库系统：云端生成 + 本地断网降级 + 双路混合检索 + 块级评测。

## 🚀 一键启动

```bash
# 1. 拉取本地模型
ollama run qwen2.5:3b

# 2. 配置密钥
cp .env.example .env      # 填入 DEEPSEEK_API_KEY

# 3. 启动
docker compose run --rm -it rag-app python src/rag_v1.py
```

## 📊 检索评测（块级 Recall@5，40 条用例）

| 方法 | Recall@5 | MRR@5 |
|---|---|---|
| DENSE（bge-small-zh） | **90.00%** | **0.721** |
| BM25（jieba） | 83.33% | 0.573 |
| HYBRID（RRF, k=60, depth=20） | 86.67% | 0.701 |
| *两路 top-5 并集（融合类策略上限）* | *93.33%* | — |
| *两路 top-20 候选池（重排类策略上限）* | *96.67%* | — |

**单路故障分轨：**

| 场景 | Recall@5 |
|---|---|
| 正常（双路） | 86.67% |
| dense 超时 → 降级到 BM25 | 83.33% |
| bm25 返回空 → 只剩 DENSE | 90.00% |

> **结论：在这套 10 篇 / 136 块的语料上，RRF 融合是负收益。**
> 融合「奖励共识、惩罚单边」，把两条"单路独有命中"（q04 仅 DENSE 排第 3、q06 仅 BM25 排第 5）挤出了 top5；
> 而这两条方向相反，任何固定权重都只能救一个。融合甚至不如「bm25 挂掉、只剩 DENSE」（90%）。
> 下一步改成「并集召回 + Cross-Encoder 重排」，候选池上限 96.67%。

完整数据、分轨、逐条失败归因见 **[eval/REPORT-v3.md](eval/REPORT-v3.md)**；
gold 的逐条审计（修订了 16 条）见 **[eval/gold-audit.md](eval/gold-audit.md)**。

## 🧪 评测怎么跑

```bash
# 主结果 + 分轨（正常 / dense 故障 / bm25 故障）
python eval/run_eval.py --cases eval/cases_v3.yaml --all

# RRF 的 k 敏感度 / 权重敏感度
python eval/run_eval.py --cases eval/cases_v3.yaml --sweep-k 5,10,20,60
python eval/run_eval.py --cases eval/cases_v3.yaml --sweep-w 1:1,2:1,3:1

# 拒答准确率（会真实调用 LLM，慢）
python eval/run_eval.py --cases eval/cases_v3.yaml --with-refusal
```

评测脚本的能力：块级召回 / 统一 k / MRR / 分轨 / 拒答 / gold 存在性校验 / 结果落盘 JSON。

## 🛡️ 高可用特性

- **双路混合检索**：Dense（bge-small）+ BM25（jieba），RRF 融合，单路失败不阻断查询
- **三态熔断**：云 API 连续失败 3 次进入 OPEN，冷却 10s 后放行探针，防止雪崩
- **自动降级**：云端不可用时切到本地 `qwen2.5:3b`，返回体带 `degraded` / `degraded_reason` 标记
- **交付自检**：`scripts/preflight.py` 部署前输出环境报告（显存 / 模型缓存 / 连通性 / 磁盘）

## 📁 目录结构

```
src/           hybrid.py（双路召回+RRF）、llm/（抽象层/熔断/路由）、ingest.py、rag_v0.py、rag_v1.py、mcp_server.py
eval/          cases_v3.yaml（40 条块级用例）、run_eval.py、REPORT-v3.md、gold-audit.md、results/
scripts/       preflight.py、annotate_gold.py（gold 标注助手）、fetch_reranker.py（可选，重排模型下载）
deploy/        env/cloud.yaml、env/air-gapped.yaml、runbook.md
docs/          10 篇中文财经语料（136 块）
notes/         靶子清单（踩坑记录）
```
