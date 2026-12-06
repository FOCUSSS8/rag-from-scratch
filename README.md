# 🏦 金融 RAG 知识库 (交付版)

一个从零手写、面向私有化交付的 RAG 知识库系统。支持云端生成、本地断网降级、双路混合检索。

## 🚀 一键启动
```bash
# 1. 确保本地模型已拉取
ollama run qwen2.5:3b
# 2. 配置密钥
cp .env.example .env # 填入 DEEPSEEK_API_KEY
# 3. 启动
docker compose run --rm -it rag-app python src/rag_v1.py
📊 核心评测指标 (Recall@5)
检索方法	整体召回率	精确标识符类	语义理解类
DENSE	93.3%	100.0%	87.5%
BM25	86.7%	92.9%	81.2%
HYBRID (RRF)	93.3%	100.0%	87.5%
🛡️ 高可用特性
混合检索：Dense (bge-small) + BM25 (jieba) 融合，解决纯向量对精确编号（如股票代码）无感知的问题。

三态熔断：云 API 失败 3 次自动 OPEN，冷却 10s 后放行探针，防止系统雪崩。

自动降级：云端断网时，自动切换本地 qwen2.5:3b，并携带 degraded_reason 标记。

📁 目录结构
src/: 核心代码 (hybrid.py, llm/, ingest.py)

eval/: 40 条分轨评测集 (cases.yaml) 与评测脚本

deploy/: 环境配置 (cloud.yaml, air-gapped.yaml) 与 runbook.md