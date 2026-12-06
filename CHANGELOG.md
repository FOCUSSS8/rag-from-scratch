# 开发日志 (Changelog)

> 记录从零手写 RAG 知识库的 6 周核心里程碑。虽然初始代码由于赶进度合并为一次提交，但开发的心路历程都在这里。

## [v1.0.0] - 2026-12-06

### 🚀 核心功能交付
- **W1 骨架期**：从空目录手写 120 行 RAG，跑通全链路，发现按 400 字硬切会导致“综合权利”被切断的痛点。
- **W2 检索层**：手写 BM25（jieba分词）和 RRF 融合公式 `1/(60+rank)`。通过实验证明 Dense 在“A123 vs A124”上的盲区，混合检索成功互补。
- **W3 评测周**：自建 40 条分轨评测集（Semantic / Identifier / Refuse）。跑出真实数据：**Hybrid 整体 Recall@5 达到 93.3%**。
- **W4 高可用**：手写 60 行三态熔断器（CLOSED / OPEN / HALF_OPEN），实现云端 DeepSeek 失败时自动降级到本地 Qwen2.5-3b，并打上 `degraded` 标记。
- **W5 交付件**：编写 preflight 体检脚本；使用 Colima + Docker 打包。**在断网环境下成功实现本地降级验证**。
- **W6 Agent 接口**：使用 MCPServer 暴露 `query_knowledge_hub` 工具，提供 `allow_degraded` 参数供 Agent 决策。

### 🐛 踩坑与修复记录
- 修复了 `jieba.cut(chunks)` 的变量名笔误引发的崩溃。
- 修复了容器内由于没有 MPS 设备导致的 PyTorch 报错，改为自适应设备 (`mps` vs `cpu`)。
- 解决了 Docker 环境下 `transformers` 版本漂移导致的 `TextEncodeInput` 报错。

### 📌 待办事项 (如果重做)
- [ ] 引入 Cross-Encoder (如 bge-reranker) 对 RRF 的 Top20 做二次精排。
- [ ] 增加流式输出（Streaming），提升前端交互体验。
- [ ] 将评测脚本接入 CI/CD，每次修改代码自动跑回归。