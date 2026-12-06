```markdown
# RAG 系统现场运维手册 (Runbook)

## 1. 现象：启动时无法拉取 HuggingFace 模型
- **判断**：容器启动时报错 `Connection error` 或 `HF_HUB_OFFLINE`。
- **动作**：确认宿主机的 `~/.cache/huggingface/hub` 下已有模型缓存，且 `docker-compose.yml` 挂载了该目录。

## 2. 现象：容器内无法连接本地 Ollama
- **判断**：云端降级失败，报错 `Connection refused: localhost:11434`。
- **动作**：在 Mac 上确保 Ollama 应用已打开。如果是 Linux 服务器，确保容器使用了 `--add-host=host.docker.internal:host-gateway`。

## 3. 现象：云端 API 提示 429 Too Many Requests
- **判断**：请求过于频繁，触发限流。
- **动作**：系统会自动触发熔断并降级至本地模型。如需恢复云端，等待 10s 冷却后，系统会自动半开探针。

## 4. 现象：向量库连接超时或报错
- **判断**：`chroma_db` 目录损坏或权限不足。
- **动作**：检查宿主机目录权限 `chmod -R 777 chroma_db`，或重新运行 `python src/ingest.py` 重建库。