FROM python:3.11-slim

WORKDIR /app

# 安装系统级依赖 (Chroma 需要)
RUN apt-get update && apt-get install -y \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# 复制依赖清单并安装
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 复制项目代码
COPY . .

# 强制离线（防联网下载模型）
ENV HF_HUB_OFFLINE=1

# 默认启动命令
CMD ["python", "src/rag_v1.py"]