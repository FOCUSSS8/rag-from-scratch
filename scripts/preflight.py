import os
import sys
import socket
import requests
from pathlib import Path 
import yaml

def check_disk_space(min_gb=5):
    """检查磁盘空间"""
    import shutil
    total, used, free = shutil.disk_usage("/")
    free_gb = free // (2**30)
    if free_gb < min_gb:
        return False, f"磁盘空间不足, 剩余 {free_gb}GB, 至少需要 {min_gb}GB"
    return True, f"磁盘空间充足 ({free_gb}GB 可用)"

def check_ollama():
    """检查本地 Ollama 服务是否可达, 以及模型是否已拉取"""
    try:
        response = requests.get("http://localhost:11434/api/tags", timeout=3)
        if response.status_code == 200:
            models = [m['name'] for m in response.json().get('models', [])]
            # 检查是否有 qwen2.5:3b 或 qwen2.5-local
            has_model = any("qwen2.5" in m for m in models)
            if has_model:
                return True, f"Ollama 可达, 已发现本地模型: {models}"
            else:
                return False, "Ollama 可达, 但未找到 qwen2.5 模型。请运行 'ollama run qwen2.5:3b"
    except requests.exceptions.ConnectionError:
        return False, "Ollama 服务不可达。请确保已启动 Ollama 应用。"
    except Exception as e:
        return False, f"Ollama 检查异常: {e}"

def check_chroma():
    """检查 Chroma 向量库目录权限"""
    chroma_dir = Path("./chroma_db")
    if not chroma_dir.exists():
        return False, "未找到 ./chroma_db 目录, 请先运行 ingest.py 构建向量库。"
    if not os.access(chroma_dir, os.W_OK):
        return False, "Chroma 目录不可写, 请检查权限。"
    return True, "Chroma 向量库目录可写。"

def check_embedding_cache():
    """检查 HuggingFace 模型缓存"""
    # 默认缓存路径在 ~/.cache/huggingface/hub 下
    cache_path = Path.home() / ".cache/huggingface/hub/models--BAAI--bge-small-zh-v1.5"
    if not cache_path.exists():
        return False, "未找到 bge-small-zh 模型缓存, 离线环境下将无法启动。"
    return True, "bge-small-zh 模型缓存就绪。"

def check_internet():
    """检查外网连通性 (用于云端 LLM) """
    try:
        # 尝试连接 DeepSeek API
        requests.get("https://api.deepseek.com", timeout=3)
        return True, "外网连通 (可访问 DeepSeek)。"
    except:
        return False, "外网不可达, 云端 LLM 将不可用, 系统将自动降级。"

def main():
    print("🔍 === RAG 系统预检 (Preflight Check) ===")

    # 读取环境配置
    env_file = sys.argv[1] if len(sys.argv) > 1 else "deploy/env/cloud.yaml"
    if not Path(env_file).exists():
        print(f"❌ 找不到配置文件: {env_file}")
        sys.exit(1)

    with open(env_file, "r", encoding="utf-8") as f:
        env_config = yaml.safe_load(f)

    print(f"📦 目标环境: {env_config.get('environment')}")
    print("-" * 40)

    all_passed = True

    # 1. 磁盘检查 (所有环境必查)
    ok, msg = check_disk_space()
    print(f"{'✅' if ok else '❌'} 磁盘空间: {msg}")
    if not ok: all_passed = False

    # 2. Chroma 目录检查 (所有环境必查)
    ok, msg = check_chroma()
    print(f"{'✅' if ok else '❌'} 向量库目录: {msg}")
    if not ok: all_passed = False

    # 3. 模型缓存检查 (所有环境必查)
    ok, msg = check_embedding_cache()
    print(f"{'✅' if ok else '❌'} 模型缓存: {msg}")
    if not ok: all_passed = False

    # 4. Ollama 检查 (如果是 air-gapped, 必须通过)
    if env_config.get('llm_provider') == 'ollama':
        ok, msg = check_ollama()
        print(f"{'✅' if ok else '❌'} 本地模型: {msg}")
        if not ok: all_passed = False

    # 5. 外网检查 (如果是 cloud, 外网不通只警告, 不阻断, 因为有降级链)
    if env_config.get('environment') == 'cloud':
        ok, msg = check_internet()
        if not ok:
            print(f"⚠️ 外网状态: {msg} (将使用降级链)")
        else:
            print(f"✅ 外网状态: {msg}")

    print("-" * 40)
    if all_passed:
        print("🎉 预检通过! 系统已准备好启动。")
    else:
        print("🛑 预检未通过, 请先修复上述 ❌ 问题。")
        sys.exit(1)

if __name__ == "__main__":
    main()