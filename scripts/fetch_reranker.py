#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
把重排模型下载到本地缓存（之后就能离线用）。

为什么要单独一个脚本：hybrid.py 里设了 HF_HUB_OFFLINE=1，评测脚本会继承这个环境变量，
第一次下载必须在"允许联网"的进程里做，否则报 Could not reach the Hub。

用法：
  python scripts/fetch_reranker.py                 # 直连 huggingface
  python scripts/fetch_reranker.py --mirror        # 走 hf-mirror.com（国内推荐）
  python scripts/fetch_reranker.py --clean         # 先删掉残缺缓存再下（上次下了一半就用这个）
  python scripts/fetch_reranker.py --mirror --clean
  python scripts/fetch_reranker.py --model BAAI/bge-reranker-v2-m3

说明：
  - 默认关闭 xet 分块传输（HF_HUB_DISABLE_XET=1）。xet 在断流时会卡在 "reconstructing file"，
    国内网络下用普通 HTTP 下载更稳。
  - 下载是断点续传的：中断后再跑一次会接着下，不会从头来。
  - 下完会检查权重文件是否存在且 > 100MB，再用一对样例验证打分方向。
"""

import argparse
import os
import shutil
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="BAAI/bge-reranker-base")
ap.add_argument("--mirror", action="store_true", help="使用 https://hf-mirror.com")
ap.add_argument("--clean", action="store_true", help="先删除本地残缺缓存再下载")
ap.add_argument("--no-xet", action="store_true", default=True, help="关闭 xet 分块传输（默认已关）")
args = ap.parse_args()

# 允许联网
os.environ.pop("HF_HUB_OFFLINE", None)
os.environ.pop("TRANSFORMERS_OFFLINE", None)
if args.mirror:
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
if args.no_xet:
    os.environ["HF_HUB_DISABLE_XET"] = "1"

repo = args.model
cache_dir = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
local = cache_dir / ("models--" + repo.replace("/", "--"))

if args.clean and local.exists():
    print(f"🧹 删除残缺缓存：{local}")
    shutil.rmtree(local, ignore_errors=True)

print(f"⬇️  下载 {repo}")
print(f"   缓存目录：{local}")
print(f"   端点：{os.environ.get('HF_ENDPOINT', 'https://huggingface.co')}")
print("   （首次约 1.1GB；中断后重跑会续传）\n")

try:
    from huggingface_hub import snapshot_download
except Exception as e:
    sys.exit(f"❌ 缺少 huggingface_hub：{e}\n   先 pip install -U huggingface_hub")

try:
    path = snapshot_download(repo_id=repo, max_workers=4)
except Exception as e:
    sys.exit(
        f"❌ 下载失败：{type(e).__name__}: {e}\n\n"
        "   按顺序试：\n"
        "     1) python scripts/fetch_reranker.py --clean --mirror   （走国内镜像 + 清掉残缺文件）\n"
        "     2) 开代理，再 python scripts/fetch_reranker.py --clean\n"
        "     3) 手动下：HF_ENDPOINT=https://hf-mirror.com hf download " + repo + "\n"
    )

# 校验权重文件
weights = [p for p in Path(path).glob("*.safetensors")] + [p for p in Path(path).glob("pytorch_model.bin")]
big = [p for p in weights if p.stat().st_size > 100 * 1024 * 1024]
if not big:
    got = [(p.name, p.stat().st_size) for p in weights] or "没有权重文件"
    sys.exit(f"❌ 权重不完整：{got}\n   跑一次 --clean 重下。")

print(f"✅ 权重就位：{big[0].name} ({big[0].stat().st_size/1024/1024:.0f} MB)")

# 自检：相关片段得分应当高于无关片段
try:
    from sentence_transformers import CrossEncoder
    model = CrossEncoder(repo, max_length=512)
except Exception as e:
    sys.exit(f"❌ 权重下好了但加载失败：{type(e).__name__}: {e}")

q = "融资融券的杠杆风险是什么"
good = "融资融券交易具有财务杠杆放大效应，投资者可能在短时间内蒙受巨额损失。"
bad = "均线系统中，短期均线上穿长期均线称为金叉。"
s_good, s_bad = [float(x) for x in model.predict([(q, good), (q, bad)])]
print(f"🔎 自检打分：相关={s_good:.4f}  无关={s_bad:.4f}")
if s_good <= s_bad:
    sys.exit("⚠️ 相关片段分数没有更高，模型不可用，先别跑评测。")
print("\n🎉 可以跑了： python eval/run_eval.py --rerank")
