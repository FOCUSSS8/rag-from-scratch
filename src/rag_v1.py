import os
os.environ["HF_HUB_OFFLINE"] = "1"

import sys 
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from hybrid import dense_search, sparse_search, rrf_fusion
from llm.router import LLMRouter
from dotenv import load_dotenv

load_dotenv()

def build_prompt(query: str, hits: list[tuple]) -> str:
    context = "\n\n---\n\n".join([h[1] for h in hits]) # h[1] 是文本
    prompt = f"""你是一个专业的金融知识助手。请**仅根据**下面提供的参考资料回答用户的问题。
如果你在资料中找不到答案, 请直接说"根据提供的资料, 我无法回答这个问题", 不要编造。

【参考资料】:
{context}

【用户问题】:
{query}
"""
    return prompt

def main():
    # 1. 初始化路由器 (自带熔断和降级)
    router = LLMRouter()
    print("✅ RAG v1.0 就绪 (带降级链)。输入 'quit' 退出。\n")

    while True:
        query = input("🧑‍💻 你问：")
        if query.lower() in ["quit", "exit", "q"]:
            break
        if not query.strip():
            continue

        print("\n🔍 正在混合检索...")
        # 2. 使用 W2 写的混合检索
        d_hits = dense_search(query, top_k=20)
        s_hits = sparse_search(query, top_k=20)
        fused_hits = rrf_fusion(d_hits, s_hits, top_k=4)

        # 打印命中情况
        sources = [h[0] for h in fused_hits]
        print(f"命中片段: {sources}")

        print("🤖 正在生成答案...")
        prompt = build_prompt(query, fused_hits)

        # 3. 调用带降级链的 LLM
        answer, status = router.generate(prompt)

        # 4. 渲染带有"降级标记"的最终输出
        print(f"\n💡 答案: \n{answer}")
        if status["degraded"]:
            print(f"\n 🛡️ [注意] 当前为降级服务 (原因: {status['degraded_reason']})")
        else:
            print("\n🟢 [正常] 云端服务")
        print("-" * 50 + "\n")

if __name__ == "__main__":
    main()