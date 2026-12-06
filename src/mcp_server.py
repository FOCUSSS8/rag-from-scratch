import os
os.environ["HF_HUB_OFFLINE"] = "1"
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

# 👇 修复 1：改用新的 MCPServer 和导入路径
from mcp.server import MCPServer 
from hybrid import dense_search, sparse_search, rrf_fusion
from llm.router import LLMRouter
from dotenv import load_dotenv

load_dotenv()

# 👇 修复 2：把 FastMCP 换成 MCPServer
mcp = MCPServer("Finance-RAG") 
router = LLMRouter()

def build_prompt(query: str, hits: list) -> str:
    context = "\n\n---\n\n".join([h[1] for h in hits])
    return f"根据以下资料回答问题，找不到就说不知道。\n资料：\n{context}\n\n问题：{query}"

@mcp.tool()
def query_knowledge_hub(query: str, top_k: int = 4, allow_degraded: bool = True) -> dict:
    """
    金融知识库检索工具。
    :param query: 用户问题
    :param top_k: 召回文档块数量 (默认 4)
    :param allow_degraded: 是否允许降级到本地模型 (默认 True)
    """
    d_hits = dense_search(query, top_k=20)
    s_hits = sparse_search(query, top_k=20)
    fused_hits = rrf_fusion(d_hits, s_hits, top_k=top_k)
    
    if not fused_hits:
        return {"answer": "知识库未检索到相关内容。", "degraded": False, "degraded_reason": ""}

    prompt = build_prompt(query, fused_hits)
    
    if not allow_degraded:
        try:
            answer = router.cloud.generate(prompt)
            return {"answer": answer, "degraded": False, "degraded_reason": ""}
        except Exception as e:
            return {"answer": "云端服务不可用，且 Agent 禁止降级。", "degraded": False, "degraded_reason": str(e)}
            
    answer, status = router.generate(prompt)
    return {
        "answer": answer,
        "degraded": status["degraded"],
        "degraded_reason": status["degraded_reason"]
    }

if __name__ == "__main__":
    mcp.run()