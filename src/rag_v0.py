import os
import chromadb
from sentence_transformers import SentenceTransformer
from openai import OpenAI

# ================= 1. 初始化组件 =================
print("⏳ 正在加载模型和向量库...")
# 加载本地的向量库
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_collection("finance_docs")

# 加载 embedding 模型（注意用 MPS）
model = SentenceTransformer("BAAI/bge-small-zh-v1.5", device="mps")

# 初始化 DeepSeek 客户端
api_key = os.environ.get("DEEPSEEK_API_KEY")
if not api_key:
    raise ValueError("❌ 没有找到 DEEPSEEK_API_KEY，请先在终端 export！")

llm_client = OpenAI(
    api_key=api_key,
    base_url="https://api.deepseek.com"
)

# ================= 2. 检索函数 =================
def retrieve(query: str, top_k: int = 4):
    """把问题变成向量，去库里找最像的 top_k 个块"""
    # 坑点1：查询时也要 normalize_embeddings=True
    q_emb = model.encode(query, normalize_embeddings=True)
    
    # 去 Chroma 检索
    results = collection.query(
        query_embeddings=[q_emb.tolist()],
        n_results=top_k
    )
    
    # Chroma 返回的是嵌套列表，我们取第一层
    hits_text = results["documents"][0]
    hits_meta = results["metadatas"][0]
    return hits_text, hits_meta

# ================= 3. 拼 Prompt 函数 =================
def build_prompt(query: str, hits: list[str]) -> str:
    """把检索回来的 chunks 拼成上下文，塞进 prompt"""
    context = "\n\n---\n\n".join(hits)
    
    prompt = f"""你是一个专业的金融知识助手。请**仅根据**下面提供的参考资料回答用户的问题。
如果你在资料中找不到答案，请直接说“根据提供的资料，我无法回答这个问题”，不要编造。

【参考资料】：
{context}

【用户问题】：
{query}
"""
    return prompt

# ================= 4. 生成答案函数 =================
def generate(prompt: str) -> str:
    """调用 DeepSeek 生成答案"""
    response = llm_client.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {"role": "user", "content": prompt}
        ],
        temperature=0.0  # 坑点2：一定要设为 0，保证回答稳定
    )
    return response.choices[0].message.content

# ================= 5. 主流程 =================
if __name__ == "__main__":
    print("✅ 系统就绪！输入 'quit' 退出。\n")
    
    while True:
        query = input("🧑‍💻 你问：")
        if query.lower() in ["quit", "exit", "q"]:
            break
        if not query.strip():
            continue
            
        print("\n🔍 正在检索...")
        hits, metas = retrieve(query, top_k=4)
        
        # 打印一下命中了哪些文档，让你心里有数
        sources = [f"{m['source']} (块 {m['chunk_index']})" for m in metas]
        print(f"命中片段：{sources}")
        
        print("🤖 正在生成答案...")
        prompt = build_prompt(query, hits)
        answer = generate(prompt)
        
        print(f"\n💡 答案：\n{answer}")
        print("-" * 50 + "\n")