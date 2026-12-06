import os
os.environ["HF_HUB_OFFLINE"] = "1"
import jieba
from rank_bm25 import BM25Okapi
import chromadb
from sentence_transformers import SentenceTransformer 
from pathlib import Path 
from chunk import chunk_text
import torch

# ================= 初始化 =================
device = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"当前使用的设备: {device}")
model = SentenceTransformer("BAAI/bge-small-zh-v1.5", device=device)

# 👇👇👇 你之前漏掉了这两行初始化 Chroma 的代码 👇👇👇
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_collection("finance_docs")
# 👆👆👆

# 加载本地所有块, 构建 BM25 索引
docs_dir = Path("docs")
all_chunks = []
all_ids = []
for f in sorted(docs_dir.glob("*.txt")):
    text = f.read_text(encoding="utf-8")
    chunks = chunk_text(text)
    for i, c in enumerate(chunks):
        all_chunks.append(c)
        all_ids.append(f"{f.stem}_{i}")

print("构建 BM25 索引...")
tokenized_corpus = [list(jieba.cut(chunk)) for chunk in all_chunks]
bm25 = BM25Okapi(tokenized_corpus)

# ================= 检索函数 =================
def dense_search(query: str, top_k: int = 20):
    """Dense 向量检索 (取前 20) """
    q_emb = model.encode([query], normalize_embeddings=True)[0]
    results = collection.query(query_embeddings=[q_emb.tolist()], n_results=top_k)
    # 返回 [(id, text), ...]
    return list(zip(results["ids"][0], results["documents"][0]))

def sparse_search(query: str, top_k: int = 20):
    """BM25 检索 (取前 20) """
    tokenized_query = list(jieba.cut(query))
    scores = bm25.get_scores(tokenized_query)
    top_n = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
    return [(all_ids[i], all_chunks[i]) for i in top_n]

# ================= RRF 融合 =================
def rrf_fusion(dense_results, sparse_results, k=60, top_k=4):
    """
    k=60 是平滑常数, 防止头部权重过于极端。
    """
    rrf_scores = {}
    id_to_text = {}
    
    for rank, (doc_id, text) in enumerate(dense_results):
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + 1.0 / (k + rank + 1)
        id_to_text[doc_id] = text
        
    for rank, (doc_id, text) in enumerate(sparse_results):
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + 1.0 / (k + rank + 1)
        id_to_text[doc_id] = text
        
    sorted_ids = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)[:top_k]
    return [(doc_id, id_to_text[doc_id], rrf_scores[doc_id]) for doc_id in sorted_ids]

if __name__ == "__main__":
    query = "MACD 金叉死叉"
    print(f"🔍 测试查询: {query}\n")
    dense_hits = dense_search(query)
    sparse_hits = sparse_search(query)
    fused_hits = rrf_fusion(dense_hits, sparse_hits)

    print("🌟 RRF 融合后 Top 4 结果: ")
    for rank, (doc_id, text, score) in enumerate(fused_hits, 1):
        print(f"[{rank}] {doc_id} (RRF得分 {score:.4f})")
        print(f"    摘要: {text[:60]}...\n")