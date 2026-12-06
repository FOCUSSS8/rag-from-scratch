import jieba 
from rank_bm25 import BM25Okapi
from pathlib import Path 
from chunk import chunk_text

def build_bm25_index():
    """从 docs 目录读取文本, 切分, 构建 BM25 索引"""
    docs_dir = Path("docs")
    txt_files = sorted(docs_dir.glob("*.txt"))

    all_chunks = []
    all_ids = []

    # 复用之前的 chunk_text 逻辑
    for f in txt_files:
        text = f.read_text(encoding="utf-8")
        chunks = chunk_text(text)
        for i, c in enumerate(chunks):
            all_chunks.append(c)
            all_ids.append(f"{f.stem}_{i}")

    # 关键点 1: 中文必须先用 jieba 分词, 变成列表
    # 比如 "订单已发货" -> ["订单", "已", "发货"]
    print("正在使用 jieba 分词...")
    tokenized_corpus = [list(jieba.cut(chunk)) for chunk in all_chunks]

    # 关键点 2: 用 BM250kapi 建立索引
    bm25 = BM25Okapi(tokenized_corpus)

    return bm25, all_chunks, all_ids

def bm25_search(query: str, bm25, all_chunks, all_ids, top_k: int = 4):
    """执行 BM25 检索"""
    # 对查询词也进行分词
    tokenized_query = list(jieba.cut(query))

    # 获取所有块的分数
    scores = bm25.get_scores(tokenized_query)

    # 排序取出 top_k 索引
    top_n = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]

    results = []
    for idx in top_n:
        results.append({
            "id": all_ids[idx],
            "text": all_chunks[idx],
            "score": scores[idx]
        })
    return results

if __name__ == "__main__":
    print("正在构建 BM25 索引...")
    bm25, chunks, ids = build_bm25_index()
    print("✅ BM25 索引构建完成! \n")

    # 测试几个查询
    test_queries = [
        "股票的特点",
        "A123", # 模拟一个精确编号测试
        "融资融券"
    ]

    for q in test_queries:
        print(f"🔍 查询: {q}")
        hits = bm25_search(q, bm25, chunks, ids)
        for h in hits:
            print(f"  - [{h['score']:.2f}] {h['id']}: {h['text'][:40]}...")
        print()