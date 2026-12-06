import os
os.environ["HF_HUB_OFFLINE"] = "1"
import time
from pathlib import Path
import chromadb
from sentence_transformers import SentenceTransformer
from chunk import chunk_text
import torch # 👈 新增

def main():
    print("1. 正在加载 bge-small-zh-v1.5 模型...")
    
    # 👇 新增自适应设备逻辑 👇
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"   当前使用的设备: {device}")
    model = SentenceTransformer("BAAI/bge-small-zh-v1.5", device=device)
    # 👆 

    docs_dir = Path("docs")
    txt_files = sorted(docs_dir.glob("*.txt"))

    all_chunks = []
    all_ids = []
    all_metadatas = []

    print("2. 正在切分文档...")
    for f in txt_files:
        text = f.read_text(encoding="utf-8")
        chunks = chunk_text(text)
        for i, c in enumerate(chunks):
            all_ids.append(f"{f.stem}_{i}")
            all_chunks.append(c)
            all_metadatas.append({"source": f.name, "chunk_index": i})

    print(f"   共切分出 {len(all_chunks)} 个块。")

    print("3. 正在将文本编码为向量 (批量处理防降频) ...")
    start_time = time.time()
    embeddings = model.encode(all_chunks, batch_size=32, normalize_embeddings=True)
    print(f"   编码完成, 耗时 {time.time() - start_time:.2f} 秒。向量维度: {embeddings.shape[1]}")

    print("4. 正在存入 Chroma 向量库...")
    client = chromadb.PersistentClient(path="./chroma_db")

    if "finance_docs" in [c.name for c in client.list_collections()]:
        client.delete_collection("finance_docs")

    collection = client.create_collection("finance_docs")

    collection.add(
        ids=all_ids,
        embeddings=embeddings.tolist(),
        documents=all_chunks,
        metadatas=all_metadatas
    )

    print(f"✅ 存入成功! 当前库里的数据量: {collection.count()} 条")

if __name__ == "__main__":
    main()