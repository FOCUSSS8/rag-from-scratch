import chromadb

client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_collection("finance_docs")

# 随便取一条出来看看
result = collection.get(limit=1, include=["embeddings", "metadatas", "documents"])

print("--- 库里的一条数据 ---")
print("ID:", result['ids'][0])
print("元数据:", result['metadatas'][0])
print("原文:", result['documents'][0][:100], "...") # 只打印前100个字
# 向量太长就不打印了, 确认存在即可
print("向量维度:", len(result['embeddings'][0]))