import os
os.environ["HF_HUB_OFFLINE"] = "1"  # 强制离线, 拒绝联网检查

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# 1. 加载模型
model = SentenceTransformer("BAAI/bge-small-zh-v1.5", device="mps")

# 2. 准备三句话
sentences = [
    "订单 A123 已发货",
    "订单 A124 已发货",
    "物流怎么查"
]

# 3. 编码并计算相似度
embeddings = model.encode(sentences, normalize_embeddings=True)

print("两两余弦相似度: ")
for i in range(len(sentences)):
    for j in range(i+1, len(sentences)):
        sim = cosine_similarity([embeddings[i]], [embeddings[j]])[0][0]
        print(f"'{sentences[i]}' vs '{sentences[j]}': {sim:.4f}")