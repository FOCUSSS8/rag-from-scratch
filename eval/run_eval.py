import os
os.environ["HF_HUB_OFFLINE"] = "1"

import sys
import yaml
from pathlib import Path

current_dir = Path(__file__).resolve().parent
project_root = current_dir.parent
sys.path.insert(0, str(project_root / "src"))

from hybrid import dense_search, sparse_search, rrf_fusion

def load_cases(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)["cases"]

def evaluate():
    cases_path = current_dir / "cases.yaml"
    cases = load_cases(cases_path)
    
    results = {
        "dense": {"hit": 0, "total": 0},
        "bm25": {"hit": 0, "total": 0},
        "hybrid": {"hit": 0, "total": 0}
    }
    
    # 统计各分类召回
    category_stats = {
        "dense": {"fact": [0,0], "identifier": [0,0], "semantic": [0,0]},
        "bm25": {"fact": [0,0], "identifier": [0,0], "semantic": [0,0]},
        "hybrid": {"fact": [0,0], "identifier": [0,0], "semantic": [0,0]}
    }
    
    for case in cases:
        q = case["question"]
        expected_src = case["expected_source"]
        category = case.get("category", "fact") # 默认 fact
        
        # 拒答题在检索端不测 Recall, 直接跳过
        if category == "refuse" or expected_src == "":
            continue
            
        dense_hits = dense_search(q, top_k=10)
        bm25_hits = sparse_search(q, top_k=10)
        hybrid_hits = rrf_fusion(dense_search(q, top_k=20), sparse_search(q, top_k=20), top_k=5)
        
        d_srcs = [h[0].split("_")[0] + ".txt" for h in dense_hits] if dense_hits else []
        b_srcs = [h[0].split("_")[0] + ".txt" for h in bm25_hits] if bm25_hits else []
        h_srcs = [h[0].split("_")[0] + ".txt" for h in hybrid_hits] if hybrid_hits else []
        
        for method, srcs in [("dense", d_srcs), ("bm25", b_srcs), ("hybrid", h_srcs)]:
            results[method]["total"] += 1
            if category in category_stats[method]:
                category_stats[method][category][1] += 1
                
            if expected_src in srcs:
                results[method]["hit"] += 1
                if category in category_stats[method]:
                    category_stats[method][category][0] += 1

    print("\n📊 === 整体评测结果 (Recall@5) ===")
    for method in ["dense", "bm25", "hybrid"]:
        r = results[method]
        if r["total"] > 0:
            recall = r["hit"] / r["total"]
            print(f"🔹 {method.upper():<6}: 召回率 {recall:.2%} ({r['hit']}/{r['total']})")
            
    print("\n📂 === 分类细粒度成绩 ===")
    for category in ["fact", "identifier", "semantic"]:
        print(f"[{category.upper()}]")
        for method in ["dense", "bm25", "hybrid"]:
            hit, total = category_stats[method][category]
            if total > 0:
                print(f"  - {method.upper():<6}: {hit}/{total} ({hit/total:.1%})")

if __name__ == "__main__":
    evaluate()