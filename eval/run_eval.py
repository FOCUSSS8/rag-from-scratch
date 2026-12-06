#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RAG 检索评测 v2.2 —— 块级召回 / 公平 k / 深候选池 / 加权 RRF / Cross-Encoder 重排 / 分轨

历史修订：
  v2.0  ① 三方法统一最终 k（原来 dense@10 vs hybrid@5 都叫 Recall@5）
        ② gold 改块级（原来是整篇文档）
        ③ 补分轨与拒答
  v2.1  ④ 候选池太浅：RRF 只看到 5+5 个候选，单路 rank5 永远赢不了另一路 rank1
        → 加 --depth（默认 20）
  v2.2  ⑤ 加 --sweep-w（加权 RRF）与 --rerank（并集召回 + Cross-Encoder 重排），
        用来回答"融合到底是 RRF 的问题还是架构的问题"

用法：
  python eval/run_eval.py                          # 基础三列
  python eval/run_eval.py --rerank                 # 多一列 RERANK（需先跑 scripts/fetch_reranker.py）
  python eval/run_eval.py --sweep-k 5,10,20,60
  python eval/run_eval.py --sweep-w 1:1,2:1,3:1
  python eval/run_eval.py --all                    # + 两路故障分轨
  python eval/run_eval.py --with-refusal           # 拒答准确率（真调用 LLM，慢）

重排说明：
  两路各取 --depth 条（默认 20）做并集 → 用 Cross-Encoder 对 (query, chunk) 逐对打分
  → 取前 k 条。它治的正是 RRF 的病：RRF 拿"排名"当相关度，reranker 拿"语义匹配"当相关度。
  注意 RERANK 的上限不再是"两路 top5 的并集"，而是"候选池里有没有"（脚本会打印 pool 上限）。
"""

import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import sys
import json
import time
import argparse
from pathlib import Path
from datetime import datetime

current_dir = Path(__file__).resolve().parent
project_root = current_dir.parent
sys.path.insert(0, str(project_root / "src"))

import yaml  # noqa: E402


REFUSAL_MARKERS = [
    "无法回答", "无法预测", "无法判断", "无法推荐", "无法保证", "无法分析",
    "未提供", "没有提供", "未提及", "没有提及", "不知道", "资料中没有", "不包含",
]


# ---------------------------------------------------------------- 加载
def load_cases(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        doc = yaml.safe_load(f)
    cases = doc["cases"]
    for c in cases:
        c.setdefault("expected_chunks", [])
        c.setdefault("keywords", [])
        c.setdefault("category", "fact")
        c.setdefault("needs_review", False)
    return cases


def scored_cases(cases):
    return [c for c in cases if c["category"] != "refuse" and c.get("expected_chunks")]


def validate_gold(cases):
    try:
        from hybrid import collection
        ids = sorted({i for c in cases for i in c["expected_chunks"]})
        if not ids:
            return None
        present = set(collection.get(ids=ids).get("ids") or [])
        return {"checked": len(ids), "missing": sorted(set(ids) - present)}
    except Exception:
        return None


# ---------------------------------------------------------------- 检索 / 融合 / 重排
def _safe(fn, args, kwargs, fail):
    if fail:
        return []
    try:
        return fn(*args, **kwargs) or []
    except Exception as e:
        print(f"    ⚠️ 检索通道失败（已按空结果处理）: {type(e).__name__}: {e}")
        return []


def retrieve_raw(query: str, depth: int, faults: set):
    from hybrid import dense_search, sparse_search
    d = _safe(dense_search, (query,), {"top_k": depth}, "dense" in faults)
    s = _safe(sparse_search, (query,), {"top_k": depth}, "bm25" in faults)
    return d, s


def fuse(d_raw, s_raw, rrf_k: int, top_k: int, wd: float = 1.0, wb: float = 1.0):
    """带权重的 RRF。w_dense=w_bm25=1.0 时与标准 RRF 等价。"""
    if not d_raw and not s_raw:
        return []
    score, txt = {}, {}
    for rank, (i, t) in enumerate(d_raw):
        score[i] = score.get(i, 0.0) + wd / (rrf_k + rank + 1)
        txt[i] = t
    for rank, (i, t) in enumerate(s_raw):
        score[i] = score.get(i, 0.0) + wb / (rrf_k + rank + 1)
        txt[i] = t
    order = sorted(score, key=lambda x: -score[x])[:top_k]
    return [(i, txt[i], score[i]) for i in order]


def build_pool(d_raw, s_raw, limit=None):
    """两路候选并集（保序去重），用于重排。"""
    pool = {}
    for i, t in list(d_raw) + list(s_raw):
        pool.setdefault(i, t)
    ids = list(pool)
    if limit:
        ids = ids[:limit]
    return ids, [pool[i] for i in ids]


class Reranker:
    def __init__(self, model_name, batch_size=8):
        from sentence_transformers import CrossEncoder
        import torch
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        print(f"🔁 加载重排模型 {model_name}（device={device}）...")
        self.model = CrossEncoder(model_name, device=device, max_length=512)
        self.batch = batch_size

    def topk(self, query, ids, texts, k):
        pairs = [(query, t) for t in texts]
        scores = self.model.predict(pairs, batch_size=self.batch)
        order = sorted(range(len(ids)), key=lambda j: -float(scores[j]))[:k]
        return [ids[j] for j in order]


# ---------------------------------------------------------------- 指标
def first_hit(ids, golds):
    g = set(golds)
    for i, _id in enumerate(ids, start=1):
        if _id in g:
            return i
    return None


def new_bucket():
    return {"n": 0, "hit": 0, "mrr_sum": 0.0, "ms_sum": 0.0, "by_cat": {}}


def add(bucket, case, ids, elapsed_ms):
    r = first_hit(ids, case["expected_chunks"])
    cat = case["category"]
    bucket["n"] += 1
    bucket["mrr_sum"] += (1.0 / r) if r else 0.0
    bucket["ms_sum"] += elapsed_ms
    if r:
        bucket["hit"] += 1
    cb = bucket["by_cat"].setdefault(cat, {"n": 0, "hit": 0})
    cb["n"] += 1
    if r:
        cb["hit"] += 1


def summarize(b):
    if not b["n"]:
        return None
    return {
        "n": b["n"],
        "recall": b["hit"] / b["n"],
        "mrr": b["mrr_sum"] / b["n"],
        "mean_ms": b["ms_sum"] / b["n"],
        "by_cat": {k: (v["hit"] / v["n"] if v["n"] else 0.0) for k, v in b["by_cat"].items()},
        "by_cat_n": {k: v["n"] for k, v in b["by_cat"].items()},
    }


# ---------------------------------------------------------------- 拒答
def eval_refusal(cases, k, depth):
    from llm.router import LLMRouter
    from rag_v1 import build_prompt

    router = LLMRouter()
    ok = total = 0
    details = []
    for c in cases:
        if c["category"] != "refuse":
            continue
        total += 1
        d, s = retrieve_raw(c["question"], depth, set())
        hits = fuse(d, s, 60, k)
        ans, status = router.generate(build_prompt(c["question"], hits))
        refused = any(m in ans for m in REFUSAL_MARKERS)
        ok += 1 if refused else 0
        details.append({"id": c["id"], "question": c["question"], "refused": refused,
                        "degraded": status.get("degraded"), "answer": ans[:200]})
        print(f"  [{c['id']}] {'✅ 拒答' if refused else '❌ 没拒'} | {ans[:60]}")
    return {"refusal_accuracy": (ok / total) if total else None,
            "failed_ids": [d["id"] for d in details if not d["refused"]],
            "n": total, "details": details}


# ---------------------------------------------------------------- 主流程
def run_mode(cases, k, depth, rrf_k, faults, sweep_ks=None, wd=1.0, wb=1.0,
             sweep_ws=None, reranker=None):
    methods = ["dense", "bm25", "hybrid"] + (["rerank"] if reranker else [])
    buckets = {m: new_bucket() for m in methods}
    ceiling = new_bucket()      # 两路 top-k 并集（RRF 一类融合的上限）
    pool_ceiling = new_bucket() # 两路 depth 并集（重排一类策略的上限）
    sweep = {kk: new_bucket() for kk in (sweep_ks or [])}
    sweep_missed = {kk: [] for kk in (sweep_ks or [])}
    sweepw = {(a, b): new_bucket() for (a, b) in (sweep_ws or [])}
    sweepw_missed = {(a, b): [] for (a, b) in (sweep_ws or [])}
    details = []

    for c in scored_cases(cases):
        t0 = time.perf_counter()
        d_raw, s_raw = retrieve_raw(c["question"], depth, faults)
        ms = (time.perf_counter() - t0) * 1000

        d_ids = [r[0] for r in d_raw][:k]
        s_ids = [r[0] for r in s_raw][:k]
        h_ids = [r[0] for r in fuse(d_raw, s_raw, rrf_k, k, wd, wb)]

        ids_by_method = {"dense": d_ids, "bm25": s_ids, "hybrid": h_ids}

        if reranker:
            pool_ids, pool_texts = build_pool(d_raw, s_raw, limit=depth * 2)
            t1 = time.perf_counter()
            ids_by_method["rerank"] = reranker.topk(c["question"], pool_ids, pool_texts, k)
            rerank_ms = (time.perf_counter() - t1) * 1000
        else:
            rerank_ms = 0.0

        for m, ids in ids_by_method.items():
            if m in faults:
                continue
            add(buckets[m], c, ids, ms + (rerank_ms if m == "rerank" else 0.0))

        if not (faults & {"dense", "bm25"}):
            add(ceiling, c, list(dict.fromkeys(d_ids + s_ids)), ms)
            pool_all, _ = build_pool(d_raw, s_raw, limit=depth * 2)
            add(pool_ceiling, c, pool_all, ms)

        for (a, b) in sweepw:
            ids_w = [r[0] for r in fuse(d_raw, s_raw, rrf_k, k, a, b)]
            add(sweepw[(a, b)], c, ids_w, ms)
            if first_hit(ids_w, c["expected_chunks"]) is None:
                sweepw_missed[(a, b)].append(c["id"])

        for kk in sweep:
            ids_kk = [r[0] for r in fuse(d_raw, s_raw, kk, k, wd, wb)]
            add(sweep[kk], c, ids_kk, ms)
            r_kk = first_hit(ids_kk, c["expected_chunks"])
            if r_kk is None:
                sweep_missed[kk].append(c["id"])

        details.append({
            "id": c["id"], "category": c["category"], "question": c["question"],
            "expected_chunks": c["expected_chunks"],
            "dense": d_ids, "bm25": s_ids, "hybrid": h_ids,
            "rerank": ids_by_method.get("rerank"),
            "dense_rank": first_hit(d_ids, c["expected_chunks"]),
            "bm25_rank": first_hit(s_ids, c["expected_chunks"]),
            "hybrid_rank": first_hit(h_ids, c["expected_chunks"]),
            "rerank_rank": first_hit(ids_by_method.get("rerank") or [], c["expected_chunks"]),
            "needs_review": c.get("needs_review", False),
        })

    return (
        {m: summarize(b) for m, b in buckets.items()},
        summarize(ceiling),
        summarize(pool_ceiling),
        {kk: (summarize(b), sweep_missed[kk]) for kk, b in sweep.items()},
        {(a, b): (summarize(x), sweepw_missed[(a, b)]) for (a, b), x in sweepw.items()},
        details,
    )


def print_table(label, res):
    print(f"\n📊 {label}")
    print(f"  {'方法':<12}{'Recall@k':>10}{'MRR@k':>9}{'平均耗时':>11}{'n':>6}")
    for m in ("dense", "bm25", "hybrid", "rerank"):
        s = res.get(m)
        if not s:
            continue
        print(f"  {m.upper():<12}{s['recall']:>9.2%}{s['mrr']:>9.3f}{s['mean_ms']:>9.1f}ms{s['n']:>6}")
    for m in ("hybrid", "rerank"):
        x = res.get(m)
        if x and x["by_cat"]:
            parts = "  ".join(f"{c}={v:.1%}({x['by_cat_n'][c]})" for c, v in sorted(x["by_cat"].items()))
            print(f"  {m.upper()} 分类：{parts}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default=str(current_dir / "cases_v3.yaml"))
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--depth", type=int, default=20)
    ap.add_argument("--rrf-k", type=int, default=60)
    ap.add_argument("--sweep-k", default="")
    ap.add_argument("--w-dense", type=float, default=1.0)
    ap.add_argument("--w-bm25", type=float, default=1.0)
    ap.add_argument("--sweep-w", default="")
    ap.add_argument("--rerank", action="store_true", help="加一列 Cross-Encoder 重排")
    ap.add_argument("--rerank-model", default="BAAI/bge-reranker-base")
    ap.add_argument("--rerank-batch", type=int, default=8)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--degrade", choices=["dense", "bm25", "both"])
    ap.add_argument("--with-refusal", action="store_true")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    sweep_ks = [int(x) for x in args.sweep_k.split(",") if x.strip()] if args.sweep_k else []
    sweep_ws = []
    for tok in (args.sweep_w.split(",") if args.sweep_w else []):
        if ":" in tok:
            a, b = tok.split(":")
            sweep_ws.append((float(a), float(b)))

    cases = load_cases(Path(args.cases))
    need = [c["id"] for c in cases if c.get("needs_review")]
    print(f"📁 用例 {len(cases)} 条 | 参与召回统计 {len(scored_cases(cases))} 条 "
          f"| k={args.k} depth={args.depth} rrf_k={args.rrf_k}")
    if need:
        print(f"⚠️ 有 {len(need)} 条待人工复核：{', '.join(need)}（复核前它们的分数不算数）")

    v = validate_gold(cases)
    if v is not None:
        if v["missing"]:
            print(f"❌ 有 {len(v['missing'])} 个 gold 块 id 在向量库中不存在：{v['missing'][:10]}")
        else:
            print(f"✅ gold 校验通过：{v['checked']} 个块 id 全部存在于向量库。")

    reranker = None
    if args.rerank:
        try:
            reranker = Reranker(args.rerank_model, args.rerank_batch)
        except Exception as e:
            print(f"❌ 重排模型加载失败：{type(e).__name__}: {e}")
            print("   先跑：python scripts/fetch_reranker.py   （需要联网，模型只在第一次下载）")
            sys.exit(1)

    modes = []
    if args.degrade == "both":
        modes = [("单路故障：dense 超时", {"dense"}), ("单路故障：bm25 返回空", {"bm25"}),
                 ("双路故障", {"dense", "bm25"})]
    elif args.degrade:
        modes = [(f"单路故障：{args.degrade}", {args.degrade})]
    else:
        modes = [("正常路径", set())]
        if args.all:
            modes += [("单路故障：dense 超时", {"dense"}), ("单路故障：bm25 返回空", {"bm25"})]

    out = {"timestamp": datetime.now().isoformat(timespec="seconds"),
           "config": {"k": args.k, "depth": args.depth, "rrf_k": args.rrf_k,
                      "w_dense": args.w_dense, "w_bm25": args.w_bm25,
                      "rerank": args.rerank_model if reranker else None,
                      "cases_file": str(args.cases)},
           "runs": {}}
    details_all = {}

    for label, faults in modes:
        res, ceil, pool_ceil, sw, swm, det = run_mode(
            cases, args.k, args.depth, args.rrf_k, faults,
            sweep_ks if not faults else None,
            args.w_dense, args.w_bm25,
            sweep_ws if not faults else None,
            reranker)
        print_table(label, res)
        if ceil:
            print(f"  ⚖️ 两路 top-{args.k} 并集上限（RRF 类融合的天花板）：{ceil['recall']:.2%}")
        if pool_ceil:
            print(f"  ⚖️ 两路 top-{args.depth} 候选池上限（重排类策略的天花板）：{pool_ceil['recall']:.2%}")
        if sw:
            print(f"\n  🔍 RRF 的 k 敏感度（depth={args.depth}, top_k={args.k}）")
            print(f"  {'rrf_k':<8}{'Recall@k':>10}{'MRR@k':>9}")
            for kk, (x, missed) in sw.items():
                if x:
                    tail = f"   漏: {','.join(missed)}" if missed else "   全中"
                    print(f"  {kk:<8}{x['recall']:>9.2%}{x['mrr']:>9.3f}{tail}")
        if swm:
            print(f"\n  ⚖️ RRF 权重扫描（rrf_k={args.rrf_k}, depth={args.depth}）")
            print(f"  {'w(d:b)':<10}{'Recall@k':>10}{'MRR@k':>9}")
            for (a, b), (x, missed) in swm.items():
                if x:
                    tail = f"   漏: {','.join(missed)}" if missed else "   全中"
                    print(f"  {f'{a:g}:{b:g}':<10}{x['recall']:>9.2%}{x['mrr']:>9.3f}{tail}")

        out["runs"][label] = {"faults": sorted(faults), "metrics": res,
                              "union_ceiling_topk": ceil, "pool_ceiling": pool_ceil,
                              "rrf_k_sweep": {str(kk): v[0] for kk, v in sw.items()},
                              "rrf_w_sweep": {f"{a:g}:{b:g}": v[0] for (a, b), v in swm.items()}}
        details_all[label] = det

    if args.with_refusal:
        print("\n🧪 拒答准确率（真实生成，逐条调用）")
        out["refusal"] = eval_refusal(cases, args.k, args.depth)
        r = out["refusal"]
        print(f"  → 拒答准确率 {r['refusal_accuracy']:.1%} ({r['n']} 条)"
              + (f"，没拒的：{r['failed_ids']}" if r["failed_ids"] else ""))

    out["details"] = details_all
    dest = Path(args.json) if args.json else (current_dir / "results" / f"eval_{datetime.now():%Y%m%d_%H%M%S}.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n💾 明细已存：{dest}")

    m = out["runs"].get("正常路径", {}).get("metrics", {})
    best = max(((n, s) for n, s in m.items() if s), key=lambda x: x[1]["recall"], default=None)
    if best:
        print(f"\n📌 结论：最好的是 {best[0].upper()}，Recall@{args.k} = {best[1]['recall']:.2%}，"
              f"MRR = {best[1]['mrr']:.3f}")


if __name__ == "__main__":
    main()
