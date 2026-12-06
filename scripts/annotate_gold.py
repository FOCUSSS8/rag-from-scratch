#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
块级 gold 标注助手 —— 帮你把 expected_source（文档级）标成 expected_chunks（块级）

它会：
  1. 用和 ingest.py 完全一致的参数（默认 400/80）重建所有块，拿到块 id；
  2. 对每条用例，在它自己的 expected_source 文档内，按 keywords 命中数排序，
     给出最多 3 个候选块；
  3. 打印一张复核表（块 id + 命中的词 + 开头 60 字）；
  4. --write 时把结果写回 cases_v2.yaml（会覆盖原文件，建议先 git commit）。

用法：
  python scripts/annotate_gold.py                     # 只打印复核表，不改文件
  python scripts/annotate_gold.py --id q01,q04        # 只看这几条，并打印候选块全文
  python scripts/annotate_gold.py --write             # 写回 cases_v2.yaml
  python scripts/annotate_gold.py --chunk-size 400 --overlap 80
"""

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
CASES = ROOT / "eval" / "cases_v2.yaml"


def chunk_text(text: str, chunk_size: int, overlap: int):
    step = chunk_size - overlap
    out = []
    for i in range(0, len(text), step):
        c = text[i:i + chunk_size]
        if len(c.strip()) >= 20:
            out.append(c)
    return out


def build_index(chunk_size, overlap):
    idx = []
    if not DOCS.exists():
        sys.exit(f"找不到 {DOCS}，请在项目根目录下运行。")
    for f in sorted(DOCS.glob("*.txt")):
        for i, c in enumerate(chunk_text(f.read_text(encoding="utf-8"), chunk_size, overlap)):
            idx.append({"id": f"{f.stem}_{i}", "src": f.name, "idx": i, "text": c})
    return idx


def hit_words(text, keywords):
    return sorted({k for k in keywords if len(k) >= 2 and k in text})


def suggest(case, idx):
    """优先在本用例的 expected_source 文档内找；找不到再全局兜底。"""
    kws = case.get("keywords") or []
    src = case.get("expected_source") or ""
    in_doc = [(ch, hit_words(ch["text"], kws)) for ch in idx if ch["src"] == src]
    in_doc = [(ch, h) for ch, h in in_doc if h]
    in_doc.sort(key=lambda x: (-len(x[1]), -sum(min(len(w), 6) for w in x[1])))

    if in_doc:
        return in_doc[:3], "in_doc"

    glob = [(ch, hit_words(ch["text"], kws)) for ch in idx]
    glob = [(ch, h) for ch, h in glob if h]
    glob.sort(key=lambda x: (-len(x[1]), -sum(min(len(w), 6) for w in x[1])))
    return glob[:2], "global_fallback"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--id", default="", help="只处理这些 id，逗号分隔")
    ap.add_argument("--chunk-size", type=int, default=400)
    ap.add_argument("--overlap", type=int, default=80)
    args = ap.parse_args()

    doc = yaml.safe_load(CASES.read_text(encoding="utf-8"))
    cases = doc["cases"]
    idx = build_index(args.chunk_size, args.overlap)
    print(f"📚 语料 {len({c['src'] for c in idx})} 篇 / {len(idx)} 块（chunk={args.chunk_size}, overlap={args.overlap}）\n")

    only = {s.strip() for s in args.id.split(",") if s.strip()}
    review = []

    for c in cases:
        if c.get("category") == "refuse":
            c["expected_chunks"] = []
            c["needs_review"] = False
            continue
        if only and c["id"] not in only:
            continue

        cands, basis = suggest(c, idx)
        c["expected_chunks"] = [ch["id"] for ch, _ in cands]
        weak = not cands or len(cands[0][1]) < 2
        c["needs_review"] = weak or basis == "global_fallback"
        c["gold_basis"] = basis
        if c["needs_review"]:
            review.append((c["id"], basis, c.get("expected_source", "")))

        print(f"{c['id']:>4} [{c['category']:<10}] {c['question'][:32]}")
        print(f"       期望文档: {c.get('expected_source') or '-'}   依据: {basis}")
        if not cands:
            print("       ❌ 关键词在这篇文档里一个都没命中 —— 换关键词，或这条用例的 expected_source 标错了")
        for ch, hw in cands:
            print(f"       · {ch['id']:<12} 命中 {hw}  | {ch['text'][:56].replace(chr(10), ' ')}")
        if only and cands:
            print("       —— 候选块全文 ——")
            for ch, _ in cands:
                print(f"       [{ch['id']}] {ch['text']}\n")
        print()

    if review:
        print("⚠️ 需要人工复核：")
        for cid, basis, src in review:
            tag = "期望文档内零命中" if basis == "global_fallback" else "关键词太弱"
            print(f"   {cid:>4}  {tag}（expected_source={src}）")

    if args.write:
        doc["version"] = "2.1"
        CASES.write_text(
            yaml.dump(doc, allow_unicode=True, sort_keys=False, width=200),
            encoding="utf-8",
        )
        print(f"\n💾 已写回 {CASES}（建议先 git diff 看一眼再 commit）")
    else:
        print("\n（这是预览，没有改动文件。确认无误后加 --write）")


if __name__ == "__main__":
    main()
