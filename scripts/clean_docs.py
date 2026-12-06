import re
from pathlib import Path

def clean_text(text: str) -> str:
    # 1. 过滤常见的网页垃圾行
    garbage_keywords = ["点击查看更多", "免责声明", "关注我们", "风险提示", "上一篇", "下一篇"]
    lines = text.split('\n')
    lines = [line for line in lines if not any(kw in line for kw in garbage_keywords)]
    text = '\n'.join(lines)

    # 2. 修复网页硬换行
    text = re.sub(r'([^\n。! ? : ;"])\n([^\n])', r'\1\2', text)

    # 3. 把 3 个以上的连续换行, 变成 2 个 (即一个标准空行)
    text = re.sub(r'\n{3,}', '\n\n', text)

    # 4. 去掉每行首尾的空白字符
    lines = [line.strip() for line in text.split('\n')]
    text = '\n'.join(lines)

    # 5. 去掉文档开头和结尾的空白
    return text.strip()

if __name__ == "__main__":
    docs_dir = Path("docs")
    for f in sorted(docs_dir.glob("*.txt")):
        raw = f.read_text(encoding="utf-8")
        cleaned = clean_text(raw)
        f.write_text(cleaned, encoding="utf-8")
        print(f"✅ 已清洗: {f.name} | 清洗前: {len(raw)} 字 -> 清洗后: {len(cleaned)} 字")

    print("\n全部清洗完成!")