def chunk_text(text: str, chunk_size: int = 400, overlap: int = 80) -> list[str]:
    """最朴素的切分: 按字数切, 加一点重叠。"""
    if chunk_size <= overlap:
        raise ValueError("chunk_size 必须大于 overlap")

    step = chunk_size - overlap
    chunks = []

    for i in range(0, len(text), step):
        chunk = text[i : i + chunk_size]
        # 过滤几乎空的尾块
        if len(chunk.strip()) >= 20:
            chunks.append(chunk)

    return chunks

if __name__ == "__main__":
    from pathlib import Path

    # 读取 docs 文件夹下的第一个 txt 文件
    docs_dir = Path("docs")
    txt_files = sorted(docs_dir.glob("*.txt"))

    if not txt_files:
        print("报错: docs/ 下没有 .txt 文件, 先去准备文档！")
    else:
        f = txt_files[0]
        text = f.read_text(encoding="utf-8")
        print(f"=== 文件: {f.name}, 总字数: {len(text)} ===")

        chunks = chunk_text(text)
        print(f"切成 {len(chunks)} 块, 每块长度: {[len(c) for c in chunks]}\n")

        # 打印前 3 块, 用眼睛看！
        for i, c in enumerate(chunks[:3], 1):
            print(f"----- 第 {i} 块 -----")
            print(c)
            print()