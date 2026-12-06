import sys
from pathlib import Path 
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from llm.cloud import DeepSeekLLM
from llm.local import OllamaLLM

def test_llms():
    test_prompt = "请用一句话解释什么是股票。"

    print("☁️ 测试云端 DeepSeek...")
    cloud = DeepSeekLLM()
    print(f"回答: {cloud.generate(test_prompt)}\n")

    print("💻 测试本地 Ollama (qwen2.5:3b)...")
    local = OllamaLLM()
    print(f"回答: {local.generate(test_prompt)}")

if __name__ == "__main__":
    test_llms()