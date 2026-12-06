import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from llm.router import LLMRouter
import llm.cloud

# ⚠️ 这里我们直接“黑”进 cloud.py, 把它原本正常的 generate 替换成一个必定超时的假函数
# 这叫做 Mock 测试，是高级测试手段！
def fake_broken_cloud_generate(self, prompt, temperature=0.0):
    raise TimeoutError("模拟云端 API 超时 (429 Too Many Requests)")

# 把 DeepSeekLLM 的方法给替换掉
llm.cloud.DeepSeekLLM.generate = fake_broken_cloud_generate

if __name__ == "__main__":
    router = LLMRouter()
    prompt = "请用一句话解释什么是股票。"
    
    print("=== 测试降级链 ===")
    # 第一次调用，云端失败，自动降级
    answer, status = router.generate(prompt)
    print(f"\n💡 最终答案: {answer}")
    print(f"🛡️ 状态标记: {status}\n")
    
    # 第二次调用，连续失败触发熔断，直接走本地
    print("=== 测试熔断拦截 ===")
    answer2, status2 = router.generate(prompt)
    print(f"\n💡 最终答案: {answer2}")
    print(f"🛡️ 状态标记: {status2}")