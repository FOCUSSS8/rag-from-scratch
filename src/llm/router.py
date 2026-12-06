from .base import BaseLLM
from .cloud import DeepSeekLLM
from .local import OllamaLLM
from .breaker import CircuitBreaker

class LLMRouter:
    """LLM 路由器: 带熔断与降级链"""
    def __init__(self):
        self.cloud = DeepSeekLLM()
        self.local = OllamaLLM()
        # 云端设为: 连续失败 3 次熔断, 冷却 10 秒
        self.breaker = CircuitBreaker(failure_threshold=3, recovery_timeout=10)

    def generate(self, prompt: str) -> tuple[str, dict]:
        """
        返回一个元组: (生成的文本, 状态字典)
        状态字典包含 degraded (是否降级) 和 degraded_reason (原因)
        """
        status = {"degraded": False, "degraded_reason": ""}

        try:
            # 1. 尝试云端调用 (用熔断器包裹)
            # 注意: 把 self.cloud.generate 传给 breaker.call
            print("☁️ 尝试调用云端 DeepSeek...")
            answer = self.breaker.call(self.cloud.generate, prompt)
            return answer, status

        except Exception as e:
            # 2. 云端失败 (超时/限流/熔断拦截), 触发降级
            print(f"⚠️ 云端不可用: {e}")
            print("💻 自动降级到本地 Ollama...")

            status["degraded"] = True
            status["degraded_reason"] = str(e)

            try:
                # 3. 调用本地备胎
                answer = self.local.generate(prompt)
                return answer, status
            except Exception as local_e:
                # 4. 本地也挂了 (极罕见), 彻底崩溃
                raise RuntimeError(f"云端降级后, 本地也崩溃: {local_e}")