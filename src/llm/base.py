from abc import ABC, abstractmethod

class BaseLLM(ABC):
    """所有大模型必须实现的接口"""

    @abstractmethod
    def generate(self, prompt: str, temperature: float = 0.0) -> str:
        """接收 prompt, 返回生成的文本"""
        pass