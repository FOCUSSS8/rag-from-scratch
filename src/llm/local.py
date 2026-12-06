import ollama
from .base import BaseLLM

class OllamaLLM(BaseLLM):
    def __init__(self, model_name: str = "qwen2.5:3b"):
        self.model_name = model_name

    def generate(self, prompt: str, temperature: float = 0.0) -> str:
        # 注意: Ollama 的库不需要传 API Key
        response = ollama.chat(model=self.model_name, messages=[
            {'role': 'user', 'content': prompt}
        ], options={'temperature': temperature})
        return response['message']['content']