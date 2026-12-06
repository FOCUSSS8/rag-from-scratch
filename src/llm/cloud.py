import os 
from openai import OpenAI 
from .base import BaseLLM 

from dotenv import load_dotenv
load_dotenv() 

class DeepSeekLLM(BaseLLM):
    def __init__(self):
        self.client = OpenAI(
            api_key=os.environ.get("DEEPSEEK_API_KEY"),
            base_url="https://api.deepseek.com"
        )

    def generate(self, prompt: str, temperature: float = 0.0) -> str:
        response = self.client.chat.completions.create(
            model= "deepseek-chat",
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature
        )
        return response.choices[0].message.content