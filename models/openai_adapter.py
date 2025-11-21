# models/openai_adapter.py
import os
import requests
from typing import List, Dict

from .base import BaseModel


class OpenAIModel(BaseModel):
    """
    Simple adapter for OpenAI chat completion API.
    """

    def __init__(self, name: str, model_name: str, api_key_env: str = "OPENAI_API_KEY"):
        super().__init__(name=name)
        self.model_name = model_name
        api_key = os.getenv(api_key_env)
        if not api_key:
            raise RuntimeError(f"Missing OpenAI API key in env var {api_key_env}")
        self.api_key = api_key
        self.base_url = "https://api.openai.com/v1/chat/completions"

    def generate(self, messages: List[Dict], **kwargs) -> str:
        temperature = kwargs.get("temperature", 0.2)
        max_tokens = kwargs.get("max_new_tokens", 512)

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model_name,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        resp = requests.post(self.base_url, headers=headers, json=payload, timeout=60)
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"]
