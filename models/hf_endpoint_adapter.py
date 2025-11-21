# models/hf_endpoint_adapter.py
import os
import requests
from typing import List, Dict

from .base import BaseModel


class HFEndpointModel(BaseModel):
    """
    Adapter for Hugging Face Inference Endpoints (text generation).
    Assumes the endpoint accepts:
      POST /  { "inputs": "text", "parameters": {...} }
    and returns a list with {"generated_text": "..."} or similar.
    """

    def __init__(self, name: str, endpoint_url: str, api_token_env: str = "HF_API_TOKEN"):
        super().__init__(name=name)
        self.endpoint_url = endpoint_url
        api_token = os.getenv(api_token_env)
        if not api_token:
            raise RuntimeError(f"Missing HF API token in env var {api_token_env}")
        self.api_token = api_token

    def generate(self, messages: List[Dict], **kwargs) -> str:
        temperature = kwargs.get("temperature", 0.2)
        max_tokens = kwargs.get("max_new_tokens", 512)

        prompt = self._format_messages_as_chat_prompt(messages)

        headers = {
            "Authorization": f"Bearer {self.api_token}",
            "Content-Type": "application/json",
        }
        payload = {
            "inputs": prompt,
            "parameters": {
                "temperature": temperature,
                "max_new_tokens": max_tokens,
                "return_full_text": False,
            },
        }

        resp = requests.post(self.endpoint_url, headers=headers, json=payload, timeout=120)
        resp.raise_for_status()
        data = resp.json()

        # Common HF format: list of dicts with "generated_text"
        if isinstance(data, list) and data and "generated_text" in data[0]:
            return data[0]["generated_text"]

        # Fallback: just return stringified response
        return str(data)

    def _format_messages_as_chat_prompt(self, messages: List[Dict]) -> str:
        """
        Very simple chat formatting. You can adapt this to the chat template
        that your HF model expects (e.g. LLaMA 3 chat template).
        """
        parts = []
        for m in messages:
            role = m.get("role", "user").upper()
            content = m.get("content", "")
            parts.append(f"{role}: {content}")
        parts.append("ASSISTANT:")
        return "\n".join(parts)
