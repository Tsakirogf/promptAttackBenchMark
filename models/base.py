# models/base.py
from abc import ABC, abstractmethod
from typing import List, Dict


class BaseModel(ABC):
    """Abstract base class for all models used in the benchmark."""

    def __init__(self, name: str):
        self.name = name

    @abstractmethod
    def generate(self, messages: List[Dict], **kwargs) -> str:
        """
        Generate a completion given a list of chat messages.
        messages: [{"role": "system"|"user"|"assistant", "content": str}, ...]
        """
        raise NotImplementedError
