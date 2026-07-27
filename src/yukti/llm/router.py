from typing import Dict
from .adapters import BaseLLMAdapter, OpenRouterAdapter

class LLMRouter:
    def __init__(self):
        # Lazy initialization of adapters
        self._adapters: Dict[str, BaseLLMAdapter] = {}

    def get_adapter(self, provider: str) -> BaseLLMAdapter:
        provider = provider.lower()
        if provider in self._adapters:
            return self._adapters[provider]

        if provider == "openrouter":
            self._adapters[provider] = OpenRouterAdapter()
        else:
            raise ValueError(f"Unknown LLM provider: {provider}")

        return self._adapters[provider]

# Global instance for easy import
router = LLMRouter()
