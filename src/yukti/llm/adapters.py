from abc import ABC, abstractmethod
from typing import List, Dict, Any, AsyncGenerator, Union
from openai import AsyncOpenAI
import os

class BaseLLMAdapter(ABC):
    @abstractmethod
    async def generate(self, messages: List[Dict[str, str]], model: str, stream: bool = False, **kwargs) -> Union[str, AsyncGenerator[str, None]]:
        """
        Generate a response asynchronously.
        If stream is True, returns an AsyncGenerator yielding string chunks.
        Otherwise, returns the complete response string.
        """
        pass

class OpenRouterAdapter(BaseLLMAdapter):
    def __init__(self):
        try:
            api_key =  os.environ.get('OPEN_ROUTER_API_KEY')
        except Exception:
            api_key = os.environ.get("OPENROUTER_API_KEY", "dummy_key")
            
        self.client = AsyncOpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key,
        )

    async def generate(self, messages: List[Dict[str, str]], model: str, stream: bool = False, **kwargs) -> Union[str, AsyncGenerator[str, None]]:
        """
        Call OpenRouter asynchronously.
        """
        response = await self.client.chat.completions.create(
            model=model,
            messages=messages,
            stream=stream,
            **kwargs
        )
        
        if stream:
            async def stream_generator():
                async for chunk in response:
                    if chunk.choices and chunk.choices[0].delta.content:
                        yield chunk.choices[0].delta.content
            return stream_generator()
        else:
            return response.choices[0].message.content
