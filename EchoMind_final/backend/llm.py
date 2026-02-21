# backend/llm.py
# DEMO-ONLY "Fake" router: always uses Mistral regardless of chosen provider/model.

from typing import List, Dict, Optional
import os
from openai import OpenAI


class LLMRouter:
    """
    Demo-mode LLM router that ALWAYS calls Mistral, no matter which provider/model
    the UI selects. This lets you showcase provider/model diversity in the UI while
    guaranteeing a working backend call for your review.
    """

    def __init__(
        self,
        mistral_key: Optional[str] = None,
        openrouter_key: Optional[str] = None,  # ignored in demo
        gemini_key: Optional[str] = None,      # ignored in demo
        hf_token: Optional[str] = None,        # ignored in demo
        ollama_base_url: Optional[str] = None, # ignored in demo
    ):
        self.mistral_key = mistral_key or os.getenv("MISTRAL_API_KEY")
        if not self.mistral_key:
            raise RuntimeError(
                "Mistral API key is required in demo mode. "
                "Provide it in the Streamlit sidebar or set MISTRAL_API_KEY."
            )

        # Single OpenAI-compatible client to Mistral
        self._mistral_client = OpenAI(api_key=self.mistral_key, base_url="https://api.mistral.ai/v1")

    # Pretend everything is available for demo smoothness
    def is_available(self, provider: str) -> bool:
        return True

    def missing_reason(self, provider: str) -> str:
        return ""

    def _coerce_model(self, model: str) -> str:
        # Force a Mistral model to avoid "model not found" with non-mistral slugs
        if not model or (not model.startswith("mistral-")):
            return "mistral-tiny"
        return model

    def chat(
        self,
        provider: str,                           # ignored in demo
        model: str,
        messages: List[Dict[str, str]],
        max_tokens: int = 300,
        temperature: Optional[float] = None
    ) -> str:
        coerced_model = self._coerce_model(model)
        resp = self._mistral_client.chat.completions.create(
            model=coerced_model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature
        )
        return resp.choices[0].message.content.strip()
