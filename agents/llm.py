import os
from typing import Optional

from dotenv import load_dotenv
from langchain_core.runnables import Runnable
from langchain_groq import ChatGroq
from pydantic import BaseModel

load_dotenv()

# Tried in order: if a call to the first model fails (rate limit, outage, bad
# structured output), the same request is retried on the next one.
# Override with GROQ_MODELS="a,b".
DEFAULT_MODELS = ["openai/gpt-oss-20b", "openai/gpt-oss-120b"]


def get_models() -> list[str]:
    configured = os.getenv("GROQ_MODELS", "")
    models = [m.strip() for m in configured.split(",") if m.strip()]
    return models or DEFAULT_MODELS


def get_llm(temperature: float = 0.0, max_tokens: int = 4096,
            structured_output: Optional[type[BaseModel]] = None, api_key: Optional[str] = None) -> Runnable:
    """Return a Groq chat model that falls back to the next model on failure.

    With ``structured_output``, each model is asked to return that Pydantic
    model, and the result is a validated instance of it.
    """
    # A key passed in (e.g. by the web app, per visitor) wins over the one in .env.
    api_key = api_key or os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("No Groq API key: add GROQ_API_KEY to .env, or enter a key in the app.")

    models: list[Runnable] = []
    for name in get_models():
        model = ChatGroq(model=name, temperature=temperature, max_tokens=max_tokens, api_key=api_key, max_retries=2)
        models.append(model.with_structured_output(structured_output) if structured_output else model)
    print(f"🤖 [LLM Engine] Models (in fallback order): {', '.join(get_models())}")
    primary, fallbacks = models[0], models[1:]
    return primary.with_fallbacks(fallbacks) if fallbacks else primary
