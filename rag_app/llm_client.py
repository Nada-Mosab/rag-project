from openai import OpenAI

from rag_app.config import settings


def generate(messages: list[dict], temperature: float = 0.3) -> str:
    provider = settings.llm_provider.lower()

    if provider in ("groq", "openai"):
        client = OpenAI(api_key=settings.llm_api_key, base_url=settings.llm_base_url)
        response = client.chat.completions.create(
            model=settings.llm_model_name,
            messages=messages,
            temperature=temperature,
        )
        return response.choices[0].message.content.strip()

    if provider == "anthropic":
        from anthropic import Anthropic

        client = Anthropic(api_key=settings.llm_api_key)
        system = messages[0]["content"]
        response = client.messages.create(
            model=settings.llm_model_name,
            system=system,
            messages=messages[1:],
            max_tokens=1024,
            temperature=temperature,
        )
        return response.content[0].text.strip()

    raise ValueError(f"Unsupported LLM provider: {settings.llm_provider}")