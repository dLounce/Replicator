"""Small OpenAI-compatible chat helper configured entirely through .env."""

import os
from typing import Any


def get_settings() -> dict[str, str]:
    """Load and validate the model settings required by this project."""
    try:
        from dotenv import load_dotenv
    except ImportError as exc:
        raise RuntimeError("python-dotenv is required; install project dependencies.") from exc

    load_dotenv()
    required_names = ("MODEL_BASE_URL", "MODEL_API_KEY", "MODEL_NAME")
    settings = {name: os.getenv(name, "").strip() for name in required_names}
    missing = [name for name, value in settings.items() if not value]
    if missing:
        raise RuntimeError(
            "Missing model configuration in .env: " + ", ".join(missing)
        )
    return {
        "base_url": settings["MODEL_BASE_URL"],
        "api_key": settings["MODEL_API_KEY"],
        "model": settings["MODEL_NAME"],
    }


def get_client() -> tuple[Any, str]:
    """Create an OpenAI SDK client using the configured compatible endpoint."""
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError("openai is required; install project dependencies.") from exc

    settings = get_settings()
    return (
        OpenAI(base_url=settings["base_url"], api_key=settings["api_key"]),
        settings["model"],
    )


def chat(
    messages: list[dict[str, str]],
    temperature: float = 0.2,
    max_tokens: int | None = None,
) -> str:
    """Send chat messages and return the assistant's non-empty text response."""
    client, model = get_client()
    request: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
    }
    if max_tokens is not None:
        request["max_tokens"] = max_tokens
    completion = client.chat.completions.create(**request)
    content = completion.choices[0].message.content
    if not content or not content.strip():
        raise RuntimeError("The model returned an empty response.")
    return content.strip()
