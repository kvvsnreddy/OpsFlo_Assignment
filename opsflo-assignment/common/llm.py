"""Small wrapper for any OpenAI-compatible chat API (Groq by default)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_env() -> None:
    """Read KEY=VALUE lines from .env without overriding real env variables."""
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip())


def llm_available() -> bool:
    load_env()
    return bool(os.getenv("LLM_API_KEY"))


def chat(system: str, user: str, json_mode: bool = False) -> str:
    from openai import OpenAI

    load_env()
    client = OpenAI(
        api_key=os.environ["LLM_API_KEY"],
        base_url=os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1"),
        timeout=30,
    )
    extra = {"response_format": {"type": "json_object"}} if json_mode else {}
    reply = client.chat.completions.create(
        model=os.getenv("LLM_MODEL", "openai/gpt-oss-120b"),
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        temperature=0,
        **extra,
    )
    return reply.choices[0].message.content or ""
