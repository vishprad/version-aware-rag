"""Stage 4: the one place that talks to an LLM.

Every other file calls generate(system, user) and doesn't care which LLM answers.
Switch provider in .env:  LLM_PROVIDER=ollama  (free, local)  or  LLM_PROVIDER=claude

Each collection has its own Ollama model, because the evaluations showed different winners:
  handbook → llama3.2    short, clean policies: same accuracy as qwen2.5, 2-3x faster
  pandas   → qwen2.5:7b  long, messy docs with tables: 96% vs 92% (with hybrid search)
Change them in .env with OLLAMA_MODEL_HANDBOOK / OLLAMA_MODEL_PANDAS.
OLLAMA_MODEL, if set, overrides both (handy for experiments: OLLAMA_MODEL=qwen2.5:7b python -m eval...).
"""
import os

from dotenv import load_dotenv

from app.db import current_corpus

load_dotenv()
PROVIDER = os.getenv("LLM_PROVIDER", "ollama")
DEFAULT_MODELS = {"handbook": "llama3.2", "pandas": "qwen2.5:7b"}


def ollama_model(corpus: str | None = None) -> str:
    """Which Ollama model answers for this collection (default: the collection in use right now)."""
    corpus = corpus or current_corpus.get()
    if os.getenv("OLLAMA_MODEL"):                       # one model for everything (experiments)
        return os.environ["OLLAMA_MODEL"]
    return os.getenv(f"OLLAMA_MODEL_{corpus.upper()}", DEFAULT_MODELS.get(corpus, "llama3.2"))


def model_name(corpus: str | None = None) -> str:
    """The model that will write the answer, as shown in API responses."""
    if PROVIDER == "claude":
        return os.getenv("CLAUDE_MODEL", "claude-haiku-5-5")
    return ollama_model(corpus)


def generate(system: str, user: str, max_tokens: int = 600) -> str:
    """system = the rules for the model. user = the actual request (question + sources)."""
    if PROVIDER == "claude":
        return _claude(system, user, max_tokens)
    return _ollama(system, user, max_tokens)


def _ollama(system: str, user: str, max_tokens: int) -> str:
    import ollama
    resp = ollama.chat(
        model=ollama_model(),
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        # temperature 0 = always pick the most likely next word: same input, same answer.
        # Good for RAG, where we want facts, not creativity.
        options={"temperature": 0, "num_predict": max_tokens},
    )
    return resp["message"]["content"].strip()


def _claude(system: str, user: str, max_tokens: int) -> str:
    import anthropic
    client = anthropic.Anthropic()          # reads ANTHROPIC_API_KEY from the environment
    resp = client.messages.create(
        model=os.getenv("CLAUDE_MODEL", "claude-haiku-5-5"),
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": user}],
    )
    return "".join(b.text for b in resp.content if b.type == "text").strip()
