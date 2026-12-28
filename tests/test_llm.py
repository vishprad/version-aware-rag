"""Per-collection model choice: llama3.2 for the handbook, qwen2.5 for pandas."""
import app.llm as llm
from app.db import use_corpus


def test_each_collection_gets_its_default_model(monkeypatch):
    for var in ("OLLAMA_MODEL", "OLLAMA_MODEL_HANDBOOK", "OLLAMA_MODEL_PANDAS"):
        monkeypatch.delenv(var, raising=False)
    assert llm.ollama_model("handbook") == "llama3.2"
    assert llm.ollama_model("pandas") == "qwen2.5:7b"


def test_the_collection_in_use_decides(monkeypatch):
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    monkeypatch.setenv("OLLAMA_MODEL_HANDBOOK", "small-model")
    monkeypatch.setenv("OLLAMA_MODEL_PANDAS", "big-model")
    assert llm.ollama_model() == "small-model"
    with use_corpus("pandas"):
        assert llm.ollama_model() == "big-model"


def test_ollama_model_overrides_every_collection(monkeypatch):
    monkeypatch.setenv("OLLAMA_MODEL", "experiment")
    assert llm.ollama_model("handbook") == llm.ollama_model("pandas") == "experiment"


def test_generate_sends_the_collection_model_to_ollama(monkeypatch):
    import ollama
    seen = {}
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    monkeypatch.setenv("OLLAMA_MODEL_PANDAS", "big-model")
    monkeypatch.setattr(llm, "PROVIDER", "ollama")
    monkeypatch.setattr(ollama, "chat", lambda model, **kw: seen.update(model=model) or {"message": {"content": "ok"}})
    with use_corpus("pandas"):
        assert llm.generate("sys", "user") == "ok"
    assert seen["model"] == "big-model"
