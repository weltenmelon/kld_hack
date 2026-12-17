import os, re
from pathlib  import Path
import requests
from pydantic import BaseModel, ValidationError
from dotenv import load_dotenv

load_dotenv(dotenv_path=Path(__file__).resolve().parents[1] / ".env", verbose=True)
THINK_RE = re.compile(r"<think>.*?</think>", re.S)


class GigaChatBackend:
    def __init__(self):
        self.url = os.getenv("GIGACHAT_BASE_URL", "https://api.aistudio.giga.chat/v1") + "/chat/completions"
        self.key = os.getenv("GIGACHAT_API_KEY")
        if not self.key:
            raise RuntimeError("GIGACHAT_API_KEY не задан в .env")
        # GigaChatBackend.__init__
        self.fast = os.getenv("GIGACHAT_API_MODEL_ID", "GigaChat-4-37B-A4B")
        self.strong = os.getenv("GIGACHAT_API_STRONG_MODEL_ID", self.fast)

    def chat(self, messages, temperature=0.3, strong=False, json_mode=False) -> str:
        r = requests.post(
            self.url,
            headers={"Authorization": f"Bearer {self.key}"},
            json={"model": self.strong if strong else self.fast,
                  "messages": messages, "temperature": temperature},
            timeout=120,
        )
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]


class OllamaBackend:
    def __init__(self):
        from ollama import Client
        # OllamaBackend.__init__
        host = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").removesuffix("/v1")
        self.client = Client(host=host)
        self.model = os.getenv("OLLAMA_MODEL", "qwen3.5:4b")

    def chat(self, messages, temperature=0.3, strong=False, json_mode=False) -> str:
        resp = self.client.chat(
            model=self.model, messages=messages, think=False,
            format="json" if json_mode else None,
            options={"temperature": temperature, "num_ctx": 8192},
        )
        ec, ed = resp.get("eval_count", 0), resp.get("eval_duration", 1) / 1e9
        print(f"[ollama] {ec} tok, {ec / max(ed, 1e-9):.1f} tok/s")
        return resp["message"]["content"]


_BACKENDS = {"gigachat": GigaChatBackend, "ollama": OllamaBackend}
_instances = {}
_current = os.getenv("LLM_PROVIDER", "gigachat")
print(f"[llm] using {_current} backend")


def set_provider(name: str):          # вызывается из сайдбара Streamlit
    global _current
    _current = name


def get_provider() -> str:
    return _current


def _backend():
    if _current not in _instances:
        _instances[_current] = _BACKENDS[_current]()
    return _instances[_current]


def chat(messages, temperature=0.3, strong=False) -> str:
    text = _backend().chat(messages, temperature, strong)
    return THINK_RE.sub("", text).strip()


def chat_json(messages, model_cls: type[BaseModel], strong=False, retries=2):
    msgs = list(messages)
    for _ in range(retries + 1):
        raw = THINK_RE.sub("", _backend().chat(msgs, 0.2, strong, json_mode=True))
        m = re.search(r"\{.*\}", raw, re.S)
        try:
            return model_cls.model_validate_json(m.group(0) if m else raw)
        except (ValidationError, ValueError) as e:
            msgs += [{"role": "assistant", "content": raw},
                     {"role": "user", "content": f"Невалидный JSON: {e}. Верни только исправленный JSON."}]
    raise RuntimeError("LLM не вернул валидный JSON")
