"""Thin client for the local Ollama HTTP API."""
import json
import time

import requests

from config import OLLAMA_HOST

EMBED_HINTS = ("embed", "nomic", "bge", "gte", "m3", "sentence")


def ping(host: str = OLLAMA_HOST, timeout: int = 5) -> bool:
    try:
        r = requests.get(host.rstrip("/") + "/api/version", timeout=timeout)
        return r.status_code == 200
    except Exception:
        return False


def list_models(host: str = OLLAMA_HOST, timeout: int = 10) -> list[dict]:
    r = requests.get(host.rstrip("/") + "/api/tags", timeout=timeout)
    r.raise_for_status()
    data = r.json()
    models = []
    for m in data.get("models", []):
        try:
            name = m.get("name", "")
            low = name.lower()
            kind = "embed" if any(h in low for h in EMBED_HINTS) else "chat"
            models.append({
                "name": name,
                "size": m.get("size", 0),
                "modified": m.get("modified_at", ""),
                "family": (m.get("details") or {}).get("family", ""),
                "kind": kind,
            })
        except Exception:
            continue
    return models


def pull_status(host: str = OLLAMA_HOST) -> str:
    if ping(host):
        return "online"
    return "offline"


def stream_chat(model, messages, temperature=0.7, host=OLLAMA_HOST, options=None):
    """Generator yielding {'finish': False, 'delta': str} dicts."""
    host = host.rstrip("/")
    payload = {
        "model": model,
        "messages": messages,
        "stream": True,
        "options": {
            "temperature": float(temperature),
            "think": False,
        },
    }
    if options:
        payload["options"].update(options)
    try:
        with requests.post(host + "/api/chat", json=payload, stream=True, timeout=600) as resp:
            if resp.status_code != 200:
                yield {"finish": True, "error": f"Ollama 返回 {resp.status_code}: {resp.text[:300]}"}
                return
            for raw in resp.iter_lines(decode_unicode=True):
                if not raw:
                    continue
                try:
                    obj = json.loads(raw)
                except Exception:
                    continue
                if obj.get("error"):
                    yield {"finish": True, "error": str(obj["error"])}
                    return
                msg = obj.get("message", {})
                delta = msg.get("content") or ""
                if delta:
                    yield {"finish": False, "delta": delta}
                if obj.get("done"):
                    prompt_eval = obj.get("prompt_eval_count", 0)
                    eval_count = obj.get("eval_count", 0)
                    yield {"finish": True, "stats": {"in_tokens": prompt_eval, "out_tokens": eval_count}}
                    return
    except requests.RequestException as e:
        yield {"finish": True, "error": f"无法连接 Ollama: {e}"}
        return
    yield {"finish": True, "error": "Ollama 流式响应意外结束"}