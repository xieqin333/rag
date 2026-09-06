"""Embeddings backed by local Ollama, with an offline hashing fallback."""
import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import requests

from config import OLLAMA_HOST


class OllamaUnavailable(Exception):
    pass


@dataclass
class EmbedResult:
    name: str
    vector: np.ndarray
    backend: str


class OllamaEmbedder:
    bearer = "ollama"

    def __init__(self, model: str, host: str = OLLAMA_HOST, timeout: int = 120):
        self.model = model
        self.host = host.rstrip("/")
        self.timeout = timeout

    def _post(self, path: str, payload: dict):
        resp = requests.post(self.host + path, json=payload, timeout=self.timeout)
        if resp.status_code != 200:
            raise OllamaUnavailable(f"Ollama 返回 {resp.status_code}: {resp.text[:200]}")
        return resp.json()

    def embed(self, texts: list[str]) -> np.ndarray:
        texts = [t or " " for t in texts]
        try:
            data = self._post("/api/embed", {"model": self.model, "input": texts})
            embeds = data.get("embeddings")
            if not embeds:
                raise OllamaUnavailable("Ollama 未返回 embeddings")
        except OllamaUnavailable:
            embeds = []
            for t in texts:
                data = self._post("/api/embeddings", {"model": self.model, "prompt": t})
                embeds.append(data["embedding"])
        return np.asarray(embeds, dtype=np.float32)

    def is_available(self) -> bool:
        try:
            self.embed(["ping"])
            return True
        except Exception:
            return False


class HashEmbedder:
    """Feature-hashing bag of n-grams. Works fully offline."""

    labels = "fallback"

    def __init__(self, dim: int = 768):
        self.dim = dim

    def _grams(self, text: str) -> list[str]:
        text = text.lower()
        ascii_grams = [text[i:i + 2] for i in range(len(text) - 1)]
        cjk = [ch for ch in text if "\u4e00" <= ch <= "\u9fff"]
        words = text.split()
        grams = list(ascii_grams) + cjk + words
        return grams

    def _vectorize(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for gram in self._grams(text):
            h = int(hashlib.blake2b(gram.encode("utf-8"), digest_size=4).hexdigest(), 16)
            idx = h % self.dim
            sign = 1.0 if (h >> 8) & 1 else -1.0
            vec[idx] += sign
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec

    def embed(self, texts: list[str]) -> np.ndarray:
        with ThreadPoolExecutor(max_workers=8) as ex:
            return np.stack(list(ex.map(self._vectorize, texts))).astype(np.float32)


def make_embedder(model: str, host: str = OLLAMA_HOST):
    """Pick Ollama embedder if possible, otherwise the offline hashing embedder."""
    try:
        emb = OllamaEmbedder(model or "nomic-embed-text", host)
        if emb.is_available():
            return emb
    except Exception:
        pass
    return HashEmbedder()


def embed_batch(embedder, texts: list[str], batch: int = 32) -> np.ndarray:
    out = []
    for i in range(0, len(texts), batch):
        out.append(embedder.embed(texts[i:i + batch]))
    if not out:
        return np.zeros((0, 768), dtype=np.float32)
    return np.vstack(out)