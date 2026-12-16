"""Embedding store with an on-disk cache.

Every text (chunk or question) is embedded once with the Gemini embedding
model and saved in .cache/embeddings.npz, keyed by a hash of the model name
and the text. Re-running the help desk, the tests or the evaluation then
costs no embedding calls for texts already seen, which matters on a
rate-limited free key. If a chunk's text changes, its hash changes, so it is
embedded again automatically.
"""
import hashlib

import numpy as np

from helpdesk import config, llm

CACHE_FILE = config.CACHE_DIR / "embeddings.npz"
BATCH_SIZE = 50   # texts per embedding request (the API accepts up to 100)


def _key(text: str) -> str:
    return hashlib.sha1(f"{config.EMBED_MODEL}\n{text}".encode("utf-8")).hexdigest()


class EmbeddingStore:
    """Looks embeddings up in the cache and only calls Gemini for new texts."""

    def __init__(self, path=CACHE_FILE):
        self.path = path
        self._vectors: dict[str, np.ndarray] = {}
        if path.exists():
            with np.load(path) as saved:
                self._vectors = {key: saved[key] for key in saved.files}

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return one unit-length vector per text, as a (len(texts), dims) array."""
        missing = list(dict.fromkeys(t for t in texts if _key(t) not in self._vectors))
        for start in range(0, len(missing), BATCH_SIZE):
            batch = missing[start : start + BATCH_SIZE]
            for text, vector in zip(batch, llm.embed(batch)):
                self._vectors[_key(text)] = np.asarray(vector, dtype=np.float32)
        if missing:
            self._save()

        matrix = np.stack([self._vectors[_key(t)] for t in texts])
        # Normalise so that a dot product equals cosine similarity.
        return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(self.path, **self._vectors)
