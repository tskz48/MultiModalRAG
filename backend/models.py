"""Small client for the two local Ollama models."""

import os

import httpx
import numpy as np

URL = "http://127.0.0.1:11434/api"
VISION_MODEL = os.getenv("OLLAMA_VISION_MODEL", "qwen3-vl:2b")
EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")


class ModelError(RuntimeError):
    """An actionable error that the interface can show to the user."""


def _post(endpoint: str, model: str, **data) -> dict:
    try:
        response = httpx.post(
            f"{URL}/{endpoint}",
            json={"model": model, **data},
            timeout=httpx.Timeout(240, connect=5),
            trust_env=False,
        )
    except httpx.TimeoutException as exc:
        raise ModelError(f"{model} timed out. Try fewer files or a shorter question.") from exc
    except httpx.RequestError as exc:
        raise ModelError("Could not reach Ollama. Run 'ollama serve' and try again.") from exc

    if response.status_code == 404:
        raise ModelError(f"Install the missing model with 'ollama pull {model}' and try again.")
    if response.is_error:
        raise ModelError(f"Ollama could not run {model}. Check its server log and try again.")
    return response.json()


def embed(texts: list[str], *, query: bool = False) -> np.ndarray:
    """Embed batches and normalize each row for cosine similarity."""
    prefix = "search_query: " if query else "search_document: "
    rows = []
    for start in range(0, len(texts), 32):
        batch = [prefix + text for text in texts[start : start + 32]]
        rows.extend(_post("embed", EMBED_MODEL, input=batch)["embeddings"])
    vectors = np.asarray(rows, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(norms, 1e-12)


def chat(prompt: str, images: list[str]) -> str:
    message = {"role": "user", "content": prompt, "images": images}
    result = _post(
        "chat",
        VISION_MODEL,
        messages=[message],
        stream=False,
        think=False,
        options={"temperature": 0.2, "num_ctx": 8192, "num_predict": 1800},
    )
    answer = result["message"]["content"].strip()
    if not answer:
        raise ModelError(f"{VISION_MODEL} returned an empty answer. Please try again.")
    return answer
