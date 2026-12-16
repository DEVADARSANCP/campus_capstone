"""Thin wrapper around the Gemini API.

All model calls in the project go through this module, so the client set-up,
the retry on rate limits and the model names are in one place.
"""
import re
import time
from functools import lru_cache

from openai import APIConnectionError, InternalServerError, OpenAI, RateLimitError

from helpdesk import config


@lru_cache(maxsize=1)
def get_client() -> OpenAI:
    """Create one Gemini client for the whole process (built on first use)."""
    return OpenAI(api_key=config.get_api_key(), base_url=config.GEMINI_BASE_URL)


def _wait_seconds(error: Exception, attempt: int) -> float:
    """How long to wait before retrying.

    Gemini's rate-limit errors often say "retry in 12.3s"; use that if present,
    otherwise back off exponentially (2, 4, 8, ... seconds).
    """
    match = re.search(r"retry in ([\d.]+)\s*s", str(error), flags=re.IGNORECASE)
    if match:
        return float(match.group(1)) + 1.0
    return 2.0 ** (attempt + 1)


def with_retry(call, *args, **kwargs):
    """Run an API call, retrying on rate limits and temporary server errors."""
    for attempt in range(config.MAX_RETRIES):
        try:
            return call(*args, **kwargs)
        except (RateLimitError, InternalServerError, APIConnectionError) as error:
            if attempt == config.MAX_RETRIES - 1:
                raise
            time.sleep(_wait_seconds(error, attempt))


def embed(texts: list[str]) -> list[list[float]]:
    """Embed a list of texts with the Gemini embedding model, in input order.

    Gemini's OpenAI-compatible endpoint returns the vectors in input order but
    leaves `index` empty for the first item, so the order is used as given and
    only the count is checked.
    """
    response = with_retry(
        get_client().embeddings.create, model=config.EMBED_MODEL, input=texts
    )
    if len(response.data) != len(texts):
        raise RuntimeError(f"Asked for {len(texts)} embeddings, got {len(response.data)}")
    return [item.embedding for item in response.data]
