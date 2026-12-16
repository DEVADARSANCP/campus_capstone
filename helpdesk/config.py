"""Central settings for the help desk.

Every path, model name and tuning value lives here, so experiments change one
file and the rest of the code stays the same.
"""
import os
from pathlib import Path

from dotenv import load_dotenv

# --- Paths --------------------------------------------------------------------
# Repo root = the folder that contains the helpdesk/ package.
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"                  # the unzipped data pack (not committed)
DOCS_DIR = DATA_DIR / "documents"             # the 4 source PDFs
CACHE_DIR = ROOT_DIR / ".cache"               # chunks + embeddings cache (not committed)

# --- Gemini -------------------------------------------------------------------
# Gemini is called through its OpenAI-compatible endpoint with the `openai` package.
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
CHAT_MODEL = "gemini-3.5-flash-lite"          # writes the answers
EMBED_MODEL = "gemini-embedding-001"          # turns chunks and questions into vectors

# 0 = always pick the most likely wording: answers are repeatable run to run.
TEMPERATURE = 0.0

# Free-tier keys are rate limited, so calls are retried with a wait.
MAX_RETRIES = 5

# --- Retrieval ----------------------------------------------------------------
TOP_K = 6          # chunks passed to the answer model
RRF_K = 60         # Reciprocal Rank Fusion constant (standard value from the RRF paper)
# Add chunks that point to a retrieved section ("see section 3"); see experiments.md, exp. 3.
FOLLOW_CROSS_REFERENCES = True


def get_api_key() -> str:
    """Read GEMINI_API_KEY from .env (or the environment) and fail clearly if it is missing."""
    load_dotenv(ROOT_DIR / ".env")
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Copy .env.example to .env and paste your key after the '='."
        )
    return key
