import pytest

from app.config import Settings


@pytest.fixture
def settings() -> Settings:
    """Deterministic settings that ignore any local .env file."""
    return Settings(
        _env_file=None,
        LLM_PROVIDER="gemini",
        GEMINI_API_KEY="test-key",
        QDRANT_COLLECTION="test_pages",
        RAG_TOP_K=3,
        RAG_SCORE_THRESHOLD=0.4,
    )
