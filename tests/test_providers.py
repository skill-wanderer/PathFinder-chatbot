import pytest
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from app.services.embeddings import build_embeddings
from app.services.llm import build_llm


@pytest.mark.parametrize("builder", [build_llm, build_embeddings])
def test_unknown_provider_raises_value_error(builder, settings):
    bad = settings.model_copy(update={"LLM_PROVIDER": "openai"})
    with pytest.raises(ValueError, match="Unknown LLM_PROVIDER: 'openai'"):
        builder(bad)


@pytest.mark.parametrize("builder", [build_llm, build_embeddings])
def test_provider_name_is_case_insensitive(builder, settings):
    mixed = settings.model_copy(update={"LLM_PROVIDER": "GeMiNi"})
    builder(mixed)  # must not raise


def test_gemini_llm(settings):
    llm = build_llm(settings)
    assert isinstance(llm, ChatGoogleGenerativeAI)
    assert llm.model.endswith("gemini-2.0-flash")
    assert llm.temperature == 0.3


def test_selfhost_llm(settings):
    selfhost = settings.model_copy(
        update={
            "LLM_PROVIDER": "selfhost",
            "SELFHOST_LLM_MODEL": "mistral",
            "SELFHOST_BASE_URL": "http://llm.local:11434/v1",
        }
    )
    llm = build_llm(selfhost)
    assert isinstance(llm, ChatOpenAI)
    assert llm.model_name == "mistral"
    assert llm.openai_api_base == "http://llm.local:11434/v1"
    assert llm.temperature == 0.3


def test_gemini_embeddings(settings):
    emb = build_embeddings(settings)
    assert isinstance(emb, GoogleGenerativeAIEmbeddings)
    assert emb.model == "models/gemini-embedding-001"


def test_selfhost_embeddings(settings):
    selfhost = settings.model_copy(
        update={
            "LLM_PROVIDER": "selfhost",
            "SELFHOST_EMBEDDING_MODEL": "nomic",
            "SELFHOST_EMBEDDING_DIMENSIONS": 768,
            "SELFHOST_BASE_URL": "http://llm.local:11434/v1",
        }
    )
    emb = build_embeddings(selfhost)
    assert isinstance(emb, OpenAIEmbeddings)
    assert emb.model == "nomic"
    assert emb.dimensions == 768
    assert emb.openai_api_base == "http://llm.local:11434/v1"
