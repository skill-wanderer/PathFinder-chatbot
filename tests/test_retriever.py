from types import SimpleNamespace
from unittest.mock import MagicMock

from qdrant_client.models import FieldCondition, Filter, MatchAny, MatchText, MatchValue

from app.services.retriever import list_domains, retrieve_chunks

QUERY_VECTOR = [0.1, 0.2, 0.3]


class FakeEmbeddings:
    def embed_query(self, text: str) -> list[float]:
        return QUERY_VECTOR

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [QUERY_VECTOR for _ in texts]


def _point(score: float = 0.9, **payload):
    return SimpleNamespace(score=score, payload=payload)


def _qdrant(points=()) -> MagicMock:
    qdrant = MagicMock()
    qdrant.query_points.return_value = SimpleNamespace(points=list(points))
    return qdrant


def _filter_of(qdrant: MagicMock):
    return qdrant.query_points.call_args.kwargs["query_filter"]


def _conditions(qdrant: MagicMock) -> list[FieldCondition]:
    query_filter = _filter_of(qdrant)
    assert isinstance(query_filter, Filter)
    return query_filter.must


def test_no_filter_when_no_domain_and_no_url(settings):
    qdrant = _qdrant()
    retrieve_chunks("q", FakeEmbeddings(), qdrant, settings)
    assert _filter_of(qdrant) is None


def test_single_domain_uses_match_value(settings):
    qdrant = _qdrant()
    retrieve_chunks("q", FakeEmbeddings(), qdrant, settings, domains=["a.com"])
    (cond,) = _conditions(qdrant)
    assert cond.key == "domain"
    assert isinstance(cond.match, MatchValue)
    assert cond.match.value == "a.com"


def test_multiple_domains_use_match_any(settings):
    qdrant = _qdrant()
    retrieve_chunks("q", FakeEmbeddings(), qdrant, settings, domains=["a.com", "b.com"])
    (cond,) = _conditions(qdrant)
    assert cond.key == "domain"
    assert isinstance(cond.match, MatchAny)
    assert cond.match.any == ["a.com", "b.com"]


def test_url_uses_match_text(settings):
    qdrant = _qdrant()
    retrieve_chunks("q", FakeEmbeddings(), qdrant, settings, url="https://a.com/docs")
    (cond,) = _conditions(qdrant)
    assert cond.key == "url"
    assert isinstance(cond.match, MatchText)
    assert cond.match.text == "https://a.com/docs"


def test_domain_and_url_are_both_required(settings):
    qdrant = _qdrant()
    retrieve_chunks(
        "q", FakeEmbeddings(), qdrant, settings, domains=["a.com"], url="https://a.com/x"
    )
    conds = _conditions(qdrant)
    assert [c.key for c in conds] == ["domain", "url"]


def test_empty_domain_list_means_no_filter(settings):
    qdrant = _qdrant()
    retrieve_chunks("q", FakeEmbeddings(), qdrant, settings, domains=[])
    assert _filter_of(qdrant) is None


def test_search_parameters_come_from_settings(settings):
    qdrant = _qdrant()
    retrieve_chunks("what?", FakeEmbeddings(), qdrant, settings)
    kwargs = qdrant.query_points.call_args.kwargs
    assert kwargs["collection_name"] == "test_pages"
    assert kwargs["query"] == QUERY_VECTOR
    assert kwargs["limit"] == 3
    assert kwargs["score_threshold"] == 0.4
    assert kwargs["with_payload"] is True


def test_context_and_sources_are_built_from_payload(settings):
    qdrant = _qdrant(
        [
            _point(
                score=0.91234,
                title="Page A",
                url="https://a.com/a",
                text="alpha",
                chunk_index=2,
                total_chunks=5,
            ),
            _point(score=0.5, text="beta"),  # missing metadata falls back to defaults
        ]
    )
    context, sources = retrieve_chunks("q", FakeEmbeddings(), qdrant, settings)

    assert context == (
        "[Source: Page A — https://a.com/a]\nalpha\n\n---\n\n[Source:  — ]\nbeta"
    )
    assert len(sources) == 2
    assert sources[0].model_dump() == {
        "title": "Page A",
        "url": "https://a.com/a",
        "chunk_index": 2,
        "total_chunks": 5,
        "score": 0.9123,
    }
    assert sources[1].model_dump() == {
        "title": "",
        "url": "",
        "chunk_index": 0,
        "total_chunks": 1,
        "score": 0.5,
    }


def test_no_results_returns_empty_context_and_sources(settings):
    context, sources = retrieve_chunks("q", FakeEmbeddings(), _qdrant(), settings)
    assert context == ""
    assert sources == []


def test_list_domains_paginates_dedups_and_sorts(settings):
    qdrant = MagicMock()
    page1 = [
        SimpleNamespace(payload={"domain": "b.com"}),
        SimpleNamespace(payload={"domain": "a.com"}),
        SimpleNamespace(payload={}),  # no domain key
    ]
    page2 = [
        SimpleNamespace(payload={"domain": "a.com"}),
        SimpleNamespace(payload={"domain": ""}),  # empty domain ignored
    ]
    qdrant.scroll.side_effect = [(page1, "cursor-1"), (page2, None)]

    assert list_domains(qdrant, settings) == ["a.com", "b.com"]

    assert qdrant.scroll.call_count == 2
    first, second = qdrant.scroll.call_args_list
    assert first.kwargs["offset"] is None
    assert second.kwargs["offset"] == "cursor-1"
    assert first.kwargs["collection_name"] == "test_pages"
