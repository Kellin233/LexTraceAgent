from Researcher.retrievers.postgres import PostgresRetriever
from Researcher.types import Document


class _FakePostgres(PostgresRetriever):
    def __init__(self):
        pass

    def vector(self, query, **kwargs):
        return [Document("vector A", {"chunk_id": "a"}), Document("vector B", {"chunk_id": "b"})]

    def bm25(self, query, **kwargs):
        return [Document("bm25 B", {"chunk_id": "b"}), Document("bm25 C", {"chunk_id": "c"})]


def test_rrf_deduplicates_by_chunk_id():
    rows = _FakePostgres().hybrid("termination", session_id="session-a", limit=3)
    assert [row.metadata["chunk_id"] for row in rows] == ["b", "a", "c"]
    assert all(row.metadata["retriever"] == "hybrid" for row in rows)
