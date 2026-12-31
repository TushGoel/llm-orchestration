"""Tests for RAG retrieval."""

from src.rag.retriever import Document, InMemoryRetriever


def test_retrieve_relevant_document():
    retriever = InMemoryRetriever(top_k=2)
    retriever.add_document(Document("d1", "Step Functions provides durable execution", {}))
    retriever.add_document(Document("d2", "DynamoDB is a NoSQL database", {}))
    retriever.add_document(Document("d3", "Lambda runs serverless compute functions", {}))

    context = retriever.retrieve("Step Functions durable execution")
    assert context.documents[0].doc_id == "d1"
    assert len(context.documents) <= 2


def test_format_for_prompt():
    retriever = InMemoryRetriever()
    retriever.add_document(Document("d1", "MCP enables governed tool access for agents", {}))
    context = retriever.retrieve("MCP tool access")
    formatted = context.format_for_prompt()
    assert "[Retrieved Context]" in formatted
    assert "MCP" in formatted


def test_empty_retriever_returns_empty():
    retriever = InMemoryRetriever()
    context = retriever.retrieve("anything")
    assert context.documents == []
    assert context.scores == []


def test_top_k_limits_results():
    retriever = InMemoryRetriever(top_k=2)
    for i in range(5):
        retriever.add_document(Document(f"d{i}", f"document content {i}", {}))
    context = retriever.retrieve("document content")
    assert len(context.documents) <= 2


def test_unrelated_document_scores_low_and_related_higher():
    retriever = InMemoryRetriever(top_k=2)
    retriever.add_document(Document("unrelated", "zebra yak xylophone", {}))
    retriever.add_document(Document("related", "apple banana cherry", {}))
    context = retriever.retrieve("apple banana cherry")
    scores = dict(zip((d.doc_id for d in context.documents), context.scores))
    assert scores["unrelated"] < 0.1
    assert scores["related"] > scores["unrelated"]
    assert context.documents[0].doc_id == "related"
