"""
RAG retriever — retrieves relevant context before LLM invocation.

Production pattern: augment every LLM request with relevant grounding
context retrieved from a knowledge base. This reduces hallucination,
enables domain-specific knowledge without fine-tuning, and keeps the
knowledge base updatable without model retraining.
"""

from dataclasses import dataclass
from typing import Optional

from ..cache.semantic_cache import _cosine_similarity, _tfidf_vector


@dataclass
class Document:
    doc_id: str
    content: str
    metadata: dict
    embedding: Optional[dict[str, float]] = None


@dataclass
class RetrievedContext:
    query: str
    documents: list[Document]
    scores: list[float]

    def format_for_prompt(self, max_chars: int = 2000) -> str:
        """Format retrieved documents into a prompt-injectable context block."""
        lines = ["[Retrieved Context]"]
        total = 0
        for i, (doc, score) in enumerate(zip(self.documents, self.scores), 1):
            snippet = doc.content[:500]
            entry = f"\n[{i}] (relevance={score:.2f})\n{snippet}"
            if total + len(entry) > max_chars:
                break
            lines.append(entry)
            total += len(entry)
        lines.append("[End Context]")
        return "\n".join(lines)


class InMemoryRetriever:
    """
    In-memory retriever using term-frequency cosine similarity.

    Production replacement: swap with your vector DB (Pinecone, Weaviate,
    pgvector, DynamoDB + embedding service). The interface stays the same.
    """

    def __init__(self, top_k: int = 3) -> None:
        self._documents: list[Document] = []
        self.top_k = top_k

    def add_document(self, doc: Document) -> None:
        if doc.embedding is None:
            doc.embedding = self._simple_embed(doc.content)
        self._documents.append(doc)

    def retrieve(self, query: str, top_k: Optional[int] = None) -> RetrievedContext:
        k = top_k or self.top_k
        query_embedding = self._simple_embed(query)

        scored = [
            (doc, self._cosine_similarity(query_embedding, doc.embedding))
            for doc in self._documents
            if doc.embedding is not None
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        top = scored[:k]

        return RetrievedContext(
            query=query,
            documents=[d for d, _ in top],
            scores=[s for _, s in top],
        )

    def _simple_embed(self, text: str) -> dict[str, float]:
        """
        Term-frequency vector keyed by word, so query and document vectors
        share one vocabulary and only matching words contribute to the score.
        In production: call your embedding model (Bedrock Titan, OpenAI, etc.)
        """
        return _tfidf_vector(text)

    def _cosine_similarity(self, a: dict[str, float], b: dict[str, float]) -> float:
        return _cosine_similarity(a, b)

    def __len__(self) -> int:
        return len(self._documents)
