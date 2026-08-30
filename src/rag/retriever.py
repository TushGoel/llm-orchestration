"""
RAG retriever — retrieves relevant context before LLM invocation.

Production pattern: augment every LLM request with relevant grounding
context retrieved from a knowledge base. This reduces hallucination,
enables domain-specific knowledge without fine-tuning, and keeps the
knowledge base updatable without model retraining.
"""

from dataclasses import dataclass
from typing import Optional
import math


@dataclass
class Document:
    doc_id: str
    content: str
    metadata: dict
    embedding: Optional[list[float]] = None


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
    In-memory vector retriever using cosine similarity.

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

    def _simple_embed(self, text: str) -> list[float]:
        """
        Bag-of-words embedding for demonstration.
        In production: call your embedding model (Bedrock Titan, OpenAI, etc.)
        """
        words = text.lower().split()
        vocab = sorted(set(words))
        return [words.count(w) / (len(words) + 1e-9) for w in vocab] if vocab else [0.0]

    def _cosine_similarity(self, a: list[float], b: list[float]) -> float:
        if len(a) != len(b):
            # Pad shorter vector with zeros
            max_len = max(len(a), len(b))
            a = a + [0.0] * (max_len - len(a))
            b = b + [0.0] * (max_len - len(b))
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x ** 2 for x in a))
        norm_b = math.sqrt(sum(x ** 2 for x in b))
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)

    def __len__(self) -> int:
        return len(self._documents)
