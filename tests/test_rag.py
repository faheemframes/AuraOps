"""
Unit tests for the Qdrant Vector Database RAG integration.
"""

from __future__ import annotations

import pytest
from app.rag.vector_store import QdrantRAGStore, DEFAULT_KNOWLEDGE_DOCS


class TestQdrantRAG:
    """Test suite for Qdrant vector search and knowledge base."""

    @pytest.fixture
    def rag_store(self):
        """Create an isolated in-memory Qdrant RAG store."""
        return QdrantRAGStore(
            location=":memory:",
            collection_name="test_knowledge_base",
        )

    def test_default_collection_seeded(self, rag_store):
        """Ensure default FAQ knowledge is seeded into Qdrant collection."""
        count = rag_store.client.count(collection_name=rag_store.collection_name).count
        assert count == len(DEFAULT_KNOWLEDGE_DOCS)
        assert count >= 10

    def test_semantic_similarity_search_hours(self, rag_store):
        """Searching for operating hours should retrieve the hours document."""
        results = rag_store.similarity_search("What time do you open on weekdays?", k=1)
        assert len(results) == 1
        assert "9 AM" in results[0]["content"]
        assert results[0]["topic"] == "hours"

    def test_semantic_similarity_search_parking(self, rag_store):
        """Searching for parking should retrieve the parking document."""
        results = rag_store.similarity_search("Where can I park my car?", k=1)
        assert len(results) == 1
        assert "parking" in results[0]["content"].lower()
        assert results[0]["topic"] == "parking"

    def test_custom_document_ingestion(self, rag_store):
        """Verify dynamic ingestion of new documents into Qdrant."""
        custom_docs = [
            {
                "id": "faq-vip-lounge",
                "topic": "vip",
                "title": "VIP Membership",
                "content": "VIP members receive 20% off all styling and priority weekend bookings.",
            }
        ]
        inserted = rag_store.add_documents(custom_docs)
        assert inserted == 1

        results = rag_store.similarity_search("vip perks and weekend bookings", k=1)
        assert len(results) == 1
        assert "VIP members" in results[0]["content"]

    def test_empty_or_low_similarity_search(self, rag_store):
        """Queries with high score threshold on unrelated topics should return empty or low score."""
        results = rag_store.similarity_search("completely unrelated alien astronomy topic", k=1, score_threshold=0.95)
        assert len(results) == 0
