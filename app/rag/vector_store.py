"""
Qdrant Vector Database Integration & RAG Engine for AuraOps.

Provides vector storage, semantic search, and document ingestion for
receptionist knowledge base (policies, hours, services, pricing).
Supports in-memory mode, persistent local disk, and remote Qdrant clusters.
"""

from __future__ import annotations

import hashlib
import logging
import math
import uuid
from typing import List, Dict, Any, Optional

from qdrant_client import QdrantClient
from qdrant_client.http import models

from app.core.settings import settings

logger = logging.getLogger(__name__)

# Default knowledge corpus for AuraOps service business
DEFAULT_KNOWLEDGE_DOCS = [
    {
        "id": "faq-hours",
        "topic": "hours",
        "title": "Operating Hours & Days",
        "content": (
            "We are open Monday through Saturday, 9 AM to 7 PM. "
            "We are closed on Sundays and major public holidays."
        ),
    },
    {
        "id": "faq-location",
        "topic": "location",
        "title": "Business Address & Location",
        "content": (
            "We are located at 123 Main Street, Suite 4, Downtown. "
            "Our building is situated directly across from Central Plaza."
        ),
    },
    {
        "id": "faq-parking",
        "topic": "parking",
        "title": "Parking Information",
        "content": (
            "Free customer parking is available in the dedicated lot directly behind our building. "
            "Valet parking is also available on Friday and Saturday afternoons."
        ),
    },
    {
        "id": "faq-cancellation",
        "topic": "cancellation",
        "title": "Cancellation & Rescheduling Policy",
        "content": (
            "You can cancel or reschedule your appointment free of charge up to 2 hours before "
            "your scheduled start time. Cancellations made within 2 hours may incur a 20% late fee."
        ),
    },
    {
        "id": "faq-pricing",
        "topic": "pricing",
        "title": "Service Prices & Menu",
        "content": (
            "Our prices: Standard Haircut: $30. Hair Coloring & Highlights: $80. "
            "Deep Tissue Massage (60 min): $70. Facial Rejuvenation: $65. Initial Consultation: Free."
        ),
    },
    {
        "id": "faq-services",
        "topic": "services",
        "title": "Available Services",
        "content": (
            "We offer precision haircuts, color treatments, therapeutic massages, "
            "hydrating facials, styling, and complimentary 15-minute consultations."
        ),
    },
    {
        "id": "faq-payment",
        "topic": "payment",
        "title": "Accepted Payment Methods",
        "content": (
            "We accept cash, all major credit/debit cards (Visa, MasterCard, Amex), "
            "Apple Pay, Google Pay, and contactless tap-to-pay."
        ),
    },
    {
        "id": "faq-wifi",
        "topic": "amenities",
        "title": "Guest Amenities & Wi-Fi",
        "content": (
            "High-speed complimentary Wi-Fi is available for all clients. "
            "Network SSID: GuestNet, Password: welcome123. Complimentary refreshments are served in the lounge."
        ),
    },
    {
        "id": "faq-health",
        "topic": "safety",
        "title": "Health & Hygiene Standards",
        "content": (
            "All tools and treatment rooms are sanitized between clients using hospital-grade disinfectants. "
            "Staff follow strict hygiene protocols, and masks are optional upon request."
        ),
    },
    {
        "id": "faq-walkin",
        "topic": "walkin",
        "title": "Walk-ins vs Appointments",
        "content": (
            "While appointments are strongly recommended to guarantee your time slot, "
            "walk-ins are welcome and accommodated subject to provider availability."
        ),
    },
]

DENSE_VECTOR_DIM = 256

from sklearn.feature_extraction.text import TfidfVectorizer

_corpus = [f"{d['title']} {d['topic']} {d['content']}" for d in DEFAULT_KNOWLEDGE_DOCS]
_tfidf_vectorizer = TfidfVectorizer(
    analyzer="char_wb",
    ngram_range=(3, 5),
    max_features=DENSE_VECTOR_DIM,
)
_tfidf_vectorizer.fit(_corpus)


def _fallback_dense_embed(text: str, dim: int = DENSE_VECTOR_DIM) -> List[float]:
    """
    Deterministic sub-word character n-gram dense embedding fallback.
    Used when OpenAI API key is not configured or in offline test environments.
    Computes a normalized dense vector using scikit-learn TfidfVectorizer.
    """
    sp_vec = _tfidf_vectorizer.transform([text])
    arr = sp_vec.toarray()[0]
    norm = math.sqrt(sum(v * v for v in arr))
    if norm > 0:
        return [float(v / norm) for v in arr]
    fallback = [0.0] * dim
    fallback[0] = 1.0
    return fallback


def _openai_embed(text: str) -> List[float]:
    """Embed with OpenAI, or any compatible server set through OPENAI_BASE_URL."""
    from langchain_openai import OpenAIEmbeddings

    return OpenAIEmbeddings(
        model=settings.EMBEDDING_MODEL_NAME,
        api_key=settings.OPENAI_API_KEY,  # type: ignore[arg-type]
        check_embedding_ctx_length=False,  # send plain text; compatible servers reject token ids
        max_retries=1,
    ).embed_query(text)


class QdrantRAGStore:
    """
    RAG vector store powered by Qdrant.
    Manages vector embeddings, indexing, and similarity retrieval.
    """

    def __init__(
        self,
        location: Optional[str] = None,
        collection_name: Optional[str] = None,
    ) -> None:
        self.location = location or settings.QDRANT_LOCATION
        self.collection_name = collection_name or settings.QDRANT_COLLECTION_NAME
        # Decide the embedding backend once. Mixing backends breaks the collection's vector size.
        self._use_openai = False
        self.vector_size = DENSE_VECTOR_DIM
        if settings.OPENAI_API_KEY:
            try:
                self.vector_size = len(_openai_embed("dimension probe"))
                self._use_openai = True
            except Exception as exc:
                logger.warning("Embeddings API unavailable (%s); using local TF-IDF vectors", type(exc).__name__)

        # Initialize Qdrant Client (in-memory or remote)
        if self.location == ":memory:":
            self.client = QdrantClient(":memory:")
        elif self.location.startswith("http://") or self.location.startswith("https://"):
            self.client = QdrantClient(url=self.location)
        else:
            self.client = QdrantClient(path=self.location)

        self._init_collection()
        self._seed_default_knowledge()

    def _get_embedding(self, text: str) -> List[float]:
        """Embed text with the backend chosen at start-up, so vector sizes always match."""
        if self._use_openai:
            return _openai_embed(text)
        return _fallback_dense_embed(text)

    def _init_collection(self) -> None:
        """Create Qdrant collection if not already existing."""
        try:
            collections = self.client.get_collections().collections
            exists = any(c.name == self.collection_name for c in collections)
            if not exists:
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=models.VectorParams(
                        size=self.vector_size,
                        distance=models.Distance.COSINE,
                    ),
                )
                logger.info(
                    "Initialized Qdrant collection '%s' (dim=%d, distance=COSINE)",
                    self.collection_name,
                    self.vector_size,
                )
        except Exception:
            logger.exception("Failed to initialize Qdrant collection '%s'", self.collection_name)

    def _seed_default_knowledge(self) -> None:
        """Ingest baseline FAQ documents into Qdrant."""
        try:
            count = self.client.count(collection_name=self.collection_name).count
            if count == 0:
                self.add_documents(DEFAULT_KNOWLEDGE_DOCS)
                logger.info("Seeded %d default knowledge documents into Qdrant", len(DEFAULT_KNOWLEDGE_DOCS))
        except Exception:
            logger.exception("Failed to seed default knowledge into Qdrant")

    def add_documents(self, documents: List[Dict[str, Any]]) -> int:
        """
        Index documents into Qdrant vector database.
        Each document dict should have 'content' and optional metadata.
        """
        points = []
        for i, doc in enumerate(documents):
            content = doc.get("content", "")
            if not content:
                continue

            text_to_embed = f"{doc.get('title', '')} {doc.get('topic', '')} {content}".strip()
            vector = self._get_embedding(text_to_embed)
            doc_id = doc.get("id") or str(uuid.uuid4())
            # Convert string ID to a UUID integer or deterministic uuid for Qdrant
            point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, doc_id))

            payload = {
                "doc_id": doc_id,
                "title": doc.get("title", ""),
                "topic": doc.get("topic", "general"),
                "content": content,
            }
            points.append(
                models.PointStruct(
                    id=point_id,
                    vector=vector,
                    payload=payload,
                )
            )

        if points:
            self.client.upsert(
                collection_name=self.collection_name,
                points=points,
            )
        return len(points)

    def similarity_search(
        self,
        query: str,
        k: int = 2,
        score_threshold: float = 0.0,
    ) -> List[Dict[str, Any]]:
        """
        Perform semantic similarity vector search across the knowledge collection.
        Returns top-k matching documents with similarity score and metadata.
        """
        try:
            query_vector = self._get_embedding(query)
            if hasattr(self.client, "query_points"):
                response = self.client.query_points(
                    collection_name=self.collection_name,
                    query=query_vector,
                    limit=k,
                    score_threshold=score_threshold if score_threshold > 0 else None,
                )
                hits = response.points
            elif hasattr(self.client, "search"):
                hits = self.client.search(
                    collection_name=self.collection_name,
                    query_vector=query_vector,
                    limit=k,
                    score_threshold=score_threshold if score_threshold > 0 else None,
                )
            else:
                hits = []

            results = []
            for hit in hits:
                results.append({
                    "score": round(hit.score, 4),
                    "id": hit.payload.get("doc_id", str(hit.id)),
                    "title": hit.payload.get("title", ""),
                    "topic": hit.payload.get("topic", ""),
                    "content": hit.payload.get("content", ""),
                })
            return results
        except Exception:
            logger.exception("Qdrant similarity search failed for query: '%s'", query)
            return []


# Global singleton instance
_rag_store: Optional[QdrantRAGStore] = None


def get_rag_store() -> QdrantRAGStore:
    """Retrieve or lazily initialize the singleton Qdrant RAG store."""
    global _rag_store
    if _rag_store is None:
        _rag_store = QdrantRAGStore()
    return _rag_store
