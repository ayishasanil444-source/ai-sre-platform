
import os
import uuid
from typing import Any

import torch
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer


# --------------------------------------------------
# Configuration
# --------------------------------------------------

QDRANT_URL = os.getenv(
    "QDRANT_URL",
    "http://localhost:6333"
)

COLLECTION_NAME = "incident_knowledge"

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


# --------------------------------------------------
# Lazy initialization
# --------------------------------------------------

_qdrant_client = None
_embedding_model = None


def get_qdrant_client() -> QdrantClient:
    """Create and return the Qdrant client."""

    global _qdrant_client

    if _qdrant_client is None:
        _qdrant_client = QdrantClient(url=QDRANT_URL)

    return _qdrant_client


def get_embedding_model() -> SentenceTransformer:
    """Load the pretrained embedding model."""

    global _embedding_model

    if _embedding_model is None:
        _embedding_model = SentenceTransformer(
            EMBEDDING_MODEL_NAME,
            device=DEVICE
        )

    return _embedding_model


# --------------------------------------------------
# Collection management
# --------------------------------------------------

def create_collection() -> None:
    """Create the collection if it does not exist."""

    client = get_qdrant_client()

    collections = [
        collection.name
        for collection in client.get_collections().collections
    ]

    if COLLECTION_NAME not in collections:
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=models.VectorParams(
                size=EMBEDDING_DIMENSION,
                distance=models.Distance.COSINE
            )
        )

        print(f"Created collection: {COLLECTION_NAME}")


# --------------------------------------------------
# Embedding generation
# --------------------------------------------------

def generate_embedding(text: str) -> list[float]:
    """Convert text into a normalized 384-dimensional vector."""

    if not text or not text.strip():
        raise ValueError("Text cannot be empty.")

    model = get_embedding_model()

    embedding = model.encode(
        text,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    return embedding.tolist()


# --------------------------------------------------
# Deterministic point IDs
# --------------------------------------------------

def generate_point_id(
    text: str,
    metadata: dict[str, Any]
) -> str:
    """Generate a stable UUID for each knowledge record."""

    record_type = metadata.get("record_type", "incident")
    record_identifier = metadata.get("incident_id")

    if record_identifier is None:
        record_identifier = metadata.get("runbook_id")

    if record_identifier is None:
        record_identifier = text.strip()

    unique_key = (
        f"{COLLECTION_NAME}:"
        f"{record_type}:"
        f"{record_identifier}"
    )

    return str(uuid.uuid5(uuid.NAMESPACE_URL, unique_key))


# --------------------------------------------------
# Store knowledge
# --------------------------------------------------

def add_knowledge(
    text: str,
    metadata: dict[str, Any] | None = None
) -> str:
    """Generate an embedding and store knowledge in Qdrant."""

    if not text or not text.strip():
        raise ValueError("Knowledge text cannot be empty.")

    record_metadata = dict(metadata or {})

    create_collection()

    client = get_qdrant_client()
    embedding = generate_embedding(text)

    point_id = generate_point_id(
        text,
        record_metadata
    )

    payload = {
        "content": text,
        "metadata": record_metadata
    }

    client.upsert(
        collection_name=COLLECTION_NAME,
        points=[
            models.PointStruct(
                id=point_id,
                vector=embedding,
                payload=payload
            )
        ],
        wait=True
    )

    return point_id


# --------------------------------------------------
# Search knowledge with metadata filtering
# --------------------------------------------------

def search_knowledge(
    query: str,
    limit: int = 3,
    record_type: str | None = None
) -> list[dict[str, Any]]:
    """
    Search knowledge using semantic similarity.

    record_type:
        "incident" -> historical incidents only
        "runbook"  -> runbooks only
        None       -> all knowledge records
    """

    if not query or not query.strip():
        raise ValueError("Search query cannot be empty.")

    if limit < 1:
        raise ValueError("Search limit must be at least 1.")

    if record_type not in (None, "incident", "runbook"):
        raise ValueError(
            "record_type must be 'incident', 'runbook', or None."
        )

    create_collection()

    client = get_qdrant_client()
    query_embedding = generate_embedding(query)

    query_filter = None

    if record_type is not None:
        query_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="metadata.record_type",
                    match=models.MatchValue(
                        value=record_type
                    )
                )
            ]
        )

    search_results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_embedding,
        query_filter=query_filter,
        limit=limit,
        with_payload=True
    )

    results = []

    for point in search_results.points:

        payload = point.payload or {}

        results.append({
            "id": str(point.id),
            "content": payload.get("content", ""),
            "metadata": payload.get("metadata", {}),
            "similarity_score": float(point.score)
        })

    return results


# --------------------------------------------------
# Collection statistics
# --------------------------------------------------

def get_knowledge_count(
    record_type: str | None = None
) -> int:
    """Return total records or records of a specific type."""

    create_collection()

    client = get_qdrant_client()

    count_filter = None

    if record_type is not None:
        if record_type not in ("incident", "runbook"):
            raise ValueError(
                "record_type must be 'incident' or 'runbook'."
            )

        count_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="metadata.record_type",
                    match=models.MatchValue(
                        value=record_type
                    )
                )
            ]
        )

    result = client.count(
        collection_name=COLLECTION_NAME,
        count_filter=count_filter,
        exact=True
    )

    return result.count
