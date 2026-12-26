"""Hybrid search: vector search (Qdrant) + keyword search (BM25)."""
import re

from qdrant_client import QdrantClient, models
from rank_bm25 import BM25Okapi

from app.config import Settings
from app.schemas import Document, SearchHit

STOPWORDS = frozenset(
    "a an and are as at be by do does for from how in is it of on or that the "
    "this to was what when where which who why with".split()
)


def open_qdrant(settings: Settings) -> QdrantClient:
    if settings.qdrant_url:
        return QdrantClient(
            url=settings.qdrant_url,
            api_key=settings.qdrant_api_key.get_secret_value() or None,
        )
    return QdrantClient(path=settings.storage_path)


def tokenize(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    """Merge ranked id lists. Ids ranked high in several lists come first."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


class HybridRetriever:
    def __init__(self, client: QdrantClient, collection: str):
        self.client = client
        self.collection = collection
        self.documents: dict[int, Document] = {}
        self._ids: list[int] = []
        self._tokens: list[set[str]] = []
        self._bm25: BM25Okapi | None = None

    def index(self, documents: list[Document], vectors: list[list[float]]) -> None:
        """Replace the collection with these documents."""
        if not documents or len(documents) != len(vectors):
            raise ValueError("Need one vector for every document, and at least one document.")
        if self.client.collection_exists(self.collection):
            self.client.delete_collection(self.collection)
        self.client.create_collection(
            self.collection,
            vectors_config=models.VectorParams(
                size=len(vectors[0]), distance=models.Distance.COSINE
            ),
        )
        points = [
            models.PointStruct(id=d.id, vector=v, payload={"text": d.text})
            for d, v in zip(documents, vectors)
        ]
        for start in range(0, len(points), 100):
            self.client.upsert(self.collection, points=points[start : start + 100])
        self.load()

    def load(self) -> None:
        """Rebuild the in-memory keyword index from what Qdrant has stored."""
        self.documents = {}
        if self.client.collection_exists(self.collection):
            offset = None
            while True:
                points, offset = self.client.scroll(
                    self.collection, limit=256, offset=offset, with_payload=True
                )
                for p in points:
                    self.documents[p.id] = Document(id=p.id, text=p.payload["text"])
                if offset is None:
                    break
        self._ids = sorted(self.documents)
        corpus = [tokenize(self.documents[i].text) for i in self._ids]
        self._tokens = [set(words) for words in corpus]
        self._bm25 = BM25Okapi(corpus) if corpus else None

    def keyword_ranking(self, query: str, limit: int) -> list[int]:
        words = tokenize(query)
        if self._bm25 is None or not words:
            return []
        scores = self._bm25.get_scores(words)
        # Only keep documents that share at least one word with the query.
        matches = [
            (score, doc_id)
            for score, doc_id, tokens in zip(scores, self._ids, self._tokens)
            if tokens.intersection(words)
        ]
        matches.sort(key=lambda item: (-item[0], item[1]))
        return [doc_id for _, doc_id in matches[:limit]]

    def vector_ranking(self, vector: list[float], limit: int) -> list[int]:
        result = self.client.query_points(self.collection, query=vector, limit=limit)
        return [point.id for point in result.points]

    def search(self, query: str, vector: list[float], top_k: int) -> list[SearchHit]:
        if not self.documents:
            return []
        candidates = max(top_k * 5, 20)
        fused = reciprocal_rank_fusion(
            [self.vector_ranking(vector, candidates), self.keyword_ranking(query, candidates)]
        )
        return [
            SearchHit(**self.documents[doc_id].model_dump(), score=score)
            for doc_id, score in fused[:top_k]
        ]
