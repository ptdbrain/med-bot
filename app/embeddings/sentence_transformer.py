from __future__ import annotations

from typing import Any

from app.embeddings.base import EmbeddingProvider


class SentenceTransformerEmbedding(EmbeddingProvider):
    def __init__(
        self,
        model_name: str = "BAAI/bge-m3",
        device: str = "cpu",
        batch_size: int = 8,
        model: Any | None = None,
        local_files_only: bool = False,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self._model = model
        self.local_files_only = local_files_only

    @property
    def fingerprint(self) -> str:
        # Same format as index_manifest.embedding_fingerprint(settings): vectors are L2-normalized, no prefix.
        return f"sentence-transformers:{self.model_name}:normalized"

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self._get_model().encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        if hasattr(vectors, "tolist"):
            vectors = vectors.tolist()
        return [[float(value) for value in vector] for vector in vectors]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]

    def _get_model(self):
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "Dense embedding cần sentence-transformers. Cài bằng: pip install -r requirements-rag.txt"
            ) from exc
        self._model = SentenceTransformer(self.model_name, device=self.device, local_files_only=self.local_files_only)
        return self._model
