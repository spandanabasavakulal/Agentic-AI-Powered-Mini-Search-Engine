"""Optional local semantic scoring using Ollama's embedding endpoint."""
import os
import hashlib
from pathlib import Path

import numpy as np
import requests
from sklearn.metrics.pairwise import cosine_similarity

from agents.diagnostics import safe_error_message


class OllamaSemanticSearch:
    def __init__(self, model="nomic-embed-text:latest", base_url="http://localhost:11434", timeout=120, batch_size=256, cache_dir=None):
        self.model = model
        self.embed_url = f"{base_url.rstrip('/')}/api/embed"
        self.timeout = timeout
        self.batch_size = max(1, int(batch_size))
        self.cache_dir = Path(cache_dir) if cache_dir else Path(__file__).resolve().parents[1] / "data" / "cache"
        self.document_vectors = None
        self.document_ids = None
        self.query_vectors = {}
        self.error = None

    @staticmethod
    def enabled_by_default():
        return os.getenv("SEMANTIC_RETRIEVAL_ENABLED", "true").strip().lower() not in {"0", "false", "no", "off"}

    def _embed(self, inputs):
        batches = []
        for start in range(0, len(inputs), self.batch_size):
            batch = inputs[start:start + self.batch_size]
            batches.append(self._embed_batch(batch))
        if not batches:
            return np.empty((0, 0), dtype=np.float32)
        return np.vstack(batches)

    def _embed_document_corpus(self, texts, cache_path, digest, ids):
        """Build in resumable batches, checkpointing only complete response batches."""
        partial_path = cache_path.with_suffix(".partial.npz")
        vectors = None
        completed = 0
        if partial_path.exists():
            try:
                with np.load(partial_path, allow_pickle=False) as saved:
                    if str(saved["fingerprint"].item()) == digest and tuple(saved["document_ids"].astype(str)) == ids:
                        vectors = np.asarray(saved["vectors"], dtype=np.float32)
                        completed = int(saved["completed"].item())
                        if vectors.ndim != 2 or vectors.shape[0] != completed or completed > len(ids):
                            vectors, completed = None, 0
            except (OSError, ValueError, KeyError):
                vectors, completed = None, 0

        blocks = [vectors] if vectors is not None and completed else []
        for start in range(completed, len(texts), self.batch_size):
            batch = texts[start:start + self.batch_size]
            block = self._embed_batch(batch)
            if block.ndim != 2 or block.shape[0] != len(batch):
                raise ValueError(f"Embedding batch at offset {start} returned {block.shape[0]} of {len(batch)} vectors")
            blocks.append(block)
            completed += len(batch)
            try:
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                accumulated = np.vstack(blocks)
                temporary_path = partial_path.with_name(partial_path.name + ".tmp.npz")
                np.savez(temporary_path, fingerprint=np.asarray(digest), document_ids=np.asarray(ids, dtype=str),
                         completed=np.asarray(completed), vectors=accumulated)
                temporary_path.replace(partial_path)
            except OSError:
                pass

        result = np.vstack(blocks) if blocks else np.empty((0, 0), dtype=np.float32)
        if result.shape[0] != len(ids):
            raise ValueError(f"Embedding count mismatch: expected {len(ids)}, got {result.shape[0]}")
        self._save_cached_vectors(cache_path, digest, ids, result)
        try:
            partial_path.unlink(missing_ok=True)
        except OSError:
            pass
        return result

    def _embed_batch(self, batch):
        response = requests.post(
            self.embed_url,
            json={"model": self.model, "input": batch},
            timeout=self.timeout,
        )
        if response.status_code == 400 and len(batch) > 1:
            # A local Ollama build may impose a lower per-request token or item
            # limit than the configured batch. Split only the rejected batch.
            middle = len(batch) // 2
            return np.vstack((self._embed_batch(batch[:middle]), self._embed_batch(batch[middle:])))
        if not response.ok:
            detail = response.text[:300].replace("\n", " ")
            raise ValueError(f"Ollama embedding request returned HTTP {response.status_code}: {detail}")
        vectors = response.json().get("embeddings")
        if not vectors or len(vectors) != len(batch):
            raise ValueError("Ollama returned an invalid embedding response")
        return np.asarray(vectors, dtype=np.float32)

    def score_documents(self, query, documents):
        """Return real cosine similarities, or None when local embeddings fail."""
        self.error = None
        try:
            ids = tuple(documents["document_id"].astype(str))
            cached_vectors = None
            if self.document_vectors is None or self.document_ids != ids:
                texts = ["search_document: " + str(text) for text in documents["text"]]
                fingerprint = hashlib.sha256()
                fingerprint.update(self.model.encode("utf-8"))
                for doc_id, text in zip(ids, texts):
                    fingerprint.update(doc_id.encode("utf-8"))
                    fingerprint.update(b"\0")
                    fingerprint.update(text.encode("utf-8"))
                    fingerprint.update(b"\0")
                digest = fingerprint.hexdigest()
                cache_path = self.cache_dir / f"embeddings-{digest[:20]}.npz"
                cached_vectors = self._load_cached_vectors(cache_path, digest, ids)
                self.document_vectors = cached_vectors if cached_vectors is not None else self._embed_document_corpus(texts, cache_path, digest, ids)
                self.document_ids = ids
            if query not in self.query_vectors:
                self.query_vectors[query] = self._embed(["search_query: " + query])[0]
            query_vector = self.query_vectors[query]
            if self.document_vectors.shape[1] != query_vector.shape[0]:
                if cached_vectors is not None:
                    try:
                        cache_path.unlink(missing_ok=True)
                    except OSError:
                        pass
                    self.document_vectors = self._embed_document_corpus(texts, cache_path, digest, ids)
                if self.document_vectors.shape[1] != query_vector.shape[0]:
                    raise ValueError(
                        "Ollama query and document embeddings have different dimensions "
                        f"({query_vector.shape[0]} vs {self.document_vectors.shape[1]})"
                    )
            scores = cosine_similarity(query_vector.reshape(1, -1), self.document_vectors).ravel()
            return {doc_id: float(score) for doc_id, score in zip(ids, scores)}
        except (requests.RequestException, ValueError, KeyError) as error:
            self.error = safe_error_message(error)
            return None

    @staticmethod
    def _load_cached_vectors(cache_path, digest, document_ids):
        if not cache_path.exists():
            return None
        try:
            with np.load(cache_path, allow_pickle=False) as cached:
                if str(cached["fingerprint"].item()) != digest:
                    return None
                if tuple(cached["document_ids"].astype(str).tolist()) != document_ids:
                    return None
                vectors = np.asarray(cached["vectors"], dtype=np.float32)
                if (
                    vectors.ndim != 2
                    or vectors.shape[0] != len(document_ids)
                    or vectors.shape[1] == 0
                    or not np.isfinite(vectors).all()
                ):
                    return None
                return vectors
        except (OSError, ValueError, KeyError):
            return None

    def _save_cached_vectors(self, cache_path, digest, document_ids, vectors):
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            temporary_path = cache_path.with_name(cache_path.stem + ".tmp.npz")
            np.savez(
                temporary_path,
                fingerprint=np.asarray(digest),
                document_ids=np.asarray(document_ids, dtype=str),
                vectors=np.asarray(vectors, dtype=np.float32),
            )
            temporary_path.replace(cache_path)
        except OSError:
            # Cache persistence is an optimization; in-memory search still works.
            pass
