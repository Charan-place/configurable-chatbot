# © 2024 Charan-place. All Rights Reserved.
# Unauthorized copying, distribution, or modification is strictly prohibited.

"""
KnowledgeManager: RAG-based knowledge ingestion and retrieval module.

Supports ingesting plain text, PDFs, and URLs into a per-bot ChromaDB collection.
Embeddings are generated via sentence-transformers (all-MiniLM-L6-v2) by default,
or via OpenAI embeddings when OPENAI_API_KEY is set in the environment.
"""

from __future__ import annotations

import logging
import os
import uuid
from typing import Callable, List, Optional

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Embedding helpers
# ---------------------------------------------------------------------------

def _build_embedding_function() -> Callable[[List[str]], List[List[float]]]:
    """
    Return an embedding callable that maps a list of strings to a list of
    float vectors.  OpenAI embeddings are preferred when OPENAI_API_KEY is
    present; otherwise sentence-transformers is used.
    """
    openai_key = os.environ.get("OPENAI_API_KEY", "").strip()

    if openai_key:
        try:
            import openai  # type: ignore

            _client = openai.OpenAI(api_key=openai_key)
            _model = "text-embedding-ada-002"

            def _openai_embed(texts: List[str]) -> List[List[float]]:
                if not texts:
                    return []
                response = _client.embeddings.create(input=texts, model=_model)
                return [item.embedding for item in response.data]

            logger.info("KnowledgeManager: using OpenAI embeddings (%s).", _model)
            return _openai_embed

        except Exception as exc:  # pragma: no cover
            logger.warning(
                "KnowledgeManager: failed to initialise OpenAI embeddings (%s). "
                "Falling back to sentence-transformers.",
                exc,
            )

    # Fallback: sentence-transformers
    try:
        from sentence_transformers import SentenceTransformer  # type: ignore

        _st_model = SentenceTransformer("all-MiniLM-L6-v2")

        def _st_embed(texts: List[str]) -> List[List[float]]:
            if not texts:
                return []
            return _st_model.encode(texts, show_progress_bar=False).tolist()

        logger.info(
            "KnowledgeManager: using sentence-transformers (all-MiniLM-L6-v2)."
        )
        return _st_embed

    except Exception as exc:
        raise RuntimeError(
            "No embedding backend available. Install sentence-transformers or set "
            f"OPENAI_API_KEY. Original error: {exc}"
        ) from exc


# ---------------------------------------------------------------------------
# Text chunking
# ---------------------------------------------------------------------------

def _chunk_text(
    text: str, chunk_size: int = 500, overlap: int = 50
) -> List[str]:
    """
    Split *text* into overlapping chunks of at most *chunk_size* characters.

    The overlap ensures that context spanning chunk boundaries is preserved.
    Whitespace is normalised before chunking so that chunk boundaries do not
    fall in the middle of a multi-space / newline run.

    Args:
        text:       Input text to chunk.
        chunk_size: Maximum number of characters per chunk (default 500).
        overlap:    Number of characters to repeat at the start of each
                    subsequent chunk (default 50).

    Returns:
        List of non-empty string chunks.
    """
    if not text or not text.strip():
        return []

    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if overlap < 0:
        raise ValueError("overlap must be a non-negative integer.")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size.")

    # Normalise excessive whitespace while preserving paragraph structure.
    import re
    text = re.sub(r"[ \t]+", " ", text)  # collapse horizontal whitespace
    text = re.sub(r"\n{3,}", "\n\n", text)  # at most two consecutive newlines
    text = text.strip()

    chunks: List[str] = []
    start = 0
    length = len(text)

    while start < length:
        end = min(start + chunk_size, length)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == length:
            break
        start += chunk_size - overlap

    return chunks


# ---------------------------------------------------------------------------
# KnowledgeManager
# ---------------------------------------------------------------------------

class KnowledgeManager:
    """
    Manages a per-bot knowledge base backed by ChromaDB.

    Each bot gets its own persisted Chroma collection so that knowledge
    is completely isolated across bots.

    Args:
        bot_id: Unique identifier for the bot.  Used to name both the Chroma
                collection and the on-disk persistence directory.
    """

    _CHUNK_SIZE = 500
    _CHUNK_OVERLAP = 50

    def __init__(self, bot_id: str) -> None:
        if not bot_id or not isinstance(bot_id, str):
            raise ValueError("bot_id must be a non-empty string.")

        self.bot_id = bot_id
        self._collection_name = f"bot_{bot_id}"

        # Persist directory: data/chroma/<bot_id>/
        self._persist_dir = os.path.join("data", "chroma", bot_id)
        os.makedirs(self._persist_dir, exist_ok=True)

        # Build embedding function once — shared for all operations.
        self._embed_fn: Callable[[List[str]], List[List[float]]] = (
            _build_embedding_function()
        )

        # Initialise ChromaDB client and collection.
        try:
            import chromadb  # type: ignore
            from chromadb.config import Settings  # type: ignore

            self._client = chromadb.PersistentClient(
                path=self._persist_dir,
                settings=Settings(anonymized_telemetry=False),
            )
            self._collection = self._client.get_or_create_collection(
                name=self._collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            logger.info(
                "KnowledgeManager: collection '%s' ready (persist_dir=%s).",
                self._collection_name,
                self._persist_dir,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to initialise ChromaDB for bot '{bot_id}': {exc}"
            ) from exc

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def ingest_text(
        self, text: str, metadata: Optional[dict] = None
    ) -> int:
        """
        Chunk *text*, embed each chunk, and store in Chroma.

        Args:
            text:     Raw text to ingest.
            metadata: Optional dict attached to every stored chunk.  Must
                      contain only str, int, float, or bool values per the
                      Chroma spec.

        Returns:
            Number of chunks successfully added.
        """
        if not text or not text.strip():
            logger.warning("ingest_text: received empty text; skipping.")
            return 0

        chunks = _chunk_text(text, self._CHUNK_SIZE, self._CHUNK_OVERLAP)
        if not chunks:
            return 0

        base_meta = metadata or {}
        # Chroma requires metadata values to be scalar types.
        safe_meta = {
            k: v
            for k, v in base_meta.items()
            if isinstance(v, (str, int, float, bool))
        }

        try:
            embeddings = self._embed_fn(chunks)
        except Exception as exc:
            logger.error("ingest_text: embedding failed — %s", exc)
            raise

        ids = [str(uuid.uuid4()) for _ in chunks]
        metas = [dict(safe_meta, chunk_index=i) for i in range(len(chunks))]

        try:
            self._collection.add(
                ids=ids,
                embeddings=embeddings,
                documents=chunks,
                metadatas=metas,
            )
        except Exception as exc:
            logger.error("ingest_text: ChromaDB add failed — %s", exc)
            raise

        logger.info(
            "ingest_text: added %d chunk(s) to collection '%s'.",
            len(chunks),
            self._collection_name,
        )
        return len(chunks)

    def ingest_pdf(self, pdf_path: str) -> int:
        """
        Extract text from a PDF file and ingest it.

        Args:
            pdf_path: Absolute or relative path to the PDF file.

        Returns:
            Number of chunks added.

        Raises:
            FileNotFoundError: If *pdf_path* does not exist.
        """
        if not os.path.isfile(pdf_path):
            raise FileNotFoundError(
                f"ingest_pdf: PDF not found at '{pdf_path}'."
            )

        try:
            from pypdf import PdfReader  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "pypdf is required for PDF ingestion. "
                "Install it with: pip install pypdf"
            ) from exc

        try:
            reader = PdfReader(pdf_path)
            pages_text: List[str] = []
            for page in reader.pages:
                page_text = page.extract_text() or ""
                if page_text.strip():
                    pages_text.append(page_text)
            full_text = "\n\n".join(pages_text)
        except Exception as exc:
            logger.error("ingest_pdf: failed to read '%s' — %s", pdf_path, exc)
            raise RuntimeError(
                f"ingest_pdf: could not parse PDF '{pdf_path}': {exc}"
            ) from exc

        if not full_text.strip():
            logger.warning(
                "ingest_pdf: no extractable text found in '%s'.", pdf_path
            )
            return 0

        chunks_added = self.ingest_text(
            full_text, metadata={"source": pdf_path, "source_type": "pdf"}
        )
        logger.info(
            "ingest_pdf: '%s' → %d chunk(s).", pdf_path, chunks_added
        )
        return chunks_added

    def ingest_url(self, url: str) -> int:
        """
        Fetch a URL, extract visible text, and ingest it.

        Args:
            url: HTTP/HTTPS URL to fetch.

        Returns:
            Number of chunks added.
        """
        try:
            import requests  # type: ignore
            from bs4 import BeautifulSoup  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "requests and beautifulsoup4 are required for URL ingestion. "
                "Install them with: pip install requests beautifulsoup4"
            ) from exc

        try:
            response = requests.get(
                url,
                timeout=15,
                headers={"User-Agent": "custom-bot-knowledge-ingester/1.0"},
            )
            response.raise_for_status()
        except requests.exceptions.ConnectionError as exc:
            logger.error("ingest_url: cannot reach '%s' — %s", url, exc)
            raise RuntimeError(
                f"ingest_url: URL '{url}' is unreachable: {exc}"
            ) from exc
        except requests.exceptions.Timeout as exc:
            logger.error("ingest_url: request timed out for '%s' — %s", url, exc)
            raise RuntimeError(
                f"ingest_url: request to '{url}' timed out."
            ) from exc
        except requests.exceptions.HTTPError as exc:
            logger.error(
                "ingest_url: HTTP error for '%s' — %s", url, exc
            )
            raise RuntimeError(
                f"ingest_url: HTTP error fetching '{url}': {exc}"
            ) from exc
        except Exception as exc:
            logger.error("ingest_url: unexpected error for '%s' — %s", url, exc)
            raise RuntimeError(
                f"ingest_url: failed to fetch '{url}': {exc}"
            ) from exc

        soup = BeautifulSoup(response.text, "html.parser")

        # Remove non-content tags.
        for tag in soup(["script", "style", "noscript", "nav", "footer", "header"]):
            tag.decompose()

        visible_text = soup.get_text(separator=" ", strip=True)

        if not visible_text.strip():
            logger.warning(
                "ingest_url: no visible text extracted from '%s'.", url
            )
            return 0

        chunks_added = self.ingest_text(
            visible_text, metadata={"source": url, "source_type": "url"}
        )
        logger.info(
            "ingest_url: '%s' → %d chunk(s).", url, chunks_added
        )
        return chunks_added

    def retrieve(self, query: str, top_k: int = 5) -> List[str]:
        """
        Retrieve the most relevant text chunks for *query*.

        Args:
            query: Natural-language query string.
            top_k: Maximum number of results to return (default 5).

        Returns:
            List of text chunk strings ordered by relevance (most relevant
            first).  Returns an empty list when the collection is empty or
            no results are found.
        """
        if not query or not query.strip():
            logger.warning("retrieve: empty query received; returning [].")
            return []

        total = self._collection.count()
        if total == 0:
            logger.info(
                "retrieve: collection '%s' is empty.", self._collection_name
            )
            return []

        # Clamp top_k to the actual number of stored documents.
        effective_k = min(top_k, total)

        try:
            query_embedding = self._embed_fn([query.strip()])
        except Exception as exc:
            logger.error("retrieve: embedding query failed — %s", exc)
            raise

        try:
            results = self._collection.query(
                query_embeddings=query_embedding,
                n_results=effective_k,
                include=["documents"],
            )
        except Exception as exc:
            logger.error("retrieve: ChromaDB query failed — %s", exc)
            raise

        documents: List[str] = []
        if results and results.get("documents"):
            # results["documents"] is a list-of-lists (one per query embedding).
            for doc in results["documents"][0]:
                if doc:
                    documents.append(doc)

        return documents

    def get_stats(self) -> dict:
        """
        Return metadata about this bot's knowledge collection.

        Returns:
            Dict with keys: collection_name, total_chunks, bot_id.
        """
        try:
            total = self._collection.count()
        except Exception as exc:
            logger.error("get_stats: could not count documents — %s", exc)
            total = -1

        return {
            "collection_name": self._collection_name,
            "total_chunks": total,
            "bot_id": self.bot_id,
        }
