# src/ingestion/two_wiki_adapter.py
import os
import json
import random
from typing import Optional, Any, List, Tuple

import numpy as np
from openai import AsyncOpenAI


class TwoWikiMultihopAdapter:
    """Async adapter for the 2WikiMultihopQA dev set.

    Embeddings are produced via the same Ollama-hosted OpenAI-compatible
    endpoint used by the rest of the pipeline, so no torch/transformers
    dependency is required.
    """

    DOWNLOAD_URL = (
        "----------"
    )

    def __init__(
        self,
        embedding_model: str = "nomic-embed-text",
        embedding_endpoint_url: str = "http://localhost:11434/v1",
        embedding_api_key: str = "not-needed",
        dataset_path: Optional[str] = None,
        embedding_batch_size: int = 64,
        dedup_threshold: float = 0.99,
    ):
        """Initialize the adapter with embedding endpoint and dedup settings."""
        self.client = AsyncOpenAI(
            api_key=embedding_api_key, base_url=embedding_endpoint_url
        )
        self.embedding_model = embedding_model
        self.embedding_batch_size = embedding_batch_size
        self.dedup_threshold = dedup_threshold
        self.dataset_path = dataset_path or "./datasets/2wikimultihop_dev.json"

    # ---- Async batched embedding (Ollama /v1/embeddings) --------------
    async def _embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Embed a list of texts in a single API call, preserving input order."""
        if not texts:
            return []
        resp = await self.client.embeddings.create(
            model=self.embedding_model, input=texts
        )
        return [d.embedding for d in sorted(resp.data, key=lambda d: d.index)]

    async def _embed_all(self, texts: List[str]) -> List[np.ndarray]:
        """Embed all texts in batches of `embedding_batch_size`."""
        out: List[np.ndarray] = []
        for i in range(0, len(texts), self.embedding_batch_size):
            batch = texts[i : i + self.embedding_batch_size]
            for vec in await self._embed_batch(batch):
                out.append(np.asarray(vec, dtype=np.float32))
        return out

    # ---- Raw corpus loading -------------------------------------------
    async def _get_raw_corpus(self) -> List[dict[str, Any]]:
        """Load the raw 2WikiMultihopQA corpus from a local file."""
        if os.path.exists(self.dataset_path):
            with open(self.dataset_path, "r", encoding="utf-8") as f:
                return json.load(f)

        raise FileNotFoundError(
            f"2WikiMultihopQA dataset not found at '{self.dataset_path}'. "
            f"Please download the dataset from {self.DOWNLOAD_URL}."
        )

    # ---- Corpus extraction with batched, in-memory cosine dedup --------
    async def _build_corpus(self, raw_corpus: List[dict[str, Any]]) -> List[str]:
        """Build a deduplicated corpus from raw items via cosine-similarity.

        Removes paragraphs with the same title whose embedding similarity
        exceeds `dedup_threshold`.
        """
        flat: List[Tuple[str, str]] = []
        for item in raw_corpus:
            for paragraph in item.get("context", []):
                title = paragraph[0]
                sentences = " ".join(paragraph[1])
                flat.append((title, sentences))

        texts = [t for (_, t) in flat]
        embeddings = await self._embed_all(texts)

        encountered: dict[str, List[np.ndarray]] = {}
        corpus_list: List[str] = []
        for (title, text), emb in zip(flat, embeddings):
            emb_unit = emb / np.linalg.norm(emb)
            if title not in encountered:
                corpus_list.append(text)
                encountered[title] = [emb_unit]
                continue
            stored = np.stack(encountered[title])  # (k, dim)
            sims = stored @ emb_unit               # cosine similarities
            if sims.max() < self.dedup_threshold:
                corpus_list.append(text)
                encountered[title].append(emb_unit)
        return corpus_list

    # ---- Public entry point (async) -----------------------------------
    async def aload_corpus(
        self,
        limit: Optional[int] = None,
        seed: int = 42,
    ) -> Tuple[List[str], List[dict[str, Any]]]:
        """Load and return a (corpus, qa_pairs) tuple, optionally sampling `limit` items."""
        raw_corpus = await self._get_raw_corpus()
        if limit is not None and 0 < limit < len(raw_corpus):
            random.seed(seed)
            raw_corpus = random.sample(raw_corpus, limit)

        corpus_list = await self._build_corpus(raw_corpus)
        question_answer_pairs = [
            {
                "question": item["question"],
                "answer": item["answer"].lower(),
                "type": item["type"],
            }
            for item in raw_corpus
        ]
        return corpus_list, question_answer_pairs
