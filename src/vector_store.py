"""向量检索层：`BAAI/bge-small-zh-v1.5` + ChromaDB 本地持久化。

设计约束
--------
* `chromadb` 与 `sentence-transformers` 均为**惰性导入**：未安装或模型未下载时，
  `available` 为 False，检索自动降级为纯 BM25，绝不让对话链路崩掉。
* `embedder` / `client` 可注入，便于离线单元测试与未来换模型。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from .config import Settings, get_settings


class VectorStore:
    """章节级向量库封装（collection 内一条 = 一个章节）。"""

    def __init__(
        self,
        persist_dir: str | Path | None = None,
        model_name: str | None = None,
        collection: str = "chapters",
        *,
        embedder: Any | None = None,
        client: Any | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.persist_dir = Path(persist_dir or self.settings.chroma_dir)
        self.model_name = model_name or self.settings.embedding_model
        self.collection_name = collection
        self._embedder = embedder
        self._client = client
        self._collection: Any | None = None
        self._ready = False
        self._failed = False
        self.error: str | None = None

    # ------------------------------------------------------------ 状态

    @property
    def available(self) -> bool:
        """依赖与模型是否就绪（首次访问会尝试初始化）。"""
        return self._ensure()

    @property
    def is_ready(self) -> bool:
        return self._ready

    def _ensure(self) -> bool:
        if self._ready:
            return True
        if self._failed:
            return False
        try:
            import chromadb  # 惰性导入
        except Exception as exc:  # pragma: no cover - 依赖缺失路径
            self.error = f"chromadb 不可用：{exc}"
            self._failed = True
            return False

        try:
            if self._client is None:
                self.persist_dir.mkdir(parents=True, exist_ok=True)
                self._client = chromadb.PersistentClient(path=str(self.persist_dir))
            if self._collection is None:
                self._collection = self._client.get_or_create_collection(
                    name=self.collection_name,
                    metadata={"hnsw:space": "cosine"},
                )
            if self._embedder is None:
                from sentence_transformers import SentenceTransformer  # 惰性导入

                self._embedder = SentenceTransformer(self.model_name, device="cpu")
            self._ready = True
            return True
        except Exception as exc:  # pragma: no cover - 权重下载失败等
            self.error = f"向量库初始化失败（{self.model_name}）：{exc}"
            self._failed = True
            return False

    def reload(self) -> bool:
        """清空失败标记后重试初始化（例如刚下载完模型）。"""
        self._failed = False
        self.error = None
        return self._ensure()

    # ------------------------------------------------------------ 内部

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        if not self._ensure():
            raise RuntimeError(self.error or "向量库不可用")
        embedder = self._embedder
        if callable(embedder) and not hasattr(embedder, "encode"):
            raw = embedder(list(texts))
        else:
            raw = embedder.encode(list(texts), normalize_embeddings=True)
        return [[float(value) for value in vector] for vector in raw]

    # ------------------------------------------------------------ 写入

    def upsert_chapters(
        self,
        items: Iterable[tuple[int, str]],
        metadatas: Iterable[dict[str, Any]] | None = None,
    ) -> int:
        """写入/更新章节向量。`items` 为 `(chapter_id, 文本)` 序列。"""
        pairs = [(int(cid), text or "") for cid, text in items]
        if not pairs:
            return 0
        if not self._ensure():
            return 0
        ids = [str(cid) for cid, _ in pairs]
        documents = [text for _, text in pairs]
        embeddings = self.embed(documents)
        kwargs: dict[str, Any] = {"ids": ids, "embeddings": embeddings, "documents": documents}
        if metadatas is not None:
            kwargs["metadatas"] = list(metadatas)
        self._collection.upsert(**kwargs)
        return len(ids)

    def delete(self, chapter_ids: Iterable[int]) -> None:
        if not self._ensure():
            return
        ids = [str(int(cid)) for cid in chapter_ids]
        if ids:
            self._collection.delete(ids=ids)

    def reset_collection(self) -> None:
        """清空当前 collection（重建索引时使用）。"""
        if not self._ensure():
            return
        self._client.delete_collection(self.collection_name)  # pragma: no cover
        self._collection = self._client.get_or_create_collection(  # pragma: no cover
            name=self.collection_name, metadata={"hnsw:space": "cosine"}
        )

    # ------------------------------------------------------------ 检索

    def search(self, query: str, top_k: int = 10) -> list[tuple[int, float]]:
        """返回 `[(chapter_id, similarity)]`，相似度越大越相关；不可用时返回空列表。"""
        if not query.strip() or top_k <= 0:
            return []
        if not self._ensure():
            return []
        try:
            result = self._collection.query(
                query_embeddings=self.embed([query]), n_results=int(top_k)
            )
        except Exception as exc:  # pragma: no cover - 空库查询等
            self.error = f"向量检索失败：{exc}"
            return []

        ids = (result.get("ids") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]
        hits: list[tuple[int, float]] = []
        for index, raw_id in enumerate(ids):
            distance = float(distances[index]) if index < len(distances) else 1.0
            # cosine 距离 ∈ [0,2]，转成相似度
            similarity = max(0.0, 1.0 - distance)
            hits.append((int(raw_id), similarity))
        hits.sort(key=lambda item: item[1], reverse=True)
        return hits

    def count(self) -> int:
        if not self._ensure():
            return 0
        try:
            return int(self._collection.count())
        except Exception:  # pragma: no cover
            return 0


def build_vector_store(settings: Settings | None = None) -> VectorStore:
    """按配置构建默认向量库。"""
    resolved = settings or get_settings()
    resolved.ensure_data_dirs()
    return VectorStore(settings=resolved)