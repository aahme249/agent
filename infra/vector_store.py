from typing import Any


class VectorStore:
    def __init__(self, collection_name: str = "shared") -> None:
        self._collection_name = collection_name
        self._client: Any = None
        self._collection: Any = None
        try:
            import chromadb

            self._client = chromadb.Client()
            self._collection = self._client.get_or_create_collection(collection_name)
        except ImportError:
            pass  # graceful no-op when chromadb is absent

    def upsert(self, doc_id: str, text: str, metadata: dict | None = None) -> None:
        if self._collection is None:
            return
        self._collection.upsert(
            ids=[doc_id],
            documents=[text],
            metadatas=[metadata or {}],
        )

    def retrieve(self, query: str, n_results: int = 5) -> list[str]:
        if self._collection is None:
            return []
        results = self._collection.query(query_texts=[query], n_results=n_results)
        docs = results.get("documents", [[]])
        return docs[0] if docs else []

    def delete(self, doc_id: str) -> None:
        if self._collection is None:
            return
        self._collection.delete(ids=[doc_id])
