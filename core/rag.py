import re
from pathlib import Path
from typing import Any

try:
    import streamlit as st
except ImportError:
    class _StreamlitCache:
        @staticmethod
        def cache_resource(function):
            return function

    st = _StreamlitCache()


PROJECT_ROOT = Path(__file__).resolve().parents[1]
KB_DIR = PROJECT_ROOT / "data" / "kb"
CHROMA_DIR = PROJECT_ROOT / "data" / "chroma"
COLLECTION_NAME = "kld_kb"
MODE = "?"
_VECTOR_FAILED = False


def _read_chunks() -> list[dict[str, str]]:
    chunks: list[dict[str, str]] = []
    for path in sorted(KB_DIR.glob("*.md")):
        if path.name.startswith("_"):
            continue
        content = path.read_text(encoding="utf-8")
        source_match = re.search(r"(?m)^source_id:\s*(\S+)\s*$", content)
        source_id = source_match.group(1) if source_match else path.stem
        document_title_match = re.search(r"(?m)^#\s+(.+?)\s*$", content)
        document_title = document_title_match.group(1) if document_title_match else source_id
        sections = list(re.finditer(r"(?m)^##\s+(.+?)\s*$", content))
        for index, match in enumerate(sections):
            end = sections[index + 1].start() if index + 1 < len(sections) else len(content)
            heading = match.group(1).strip()
            body = content[match.end():end].strip()
            if body:
                chunks.append({
                    "id": f"{source_id}:{index}",
                    "source_id": source_id,
                    "title": document_title,
                    "text": f"## {heading}\n\n{body}",
                })
    return chunks


@st.cache_resource
def _get_corpus() -> list[dict[str, str]]:
    return _read_chunks()


@st.cache_resource
def _get_vector_index(force_rebuild: bool = False) -> tuple[Any, Any]:
    import chromadb
    from core.embeddings import EmbeddingClient

    embedder = EmbeddingClient()
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    if force_rebuild:
        try:
            client.delete_collection(COLLECTION_NAME)
        except Exception:
            pass
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    chunks = _get_corpus()
    if collection.count() == 0 and chunks:
        collection.add(
            ids=[chunk["id"] for chunk in chunks],
            documents=[chunk["text"] for chunk in chunks],
            metadatas=[{"source_id": chunk["source_id"], "title": chunk["title"]}
                       for chunk in chunks],
            embeddings=embedder.embed_documents([chunk["text"] for chunk in chunks]),
        )
    return collection, embedder


@st.cache_resource
def _get_bm25_index() -> tuple[Any, list[dict[str, str]]]:
    from rank_bm25 import BM25Okapi

    chunks = _get_corpus()
    tokens = [_tokenize(chunk["text"]) for chunk in chunks]
    return BM25Okapi(tokens), chunks


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[\w-]+", text.casefold(), flags=re.UNICODE)


def _clear_cached_resources() -> None:
    for cached_function in (_get_corpus, _get_vector_index, _get_bm25_index):
        clear = getattr(cached_function, "clear", None)
        if clear is not None:
            clear()


def rebuild_index() -> int:
    _clear_cached_resources()
    chunks = _read_chunks()
    if not chunks:
        return 0
    try:
        _get_vector_index(force_rebuild=True)
    except Exception:
        _get_bm25_index()
    return len(chunks)


def search(q: str, k: int = 3) -> list[dict[str, Any]]:
    if k <= 0 or not q.strip():
        return []
    try:
        global MODE
        collection, embedder = _get_vector_index()
        result = collection.query(
            query_embeddings=[embedder.embed_query(q)],
            n_results=min(k, collection.count()),
            include=["documents", "metadatas", "distances"],
        )
        MODE = "Chroma + e5"
        documents = result.get("documents", [[]])[0]
        metadatas = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0]
        return [
            {
                "source_id": metadata["source_id"],
                "title": metadata["title"],
                "text": text,
                "score": 1.0 - float(distance),
            }
            for text, metadata, distance in zip(documents, metadatas, distances)
        ]
    except Exception:
        MODE = "BM25"
        try:
            index, chunks = _get_bm25_index()
        except Exception:
            return []
        scores = index.get_scores(_tokenize(q))
        ranked = sorted(enumerate(scores), key=lambda item: item[1], reverse=True)
        return [
            {
                "source_id": chunks[index]["source_id"],
                "title": chunks[index]["title"],
                "text": chunks[index]["text"],
                "score": float(score),
            }
            for index, score in ranked[:k]
            if score > 0
        ]