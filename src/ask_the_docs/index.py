"""Chunking and the per-embeddings-backend Chroma vector index."""

import hashlib
import logging
import os
import tempfile
import threading
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import neo4j
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

from ask_the_docs.community import run_community_detection, summarize_communities
from ask_the_docs.config import Settings
from ask_the_docs.embeddings import get_embeddings
from ask_the_docs.entity_resolution import resolve_entities
from ask_the_docs.graph_client import get_graph_client
from ask_the_docs.graph_extract import Triplet, extract_triplets
from ask_the_docs.graph_store import (
    clear_graph,
    get_entity_names,
    graph_supports_incremental,
    write_graph,
)
from ask_the_docs.graph_store import remove_sources as graph_remove_sources
from ask_the_docs.llm import OllamaUnavailableError

logger = logging.getLogger(__name__)

CHUNK_SIZE = 512
CHUNK_OVERLAP = 50
MARKDOWN_HEADERS_TO_SPLIT_ON = [("#", "Header 1"), ("##", "Header 2"), ("###", "Header 3")]
# Chroma.from_documents used to batch writes internally (create_batches);
# load_index(settings).add_documents() doesn't, so build_index batches it
# here instead -- keeps each Ollama embed request and each Chroma upsert
# bounded regardless of corpus size.
INDEX_WRITE_BATCH_SIZE = 64


class IndexWriteError(RuntimeError):
    pass


def _generation_path(settings: Settings) -> Path:
    return settings.index_dir / ".generation"


def get_index_generation(settings: Settings) -> int:
    """Monotonic counter bumped after any mutation of the store (insert,
    replace, pure delete, or a failed run that already changed it), not on an
    unchanged re-ingest -- unlike chunk count, it changes even when a
    replace produces the same number of chunks, so cache keys built from
    it (answer.py, bm25_index.py) can't be fooled by a same-length edit.
    Reads a local file, not Chroma, so computing a cache key never needs
    the index to be reachable."""
    path = _generation_path(settings)
    try:
        return int(path.read_text())
    except (FileNotFoundError, ValueError):
        return 0


def _bump_index_generation(settings: Settings) -> None:
    path = _generation_path(settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    # shortcut: a bump lost across two concurrent writers is not prevented, upgrade to a lock or Valkey INCR if needed.
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as tmp:
        tmp.write(str(get_index_generation(settings) + 1))
    os.replace(tmp.name, path)


def _hash_sources(docs: list[Document], embedding_model: str) -> dict[str, str]:
    """SHA-256 per source_doc_id over its length-prefixed page contents and
    content_format plus everything else that shapes the stored chunks
    (chunk size/overlap, embedding model), computed before chunking -- lets a
    re-ingest detect an unchanged source without comparing chunk-by-chunk."""
    hashers = {}
    for doc in docs:
        doc_id = doc.metadata["source_doc_id"]
        if doc_id not in hashers:
            hashers[doc_id] = hashlib.sha256(f"{CHUNK_SIZE}:{CHUNK_OVERLAP}:{embedding_model}\0".encode())
        content = doc.page_content.encode()
        fmt = doc.metadata.get("content_format", "")
        hashers[doc_id].update(f"{fmt}:{len(content)}:".encode() + content)
    return {doc_id: h.hexdigest() for doc_id, h in hashers.items()}


def _markdown_heading_prefix(section_metadata: dict) -> str:
    titles = [section_metadata[key] for _, key in MARKDOWN_HEADERS_TO_SPLIT_ON if key in section_metadata]
    return " > ".join(titles)


def _split_markdown_document(doc: Document) -> list[Document]:
    """Splits on header boundaries first so every resulting chunk carries its
    section heading -- plain char-splitting only keeps the heading text in
    whichever single chunk it happens to land in, losing it for every other
    chunk in that section."""
    sections = MarkdownHeaderTextSplitter(MARKDOWN_HEADERS_TO_SPLIT_ON, strip_headers=True).split_text(
        doc.page_content
    )

    chunks = []
    for section in sections:
        heading = _markdown_heading_prefix(section.metadata)
        prefix = f"{heading}\n" if heading else ""
        body_splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE - len(prefix), chunk_overlap=CHUNK_OVERLAP
        )
        for body_chunk in body_splitter.split_text(section.page_content):
            chunks.append(Document(page_content=prefix + body_chunk, metadata={**doc.metadata, **section.metadata}))
    return chunks


def chunk_documents(docs: list[Document], embedding_model: str) -> list[Document]:
    """Splits docs into chunks and tags each with chunk_index/total_chunks
    (per source_doc_id), embedding_model, ingested_at, and content_hash.
    Documents tagged content_format="markdown" (.md sources, and PDFs
    converted to markdown upstream) are split header-first (see
    _split_markdown_document); every other source type keeps today's plain
    char-based splitting. Identical chunks within one source are kept once."""
    source_hashes = _hash_sources(docs, embedding_model)
    generic_splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks: list[Document] = []
    for doc in docs:
        if doc.metadata.get("content_format") == "markdown":
            chunks.extend(_split_markdown_document(doc))
        else:
            chunks.extend(generic_splitter.split_documents([doc]))

    unique: dict[tuple[str, str], Document] = {}
    for chunk in chunks:
        unique.setdefault((chunk.metadata["source_doc_id"], chunk.page_content), chunk)
    chunks = list(unique.values())

    totals: dict[str, int] = {}
    for chunk in chunks:
        doc_id = chunk.metadata["source_doc_id"]
        totals[doc_id] = totals.get(doc_id, 0) + 1

    ingested_at = datetime.now(UTC).isoformat()
    running_index: dict[str, int] = {}
    for chunk in chunks:
        doc_id = chunk.metadata["source_doc_id"]
        chunk.metadata["chunk_index"] = running_index.get(doc_id, 0)
        chunk.metadata["total_chunks"] = totals[doc_id]
        chunk.metadata["embedding_model"] = embedding_model
        chunk.metadata["ingested_at"] = ingested_at
        chunk.metadata["content_hash"] = source_hashes[doc_id]
        running_index[doc_id] = chunk.metadata["chunk_index"] + 1

    return chunks


def get_collection_name(settings: Settings) -> str:
    """Keeps each embeddings backend's vectors in their own collection so
    switching backends never mixes incompatible vectors."""
    return f"chunks_{settings.embeddings_backend}"


def _embedding_model_name(settings: Settings) -> str:
    if settings.embeddings_backend == "ollama":
        return settings.ollama_embedding_model
    return settings.huggingface_embedding_model


def _extract_chunks(chunks: list[Document], settings: Settings) -> tuple[list[Triplet], list[str], str | None]:
    """Per-chunk triplet extraction; returns (triplets, their chunk refs, first failure's class name)."""
    triplets = []
    chunk_refs = []
    failure = None
    for chunk in chunks:
        chunk_ref = f"{chunk.metadata['source_doc_id']}:{chunk.metadata['chunk_index']}"
        try:
            chunk_triplets = extract_triplets(chunk.page_content, settings)
        except Exception as exc:
            # Isolated per chunk: one transient LLM failure must not abort
            # graph building for every other chunk in the ingest.
            logger.warning("Graph triplet extraction failed for chunk %s: %s", chunk_ref, exc)
            failure = failure or type(exc).__name__
            continue
        for triplet in chunk_triplets:
            triplets.append(triplet)
            chunk_refs.append(chunk_ref)
    return triplets, chunk_refs, failure


def _build_graph_incremental(new_chunks: list[Document], changed_sources: set[str], settings: Settings) -> str | None:
    """Returns the build status, or None when the caller must fall back to a full rebuild."""
    try:
        driver = get_graph_client(settings)
        if not graph_supports_incremental(driver):
            return None
        if not new_chunks and not changed_sources:
            return "ok"
        triplets, chunk_refs, failure = _extract_chunks(new_chunks, settings)
        if not triplets and failure:
            return f"failed: {failure}"
        resolved_triplets = resolve_entities(triplets, settings, existing_names=get_entity_names(driver)) if triplets else []
        if not resolved_triplets and not changed_sources:
            return "skipped"
        graph_remove_sources(driver, changed_sources)
        write_failure = resolved_triplets and write_graph(driver, list(zip(resolved_triplets, chunk_refs, strict=True)))
        if write_failure:
            return None
        failure = run_community_detection(driver) or failure
        failure = summarize_communities(driver, settings) or failure
        return f"failed: {failure}" if failure else "ok"
    except Exception:
        # A half-applied incremental update is repaired by the full rebuild, which re-extracts from the cache.
        logger.warning("Incremental graph update failed; falling back to a full rebuild.", exc_info=True)
        return None


def build_graph(
    chunks: list[Document],
    settings: Settings,
    changed_sources: set[str] | None = None,
    all_chunks: Callable[[], list[Document]] | None = None,
) -> str:
    """Builds the knowledge graph; returns "ok", "skipped" (disabled or nothing extracted) or "failed: <exception class>".
    With changed_sources, chunks are only the new ones and a non-empty graph is updated in place; otherwise (or on
    fallback via all_chunks()) the graph is rebuilt from scratch from chunks."""
    if not settings.graph_enabled:
        return "skipped"

    if changed_sources is not None:
        status = _build_graph_incremental(chunks, changed_sources, settings)
        if status is not None:
            return status
        if all_chunks is not None:
            chunks = all_chunks()

    failure = None
    try:
        triplets, chunk_refs, failure = _extract_chunks(chunks, settings)

        if not triplets:
            return f"failed: {failure}" if failure else "skipped"

        # Resolved once over the whole corpus's triplets, not per chunk -- entity
        # clustering needs every entity name in play to merge well.
        resolved_triplets = resolve_entities(triplets, settings)

        driver = None
        try:
            driver = get_graph_client(settings)
            clear_graph(driver)
            failure = write_graph(driver, list(zip(resolved_triplets, chunk_refs, strict=True))) or failure
        except (neo4j.exceptions.ServiceUnavailable, neo4j.exceptions.Neo4jError) as exc:
            logger.warning("Graph write failed; continuing without updating the graph.", exc_info=True)
            failure = failure or type(exc).__name__

        # Skip if get_graph_client itself failed above -- no driver to run
        # community detection/summarization with.
        if driver is not None:
            failure = run_community_detection(driver) or failure
            failure = summarize_communities(driver, settings) or failure
    except Exception as exc:
        # Graph building is an optional enhancement, same reasoning as
        # retrieve.py's query-rewrite step -- it must never crash ingestion.
        logger.warning("Graph build failed; continuing without updating the graph.", exc_info=True)
        failure = failure or type(exc).__name__
    return f"failed: {failure}" if failure else "ok"


def _group_by_source(chunks: list[Document]) -> dict[str, list[Document]]:
    grouped: dict[str, list[Document]] = {}
    for chunk in chunks:
        grouped.setdefault(chunk.metadata["source_doc_id"], []).append(chunk)
    return grouped


def _chunk_id(chunk: Document) -> str:
    # From the text, not the position, so an unchanged chunk keeps its id when others move around it.
    digest = hashlib.sha256(f"{chunk.metadata['embedding_model']}\0{chunk.page_content}".encode()).hexdigest()
    return f"{chunk.metadata['source_doc_id']}:{digest[:16]}"


def build_index(docs: list[Document], settings: Settings, full_graph_rebuild: bool = False) -> str | None:
    """Idempotent: a source whose existing chunks already match its fresh
    content hash and count is skipped entirely (no re-embed, no re-insert);
    any other source (new, changed, or a stale partial-write leftover) embeds
    only chunks not already stored, updates the kept ones' metadata and deletes the rest. Returns the graph build status
    (see build_graph), or None when graph_enabled is off. The graph is updated
    incrementally for the replaced/deleted sources unless full_graph_rebuild."""
    chunks = chunk_documents(docs, embedding_model=_embedding_model_name(settings))
    index = load_index(settings)
    chunks_by_source = _group_by_source(chunks)
    # Iterate every source_doc_id that was *attempted*, not just the ones
    # that produced a chunk: a source whose content now chunks to zero
    # (e.g. no extractable text) still needs its stale existing chunks
    # deleted, which a chunks-only loop would silently skip.
    attempted_source_ids = {doc.metadata["source_doc_id"] for doc in docs}

    pending: list[tuple[str, list[Document], set[str]]] = []
    mutated = False
    try:
        for source_doc_id in attempted_source_ids:
            source_chunks = chunks_by_source.get(source_doc_id, [])
            existing = index.get(where={"source_doc_id": source_doc_id}, include=["metadatas"])
            if existing["ids"]:
                # .get(), not [...]: a chunk indexed before content-hash dedup
                # existed has no "content_hash" key at all, not a mismatched
                # one -- None here correctly reads as "changed" and triggers
                # a replace, same as any other mismatch.
                existing_hashes = {m.get("content_hash") for m in existing["metadatas"]}
                if (
                    source_chunks
                    and existing_hashes == {source_chunks[0].metadata["content_hash"]}
                    and len(existing["ids"]) == len(source_chunks)
                ):
                    continue
            pending.append((source_doc_id, source_chunks, set(existing["ids"])))

        # Insert, update, then delete per source with deterministic ids: a failed insert
        # leaves the old chunks intact, and a redelivered or concurrent run
        # upserts the same ids instead of duplicating.
        # shortcut: a concurrent run on one source can delete a chunk this run kept; the next ingest repairs it.
        for _, source_chunks, existing_ids in pending:
            new = [c for c in source_chunks if _chunk_id(c) not in existing_ids]
            kept = [c for c in source_chunks if _chunk_id(c) in existing_ids]
            for i in range(0, len(new), INDEX_WRITE_BATCH_SIZE):
                batch = new[i : i + INDEX_WRITE_BATCH_SIZE]
                mutated = True
                index.add_documents(batch, ids=[_chunk_id(c) for c in batch])
            for i in range(0, len(kept), INDEX_WRITE_BATCH_SIZE):
                batch = kept[i : i + INDEX_WRITE_BATCH_SIZE]
                mutated = True
                # Metadata only: passing documents here would recompute their embeddings.
                index._collection.update(ids=[_chunk_id(c) for c in batch], metadatas=[c.metadata for c in batch])
            stale_ids = list(existing_ids - {_chunk_id(c) for c in source_chunks})
            if stale_ids:
                mutated = True
                index.delete(ids=stale_ids)
    except OllamaUnavailableError:
        raise
    except Exception as exc:
        raise IndexWriteError("Failed to update the index") from exc
    finally:
        # Bumped even on failure: a partial insert or delete already changed the store.
        if mutated:
            _bump_index_generation(settings)
    if not settings.graph_enabled:
        return None
    if full_graph_rebuild:
        return build_graph(get_all_chunks(settings), settings)
    changed_sources = {source_doc_id for source_doc_id, _, _ in pending}
    new_chunks = [c for _, source_chunks, _ in pending for c in source_chunks]
    return build_graph(new_chunks, settings, changed_sources, lambda: get_all_chunks(settings))


def remove_sources(source_doc_ids: set[str], settings: Settings) -> None:
    """Deletes these sources' chunks (and graph facts when enabled); absent ids are a no-op."""
    mutated = False
    try:
        index = load_index(settings)
        for source_doc_id in source_doc_ids:
            ids = index.get(where={"source_doc_id": source_doc_id}, include=[])["ids"]
            if ids:
                mutated = True
                index.delete(ids=ids)
    except Exception as exc:
        raise IndexWriteError("Failed to update the index") from exc
    finally:
        if mutated:
            _bump_index_generation(settings)
    if mutated and settings.graph_enabled:
        try:
            graph_remove_sources(get_graph_client(settings), set(source_doc_ids))
        except Exception:
            logger.warning("Graph removal failed; the graph keeps facts of the removed sources.", exc_info=True)


def prune_missing_docs_sources(settings: Settings) -> set[str]:
    """Removes indexed sources whose file lived under docs_dir and is gone; URLs and other non-path sources are never touched."""
    docs_dir = settings.docs_dir.resolve()
    try:
        metadatas = load_index(settings).get(include=["metadatas"])["metadatas"]
    except Exception as exc:
        raise IndexWriteError("Failed to read the index") from exc
    vanished = set()
    for metadata in metadatas:
        path = Path(metadata["source"])
        if path.is_absolute() and path.is_relative_to(docs_dir) and not path.exists():
            vanished.add(metadata["source_doc_id"])
    if vanished:
        remove_sources(vanished, settings)
    return vanished


_index_cache: dict[tuple[str, int, str], Chroma] = {}
# 1, not 2: the generation only ever increases and is re-read fresh on
# every call, so a previous generation's entry is never looked up again
# the instant a new one lands -- keeping it resident doubles memory for
# nothing.
_INDEX_CACHE_MAXSIZE = 1
# Serializes the miss path only (a cache hit is a plain dict read, done
# before acquiring this). Without it, every request in flight right after
# a generation bump misses in parallel and independently constructs a
# Chroma client for the same identifier at once -- besides the redundant
# work, chromadb's own SharedSystemClient registry isn't safe against
# unsynchronized concurrent construction for the same identifier
# (observed directly: a bare KeyError inside chromadb internals).
_index_cache_lock = threading.Lock()


def load_index(settings: Settings) -> Chroma:
    """Resident per (collection_name, generation, index_dir) within this
    process -- avoids reopening the persisted on-disk index on every call.
    index_dir is part of the key, not just collection_name+generation,
    because collection_name depends only on the embeddings backend: two
    different index directories with the same backend and the same
    generation number would otherwise collide."""
    key = (get_collection_name(settings), get_index_generation(settings), str(settings.index_dir))
    if key in _index_cache:
        return _index_cache[key]
    with _index_cache_lock:
        if key not in _index_cache:
            if len(_index_cache) >= _INDEX_CACHE_MAXSIZE:
                _index_cache.pop(next(iter(_index_cache)))
            _index_cache[key] = Chroma(
                collection_name=key[0],
                embedding_function=get_embeddings(settings),
                persist_directory=str(settings.index_dir),
            )
        return _index_cache[key]


def get_all_chunks(settings: Settings) -> list[Document]:
    """Full chunk fetch -- used to (re)build the BM25 index, not on every
    query. See get_chunk_count for the cheap per-query staleness check."""
    result = load_index(settings).get(include=["metadatas", "documents"])
    return [
        Document(page_content=content, metadata=metadata)
        for content, metadata in zip(result["documents"], result["metadatas"])
    ]


def list_sources(settings: Settings) -> list[str]:
    result = load_index(settings).get(include=["metadatas"])
    return sorted({metadata["source"] for metadata in result["metadatas"]})


def get_chunks_by_refs(settings: Settings, refs: list[str]) -> list[Document]:
    """Targeted fetch of "source_doc_id:chunk_index" refs; Chroma rejects $or/$and with fewer than two clauses."""
    if not refs:
        return []
    clauses = []
    for ref in refs:
        source_doc_id, chunk_index = ref.rsplit(":", 1)
        clauses.append({"$and": [{"source_doc_id": source_doc_id}, {"chunk_index": int(chunk_index)}]})
    where = clauses[0] if len(clauses) == 1 else {"$or": clauses}
    result = load_index(settings).get(where=where, include=["metadatas", "documents"])
    return [
        Document(page_content=content, metadata=metadata)
        for content, metadata in zip(result["documents"], result["metadatas"])
    ]


def get_chunk_count(settings: Settings) -> int:
    """Cheap collection size, used as the cache-staleness signal -- avoids
    fetching every chunk's content just to check if anything changed."""
    return load_index(settings)._collection.count()
