"""
Page-segment identity and revision bookkeeping for the local Simple knowledge base.

This module is deliberately written with the Python standard library only, so the
version-tracing logic can be unit-tested in environments where ``llama_index`` is
not installed. The RAG worker (:mod:`crazy_functions.rag_fns.llama_index_worker`)
persists a :class:`RevisionManifest` next to the vector-store checkpoint.

Identity model
--------------
* ``doc_id``        -- stable identity of a source document, derived from its
                        absolute path. Re-importing the same file replaces the old
                        revision instead of creating a duplicate document.
* ``revision_id``   -- one random id per import. Every page segment produced by an
                        import carries this id, so an answer citation always points
                        at the exact revision that was active when the answer ran.
* ``segment_id``    -- stable id of a single page segment
                        (``"<revision_id>:p<page_number>"``). It is used both as the
                        vector-store node id and as the citation key.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import uuid
from typing import Any, Dict, List, Optional

# ---------------------------------------------------------------------------
# Metadata keys. The ``gptac_`` prefix makes our bookkeeping explicit and avoids
# collisions with reader-provided metadata (file_path, page_label, ...).
# ---------------------------------------------------------------------------
META_DOC_ID = "gptac_doc_id"
META_REVISION_ID = "gptac_revision_id"
META_SEGMENT_ID = "gptac_segment_id"
META_SOURCE = "gptac_source"
META_FILE_NAME = "gptac_file_name"
META_PAGE_LABEL = "gptac_page_label"
META_PAGE_NUMBER = "gptac_page_number"
META_PAGE_COUNT = "gptac_page_count"
META_CONTENT_HASH = "gptac_content_hash"
META_IMPORTED_AT = "gptac_imported_at"
META_CHAR_START = "gptac_char_start"
META_CHAR_END = "gptac_char_end"
META_KIND = "gptac_kind"

KIND_DOC_PAGE = "doc_page"
KIND_QA_RECORD = "qa_record"
KIND_FREE_TEXT = "free_text"

MANIFEST_FILE = "revision_manifest.json"
MANIFEST_VERSION = 1


def _now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def hash_text(text: str) -> str:
    """Short stable content hash (sha256 prefix)."""
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()[:16]


def new_revision_id() -> str:
    """A fresh revision identity for one import operation."""
    return "rev-" + uuid.uuid4().hex[:12]


def build_doc_id(file_path: str) -> str:
    """Stable document identity derived from the absolute source path."""
    normalized = os.path.abspath(os.path.normpath(file_path))
    return "doc-" + hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]


def build_page_segment_id(revision_id: str, page_number: int) -> str:
    return f"{revision_id}:p{page_number}"


def short_revision(revision_id: str) -> str:
    return revision_id.replace("rev-", "")[:8]


def build_page_metadata(
    file_path: str,
    doc_id: str,
    revision_id: str,
    page: Dict[str, Any],
    page_count: int,
    content_hash: str,
    imported_at: Optional[str] = None,
) -> Dict[str, Any]:
    """Assemble the traceable metadata attached to every page-segment node."""
    page_number = int(page["page_number"])
    segment_id = build_page_segment_id(revision_id, page_number)
    return {
        META_KIND: KIND_DOC_PAGE,
        META_DOC_ID: doc_id,
        META_REVISION_ID: revision_id,
        META_SEGMENT_ID: segment_id,
        META_SOURCE: os.path.abspath(os.path.normpath(file_path)),
        META_FILE_NAME: os.path.basename(file_path),
        META_PAGE_LABEL: str(page.get("page_label") or page_number),
        META_PAGE_NUMBER: page_number,
        META_PAGE_COUNT: int(page_count),
        META_CHAR_START: int(page.get("char_start", 0)),
        META_CHAR_END: int(page.get("char_end", 0)),
        META_CONTENT_HASH: content_hash,
        META_IMPORTED_AT: imported_at or _now_iso(),
    }


def build_free_text_metadata(kind: str = KIND_FREE_TEXT) -> Dict[str, Any]:
    """Metadata for non-document nodes (long-input memory, Q&A records)."""
    return {META_KIND: kind, META_IMPORTED_AT: _now_iso()}


def citation_label(metadata: Dict[str, Any]) -> str:
    """Human-readable, still unambiguous citation label for a page node."""
    return (
        f"[{metadata.get(META_FILE_NAME, '?')} "
        f"修订{short_revision(metadata.get(META_REVISION_ID, '?'))} "
        f"第{metadata.get(META_PAGE_NUMBER, '?')}页/"
        f"共{metadata.get(META_PAGE_COUNT, '?')}页]"
    )


class RevisionManifest:
    """
    Persisted ledger of every live document revision and its page segments.

The ledger is the source of truth for "which material is currently allowed to
    be cited". A freshly loaded vector store is reconciled against it, so nodes
    belonging to a purged / replaced / failed revision can never come back to
    life after the application reopens.
    """

    def __init__(self, checkpoint_dir: str):
        self.checkpoint_dir = checkpoint_dir
        self.path = os.path.join(checkpoint_dir, MANIFEST_FILE)
        self.version = MANIFEST_VERSION
        # ``generation`` is bumped on every purge. Stale writers (e.g. an atexit
        # hook racing with a purge) are rejected when their generation is old.
        self.generation = 0
        self.created_at = _now_iso()
        self.last_purged_at: Optional[str] = None
        self.documents: Dict[str, Dict[str, Any]] = {}

    # ------------------------------------------------------------------ io
    def to_dict(self) -> Dict[str, Any]:
        return {
            "version": self.version,
            "generation": self.generation,
            "created_at": self.created_at,
            "last_purged_at": self.last_purged_at,
            "documents": self.documents,
        }

    @classmethod
    def from_dict(cls, checkpoint_dir: str, data: Dict[str, Any]) -> "RevisionManifest":
        manifest = cls(checkpoint_dir)
        manifest.version = int(data.get("version", MANIFEST_VERSION))
        manifest.generation = int(data.get("generation", 0))
        manifest.created_at = data.get("created_at", manifest.created_at)
        manifest.last_purged_at = data.get("last_purged_at")
        manifest.documents = data.get("documents", {}) or {}
        return manifest

    def save(self) -> None:
        """Atomic write (tmp file + os.replace) so a crash cannot corrupt it."""
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        tmp_path = self.path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, self.path)

    @classmethod
    def load(cls, checkpoint_dir: str) -> "RevisionManifest":
        path = os.path.join(checkpoint_dir, MANIFEST_FILE)
        if not os.path.exists(path):
            return cls(checkpoint_dir)
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(checkpoint_dir, json.load(f))

    # ----------------------------------------------------------- documents
    def register_document(
        self,
        doc_id: str,
        revision_id: str,
        source: str,
        file_name: str,
        page_count: int,
        content_hash: str,
        segments: Dict[str, Dict[str, Any]],
        imported_at: Optional[str] = None,
    ) -> Dict[str, Any]:
        record = {
            META_DOC_ID: doc_id,
            META_REVISION_ID: revision_id,
            META_SOURCE: source,
            META_FILE_NAME: file_name,
            META_PAGE_COUNT: int(page_count),
            META_CONTENT_HASH: content_hash,
            META_IMPORTED_AT: imported_at or _now_iso(),
            "segments": segments,
        }
        self.documents[doc_id] = record
        return record

    def remove_document(self, doc_id: str) -> Optional[Dict[str, Any]]:
        return self.documents.pop(doc_id, None)

    def get_document(self, doc_id: str) -> Optional[Dict[str, Any]]:
        return self.documents.get(doc_id)

    def active_segment_ids(self) -> List[str]:
        ids: List[str] = []
        for record in self.documents.values():
            ids.extend(record.get("segments", {}).keys())
        return ids

    def active_revision_ids(self) -> List[str]:
        return [record[META_REVISION_ID] for record in self.documents.values()]

    def is_segment_live(self, segment_id: str) -> bool:
        return any(
            segment_id in record.get("segments", {})
            for record in self.documents.values()
        )

    def resolve_segment(self, segment_id: str) -> Optional[Dict[str, Any]]:
        """Return the stored citation information for a segment, if still live."""
        for record in self.documents.values():
            segment = record.get("segments", {}).get(segment_id)
            if segment is not None:
                info = dict(segment)
                info.update(
                    {
                        META_DOC_ID: record[META_DOC_ID],
                        META_REVISION_ID: record[META_REVISION_ID],
                        META_SOURCE: record[META_SOURCE],
                        META_FILE_NAME: record[META_FILE_NAME],
                        META_PAGE_COUNT: record[META_PAGE_COUNT],
                    }
                )
                return info
        return None

    def list_documents(self) -> List[Dict[str, Any]]:
        """Knowledge-list rows shown after reopening the application."""
        rows = []
        for record in self.documents.values():
            rows.append(
                {
                    META_DOC_ID: record[META_DOC_ID],
                    META_REVISION_ID: record[META_REVISION_ID],
                    META_SOURCE: record[META_SOURCE],
                    META_FILE_NAME: record[META_FILE_NAME],
                    META_PAGE_COUNT: record[META_PAGE_COUNT],
                    META_CONTENT_HASH: record[META_CONTENT_HASH],
                    META_IMPORTED_AT: record[META_IMPORTED_AT],
                    "segment_count": len(record.get("segments", {})),
                }
            )
        return rows

    # --------------------------------------------------------------- purge
    def mark_purged(self) -> int:
        """Revoke every document revision and advance the generation epoch."""
        self.documents.clear()
        self.generation += 1
        self.last_purged_at = _now_iso()
        return self.generation
