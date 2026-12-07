import atexit
import os
import shutil
from typing import Any, Dict, List, Optional

from llama_index.core import Document
from llama_index.core.ingestion import run_transformations
from llama_index.core.schema import TextNode

from crazy_functions.rag_fns import doc_identity
from crazy_functions.rag_fns.doc_identity import (
    KIND_DOC_PAGE,
    KIND_FREE_TEXT,
    KIND_QA_RECORD,
    META_FILE_NAME,
    META_KIND,
    META_PAGE_COUNT,
    META_PAGE_NUMBER,
    META_REVISION_ID,
    META_SEGMENT_ID,
    META_SOURCE,
    RevisionManifest,
    build_doc_id,
    build_free_text_metadata,
    build_page_metadata,
    citation_label,
    hash_text,
    new_revision_id,
)
from crazy_functions.rag_fns.vector_store_index import GptacVectorStoreIndex
from request_llms.embed_models.openai_embed import OpenAiEmbeddingModel

try:
    from loguru import logger
except Exception:  # pragma: no cover - fallback for minimal environments
    import logging
    logger = logging.getLogger("rag_worker")

DEFAULT_QUERY_GENERATION_PROMPT = """\
Now, you have context information as below:
---------------------
{context_str}
---------------------
Answer the user request below (use the context information if necessary, otherwise you can ignore them):
---------------------
{query_str}
"""

QUESTION_ANSWER_RECORD = """\
{{
    "type": "This is a previous conversation with the user",
    "question": "{question}",
    "answer": "{answer}",
}}
"""


class SaveLoad():

    def does_checkpoint_exist(self, checkpoint_dir=None):
        import glob
        if checkpoint_dir is None: checkpoint_dir = self.checkpoint_dir
        if not os.path.exists(checkpoint_dir): return False
        if len(glob.glob(os.path.join(checkpoint_dir, "*.json"))) == 0: return False
        return True

    def save_to_checkpoint(self, checkpoint_dir=None):
        if checkpoint_dir is None: checkpoint_dir = self.checkpoint_dir
        # Reject stale writers: if another flow (e.g. a purge) advanced the
        # generation, this worker must never write the old material back.
        current_manifest = RevisionManifest.load(checkpoint_dir)
        if current_manifest.generation != self.manifest.generation:
            logger.warning(
                f"skip saving stale checkpoint: on-disk generation "
                f"{current_manifest.generation} != in-memory "
                f"{self.manifest.generation} ({checkpoint_dir})"
            )
            return False
        logger.info(f'saving vector store to: {checkpoint_dir}')
        os.makedirs(checkpoint_dir, exist_ok=True)
        self.vs_index.storage_context.persist(persist_dir=checkpoint_dir)
        self.manifest.save()
        return True

    def load_from_checkpoint(self, checkpoint_dir=None):
        if checkpoint_dir is None: checkpoint_dir = self.checkpoint_dir
        if self.does_checkpoint_exist(checkpoint_dir=checkpoint_dir):
            logger.info('loading checkpoint from disk')
            from llama_index.core import StorageContext, load_index_from_storage
            storage_context = StorageContext.from_defaults(persist_dir=checkpoint_dir)
            self.vs_index = load_index_from_storage(storage_context, embed_model=self.embed_model)
            # The manifest is the source of truth for "live" material; the vector
            # store on disk may still carry revoked nodes after a failed purge.
            self.manifest = RevisionManifest.load(checkpoint_dir)
            self.reconcile_with_manifest()
            return self.vs_index
        else:
            self.manifest = RevisionManifest(checkpoint_dir)
            return self.create_new_vs()

    def create_new_vs(self):
        return GptacVectorStoreIndex.default_vector_store(embed_model=self.embed_model)

    def purge(self):
        """
        Revoke every document revision and switch to a fresh, empty index.

        The manifest is advanced first and the in-memory index is replaced
        synchronously, so even when the checkpoint directory cannot be fully
        deleted (permission error, open file, ...), the old nodes stay revoked:
        a later save / reload reconciles against the newer generation instead
        of resurrecting them.
        """
        # 1. advance the revision epoch / revoke every revision first
        generation = self.manifest.mark_purged()
        # 2. swap the in-memory index immediately so in-flight answers lose access
        self.vs_index = self.create_new_vs()
        # 3. best-effort disk cleanup (a failure here must not roll back the purge)
        shutil.rmtree(self.checkpoint_dir, ignore_errors=True)
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        # 4. persist the empty index + new epoch so reopening finds a complete
        # checkpoint (real llama_index expects docstore.json etc. to exist) and
        # can never bring the old knowledge back
        self.vs_index.storage_context.persist(persist_dir=self.checkpoint_dir)
        self.manifest.generation = generation
        self.manifest.save()


class LlamaIndexRagWorker(SaveLoad):
    def __init__(self, user_name, llm_kwargs, auto_load_checkpoint=True, checkpoint_dir=None) -> None:
        self.debug_mode = True
        self.embed_model = OpenAiEmbeddingModel(llm_kwargs)
        self.user_name = user_name
        self.checkpoint_dir = checkpoint_dir
        self.manifest = RevisionManifest(checkpoint_dir)
        if auto_load_checkpoint:
            self.vs_index = self.load_from_checkpoint(checkpoint_dir)
        else:
            self.vs_index = self.create_new_vs()
        atexit.register(lambda: self.save_to_checkpoint(checkpoint_dir))

    def assign_embedding_model(self):
        pass

    # ------------------------------------------------------------ helpers
    def _delete_nodes(self, node_ids: List[str]) -> None:
        """Delete nodes from both the docstore and the vector store."""
        if not node_ids:
            return
        storage_context = self.vs_index.storage_context
        try:
            storage_context.docstore.delete_nodes(node_ids)
        except Exception as e:
            logger.warning(f"docstore.delete_nodes failed: {e}")
        try:
            storage_context.vector_store.delete(node_ids)
        except Exception as e:
            logger.warning(f"vector_store.delete failed: {e}")

    def reconcile_with_manifest(self) -> int:
        """
        Drop document-page nodes that are no longer present in the manifest.

        Non-document nodes (Q&A memory, free text) are left untouched.
        Returns the number of revoked nodes removed from the index.
        """
        live_segments = set(self.manifest.active_segment_ids())
        docstore = self.vs_index.storage_context.docstore
        stale_ids = []
        for node_id, node in list(docstore.docs.items()):
            metadata = getattr(node, "metadata", None) or {}
            if metadata.get(META_KIND) == KIND_DOC_PAGE:
                segment_id = metadata.get(META_SEGMENT_ID, node_id)
                if segment_id not in live_segments:
                    stale_ids.append(node_id)
        if stale_ids:
            logger.warning(
                f"reconciling {len(stale_ids)} revoked node(s) absent from manifest"
            )
            self._delete_nodes(stale_ids)
        return len(stale_ids)

    def inspect_vector_store(self):
        # This function is for debugging
        self.vs_index.storage_context.index_store.to_dict()
        docstore = self.vs_index.storage_context.docstore.docs
        vector_store_preview = "\n".join([f"{_id} | {tn.text}" for _id, tn in docstore.items()])
        logger.info('\n++ --------inspect_vector_store begin--------')
        logger.info(vector_store_preview)
        logger.info('oo --------inspect_vector_store end--------')
        return vector_store_preview

    # ------------------------------------------------------------ writers
    def add_documents_to_vector_store(self, document_list: List[Document]):
        """
        Legacy entry point. Documents carrying page-segment metadata (produced
        by :func:`build_page_metadata`) are inserted with their stable segment
        id; plain documents fall back to one node each for compatibility.
        """
        nodes = []
        for document in document_list:
            metadata = getattr(document, "metadata", None) or {}
            if META_SEGMENT_ID in metadata:
                node = TextNode(
                    text=document.text, metadata=dict(metadata),
                    id_=metadata[META_SEGMENT_ID],
                )
            else:
                node = TextNode(text=document.text, metadata=dict(metadata))
            nodes.append(node)
        self._insert_nodes(nodes)

    def import_document_pages(
        self,
        file_path: str,
        pages: List[Dict[str, Any]],
        revision_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Import one local document as individually addressable page segments.

        A fresh revision id is minted per call. If the same source file already
        exists in the knowledge base, its previous revision is revoked first
        (replacement), so old and new versions can never coexist.
        """
        source = os.path.abspath(os.path.normpath(file_path))
        doc_id = build_doc_id(source)
        revision_id = revision_id or new_revision_id()
        page_count = len(pages)
        full_text = "\n".join(page.get("text", "") for page in pages)
        content_hash = hash_text(full_text)

        # revoke the previous revision (if any) before inserting the new one
        self.replace_document(doc_id)

        segment_records: Dict[str, Dict[str, Any]] = {}
        nodes: List[TextNode] = []
        for page in pages:
            page_text = page.get("text", "")
            page_hash = hash_text(page_text)
            metadata = build_page_metadata(
                file_path=source,
                doc_id=doc_id,
                revision_id=revision_id,
                page=page,
                page_count=page_count,
                content_hash=page_hash,
            )
            segment_id = metadata[META_SEGMENT_ID]
            nodes.append(TextNode(text=page_text, metadata=metadata, id_=segment_id))
            segment_records[segment_id] = {
                META_SEGMENT_ID: segment_id,
                META_PAGE_NUMBER: metadata[META_PAGE_NUMBER],
                "page_label": metadata[doc_identity.META_PAGE_LABEL],
                doc_identity.META_CONTENT_HASH: page_hash,
                "preview": page_text[:80],
                "char_start": metadata[doc_identity.META_CHAR_START],
                "char_end": metadata[doc_identity.META_CHAR_END],
            }

        self.manifest.register_document(
            doc_id=doc_id,
            revision_id=revision_id,
            source=source,
            file_name=os.path.basename(source),
            page_count=page_count,
            content_hash=content_hash,
            segments=segment_records,
        )
        self._insert_nodes(nodes)
        self.manifest.save()
        return self.manifest.get_document(doc_id)

    def replace_document(self, doc_id: str) -> List[str]:
        """Revoke one document's current revision (nodes + manifest entry)."""
        record = self.manifest.get_document(doc_id)
        if record is None:
            return []
        segment_ids = list(record.get("segments", {}).keys())
        self._delete_nodes(segment_ids)
        self.manifest.remove_document(doc_id)
        return segment_ids

    def _insert_nodes(self, nodes: List[TextNode]):
        documents_nodes = run_transformations(
            nodes,  # type: ignore
            self.vs_index._transformations,
            show_progress=True,
        )
        self.vs_index.insert_nodes(documents_nodes)
        if self.debug_mode:
            self.inspect_vector_store()

    def add_text_to_vector_store(self, text: str):
        node = TextNode(text=text, metadata=build_free_text_metadata(KIND_FREE_TEXT))
        self._insert_nodes([node])

    def remember_qa(self, question, answer):
        formatted_str = QUESTION_ANSWER_RECORD.format(question=question, answer=answer)
        node = TextNode(text=formatted_str, metadata=build_free_text_metadata(KIND_QA_RECORD))
        self._insert_nodes([node])

    # ------------------------------------------------------------ reading
    def retrieve_from_store_with_query(self, query):
        if self.debug_mode:
            self.inspect_vector_store()
        retriever = self.vs_index.as_retriever()
        return self.filter_live_nodes(retriever.retrieve(query))

    def filter_live_nodes(self, nodes: List[Any]) -> List[Any]:
        """
        Remove hits whose document revision has been purged / replaced after
        retrieval started. A generation running while a purge happens therefore
        can never quote revoked material.
        """
        live_segments = set(self.manifest.active_segment_ids())
        alive = []
        for node in nodes:
            metadata = getattr(node, "metadata", None) or {}
            if metadata.get(META_KIND) == KIND_DOC_PAGE:
                if metadata.get(META_SEGMENT_ID) in live_segments:
                    alive.append(node)
            else:
                # Q&A / free-text nodes are not document revisions
                alive.append(node)
        return alive

    def build_prompt(self, query, nodes):
        # re-filter at build time: a purge may land between retrieve and build
        nodes = self.filter_live_nodes(nodes)
        context_str = self.generate_node_array_preview(nodes)
        return DEFAULT_QUERY_GENERATION_PROMPT.format(context_str=context_str, query_str=query)

    def generate_node_array_preview(self, nodes):
        lines = []
        for i, node in enumerate(nodes):
            metadata = getattr(node, "metadata", None) or {}
            score = getattr(node, "score", 0.0) or 0.0
            if metadata.get(META_KIND) == KIND_DOC_PAGE:
                cite = citation_label(metadata)
                lines.append(f"(No.{i+1} | score {score:.3f} | {cite}): {node.text}")
            else:
                lines.append(f"(No.{i+1} | score {score:.3f}): {node.text}")
        buf = "\n".join(lines)
        if self.debug_mode:
            logger.info(buf)
        return buf

    def resolve_citation(self, segment_id: str) -> Optional[Dict[str, Any]]:
        """
        Resolve a citation key back to the exact source location of the
        revision that produced it. Returns ``None`` once that revision has
        been revoked, so a dead citation can never silently open an old version.
        """
        info = self.manifest.resolve_segment(segment_id)
        if info is None:
            return None
        info["citation_label"] = citation_label(info)
        info["live"] = True
        return info

    def list_knowledge(self) -> List[Dict[str, Any]]:
        """Rows for the knowledge list shown after reopening the application."""
        return self.manifest.list_documents()

    def retrieval_preview(self, query: str) -> List[Dict[str, Any]]:
        """
        Retrieval preview used by the import/preview UI: every hit carries its
        page segment and full source provenance.
        """
        nodes = self.retrieve_from_store_with_query(query)
        preview = []
        for node in nodes:
            metadata = getattr(node, "metadata", None) or {}
            row = {
                "text": node.text,
                "score": getattr(node, "score", None),
                META_KIND: metadata.get(META_KIND),
            }
            if metadata.get(META_KIND) == KIND_DOC_PAGE:
                segment_id = metadata[META_SEGMENT_ID]
                row.update(
                    {
                        META_SEGMENT_ID: segment_id,
                        META_SOURCE: metadata.get(META_SOURCE),
                        META_FILE_NAME: metadata.get(META_FILE_NAME),
                        META_REVISION_ID: metadata.get(META_REVISION_ID),
                        META_PAGE_NUMBER: metadata.get(META_PAGE_NUMBER),
                        META_PAGE_COUNT: metadata.get(META_PAGE_COUNT),
                        "page_label": metadata.get(doc_identity.META_PAGE_LABEL),
                        "citation_label": citation_label(metadata),
                        "citation": self.resolve_citation(segment_id),
                    }
                )
            preview.append(row)
        return preview

    def purge_vector_store(self):
        """Purges the current vector store and creates a new, empty one."""
        self.purge()
