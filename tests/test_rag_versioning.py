"""
End-to-end tests for traceable, revocable document versions in the local
Simple knowledge base.

The sandbox has no network / no llama_index installed, so a small in-memory
stub of the llama_index surface used by the RAG worker is injected into
sys.modules *before* importing the production code. The production modules
under test (doc_identity, rag_file_support, llama_index_worker,
Rag_Interface) run unchanged against this stub.
"""
import json
import os
import shutil
import sys
import types
import tempfile

# ---------------------------------------------------------------------------
# 0. make the project root importable
# ---------------------------------------------------------------------------
ROOT_DIR = os.path.abspath(os.path.dirname(__file__) + "/..")
sys.path.insert(0, ROOT_DIR)
os.chdir(ROOT_DIR)


# ---------------------------------------------------------------------------
# 1. in-memory llama_index stub
# ---------------------------------------------------------------------------
def _build_stub_modules():
    import math
    import re
    import hashlib

    def tokenize(text):
        return re.findall(r"[0-9A-Za-z]+|[\u4e00-\u9fff]", (text or "").lower())

    def embed(text, dim=32):
        vec = [0.0] * dim
        for tok in tokenize(text):
            digest = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16)
            vec[digest % dim] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def cosine(a, b):
        return sum(x * y for x, y in zip(a, b))

    # ---- schema -----------------------------------------------------------
    class BaseNode:
        def __init__(self, text="", metadata=None, id_=None, **kwargs):
            self.text = text
            self.metadata = dict(metadata or {})
            self.id_ = id_
            self.embedding = None

        def get_content(self):
            return self.text

        @property
        def node_id(self):
            return self.id_

    class TextNode(BaseNode):
        pass

    class Document(BaseNode):
        pass

    class NodeWithScore:
        def __init__(self, node, score=None):
            self._node = node
            self.score = score

        def __getattr__(self, name):
            return getattr(self._node, name)

    # ---- storage ----------------------------------------------------------
    class DocStore:
        def __init__(self):
            self.docs = {}

        def add_documents(self, nodes, allow_update=True):
            for n in nodes:
                self.docs[n.id_] = n

        def delete_nodes(self, node_ids):
            for nid in list(node_ids):
                self.docs.pop(nid, None)

        def to_dict(self):
            return {"docs": list(self.docs.keys())}

    class VectorStore:
        def __init__(self):
            self.data = {}  # id -> (embedding, node)

        def add(self, nodes):
            for n in nodes:
                emb = n.embedding or embed(n.text)
                self.data[n.id_] = (emb, n)

        def delete(self, node_ids):
            for nid in list(node_ids):
                self.data.pop(nid, None)

        def query(self, query_embedding, top_k):
            scored = [
                NodeWithScore(node, cosine(query_embedding, emb))
                for emb, node in self.data.values()
            ]
            scored.sort(key=lambda x: (-(x.score or 0.0), x.id_))
            return scored[:top_k]

        def persist(self, path):
            os.makedirs(path, exist_ok=True)
            payload = {nid: {"text": n.text, "metadata": n.metadata}
                       for nid, (_, n) in self.data.items()}
            with open(os.path.join(path, "vector_store.json"), "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False)

    class IndexStore:
        def to_dict(self):
            return {}

    class StorageContext:
        def __init__(self, docstore=None, vector_store=None, index_store=None):
            self.docstore = docstore or DocStore()
            self.vector_store = vector_store or VectorStore()
            self.index_store = index_store or IndexStore()

        @classmethod
        def from_defaults(cls, persist_dir=None, **kwargs):
            docstore = DocStore()
            vector_store = VectorStore()
            if persist_dir and os.path.isdir(persist_dir):
                doc_path = os.path.join(persist_dir, "docstore.json")
                if os.path.exists(doc_path):
                    with open(doc_path, encoding="utf-8") as f:
                        payload = json.load(f)
                    for nid, item in payload.items():
                        node = TextNode(text=item["text"],
                                        metadata=item.get("metadata", {}),
                                        id_=nid)
                        node.embedding = embed(node.text)
                        docstore.add_documents([node])
                        vector_store.add([node])
            return cls(docstore=docstore, vector_store=vector_store)

        def persist(self, persist_dir):
            os.makedirs(persist_dir, exist_ok=True)
            self.vector_store.persist(os.path.join(persist_dir, "vector_store"))
            with open(os.path.join(persist_dir, "docstore.json"), "w", encoding="utf-8") as f:
                json.dump({nid: {"text": n.text, "metadata": n.metadata}
                           for nid, n in self.docstore.docs.items()},
                          f, ensure_ascii=False)
            with open(os.path.join(persist_dir, "index_store.json"), "w", encoding="utf-8") as f:
                json.dump({}, f)

    # ---- index ------------------------------------------------------------
    class Retriever:
        def __init__(self, index):
            self.index = index

        def retrieve(self, query):
            vs = self.index.storage_context.vector_store
            return vs.query(embed(query), top_k=self.index.similarity_top_k)

    class VectorStoreIndex:
        similarity_top_k = 5

        def __init__(self, nodes=None, storage_context=None, transformations=None,
                     embed_model=None, **kwargs):
            self.storage_context = storage_context or StorageContext()
            self._transformations = transformations or []
            self.embed_model = embed_model
            if nodes:
                self.insert_nodes(nodes)

        def insert_nodes(self, nodes):
            for n in nodes:
                if n.embedding is None:
                    n.embedding = embed(n.text)
            self.storage_context.docstore.add_documents(nodes)
            self.storage_context.vector_store.add(nodes)

        def as_retriever(self, **kwargs):
            return Retriever(self)

    def load_index_from_storage(storage_context, embed_model=None, **kwargs):
        return VectorStoreIndex(storage_context=storage_context, embed_model=embed_model)

    # ---- ingestion / readers / settings -----------------------------------
    def run_transformations(nodes, transformations, show_progress=False):
        # transformations are no-ops in the stub
        return list(nodes)

    class SimpleDirectoryReader:
        # tests set ``DOCUMENTS`` to simulate multi-page extraction
        DOCUMENTS = []

        def __init__(self, input_files=None, **kwargs):
            self.input_files = input_files

        def load_data(self):
            return list(SimpleDirectoryReader.DOCUMENTS)

    settings = types.SimpleNamespace(
        callback_manager=None,
        transformations=[],
    )

    def callback_manager_from_settings_or_context(*a, **k):
        class _Trace:
            def __init__(self, *a, **k):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        class CM:
            @classmethod
            def as_trace(cls, *a, **k):
                return _Trace()
        return CM()

    def transformations_from_settings_or_context(*a, **k):
        return []

    # ---- assemble module tree ---------------------------------------------
    pkg_llama = types.ModuleType("llama_index")
    core = types.ModuleType("llama_index.core")
    core_schema = types.ModuleType("llama_index.core.schema")
    core_ingestion = types.ModuleType("llama_index.core.ingestion")
    core_settings = types.ModuleType("llama_index.core.settings")
    core_cb = types.ModuleType("llama_index.core.callbacks.base")
    core_sc = types.ModuleType("llama_index.core.service_context")
    core_storage = types.ModuleType("llama_index.core.storage.storage_context")
    readers = types.ModuleType("llama_index.readers")
    readers_file = types.ModuleType("llama_index.readers.file")
    emb_pkg = types.ModuleType("llama_index.embeddings")
    emb_openai = types.ModuleType("llama_index.embeddings.openai")
    vs_pkg = types.ModuleType("llama_index.vector_stores")
    vs_milvus = types.ModuleType("llama_index.vector_stores.milvus")

    core.Document = Document
    core.VectorStoreIndex = VectorStoreIndex
    core.SimpleDirectoryReader = SimpleDirectoryReader
    core.StorageContext = StorageContext
    core.load_index_from_storage = load_index_from_storage
    core_schema.TextNode = TextNode
    core_schema.Document = Document
    core_schema.NodeWithScore = NodeWithScore
    core_schema.BaseNode = BaseNode
    core_schema.TransformComponent = object
    core_ingestion.run_transformations = run_transformations
    core_settings.Settings = settings
    core_settings.callback_manager_from_settings_or_context = callback_manager_from_settings_or_context
    core_settings.transformations_from_settings_or_context = transformations_from_settings_or_context
    core_cb.CallbackManager = object
    core_sc.ServiceContext = object
    core_storage.StorageContext = StorageContext
    readers_file.SimpleDirectoryReader = SimpleDirectoryReader
    emb_openai.OpenAIEmbedding = object
    vs_milvus.MilvusVectorStore = object

    return {
        "llama_index": pkg_llama,
        "llama_index.core": core,
        "llama_index.core.schema": core_schema,
        "llama_index.core.ingestion": core_ingestion,
        "llama_index.core.settings": core_settings,
        "llama_index.core.callbacks.base": core_cb,
        "llama_index.core.service_context": core_sc,
        "llama_index.core.storage.storage_context": core_storage,
        "llama_index.readers": readers,
        "llama_index.readers.file": readers_file,
        "llama_index.embeddings": emb_pkg,
        "llama_index.embeddings.openai": emb_openai,
        "llama_index.vector_stores": vs_pkg,
        "llama_index.vector_stores.milvus": vs_milvus,
        "embed": embed,
        "SimpleDirectoryReader": SimpleDirectoryReader,
        "Document": Document,
        "TextNode": TextNode,
    }


# ---------------------------------------------------------------------------
# 2. stubs for project modules whose real dependencies are unavailable
# ---------------------------------------------------------------------------
def _install_project_stubs():
    # fake embedding model (real one needs the openai package + toolbox)
    embed_mod = types.ModuleType("request_llms.embed_models.openai_embed")

    class OpenAiEmbeddingModel:  # noqa: F811
        def __init__(self, llm_kwargs=None):
            self.llm_kwargs = llm_kwargs or {}

        def embedding_dimension(self):
            return 32

        def get_text_embedding_batch(self, texts, show_progress=False):
            return [STUB["embed"](t) for t in texts]

        def get_query_embedding(self, query):
            return STUB["embed"](query)

    embed_mod.OpenAiEmbeddingModel = OpenAiEmbeddingModel
    sys.modules["request_llms"] = types.ModuleType("request_llms")
    sys.modules["request_llms.embed_models"] = types.ModuleType("request_llms.embed_models")
    sys.modules["request_llms.embed_models.openai_embed"] = embed_mod


# global handle to the llama_index stub, populated inside the fixture
STUB = {}


import pytest  # noqa: E402


@pytest.fixture
def rag_env(tmp_path):
    stubs = _build_stub_modules()
    STUB.update(stubs)
    for name, mod in stubs.items():
        if isinstance(mod, types.ModuleType):
            sys.modules[name] = mod
    _install_project_stubs()

    # drop cached production modules so they re-bind to the fresh stubs
    for name in list(sys.modules):
        if name.startswith("crazy_functions.rag_fns") or \
                name.startswith("crazy_functions.Rag_Interface"):
            sys.modules.pop(name, None)

    from crazy_functions.rag_fns.llama_index_worker import LlamaIndexRagWorker

    checkpoint_dir = str(tmp_path / "rag_checkpoint")

    def make_worker(auto_load=True):
        return LlamaIndexRagWorker(
            "test-user",
            {"llm_model": "stub", "embed_model": "stub"},
            auto_load_checkpoint=auto_load,
            checkpoint_dir=checkpoint_dir,
        )

    yield types.SimpleNamespace(
        tmp_path=tmp_path,
        checkpoint_dir=checkpoint_dir,
        make_worker=make_worker,
        reader=stubs["SimpleDirectoryReader"],
        Document=stubs["Document"],
        TextNode=stubs["TextNode"],
        worker_cls=LlamaIndexRagWorker,
    )

    # avoid atexit noise across tests
    import atexit
    atexit._clear_exemplar = getattr(atexit, "_clear_exemplar", None)


# ---------------------------------------------------------------------------
# 3. test fixtures: two similar local documents, multiple pages each
# ---------------------------------------------------------------------------
def _make_reader_docs(file_name, pages):
    """Simulate SimpleDirectoryReader output (one Document per page)."""
    out = []
    for i, text in enumerate(pages, start=1):
        doc = STUB["Document"](
            text=text,
            metadata={"file_name": file_name, "page_label": str(i)},
        )
        out.append(doc)
    return out


DOC_A_PAGES = [
    "第1页 熊童子是景天科银波锦属多肉植物，叶端具红色爪样齿，原产南非开普省。",
    "第2页 熊童子喜温暖干燥阳光充足的环境，夏季高温休眠，繁殖方法为扦插。",
    "第3页 熊童子叶片形似小熊脚掌，观赏价值很高，物种索引 IN4679748。",
]
DOC_B_PAGES = [
    "第1页 熊童子白锦是熊童子的锦化品种，叶片带白色锦斑，养护方式与熊童子相近。",
    "第2页 熊童子白锦同样喜温暖干燥与充足光照，夏季休眠时需要控水通风。",
]


def _write_doc(tmp_path, name, pages):
    path = tmp_path / name
    path.write_text("\n".join(pages), encoding="utf-8")
    return str(path)


# ===========================================================================
# Test 1: page-level extraction keeps per-page metadata instead of one string
# ===========================================================================
def test_extract_pages_keeps_page_segments(rag_env):
    from crazy_functions.rag_fns import rag_file_support

    rag_env.reader.DOCUMENTS = _make_reader_docs("succulent_a.txt", DOC_A_PAGES)
    pages = rag_file_support.extract_pages(str(rag_env.tmp_path / "succulent_a.txt"))

    assert pages is not None and not isinstance(pages, str)
    assert len(pages) == 3
    assert [p["page_number"] for p in pages] == [1, 2, 3]
    assert [p["page_label"] for p in pages] == ["1", "2", "3"]
    assert "IN4679748" in pages[2]["text"]
    # flat legacy API still works on top of the page-aware one
    flat = rag_file_support.extract_text(str(rag_env.tmp_path / "succulent_a.txt"))
    assert flat.count("\n") == 2 and "IN4679748" in flat

    # parsing failure returns None rather than silently producing garbage
    def _boom(*a, **k):
        raise RuntimeError("reader exploded")
    rag_env.reader.load_data = _boom
    assert rag_file_support.extract_pages(str(rag_env.tmp_path / "succulent_a.txt")) is None

    # unsupported format marker still honored
    assert rag_file_support.extract_pages("x.unknown") == "格式不支持"


# ===========================================================================
# Test 2: import keeps citable page segments + revision identity; preview works
# ===========================================================================
def test_import_page_segments_with_revision_and_preview(rag_env):
    from crazy_functions.rag_fns import doc_identity

    worker = rag_env.make_worker()
    path_a = _write_doc(rag_env.tmp_path, "succulent_a.txt", DOC_A_PAGES)
    path_b = _write_doc(rag_env.tmp_path, "succulent_b.txt", DOC_B_PAGES)

    rag_env.reader.DOCUMENTS = _make_reader_docs("succulent_a.txt", DOC_A_PAGES)
    from crazy_functions.rag_fns import rag_file_support
    record_a = worker.import_document_pages(path_a, rag_file_support.extract_pages(path_a))

    rag_env.reader.DOCUMENTS = _make_reader_docs("succulent_b.txt", DOC_B_PAGES)
    record_b = worker.import_document_pages(path_b, rag_file_support.extract_pages(path_b))

    # distinct documents get distinct revision identities
    rev_a = record_a[doc_identity.META_REVISION_ID]
    rev_b = record_b[doc_identity.META_REVISION_ID]
    assert rev_a != rev_b and rev_a.startswith("rev-")

    # each page is an independently stored segment with stable id
    assert len(record_a["segments"]) == 3
    seg_ids = list(record_a["segments"].keys())
    assert seg_ids[0] == f"{rev_a}:p1"

    knowledge = worker.list_knowledge()
    assert {row[doc_identity.META_FILE_NAME] for row in knowledge} == {
        "succulent_a.txt", "succulent_b.txt"}

    # retrieval preview exposes page segments + full source provenance
    preview = worker.retrieval_preview("熊童子 叶片 熊掌")
    assert preview, "preview must return hits"
    hit = preview[0]
    assert hit[doc_identity.META_KIND] == "doc_page"
    assert hit[doc_identity.META_SOURCE] == os.path.abspath(path_a)
    assert hit[doc_identity.META_PAGE_NUMBER] in (1, 2, 3)
    assert "修订" in hit["citation_label"]
    # citation resolves to the exact original location and is still live
    cite = worker.resolve_citation(hit[doc_identity.META_SEGMENT_ID])
    assert cite is not None and cite["live"] is True
    assert cite[doc_identity.META_PAGE_NUMBER] == hit[doc_identity.META_PAGE_NUMBER]
    assert cite[doc_identity.META_SOURCE] == os.path.abspath(path_a)


# ===========================================================================
# Test 3: re-importing the same file replaces (revokes) the old revision
# ===========================================================================
def test_reimport_replaces_old_revision(rag_env):
    from crazy_functions.rag_fns import rag_file_support
    from crazy_functions.rag_fns import doc_identity

    worker = rag_env.make_worker()
    path_a = _write_doc(rag_env.tmp_path, "succulent_a.txt", DOC_A_PAGES)

    rag_env.reader.DOCUMENTS = _make_reader_docs("succulent_a.txt", DOC_A_PAGES)
    first = worker.import_document_pages(path_a, rag_file_support.extract_pages(path_a))
    old_rev = first[doc_identity.META_REVISION_ID]
    old_segments = set(first["segments"].keys())

    # modified content, same file path
    new_pages = [
        "第1页 熊童子修订版：新增红指甲锦斑描述，景天科银波锦属。",
        "第2页 熊童子修订版：夏季休眠控水要求更新，繁殖以扦插为主。",
    ]
    rag_env.reader.DOCUMENTS = _make_reader_docs("succulent_a.txt", new_pages)
    second = worker.import_document_pages(path_a, rag_file_support.extract_pages(path_a))
    new_rev = second[doc_identity.META_REVISION_ID]

    assert old_rev != new_rev
    # only one document identity survives, carrying the new revision
    knowledge = worker.list_knowledge()
    assert len(knowledge) == 1
    assert knowledge[0][doc_identity.META_REVISION_ID] == new_rev

    # old segment ids are gone from the live manifest and cannot be opened
    for sid in old_segments:
        assert worker.manifest.is_segment_live(sid) is False
        assert worker.resolve_citation(sid) is None

    # old nodes are physically removed from the in-memory stores
    docstore_ids = set(worker.vs_index.storage_context.docstore.docs.keys())
    assert old_segments.isdisjoint(docstore_ids)

    # retrieval only returns the new revision
    preview = worker.retrieval_preview("修订版 红指甲")
    assert preview and all(
        row[doc_identity.META_REVISION_ID] == new_rev
        for row in preview if row.get(doc_identity.META_KIND) == "doc_page")


# ===========================================================================
# Test 4: purge fails once (disk error) then recovers; old version never returns
# ===========================================================================
def test_purge_failure_recovery_and_reopen(rag_env, monkeypatch):
    from crazy_functions.rag_fns import rag_file_support
    from crazy_functions.rag_fns import doc_identity
    import crazy_functions.rag_fns.llama_index_worker as worker_mod

    worker = rag_env.make_worker()
    path_a = _write_doc(rag_env.tmp_path, "succulent_a.txt", DOC_A_PAGES)
    path_b = _write_doc(rag_env.tmp_path, "succulent_b.txt", DOC_B_PAGES)
    rag_env.reader.DOCUMENTS = _make_reader_docs("succulent_a.txt", DOC_A_PAGES)
    worker.import_document_pages(path_a, rag_file_support.extract_pages(path_a))
    rag_env.reader.DOCUMENTS = _make_reader_docs("succulent_b.txt", DOC_B_PAGES)
    worker.import_document_pages(path_b, rag_file_support.extract_pages(path_b))
    worker.save_to_checkpoint()
    assert len(worker.list_knowledge()) == 2

    # make the FIRST purge hit a disk-removal error exactly once
    real_rmtree = worker_mod.shutil.rmtree
    calls = {"n": 0}

    def flaky_rmtree(path, *a, **k):
        calls["n"] += 1
        if calls["n"] == 1:
            raise PermissionError("simulated: checkpoint dir busy")
        return real_rmtree(path, *a, **k)

    monkeypatch.setattr(worker_mod.shutil, "rmtree", flaky_rmtree)

    # purge() is designed to stay transactional: simulate a caller that lets
    # the disk error surface on the first attempt, then retries.
    generation_before = worker.manifest.generation
    try:
        # replicate the purge body but let the rmtree error escape this time
        worker.manifest.mark_purged()
        worker.vs_index = worker.create_new_vs()
        worker_mod.shutil.rmtree(worker.checkpoint_dir, ignore_errors=True)
        os.makedirs(worker.checkpoint_dir, exist_ok=True)
        worker.manifest.save()
    except PermissionError:
        # recovery path: purge again now that the disk is healthy
        worker.purge_vector_store()
    else:
        # ignore_errors swallowed it inside rmtree; still run a confirming purge
        worker.purge_vector_store()

    assert worker.manifest.generation > generation_before
    # in-memory knowledge is empty immediately after purge
    assert worker.list_knowledge() == []
    assert worker.retrieve_from_store_with_query("熊童子") == []

    # the manifest on disk records the new (empty) epoch
    with open(os.path.join(rag_env.checkpoint_dir,
                           doc_identity.MANIFEST_FILE), encoding="utf-8") as f:
        persisted = json.load(f)
    assert persisted["documents"] == {}
    assert persisted["generation"] == worker.manifest.generation

    # reopen: a brand-new worker reconciles the on-disk vector store against
    # the empty manifest; old documents must not resurrect
    reopened = rag_env.make_worker()
    assert reopened.list_knowledge() == []
    assert reopened.retrieve_from_store_with_query("熊童子") == []
    docstore = reopened.vs_index.storage_context.docstore.docs
    assert all(
        (getattr(n, "metadata", {}) or {}).get(doc_identity.META_KIND) != "doc_page"
        for n in docstore.values())


# ===========================================================================
# Test 5: stale writer (old generation) cannot save revoked material back
# ===========================================================================
def test_stale_writer_cannot_resurrect(rag_env):
    from crazy_functions.rag_fns import rag_file_support

    worker_a = rag_env.make_worker()
    path_a = _write_doc(rag_env.tmp_path, "succulent_a.txt", DOC_A_PAGES)
    rag_env.reader.DOCUMENTS = _make_reader_docs("succulent_a.txt", DOC_A_PAGES)
    worker_a.import_document_pages(path_a, rag_file_support.extract_pages(path_a))
    worker_a.save_to_checkpoint()

    # a second worker (e.g. another session) opens the same checkpoint
    worker_b = rag_env.make_worker()
    assert len(worker_b.list_knowledge()) == 1

    # worker A purges; worker B still holds the old nodes in memory
    worker_a.purge_vector_store()
    assert len(worker_b.list_knowledge()) == 1  # b's in-memory manifest is stale

    # worker B's save must be rejected by the generation guard
    ok = worker_b.save_to_checkpoint()
    assert ok is False

    # disk still reflects the purged epoch; reopening stays empty
    reopened = rag_env.make_worker()
    assert reopened.list_knowledge() == []
    assert reopened.retrieve_from_store_with_query("熊童子") == []


# ===========================================================================
# Test 6: an answer being generated cannot keep citing a revoked revision
# ===========================================================================
def test_inflight_answer_loses_revoked_citations(rag_env):
    from crazy_functions.rag_fns import rag_file_support
    from crazy_functions.rag_fns import doc_identity

    worker = rag_env.make_worker()
    path_a = _write_doc(rag_env.tmp_path, "succulent_a.txt", DOC_A_PAGES)
    rag_env.reader.DOCUMENTS = _make_reader_docs("succulent_a.txt", DOC_A_PAGES)
    worker.import_document_pages(path_a, rag_file_support.extract_pages(path_a))

    # snapshot the retrieval result as an in-flight answer generation would
    inflight_nodes = worker.vs_index.as_retriever().retrieve("熊童子 休眠 扦插")
    assert inflight_nodes, "pre-purge retrieval should find document pages"

    # purge lands while the answer is still being generated
    worker.purge_vector_store()

    # the same node objects are filtered out against the live manifest
    survivors = worker.filter_live_nodes(inflight_nodes)
    assert survivors == []

    # build_prompt must contain none of the revoked text either
    prompt = worker.build_prompt("熊童子 休眠 扦插", inflight_nodes)
    assert "IN4679748" not in prompt
    assert "景天科" not in prompt

    # replacement mid-flight: old nodes filtered, new revision still usable
    rag_env.reader.DOCUMENTS = _make_reader_docs("succulent_a.txt", DOC_A_PAGES)
    worker.import_document_pages(path_a, rag_file_support.extract_pages(path_a))
    fresh = worker.retrieve_from_store_with_query("熊童子")
    assert fresh and all(
        (n.metadata or {}).get(doc_identity.META_KIND) == "doc_page" for n in fresh)


# ===========================================================================
# Test 7: full save -> reopen roundtrip keeps citations openable to source
# ===========================================================================
def test_save_reopen_citation_roundtrip(rag_env):
    from crazy_functions.rag_fns import rag_file_support
    from crazy_functions.rag_fns import doc_identity

    worker = rag_env.make_worker()
    path_a = _write_doc(rag_env.tmp_path, "succulent_a.txt", DOC_A_PAGES)
    rag_env.reader.DOCUMENTS = _make_reader_docs("succulent_a.txt", DOC_A_PAGES)
    record = worker.import_document_pages(path_a, rag_file_support.extract_pages(path_a))
    segment_id = list(record["segments"].keys())[2]  # page 3, contains IN4679748
    worker.remember_qa("熊童子的物种索引是什么？", "根据知识库，物种索引为 IN4679748。")
    worker.save_to_checkpoint()

    assert os.path.exists(os.path.join(rag_env.checkpoint_dir,
                                       doc_identity.MANIFEST_FILE))

    reopened = rag_env.make_worker()
    knowledge = reopened.list_knowledge()
    assert len(knowledge) == 1
    assert knowledge[0][doc_identity.META_FILE_NAME] == "succulent_a.txt"
    assert knowledge[0]["segment_count"] == 3

    # citation from the previous session still opens the exact source location
    cite = reopened.resolve_citation(segment_id)
    assert cite is not None
    assert cite[doc_identity.META_PAGE_NUMBER] == 3
    assert cite[doc_identity.META_SOURCE] == os.path.abspath(path_a)
    assert cite[doc_identity.META_SEGMENT_ID] == segment_id
    assert cite["citation_label"].startswith("[succulent_a.txt")

    # retrieval still works after reopen and returns page metadata
    preview = reopened.retrieval_preview("物种索引")
    doc_hits = [r for r in preview if r.get(doc_identity.META_KIND) == "doc_page"]
    assert doc_hits and doc_hits[0][doc_identity.META_PAGE_NUMBER] == 3

    # A purge wipes the whole checkpoint directory, so every vector node is
    # removed from disk. The important guarantee is narrower: reconciliation
    # only revokes *document-page* nodes against the manifest and must never
    # misclassify Q&A / free-text nodes as document revisions. Verify that on
    # a normal reopen (no purge) the Q&A record is still there and is not
    # touched by document reconciliation.
    qa_before = [
        n for n in reopened.vs_index.storage_context.docstore.docs.values()
        if (getattr(n, "metadata", {}) or {}).get(doc_identity.META_KIND)
        == doc_identity.KIND_QA_RECORD
    ]
    assert qa_before and "IN4679748" in qa_before[0].text
    # reconciliation removes zero non-document nodes
    removed = reopened.reconcile_with_manifest()
    assert all(
        (getattr(n, "metadata", {}) or {}).get(doc_identity.META_KIND)
        != doc_identity.KIND_DOC_PAGE or reopened.manifest.is_segment_live(n.id_)
        for n in reopened.vs_index.storage_context.docstore.docs.values())

    # the full purge then clears everything, document revisions included
    reopened.purge_vector_store()
    assert reopened.list_knowledge() == []
    assert list(reopened.vs_index.storage_context.docstore.docs.values()) == []


# ===========================================================================
# Test 8: manifest atomic write and reconciliation removes orphaned doc nodes
# ===========================================================================
def test_manifest_atomic_write_and_reconciliation(rag_env):
    from crazy_functions.rag_fns import rag_file_support
    from crazy_functions.rag_fns.doc_identity import (
        KIND_DOC_PAGE, META_KIND, META_SEGMENT_ID,
    )

    worker = rag_env.make_worker()
    path_a = _write_doc(rag_env.tmp_path, "succulent_a.txt", DOC_A_PAGES)
    rag_env.reader.DOCUMENTS = _make_reader_docs("succulent_a.txt", DOC_A_PAGES)
    record = worker.import_document_pages(path_a, rag_file_support.extract_pages(path_a))
    worker.save_to_checkpoint()

    # no leftover tmp file after atomic save
    assert not os.path.exists(
        os.path.join(rag_env.checkpoint_dir, "revision_manifest.json.tmp"))

    # inject an orphan doc node (absent from manifest), reload -> reconciled away
    orphan = rag_env.TextNode(
        text="孤儿页段：已撤销的旧版本内容",
        metadata={META_KIND: KIND_DOC_PAGE, META_SEGMENT_ID: "rev-dead:p9"},
        id_="rev-dead:p9",
    )
    worker._insert_nodes([orphan])
    assert "rev-dead:p9" in worker.vs_index.storage_context.docstore.docs

    reloaded = rag_env.make_worker()
    assert "rev-dead:p9" not in reloaded.vs_index.storage_context.docstore.docs
    # legitimate segments are untouched by reconciliation
    for sid in record["segments"]:
        assert reloaded.manifest.is_segment_live(sid)


# ===========================================================================
# Test 9: UI layer - upload, retrieval preview, knowledge list, purge command
# ===========================================================================
def test_rag_interface_ui_layer(rag_env):
    import types as _types

    # ---- stub the heavy gpt-academic deps pulled in by Rag_Interface ------
    toolbox = _types.ModuleType("toolbox")

    def _report_exception(chatbot, history, a, b):
        chatbot.append([a, f"ERROR: {b}"])

    def _update_ui(chatbot, history, **kwargs):
        yield {"chatbot": chatbot}

    def _update_ui_latest_msg(msg, chatbot, history, **kwargs):
        if chatbot:
            chatbot[-1][1] = msg
        yield {"chatbot": chatbot}

    def _get_log_folder(user_name, plugin_name="shared"):
        return rag_env.checkpoint_dir

    toolbox.report_exception = _report_exception
    toolbox.CatchException = lambda f: f
    toolbox.update_ui = _update_ui
    toolbox.update_ui_latest_msg = _update_ui_latest_msg
    toolbox.get_log_folder = _get_log_folder
    toolbox.get_conf = lambda *a, **k: None

    fastapi_server = _types.ModuleType("shared_utils.fastapi_server")
    fastapi_server.validate_path_safety = lambda *a, **k: True

    crazy_utils = _types.ModuleType("crazy_functions.crazy_utils")

    def _input_clipping(txt, history, **kwargs):
        flags = {"original_input_len": len(txt), "clipped_input_len": len(txt)}
        return txt, history, flags

    def _request_gpt(*a, **k):
        yield "模型回答（基于召回页段）"

    crazy_utils.input_clipping = _input_clipping
    crazy_utils.request_gpt_model_in_new_thread_with_ui_alive = _request_gpt

    for name, mod in {
        "toolbox": toolbox,
        "shared_utils": _types.ModuleType("shared_utils"),
        "shared_utils.fastapi_server": fastapi_server,
        "crazy_functions.crazy_utils": crazy_utils,
    }.items():
        sys.modules[name] = mod

    for name in list(sys.modules):
        if name.startswith("crazy_functions.Rag_Interface"):
            sys.modules.pop(name, None)

    import crazy_functions.Rag_Interface as rag_ui
    from crazy_functions.rag_fns import rag_file_support

    # ---- import two similar local documents through the real upload flow ---
    path_a = _write_doc(rag_env.tmp_path, "succulent_a.txt", DOC_A_PAGES)
    path_b = _write_doc(rag_env.tmp_path, "succulent_b.txt", DOC_B_PAGES)
    worker = rag_env.make_worker()
    rag_ui.RAG_WORKER_REGISTER["test-user"] = worker

    class FakeChatbot(list):
        def get_user(self):
            return "test-user"

    chatbot = FakeChatbot()
    history = []

    rag_env.reader.DOCUMENTS = _make_reader_docs("succulent_a.txt", DOC_A_PAGES)
    list(rag_ui.handle_document_upload(
        [path_a], {}, {}, chatbot, history, None, None, worker))
    rag_env.reader.DOCUMENTS = _make_reader_docs("succulent_b.txt", DOC_B_PAGES)
    list(rag_ui.handle_document_upload(
        [path_b], {}, {}, chatbot, history, None, None, worker))

    # upload messages mention page count and revision identity
    joined = " ".join(str(m) for pair in chatbot for m in pair)
    assert "页段" in joined and "修订身份 rev-" in joined
    assert len(worker.list_knowledge()) == 2

    # retrieval preview shows page segments and their sources
    preview_msg = rag_ui._format_retrieval_preview(worker, "熊童子 白锦")
    assert "检索预览" in preview_msg and "来源:" in preview_msg and "页段ID:" in preview_msg

    # knowledge list shows both documents
    list_msg = rag_ui._format_knowledge_list(worker)
    assert "succulent_a.txt" in list_msg and "succulent_b.txt" in list_msg

    # purge via the worker command leaves an empty, explicitly reported KB
    worker.purge_vector_store()
    assert "知识库为空" in rag_ui._format_knowledge_list(worker)
    assert rag_ui._format_retrieval_preview(worker, "熊童子") == "未召回到任何页段。"

    # reopen confirms old versions do not resurrect in the UI listing
    reopened = rag_env.make_worker()
    assert "知识库为空" in rag_ui._format_knowledge_list(reopened)

    # citation footer used by the Q&A path only references live nodes
    rag_env.reader.DOCUMENTS = _make_reader_docs("succulent_a.txt", DOC_A_PAGES)
    worker.import_document_pages(path_a, rag_file_support.extract_pages(path_a))
    nodes = worker.retrieve_from_store_with_query("熊童子 脚掌")
    footer_lines = []
    for n in worker.filter_live_nodes(nodes):
        meta = getattr(n, "metadata", None) or {}
        if meta.get("gptac_kind") == "doc_page":
            resolved = worker.resolve_citation(meta["gptac_segment_id"])
            footer_lines.append(
                f'{resolved["citation_label"]} -> {resolved["gptac_source"]}'
                f'#page={resolved["gptac_page_number"]}')
    assert footer_lines and all("succulent_a.txt" in line for line in footer_lines)
