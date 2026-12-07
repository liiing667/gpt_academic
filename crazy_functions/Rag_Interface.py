import os,glob
from typing import List

from shared_utils.fastapi_server import validate_path_safety

from toolbox import report_exception
from toolbox import CatchException, update_ui, get_conf, get_log_folder, update_ui_latest_msg
from shared_utils.fastapi_server import validate_path_safety
from crazy_functions.crazy_utils import input_clipping
from crazy_functions.crazy_utils import request_gpt_model_in_new_thread_with_ui_alive

RAG_WORKER_REGISTER = {}
MAX_HISTORY_ROUND = 5
MAX_CONTEXT_TOKEN_LIMIT = 4096
REMEMBER_PREVIEW = 1000

@CatchException
def handle_document_upload(files: List[str], llm_kwargs, plugin_kwargs, chatbot, history, system_prompt, user_request, rag_worker):
    """
    Handles document uploads: each document is extracted as page segments and
    imported under a fresh revision id, so every segment is independently
    citable back to its source page. Re-importing the same file replaces the
    previous revision instead of duplicating it.
    """
    from crazy_functions.rag_fns.rag_file_support import extract_pages, supports_format
    user_name = chatbot.get_user()
    checkpoint_dir = get_log_folder(user_name, plugin_name='experimental_rag')

    for file_path in files:
        try:
            validate_path_safety(file_path, user_name)
            pages = extract_pages(file_path)
            if pages is None:
                chatbot.append(
                    [f"上传文件: {os.path.basename(file_path)}", f"文件解析失败，无法提取文本内容，请更换文件。失败原因可能为：1.文档格式过于复杂；2. 不支持的文件格式，支持的文件格式后缀有:" + ", ".join(supports_format)])
            elif isinstance(pages, str):
                chatbot.append(
                    [f"上传文件: {os.path.basename(file_path)}", pages + "，支持的文件格式后缀有:" + ", ".join(supports_format)])
            else:
                preview_text = pages[0]["text"][:50] if pages else ""
                chatbot.append(
                    [f"上传文件: {os.path.basename(file_path)}",
                     f"共抽取 {len(pages)} 个页段，首页前50个字符为:{preview_text}。"])
                # page-level import: stable segment ids + revision identity
                record = rag_worker.import_document_pages(file_path, pages)
                revision_id = record["gptac_revision_id"]
                chatbot.append(
                    [f"上传文件: {os.path.basename(file_path)}",
                     f"文件已按页段添加到知识库（{len(pages)} 页，修订身份 {revision_id}）。"])
        except Exception as e:
            report_exception(chatbot, history, a=f"处理文件: {file_path}", b=str(e))

    yield from update_ui(chatbot=chatbot, history=history)  # 刷新界面


def _format_retrieval_preview(rag_worker, query: str) -> str:
    """Render page segments + source provenance for the retrieval-preview UI."""
    rows = rag_worker.retrieval_preview(query)
    if not rows:
        return "未召回到任何页段。"
    lines = [f"检索预览（查询：{query}），共 {len(rows)} 条："]
    for i, row in enumerate(rows, start=1):
        if row.get("gptac_kind") == "doc_page":
            cite = row.get("citation_label", "")
            lines.append(
                f"\nNo.{i} {cite}\n"
                f"  来源: {row.get('gptac_source')} | 页段ID: {row.get('gptac_segment_id')}\n"
                f"  内容: {row.get('text', '')[:120]}"
            )
        else:
            lines.append(f"\nNo.{i} (对话记忆)\n  内容: {row.get('text', '')[:120]}")
    return "\n".join(lines)


def _format_knowledge_list(rag_worker) -> str:
    """Render the persisted knowledge list (used after reopening)."""
    rows = rag_worker.list_knowledge()
    if not rows:
        return "知识库为空（无任何文档修订）。"
    lines = [f"当前知识库共 {len(rows)} 份文档："]
    for i, row in enumerate(rows, start=1):
        lines.append(
            f"{i}. {row['gptac_file_name']} | 修订 {row['gptac_revision_id']} | "
            f"{row['gptac_page_count']} 页 / {row['segment_count']} 个页段 | "
            f"来源 {row['gptac_source']}"
        )
    return "\n".join(lines)



# Main Q&A function with document upload support
@CatchException
def Rag问答(txt, llm_kwargs, plugin_kwargs, chatbot, history, system_prompt, user_request):

    # import vector store lib
    VECTOR_STORE_TYPE = "Milvus"
    if VECTOR_STORE_TYPE == "Milvus":
        try:
            from crazy_functions.rag_fns.milvus_worker import MilvusRagWorker as LlamaIndexRagWorker
        except:
            VECTOR_STORE_TYPE = "Simple"
    if VECTOR_STORE_TYPE == "Simple":
        from crazy_functions.rag_fns.llama_index_worker import LlamaIndexRagWorker

    # 1. we retrieve rag worker from global context
    user_name = chatbot.get_user()
    checkpoint_dir = get_log_folder(user_name, plugin_name='experimental_rag')

    if user_name in RAG_WORKER_REGISTER:
        rag_worker = RAG_WORKER_REGISTER[user_name]
    else:
        rag_worker = RAG_WORKER_REGISTER[user_name] = LlamaIndexRagWorker(
            user_name,
            llm_kwargs,
            checkpoint_dir=checkpoint_dir,
            auto_load_checkpoint=True
        )

    current_context = f"{VECTOR_STORE_TYPE} @ {checkpoint_dir}"
    tip = "提示：输入“清空向量数据库”可以清空RAG向量数据库"

    # 2. Handle special commands
    if os.path.exists(txt) and os.path.isdir(txt):
        project_folder = txt
        validate_path_safety(project_folder, chatbot.get_user())
        # Extract file paths from the user input
        # Assuming the user inputs file paths separated by commas after the command
        file_paths =  [f for f in glob.glob(f'{project_folder}/**/*', recursive=True)]
        chatbot.append([txt, f'正在处理上传的文档 ({current_context}) ...'])
        yield from update_ui(chatbot=chatbot, history=history)  # 刷新界面

        yield from handle_document_upload(file_paths, llm_kwargs, plugin_kwargs, chatbot, history, system_prompt, user_request, rag_worker)
        return

    elif txt == "清空向量数据库":
        chatbot.append([txt, f'正在清空 ({current_context}) ...'])
        yield from update_ui(chatbot=chatbot, history=history)  # 刷新界面
        # The purge is transactional at the manifest level: the revision epoch
        # is advanced and the in-memory index swapped first. Disk cleanup errors
        # (permission, open handle) are reported but cannot leave the old
        # material live or let it come back on the next save / reopen.
        try:
            rag_worker.purge_vector_store()
            remaining = len(rag_worker.list_knowledge())
            msg = f'已清空，当前知识库剩余文档 {remaining} 份（旧修订已全部撤销，重开后不会复活）。'
        except Exception as e:
            report_exception(chatbot, history, a="清空向量数据库", b=str(e))
            msg = '清空过程中磁盘清理出现异常，但旧修订已在清单中撤销；将在下次保存/重开时自动对账删除残留节点。'
        yield from update_ui_latest_msg(msg, chatbot, history, delay=0)  # 刷新界面
        return

    elif txt.startswith("检索预览"):
        # 检索预览:<query> -> page segments with source provenance
        query = txt.split(":", 1)[-1].strip("： ").strip() if ("：" in txt or ":" in txt) else ""
        chatbot.append([txt, '正在生成检索预览 ...'])
        yield from update_ui(chatbot=chatbot, history=history)  # 刷新界面
        yield from update_ui_latest_msg(
            _format_retrieval_preview(rag_worker, query or " "),
            chatbot, history, delay=0, msg=tip)
        return

    elif txt == "知识列表":
        chatbot.append([txt, _format_knowledge_list(rag_worker)])
        yield from update_ui(chatbot=chatbot, history=history)  # 刷新界面
        return

    # 3. Normal Q&A processing
    chatbot.append([txt, f'正在召回知识 ({current_context}) ...'])
    yield from update_ui(chatbot=chatbot, history=history)  # 刷新界面

    # 4. Clip history to reduce token consumption
    txt_origin = txt

    if len(history) > MAX_HISTORY_ROUND * 2:
        history = history[-(MAX_HISTORY_ROUND * 2):]
    txt_clip, history, flags = input_clipping(txt, history, max_token_limit=MAX_CONTEXT_TOKEN_LIMIT, return_clip_flags=True)
    input_is_clipped_flag = (flags["original_input_len"] != flags["clipped_input_len"])

    # 5. If input is clipped, add input to vector store before retrieve
    if input_is_clipped_flag:
        yield from update_ui_latest_msg('检测到长输入, 正在向量化 ...', chatbot, history, delay=0)  # 刷新界面
        # Save input to vector store
        rag_worker.add_text_to_vector_store(txt_origin)
        yield from update_ui_latest_msg('向量化完成 ...', chatbot, history, delay=0)  # 刷新界面

        if len(txt_origin) > REMEMBER_PREVIEW:
            HALF = REMEMBER_PREVIEW // 2
            i_say_to_remember = txt[:HALF] + f" ...\n...(省略{len(txt_origin)-REMEMBER_PREVIEW}字)...\n... " + txt[-HALF:]
            if (flags["original_input_len"] - flags["clipped_input_len"]) > HALF:
                txt_clip = txt_clip + f" ...\n...(省略{len(txt_origin)-len(txt_clip)-HALF}字)...\n... " + txt[-HALF:]
        else:
            i_say_to_remember = i_say = txt_clip
    else:
        i_say_to_remember = i_say = txt_clip

    # 6. Search vector store and build prompts.
    # Nodes are filtered against the live revision manifest both at retrieval
    # time and inside build_prompt, so an answer being generated cannot keep
    # quoting a revision that gets purged / replaced mid-flight.
    nodes = rag_worker.retrieve_from_store_with_query(i_say)
    prompt = rag_worker.build_prompt(query=i_say, nodes=nodes)
    # Build the citation footer from the *surviving* nodes only.
    citation_lines = []
    for n in rag_worker.filter_live_nodes(nodes):
        meta = getattr(n, "metadata", None) or {}
        if meta.get("gptac_kind") == "doc_page":
            resolved = rag_worker.resolve_citation(meta["gptac_segment_id"])
            if resolved is not None:
                citation_lines.append(
                    f'{resolved["citation_label"]} -> {resolved["gptac_source"]}'
                    f'#page={resolved["gptac_page_number"]}'
                    f'&segment={resolved["gptac_segment_id"]}'
                )
    citation_footer = "\n\n引用来源（可定位到当时来源页）:\n" + "\n".join(citation_lines) \
        if citation_lines else ""
    # 7. Query language model
    if len(chatbot) != 0:
        chatbot.pop(-1)  # Pop temp chat, because we are going to add them again inside `request_gpt_model_in_new_thread_with_ui_alive`

    model_say = yield from request_gpt_model_in_new_thread_with_ui_alive(
        inputs=prompt,
        inputs_show_user=i_say,
        llm_kwargs=llm_kwargs,
        chatbot=chatbot,
        history=history,
        sys_prompt=system_prompt,
        retry_times_at_unknown_error=0
    )

    # 8. Remember Q&A
    yield from update_ui_latest_msg(
        model_say + '</br></br>' + f'对话记忆中, 请稍等 ({current_context}) ...',
        chatbot, history, delay=0.5
    )
    rag_worker.remember_qa(i_say_to_remember, model_say)
    history.extend([i_say, model_say])

    # 9. Final UI Update
    yield from update_ui_latest_msg(
        model_say + citation_footer, chatbot, history, delay=0, msg=tip)
