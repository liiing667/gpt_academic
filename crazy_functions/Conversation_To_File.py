import re
import os
import json
from toolbox import CatchException, update_ui, promote_file_to_downloadzone, get_log_folder, get_user, update_ui_latest_msg
from crazy_functions.plugin_template.plugin_class_template import GptAcademicPluginTemplate, ArgProperty
from shared_utils.conversation_restore import (
    parse_chat_archive, ChatArchiveCorrupted,
)
from shared_utils.conversation_state import confirm_restore
from loguru import logger

f_prefix = 'GPT-Academic对话存档'

# 载入对话存档的确认/取消指令（确认前不会改变原有对话）
CONFIRM_RESTORE_KEYWORDS = ("确认载入", "确认恢复", "确认", "confirm")
CANCEL_RESTORE_KEYWORDS = ("取消载入", "取消恢复", "取消", "cancel")

def write_chat_to_file_legacy(chatbot, history=None, file_name=None):
    """
    将对话记录history以Markdown格式写入文件中。如果没有指定文件名，则使用当前时间生成文件名。
    """
    import os
    import time
    from themes.theme import advanced_css

    if (file_name is not None) and (file_name != "") and (not file_name.endswith('.html')): file_name += '.html'
    else: file_name = None

    if file_name is None:
        file_name = f_prefix + time.strftime("%Y-%m-%d-%H-%M-%S", time.localtime()) + '.html'
    fp = os.path.join(get_log_folder(get_user(chatbot), plugin_name='chat_history'), file_name)

    with open(fp, 'w', encoding='utf8') as f:
        from textwrap import dedent
        form = dedent("""
        <!DOCTYPE html><head><meta charset="utf-8"><title>对话存档</title><style>{CSS}</style></head>
        <body>
        <div class="test_temp1" style="width:10%; height: 500px; float:left;"></div>
        <div class="test_temp2" style="width:80%;padding: 40px;float:left;padding-left: 20px;padding-right: 20px;box-shadow: rgba(0, 0, 0, 0.2) 0px 0px 8px 8px;border-radius: 10px;">
            <div class="chat-body" style="display: flex;justify-content: center;flex-direction: column;align-items: center;flex-wrap: nowrap;">
                {CHAT_PREVIEW}
                <div></div>
                <div></div>
                <div style="text-align: center;width:80%;padding: 0px;float:left;padding-left:20px;padding-right:20px;box-shadow: rgba(0, 0, 0, 0.05) 0px 0px 1px 2px;border-radius: 1px;">对话（原始数据）</div>
                {HISTORY_PREVIEW}
            </div>
        </div>
        <div class="test_temp3" style="width:10%; height: 500px; float:left;"></div>
        </body>
        """)

        qa_from = dedent("""
        <div class="QaBox" style="width:80%;padding: 20px;margin-bottom: 20px;box-shadow: rgb(0 255 159 / 50%) 0px 0px 1px 2px;border-radius: 4px;">
            <div class="Question" style="border-radius: 2px;">{QUESTION}</div>
            <hr color="blue" style="border-top: dotted 2px #ccc;">
            <div class="Answer" style="border-radius: 2px;">{ANSWER}</div>
        </div>
        """)

        history_from = dedent("""
        <div class="historyBox" style="width:80%;padding: 0px;float:left;padding-left:20px;padding-right:20px;box-shadow: rgba(0, 0, 0, 0.05) 0px 0px 1px 2px;border-radius: 1px;">
            <div class="entry" style="border-radius: 2px;">{ENTRY}</div>
        </div>
        """)
        CHAT_PREVIEW_BUF = ""
        for i, contents in enumerate(chatbot):
            question, answer = contents[0], contents[1]
            if question is None: question = ""
            try: question = str(question)
            except: question = ""
            if answer is None: answer = ""
            try: answer = str(answer)
            except: answer = ""
            CHAT_PREVIEW_BUF += qa_from.format(QUESTION=question, ANSWER=answer)

        HISTORY_PREVIEW_BUF = ""
        for h in history:
            HISTORY_PREVIEW_BUF += history_from.format(ENTRY=h)
        html_content = form.format(CHAT_PREVIEW=CHAT_PREVIEW_BUF, HISTORY_PREVIEW=HISTORY_PREVIEW_BUF, CSS=advanced_css)
        f.write(html_content)

    promote_file_to_downloadzone(fp, rename_file=file_name, chatbot=chatbot)
    return '对话历史写入：' + fp

def write_chat_to_file(chatbot, history=None, file_name=None):
    """
    将对话记录history以多种格式（HTML、Word、Markdown）写入文件中。如果没有指定文件名，则使用当前时间生成文件名。

    Args:
        chatbot: 聊天机器人对象，包含对话内容
        history: 对话历史记录
        file_name: 指定的文件名，如果为None则使用时间戳

    Returns:
        str: 提示信息，包含文件保存路径
    """
    import os
    import time
    import asyncio
    import aiofiles
    from toolbox import promote_file_to_downloadzone
    from crazy_functions.doc_fns.conversation_doc.excel_doc import save_chat_tables
    from crazy_functions.doc_fns.conversation_doc.html_doc import HtmlFormatter
    from crazy_functions.doc_fns.conversation_doc.markdown_doc import MarkdownFormatter
    from crazy_functions.doc_fns.conversation_doc.word_doc import WordFormatter
    from crazy_functions.doc_fns.conversation_doc.txt_doc import TxtFormatter
    from crazy_functions.doc_fns.conversation_doc.word2pdf import WordToPdfConverter

    async def save_html():
        try:
            html_formatter = HtmlFormatter(chatbot, history)
            html_content = html_formatter.create_document()
            html_file = os.path.join(save_dir, base_name + '.html')
            async with aiofiles.open(html_file, 'w', encoding='utf8') as f:
                await f.write(html_content)
            return html_file
        except Exception as e:
            print(f"保存HTML格式失败: {str(e)}")
            return None

    async def save_word():
        try:
            word_formatter = WordFormatter()
            doc = word_formatter.create_document(history)
            docx_file = os.path.join(save_dir, base_name + '.docx')
            # 由于python-docx不支持异步，使用线程池执行
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(None, doc.save, docx_file)
            return docx_file
        except Exception as e:
            print(f"保存Word格式失败: {str(e)}")
            return None
    async def save_pdf(docx_file):
        try:
            if docx_file:
                # 获取文件名和保存路径
                pdf_file = os.path.join(save_dir, base_name + '.pdf')

                # 在线程池中执行转换
                loop = asyncio.get_event_loop()
                pdf_file = await loop.run_in_executor(
                    None,
                    WordToPdfConverter.convert_to_pdf,
                    docx_file
                    # save_dir
                )

                return pdf_file

        except Exception as e:
            print(f"保存PDF格式失败: {str(e)}")
            return None

    async def save_markdown():
        try:
            md_formatter = MarkdownFormatter()
            md_content = md_formatter.create_document(history)
            md_file = os.path.join(save_dir, base_name + '.md')
            async with aiofiles.open(md_file, 'w', encoding='utf8') as f:
                await f.write(md_content)
            return md_file
        except Exception as e:
            print(f"保存Markdown格式失败: {str(e)}")
            return None

    async def save_txt():
        try:
            txt_formatter = TxtFormatter()
            txt_content = txt_formatter.create_document(history)
            txt_file = os.path.join(save_dir, base_name + '.txt')
            async with aiofiles.open(txt_file, 'w', encoding='utf8') as f:
                await f.write(txt_content)
            return txt_file
        except Exception as e:
            print(f"保存TXT格式失败: {str(e)}")
            return None

    async def main():
        # 并发执行所有保存任务
        html_task = asyncio.create_task(save_html())
        word_task = asyncio.create_task(save_word())
        md_task = asyncio.create_task(save_markdown())
        txt_task = asyncio.create_task(save_txt())

        # 等待所有任务完成
        html_file = await html_task
        docx_file = await word_task
        md_file = await md_task
        txt_file = await txt_task

        # PDF转换需要等待word文件生成完成
        pdf_file = await save_pdf(docx_file)
        # 收集所有成功生成的文件
        result_files = [f for f in [html_file, docx_file, md_file, txt_file, pdf_file] if f]

        # 保存Excel表格
        excel_files = save_chat_tables(history, save_dir, base_name)
        result_files.extend(excel_files)

        return result_files

    # 生成时间戳
    timestamp = time.strftime("%Y-%m-%d-%H-%M-%S", time.localtime())

    # 获取保存目录
    save_dir = get_log_folder(get_user(chatbot), plugin_name='chat_history')

    # 处理文件名
    base_name = file_name if file_name else f"聊天记录_{timestamp}"

    # 运行异步任务
    result_files = asyncio.run(main())

    # 将生成的文件添加到下载区
    for file in result_files:
        promote_file_to_downloadzone(file, rename_file=os.path.basename(file), chatbot=chatbot)

    # 如果没有成功保存任何文件，返回错误信息
    if not result_files:
        return "保存对话记录失败，请检查错误日志"

    ext_list = [os.path.splitext(f)[1] for f in result_files]
    # 返回成功信息和文件路径
    return f"对话历史已保存至以下格式文件：" + "、".join(ext_list)

def gen_file_preview(file_name):
    try:
        with open(file_name, 'r', encoding='utf8') as f:
            file_content = f.read()
        # pattern to match the text between <head> and </head>
        pattern = re.compile(r'<head>.*?</head>', flags=re.DOTALL)
        file_content = re.sub(pattern, '', file_content)
        html, history = file_content.split('<hr color="blue"> \n\n 对话数据 (无渲染):\n')
        history = history.strip('<code>')
        history = history.strip('</code>')
        history = history.split("\n>>>")
        return list(filter(lambda x:x!="", history))[0][:100]
    except:
        return ""

def read_file_to_chat(chatbot, history, file_name):
    """
    解析存档并应用到当前对话（先完整解析，成功后才修改，损坏时不会清空/污染当前对话）。
    异常轮次（如空用户轮次）会被自动修复并留痕，见 shared_utils/conversation_restore.py。
    """
    interpretation = parse_chat_archive(file_name)  # 纯解析，失败抛 ChatArchiveCorrupted，无副作用
    confirmed_history = interpretation.repaired_history()
    chatbot.clear()
    for question, answer in interpretation.display_pairs:
        chatbot.append([question, answer])
    chatbot.append([None, f"[Local Message] 载入对话{len(interpretation.display_pairs)}条，上下文{len(confirmed_history)}条。"])
    return chatbot, confirmed_history


def _pending_restore_path(user):
    return os.path.join(get_log_folder(user, plugin_name='chat_history'), 'pending_restore.json')


def _save_pending_restore(user, payload):
    with open(_pending_restore_path(user), 'w', encoding='utf8') as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def _load_pending_restore(user):
    try:
        with open(_pending_restore_path(user), 'r', encoding='utf8') as f:
            return json.load(f)
    except Exception:
        return None


def _drop_pending_restore(user):
    try:
        os.remove(_pending_restore_path(user))
    except OSError:
        pass


def preview_archive_restore(chatbot, file_name):
    """
    第一阶段（预览）：解析存档，生成可审阅的角色/轮次报告与修复方案，
    并把“待确认历史”暂存。此阶段不修改当前对话历史，仅在界面上追加一条本地预览消息。
    """
    user = get_user(chatbot)
    interpretation = parse_chat_archive(file_name)  # 损坏时抛 ChatArchiveCorrupted
    confirmed_history = interpretation.repaired_history()
    _save_pending_restore(user, {
        "source_file": interpretation.source_file,
        "file_hash": interpretation.file_hash,
        "display_pairs": interpretation.display_pairs,
        "confirmed_history": confirmed_history,
        "anomalies": interpretation.anomalies,
    })
    report = interpretation.report_markdown()
    n_fix = sum(1 for t in interpretation.turns if t.repaired)
    report += (
        f"\n\n---\n以上为存档解释与修复方案（共修复 {n_fix} 个异常轮次）。"
        f"\n- 输入 `确认载入` 并再次点击本插件：应用该存档（当前对话将被替换）；"
        f"\n- 输入 `取消载入`：放弃本次恢复，当前对话保持不变。"
    )
    chatbot.append([None, f"[Local Message] {report}"])
    return interpretation


def confirm_archive_restore(chatbot, history):
    """
    第二阶段（确认）：把预览阶段暂存的“确认历史”应用到当前对话。
    恢复后登记新的对话纪元，保证恢复、后续模型请求和重新存档使用同一份确认历史，
    且恢复前发出的旧请求晚到时无法写进刚恢复的对话。
    """
    user = get_user(chatbot)
    pending = _load_pending_restore(user)
    if pending is None:
        chatbot.append([None, "[Local Message] 没有待确认的对话存档。请先执行“载入对话历史存档”并查看预览。"])
        return chatbot, history, False
    # 校验存档文件在预览后未被替换或篡改
    from shared_utils.conversation_restore import _sha1_of_file
    try:
        current_hash = _sha1_of_file(pending["source_file"])
    except Exception:
        current_hash = None
    if current_hash != pending.get("file_hash"):
        _drop_pending_restore(user)
        chatbot.append([None, "[Local Message] 存档文件在预览后已发生变化，本次恢复已作废。"
                              "请重新执行“载入对话历史存档”。当前对话未被修改。"])
        return chatbot, history, False

    display_pairs = [list(p) for p in pending["display_pairs"]]
    confirmed_history = list(pending["confirmed_history"])  # 同一份确认历史
    chatbot.clear()
    for question, answer in display_pairs:  # 原始展示内容原样恢复
        chatbot.append([question, answer])
    n_fix = len(pending.get("anomalies", []))
    chatbot.append([None, f"[Local Message] 已恢复对话{len(display_pairs)}条，上下文{len(confirmed_history)}条"
                          f"（含 {n_fix} 处异常修复记录）。"])
    # 登记确认历史并推进纪元；把新纪元写回 cookies，使本次恢复自身的刷新不被误判为过期
    new_epoch = confirm_restore(user, confirmed_history, chatbot.get_list())
    chatbot.get_cookies()['conversation_epoch'] = new_epoch
    _drop_pending_restore(user)
    return chatbot, confirmed_history, True

@CatchException
def 对话历史存档(txt, llm_kwargs, plugin_kwargs, chatbot, history, system_prompt, user_request):
    """
    txt             输入栏用户输入的文本，例如需要翻译的一段话，再例如一个包含了待处理文件的路径
    llm_kwargs      gpt模型参数，如温度和top_p等，一般原样传递下去就行
    plugin_kwargs   插件模型的参数，暂时没有用武之地
    chatbot         聊天显示框的句柄，用于显示给用户
    history         聊天历史，前情提要
    system_prompt   给gpt的静默提醒
    user_request    当前用户的请求信息（IP地址等）
    """
    file_name = plugin_kwargs.get("file_name", None)

    chatbot.append((None, f"[Local Message] {write_chat_to_file_legacy(chatbot, history, file_name)}，您可以调用下拉菜单中的“载入对话历史存档”还原当下的对话。"))
    try:
        chatbot.append((None, f"[Local Message] 正在尝试生成pdf以及word格式的对话存档，请稍等..."))
        yield from update_ui(chatbot=chatbot, history=history) # 刷新界面 # 由于请求需要一段时间，我们先及时地做一次界面更新
        lastmsg = f"[Local Message] {write_chat_to_file(chatbot, history, file_name)}。" \
              f"您可以调用下拉菜单中的“载入对话历史会话”还原当下的对话，请注意，目前只支持html格式载入历史。" \
              f"当模型回答中存在表格，将提取表格内容存储为Excel的xlsx格式，如果你提供一些数据,然后输入指令要求模型帮你整理为表格" \
              f"（如“请帮我将下面的数据整理为表格：”），再利用此插件就可以获取到Excel表格。"
        yield from update_ui_latest_msg(lastmsg, chatbot, history) # 刷新界面 # 由于请求需要一段时间，我们先及时地做一次界面更新
    except Exception as e:
        logger.exception(f"已完成对话存档（pdf和word格式的对话存档生成未成功）。{str(e)}")
        lastmsg = "已完成对话存档（pdf和word格式的对话存档生成未成功）。"
        yield from update_ui_latest_msg(lastmsg, chatbot, history) # 刷新界面 # 由于请求需要一段时间，我们先及时地做一次界面更新
    return

class Conversation_To_File_Wrap(GptAcademicPluginTemplate):
    def __init__(self):
        """
        请注意`execute`会执行在不同的线程中，因此您在定义和使用类变量时，应当慎之又慎！
        """
        pass

    def define_arg_selection_menu(self):
        """
        定义插件的二级选项菜单

        第一个参数，名称`file_name`，参数`type`声明这是一个文本框，文本框上方显示`title`，文本框内部显示`description`，`default_value`为默认值；
        """
        gui_definition = {
            "file_name": ArgProperty(title="保存文件名", description="输入对话存档文件名，留空则使用时间作为文件名", default_value="", type="string").model_dump_json(), # 主输入，自动从输入框同步
        }
        return gui_definition

    def execute(txt, llm_kwargs, plugin_kwargs, chatbot, history, system_prompt, user_request):
        """
        执行插件
        """
        yield from 对话历史存档(txt, llm_kwargs, plugin_kwargs, chatbot, history, system_prompt, user_request)





def hide_cwd(str):
    import os
    current_path = os.getcwd()
    replace_path = "."
    return str.replace(current_path, replace_path)

@CatchException
def 载入对话历史存档(txt, llm_kwargs, plugin_kwargs, chatbot, history, system_prompt, user_request):
    """
    txt             输入栏用户输入的文本，例如需要翻译的一段话，再例如一个包含了待处理文件的路径
    llm_kwargs      gpt模型参数，如温度和top_p等，一般原样传递下去就行
    plugin_kwargs   插件模型的参数，暂时没有用武之地
    chatbot         聊天显示框的句柄，用于显示给用户
    history         聊天历史，前情提要
    system_prompt   给gpt的静默提醒
    user_request    当前用户的请求信息（IP地址等）
    """
    txt_strip = (txt or "").strip()

    # 第二阶段：确认 / 取消 恢复
    if txt_strip in CONFIRM_RESTORE_KEYWORDS:
        chatbot, history, restored = confirm_archive_restore(chatbot, history)
        yield from update_ui(chatbot=chatbot, history=history) # 刷新界面
        return
    if txt_strip in CANCEL_RESTORE_KEYWORDS:
        _drop_pending_restore(get_user(chatbot))
        chatbot.append([None, "[Local Message] 已取消载入对话存档，当前对话未被修改。"])
        yield from update_ui(chatbot=chatbot, history=history) # 刷新界面
        return

    # 第一阶段：解析存档并生成可审阅预览（此阶段不改变原有对话历史）
    from crazy_functions.crazy_utils import get_files_from_everything
    success, file_manifest, _ = get_files_from_everything(txt, type='.html')

    if not success:
        if txt == "": txt = '空空如也的输入栏'
        import glob
        local_history = "<br/>".join([
            "`"+hide_cwd(f)+f" ({gen_file_preview(f)})"+"`"
            for f in glob.glob(
                f'{get_log_folder(get_user(chatbot), plugin_name="chat_history")}/**/{f_prefix}*.html',
                recursive=True
            )])
        chatbot.append([f"正在查找对话历史文件（html格式）: {txt}", f"找不到任何html文件: {txt}。但本地存储了以下历史文件，您可以将任意一个文件路径粘贴到输入区，然后重试：<br/>{local_history}"])
        yield from update_ui(chatbot=chatbot, history=history) # 刷新界面
        return

    try:
        preview_archive_restore(chatbot, file_manifest[0])
        yield from update_ui(chatbot=chatbot, history=history) # 刷新界面
    except ChatArchiveCorrupted as e:
        # 损坏存档：仅在界面提示，当前对话与历史保持原样
        chatbot.append([f"载入对话历史文件", f"[Local Message] 对话历史文件损坏：{e}\n\n当前对话未被修改。"])
        yield from update_ui(chatbot=chatbot, history=history) # 刷新界面
        return
    except Exception as e:
        chatbot.append([f"载入对话历史文件", f"[Local Message] 对话历史文件损坏！（{e}）\n\n当前对话未被修改。"])
        yield from update_ui(chatbot=chatbot, history=history) # 刷新界面
        return

@CatchException
def 删除所有本地对话历史记录(txt, llm_kwargs, plugin_kwargs, chatbot, history, system_prompt, user_request):
    """
    txt             输入栏用户输入的文本，例如需要翻译的一段话，再例如一个包含了待处理文件的路径
    llm_kwargs      gpt模型参数，如温度和top_p等，一般原样传递下去就行
    plugin_kwargs   插件模型的参数，暂时没有用武之地
    chatbot         聊天显示框的句柄，用于显示给用户
    history         聊天历史，前情提要
    system_prompt   给gpt的静默提醒
    user_request    当前用户的请求信息（IP地址等）
    """

    import glob, os
    local_history = "<br/>".join([
        "`"+hide_cwd(f)+"`"
        for f in glob.glob(
            f'{get_log_folder(get_user(chatbot), plugin_name="chat_history")}/**/{f_prefix}*.html', recursive=True
        )])
    for f in glob.glob(f'{get_log_folder(get_user(chatbot), plugin_name="chat_history")}/**/{f_prefix}*.html', recursive=True):
        os.remove(f)
    chatbot.append([f"删除所有历史对话文件", f"已删除<br/>{local_history}"])
    yield from update_ui(chatbot=chatbot, history=history) # 刷新界面
    return
