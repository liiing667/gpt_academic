"""
对话存档恢复（restore）的共享逻辑。

本模块负责：
1. 把扁平的对话历史（[问, 答, 问, 答, ...]）解释为 角色(role) + 轮次(turn) 的可审阅结构；
2. 检测并修复异常轮次（空用户轮次、空助手回复、缺失问答片段等），修复过程全部留痕、可审阅；
3. 解析 HTML 对话存档（纯解析函数，不修改任何当前对话状态，确认前不改变原有对话）；
4. 生成供模型请求使用的“回显”消息序列（系统角色 + 修复后的历史轮次），
   保证恢复、后续模型请求和重新存档使用同一份确认历史。

注意：本模块刻意不依赖 gradio / bs4 等第三方库，以便独立测试与在任意上下文中复用。
"""

import hashlib
from dataclasses import dataclass, field
from html.parser import HTMLParser

# 空用户轮次修复占位符：空用户轮次如果直接进入模型请求，
# 旧逻辑会把该轮的助手内容覆盖到前一条消息上（第一条就是系统消息），因此必须修复。
EMPTY_USER_TURN_PLACEHOLDER = "（空用户轮次，恢复存档时自动修复占位）"
EMPTY_ASSISTANT_TURN_PLACEHOLDER = "（缺失的助手回复，恢复存档时自动修复占位）"

ROLE_USER = "user"
ROLE_ASSISTANT = "assistant"


class ChatArchiveCorrupted(Exception):
    """对话存档损坏（无法解析出任何对话结构）。"""


@dataclass
class Turn:
    """一轮对话（一个角色的一条消息）。"""

    index: int            # 轮次编号（从 0 开始，一对 user/assistant 为两轮）
    role: str             # "user" 或 "assistant"
    content: str          # 当前内容（若被修复，则为修复后的内容）
    original: str         # 原始内容（永远保留，用于审阅对照）
    anomalies: list = field(default_factory=list)  # 该轮检测到的异常描述
    repaired: bool = False                         # 是否被修复过

    def brief(self, limit=40):
        text = (self.content or "").replace("\n", " ")
        return text[:limit] + ("..." if len(text) > limit else "")


def interpret_history(history):
    """
    把扁平历史 [问, 答, 问, 答, ...] 解释为带角色的轮次列表（仅解释，不修复）。

    返回 List[Turn]。奇数个条目时，最后一个条目构成“缺失问答片段”的异常轮次。
    """
    turns = []
    entries = ["" if h is None else str(h) for h in (history or [])]
    for i, entry in enumerate(entries):
        role = ROLE_USER if i % 2 == 0 else ROLE_ASSISTANT
        turn = Turn(index=i, role=role, content=entry, original=entry)
        if role == ROLE_USER and entry.strip() == "":
            turn.anomalies.append("空用户轮次：该轮用户内容为空")
        if role == ROLE_ASSISTANT and entry.strip() == "":
            turn.anomalies.append("空助手回复：该轮助手内容为空")
        turns.append(turn)
    if len(turns) % 2 == 1:
        turns[-1].anomalies.append("缺失问答片段：该轮缺少配对的%s内容" %
                                   ("助手" if turns[-1].role == ROLE_USER else "用户"))
    return turns


def repair_turns(turns):
    """
    修复异常轮次（原地修复并返回同一列表）：
    - 空用户轮次     -> 以 EMPTY_USER_TURN_PLACEHOLDER 占位；
    - 空助手回复     -> 以 EMPTY_ASSISTANT_TURN_PLACEHOLDER 占位；
    - 缺失问答片段   -> 保留该轮并标记（其配对缺失已在 interpret 阶段记录）。

    所有修复都会写入 turn.anomalies / turn.repaired，原始内容保留在 turn.original。
    """
    for turn in turns:
        if turn.role == ROLE_USER and turn.content.strip() == "":
            turn.content = EMPTY_USER_TURN_PLACEHOLDER
            turn.repaired = True
            turn.anomalies.append("已修复：以占位符填充空用户轮次")
        elif turn.role == ROLE_ASSISTANT and turn.content.strip() == "":
            turn.content = EMPTY_ASSISTANT_TURN_PLACEHOLDER
            turn.repaired = True
            turn.anomalies.append("已修复：以占位符填充空助手回复")
    return turns


def turns_to_history(turns):
    """把轮次列表还原为扁平历史 [问, 答, ...]。"""
    return [t.content for t in turns]


def repair_or_drop_empty_user_turn(answer_content, timeout_bot_msg=""):
    """
    模型请求组装时的空用户轮次修复策略（供各 LLM bridge 调用）：

    - 助手内容为空或为超时消息 -> 该轮没有任何信息，返回 None（丢弃该轮）；
    - 否则返回 (占位用户内容, 助手内容)，作为正常的一轮追加到消息列表。

    注意：绝不允许把助手内容覆盖到前一条消息上（前一条可能是系统消息）。
    """
    if answer_content == "" or answer_content == timeout_bot_msg:
        return None
    return EMPTY_USER_TURN_PLACEHOLDER, answer_content


def sanitize_history_pairs(history, timeout_bot_msg=""):
    """
    把扁平历史清洗为 [(role, content), ...] 的模型消息对，规则与修复后的存档一致：
    - 跳过空助手回复与超时回复；
    - 空用户轮次以占位符修复（而不是覆盖前一条消息）。
    """
    pairs = []
    entries = ["" if h is None else str(h) for h in (history or [])]
    conversation_cnt = len(entries) // 2
    for index in range(0, 2 * conversation_cnt, 2):
        user_content = entries[index]
        answer_content = entries[index + 1]
        if user_content != "":
            if answer_content == "" or answer_content == timeout_bot_msg:
                continue
            pairs.append((ROLE_USER, user_content))
            pairs.append((ROLE_ASSISTANT, answer_content))
        else:
            repaired = repair_or_drop_empty_user_turn(answer_content, timeout_bot_msg)
            if repaired is None:
                continue
            pairs.append((ROLE_USER, repaired[0]))
            pairs.append((ROLE_ASSISTANT, repaired[1]))
    return pairs


def build_llm_message_echo(system_prompt, history, inputs=None, timeout_bot_msg=""):
    """
    生成一次模型请求的消息“回显”（与修复后的 generate_payload 非多模态分支等价）：
    系统角色永远位于第一条且内容不会被历史轮次覆盖。

    返回 [{"role": ..., "content": ...}, ...]，可用于本地核对系统角色与原始历史。
    """
    messages = [{"role": "system", "content": system_prompt}]
    for role, content in sanitize_history_pairs(history, timeout_bot_msg):
        messages.append({"role": role, "content": content})
    if inputs is not None:
        messages.append({"role": "user", "content": inputs})
    return messages


# ---------------------------------------------------------------------------
# HTML 存档解析（纯解析，无副作用）
# ---------------------------------------------------------------------------

class _ArchiveHTMLParser(HTMLParser):
    """
    解析 GPT-Academic 对话存档 HTML：
    - div.QaBox > div.Question / div.Answer  -> 展示轮次（原始展示内容）
    - div.historyBox > div.entry             -> 上下文历史条目
    """

    CAPTURE_CLASSES = ("Question", "Answer", "entry")

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.div_stack = []          # 已打开的 div 的 class 名栈
        self.capture = None          # 当前捕获目标 {"class":..., "buf": [...]}
        self.qa_boxes = []           # [{"Question":..., "Answer":...}]
        self.history_entries = []    # [str, ...]
        self._cur_qa = None

    def handle_starttag(self, tag, attrs):
        if tag != "div":
            return
        attrs = dict(attrs)
        cls = (attrs.get("class") or "").split()
        cls = cls[0] if cls else ""
        self.div_stack.append(cls)
        if cls == "QaBox":
            self._cur_qa = {"Question": "", "Answer": ""}
        if cls in self.CAPTURE_CLASSES and self.capture is None:
            self.capture = {"class": cls, "buf": []}

    def handle_endtag(self, tag):
        if tag != "div" or not self.div_stack:
            return
        cls = self.div_stack.pop()
        if self.capture is not None and self.capture["class"] == cls:
            text = "".join(self.capture["buf"])
            if cls == "entry":
                self.history_entries.append(text)
            elif self._cur_qa is not None:
                self._cur_qa[cls] = text
            self.capture = None
        if cls == "QaBox" and self._cur_qa is not None:
            self.qa_boxes.append(self._cur_qa)
            self._cur_qa = None

    def handle_data(self, data):
        if self.capture is not None:
            self.capture["buf"].append(data)


@dataclass
class ArchiveInterpretation:
    """一份对话存档的可审阅解释：角色 + 轮次 + 异常 + 修复方案。"""

    source_file: str
    file_hash: str
    display_pairs: list   # 原始展示内容 [[question, answer], ...]，恢复时原样展示
    turns: list           # List[Turn]，由历史条目解释而来（含修复）
    anomalies: list       # 汇总异常描述 ["第N轮 ...", ...]

    def repaired_history(self):
        """确认后使用的同一份历史（修复后的扁平列表）。"""
        return turns_to_history(self.turns)

    def report_markdown(self, brief_limit=40):
        """生成可审阅的 角色/轮次/异常/修复 报告（Markdown）。"""
        lines = []
        lines.append("#### 对话存档恢复预览（确认前不会改变当前对话）")
        lines.append("")
        lines.append(f"- 存档文件：`{self.source_file}`")
        lines.append(f"- 文件指纹（SHA1）：`{self.file_hash}`")
        lines.append(f"- 展示轮次（QaBox）：{len(self.display_pairs)} 条；"
                     f"上下文轮次（history）：{len(self.turns)} 条")
        lines.append("")
        lines.append("| 轮次 | 角色 | 内容摘要 | 状态 |")
        lines.append("| --- | --- | --- | --- |")
        for t in self.turns:
            status = "正常"
            if t.repaired:
                status = "已修复"
            elif t.anomalies:
                status = "异常"
            brief = t.brief(brief_limit).replace("|", "\\|")
            lines.append(f"| {t.index} | {t.role} | {brief} | {status} |")
        if self.anomalies:
            lines.append("")
            lines.append("异常轮次与修复方案：")
            for i, a in enumerate(self.anomalies, 1):
                lines.append(f"{i}. {a}")
        else:
            lines.append("")
            lines.append("未检测到异常轮次。")
        return "\n".join(lines)


def _sha1_of_file(file_name):
    with open(file_name, "rb") as f:
        return hashlib.sha1(f.read()).hexdigest()


def parse_chat_archive(file_name):
    """
    解析对话存档 HTML，返回 ArchiveInterpretation（纯函数，不修改任何对话状态）。

    - 展示内容（QaBox）原样保留，用于恢复时的界面展示；
    - 上下文历史（historyBox）被解释为角色轮次，异常轮次就地修复并留痕；
    - 若存档中既无展示轮次也无历史条目，判定为损坏，抛出 ChatArchiveCorrupted。
    """
    try:
        with open(file_name, "r", encoding="utf8") as f:
            file_content = f.read()
    except Exception as e:
        raise ChatArchiveCorrupted(f"无法读取存档文件：{e}")

    parser = _ArchiveHTMLParser()
    try:
        parser.feed(file_content)
        parser.close()
    except Exception as e:
        raise ChatArchiveCorrupted(f"存档 HTML 解析失败：{e}")

    display_pairs = [[qa["Question"], qa["Answer"]] for qa in parser.qa_boxes]
    history_entries = parser.history_entries

    if not display_pairs and not history_entries:
        raise ChatArchiveCorrupted("存档中未找到任何问答片段（QaBox）或上下文条目（historyBox）")

    turns = repair_turns(interpret_history(history_entries))
    anomalies = []
    for t in turns:
        for a in t.anomalies:
            anomalies.append(f"第{t.index}轮（{t.role}）：{a}")
    if len(display_pairs) * 2 != len(turns):
        anomalies.append(
            f"展示轮次（{len(display_pairs)}）与上下文轮次对（{len(turns) // 2}）不一致，"
            "恢复时将以上下文历史为准、展示内容原样保留")

    return ArchiveInterpretation(
        source_file=file_name,
        file_hash=_sha1_of_file(file_name),
        display_pairs=display_pairs,
        turns=turns,
        anomalies=anomalies,
    )
