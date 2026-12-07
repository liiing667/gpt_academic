# -*- coding: utf-8 -*-
"""
对话存档恢复（restore）验收测试：

1. 实际打开历史存档预览，修复空用户轮次后恢复；
2. 导入缺少问答片段的坏存档，当前对话不被清空或部分替换；
3. 从当前对话和本地模型回显查看系统角色与原历史（系统消息不被覆盖）；
4. 恢复、后续模型请求和重新存档使用同一份确认历史；
5. 恢复前发出的旧请求晚到时，不能写进刚恢复的对话。
"""

import os
import sys

def validate_path():
    root_dir_assume = os.path.abspath(os.path.dirname(__file__) + "/..")
    os.chdir(root_dir_assume)
    sys.path.append(root_dir_assume)

validate_path()  # validate path so you can run from base directory

import json
import types
import tempfile
from unittest.mock import MagicMock

# 日志目录重定向到临时目录（必须在导入项目模块之前设置）
_TMP_LOG = tempfile.mkdtemp(prefix="gpt_academic_restore_test_")
os.environ["GPT_ACADEMIC_PATH_LOGGING"] = _TMP_LOG


def _install_stub_modules():
    """测试环境缺少 gradio/loguru/markdown 等第三方依赖，这里仅做导入桩，不影响被测逻辑。"""
    def stub(name):
        if name in sys.modules:
            return
        m = types.ModuleType(name)
        m.__getattr__ = lambda attr: MagicMock()
        m.__path__ = []
        sys.modules[name] = m
    for name in [
        "gradio", "loguru", "markdown",
        "pymdownx", "pymdownx.superfences",
        "latex2mathml", "latex2mathml.converter",
        "pydantic",
    ]:
        stub(name)


_install_stub_modules()

from toolbox import ChatBotWithCookies, update_ui  # noqa: E402
from crazy_functions.Conversation_To_File import (  # noqa: E402
    write_chat_to_file_legacy,
    载入对话历史存档,
)
from shared_utils.conversation_restore import (  # noqa: E402
    parse_chat_archive,
    build_llm_message_echo,
    ChatArchiveCorrupted,
    EMPTY_USER_TURN_PLACEHOLDER,
)
from shared_utils import conversation_state  # noqa: E402


def _make_chatbot(user):
    cookies = {"user_name": user, "api_key": "", "llm_model": "gpt-3.5-turbo"}
    return ChatBotWithCookies(cookies)


def _run_plugin(txt, chatbot, history):
    """运行“载入对话历史存档”插件并收集全部界面输出。"""
    gen = 载入对话历史存档(txt, {}, {}, chatbot, history, "", None)
    return list(gen)


# ---------------------------------------------------------------------------
# 1. 实际打开历史存档预览 -> 修复空用户轮次 -> 确认恢复 -> 重新存档并重开核对
# ---------------------------------------------------------------------------

def test_01_preview_repair_restore_and_rearchive():
    user = "tester_restore"
    conversation_state._reset_for_testing()

    # 构造一段包含“空用户轮次”的对话，并实际写成存档文件
    chatbot = _make_chatbot(user)
    chatbot.append(["问题一", "回答一"])
    chatbot.append(["", "空用户轮次的回答"])
    chatbot.append(["问题三", "回答三"])
    history = ["问题一", "回答一", "", "空用户轮次的回答", "问题三", "回答三"]
    msg = write_chat_to_file_legacy(chatbot, history, file_name="测试存档A")
    archive_fp = msg.replace("对话历史写入：", "")
    assert os.path.exists(archive_fp)

    # 预览：角色与轮次解释可审阅，原始展示内容保留，空用户轮次被标记并修复
    interp = parse_chat_archive(archive_fp)
    assert interp.display_pairs == [
        ["问题一", "回答一"], ["", "空用户轮次的回答"], ["问题三", "回答三"],
    ], "原始展示内容必须原样保留"
    report = interp.report_markdown()
    assert "空用户轮次" in report and "已修复" in report
    repaired = interp.repaired_history()
    assert repaired[2] == EMPTY_USER_TURN_PLACEHOLDER
    assert repaired[0] == "问题一" and repaired[5] == "回答三"

    # 通过插件入口预览：确认前不改变原有对话
    cur_chatbot = _make_chatbot(user)
    cur_chatbot.append(["现有问题", "现有回答"])
    cur_history = ["现有问题", "现有回答"]
    _run_plugin(archive_fp, cur_chatbot, cur_history)
    assert cur_history == ["现有问题", "现有回答"], "确认前不得改变原有对话历史"
    assert cur_chatbot[0] == ["现有问题", "现有回答"], "确认前不得清空原有对话"
    assert "对话存档恢复预览" in cur_chatbot[-1][1]
    assert "空用户轮次" in cur_chatbot[-1][1]

    # 确认恢复：展示内容原样恢复，历史为修复后的同一份确认历史
    outs = _run_plugin("确认载入", cur_chatbot, cur_history)
    assert cur_chatbot[0] == ["问题一", "回答一"]
    assert cur_chatbot[1] == ["", "空用户轮次的回答"], "恢复后的展示内容保持原始样子"
    restored_history = json.loads(outs[-1][2])
    assert restored_history == repaired, "恢复使用的历史必须等于预览时确认的历史"
    confirmed = conversation_state.get_confirmed_state(user)
    assert confirmed["history"] == restored_history, "登记的确认历史必须与恢复历史一致"
    assert cur_chatbot.get_cookies()["conversation_epoch"] == confirmed["epoch"]

    # 重新存档并重开核对：内容应与确认历史完全一致
    msg2 = write_chat_to_file_legacy(cur_chatbot, restored_history, file_name="测试存档A-重存")
    archive_fp2 = msg2.replace("对话历史写入：", "")
    interp2 = parse_chat_archive(archive_fp2)
    assert interp2.repaired_history() == restored_history, "重新存档后重开，历史必须一致"
    assert interp2.display_pairs[:3] == interp.display_pairs, "重新存档后重开，展示内容必须一致"


# ---------------------------------------------------------------------------
# 2. 损坏/缺片段存档：载入失败时，原对话不被清空或部分替换
# ---------------------------------------------------------------------------

def test_02_corrupted_archive_keeps_current_conversation():
    user = "tester_corrupt"
    conversation_state._reset_for_testing()

    # 完全损坏的存档（没有任何问答片段与上下文条目）
    bad_fp = os.path.join(_TMP_LOG, "完全损坏存档.html")
    with open(bad_fp, "w", encoding="utf8") as f:
        f.write("<html><body><p>这不是有效的对话存档</p></body></html>")
    try:
        parse_chat_archive(bad_fp)
        raise AssertionError("完全损坏的存档应当抛出 ChatArchiveCorrupted")
    except ChatArchiveCorrupted:
        pass

    chatbot = _make_chatbot(user)
    chatbot.append(["现有问题", "现有回答"])
    history = ["现有问题", "现有回答"]
    _run_plugin(bad_fp, chatbot, history)
    assert chatbot[0] == ["现有问题", "现有回答"], "损坏存档载入失败不得清空原对话"
    assert "损坏" in chatbot[-1][1]
    assert history == ["现有问题", "现有回答"], "损坏存档载入失败不得替换原历史"

    # 缺少问答片段的存档（只有问题、没有回答，也没有上下文条目）：
    # 可解析但存在异常轮次，预览中必须给出可审阅说明，且确认前不改变当前对话
    partial_fp = os.path.join(_TMP_LOG, "缺少问答片段存档.html")
    with open(partial_fp, "w", encoding="utf8") as f:
        f.write(
            '<html><body><div class="QaBox">'
            '<div class="Question">只有问题没有回答</div>'
            "</div></body></html>"
        )
    interp = parse_chat_archive(partial_fp)
    assert interp.display_pairs == [["只有问题没有回答", ""]]
    assert len(interp.anomalies) > 0, "缺少问答片段必须被记录为异常"
    chatbot2 = _make_chatbot(user)
    chatbot2.append(["现有问题", "现有回答"])
    history2 = ["现有问题", "现有回答"]
    _run_plugin(partial_fp, chatbot2, history2)
    assert history2 == ["现有问题", "现有回答"]
    assert chatbot2[0] == ["现有问题", "现有回答"]
    assert "对话存档恢复预览" in chatbot2[-1][1]

    # 上下文条目为奇数（缺失配对的问答片段）：异常轮次可修复、可审阅
    odd_history = ["问题一", "回答一", "落单的问题"]
    odd_chatbot = _make_chatbot(user)
    odd_chatbot.append(["问题一", "回答一"])
    odd_chatbot.append(["落单的问题", ""])
    msg = write_chat_to_file_legacy(odd_chatbot, odd_history, file_name="奇数条目存档")
    odd_fp = msg.replace("对话历史写入：", "")
    interp3 = parse_chat_archive(odd_fp)
    assert any("缺失问答片段" in a for a in interp3.anomalies)
    turns = interp3.turns
    assert turns[-1].role == "user" and turns[-1].original == "落单的问题"


# ---------------------------------------------------------------------------
# 3. 本地模型回显：系统角色与原历史（空用户轮次不得覆盖系统消息）
# ---------------------------------------------------------------------------

def test_03_system_role_survives_empty_user_turn_in_echo():
    history = ["", "空用户轮次后的助手回答", "问题二", "回答二"]
    messages = build_llm_message_echo("系统提示词ABC", history, inputs="现在的问题")
    assert messages[0] == {"role": "system", "content": "系统提示词ABC"}, \
        "空用户轮次后的助手内容不得覆盖系统消息"
    assert messages[1] == {"role": "user", "content": EMPTY_USER_TURN_PLACEHOLDER}
    assert messages[2] == {"role": "assistant", "content": "空用户轮次后的助手回答"}
    assert messages[3] == {"role": "user", "content": "问题二"}
    assert messages[4] == {"role": "assistant", "content": "回答二"}
    assert messages[-1] == {"role": "user", "content": "现在的问题"}


def test_04_generate_payload_keeps_system_message():
    """用真实的 bridge_chatgpt.generate_payload 回显一次模型请求，核对系统角色与原历史。"""
    import importlib

    fake_toolbox = types.ModuleType("toolbox")
    fake_toolbox.get_conf = lambda *a: [None, [], 30, 2, "", {}]
    fake_toolbox.update_ui = lambda **k: iter([])
    fake_toolbox.is_any_api_key = lambda k: True
    fake_toolbox.select_api_key = lambda k, m: "sk-test"
    fake_toolbox.what_keys = lambda k: ""
    fake_toolbox.clip_history = lambda *a, **k: []
    fake_toolbox.trimmed_format_exc = lambda: ""
    fake_toolbox.is_the_upload_folder = lambda p: False
    fake_toolbox.read_one_api_model_name = lambda m: m
    fake_toolbox.log_chat = lambda *a, **k: None
    fake_toolbox.ChatBotWithCookies = object
    fake_toolbox.have_any_recent_upload_image_files = lambda c: []
    fake_toolbox.encode_image = lambda p: ""

    fake_bridge_all = types.ModuleType("request_llms.bridge_all")
    fake_bridge_all.model_info = {"gpt-3.5-turbo": {}}

    saved = {k: sys.modules.get(k) for k in ("toolbox", "request_llms.bridge_all")}
    sys.modules["toolbox"] = fake_toolbox
    sys.modules["request_llms.bridge_all"] = fake_bridge_all
    sys.modules.pop("request_llms.bridge_chatgpt", None)
    try:
        bridge = importlib.import_module("request_llms.bridge_chatgpt")
        history = ["", "空用户轮次后的助手回答", "问题二", "回答二"]
        headers, payload = bridge.generate_payload(
            inputs="现在的问题",
            llm_kwargs={"api_key": "sk-test", "llm_model": "gpt-3.5-turbo",
                        "temperature": 1.0, "top_p": 1.0},
            history=history,
            system_prompt="系统提示词ABC",
        )
        messages = payload["messages"]
        assert messages[0] == {"role": "system", "content": "系统提示词ABC"}, \
            "恢复旧对话后再发送，空用户轮次后的助手内容不得覆盖系统消息"
        assert messages[1] == {"role": "user", "content": EMPTY_USER_TURN_PLACEHOLDER}
        assert messages[2] == {"role": "assistant", "content": "空用户轮次后的助手回答"}
        assert messages[3] == {"role": "user", "content": "问题二"}
        assert messages[4] == {"role": "assistant", "content": "回答二"}
        assert messages[-1] == {"role": "user", "content": "现在的问题"}
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
        sys.modules.pop("request_llms.bridge_chatgpt", None)


def test_05_all_bridges_no_longer_overwrite_previous_message():
    """所有 LLM bridge 不得再出现“用助手内容覆盖前一条消息”的写法。"""
    import glob
    pattern_files = glob.glob("request_llms/*.py")
    offenders = []
    for fp in pattern_files:
        with open(fp, "r", encoding="utf8") as f:
            src = f.read()
        if "messages[-1]['content'] = what_gpt_answer" in src or \
           'messages[-1]["content"] = what_gpt_answer' in src or \
           "messages[-1]['content'][0]['text'] = what_gpt_answer" in src:
            offenders.append(fp)
    assert offenders == [], f"仍存在覆盖前一条消息的 bridge: {offenders}"


# ---------------------------------------------------------------------------
# 4. 迟到旧请求拦截：恢复前发出的请求晚到，不能写进刚恢复的对话
# ---------------------------------------------------------------------------

def test_06_late_old_request_cannot_write_restored_conversation():
    user = "tester_epoch"
    conversation_state._reset_for_testing()
    try:
        os.remove(os.path.join(_TMP_LOG, user, "conversation_state.json"))
    except OSError:
        pass

    e1 = conversation_state.begin_request(user)          # 旧请求发起时的纪元
    e2 = conversation_state.confirm_restore(             # 确认恢复：纪元推进
        user, ["确认问题", "确认回答"], [["确认问题", "确认回答"]])
    assert e2 == e1 + 1

    # 旧请求晚到：写回被拦截，只能写回确认历史
    resolved, stale = conversation_state.resolve_ui_update(user, e1, ["旧请求问题", "旧请求回答"])
    assert stale and resolved == ["确认问题", "确认回答"]

    # 恢复后的新请求：正常写回
    resolved2, stale2 = conversation_state.resolve_ui_update(user, e2, ["新问题", "新回答"])
    assert not stale2 and resolved2 == ["新问题", "新回答"]

    # update_ui 层面：旧请求的写回被替换为确认历史，且不向前端推送过期对话显示
    chatbot = _make_chatbot(user)
    chatbot.get_cookies()["conversation_epoch"] = e1
    chatbot.append(["旧请求问题", "旧请求回答"])
    cookies_out, chatbot_out, json_history, msg = next(update_ui(chatbot, ["旧请求问题", "旧请求回答"]))
    assert json.loads(json_history) == ["确认问题", "确认回答"]
    assert "拦截" in msg
    assert cookies_out["history"] == ["确认问题", "确认回答"]


if __name__ == "__main__":
    test_01_preview_repair_restore_and_rearchive()
    test_02_corrupted_archive_keeps_current_conversation()
    test_03_system_role_survives_empty_user_turn_in_echo()
    test_04_generate_payload_keeps_system_message()
    test_05_all_bridges_no_longer_overwrite_previous_message()
    test_06_late_old_request_cannot_write_restored_conversation()
    print("全部通过")
