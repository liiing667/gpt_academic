"""
对话状态（纪元 epoch / 确认历史）注册表。

用途：
- 每次“确认恢复对话存档”时，该用户的对话纪元（epoch）递增，
  并把确认后的历史快照登记为唯一有效的对话历史；
- 恢复之前发出的旧请求如果晚到（在恢复完成后才写回界面），
  依据其携带的纪元识别为过期请求，丢弃其写回的历史，
  避免污染刚恢复的对话；
- 恢复、后续模型请求和重新存档因此始终使用同一份确认历史。

本模块不依赖 gradio 等第三方库；状态保存在内存中，并持久化到用户日志目录，
以便进程重启后纪元仍然单调。
"""

import json
import os
import threading

_lock = threading.Lock()
_registry = {}  # user -> {"epoch": int, "history": [...], "chatbot": [...]}


def _log_folder(user):
    """用户日志目录（与 toolbox.get_log_folder(user, plugin_name=None) 一致）。"""
    try:
        from shared_utils.config_loader import get_conf
        base = get_conf("PATH_LOGGING")
    except Exception:
        base = "gpt_log"
    path = os.path.join(base, user)
    os.makedirs(path, exist_ok=True)
    return path


def _state_file(user):
    return os.path.join(_log_folder(user), "conversation_state.json")


def _load_locked(user):
    if user in _registry:
        return _registry[user]
    state = {"epoch": 0, "history": None, "chatbot": None}
    try:
        with open(_state_file(user), "r", encoding="utf8") as f:
            disk = json.load(f)
        state["epoch"] = int(disk.get("epoch", 0))
        state["history"] = disk.get("history", None)
        state["chatbot"] = disk.get("chatbot", None)
    except Exception:
        pass
    _registry[user] = state
    return state


def _save_locked(user):
    try:
        with open(_state_file(user), "w", encoding="utf8") as f:
            json.dump(_registry[user], f, ensure_ascii=False)
    except Exception:
        pass  # 持久化失败不影响内存中的纪元判断


def begin_request(user):
    """
    一个请求开始时调用，返回该请求应当携带的对话纪元。
    """
    with _lock:
        return _load_locked(user)["epoch"]


def confirm_restore(user, history, chatbot_pairs=None):
    """
    确认恢复对话：纪元 +1，并登记确认后的历史快照（同一份确认历史）。

    返回新的纪元，调用方应把它写入本次请求的 cookies，
    使本次恢复操作自身的界面刷新不被判定为过期。
    """
    with _lock:
        state = _load_locked(user)
        state["epoch"] += 1
        state["history"] = list(history)
        state["chatbot"] = [list(p) for p in chatbot_pairs] if chatbot_pairs is not None else None
        _save_locked(user)
        return state["epoch"]


def get_confirmed_state(user):
    """读取当前确认状态 {"epoch", "history", "chatbot"}。"""
    with _lock:
        state = _load_locked(user)
        return {
            "epoch": state["epoch"],
            "history": list(state["history"]) if state["history"] is not None else None,
            "chatbot": state["chatbot"],
        }


def is_stale(user, request_epoch):
    """判断携带 request_epoch 的请求是否已经过期。"""
    if request_epoch is None:
        return False
    with _lock:
        return _load_locked(user)["epoch"] != request_epoch


def resolve_ui_update(user, request_epoch, history):
    """
    update_ui 写回前的裁决：

    - 请求未过期 -> 返回 (原 history, False)，正常写回；
    - 请求已过期（恢复之后晚到的旧请求）-> 返回 (确认历史快照, True)，
      调用方应写回确认快照而不是旧请求的历史，且不应改动对话显示。
    """
    if request_epoch is None:
        return history, False
    with _lock:
        state = _load_locked(user)
        if state["epoch"] == request_epoch:
            return history, False
        confirmed = state["history"]
        if confirmed is None:
            return history, False
        return list(confirmed), True


def _reset_for_testing():
    """仅用于测试：清空内存注册表（不影响磁盘文件）。"""
    with _lock:
        _registry.clear()
