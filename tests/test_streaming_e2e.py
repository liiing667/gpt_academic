"""End-to-end streaming tests against a scripted local streaming model.

These tests drive the *real* model bridge code (``request_llms.bridge_chatgpt``)
through the *real* ``requests`` streaming pipeline.  A local in-process model
(``tests/_support/local_stream_model.py``) replays socket-like SSE byte
segments and can drop the connection mid code-fence with a genuine
``ChunkedEncodingError`` -- the same exception type production raises.

Coverage mirrors the task statement one-to-one:

1. ``data:`` with and without the optional space both decode to content.
2. Comment/keep-alive frames never become model text.
3. A code output is interrupted once; the bridge reconnects via Last-Event-ID,
   replays and completes while keeping the confirmed fragment intact.
4. The raw copyable answer never contains the temporary closing-fence repair;
   the rich-text preview does show a closed code block; formulas survive.
5. Reopening an HTML archive restores the true model text, not the preview
   patch; the completion/terminal status is reported correctly.
6. Error and ``[DONE]`` terminal events are interpreted per protocol.
"""

from __future__ import annotations

import os
import sys
import tempfile
import types
import unittest

# The offline stubs (loguru/markdown/gradio/...) must precede product imports.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "_support")))

from tests._support.local_stream_model import (  # noqa: E402
    LocalStreamModel,
    error_script,
    interrupted_code_scripts,
    mixed_space_script,
)

import request_llms.bridge_chatgpt as bridge  # noqa: E402
from shared_utils.advanced_markdown_format import (  # noqa: E402
    close_up_code_segment_during_stream,
    extract_raw_answer,
    format_io,
    markdown_convertion,
)
from shared_utils.streaming import StreamingReply  # noqa: E402
from toolbox import ChatBotWithCookies  # noqa: E402


MODEL_NAME = "gpt-local-stream"
ENDPOINT = "http://local-stream-model/v1/chat/completions"
API_KEY = "sk-" + "a" * 48


def _register_local_model():
    """Inject model_info without importing the heavyweight bridge_all."""

    module = types.ModuleType("request_llms.bridge_all")
    module.model_info = {MODEL_NAME: {"endpoint": ENDPOINT}}
    sys.modules["request_llms.bridge_all"] = module


def _llm_kwargs():
    return {
        "api_key": API_KEY,
        "llm_model": MODEL_NAME,
        "temperature": 0.5,
        "top_p": 1.0,
    }


class LocalStreamTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _register_local_model()

    def setUp(self):
        # Every test gets a fresh model and re-points the bridge's ``requests``
        # at it.  The bridge keeps calling ``requests.post`` exactly as in
        # production; only the transport endpoint is scripted.
        self.model = LocalStreamModel()
        self._original_post = bridge.requests.post
        bridge.requests.post = self.model.post

    def tearDown(self):
        bridge.requests.post = self._original_post

    # ------------------------------------------------------------------ #
    # 1. Mixed `data:` / `data: ` spacing and comment keep-alives
    # ------------------------------------------------------------------ #
    def test_mixed_spacing_and_comments_via_real_bridge(self):
        prefix, suffix = "Hello ", "world"
        self.model.add_script(mixed_space_script(prefix, suffix))

        result = bridge.predict_no_ui_long_connection(
            "hi", _llm_kwargs(), [], console_silence=True
        )

        self.assertEqual(str(result), "Hello world")
        state = result.stream_state
        self.assertEqual(state["status"], "complete")
        self.assertEqual(state["finish_reason"], "stop")
        self.assertEqual(state["last_event_id"], "3")
        self.assertEqual(state["unconfirmed_text"], "")
        # Exactly one POST: comments did not create content or extra calls.
        self.assertEqual(len(self.model.calls), 1)

    # ------------------------------------------------------------------ #
    # 2/3. Mid code-fence drop, fragment retention and reconnect resume
    # ------------------------------------------------------------------ #
    def test_code_output_interrupted_then_resumed_and_completed(self):
        full_answer = "```python\nprint('hi')\n```\n收尾文本"
        cut_at = len("```python\npr")
        before, after = interrupted_code_scripts(full_answer, cut_at)
        self.model.add_script(before)
        self.model.add_script(after)

        result = bridge.predict_no_ui_long_connection(
            "写一段代码", _llm_kwargs(), [], console_silence=True
        )

        # The bridge reconnected exactly once and replayed from the last id.
        self.assertEqual(self.model.resume_count, 1)
        self.assertEqual(self.model.calls[1]["last_event_id"], "10")
        self.assertEqual(
            self.model.calls[1]["headers"].get("Last-Event-ID"), "10"
        )
        # No duplication/loss: the reassembled answer is byte-exact.
        self.assertEqual(str(result), full_answer)
        self.assertEqual(result.stream_state["status"], "complete")
        self.assertEqual(result.stream_state["finish_reason"], "stop")

    def test_unrecoverable_drop_keeps_confirmed_fragment_and_status(self):
        # No replay script and no id the server could resume from: the bridge
        # must keep what was confirmed and report an interrupted lifecycle
        # instead of fabricating a completion.
        head = "```python\nprint('partial')"
        from tests._support.local_stream_model import sse_chunk, comment_frame

        self.model.add_script(
            [comment_frame(), sse_chunk(head, space=True), None]
        )
        result = bridge.predict_no_ui_long_connection(
            "写代码", _llm_kwargs(), [], console_silence=True
        )
        # Note: no ``id:`` field -> no safe replay -> one POST, fragment kept.
        self.assertEqual(len(self.model.calls), 1)
        self.assertEqual(result.stream_state["status"], "interrupted")
        self.assertEqual(result.stream_state["raw_text"], head)
        self.assertIsNone(result.stream_state["finish_reason"])

    # ------------------------------------------------------------------ #
    # 4. Terminal error event
    # ------------------------------------------------------------------ #
    def test_error_event_terminates_with_protocol_error(self):
        self.model.add_script(error_script())
        with self.assertRaises(RuntimeError) as ctx:
            bridge.predict_no_ui_long_connection(
                "hi", _llm_kwargs(), [], console_silence=True
            )
        self.assertIn("simulated upstream failure", str(ctx.exception))
        self.assertEqual(len(self.model.calls), 1)

    # ------------------------------------------------------------------ #
    # 5. UI predict path: history keeps raw text, preview adds the fence
    # ------------------------------------------------------------------ #
    def test_ui_path_keeps_raw_in_history_and_closes_fence_in_preview(self):
        full_answer = "```python\nprint('hi')\n```\n公式：$E=mc^2$"
        cut_at = len("```python\nprint('h")
        before, after = interrupted_code_scripts(full_answer, cut_at)
        self.model.add_script(before)
        self.model.add_script(after)

        chatbot = ChatBotWithCookies({"api_key": API_KEY})
        history: list = []
        outputs = list(
            bridge.predict(
                "写代码并给公式",
                _llm_kwargs(),
                {},
                chatbot,
                history,
                stream=True,
            )
        )
        self.assertTrue(outputs)  # UI updates were yielded

        # history (the durable answer) is the raw model text, fence balanced
        # already here because the model itself closed it before [DONE].
        self.assertEqual(history[-1], full_answer)
        question, answer = chatbot[-1]
        self.assertEqual(answer, full_answer)

        # Simulate an interrupted, still-open code block for the preview path.
        raw_open = "```python\nprint('still streaming')"
        preview = close_up_code_segment_during_stream(raw_open)
        self.assertTrue(preview.endswith("```"))
        self.assertFalse(raw_open.endswith("```"))

        # format_io renders HTML but embeds the untouched raw answer.
        rendered_pair = format_io(None, [[None, raw_open]])[-1]
        rendered_html = rendered_pair[1]
        self.assertIn("<pre", rendered_html)
        self.assertEqual(extract_raw_answer(rendered_html), raw_open)
        # The temporary closing fence must not appear in the copyable raw.
        self.assertNotIn(
            "```",
            extract_raw_answer(rendered_html).replace("```python", "", 1),
        )

    # ------------------------------------------------------------------ #
    # 6. Copy original text from the rendered chat preview
    # ------------------------------------------------------------------ #
    def test_copy_raw_answer_from_preview_excludes_preview_repair(self):
        raw = "```python\nprint(1)\n# interrupted mid code"
        rendered = markdown_convertion(
            close_up_code_segment_during_stream(raw), raw_txt=raw
        )
        # The "copy" action reads the embedded raw_text node.
        copied = extract_raw_answer(rendered)
        self.assertEqual(copied, raw)
        self.assertFalse(copied.endswith("```"))
        # The preview itself renders a balanced code block (the fence markup
        # becomes a <pre><code> node), while the copyable raw stays open.
        self.assertIn("<pre", rendered)

    def test_formula_preview_keeps_raw_copy_unchanged(self):
        raw = "公式：$E=mc^2$\n\n```python\nx = 1"
        rendered = markdown_convertion(
            close_up_code_segment_during_stream(raw), raw_txt=raw
        )
        self.assertEqual(extract_raw_answer(rendered), raw)

    # ------------------------------------------------------------------ #
    # 7. Reopen an HTML archive: presentation repair must not become output
    # ------------------------------------------------------------------ #
    def test_reopen_archive_restores_true_model_text(self):
        from crazy_functions.doc_fns.conversation_doc.html_doc import HtmlFormatter

        raw_answer = "```python\nprint(1)\n# 模型在此中断，没有闭合标记"
        # Gradio would store the *rendered* HTML (with temporary fence) in a
        # chatbot message in some legacy paths.
        rendered_message = markdown_convertion(
            close_up_code_segment_during_stream(raw_answer), raw_txt=raw_answer
        )
        chatbot = [("请写代码", rendered_message)]
        history = ["请写代码", raw_answer]

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "archive.html")
            document = HtmlFormatter(chatbot, history).create_document()
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(document)

            with open(path, "r", encoding="utf-8") as handle:
                archived = handle.read()

        # The archive must contain the true answer and not the preview fence.
        self.assertIn(raw_answer, archived)
        self.assertNotIn(raw_answer + "\n```", archived)
        self.assertNotIn('class="raw_text"', archived)

        # Round-trip the archive text the same way a reader would locate the
        # answer node (stdlib regex here; production uses BeautifulSoup when
        # available, but the contract is the visible Answer text).
        import re

        match = re.search(
            r'<div class="Answer">(.*?)</div>', archived, flags=re.DOTALL
        )
        self.assertIsNotNone(match)
        answer_text = match.group(1)
        self.assertIn(raw_answer, answer_text)
        self.assertNotIn(raw_answer + "\n```", answer_text)

    def test_legacy_archive_writer_strips_preview_repair(self):
        # The legacy writer (Conversation_To_File.write_chat_to_file_legacy)
        # receives rendered Gradio HTML in some flows; it must recover the
        # embedded raw answer and never persist the temporary fence.
        import crazy_functions.Conversation_To_File as ctf

        raw_answer = "```python\nprint(1)\n# 旧版存档路径中断"
        rendered_message = markdown_convertion(
            close_up_code_segment_during_stream(raw_answer),
            raw_txt=raw_answer,
        )
        chatbot = ChatBotWithCookies({"api_key": API_KEY})
        chatbot.append(("请写代码", rendered_message))
        history = ["请写代码", raw_answer]

        with tempfile.TemporaryDirectory() as tmp:
            os.environ["GPT_ACADEMIC_PATH_LOGGING"] = tmp
            from shared_utils.config_loader import (
                read_single_conf_with_lru_cache,
            )

            read_single_conf_with_lru_cache.cache_clear()
            message = ctf.write_chat_to_file_legacy(
                chatbot, history, file_name=os.path.join(tmp, "legacy.html")
            )
            archived_path = message.split("：", 1)[1]
            with open(archived_path, "r", encoding="utf-8") as handle:
                archived = handle.read()

        self.assertIn(raw_answer, archived)
        self.assertNotIn(raw_answer + "\n```", archived)
        self.assertNotIn('class="raw_text"', archived)

    # ------------------------------------------------------------------ #
    # 8. Lifecycle snapshot/restore keeps an interrupted fragment recoverable
    # ------------------------------------------------------------------ #
    def test_snapshot_restore_preserves_interrupted_lifecycle(self):
        reply = StreamingReply()
        reply.raw_text = "confirmed"
        reply.unconfirmed_text = "unconfirmed"
        reply.status = "interrupted"
        reply.last_event_id = "42"

        restored = StreamingReply.restore(reply.snapshot())
        self.assertEqual(restored.raw_text, "confirmed")
        self.assertEqual(restored.unconfirmed_text, "unconfirmed")
        self.assertEqual(restored.status, "interrupted")
        self.assertEqual(restored.last_event_id, "42")
        self.assertTrue(restored.can_resume)
        self.assertEqual(
            restored.resume_headers().get("Last-Event-ID"), "42"
        )


class OaiStdTemplateTestCase(unittest.TestCase):
    """The generic OAI-compatible template shares the same streaming stack."""

    def setUp(self):
        import request_llms.oai_std_model_template as template

        self.template = template
        self.model = LocalStreamModel()
        self._original_post = template.requests.post
        template.requests.post = self.model.post

        package = types.ModuleType("request_llms")
        package.__path__ = []
        sys.modules.setdefault("request_llms", package)
        bridge_all = types.ModuleType("request_llms.bridge_all")
        bridge_all.model_info = {
            "std-local": {"endpoint": "http://std-local/v1/chat/completions"}
        }
        sys.modules["request_llms.bridge_all"] = bridge_all

    def tearDown(self):
        self.template.requests.post = self._original_post

    def _predict_fns(self):
        template = self.template
        original_conf = template.get_conf
        template.get_conf = lambda *_args, **_kwargs: "sk-" + "c" * 48
        try:
            return template.get_predict_function(
                "STD_API_KEY", 1024, disable_proxy=True
            )
        finally:
            template.get_conf = original_conf

    def test_template_mixed_spacing_and_resume(self):
        template = self.template
        full_answer = "```python\nprint('ok')\n```\n结束"
        cut_at = len("```python\nprint(")
        before, after = interrupted_code_scripts(full_answer, cut_at)
        self.model.add_script(before)
        self.model.add_script(after)

        predict_no_ui, _predict_ui = self._predict_fns()
        result = predict_no_ui(
            "写代码",
            {"llm_model": "std-local", "temperature": 0.5},
            [],
            console_silence=True,
        )
        self.assertEqual(str(result), full_answer)
        self.assertEqual(result.stream_state["status"], "complete")
        self.assertEqual(self.model.resume_count, 1)
        self.assertEqual(
            self.model.calls[1]["headers"].get("Last-Event-ID"), "10"
        )

    def test_template_error_event(self):
        self.model.add_script(error_script())
        predict_no_ui, _predict_ui = self._predict_fns()
        with self.assertRaises(RuntimeError) as ctx:
            predict_no_ui(
                "hi",
                {"llm_model": "std-local", "temperature": 0.5},
                [],
                console_silence=True,
            )
        self.assertIn("simulated upstream failure", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
