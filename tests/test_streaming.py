import json
import unittest

from shared_utils.streaming import (
    SSEParser,
    StreamingReply,
    decode_openai_event,
    decode_single_sse_chunk,
)


def _chunk(content=None, finish_reason=None):
    payload = {
        "choices": [
            {
                "delta": {} if content is None else {"content": content},
                "finish_reason": finish_reason,
            }
        ]
    }
    return "data:" + json.dumps(payload, ensure_ascii=False)


class TestSSEParser(unittest.TestCase):
    def test_data_with_and_without_space(self):
        parser = SSEParser()
        lines = [
            _chunk("A"),
            "",
            _chunk("B").replace("data:", "data: "),
            "",
        ]
        events = []
        for line in lines:
            events.extend(parser.feed_line(line))

        reply = StreamingReply()
        for event in events:
            reply.apply(decode_openai_event(event))
        self.assertEqual(reply.raw_text, "AB")

    def test_comments_are_not_content(self):
        parser = SSEParser()
        events = parser.feed(": keep-alive\n\n" + _chunk("ok") + "\n\n")
        self.assertEqual(len(events), 1)
        interpreted = decode_openai_event(events[0])
        self.assertEqual(interpreted.content, "ok")

    def test_multiline_data_and_one_framing_space(self):
        parser = SSEParser()
        event = parser.feed("data: first\ndata:second\ndata:  third\n\n")[0]
        self.assertEqual(event.data, "first\nsecond\n third")

    def test_end_and_error_events(self):
        parser = SSEParser()
        done = decode_openai_event(parser.feed("data:[DONE]\n\n")[0])
        self.assertEqual(done.kind, "done")

        parser = SSEParser()
        error_payload = json.dumps({"error": {"message": "bad gateway"}})
        error = decode_openai_event(
            parser.feed("event: error\ndata: " + error_payload + "\n\n")[0]
        )
        self.assertEqual(error.kind, "error")
        self.assertIn("bad gateway", error.error)

    def test_incremental_utf8_and_unconfirmed_fragment(self):
        parser = SSEParser()
        encoded = (_chunk("中文") + "\n\n").encode("utf-8")
        events = []
        for byte in encoded:
            events.extend(parser.feed(bytes([byte])))
        self.assertEqual(decode_openai_event(events[0]).content, "中文")

        parser = SSEParser()
        self.assertEqual(parser.feed(_chunk("partial")), [])
        self.assertEqual(parser.finish(), [])
        self.assertIsNotNone(parser.unconfirmed_event)
        self.assertEqual(parser.unconfirmed_data, _chunk("partial")[5:])


class TestStreamingReply(unittest.TestCase):
    def test_completion_status_and_raw_are_separate(self):
        parser = SSEParser()
        reply = StreamingReply()
        source = (
            _chunk("```python\nprint(1)")
            + "\n\n"
            + _chunk("\n", finish_reason="stop")
            + "\n\n"
        )
        for event in parser.feed(source):
            reply.apply(decode_openai_event(event))
        self.assertEqual(reply.raw_text, "```python\nprint(1)\n")
        self.assertEqual(reply.status, "complete")
        self.assertEqual(reply.finish_reason, "stop")
        self.assertNotIn("\n```", reply.raw_text)

    def test_interrupted_keeps_unconfirmed_text(self):
        parser = SSEParser()
        reply = StreamingReply()
        for event in parser.feed(_chunk("confirmed") + "\n\n"):
            reply.apply(decode_openai_event(event))

        parser.feed(_chunk("unconfirmed"))
        parser.finish()
        reply.mark_interrupted(parser.unconfirmed_data, parser.unconfirmed_event)
        self.assertEqual(reply.raw_text, "confirmed")
        self.assertEqual(reply.unconfirmed_text, "unconfirmed")
        self.assertEqual(reply.status, "interrupted")

    def test_decode_single_chunk_bare_json(self):
        decoded, event, interpreted = decode_single_sse_chunk(
            json.dumps(
                {"choices": [{"delta": {"content": "local"}, "finish_reason": None}]}
            )
        )
        self.assertEqual(interpreted.content, "local")


class TestRawPreviewSeparation(unittest.TestCase):
    def setUp(self):
        try:
            from shared_utils import advanced_markdown_format as amf
        except Exception as exc:  # optional rendering dependencies
            self.skipTest(f"markdown rendering dependencies unavailable: {exc}")
        self.amf = amf

    def test_closing_fence_is_rendered_but_not_copyable(self):
        raw = "```python\nprint(1)\n# interrupted"
        self.assertTrue(
            self.amf.close_up_code_segment_during_stream(raw).endswith("```")
        )
        rendered = self.amf.format_io(None, [[None, raw]])[-1][1]
        self.assertTrue("<pre" in rendered or "<code" in rendered)
        self.assertEqual(self.amf.extract_raw_answer(rendered), raw)
        self.assertFalse(raw.endswith("```"))

    def test_formula_does_not_change_raw_copy(self):
        raw = "公式：$E=mc^2$\n\n```python\nx = 1"
        rendered = self.amf.format_io(None, [[None, raw]])[-1][1]
        self.assertEqual(self.amf.extract_raw_answer(rendered), raw)


if __name__ == "__main__":
    unittest.main()
