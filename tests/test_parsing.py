"""Offline tests for streaming/text parsing helpers."""

import json
import unittest
from contextlib import contextmanager
from typing import Any, cast

from gemini_webapi.utils.parsing import (
    StreamingFrameParser,
    extract_json_from_response,
    get_clean_text,
    get_delta_by_fp_len,
    get_field,
    get_nested_value,
    get_rich_content_field,
    get_sparse_bundle,
)


def _frame(payload: str) -> str:
    units = len(payload.encode("utf-16-le")) // 2
    return f"{units + 2}\n{payload}\n"


@contextmanager
def _raises(exc_type):
    try:
        yield
    except exc_type:
        return
    raise AssertionError(f"expected {exc_type.__name__}")


class TestCleanText(unittest.TestCase):
    def test_empty_and_plain_text(self):
        assert get_clean_text("") == ""
        assert get_clean_text("plain text") == "plain text"
        assert get_clean_text("x" * 2000) == "x" * 2000

    def test_code_fence_and_flicker_escapes(self):
        assert get_clean_text("code\n```") == "code"
        assert get_clean_text("text \\*") == "text "
        assert get_clean_text("a\\*b\\*c") == "a"
        assert get_clean_text("a\\b") == "a\\b"
        assert get_clean_text("\\" * 64) == "\\" * 64
        assert get_clean_text("text \\*\n") == "text \n"
        assert get_clean_text("a\\*b\n") == "a\n"

    def test_backslash_run_start_semantics(self):
        assert get_clean_text("before \\\\_after") == "before "
        assert get_clean_text("a\\\\notmarker\\`tail") == "a\\\\notmarker"


class TestDelta(unittest.TestCase):
    def test_append_only_and_final(self):
        delta, full = get_delta_by_fp_len("hello world", "hello", is_final=False)
        assert (delta, full) == (" world", "hello world")

        delta, full = get_delta_by_fp_len("raw \\*", "", is_final=True)
        assert (delta, full) == ("raw \\*", "raw \\*")

    def test_flicker_is_cleaned_during_streaming(self):
        delta, full = get_delta_by_fp_len("answer \\*", "answer", is_final=False)
        assert (delta, full) == (" ", "answer ")

    def test_mismatch_returns_new_tail(self):
        delta, full = get_delta_by_fp_len("abcX", "abcY", is_final=True)
        assert full == "abcX"
        assert delta.endswith("X")

    def test_empty_transition(self):
        assert get_delta_by_fp_len("abc", "", is_final=False) == ("abc", "abc")
        assert get_delta_by_fp_len("", "abc", is_final=False) == ("", "")


class TestNestedHelpers(unittest.TestCase):
    def test_nested_list_dict_and_defaults(self):
        data = [None, {"a": [10, {"b": "value"}]}]
        assert get_nested_value(data, [1, "a", 0]) == 10
        assert get_nested_value(data, [1, "a", 1, "b"]) == "value"
        assert get_nested_value(data, [9, 0], "fallback") == "fallback"
        assert get_nested_value(data, [1, "missing"], "fallback") == "fallback"
        assert get_nested_value(None, [0], "fallback") == "fallback"

    def test_field_sparse_bundle(self):
        assert get_sparse_bundle([1, 2]) is None
        assert get_sparse_bundle([1, {"8": "sparse"}]) == {"8": "sparse"}
        container = [None, ["a"], None, None, None, None, None, None, None, {"9": "sparse"}]
        assert get_field(container, 8) == "sparse"
        assert get_field(container, 1) == ["a"]
        assert get_field(container, 8, "default") == "sparse"

        candidate: list[Any] = [None] * 13
        candidate[12] = [None, None, "rich"]
        assert get_rich_content_field(candidate, 2) == "rich"
        assert get_rich_content_field(candidate, 3, "fallback") == "fallback"


class TestStreamingFrameParser(unittest.TestCase):
    def test_single_ascii_frame_and_chunk_splits(self):
        payload = '[[10,"payload"]]'
        wire = _frame(payload)
        assert StreamingFrameParser().feed(wire) == [[10, "payload"]]
        assert StreamingFrameParser().feed(wire.split("\n")[0] + "\n") == []
        assert StreamingFrameParser().feed(wire[1:]) == []

        parser = StreamingFrameParser()
        frames = []
        for char in wire:
            frames.extend(parser.feed(char))
        assert frames == [[10, "payload"]]

    def test_xssi_prefix_split_and_multiple_frames(self):
        wire = ")]}'" + _frame("[[1]]") + " \n" + _frame('{"a":2}') + _frame("[[3]]")
        parser = StreamingFrameParser()
        frames = []
        for chunk in (wire[:2], wire[2:4], wire[4:10], wire[10:11], wire[11:]):
            frames.extend(parser.feed(chunk))
        assert frames == [[1], {"a": 2}, [3]]
        assert parser.flush() == []

    def test_non_ascii_and_surrogate_pair_payload(self):
        for payload in (
            '{"text":"Tiếng Việt có dấu"}',
            '{"text":"emoji 😀 and more"}',
            '{"emoji":"😀😀"}',
        ):
            wire = _frame(payload)
            parser = StreamingFrameParser()
            chunks = [wire[:1], wire[1:5], wire[5:8], wire[8:9], wire[9:]]
            frames = []
            for chunk in chunks:
                frames.extend(parser.feed(chunk))
            assert frames == [json.loads(payload)], payload

    def test_frame_boundary_with_surrogate_pair(self):
        payload1 = '{"e":"😀"}'
        payload2 = '{"e":"x"}'
        parser = StreamingFrameParser()
        frames = parser.feed(_frame(payload1) + _frame(payload2))
        assert frames == [{"e": "😀"}, {"e": "x"}]

    def test_many_non_bmp_frames(self):
        payloads = [json.dumps({"e": "😀" * 20}) for _ in range(50)]
        wire = "".join(_frame(payload) for payload in payloads)
        parser = StreamingFrameParser()
        frames = parser.feed(wire)
        assert frames == [{"e": "😀" * 20} for _ in range(50)]

    def test_empty_malformed_and_type_errors(self):
        parser = StreamingFrameParser()
        assert parser.feed("") == []
        assert parser.flush() == []
        with _raises(TypeError):
            parser.feed(cast(Any, None))
        bad_wire = _frame("not json")
        assert StreamingFrameParser().feed(bad_wire) == []

    def test_reset_discards_partial_state(self):
        parser = StreamingFrameParser()
        wire = _frame("[[1]]")
        assert parser.feed(wire[:4]) == []
        parser.reset()
        assert parser.feed(wire) == [[1]]


class TestExtractJson(unittest.TestCase):
    def test_pure_json_and_ndjson(self):
        assert extract_json_from_response('[{"a": 1}]') == [{"a": 1}]
        assert extract_json_from_response('{"a": 1}\n{"b": 2}') == [{"a": 1}, {"b": 2}]
        assert extract_json_from_response("123") == [123]

    def test_length_prefixed_and_xssi(self):
        wire = ")]}'" + _frame("[[1, 2]]") + _frame('{"ok": true}')
        assert extract_json_from_response(wire) == [[1, 2], {"ok": True}]

    def test_xssi_after_whitespace_or_repeated_prefix(self):
        payload = '{\n "a": 1\n}'
        wire = _frame(payload)
        assert extract_json_from_response("  )]}'" + wire) == [{"a": 1}]
        assert extract_json_from_response(")]}')]}'" + wire) == [{"a": 1}]
        assert extract_json_from_response("  )]}'" + _frame("123")) == [123]

    def test_invalid_inputs(self):
        with _raises(TypeError):
            extract_json_from_response(cast(Any, None))
        with _raises(ValueError):
            extract_json_from_response("not json")


if __name__ == "__main__":
    unittest.main()
