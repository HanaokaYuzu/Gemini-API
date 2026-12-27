"""Offline tests for the processSession transport and model headers."""

import asyncio
import base64
import hashlib
import json
import unittest
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, patch

from curl_cffi.requests import AsyncSession, Cookies, Response

from gemini_webapi.client import GeminiClient
from gemini_webapi.constants import AccountStatus, Endpoint
from gemini_webapi.exceptions import (
    APIError,
    AuthError,
    ModelInvalidError,
    TemporarilyBlockedError,
    UsageLimitExceededError,
)
from gemini_webapi.types.availablemodel import AvailableModel
from gemini_webapi.types.followup import FollowUpSuggestion
from gemini_webapi.types.thinking import ThinkingLevel, thinking_level_field
from gemini_webapi.utils.error_handling import parse_reset_time, raise_if_error
from gemini_webapi.utils.media_tools import resolve_follow_up, resolve_media_selection
from gemini_webapi.utils.model_header import (
    CLIENT_CAPABILITIES,
    ModelHeaderContext,
    build_model_header_bin,
    build_model_header_json,
    build_model_headers,
)
from gemini_webapi.utils.parsing import StreamingFrameParser, get_clean_text
from gemini_webapi.utils.process_session import (
    ProcessSessionClient,
    WebChannelFrameParser,
    _candidate_to_jspb,
    _decode_frame,
    _extract_sid,
    _extract_task_progress,
    _raise_for_status,
)
from gemini_webapi.utils.protobuf import encode_message, get_path, get_string, parse_message


class TestModelHeader(unittest.TestCase):
    def _context(self) -> ModelHeaderContext:
        return ModelHeaderContext(
            model_id="95a4c0abcba24364",
            model_number=8,
            language="en-GB",
            build_label="boq_gemini-web-uiserver_20261213.16_p0",
            session_uuid="359D5237-CF72-480C-B8E7-2D164264D380",
            timezone="Africa/Cairo",
            capability_ids=list(CLIENT_CAPABILITIES),
            slug="gemini-carbon",
        )

    def test_json_header_matches_captured_shape(self):
        header = json.loads(build_model_header_json(self._context()))

        assert header[0] == 1
        assert header[4] is None
        assert header[6] == "en-GB"
        assert header[8] == CLIENT_CAPABILITIES
        assert 43 in header[8]
        assert header[14] == 8
        assert header[16] == "359D5237-CF72-480C-B8E7-2D164264D380"
        assert header[17] == ["boq_gemini-web-uiserver_20261213.16_p0"]
        assert header[24] == "gemini-carbon"
        assert header[27] == "Africa/Cairo"
        assert header[28] == [1, None, None, None, 1]

    def test_json_header_before_model_loaded_omits_model_fields(self):
        context = ModelHeaderContext(
            language="vi",
            build_label="build",
            session_uuid="359D5237-CF72-480C-B8E7-2D164264D380",
            timezone="Asia/Saigon",
        )
        header = json.loads(build_model_header_json(context, include_model=False))

        assert header[6] == "vi"
        assert header[8] == CLIENT_CAPABILITIES
        assert header[14] is None
        assert header[15] is None
        assert header[16] == "359D5237-CF72-480C-B8E7-2D164264D380"
        assert header[17] == ["build"]
        assert header[24] is None
        assert header[27] == "Asia/Saigon"
        assert header[28] == [1]
        headers = build_model_headers(context, include_model=False)
        assert headers["x-goog-ext-73010989-jspb"] == "[]"

    def test_binary_header_fields(self):
        message = parse_message(base64.b64decode(build_model_header_bin(self._context())))

        assert message[1] == 1
        assert get_string(message, [5]) == "95a4c0abcba24364"
        assert get_string(message, [7]) == "en-GB"
        assert message[8] == 0
        assert message[12] == 1
        assert 13 not in message
        assert message[15] == 8
        assert 16 not in message
        assert get_string(message, [17]) == "359D5237-CF72-480C-B8E7-2D164264D380"
        assert get_string(message, [28]) == "Africa/Cairo"
        assert parse_message(message[29]) == {1: 1, 5: 1}
        version = parse_message(message[20])
        usage = parse_message(version[1])
        timestamp = parse_message(version[2])
        assert usage[1] >= 0
        assert 0 <= usage[2] < 1_000_000_000
        assert timestamp[1] > 0
        assert timestamp[2] % 1_000_000 == 0
        assert get_string(message, [20, 3]) == "Africa/Cairo"

    def test_neon_header_matches_captured_pro_fields(self):
        context = ModelHeaderContext(
            model_id="e6fa609c3fa255c0",
            model_number=3,
            capacity=2,
            thinking=True,
            language="vi",
            build_label="boq_gemini-web-uiserver_20261213.16_p0",
            session_uuid="C8127A80-03BB-4A1D-AB71-CBD7930170B1",
            timezone="Asia/Saigon",
        )
        json_header = json.loads(build_model_header_json(context))
        binary = parse_message(base64.b64decode(build_model_header_bin(context)))

        assert json_header[14] == 3
        assert json_header[15] == 1
        assert binary[12] == 2
        assert binary[15] == 3
        assert binary[16] == 1

    def test_full_header_set_contains_webchannel_variants(self):
        headers = build_model_headers(self._context())

        assert "x-goog-ext-525001261-jspb" in headers
        assert "x-goog-ext-525001261-bin" in headers
        assert "x-goog-ext-525005358-bin" in headers
        assert headers["x-goog-ext-73010989-bin"] == "CAA="
        assert headers["x-goog-ext-73010990-bin"] == "CAAQABgA"

    def test_binary_header_carries_thinking_level(self):
        base = self._context()
        for level, expected in ((1, 1), (4, 4), (2, 2)):
            context = ModelHeaderContext(
                model_id=base.model_id,
                model_number=base.model_number,
                capacity=base.capacity,
                thinking=True,
                thinking_level=level,
                language=base.language,
                build_label=base.build_label,
                session_uuid=base.session_uuid,
                timezone=base.timezone,
                capability_ids=list(base.capability_ids),
                slug=base.slug,
            )
            binary = parse_message(base64.b64decode(build_model_header_bin(context)))
            assert binary[16] == expected

    def test_headers_carry_temporary_chat_flag(self):
        base = self._context()
        temporary = ModelHeaderContext(
            model_id=base.model_id,
            model_number=base.model_number,
            capacity=base.capacity,
            thinking=base.thinking,
            thinking_level=base.thinking_level,
            temporary=True,
            language=base.language,
            build_label=base.build_label,
            session_uuid=base.session_uuid,
            timezone=base.timezone,
            capability_ids=list(base.capability_ids),
            slug=base.slug,
        )
        json_header = json.loads(build_model_header_json(temporary))
        binary = parse_message(base64.b64decode(build_model_header_bin(temporary)))
        assert json_header[7] == 1
        assert binary[8] == 1

        headers = build_model_headers(temporary, session_uuid="OVERRIDE-UUID")
        rebuilt = parse_message(base64.b64decode(headers["x-goog-ext-525001261-bin"]))
        assert rebuilt[8] == 1
        assert get_string(rebuilt, [17]) == "OVERRIDE-UUID"

    def test_binary_header_capacity_oneof_uses_promo_field_13(self):
        base = self._context()
        promo = ModelHeaderContext(
            model_id=base.model_id,
            model_number=base.model_number,
            capacity=2,
            capacity_field=13,
            thinking=base.thinking,
            thinking_level=base.thinking_level,
            language=base.language,
            build_label=base.build_label,
            session_uuid=base.session_uuid,
            timezone=base.timezone,
            capability_ids=list(base.capability_ids),
            slug=base.slug,
        )
        binary = parse_message(base64.b64decode(build_model_header_bin(promo)))
        assert binary[13] == 2
        assert 12 not in binary

        headers = build_model_headers(promo, session_uuid="OVERRIDE-UUID")
        rebuilt = parse_message(base64.b64decode(headers["x-goog-ext-525001261-bin"]))
        assert rebuilt[13] == 2
        assert 12 not in rebuilt
        assert get_string(rebuilt, [17]) == "OVERRIDE-UUID"


class TestComputeCapacity(unittest.TestCase):
    def test_matches_account_flag_priorities(self):
        cases = (
            ([9, 17, 38], [], (1, 12)),
            ([9, 16], [], (3, 12)),
            ([9], [106], (3, 12)),
            ([9], [198], (6, 12)),
            ([8], [198], (6, 12)),
            ([8], [], (2, 12)),
            ([9], [19], (2, 12)),
            ([9], [19, 106], (3, 12)),
            ([9], [115], (4, 12)),
            ([9], [115, 198], (6, 12)),
            ([9, 21], [], (1, 13)),
            ([9, 22], [], (2, 13)),
            ([9, 21, 22], [], (1, 13)),
            ([8, 21], [], (1, 13)),
            ([9, 21], [115], (1, 13)),
            ([16, 21], [], (3, 12)),
            ([9, 22], [198], (6, 12)),
            ([9, 21, 22], [106], (3, 12)),
        )
        for tier_flags, capability_flags, expected in cases:
            assert AvailableModel.compute_capacity(tier_flags, capability_flags) == expected, (
                tier_flags,
                capability_flags,
                expected,
            )


class TestAvailableModelSlug(unittest.TestCase):
    def test_slug_aliases_cover_carbon(self):
        model = AvailableModel.from_rpc(
            ["95a4c0abcba24364", "Carbon", "Gemini Carbon", 8],
            slug="gemini-carbon",
        )
        assert model is not None
        assert model.model_name == "gemini-carbon"
        assert model.slug == "gemini-carbon"
        assert "carbon" in model.aliases
        assert "gemini-carbon" in model.aliases
        assert not any("gemini-4-" in alias or alias.startswith("4-") for alias in model.aliases)

    def test_display_name_prefix_is_removed_with_or_without_version(self):
        for display_name in ("Pro", "3 Pro", "Gemini Pro", "Gemini 3 Pro"):
            model = AvailableModel.from_rpc(
                [
                    "model-id",
                    "",
                    None,
                    None,
                    None,
                    None,
                    None,
                    False,
                    "",
                    1,
                    "",
                    display_name,
                    "description",
                    None,
                    None,
                    False,
                    "",
                    0,
                ]
            )
            assert model is not None
            assert model.model_name == "gemini-pro"

    def test_slug_is_derived_when_bootstrap_has_no_list(self):
        client = GeminiClient()
        for name, expected in (
            ("gemini-neon", "gemini-neon"),
            ("gemini-hydrogen", "gemini-hydrogen"),
        ):
            model = AvailableModel(
                model_id="x",
                model_name=name,
                display_name="Neon",
                description="",
                capacity=1,
                model_number=3,
            )
            assert client._match_model_slug(model) == expected

    def test_mode_category_is_derived_from_model_name(self):
        for name, expected in (
            ("gemini-hydrogen", 1),
            ("gemini-neon", 3),
            ("gemini-carbon", 8),
            ("gemini-auto", 6),
        ):
            model = AvailableModel(
                model_id="x",
                model_name=name,
                display_name=name,
                description="",
                capacity=1,
                model_number=3,
            )
            assert model.mode_category == expected

    def test_localized_auto_model_gets_live_mode_number_and_english_aliases(self):
        model = AvailableModel.from_rpc(
            [
                "8c46e95b1a07cecc",
                "Auto",
                "Adapts to your needs",
                None,
                None,
                None,
                None,
                False,
                "",
                1,
                "Auto",
                "Auto",
                "Adapts to your needs",
                None,
                None,
                False,
                "",
                6,
            ]
        )
        assert model is not None
        assert model.model_name == "gemini-auto"
        assert model.mode_category == 6
        assert model.thinking is False
        assert "auto" in model.aliases
        assert "gemini-auto" in model.aliases
        client = GeminiClient()
        client._model_slugs = ["gemini-3-auto"]
        assert client._match_model_slug(model) == "gemini-auto"

    def test_localized_labels_keep_english_model_names_and_display_names(self):
        cases = (
            ("Tự động", "Tự động", 6, "gemini-auto"),
            ("Nhanh", "Nhanh", 1, "gemini-hydrogen"),
            ("Suy nghĩ", "Suy nghĩ", 3, "gemini-neon"),
            ("Chuyên sâu", "Chuyên sâu", 8, "gemini-carbon"),
        )
        for category_name, display_name, model_number, expected in cases:
            model = AvailableModel.from_rpc(
                [
                    "model-id",
                    category_name,
                    "description",
                    None,
                    None,
                    None,
                    None,
                    False,
                    "",
                    None,
                    category_name,
                    display_name,
                    "description",
                    None,
                    None,
                    False,
                    "",
                    model_number,
                ]
            )
            assert model is not None
            assert model.model_name == expected
            assert model.display_name == display_name
            assert model.mode_category == model_number
            assert expected in model.aliases
            localized_alias = f"gemini-{category_name.lower().replace(' ', '-')}"
            assert localized_alias in model.aliases
            client = GeminiClient()
            client._model_registry[model.model_id] = model
            assert client.resolve_model(localized_alias) is model

    def test_localized_neon_model_defaults_to_thinking_enabled(self):
        model = AvailableModel.from_rpc(
            [
                "e6fa609c3fa255c0",
                "Suy nghĩ",
                "Phân tích sâu hơn",
                None,
                None,
                None,
                None,
                False,
                "",
                4,
                "Suy nghĩ",
                "Phân tích sâu hơn",
                "Phân tích sâu hơn",
                None,
                None,
                False,
                "",
                3,
            ],
            slug="gemini-neon",
        )
        assert model is not None
        assert model.thinking is True

        from gemini_webapi.utils.process_session import ProcessSessionClient

        session = ProcessSessionClient(
            client=cast(Any, GeminiClient().client or object()),
            language="vi",
            build_label="boq_gemini-web-uiserver_20261218.13_p0",
            server_token="",
            api_key="",
            timezone="Asia/Saigon",
        )
        message = parse_message(session._context_payload(model, None, False, None))
        conversation = get_path(message, [1, 8, 5, 1])
        assert conversation[81] == 1

        headers = session._model_headers(model, None)
        header_bin = parse_message(base64.b64decode(headers["x-goog-ext-525001261-bin"]))
        assert header_bin.get(16) == 1

    def test_thinking_level_values_match_captured_web_enum(self):
        assert thinking_level_field(ThinkingLevel.LOW) == 1
        assert thinking_level_field("medium") == 4
        assert thinking_level_field("high") == 2
        assert thinking_level_field(None) == 1


class TestProcessSessionParsing(unittest.TestCase):
    def test_length_prefixed_json_frames_and_clean_text(self):
        parser = StreamingFrameParser()
        # Google counts the newline after the marker and the trailing newline
        # in the frame length.
        assert parser.feed(")]}'\n\n7\n[1,2]\n5\n[3]\n") == [1, 2, 3]
        parser.reset()
        assert parser.feed(")]}'\n\n7\n[1") == []
        assert parser.feed(",2]\n") == [1, 2]
        assert get_clean_text("hello") == "hello"
        assert get_clean_text("tail \\*bold") == "tail "
        assert get_clean_text("line\n```") == "line"

    def test_bind_sid_is_extracted(self):
        text = '51\n[[0,["c","zGof3jzTxF8P-aDypeWF8w","",8,15,30000]]]\n'

        assert _extract_sid(text) == "zGof3jzTxF8P-aDypeWF8w"

    def test_frame_four_extracts_ids(self):
        payload = (
            "EpMBCAI6jgEKiwEIABIUChJyXzYzZDgyZDVkNjE4NzlmNTgicSJvEigKEmNfOGNhOGYxOGZi"
            "NjZmOTdiNhIScl82M2Q4MmQ1ZDYxODc5ZjU4kgEScl82M2Q4MmQ1ZDYxODc5ZjU4qgEtCit"
            "0OFpmV2Z6cmJyLVZPVzdvV0lLTERYMlFEeUh4aFh6RDdrZ3pfV29xVlRF"
        )

        event = _decode_frame([[4, [payload]]])

        assert event is not None
        assert event.cid == "c_8ca8f18fb66f97b6"
        assert event.rid.startswith("r_")

    def test_candidate_only_payload_does_not_derive_cid_from_rcid(self):
        payload = encode_message({2: {7: {1: {4: {4: {5: {1: "rc_xyz", 2: {1: "hi"}}}}}}}})

        event = _decode_frame([[5, [base64.b64encode(payload).decode()]]])

        assert event is not None
        assert event.cid == ""
        assert event.rcid == "rc_xyz"
        assert event.text == "hi"

    def test_plain_rc_token_does_not_set_cid(self):
        event = _decode_frame([[4, ["rc_123abc"]]])

        assert event is not None
        assert event.cid == ""
        assert event.rcid == "rc_123abc"

    def test_trailing_metadata_frame_with_only_token_and_ids_is_kept(self):
        payload = encode_message(
            {2: {7: {1: {4: {4: {2: {1: "c_abc", 2: "r_def"}, 26: "AwAAAAAAAAAQtok"}}}}}}
        )

        event = _decode_frame([[11, [base64.b64encode(payload).decode()]]])

        assert event is not None
        assert event.cid == "c_abc"
        assert event.conversation_token == "AwAAAAAAAAAQtok"

    def test_title_generation_field_extracts_title(self):
        payload = encode_message(
            {
                2: {
                    7: {
                        1: {
                            4: {
                                4: {
                                    2: {1: "c_abc", 2: "r_def"},
                                    11: {1: "Simple Addition Math"},
                                }
                            }
                        }
                    }
                }
            }
        )

        event = _decode_frame([[11, [base64.b64encode(payload).decode()]]])

        assert event is not None
        assert event.cid == "c_abc"
        assert event.title == "Simple Addition Math"

    def test_frame_five_extracts_text_and_model(self):
        payload = encode_message(
            {
                2: {
                    7: {
                        1: {
                            4: {
                                4: {
                                    5: {2: {1: "OK"}},
                                    40: "cf41b0e0dd7d53e5",
                                    43: "Hydrogen",
                                }
                            }
                        }
                    }
                }
            }
        )

        event = _decode_frame([[5, [base64.b64encode(payload).decode()]]])

        assert event is not None
        assert event.text == "OK"
        assert event.model_id == "cf41b0e0dd7d53e5"
        assert event.model_name == "Hydrogen"

    def test_noop_frames_are_ignored(self):
        assert _decode_frame([[1, ["noop"]]]) is None
        assert _decode_frame([[2, ["CgA="]]]) is None

    def test_completion_status_marks_event_done(self):
        payload = encode_message(
            {
                2: {
                    7: {
                        1: {
                            4: {
                                4: {
                                    5: {
                                        1: "rc_abc",
                                        2: {1: "done"},
                                        9: {1: 2},
                                    }
                                }
                            }
                        }
                    }
                }
            }
        )

        event = _decode_frame([[5, [base64.b64encode(payload).decode()]]])

        assert event is not None
        assert event.done is True
        assert event.text == "done"

    def test_completion_status_one_is_not_done(self):
        payload = encode_message(
            {
                2: {
                    7: {
                        1: {
                            4: {
                                4: {
                                    5: {
                                        1: "rc_abc",
                                        2: {1: "working"},
                                        9: {1: 1},
                                    }
                                }
                            }
                        }
                    }
                }
            }
        )

        event = _decode_frame([[5, [base64.b64encode(payload).decode()]]])

        assert event is not None
        assert event.done is False
        assert event.text == "working"
        assert event.candidate is not None
        assert event.candidate[8] == [1]

    def test_candidate_converted_to_jspb_shape(self):
        payload = encode_message(
            {
                2: {
                    7: {
                        1: {
                            4: {
                                4: {
                                    5: {
                                        1: "rc_xyz",
                                        2: {1: "HELLO"},
                                        9: {1: 2},
                                        13: {2: {1: {1: {1: "https://example.com/a.png"}}}},
                                    }
                                }
                            }
                        }
                    }
                }
            }
        )

        event = _decode_frame([[5, [base64.b64encode(payload).decode()]]])

        assert event is not None
        assert event.rcid == "rc_xyz"
        assert event.candidate is not None
        assert event.candidate[0] == "rc_xyz"
        assert event.candidate[1] == ["HELLO"]
        assert event.candidate[12][1][0][0][0][0] == "https://example.com/a.png"
        assert event.done is True

        parsed = GeminiClient()._parse_candidate(event.candidate, "c_1", "r_1", "rc_xyz")
        assert parsed[0] == "HELLO"
        assert len(parsed[2]) == 1
        assert parsed[2][0].url == "https://example.com/a.png"

    def test_webchannel_frame_parser_handles_chunked_and_prefixed_frames(self):
        parts = [b"[1,2]", b"[3]"]
        wire = b")]}'\n\n" + b"".join(f"{len(part)}\n".encode() + part for part in parts)
        parser = WebChannelFrameParser()
        frames = []
        for offset in range(0, len(wire), 2):
            frames.extend(parser.feed(wire[offset : offset + 2]))
        assert frames == [[1, 2], [3]]
        assert not parser.buffer

        parser = WebChannelFrameParser()
        assert parser.feed(b"3\n[3") == []
        assert parser.feed(b"]") == [[3]]

    def test_candidate_text_with_allowed_whitespace_survives(self):
        text = "line1\r\nline2\tend"
        payload = encode_message({2: {7: {1: {4: {4: {5: {1: "rc_ws", 2: {1: text}}}}}}}})

        event = _decode_frame([[5, [base64.b64encode(payload).decode()]]])

        assert event is not None
        assert event.rcid == "rc_ws"
        assert event.text == text
        assert event.candidate is not None
        assert event.candidate[1] == [text]

    def test_candidate_text_of_all_printable_proto_lengths_survives(self):
        client = GeminiClient()
        for length in (9, 10, 13, 32, 40, 100, 126):
            text = "a" * length
            candidate_message = parse_message(
                encode_message({1: "rc_123", 2: {1: text}, 9: {1: 2}})
            )
            jspb = _candidate_to_jspb(candidate_message)
            parsed = client._parse_candidate(jspb, "c_1", "r_1", "rc_123")
            assert parsed[0] == text

    def test_candidate_thoughts_of_printable_proto_length_survive(self):
        client = GeminiClient()
        thoughts = "t" * 32
        candidate_message = parse_message(
            encode_message({1: "rc_123", 2: {1: "hi"}, 9: {1: 2}, 38: {1: {1: thoughts}}})
        )
        jspb = _candidate_to_jspb(candidate_message)
        parsed = client._parse_candidate(jspb, "c_1", "r_1", "rc_123")
        assert parsed[1] == thoughts

    def test_generated_image_id_from_string_artifact_and_tag_cleanup(self):
        client = GeminiClient()
        raw_gen = [
            [
                None,
                None,
                None,
                [None, 1, "watermarked_img_1.png", "https://img.test/1", None, "tok"],
            ],
            "\n<http://googleusercontent.com/image_generation_content/0_1171",
            None,
            [24],
            None,
            None,
            None,
            None,
            "im_token",
        ]
        candidate_data: list[Any] = [None] * 13
        candidate_data[0] = "rc_1"
        candidate_data[1] = [
            'Here is the image.\n\n<Image alt="A solid purple triangle" src="image_generation_content/123"/>'
        ]
        generation_info: list[Any] = [None] * 8
        generation_info[7] = [[raw_gen]]
        candidate_data[12] = generation_info
        parsed = client._parse_candidate(candidate_data, "c_1", "r_1", "rc_1")
        assert parsed[0].strip() == "Here is the image."
        assert "<Image" not in parsed[0]
        generated = parsed[3]
        assert len(generated) == 1
        assert (
            generated[0].image_id == "http://googleusercontent.com/image_generation_content/0_1171"
        )
        assert generated[0].url == "https://img.test/1"

    def test_rotation_and_cc_refresh_do_not_change_botguard_identity(self):
        client = GeminiClient(
            cookies=(
                "__Secure-1PSID=psid; __Secure-1PSIDTS=old-ts; "
                "__Secure-1PSIDCC=old-cc; SAPISID=sapisid"
            )
        )
        identity = client._botguard_identity()
        client._cookies.set("__Secure-1PSIDTS", "new-ts", domain=".google.com", secure=True)
        client._cookies.set("__Secure-1PSIDCC", "new-cc", domain=".google.com", secure=True)
        header = client._cookie_header()
        assert "__Secure-1PSIDTS=new-ts" in header
        assert "__Secure-1PSIDCC=new-cc" in header
        assert client._botguard_identity() == identity


_USAGE_TEST_SIGNATURE = "2/AbCdEfGhIjKlMnOpQrStUvWxYz0123456789+/="
_USAGE_TEST_JS_URL = (
    "https://www.gstatic.com/bg3/boq-bard-web/islands/assets/UsagePageSurface-test.js"
)
_USAGE_TEST_PAGE_HTML = f'<link rel="modulepreload" href="{_USAGE_TEST_JS_URL}">'
_USAGE_TEST_BUNDLE = (
    "var P={kind:`PreloadableConcreteRequest`,params:{id:`"
    f"{_USAGE_TEST_SIGNATURE}"
    "`,metadata:{},name:`UsagePageQuery`,operationKind:`query`,text:null}};"
)


def _usage_response(status_code: int = 200, text: str = "") -> MagicMock:
    response = MagicMock()
    response.status_code = status_code
    response.text = text
    return response


def _usage_payload() -> str:
    return json.dumps(
        [
            {
                "data": {
                    "viewer": {
                        "if_can_see_usage_limits": {
                            "if_extra_usage_enabled": {
                                "rpcs": {
                                    "getUsageInfo": {
                                        "useOverageAiCredits": False,
                                        "advancedSettings": None,
                                        "pools": [
                                            {
                                                "poolType": "GXU_FIVE_HOURLY",
                                                "remainingCredits": "1111",
                                            },
                                            {
                                                "poolType": "GXU_WEEKLY",
                                                "remainingCredits": "2222",
                                            },
                                        ],
                                    }
                                }
                            }
                        }
                    }
                },
                "path": [],
            },
            {
                "data": {
                    "viewer": {
                        "if_can_see_usage_limits": {
                            "rpcs": {
                                "getUsageInfo": {
                                    "subscriptionTier": "TIER1",
                                    "pools": [
                                        {
                                            "poolType": "GXU_FIVE_HOURLY",
                                            "percentageUsed": 0.29,
                                            "gxu": {"windowRefreshesAt": "2026-12-14T23:35:48Z"},
                                        },
                                        {
                                            "poolType": "GXU_WEEKLY",
                                            "percentageUsed": 0.02130656,
                                            "gxu": {"windowRefreshesAt": "2026-12-20T12:35:48Z"},
                                        },
                                    ],
                                }
                            }
                        }
                    }
                },
                "path": [],
            },
        ]
    )


class TestLiveUsageInfo(unittest.IsolatedAsyncioTestCase):
    async def test_fetch_usage_info_auto_initializes_uninitialized_client(self):
        client = GeminiClient()
        session = MagicMock(spec=AsyncSession)
        session.get = AsyncMock(return_value=_usage_response(200, _usage_payload()))

        async def fake_init(current):
            current.client = session
            current._running = True

        init_mock = AsyncMock(side_effect=fake_init)
        with (
            patch("gemini_webapi.utils.decorators._init_client", init_mock),
            patch.object(
                GeminiClient,
                "_resolve_usage_query_signature",
                AsyncMock(return_value=_USAGE_TEST_SIGNATURE),
            ),
        ):
            usage = await client.fetch_usage_info()

        init_mock.assert_awaited_once()
        session.get.assert_awaited_once()
        assert usage["subscription_tier"] == "TIER1"

    async def test_fetch_usage_info_discovers_live_signature_and_parses_pools(self):
        client = GeminiClient()
        requested: list[str] = []

        async def fake_get(url: str, **kwargs: Any) -> MagicMock:
            requested.append(url)
            if url == Endpoint.USAGE_PAGE:
                return _usage_response(200, _USAGE_TEST_PAGE_HTML)
            if url == _USAGE_TEST_JS_URL:
                return _usage_response(200, _USAGE_TEST_BUNDLE)
            if url == Endpoint.GRAPHQL_USAGE:
                return _usage_response(200, _usage_payload())
            raise AssertionError(f"unexpected URL: {url}")

        session = MagicMock(spec=AsyncSession)
        session.get = AsyncMock(side_effect=fake_get)
        client.client = session

        usage = await client.fetch_usage_info()

        assert requested == [
            Endpoint.USAGE_PAGE,
            _USAGE_TEST_JS_URL,
            Endpoint.GRAPHQL_USAGE,
        ]
        assert session.get.await_args is not None
        kwargs = session.get.await_args.kwargs
        assert session.get.await_args.args[0] == Endpoint.GRAPHQL_USAGE
        assert kwargs["params"]["query_signature"] == _USAGE_TEST_SIGNATURE
        assert kwargs["headers"]["Sec-Fetch-Mode"] == "cors"
        assert kwargs["headers"]["x-goog-ext-525001261-bin"]
        variables = json.loads(kwargs["params"]["variables"])
        assert variables["includeUsageLimits"] is True
        assert usage["subscription_tier"] == "TIER1"
        assert usage["use_overage_ai_credits"] is False
        assert usage["pools"][0]["window"] == "current_5h"
        assert usage["pools"][0]["usage_percentage"] == 29
        assert usage["pools"][0]["remaining_credits"] == "1111"
        assert usage["pools"][0]["window_refreshes_at"] == "2026-12-14T23:35:48Z"
        assert usage["pools"][1]["remaining_credits"] == "2222"
        assert client.usage_info == usage

    async def test_fetch_usage_info_auth_status_marks_unauthenticated(self):
        for status_code in (401,):
            client = GeminiClient()

            async def fake_get(url: str, *, status: int = status_code, **kwargs: Any) -> MagicMock:
                if url == Endpoint.USAGE_PAGE:
                    return _usage_response(status, "denied")
                raise AssertionError(f"unexpected URL: {url}")

            session = MagicMock(spec=AsyncSession)
            session.get = AsyncMock(side_effect=fake_get)
            client.client = session
            raised: AuthError | None = None
            try:
                await client.fetch_usage_info()
            except AuthError as exc:
                raised = exc

            assert raised is not None
            assert str(status_code) in str(raised)
            assert client.account_status == AccountStatus.UNAUTHENTICATED

    async def test_fetch_usage_info_graphql_auth_status_marks_unauthenticated(self):
        for status_code in (401,):
            client = GeminiClient()
            graphql_calls = 0

            async def fake_get(url: str, *, status: int = status_code, **kwargs: Any) -> MagicMock:
                nonlocal graphql_calls
                if url == Endpoint.USAGE_PAGE:
                    return _usage_response(200, _USAGE_TEST_PAGE_HTML)
                if url == _USAGE_TEST_JS_URL:
                    return _usage_response(200, _USAGE_TEST_BUNDLE)
                if url == Endpoint.GRAPHQL_USAGE:
                    graphql_calls += 1
                    return _usage_response(status, "denied")
                raise AssertionError(f"unexpected URL: {url}")

            session = MagicMock(spec=AsyncSession)
            session.get = AsyncMock(side_effect=fake_get)
            client.client = session
            raised: AuthError | None = None
            try:
                await client.fetch_usage_info()
            except AuthError as exc:
                raised = exc

            assert raised is not None
            assert str(status_code) in str(raised)
            assert graphql_calls == 1
            assert client.account_status == AccountStatus.UNAUTHENTICATED

    async def test_fetch_usage_info_forbidden_does_not_mark_unauthenticated(self):
        client = GeminiClient()

        async def fake_get(url: str, **kwargs: Any) -> MagicMock:
            if url == Endpoint.USAGE_PAGE:
                return _usage_response(403, "forbidden")
            raise AssertionError(f"unexpected URL: {url}")

        session = MagicMock(spec=AsyncSession)
        session.get = AsyncMock(side_effect=fake_get)
        client.client = session
        raised: APIError | None = None
        try:
            await client.fetch_usage_info()
        except APIError as exc:
            raised = exc

        assert raised is not None
        assert raised.status_code == 403
        assert client.account_status == AccountStatus.AVAILABLE

    async def test_fetch_usage_info_accepts_xssi_prefixed_response(self):
        client = GeminiClient()
        client._usage_query_signature = _USAGE_TEST_SIGNATURE

        for prefix in (")]}'\n", ")]}'\n\n"):

            async def fake_get(url: str, prefix: str = prefix, **kwargs: Any) -> MagicMock:
                if url == Endpoint.GRAPHQL_USAGE:
                    return _usage_response(200, prefix + _usage_payload())
                raise AssertionError(f"unexpected URL: {url}")

            session = MagicMock(spec=AsyncSession)
            session.get = AsyncMock(side_effect=fake_get)
            client.client = session

            usage = await client.fetch_usage_info()

            assert usage["subscription_tier"] == "TIER1"
            assert len(usage["pools"]) == 2

    async def test_fetch_usage_info_scopes_requests_to_authuser(self):
        client = GeminiClient(authuser=2)
        page_url = "https://gemini.google.com/u/2/usage"
        graphql_url = (
            "https://gemini.google.com/u/2/_/BardChatUi/graphql/schemas/"
            "GEMINI_WEB_GRAPHQL/executeQuery"
        )

        async def fake_get(url: str, **kwargs: Any) -> MagicMock:
            if url == page_url:
                return _usage_response(200, _USAGE_TEST_PAGE_HTML)
            if url == _USAGE_TEST_JS_URL:
                return _usage_response(200, _USAGE_TEST_BUNDLE)
            if url == graphql_url:
                return _usage_response(200, _usage_payload())
            raise AssertionError(f"unexpected URL: {url}")

        session = MagicMock(spec=AsyncSession)
        session.get = AsyncMock(side_effect=fake_get)
        client.client = session

        usage = await client.fetch_usage_info()

        assert usage["subscription_tier"] == "TIER1"
        graphql_call = next(
            call for call in session.get.await_args_list if call.args[0] == graphql_url
        )
        assert "X-Goog-AuthUser" not in graphql_call.kwargs["headers"]
        assert "Origin" not in graphql_call.kwargs["headers"]
        assert graphql_call.kwargs["headers"]["Accept"] == "application/json"
        assert graphql_call.kwargs["headers"]["Sec-Fetch-Mode"] == "cors"
        assert graphql_call.kwargs["headers"]["Referer"] == "https://gemini.google.com/"

    async def test_fetch_usage_info_ignores_untrusted_asset_urls(self):
        client = GeminiClient()

        async def fake_get(url: str, **kwargs: Any) -> MagicMock:
            if url == Endpoint.USAGE_PAGE:
                return _usage_response(
                    200, '<script src="https://evil.example/UsagePageSurface.js"></script>'
                )
            raise AssertionError(f"unexpected URL: {url}")

        session = MagicMock(spec=AsyncSession)
        session.get = AsyncMock(side_effect=fake_get)
        client.client = session

        raised: APIError | None = None
        try:
            await client.fetch_usage_info()
        except APIError as exc:
            raised = exc

        assert raised is not None
        assert session.get.await_count == 1

    async def test_fetch_usage_info_http_errors_do_not_refresh_signature(self):
        for status_code in (400, 403, 429, 500):
            client = GeminiClient()
            client._usage_query_signature = _USAGE_TEST_SIGNATURE
            session = MagicMock(spec=AsyncSession)
            session.get = AsyncMock(return_value=_usage_response(status_code, "error"))
            client.client = session
            raised: APIError | None = None
            try:
                await client.fetch_usage_info()
            except APIError as exc:
                raised = exc

            assert raised is not None
            assert raised.status_code == status_code
            assert session.get.await_count == 1
            assert client.account_status == AccountStatus.AVAILABLE

    async def test_fetch_usage_info_auth_shaped_body_marks_unauthenticated(self):
        for status_code in (403, 429):
            body = json.dumps([{"error": {"status": "UNAUTHENTICATED"}}])
            client = GeminiClient()
            client._usage_query_signature = _USAGE_TEST_SIGNATURE
            session = MagicMock(spec=AsyncSession)
            session.get = AsyncMock(return_value=_usage_response(status_code, body))
            client.client = session
            raised: AuthError | None = None
            try:
                await client.fetch_usage_info()
            except AuthError as exc:
                raised = exc

            assert raised is not None
            assert client.account_status == AccountStatus.UNAUTHENTICATED
            assert session.get.await_count == 1

    async def test_fetch_usage_info_top_level_auth_object_does_not_mark(self):
        body = json.dumps({"error": {"status": "UNAUTHENTICATED"}})
        client = GeminiClient()
        client._usage_query_signature = _USAGE_TEST_SIGNATURE
        session = MagicMock(spec=AsyncSession)
        session.get = AsyncMock(return_value=_usage_response(403, body))
        client.client = session
        raised: APIError | None = None
        try:
            await client.fetch_usage_info()
        except APIError as exc:
            raised = exc

        assert raised is not None
        assert raised.status_code == 403
        assert client.account_status == AccountStatus.AVAILABLE

    async def test_fetch_usage_info_http_200_auth_body_marks_unauthenticated(self):
        body = json.dumps([{"error": {"status": "UNAUTHENTICATED"}}])
        client = GeminiClient()
        client._usage_query_signature = _USAGE_TEST_SIGNATURE
        session = MagicMock(spec=AsyncSession)
        session.get = AsyncMock(return_value=_usage_response(200, body))
        client.client = session
        raised: AuthError | None = None
        try:
            await client.fetch_usage_info()
        except AuthError as exc:
            raised = exc

        assert raised is not None
        assert client.account_status == AccountStatus.UNAUTHENTICATED
        assert session.get.await_count == 1

    async def test_fetch_usage_info_graphql_errors_raise_without_refresh(self):
        client = GeminiClient()
        client._usage_query_signature = _USAGE_TEST_SIGNATURE
        payload = json.dumps(
            [
                {
                    "errors": [
                        {
                            "message": "Usage query failed",
                            "extensions": {
                                "status": {"code": 1008, "status": "RESOURCE_EXHAUSTED"}
                            },
                        }
                    ]
                }
            ]
        )
        session = MagicMock(spec=AsyncSession)
        session.get = AsyncMock(return_value=_usage_response(200, payload))
        client.client = session
        raised: APIError | None = None
        try:
            await client.fetch_usage_info()
        except APIError as exc:
            raised = exc

        assert raised is not None
        assert "Usage query failed" in str(raised)
        assert "1008" in str(raised)
        assert session.get.await_count == 1

    async def test_fetch_usage_info_partial_data_with_graphql_errors_is_used(self):
        client = GeminiClient()
        client._usage_query_signature = _USAGE_TEST_SIGNATURE
        payload = json.loads(_usage_payload())
        payload.append({"errors": [{"message": "partial warning"}]})
        session = MagicMock(spec=AsyncSession)
        session.get = AsyncMock(return_value=_usage_response(200, json.dumps(payload)))
        client.client = session

        usage = await client.fetch_usage_info()

        assert usage["subscription_tier"] == "TIER1"
        assert session.get.await_count == 1

    async def test_fetch_usage_info_rejection_reason_is_surfaced(self):
        client = GeminiClient()
        client._usage_query_signature = _USAGE_TEST_SIGNATURE
        payload = json.dumps([{"data": {"viewer": {"status": {"rejectionReason": "UNAVAILABLE"}}}}])
        session = MagicMock(spec=AsyncSession)
        session.get = AsyncMock(return_value=_usage_response(200, payload))
        client.client = session
        raised: APIError | None = None
        try:
            await client.fetch_usage_info()
        except APIError as exc:
            raised = exc

        assert raised is not None
        assert "UNAVAILABLE" in str(raised)
        assert session.get.await_count == 1

    async def test_fetch_usage_info_rejection_reason_skips_null_payloads(self):
        client = GeminiClient()
        client._usage_query_signature = _USAGE_TEST_SIGNATURE
        payload = json.dumps(
            [
                {"data": {"viewer": {"status": {"rejectionReason": None}}}},
                {"data": {"viewer": {"status": {"rejectionReason": "UNAVAILABLE"}}}},
            ]
        )
        session = MagicMock(spec=AsyncSession)
        session.get = AsyncMock(return_value=_usage_response(200, payload))
        client.client = session
        raised: APIError | None = None
        try:
            await client.fetch_usage_info()
        except APIError as exc:
            raised = exc

        assert raised is not None
        assert "UNAVAILABLE" in str(raised)
        assert session.get.await_count == 1

    async def test_fetch_usage_info_retries_transport_errors_with_live_delays(self):
        client = GeminiClient()
        client._usage_query_signature = _USAGE_TEST_SIGNATURE
        calls = 0
        sleeps: list[float] = []

        async def fake_get(url: str, **kwargs: Any) -> MagicMock:
            nonlocal calls
            calls += 1
            if calls < 3:
                raise OSError("network down")
            return _usage_response(200, _usage_payload())

        async def fake_sleep(delay: float) -> None:
            sleeps.append(delay)

        session = MagicMock(spec=AsyncSession)
        session.get = AsyncMock(side_effect=fake_get)
        client.client = session
        with patch("gemini_webapi.client.asyncio.sleep", side_effect=fake_sleep):
            usage = await client.fetch_usage_info()

        assert usage["subscription_tier"] == "TIER1"
        assert calls == 3
        assert sleeps == [0.15, 0.3]

    async def test_fetch_usage_info_incomplete_body_is_not_retried(self):
        client = GeminiClient()
        client._usage_query_signature = _USAGE_TEST_SIGNATURE
        session = MagicMock(spec=AsyncSession)
        session.get = AsyncMock(return_value=_usage_response(200, ""))
        client.client = session
        raised: APIError | None = None
        try:
            await client.fetch_usage_info()
        except APIError as exc:
            raised = exc

        assert raised is not None
        assert session.get.await_count == 1


class TestProcessSessionAuth(unittest.TestCase):
    def test_authorization_uses_sapisid_hash(self):
        client = MagicMock(spec=AsyncSession)
        jar = Cookies()
        jar.set("SAPISID", "sapisid", domain=".google.com", secure=True)
        jar.set("__Secure-1PAPISID", "one", domain=".google.com", secure=True)
        client.cookies = jar
        session = ProcessSessionClient(
            client,
            language="en",
            build_label="build",
            server_token="server-token",
            api_key="api-key",
            obfuscated_gaia_id="100993285818414993121",
        )

        auth = session._authorization()

        assert auth.startswith("SAPISIDHASH ")
        assert "SAPISID1PHASH " in auth
        assert "SAPISID3PHASH" not in auth
        timestamp, digest = auth.split(" ", 1)[1].split(" ", 1)[0].split("_")[:2]
        expected = hashlib.sha1(
            f"100993285818414993121 {timestamp} sapisid https://gemini.google.com".encode()
        ).hexdigest()
        assert digest == expected

    def test_authorization_is_empty_for_guest_sessions(self):
        client = MagicMock(spec=AsyncSession)
        client.cookies = Cookies()
        session = ProcessSessionClient(
            client,
            language="en",
            build_label="build",
            server_token="server-token",
            api_key="api-key",
        )

        assert session._authorization() == ""

    def test_process_session_url_scopes_authuser_query(self):
        client = MagicMock(spec=AsyncSession)
        client.cookies = Cookies()
        base = "https://geminiweb-pa.clients6.google.com"

        default_session = ProcessSessionClient(
            client,
            language="en",
            build_label="build",
            server_token="server-token",
            api_key="api-key",
            process_session_base_url=base,
        )
        assert default_session.process_session_url == f"{base}/v1/processSession"
        assert "X-Goog-AuthUser:0" in default_session._http_headers({})

        scoped_session = ProcessSessionClient(
            client,
            language="en",
            build_label="build",
            server_token="server-token",
            api_key="api-key",
            authuser=2,
            process_session_base_url=base,
        )
        assert scoped_session.process_session_url == f"{base}/v1/processSession?authuser=2"
        assert "X-Goog-AuthUser:2" in scoped_session._http_headers({})

    def test_all_process_session_requests_scope_authuser_query(self):
        async def run() -> list[str | None]:
            client = MagicMock(spec=AsyncSession)
            client.cookies = Cookies()
            session = ProcessSessionClient(
                client,
                language="en",
                build_label="build",
                server_token="server-token",
                api_key="api-key",
                authuser=2,
                process_session_base_url="https://geminiweb-pa.clients6.google.com",
            )
            bind = MagicMock()
            bind.status_code = 200
            bind.text = '51\n[[0,["c","SID-123","",8,15,30000]]]\n'
            bind.headers = {"x-http-session-id": "gsession-123"}
            client.post = AsyncMock(return_value=bind)
            model = AvailableModel(
                model_id="cf41b0e0dd7d53e5",
                model_name="gemini-hydrogen",
                display_name="Hydrogen",
                description="",
                capacity=1,
                model_number=6,
            )

            await session.connect(model)
            post_call = client.post.await_args
            assert post_call is not None
            urls = [post_call.args[0]]

            frame_response = MagicMock()
            frame_response.status_code = 200
            frame_response.text = ""
            client.post = AsyncMock(return_value=frame_response)
            await session._post_frames([b"x"], offset=0, aid=0)
            post_call = client.post.await_args
            assert post_call is not None
            urls.append(post_call.args[0])

            stream_context = MagicMock()
            client.stream = MagicMock(return_value=stream_context)
            await session.open_stream()
            urls.append(client.stream.call_args.args[1])

            await session.close()
            post_call = client.post.await_args
            assert post_call is not None
            urls.append(post_call.args[0])
            return urls

        urls = asyncio.run(run())
        assert urls == [
            "https://geminiweb-pa.clients6.google.com/v1/processSession?authuser=2",
            "https://geminiweb-pa.clients6.google.com/v1/processSession?authuser=2",
            "https://geminiweb-pa.clients6.google.com/v1/processSession?authuser=2",
            "https://geminiweb-pa.clients6.google.com/v1/processSession?authuser=2",
        ]

    def test_http_auth_status_codes_raise_auth_error(self):
        for status_code in (401,):
            response = MagicMock(spec=Response)
            response.status_code = status_code
            raised: AuthError | None = None
            try:
                _raise_for_status(response, "stream failed")
            except AuthError as exc:
                raised = exc
            assert raised is not None
            assert "authentication failed" in str(raised)
            assert str(status_code) in str(raised)

    def test_http_429_raises_temporarily_blocked(self):
        response = MagicMock(spec=Response)
        response.status_code = 429
        raised: TemporarilyBlockedError | None = None
        try:
            _raise_for_status(response, "stream failed")
        except TemporarilyBlockedError as exc:
            raised = exc
        assert raised is not None
        assert "429" in str(raised)

    def test_http_429_with_quota_body_uses_body_code(self):
        response = MagicMock(spec=Response)
        response.status_code = 429
        response.text = json.dumps(
            {
                "error": {
                    "code": 8,
                    "message": "Resource exhausted",
                    "details": [
                        {
                            "@type": "type.googleapis.com/assistant.boq.bard.application.BardErrorInfo",
                            "code": 1030,
                            "userVisibleErrorMessage": "Hạn mức đã hết",
                            "nextResetTime": "2026-12-17T06:35:48Z",
                        }
                    ],
                }
            }
        )
        raised: UsageLimitExceededError | None = None
        try:
            _raise_for_status(response, "stream failed")
        except UsageLimitExceededError as exc:
            raised = exc
        assert raised is not None
        assert raised.code == 1030
        assert raised.reset_time is not None

    def test_http_429_with_model_error_body_uses_body_code(self):
        response = MagicMock(spec=Response)
        response.status_code = 429
        response.text = json.dumps(
            {
                "error": {
                    "code": 429,
                    "details": [
                        {
                            "code": 1052,
                            "message": "Model header invalid",
                        }
                    ],
                }
            }
        )
        raised: ModelInvalidError | None = None
        try:
            _raise_for_status(response, "stream failed")
        except ModelInvalidError as exc:
            raised = exc
        assert raised is not None

    def test_http_429_with_generic_body_code_stays_temporarily_blocked(self):
        response = MagicMock(spec=Response)
        response.status_code = 429
        response.text = json.dumps({"error": {"code": 8, "message": "Resource exhausted"}})
        raised: TemporarilyBlockedError | None = None
        try:
            _raise_for_status(response, "stream failed")
        except TemporarilyBlockedError as exc:
            raised = exc
        assert raised is not None

    def test_http_429_with_named_resource_exhausted_body_stays_temporarily_blocked(self):
        response = MagicMock(spec=Response)
        response.status_code = 429
        response.text = json.dumps(
            {
                "error": {
                    "code": 8,
                    "status": "RESOURCE_EXHAUSTED",
                    "message": "Resource exhausted",
                }
            }
        )
        raised: TemporarilyBlockedError | None = None
        try:
            _raise_for_status(response, "stream failed")
        except TemporarilyBlockedError as exc:
            raised = exc
        assert raised is not None

    def test_non_auth_http_failures_remain_api_error(self):
        for status_code in (403, 500):
            response = MagicMock(spec=Response)
            response.status_code = status_code
            raised: APIError | None = None
            try:
                _raise_for_status(response, "stream failed")
            except APIError as exc:
                raised = exc
            assert raised is not None
            assert raised.status_code == status_code
            assert raised.response is response
            assert f"processSession stream failed with status {status_code}" in str(raised)

    def test_http_200_is_not_an_error(self):
        response = MagicMock(spec=Response)
        response.status_code = 200
        _raise_for_status(response, "stream failed")


class _FakeStreamResponse:
    status_code = 200
    status = 200

    def __init__(self, chunks: list[bytes] | None = None):
        self.headers: dict[str, str] = {}
        self.chunks = chunks or []

    def aiter_content(self):
        async def gen():
            for chunk in self.chunks:
                yield chunk

        return gen()


class _FakeStreamContext:
    def __init__(self, response: _FakeStreamResponse | None = None):
        self.response = response or _FakeStreamResponse()

    async def __aenter__(self):
        return self.response

    async def __aexit__(self, *args):
        return False


class TestProcessSessionStreamTimeouts(unittest.IsolatedAsyncioTestCase):
    async def test_timeout_before_done_is_retryable(self):
        class HangingResponse(_FakeStreamResponse):
            def aiter_content(self):
                async def gen():
                    await asyncio.sleep(10)
                    yield b""

                return gen()

        client = MagicMock(spec=AsyncSession)
        jar = Cookies()
        jar.set("SAPISID", "sapisid", domain=".google.com", secure=True)
        client.cookies = jar
        session = ProcessSessionClient(
            client,
            language="en",
            build_label="build",
            server_token="server-token",
            api_key="api-key",
            process_session_base_url="https://geminiweb-pa.clients6.google.com",
        )
        session.open_stream = AsyncMock(  # type: ignore[method-assign]
            return_value=_FakeStreamContext(HangingResponse())
        )
        session._finish_stream = AsyncMock()  # type: ignore[method-assign]

        raised: APIError | None = None
        try:
            async for _ in session.stream(first_frame_timeout=0.01, idle_timeout=0.01):
                pass
        except APIError as exc:
            raised = exc
        assert raised is not None
        assert raised.retryable is True
        assert "timed out" in str(raised)

    async def test_stream_finishes_immediately_after_done_and_token(self):
        class HangingAfterFramesResponse(_FakeStreamResponse):
            def aiter_content(self):
                async def gen():
                    for chunk in self.chunks:
                        yield chunk
                    await asyncio.sleep(10)
                    yield b""

                return gen()

        client = MagicMock(spec=AsyncSession)
        jar = Cookies()
        jar.set("SAPISID", "sapisid", domain=".google.com", secure=True)
        client.cookies = jar
        session = ProcessSessionClient(
            client,
            language="en",
            build_label="build",
            server_token="server-token",
            api_key="api-key",
            process_session_base_url="https://geminiweb-pa.clients6.google.com",
        )
        session.sid = "SID"
        session.gsessionid = "gsession"
        session._closed = False
        response = MagicMock()
        response.status_code = 200
        response.text = "8\n[0,0,7]\n"
        session.client.post = AsyncMock(return_value=response)
        done_payload = encode_message(
            {2: {7: {1: {4: {4: {5: {1: "rc_1", 2: {1: "4"}, 9: {1: 2}}}}}}}}
        )
        token_payload = encode_message(
            {2: {7: {1: {4: {4: {2: {1: "c_1", 2: "r_1"}, 26: "AwAAAAAAAAAQtok"}}}}}}
        )
        frame1 = json.dumps([[10, [base64.b64encode(done_payload).decode()]]]).encode()
        frame2 = json.dumps([[11, [base64.b64encode(token_payload).decode()]]]).encode()
        chunk = f"{len(frame1)}\n".encode() + frame1 + f"{len(frame2)}\n".encode() + frame2
        session.open_stream = AsyncMock(
            return_value=_FakeStreamContext(HangingAfterFramesResponse([chunk]))
        )

        async def collect():
            return [event async for event in session.stream(idle_timeout=5.0)]

        events = await asyncio.wait_for(collect(), timeout=1.0)
        assert [event.seq for event in events] == [10, 11]
        calls = session.client.post.await_args_list
        assert len(calls) == 2
        assert calls[0].kwargs["data"]["ofs"] == "2"
        assert calls[0].kwargs["timeout"] == 10
        assert calls[1].kwargs["params"]["TYPE"] == "terminate"

    async def test_stream_closes_webchannel_when_consumer_stops_early(self):
        client = MagicMock(spec=AsyncSession)
        client.cookies = Cookies()
        response = MagicMock()
        response.status_code = 200
        response.text = "8\n[0,0,7]\n"
        post_mock = AsyncMock(return_value=response)
        client.post = post_mock
        session = ProcessSessionClient(
            client,
            language="en",
            build_label="build",
            server_token="server-token",
            api_key="api-key",
            process_session_base_url="https://geminiweb-pa.clients6.google.com",
        )
        session.sid = "SID"
        session.gsessionid = "gsession"
        session._closed = False
        done_payload = encode_message(
            {2: {7: {1: {4: {4: {5: {1: "rc_1", 2: {1: "4"}, 9: {1: 2}}}}}}}}
        )
        frame = json.dumps([[10, [base64.b64encode(done_payload).decode()]]]).encode()
        chunk = f"{len(frame)}\n".encode() + frame
        session.open_stream = AsyncMock(
            return_value=_FakeStreamContext(_FakeStreamResponse([chunk]))
        )

        agen = session.stream()
        event = await agen.__anext__()
        assert event.seq == 10
        await agen.aclose()

        assert session._closed is True
        assert post_mock.await_args is not None
        assert post_mock.await_args.kwargs["params"]["TYPE"] == "terminate"

    async def test_end_frame_auth_error_is_not_swallowed(self):
        client = MagicMock(spec=AsyncSession)
        client.cookies = Cookies()
        response = MagicMock()
        response.status_code = 401
        client.post = AsyncMock(return_value=response)
        session = ProcessSessionClient(
            client,
            language="en",
            build_label="build",
            server_token="server-token",
            api_key="api-key",
            process_session_base_url="https://geminiweb-pa.clients6.google.com",
        )
        session.sid = "SID"
        session.gsessionid = "gsession"
        session._closed = False

        raised: AuthError | None = None
        try:
            await session._finish_stream()
        except AuthError as exc:
            raised = exc
        assert raised is not None
        assert session._closed is True


class TestProcessSessionPayloads(unittest.TestCase):
    def _session(self) -> ProcessSessionClient:
        client = MagicMock(spec=AsyncSession)
        jar = Cookies()
        jar.set("SAPISID", "sapisid", domain=".google.com", secure=True)
        client.cookies = jar
        return ProcessSessionClient(
            client,
            language="vi",
            build_label="build",
            server_token="server-token",
            api_key="api-key",
            process_session_base_url="https://geminiweb-pa.clients6.google.com",
        )

    def test_context_payload_matches_captured_fields(self):
        session = self._session()
        model = AvailableModel(
            model_id="cf41b0e0dd7d53e5",
            model_name="gemini-hydrogen",
            display_name="Hydrogen",
            description="",
            capacity=1,
            model_number=6,
            slug="gemini-hydrogen",
        )

        message = parse_message(session._context_payload(model, None, False, "low"))

        assert get_string(message, [1, 1, 2]) == "cf41b0e0dd7d53e5"
        assert get_string(message, [1, 1, 3]) == "vi"
        assert get_path(message, [1, 2]) == 0
        assert get_path(message, [1, 1, 5]) == {1: 1, 5: 1}
        conversation = get_path(message, [1, 8, 5, 1])
        assert get_path(conversation, [7]) == {1: 0}
        assert conversation[8] == 1
        assert get_path(conversation, [18, 1, 1]) == 0
        assert get_path(conversation, [23, 8]) == {1: 1, 5: 1}
        assert conversation[31] == bytes([4, 52, 27, 28, 48, 16, 19, 12, 41])
        assert get_string(conversation, [60]) == get_string(message, [1, 1, 4])
        assert conversation[80] == 1  # Hydrogen -> MODE_CATEGORY_FAST
        assert conversation[81] == 1  # low -> THINKING_LEVEL_STANDARD

    def test_context_payload_reflects_personal_context_and_account_settings(self):
        session = self._session()
        model = AvailableModel(
            model_id="cf41b0e0dd7d53e5",
            model_name="gemini-hydrogen",
            display_name="Hydrogen",
            description="",
            capacity=1,
            model_number=6,
            slug="gemini-hydrogen",
        )

        session.personal_context_disabled = False
        enabled = parse_message(session._context_payload(model, None, False, "low"))
        assert get_path(enabled, [1, 8, 5, 1])[68] == 0

        session.personal_context_disabled = True
        disabled = parse_message(session._context_payload(model, None, False, "low"))
        assert get_path(disabled, [1, 8, 5, 1])[68] == 1

        temporary = parse_message(session._context_payload(model, None, True, "low"))
        assert get_path(temporary, [1, 8, 5, 1])[68] == 0

        session.personal_context_disabled = None
        unavailable = parse_message(session._context_payload(model, None, False, "low"))
        assert 68 not in get_path(unavailable, [1, 8, 5, 1])

        session.memory_options_enabled = False
        session.auto_model_selection_enabled = False
        settings_false = parse_message(session._context_payload(model, None, False, "low"))
        conversation = get_path(settings_false, [1, 8, 5, 1])
        assert get_path(conversation, [42]) == {1: 2}
        assert conversation[92] == 0

        session.memory_options_enabled = True
        session.auto_model_selection_enabled = True
        settings_true = parse_message(session._context_payload(model, None, False, "low"))
        conversation = get_path(settings_true, [1, 8, 5, 1])
        assert get_path(conversation, [42]) == {1: 1}
        assert conversation[92] == 1

    def test_thinking_levels_map_to_request_field_81(self):
        session = self._session()
        model = AvailableModel(
            model_id="e6fa609c3fa255c0",
            model_name="gemini-neon",
            display_name="Neon",
            description="",
            capacity=2,
            model_number=3,
            slug="gemini-neon",
            thinking=True,
        )

        for level, expected in (("low", 1), ("medium", 4), ("high", 2), (None, 1)):
            message = parse_message(session._context_payload(model, None, False, level))
            conversation = get_path(message, [1, 8, 5, 1])
            assert conversation[80] == 3  # Neon -> MODE_CATEGORY_PRO
            assert conversation[81] == expected

    def test_invalid_thinking_level_is_rejected(self):
        session = self._session()
        model = AvailableModel(
            model_id="e6fa609c3fa255c0",
            model_name="gemini-neon",
            display_name="Neon",
            description="",
            capacity=2,
            model_number=3,
        )

        raised = False
        try:
            session._context_payload(model, None, False, "extreme")
        except ValueError:
            raised = True
        assert raised

    def test_context_payload_marks_existing_chat(self):
        session = self._session()
        model = AvailableModel(
            model_id="cf41b0e0dd7d53e5",
            model_name="gemini-hydrogen",
            display_name="Hydrogen",
            description="",
            capacity=1,
            model_number=6,
        )

        message = parse_message(
            session._context_payload(
                model,
                ["c_abc", "r_def", "rc_ghi"],
                False,
                "low",
                turn_index=1,
                conversation_token="tok123",
            )
        )
        conversation = get_path(message, [1, 8, 5, 1])

        assert get_path(conversation, [18, 1, 1]) == 1
        assert get_string(conversation, [72, 1]) == "c_abc"
        assert get_string(conversation, [72, 8]) == "tok123"

    def test_prompt_and_end_payloads(self):
        session = self._session()

        prompt = parse_message(session._prompt_payload("hello"))
        assert get_path(prompt, [2, 1]) == 1
        assert get_string(prompt, [2, 9, 1]) == "hello"

        end = parse_message(session._end_payload())
        assert get_path(end, [4, 1]) == 1

    def test_send_context_posts_single_context_frame(self):
        session = self._session()
        session.sid = "SID"
        session.gsessionid = "gsession"
        session._closed = False
        model = AvailableModel(
            model_id="cf41b0e0dd7d53e5",
            model_name="gemini-hydrogen",
            display_name="Hydrogen",
            description="",
            capacity=1,
            model_number=1,
            slug="gemini-hydrogen",
        )
        response = MagicMock()
        response.status_code = 200
        response.text = "8\n[0,0,7]\n"
        session.client.post = AsyncMock(return_value=response)

        asyncio.run(session.send_context(model, None))

        assert session.client.post.await_args is not None
        kwargs = session.client.post.await_args.kwargs
        data = kwargs["data"]
        assert kwargs["params"]["AID"] == "0"
        assert data["count"] == "1"
        assert data["ofs"] == "0"
        assert "req1___data__" not in data
        context = parse_message(base64.b64decode(data["req0___data__"]))
        assert get_string(context, [1, 1, 2]) == "cf41b0e0dd7d53e5"
        assert get_path(context, [1, 8, 5, 4])

        session.client.post.reset_mock()
        session._last_aid = 9
        asyncio.run(session.send_end())
        assert session.client.post.await_args is not None
        end_kwargs = session.client.post.await_args.kwargs
        assert end_kwargs["params"]["AID"] == "9"
        assert end_kwargs["data"]["ofs"] == "2"
        assert base64.b64decode(end_kwargs["data"]["req0___data__"]) == session._end_payload()

    def test_stream_posts_prompt_after_opening_stream(self):
        session = self._session()
        session.sid = "SID"
        session.gsessionid = "gsession"
        session._closed = False
        response = MagicMock()
        response.status_code = 200
        response.text = "8\n[0,0,7]\n"
        session.client.post = AsyncMock(return_value=response)
        session.open_stream = AsyncMock(return_value=_FakeStreamContext())
        prompt_payload = session.prompt_payload("hello")

        async def collect():
            return [event async for event in session.stream(prompt_payload=prompt_payload)]

        assert asyncio.run(collect()) == []
        calls = session.client.post.await_args_list
        assert len(calls) == 3
        prompt_kwargs = calls[0].kwargs
        assert prompt_kwargs["params"]["AID"] == "0"
        assert prompt_kwargs["data"]["count"] == "1"
        assert prompt_kwargs["data"]["ofs"] == "1"
        assert base64.b64decode(prompt_kwargs["data"]["req0___data__"]) == prompt_payload
        end_kwargs = calls[1].kwargs
        assert end_kwargs["params"]["AID"] == "0"
        assert end_kwargs["data"]["ofs"] == "2"
        assert base64.b64decode(end_kwargs["data"]["req0___data__"]) == session._end_payload()

    def test_stream_collects_trailing_conversation_token_after_done(self):
        session = self._session()
        session.sid = "SID"
        session.gsessionid = "gsession"
        session._closed = False
        response = MagicMock()
        response.status_code = 200
        response.text = "8\n[0,0,7]\n"
        session.client.post = AsyncMock(return_value=response)
        done_payload = encode_message(
            {2: {7: {1: {4: {4: {5: {1: "rc_1", 2: {1: "4"}, 9: {1: 2}}}}}}}}
        )
        token_payload = encode_message(
            {2: {7: {1: {4: {4: {2: {1: "c_1", 2: "r_1"}, 26: "AwAAAAAAAAAQtok"}}}}}}
        )
        frame1 = json.dumps([[10, [base64.b64encode(done_payload).decode()]]]).encode()
        frame2 = json.dumps([[11, [base64.b64encode(token_payload).decode()]]]).encode()
        chunk = f"{len(frame1)}\n".encode() + frame1 + f"{len(frame2)}\n".encode() + frame2
        session.open_stream = AsyncMock(
            return_value=_FakeStreamContext(_FakeStreamResponse([chunk]))
        )

        async def collect():
            return [event async for event in session.stream()]

        events = asyncio.run(collect())
        assert [event.seq for event in events] == [10, 11]
        assert events[0].done is True
        assert events[1].conversation_token == "AwAAAAAAAAAQtok"
        calls = session.client.post.await_args_list
        assert len(calls) >= 1
        assert calls[0].kwargs["params"]["AID"] == "11"
        assert calls[0].kwargs["data"]["ofs"] == "2"

    def test_stream_tracks_aid_across_ignored_frames(self):
        session = self._session()
        session.sid = "SID"
        session.gsessionid = "gsession"
        session._closed = False
        response = MagicMock()
        response.status_code = 200
        response.text = "8\n[0,0,7]\n"
        session.client.post = AsyncMock(return_value=response)
        done_payload = encode_message(
            {2: {7: {1: {4: {4: {5: {1: "rc_1", 2: {1: "4"}, 9: {1: 2}}}}}}}}
        )
        frame1 = json.dumps([[10, [base64.b64encode(done_payload).decode()]]]).encode()
        frame2 = json.dumps([[15, ["noop"]]]).encode()
        chunk = f"{len(frame1)}\n".encode() + frame1 + f"{len(frame2)}\n".encode() + frame2
        session.open_stream = AsyncMock(
            return_value=_FakeStreamContext(_FakeStreamResponse([chunk]))
        )

        async def collect():
            return [event async for event in session.stream()]

        events = asyncio.run(collect())
        assert [event.seq for event in events] == [10]
        calls = session.client.post.await_args_list
        assert len(calls) >= 1
        assert calls[0].kwargs["params"]["AID"] == "15"
        assert calls[0].kwargs["data"]["ofs"] == "2"

    def test_connect_parses_bind_response(self):
        session = self._session()
        response = MagicMock()
        response.status_code = 200
        response.text = '51\n[[0,["c","SID-123","",8,15,30000]]]\n'
        response.headers = {"x-http-session-id": "gsession-123"}
        session.client.post = AsyncMock(return_value=response)
        model = AvailableModel(
            model_id="cf41b0e0dd7d53e5",
            model_name="gemini-hydrogen",
            display_name="Hydrogen",
            description="",
            capacity=1,
            model_number=6,
        )

        asyncio.run(session.connect(model))

        assert session.sid == "SID-123"
        assert session.gsessionid == "gsession-123"
        assert session.connected
        assert session.client.post.await_args is not None
        http_headers = session.client.post.await_args.kwargs["params"]["$httpHeaders"]
        model_header_line = next(
            line
            for line in http_headers.split("\r\n")
            if line.startswith("x-goog-ext-525001261-bin:")
        )
        binary = parse_message(base64.b64decode(model_header_line.split(":", 1)[1]))
        assert binary[8] == 0

    def test_connect_marks_temporary_chat_in_model_header(self):
        session = self._session()
        response = MagicMock()
        response.status_code = 200
        response.text = '51\n[[0,["c","SID-123","",8,15,30000]]]\n'
        response.headers = {"x-http-session-id": "gsession-123"}
        session.client.post = AsyncMock(return_value=response)
        model = AvailableModel(
            model_id="cf41b0e0dd7d53e5",
            model_name="gemini-hydrogen",
            display_name="Hydrogen",
            description="",
            capacity=1,
            model_number=6,
        )

        asyncio.run(session.connect(model, temporary=True))

        assert session.client.post.await_args is not None
        http_headers = session.client.post.await_args.kwargs["params"]["$httpHeaders"]
        model_header_line = next(
            line
            for line in http_headers.split("\r\n")
            if line.startswith("x-goog-ext-525001261-bin:")
        )
        binary = parse_message(base64.b64decode(model_header_line.split(":", 1)[1]))
        assert binary[8] == 1

    def test_connect_uses_promo_capacity_field_13(self):
        session = self._session()
        response = MagicMock()
        response.status_code = 200
        response.text = '51\n[[0,["c","SID-123","",8,15,30000]]]\n'
        response.headers = {"x-http-session-id": "gsession-123"}
        session.client.post = AsyncMock(return_value=response)
        model = AvailableModel(
            model_id="cf41b0e0dd7d53e5",
            model_name="gemini-auto",
            display_name="Auto",
            description="",
            capacity=2,
            capacity_field=13,
            model_number=6,
        )

        asyncio.run(session.connect(model))

        assert session.client.post.await_args is not None
        http_headers = session.client.post.await_args.kwargs["params"]["$httpHeaders"]
        model_header_line = next(
            line
            for line in http_headers.split("\r\n")
            if line.startswith("x-goog-ext-525001261-bin:")
        )
        binary = parse_message(base64.b64decode(model_header_line.split(":", 1)[1]))
        assert binary[13] == 2
        assert 12 not in binary

    def test_prompt_payload_carries_skill_ids_and_attachments(self):
        session = self._session()
        prompt = parse_message(
            session._prompt_payload(
                "@skill hi",
                attachments=[
                    {
                        "url": "https://example.com/a",
                        "filename": "a.txt",
                        "mime_type": "text/plain",
                        "uuid": "att-1",
                    }
                ],
                skill_ids=["skill-1", "skill-2"],
            )
        )

        assert get_string(prompt, [2, 9, 1]) == "@skill hi"
        resources = get_path(prompt, [2, 9, 3])
        assert resources[1] == [b"skill-1", b"skill-2"]
        assert get_string(resources, [3, 2]) == "a.txt"

    def test_context_payload_marks_deep_research(self):
        session = self._session()
        model = AvailableModel(
            model_id="e6fa609c3fa255c0",
            model_name="gemini-neon",
            display_name="Neon",
            description="",
            capacity=2,
            model_number=3,
            slug="gemini-neon",
        )

        message = parse_message(
            session._context_payload(
                model,
                None,
                False,
                "low",
                media_selection=resolve_media_selection("deep_research"),
            )
        )
        conversation = get_path(message, [1, 8, 5, 1])

        assert get_path(message, [1, 1, 5])[3] == b"\x01"
        assert get_path(conversation, [1, 10])[7] == b""
        assert conversation[50] == 1
        assert get_path(conversation, [55, 1, 1])[1] == b"\x01"
        assert get_path(conversation, [56])[1] == b"\x01"
        assert get_path(conversation, [23, 8])[3] == b"\x01"

    def test_localized_auto_model_uses_live_mode_category_field_80(self):
        session = self._session()
        model = AvailableModel.from_rpc(
            [
                "8c46e95b1a07cecc",
                "Auto",
                "Adapts to your needs",
                None,
                None,
                None,
                None,
                False,
                "",
                1,
                "Auto",
                "Auto",
                "Adapts to your needs",
                None,
                None,
                False,
                "",
                6,
            ]
        )
        assert model is not None

        message = parse_message(session._context_payload(model, None, False, None))
        conversation = get_path(message, [1, 8, 5, 1])

        assert conversation[80] == 6

    def test_send_context_deep_research_and_prompt_use_live_sequence(self):
        session = self._session()
        session.sid = "SID"
        session.gsessionid = "gsession"
        session._closed = False
        model = AvailableModel(
            model_id="e6fa609c3fa255c0",
            model_name="gemini-neon",
            display_name="Neon",
            description="",
            capacity=2,
            model_number=3,
            slug="gemini-neon",
        )
        response = MagicMock()
        response.status_code = 200
        response.text = "8\n[0,0,7]\n"
        session.client.post = AsyncMock(return_value=response)

        asyncio.run(
            session.send_context(
                model,
                None,
                media_selection=resolve_media_selection("deep_research"),
            )
        )

        assert session.client.post.await_args is not None
        context_kwargs = session.client.post.await_args.kwargs
        assert context_kwargs["params"]["AID"] == "0"
        assert context_kwargs["data"]["ofs"] == "0"
        context = parse_message(base64.b64decode(context_kwargs["data"]["req0___data__"]))
        assert get_path(context, [1, 8, 5, 1])[50] == 1

        session.client.post.reset_mock()
        session.open_stream = AsyncMock(return_value=_FakeStreamContext())
        prompt_payload = session.prompt_payload("hello")

        async def collect():
            return [event async for event in session.stream(prompt_payload=prompt_payload)]

        assert asyncio.run(collect()) == []
        first = session.client.post.await_args_list[0].kwargs
        assert first["params"]["AID"] == "0"
        assert first["data"]["ofs"] == "1"
        assert base64.b64decode(first["data"]["req0___data__"]) == prompt_payload


class TestLivePayloadParity(unittest.TestCase):
    def _session(self) -> ProcessSessionClient:
        client = MagicMock(spec=AsyncSession)
        jar = Cookies()
        jar.set("SAPISID", "sapisid", domain=".google.com", secure=True)
        client.cookies = jar
        return ProcessSessionClient(
            client,
            language="vi",
            build_label="build",
            server_token="server-token",
            api_key="api-key",
            process_session_base_url="https://geminiweb-pa.clients6.google.com",
        )

    def _model(self) -> AvailableModel:
        return AvailableModel(
            model_id="8c46e95b1a07cecc",
            model_name="gemini-auto",
            display_name="Auto",
            description="",
            capacity=1,
            model_number=6,
            mode_category=6,
        )

    def test_edit_prompt_context_matches_captured_fields(self):
        session = self._session()
        message = parse_message(
            session._context_payload(
                self._model(),
                ["c_abc", "r_def", "rc_ghi"],
                False,
                None,
                prompt="Edited prompt",
                edit=True,
            )
        )
        conversation = get_path(message, [1, 8, 5, 1])
        assert conversation[50] == 0
        assert conversation[73] == 2
        assert get_string(conversation, [3, 1]) == "c_abc"
        assert parse_message(conversation[3])[2] == b""
        assert 18 not in conversation
        assert 72 not in conversation
        assert get_string(conversation, [1, 1]) == "Edited prompt"
        assert conversation[56] == b""

    def test_edit_prompt_carries_target_parent_ids(self):
        session = self._session()
        message = parse_message(
            session._context_payload(
                self._model(),
                ["c_abc", "r_def", "rc_ghi"],
                False,
                None,
                prompt="Edited prompt",
                edit=True,
                edit_parent_rid="r_parent",
                edit_parent_rcid="rc_parent",
            )
        )
        conversation = get_path(message, [1, 8, 5, 1])
        assert get_string(conversation, [3, 2]) == "r_parent"
        assert get_string(conversation, [3, 3]) == "rc_parent"
        assert conversation[73] == 2
        assert 18 not in conversation

    def test_edit_prompt_carries_in_memory_conversation_token(self):
        session = self._session()
        message = parse_message(
            session._context_payload(
                self._model(),
                ["c_abc", "r_def", "rc_ghi"],
                False,
                None,
                prompt="Edited prompt",
                edit=True,
                conversation_token="AwAAAAAAAAAQANM7",
            )
        )
        conversation = get_path(message, [1, 8, 5, 1])
        assert get_string(conversation, [3, 10]) == "AwAAAAAAAAAQANM7"

    def test_task_mode_context_matches_captured_fields(self):
        session = self._session()
        hydrogen = AvailableModel(
            model_id="56fdd199312815e2",
            model_name="gemini-4-hydrogen",
            display_name="4 Hydrogen",
            description="",
            capacity=1,
            model_number=1,
            mode_category=1,
        )
        initial = parse_message(
            session._context_payload(
                hydrogen,
                None,
                False,
                None,
                prompt="Task prompt",
                task_mode=True,
            )
        )
        conv = get_path(initial, [1, 8, 5, 1])
        assert conv[50] == 40
        assert conv[80] == 1
        assert conv[84] == 1
        assert 81 not in conv
        # Task creation sends the prompt only in the prompt frame.
        assert parse_message(conv[1])[1] == b""

        followup = parse_message(
            session._context_payload(
                hydrogen,
                ["c_task", "r_parent", "rc_parent"],
                False,
                None,
                prompt="Follow up",
                task_mode=True,
                turn_index=1,
            )
        )
        conv2 = get_path(followup, [1, 8, 5, 1])
        assert conv2[50] == 40
        assert 84 not in conv2
        assert conv2[81] == 1
        assert get_string(conv2, [72, 1]) == "c_task"
        assert parse_message(conv2[1])[1] == b""

    def test_send_context_coalesces_prompt_frames_when_requested(self):
        session = self._session()
        session.sid = "SID"
        session.gsessionid = "gsession"
        session._closed = False
        response = MagicMock()
        response.status_code = 200
        response.text = "8\n[0,0,7]\n"
        session.client.post = AsyncMock(return_value=response)
        prompt_payload = session.prompt_payload("hello")

        asyncio.run(
            session.send_context(
                self._model(),
                ["c_abc", "r_def", "rc_ghi"],
                prompt="hello",
                edit=True,
                prompt_payload=prompt_payload,
            )
        )

        assert session.client.post.await_args is not None
        kwargs = session.client.post.await_args.kwargs
        assert kwargs["data"]["count"] == "2"
        assert kwargs["data"]["ofs"] == "0"
        context = parse_message(base64.b64decode(kwargs["data"]["req0___data__"]))
        assert get_path(context, [1, 8, 5, 1])[73] == 2
        assert base64.b64decode(kwargs["data"]["req1___data__"]) == prompt_payload

    def test_guided_learning_follow_up_context_matches_captured_fields(self):
        session = self._session()
        suggestion = FollowUpSuggestion(
            label="Quick quiz",
            query="Make a 3-question quiz",
            query_intent="CANVAS_QUIZ",
        )
        message = parse_message(
            session._context_payload(
                self._model(),
                ["c_abc", "r_def", "rc_ghi"],
                False,
                None,
                prompt=suggestion.query,
                media_selection=resolve_media_selection("guided_learning"),
                follow_up=resolve_follow_up(suggestion),
                turn_index=1,
            )
        )
        conversation = get_path(message, [1, 8, 5, 1])
        assert get_path(message, [1, 1, 5])[3] == b"\x06"
        assert conversation[50] == 24
        assert conversation[61] == 13
        assert get_string(conversation, [85, 1]) == "CANVAS_QUIZ"
        assert get_string(conversation, [85, 2]) == "Quick quiz"
        assert get_string(conversation, [1, 1]) == suggestion.query
        assert get_string(conversation, [72, 1]) == "c_abc"
        assert 56 not in conversation

    def test_follow_up_card_without_intent_omits_field_85(self):
        session = self._session()
        suggestion = FollowUpSuggestion(label="Yes", query="Tell me more")
        message = parse_message(
            session._context_payload(
                self._model(),
                ["c_abc", "r_def", "rc_ghi"],
                False,
                None,
                prompt=suggestion.query,
                follow_up=resolve_follow_up(suggestion),
                turn_index=1,
            )
        )
        conversation = get_path(message, [1, 8, 5, 1])
        assert conversation[61] == 13
        assert 85 not in conversation
        assert get_string(conversation, [1, 1]) == suggestion.query

    def test_elicitation_follow_up_context_matches_captured_fields(self):
        session = self._session()
        suggestion = FollowUpSuggestion(
            label="Compare A and B",
            query="Compare A and B in detail.",
            kind="elicitation",
            group_message="Want to go deeper?",
        )
        message = parse_message(
            session._context_payload(
                self._model(),
                ["c_abc", "r_def", "rc_ghi"],
                False,
                None,
                prompt=suggestion.query,
                follow_up=resolve_follow_up(suggestion),
                turn_index=1,
            )
        )
        conversation = get_path(message, [1, 8, 5, 1])
        assert conversation[61] == 12
        assert parse_message(conversation[85])[1] == b""
        assert get_string(conversation, [85, 2]) == "Compare A and B"
        assert get_string(conversation, [1, 1]) == suggestion.query
        assert 3 not in get_path(message, [1, 1, 5])

    def test_send_context_coalesces_prompt_frames_for_follow_up(self):
        session = self._session()
        session.sid = "SID"
        session.gsessionid = "gsession"
        session._closed = False
        response = MagicMock()
        response.status_code = 200
        response.text = "8\n[0,0,7]\n"
        session.client.post = AsyncMock(return_value=response)
        suggestion = FollowUpSuggestion(label="Yes", query="Tell me more")
        prompt_payload = session.prompt_payload(suggestion.query)

        asyncio.run(
            session.send_context(
                self._model(),
                ["c_abc", "r_def", "rc_ghi"],
                prompt=suggestion.query,
                follow_up=resolve_follow_up(suggestion),
                prompt_payload=prompt_payload,
            )
        )

        assert session.client.post.await_args is not None
        kwargs = session.client.post.await_args.kwargs
        assert kwargs["data"]["count"] == "2"
        assert kwargs["data"]["ofs"] == "0"
        context = parse_message(base64.b64decode(kwargs["data"]["req0___data__"]))
        conversation = get_path(context, [1, 8, 5, 1])
        assert conversation[61] == 13
        assert 85 not in conversation
        assert get_string(conversation, [1, 1]) == suggestion.query
        assert base64.b64decode(kwargs["data"]["req1___data__"]) == prompt_payload


class TestUsageLimitErrors(unittest.TestCase):
    def test_quota_error_frame_extracts_bard_error_info_and_reset_time(self):
        frame = {
            "error": {
                "code": 8,
                "message": "Resource exhausted",
                "details": [
                    {
                        "code": 1056,
                        "userVisibleErrorMessage": "You've reached your image limit.",
                        "bardErrorInfoExtension": {"nextResetTime": "2026-12-17T06:35:48.691494Z"},
                    }
                ],
            }
        }
        raised: UsageLimitExceededError | None = None
        try:
            raise_if_error(frame)
        except UsageLimitExceededError as exc:
            raised = exc
        assert raised is not None
        assert raised.code == 1056
        assert raised.reset_time is not None
        assert raised.reset_time.year == 2026
        assert "2026-12-17" in str(raised)

    def test_quota_error_accepts_live_enum_code_name(self):
        frame = {
            "error": {
                "code": 8,
                "details": [
                    {
                        "code": "USER_OUT_OF_THINKING_PROMPT_QUOTA",
                        "message": "Usage limit",
                        "next_reset_time": {"seconds": 1797480000, "nanos": 0},
                    }
                ],
            }
        }
        raised: UsageLimitExceededError | None = None
        try:
            raise_if_error(frame)
        except UsageLimitExceededError as exc:
            raised = exc
        assert raised is not None
        assert raised.code == 1037
        assert raised.reset_time is not None

    def test_location_block_is_not_classified_by_legacy_message(self):
        frame = {"error": {"code": 1060, "message": "IP temporarily blocked"}}
        try:
            raise_if_error(frame)
        except APIError:
            pass
        else:
            raise AssertionError("expected APIError")

    def test_error_code_429_raises_temporarily_blocked(self):
        frame = {"error": {"code": 429, "message": "Đã đạt giới hạn"}}
        try:
            raise_if_error(frame)
        except TemporarilyBlockedError:
            pass
        else:
            raise AssertionError("expected TemporarilyBlockedError")

    def test_auth_error_code_variants_raise_auth_error(self):
        frames = (
            {"error": {"code": 16, "message": "unauthenticated"}},
            {"error": {"code": 1016, "message": "unauthenticated"}},
            {"error": {"code": "UNAUTHENTICATED", "message": "unauthenticated"}},
            {"error": {"status": "UNAUTHENTICATED", "message": "unauthenticated"}},
        )
        for frame in frames:
            raised: AuthError | None = None
            try:
                raise_if_error(frame)
            except AuthError as exc:
                raised = exc
            assert raised is not None

    def test_http_auth_shaped_error_body_raises_auth_error(self):
        response = MagicMock(spec=Response)
        response.status_code = 403
        response.text = json.dumps([{"error": {"status": "UNAUTHENTICATED"}}])
        raised: AuthError | None = None
        try:
            _raise_for_status(response, "stream failed")
        except AuthError as exc:
            raised = exc
        assert raised is not None

    def test_unknown_error_code_ignores_localized_message(self):
        frame = {"error": {"code": 9999, "message": "usage limit reached"}}
        try:
            raise_if_error(frame)
        except APIError:
            pass
        else:
            raise AssertionError("expected APIError")

    def test_auth_error_frames_raise_auth_error(self):
        frames = (
            {"error": {"code": 401, "message": "Unauthorized"}},
            {"error": {"code": "401", "message": "Unauthorized"}},
        )
        for frame in frames:
            raised: AuthError | None = None
            try:
                raise_if_error(frame)
            except AuthError as exc:
                raised = exc
            assert raised is not None
            assert "authentication failed" in str(raised)

    def test_forbidden_error_frame_is_not_auth_error(self):
        frames = (
            {"error": {"code": 403, "message": "Forbidden"}},
            {
                "error": {
                    "message": "Credentials missing",
                    "details": [{"reason": "CREDENTIALS_MISSING"}],
                }
            },
        )
        for frame in frames:
            raised: APIError | None = None
            try:
                raise_if_error(frame)
            except AuthError:
                raise AssertionError(f"unexpected AuthError for {frame}") from None
            except APIError as exc:
                raised = exc
            assert raised is not None

    def test_reset_time_parsing_handles_iso_json_and_epoch(self):
        assert parse_reset_time("2026-12-17T06:35:48Z").year == 2026
        assert parse_reset_time({"seconds": 100, "nanos": 0}).timestamp() == 100
        assert parse_reset_time(100_000).timestamp() == 100_000
        assert parse_reset_time("not-a-date") == "not-a-date"


class TestImageActionPayloads(unittest.TestCase):
    def test_full_size_payload_matches_live_c8o8fe_shape(self):
        client = GeminiClient()
        raw = [
            [
                [None, None, None, [None, 1, "f.png", "https://img", None, "img-token"]],
                [None, None, None, [None, 1, "f.png", "https://img", None, "img-token"]],
            ],
            ["http://googleusercontent.com/image_generation_content/0"],
            None,
            [
                24,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                False,
                None,
                "imagen_default.complaintflow",
                None,
                123,
                None,
                [
                    None,
                    3,
                    "thought_sig",
                    None,
                    None,
                    "sig",
                    None,
                    ["", "https://download", ""],
                    None,
                    [1, 2],
                    None,
                    "application/protobuf",
                ],
                True,
                [None, None, "Apply edit"],
            ],
            None,
            None,
            None,
            None,
            "im_abc",
            "suffix123",
        ]
        block = client._image_action_block(
            raw, "http://googleusercontent.com/image_generation_content/0"
        )
        assert block[0][3][5] == "img-token"
        assert block[1] == ["http://googleusercontent.com/image_generation_content/0", 0]
        assert block[3][1] == "Apply edit"
        assert block[3][16] == 0
        assert block[3][20] is None
        assert block[8] == "im_abc"
        assert block[9] == "suffix123"

        payload: list[Any] = [block, ["r_1", "rc_1", "c_1", None, "suffix123"], 1, 0, 1]
        assert payload[1][4] == raw[9]

    def test_image_gq_hash_matches_live_fallback(self):
        client = GeminiClient()
        assert client._image_gq_hash("rc_2cf360f976de7eb1", 0, 0) == "e799bd6942d9a121"
        assert client._image_gq_hash("rc_c7686fda2966e724", 0, 0) == "0c29024c2fc7020f"
        raw = [
            [
                [None, None, None, [None, 1, "f.png", "https://img", None, "tok"]],
                [None, None, None, [None, 1, "f.png", "https://img", None, "tok"]],
            ],
            ["http://googleusercontent.com/image_generation_content/0_1166"],
            None,
            [24, "desc"],
        ]
        block = client._image_action_block(
            raw,
            "http://googleusercontent.com/image_generation_content/0_1166",
            response_id="rc_2cf360f976de7eb1",
            image_index=0,
        )
        assert block[9] == "e799bd6942d9a121"

    def test_process_session_task_progress_frame_extraction(self):
        progress = {
            2: {
                7: {
                    1: {
                        4: {
                            4: {
                                7: {
                                    13: {
                                        3: {2: 1, 3: "Draft a short sentence"},
                                        5: {2: "c_test"},
                                        9: "Title",
                                        10: "Description",
                                        14: 1,
                                        15: {1: "rc_test_s0", 2: "Final content"},
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        raw = encode_message(progress)
        events = _extract_task_progress(parse_message(raw))
        assert len(events) == 1
        event = events[0]
        assert event["steps"] == [{"kind": 1, "title": "Draft a short sentence"}]
        assert event["conversation_id"] == "c_test"
        assert event["title"] == "Title"
        assert event["description"] == "Description"
        assert event["completed"] is True
        assert event["response_id"] == "rc_test_s0"
        assert event["response_text"] == "Final content"

        from gemini_webapi.types import TaskProgress

        progress_obj = TaskProgress.from_stream_events(events)
        assert progress_obj is not None
        assert progress_obj.title == "Title"
        assert progress_obj.steps == ["Draft a short sentence"]
        assert progress_obj.completed is True


class TestTaskTypes(unittest.TestCase):
    def test_progress_parses_live_wrapper_events(self):
        from gemini_webapi.types import TaskProgress

        raw = [
            [
                None,
                [],
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                [
                    None,
                    None,
                    [["", 1, "Draft content about green tea"]],
                    "",
                    [4, "c_25f9"],
                    None,
                    None,
                    None,
                    "Green Tea Benefits",
                    "Write a short paragraph about green tea benefits",
                ],
                None,
                None,
                None,
                None,
                1797481627560795,
            ],
            [
                None,
                [],
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                [
                    None,
                    None,
                    None,
                    "",
                    [1, "c_25f9"],
                    None,
                    None,
                    None,
                    "",
                    "",
                    None,
                    None,
                    None,
                    True,
                    ["rc_c2b3_s0", "Write a paragraph about the benefits of green tea."],
                ],
                None,
                None,
                None,
                None,
                1797481630844709,
            ],
        ]
        progress = TaskProgress.from_events(raw)
        assert progress is not None
        assert progress.title == "Green Tea Benefits"
        assert progress.steps == ["Draft content about green tea"]
        assert progress.description == "Write a paragraph about the benefits of green tea."
        assert progress.completed is True
        assert progress.events[-1].response_id == "rc_c2b3_s0"
        assert progress.events[0].timestamp is not None

    def test_goal_parses_live_mxv10b_response(self):
        from gemini_webapi.types import TaskGoal

        goal = TaskGoal.from_rpc(
            [
                "c_25f9",
                "Green Tea Benefits",
                3,
                None,
                "gemini_app",
                None,
                "Write a paragraph about the benefits of green tea.",
                None,
                None,
                "2026-12-17T04:27:06.729795811Z",
                None,
                None,
                None,
                "c_25f9",
                "",
                "Write a paragraph about the benefits of green tea.",
                None,
                [1797481630, 651192963],
                None,
                False,
                [1797481626, 702605901],
            ]
        )
        assert goal is not None
        assert goal.cid == "c_25f9"
        assert goal.title == "Green Tea Benefits"
        assert goal.status == 3
        assert goal.source == "gemini_app"
        assert goal.prompt == "Write a paragraph about the benefits of green tea."
        assert goal.updated_at is not None
        assert goal.created_at is not None
        assert goal.created_at.year == 2026

    def test_remy_schedule_parses_and_builds_update_payload(self):
        from gemini_webapi.types import RemySchedule

        raw = [
            "4453984b-e3b7-4a51-bebb-8b86e06eeaa3",
            "Test schedule capture",
            True,
            [[5]],
            None,
            None,
            "Asia/Saigon",
            "Test note",
            "",
            1,
            None,
            "",
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            "Daily around 5:00 AM",
            1,
        ]
        schedule = RemySchedule.from_rpc(raw)
        assert schedule is not None
        assert schedule.id == "4453984b-e3b7-4a51-bebb-8b86e06eeaa3"
        assert schedule.status == 1
        assert not schedule.paused
        payload = schedule.update_payload(status=2, enabled=False)
        assert payload[0] == schedule.id
        assert payload[2] is None
        assert payload[9] == 2
        assert payload[24] == "Daily around 5:00 AM"
        assert payload[-1] == 1
        paused = RemySchedule.from_rpc([*raw[:9], 2, *raw[10:]])
        assert paused is not None
        assert paused.paused
