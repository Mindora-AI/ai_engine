"""Rolling-summary resilience: length salvage, degraded trim, integrity."""

from __future__ import annotations

import json
import unittest
from unittest.mock import MagicMock, patch

from src.llm.afrique_qwen import AfriqueQwenLLM
from src.llm.conversation import ConversationManager, OversizedMessageError
from src.llm import rolling_summary as rolling_summary_mod
from src.llm.rolling_summary import (
    merge_turns_into_summary,
    parse_rolling_summary_auxiliary_object,
)


class TestRollingSummaryLengthParsing(unittest.TestCase):
    def test_valid_json_at_length_accepted(self):
        payload = json.dumps({"summary_text": "User discussed sleep and work stress."})
        data = parse_rolling_summary_auxiliary_object(payload, "length")
        self.assertEqual(data, {"summary_text": "User discussed sleep and work stress."})

    def test_truncated_json_salvaged_at_length_only(self):
        partial = '{"summary_text": "User discussed sleep and work'
        self.assertIsNone(parse_rolling_summary_auxiliary_object(partial, "stop"))
        data = parse_rolling_summary_auxiliary_object(partial, "length")
        self.assertIsNotNone(data)
        self.assertIn("User discussed", data["summary_text"])

    def test_malformed_without_summary_field_rejected(self):
        self.assertIsNone(
            parse_rolling_summary_auxiliary_object('{"other": "x"}', "length")
        )
        self.assertIsNone(
            parse_rolling_summary_auxiliary_object("not json at all", "length")
        )

    def test_empty_summary_text_rejected(self):
        self.assertIsNone(
            parse_rolling_summary_auxiliary_object('{"summary_text": ""}', "stop")
        )
        self.assertIsNone(
            parse_rolling_summary_auxiliary_object('{"summary_text": "   "}', "length")
        )

    def test_oversized_summary_text_rejected(self):
        huge = "x" * (rolling_summary_mod.DEFAULT_ROLLING_SUMMARY_MAX_CHARS + 5)
        payload = json.dumps({"summary_text": huge})
        self.assertIsNone(parse_rolling_summary_auxiliary_object(payload, "length"))


class TestAfriqueQwenRollingAuxiliaryIsolation(unittest.TestCase):
    def test_memory_auxiliary_still_strict_json(self):
        real = AfriqueQwenLLM.__new__(AfriqueQwenLLM)
        real.temperature = 0.7
        real.top_p = 0.9
        real.max_tokens = 768
        real.n_ctx = 4096
        real.load_model = MagicMock()
        mock_cpp = MagicMock()
        real.load_model.return_value = mock_cpp
        real.count_tokens = MagicMock(return_value=50)
        mock_cpp.create_chat_completion.return_value = {
            "choices": [
                {
                    "finish_reason": "length",
                    "message": {"content": '{"summary_text": "trunc'},
                }
            ]
        }

        with self.assertRaises(json.JSONDecodeError):
            real.generate_auxiliary_json(
                [{"role": "user", "content": "x"}],
                schema={"type": "object", "properties": {"proposals": {}}},
                purpose="memory_extraction",
            )

    def test_rolling_auxiliary_uses_salvage_on_length(self):
        real = AfriqueQwenLLM.__new__(AfriqueQwenLLM)
        real.temperature = 0.7
        real.top_p = 0.9
        real.max_tokens = 768
        real.n_ctx = 4096
        mock_cpp = MagicMock()
        real.load_model = MagicMock(return_value=mock_cpp)
        real.count_tokens = MagicMock(return_value=50)
        mock_cpp.create_chat_completion.return_value = {
            "choices": [
                {
                    "finish_reason": "length",
                    "message": {
                        "content": '{"summary_text": "Recovered rolling summary content'
                    },
                }
            ]
        }

        data = real.generate_auxiliary_json(
            [{"role": "user", "content": "x"}],
            schema=rolling_summary_mod.ROLLING_SUMMARY_SCHEMA,
            purpose="rolling_summary",
        )
        self.assertEqual(data["summary_text"], "Recovered rolling summary content")


class TestDegradedTrimPrepare(unittest.TestCase):
    def setUp(self):
        self.mock_llm = MagicMock(spec=AfriqueQwenLLM)
        self.mock_llm.n_ctx = 200
        self.mock_llm.max_tokens = 40
        self.mock_llm.safety_margin = 8
        self.fold_calls = 0

        def _aux_side_effect(*_args, **_kwargs):
            self.fold_calls += 1
            if self.fold_calls == 1:
                return {"summary_text": "Compressed oldest turn."}
            return None

        self.mock_llm.generate_auxiliary_json.side_effect = _aux_side_effect

        def _count(msgs):
            # system + many history messages + user => over budget
            non_system = [m for m in msgs if m.get("role") != "system"]
            if len(non_system) > 4:
                return 500
            if len(non_system) == 4:
                return 120
            return 40

        self.mock_llm.count_tokens.side_effect = _count

        self.mgr = ConversationManager(
            llm=self.mock_llm,
            n_ctx=200,
            max_tokens=40,
            safety_margin=8,
            system_prompt="Short system.",
        )
        self.mgr.verbatim_tail_turns = 1
        self.mgr.rolling_summary_enabled = True
        self.mgr.messages.extend(
            [
                {"role": "user", "content": "turn-a-user"},
                {"role": "assistant", "content": "turn-a-asst"},
                {"role": "user", "content": "turn-b-user"},
                {"role": "assistant", "content": "turn-b-asst"},
                {"role": "user", "content": "turn-c-user"},
                {"role": "assistant", "content": "turn-c-asst"},
            ]
        )

    def test_second_fold_failure_degraded_trim_recovers(self):
        msgs, hist = self.mgr.prepare_candidate_messages("current user")
        self.assertEqual(self.fold_calls, 2)
        self.assertLessEqual(self.mock_llm.count_tokens(msgs), self.mgr.get_available_budget())
        self.assertEqual(hist[-2]["content"], "turn-c-user")
        self.assertEqual(msgs[-1]["content"], "current user")
        self.assertEqual(sum(1 for m in msgs if m["role"] == "system"), 1)
        # No partial summary committed on prepare — still empty on manager
        self.assertEqual(self.mgr.rolling_summary, "")

    def test_no_third_fold_after_failure_same_prepare(self):
        self.mgr.prepare_candidate_messages("current user")
        self.assertEqual(self.fold_calls, 2)

    def test_failed_prepare_does_not_mutate_committed_history(self):
        before = list(self.mgr.messages)
        self.mgr.prepare_candidate_messages("current user")
        self.assertEqual(self.mgr.messages, before)
        self.assertFalse(self.mgr.rolling_summary.strip())


class TestOversizedWhenTrimExhausted(unittest.TestCase):
    def test_oversized_still_raised_when_no_safe_trim(self):
        mock_llm = MagicMock(spec=AfriqueQwenLLM)
        mock_llm.n_ctx = 120
        mock_llm.max_tokens = 40

        def _count(msgs):
            return 500 if len(msgs) > 3 else 30

        mock_llm.count_tokens.side_effect = _count
        mock_llm.generate_auxiliary_json.return_value = None
        mgr = ConversationManager(
            llm=mock_llm, n_ctx=120, max_tokens=40, system_prompt="Short."
        )
        mgr.verbatim_tail_turns = 1
        mgr.rolling_summary_enabled = True
        mgr.messages.extend(
            [
                {"role": "user", "content": "old-one"},
                {"role": "assistant", "content": "reply-one"},
                {"role": "user", "content": "recent"},
                {"role": "assistant", "content": "ok"},
            ]
        )
        before = list(mgr.messages)
        with self.assertRaises(OversizedMessageError):
            mgr.generate_response("new user message here")
        self.assertEqual(mgr.messages, before)


class TestSuccessfulFoldNoDuplicateSummary(unittest.TestCase):
    def test_two_successful_folds_single_summary_block(self):
        mock_llm = MagicMock(spec=AfriqueQwenLLM)
        calls = {"n": 0}

        def _aux(*_a, **_k):
            calls["n"] += 1
            return {"summary_text": f"Summary stage {calls['n']}."}

        mock_llm.generate_auxiliary_json.side_effect = _aux

        def _count(msgs):
            tail = [m for m in msgs if m.get("role") != "system"]
            if len(tail) > 4:
                return 4000
            return 100

        mock_llm.count_tokens.side_effect = _count
        mock_llm.n_ctx = 4096
        mock_llm.max_tokens = 512

        mgr = ConversationManager(
            llm=mock_llm,
            n_ctx=4096,
            max_tokens=512,
            system_prompt="Base.",
        )
        mgr.verbatim_tail_turns = 1
        mgr.messages.extend(
            [
                {"role": "user", "content": "u1"},
                {"role": "assistant", "content": "a1"},
                {"role": "user", "content": "u2"},
                {"role": "assistant", "content": "a2"},
                {"role": "user", "content": "u3"},
                {"role": "assistant", "content": "a3"},
            ]
        )
        msgs, _ = mgr.prepare_candidate_messages("new")
        block = "[Conversation Summary — older turns compressed"
        self.assertEqual(msgs[0]["content"].count(block), 1)


if __name__ == "__main__":
    unittest.main()