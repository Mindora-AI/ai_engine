"""Regression: rolling summary must not add a second system message."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock

from src.llm.afrique_qwen import AfriqueQwenLLM
from src.llm.conversation import ConversationManager
from src.llm.rolling_summary import merge_rolling_summary_into_system_content
from src.utils.language_detector import LanguageDetectionResult


def _count_reject_two_system_messages(msgs):
    systems = [m for m in msgs if m.get("role") == "system"]
    if len(systems) > 1:
        raise ValueError("System message must be at the beginning.")
    return 100 + sum(len(m.get("content", "")) for m in msgs)


class TestRollingSummaryMessageOrder(unittest.TestCase):
    def setUp(self):
        self.mock_llm = MagicMock(spec=AfriqueQwenLLM)
        self.mock_llm.n_ctx = 4096
        self.mock_llm.max_tokens = 512
        self.mock_llm.count_tokens.side_effect = _count_reject_two_system_messages

        self.manager = ConversationManager(
            llm=self.mock_llm,
            n_ctx=4096,
            max_tokens=512,
            system_prompt="Base system prompt for tests.",
        )

    def _prepare(self, user_text: str, **kwargs):
        return self.manager.prepare_candidate_messages(user_text, **kwargs)

    def test_no_summary_single_system_message(self):
        msgs, _hist = self._prepare("Hello there")
        self.assertEqual(sum(1 for m in msgs if m["role"] == "system"), 1)
        self.assertEqual(msgs[-1], {"role": "user", "content": "Hello there"})
        self.assertNotIn("Conversation Summary", msgs[0]["content"])

    def test_summary_merged_into_leading_system(self):
        self.manager.rolling_summary = "User discussed work stress earlier."
        msgs, _ = self._prepare("Follow up question")
        self.assertEqual(sum(1 for m in msgs if m["role"] == "system"), 1)
        self.assertIn("Conversation Summary", msgs[0]["content"])
        self.assertIn("User discussed work stress earlier.", msgs[0]["content"])

    def test_history_order_unchanged(self):
        self.manager.messages.extend(
            [
                {"role": "user", "content": "Prior user"},
                {"role": "assistant", "content": "Prior assistant"},
            ]
        )
        self.manager.rolling_summary = "Compressed prior context."
        msgs, hist = self._prepare("Current user")
        self.assertEqual(hist[0]["content"], "Prior user")
        self.assertEqual(msgs[-1]["content"], "Current user")
        self.assertEqual(msgs[1:], hist + [msgs[-1]])

    def test_memory_and_rolling_summary_coexist_in_one_system(self):
        lang = LanguageDetectionResult(
            language="en", confidence=0.99, is_reliable=True, is_mixed=False, details={}
        )
        self.manager.rolling_summary = "Older turns about sleep."
        msgs, _ = self._prepare(
            "Hi",
            detected_language=lang,
            persistent_memory_summary="User prefers evening journaling.",
        )
        system = msgs[0]["content"]
        self.assertIn("Approved Persistent Memory", system)
        self.assertIn("evening journaling", system)
        self.assertIn("Conversation Summary", system)
        self.assertIn("Older turns about sleep", system)

    def test_repeated_prepare_does_not_duplicate_summary_block(self):
        self.manager.rolling_summary = "Summary line once."
        msgs1, _ = self._prepare("A")
        msgs2, _ = self._prepare("B")
        block = "[Conversation Summary — older turns compressed"
        self.assertEqual(msgs1[0]["content"].count(block), 1)
        self.assertEqual(msgs2[0]["content"].count(block), 1)

    def test_merge_helper_preserves_meaning(self):
        merged = merge_rolling_summary_into_system_content(
            "Turn system body.", "Folded exchange content."
        )
        self.assertIn("Turn system body.", merged)
        self.assertIn("do not treat as new user input", merged)
        self.assertIn("Folded exchange content.", merged)


if __name__ == "__main__":
    unittest.main()
