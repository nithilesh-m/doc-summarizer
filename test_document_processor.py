"""Tests for document_processor. Run with: python3 -m unittest"""

import tempfile
import unittest
from pathlib import Path

from document_processor import (
    CHARS_PER_TOKEN,
    MAX_TOKENS,
    estimate_tokens,
    process_document,
)

MAX_CHARS = MAX_TOKENS * CHARS_PER_TOKEN


class DocumentProcessorTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "sample.txt"

    def process(self, text):
        self.path.write_text(text, encoding="utf-8")
        return process_document(str(self.path))

    def check_chunks(self, text, result):
        """Every chunk is within the limit and no text is lost between them."""
        covered = 0
        for chunk in result.chunks:
            self.assertLessEqual(chunk.estimated_tokens, MAX_TOKENS)
            self.assertEqual(chunk.character_count, len(chunk.text))
            start = text.find(chunk.text)
            self.assertNotEqual(start, -1)
            self.assertLessEqual(start, covered)
            covered = start + len(chunk.text)
        self.assertEqual(covered, len(text))
        self.assertEqual(result.chunk_count, len(result.chunks))

    def test_token_estimate_rounds_up(self):
        self.assertEqual(estimate_tokens("abcd"), 1)
        self.assertEqual(estimate_tokens("abcde"), 2)

    def test_short_document_is_one_chunk(self):
        result = self.process("A short document.")
        self.assertEqual(result.file_name, "sample.txt")
        self.assertEqual(result.chunk_count, 1)
        self.assertEqual(result.character_count, 17)
        self.assertEqual(result.estimated_tokens, 5)
        self.assertEqual(result.chunks[0].text, "A short document.")

    def test_exactly_at_the_limit_is_not_split(self):
        result = self.process("a" * MAX_CHARS)
        self.assertEqual(result.estimated_tokens, MAX_TOKENS)
        self.assertEqual(result.chunk_count, 1)

    def test_just_over_the_limit_is_split(self):
        result = self.process("a" * (MAX_CHARS + 1))
        self.assertEqual(result.chunk_count, 2)

    def test_long_document_splits_on_paragraphs(self):
        text = "\n\n".join(
            f"Paragraph {n}. " + "Some more detail here. " * 20 for n in range(200)
        )
        result = self.process(text)
        self.assertGreater(result.chunk_count, 2)
        self.check_chunks(text, result)
        for chunk in result.chunks[:-1]:
            self.assertTrue(chunk.text.endswith("\n\n"))

    def test_chunks_overlap(self):
        text = " ".join(f"word{n}" for n in range(10000))
        result = self.process(text)
        self.check_chunks(text, result)
        for current, following in zip(result.chunks, result.chunks[1:]):
            self.assertIn(following.text[:100], current.text)

    def test_long_text_without_any_breaks(self):
        text = "".join(f"{n:06d}" for n in range(10000))
        self.check_chunks(text, self.process(text))

    def test_empty_document(self):
        for text in ("", "  \n\n "):
            with self.assertRaisesRegex(ValueError, "empty"):
                self.process(text)

    def test_missing_file(self):
        with self.assertRaises(FileNotFoundError):
            process_document("does_not_exist.txt")

    def test_file_that_is_not_text(self):
        self.path.write_bytes(b"\xff\xfe\x00\x81")
        with self.assertRaisesRegex(ValueError, "UTF-8"):
            process_document(str(self.path))


if __name__ == "__main__":
    unittest.main()
