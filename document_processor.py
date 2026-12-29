"""
Document processing step for the summarization pipeline (Option A).

Reads a plain text file, splits it into chunks if it is over 5,000 tokens,
and returns the chunks along with some metadata.

Usage: python3 document_processor.py <path to text file>
"""

import json
import logging
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

MAX_TOKENS = 5000
OVERLAP_TOKENS = 200

# Rough average for English text. Good enough to decide where to split.
CHARS_PER_TOKEN = 4


@dataclass
class Chunk:
    index: int
    text: str
    character_count: int
    estimated_tokens: int


@dataclass
class ProcessedDocument:
    file_name: str
    character_count: int
    estimated_tokens: int
    chunk_count: int
    chunks: list[Chunk]


def read_document(file_path: str) -> str:
    """Read a text file and make sure there is something in it to summarize."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {file_path}")

    try:
        # utf-8-sig also handles files saved with a BOM, like from Notepad
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as error:
        raise ValueError(f"File is not valid UTF-8 text: {file_path}") from error

    # Stop here so we don't pay for a model call on an empty file
    if not text.strip():
        raise ValueError(f"File is empty: {file_path}")

    return text


def estimate_tokens(text: str) -> int:
    """Estimate the token count from the text length, rounded up."""
    return math.ceil(len(text) / CHARS_PER_TOKEN)


def find_split_point(text: str, start: int, limit: int) -> int:
    """Find a clean place to end a chunk, somewhere before the limit."""
    # Only look in the second half so we don't end up with tiny chunks
    middle = start + (limit - start) // 2

    # Paragraph break is best, then line, then sentence, then word
    for separator in ("\n\n", "\n", ". ", " "):
        position = text.rfind(separator, middle, limit)
        if position != -1:
            return position + len(separator)

    # No break found (one very long string), so cut at the limit
    return limit


def split_into_chunks(text: str) -> list[str]:
    """Split text into chunks of at most MAX_TOKENS, with a small overlap."""
    if estimate_tokens(text) <= MAX_TOKENS:
        return [text]

    max_chars = MAX_TOKENS * CHARS_PER_TOKEN
    overlap_chars = OVERLAP_TOKENS * CHARS_PER_TOKEN

    chunks = []
    start = 0
    while len(text) - start > max_chars:
        end = find_split_point(text, start, start + max_chars)
        chunks.append(text[start:end])

        # Go back a little so the next chunk keeps some context
        start = end - overlap_chars

        # Move to the next word so the chunk doesn't start mid word
        next_space = text.find(" ", start, end)
        if next_space != -1:
            start = next_space + 1

    chunks.append(text[start:])
    return chunks


def process_document(file_path: str) -> ProcessedDocument:
    """Read a document, chunk it if needed, and return it with metadata."""
    text = read_document(file_path)

    chunks = []
    for index, chunk_text in enumerate(split_into_chunks(text)):
        chunks.append(
            Chunk(
                index=index,
                text=chunk_text,
                character_count=len(chunk_text),
                estimated_tokens=estimate_tokens(chunk_text),
            )
        )

    result = ProcessedDocument(
        file_name=Path(file_path).name,
        character_count=len(text),
        estimated_tokens=estimate_tokens(text),
        chunk_count=len(chunks),
        chunks=chunks,
    )
    logger.info(
        "Processed %s: %d characters, about %d tokens, %d chunk(s)",
        result.file_name,
        result.character_count,
        result.estimated_tokens,
        result.chunk_count,
    )
    return result


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    if len(sys.argv) != 2:
        logger.error("Usage: python3 document_processor.py <path to text file>")
        return 1

    try:
        result = process_document(sys.argv[1])
    except (OSError, ValueError) as error:
        logger.error("%s", error)
        return 1

    print(json.dumps(asdict(result), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
