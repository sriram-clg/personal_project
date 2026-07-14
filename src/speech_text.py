"""Helpers for joining streaming speech / TTS text fragments."""

from __future__ import annotations


def join_speech_chunks(chunks: list[str]) -> str:
    """
    Join streaming speech fragments without dropping inter-word spaces.

    LLM stream deltas and compact TTS confirmations often omit whitespace at chunk
    boundaries (e.g. ``"There"`` + ``"are"`` → ``"Thereare"``). Fragments that
    already carry boundary whitespace (e.g. caption chunks from
    ``caption_chunks_from_text``, which use ``\\S+\\s*``) are concatenated as-is.

    When both sides of a boundary are alphanumeric and neither side has whitespace
    at the join, a single space is inserted (word boundary). Otherwise fragments
    are concatenated directly (punctuation, hyphenation, or in-word TTS splits).
    """
    if not chunks:
        return ""
    out: list[str] = []
    for chunk in chunks:
        if not chunk:
            continue
        if not out:
            out.append(chunk)
            continue
        prev = out[-1]
        if prev[-1].isspace() or chunk[0].isspace():
            out[-1] = prev + chunk
            continue
        if prev[-1].isalnum() and chunk[0].isalnum():
            # Word boundary (e.g. ``"There"`` + ``"are"``). Skip for in-word continuations:
            # short lowercase tails (``"intervie"`` + ``"w"``) or hyphenated suffixes
            # (``"entr"`` + ``"y-level"``).
            if (len(chunk) <= 2 and chunk.isalpha() and chunk.islower()) or "-" in chunk:
                out[-1] = prev + chunk
            else:
                out[-1] = prev + " " + chunk
        elif prev[-1] in ".!?" and chunk[0].isalnum():
            out[-1] = prev + " " + chunk
        else:
            out[-1] = prev + chunk
    return "".join(out).strip()
