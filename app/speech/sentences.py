"""Cuts a stream of text into sentences so the first one can be spoken while the rest is still being written."""
from __future__ import annotations

_ENDINGS = ".?!"


class SentenceSplitter:
    """feed() text as it arrives; every finished sentence comes back as soon as it is known.

    A '.' only ends a sentence when whitespace follows, so '36.5 pounds' and '1.5 L' stay in one piece.
    Very short sentences are merged with the next one, and a very long run without punctuation is cut
    at a comma or a space, so speech never waits for a full stop that is not coming.
    """

    def __init__(self, min_chars: int = 10, max_chars: int = 140):
        self.min_chars = min_chars
        self.max_chars = max_chars
        self._buffer = ""

    def feed(self, text: str) -> list[str]:
        self._buffer += text
        return self._drain(final=False)

    def flush(self) -> list[str]:
        sentences = self._drain(final=True)
        rest = self._buffer.strip()
        self._buffer = ""
        if rest:
            sentences.append(rest)
        return sentences

    # ------------------------------------------------------------------
    def _drain(self, final: bool) -> list[str]:
        sentences: list[str] = []
        while True:
            cut = self._find_cut(final)
            if cut is None:
                return sentences
            sentence = self._buffer[:cut].strip()
            self._buffer = self._buffer[cut:].lstrip()
            if sentence:
                sentences.append(sentence)

    def _find_cut(self, final: bool) -> int | None:
        buffer = self._buffer
        for index, char in enumerate(buffer):
            at_end = index == len(buffer) - 1
            is_boundary = (char in _ENDINGS and (at_end and final or (not at_end and buffer[index + 1].isspace()))) \
                or (char == "\n" and not at_end)
            if is_boundary and len(buffer[: index + 1].strip()) >= self.min_chars:
                return index + 1

        if len(buffer) > self.max_chars:
            window = buffer[: self.max_chars]
            for separator in (", ", "; ", " "):
                position = window.rfind(separator)
                if position > self.min_chars:
                    return position + len(separator.rstrip(" ")) if separator != " " else position
            return self.max_chars
        return None
