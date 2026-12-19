"""Notes on a user message that only the model reads.

A message keeps its notes in metadata as ``[position, text]`` pairs, and they are
inserted into its content when a model request is built. A position is a character
offset in string content and a part index in list content.
"""

import re
from typing import Any

from kohakuterrarium.llm.message import content_display_text

MODEL_NOTES_KEY = "model_notes"
_EXCERPT_LIMIT = 200

WORKING_NOTE = (
    "[The user sent the following while you were working. Your current tasks still "
    "stand unless the user says otherwise or stops you.]"
)
_END_OF_USER_MESSAGE = "[End of user message]\n"
_NOTE_TEXT_RE = re.compile(
    r"\[The user sent these \d+ messages separately\..*?conflict\.\]"
    r"|\[The user sent the following while you were working\..*?stops you\.\]"
    r"|\[The user paused your work to have the input below handled first, so .*?stops you\.\]"
    r"|\[User message \d+ of \d+\]\n?"
    r"|\[End of user message\]\n?",
    re.DOTALL,
)


def separate_messages_note(count: int) -> str:
    """Say that the user sent ``count`` messages one by one."""
    return (
        f"[The user sent these {count} messages separately. Handle every one of "
        "them; a later message overrides an earlier one only where they conflict.]"
    )


def interrupted_note(requests: list[str] | None) -> str:
    """Say the user paused the work named by ``requests`` to handle this input first."""
    head = "[The user paused your work to have the input below handled first, so "
    tail = (
        "Before you end this turn, return to it or at least say that it is still "
        "unfinished, unless the user says otherwise or stops you.]"
    )
    if not requests:
        return head + "that work is not finished. " + tail
    quoted = "; ".join(f'"{text}"' for text in requests)
    subject = (
        "this is not finished" if len(requests) == 1 else "not all of this is finished"
    )
    return f"{head}{subject}: {quoted}. {tail}"


def request_excerpt(content: Any, *, full: bool = False) -> str:
    """One line of a user request for a note; quotes and file tokens made plain."""
    text = " ".join(content_display_text(content).split())
    text = text.replace('"', "'").replace("[[file:", "[file: ")
    if full or len(text) <= _EXCERPT_LIMIT:
        return text
    return text[: _EXCERPT_LIMIT - 1].rstrip() + "…"


def place_user_notes(
    blocks: list[tuple[int, bool]],
    *,
    lead: tuple[str, ...] = (),
    separated: bool = True,
) -> list[list[Any]]:
    """Build the notes of one user message that holds several entries.

    ``blocks`` gives each entry's start and whether the user wrote it. ``lead``
    notes go before the first one the user wrote. ``separated`` says the entries
    already have blank lines between them.
    """
    total = sum(from_user for _, from_user in blocks)
    if total > 1:
        lead = (*lead, separate_messages_note(total))
    if not total or not lead:
        return []
    notes: list[list[Any]] = []
    number = 0
    after_user = False
    for start, from_user in blocks:
        text = ""
        if from_user:
            number += 1
            if number == 1:
                text = "\n\n".join(lead) + "\n\n"
            if total > 1:
                text += f"[User message {number} of {total}]\n"
        elif after_user:
            text = _END_OF_USER_MESSAGE
        after_user = from_user
        if text:
            notes.append([start, text if separated or not start else f"\n\n{text}"])
    return notes


def notes_metadata(notes: list[list[Any]]) -> dict[str, Any]:
    """Message metadata that carries ``notes``; empty when there are none."""
    return {MODEL_NOTES_KEY: notes} if notes else {}


def render_model_notes(content: Any, notes: list[list[Any]] | None) -> Any:
    """Return ``content`` as the model reads it, leaving the original untouched."""
    if not notes or not isinstance(content, (str, list)):
        return content
    pieces: list[Any] = []
    start = 0
    for position, text in notes:
        end = min(max(position, start), len(content))
        pieces.append(content[start:end])
        pieces.append(
            text if isinstance(content, str) else [{"type": "text", "text": text}]
        )
        start = end
    pieces.append(content[start:])
    if isinstance(content, str):
        return "".join(pieces)
    return [part for piece in pieces for part in piece]


def notes_after_drop(notes: list[list[Any]], kept: list[bool]) -> list[list[Any]]:
    """Return ``notes`` at their positions once the parts not ``kept`` are gone."""
    return [[sum(kept[:position]), text] for position, text in notes]


def without_note_text(text: str) -> str:
    """Return ``text`` without the notes it quotes."""
    return _NOTE_TEXT_RE.sub("", text)


def without_model_notes(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return stored messages without the notes, for readers other than the model."""
    cleaned = []
    for message in messages:
        metadata = message.get("metadata")
        if isinstance(metadata, dict) and MODEL_NOTES_KEY in metadata:
            metadata = {k: v for k, v in metadata.items() if k != MODEL_NOTES_KEY}
            message = {k: v for k, v in message.items() if k != "metadata"}
            if metadata:
                message["metadata"] = metadata
        cleaned.append(message)
    return cleaned
