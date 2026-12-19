"""Unit tests for :mod:`kohakuterrarium.core.controller.context`."""

from kohakuterrarium.core.controller.context import (
    format_events_for_context,
    has_user_input,
    opening_message_notes,
)
from kohakuterrarium.core.conversation.model_notes import render_model_notes
from kohakuterrarium.core.events import (
    TriggerEvent,
    create_tool_complete_event,
    create_user_input_event,
)
from kohakuterrarium.llm.message import (
    FilePart,
    ImagePart,
    TextPart,
    content_parts_to_dicts,
)
from tests.helpers.queued_turns import queued_turns, typed_contents, user_contents

SENT_SEPARATELY = (
    "[The user sent these {} messages separately. Handle every one of them; a later "
    "message overrides an earlier one only where they conflict.]\n\n"
)


def test_user_event_keeps_original_part_order():
    image = ImagePart(url="https://x/a.png", detail="high")
    mid = TextPart(text="caption")
    attached = FilePart(
        name="notes.bin",
        mime="application/octet-stream",
        data_base64="AQID",
        encoding="base64",
        is_inline=True,
    )
    trailing = TextPart(text="after")
    out = format_events_for_context(
        [create_user_input_event([image, mid, attached, trailing])]
    )
    assert [type(p) for p in out] == [ImagePart, TextPart, FilePart, TextPart]
    assert out[0] is image
    assert out[1].text == "caption"
    assert out[2].name == "notes.bin"
    assert out[2].data_base64 == "AQID"
    assert out[3].text == "after"


def test_plain_text_batch_keeps_double_newline_separator():
    out = format_events_for_context(
        [create_user_input_event("alpha"), create_user_input_event("beta")]
    )
    assert out == "alpha\n\nbeta"


def test_text_only_user_parts_keep_boundaries_and_empty_parts():
    parts = [TextPart(text="hello"), TextPart(text=""), TextPart(text="there")]
    out = format_events_for_context([create_user_input_event(parts)])
    assert out == parts
    assert [part.text for part in out] == ["hello", "", "there"]


def test_tool_feedback_keeps_label_and_structured_parts():
    image = ImagePart(url="https://x/tool.png")
    attached = FilePart(name="result.txt", content="payload", mime="text/plain")
    out = format_events_for_context(
        [
            create_tool_complete_event(
                job_id="bash_x",
                content=[TextPart(text="tool output"), image, attached],
            )
        ]
    )
    assert isinstance(out, list)
    text = "\n".join(part.text for part in out if isinstance(part, TextPart))
    assert text.startswith("[Tool bash_x completed]")
    assert "tool output" in text
    assert any(isinstance(part, ImagePart) and part.url == image.url for part in out)
    assert any(isinstance(part, FilePart) and part.name == "result.txt" for part in out)


def test_prompt_override_keeps_structured_parts():
    image = ImagePart(url="https://x/trig.png")
    out = format_events_for_context(
        [
            TriggerEvent(
                type="custom_trigger",
                content=[TextPart(text="body"), image],
                prompt_override="rendered prompt",
            )
        ]
    )
    assert isinstance(out, list)
    text = "\n".join(part.text for part in out if isinstance(part, TextPart))
    assert "rendered prompt" in text
    assert any(isinstance(part, ImagePart) for part in out)


def _model_view(events, before=None):
    """What the model reads of ``events``, optionally after a job status."""
    content = format_events_for_context(events)
    if isinstance(content, list):
        content = content_parts_to_dicts(
            ([TextPart(text=before)] if before else []) + content
        )
    elif before:
        content = f"{before}\n\n{content}"
    return render_model_notes(content, opening_message_notes(events, content))


class TestHasUserInput:
    def test_only_non_empty_messages_the_user_wrote_count(self):
        image = ImagePart(url="https://x/a.png")
        assert has_user_input([create_user_input_event("TASK A")]) is True
        assert has_user_input([create_user_input_event([image])]) is True
        assert has_user_input([create_user_input_event("   ")]) is False
        assert has_user_input(
            [create_user_input_event("restart", source="resume")]
        ) is (False)
        assert has_user_input(
            [create_tool_complete_event(job_id="j", content="x")]
        ) is (False)
        both = [create_user_input_event(""), create_user_input_event("B")]
        assert has_user_input(both) is True


class TestOpeningMessageNotes:
    def test_user_messages_are_numbered_and_other_events_set_apart(self):
        events = [
            create_tool_complete_event(job_id="bash_1", content="early"),
            create_user_input_event("TASK B"),
            create_tool_complete_event(job_id=None, content=""),
            TriggerEvent(type="timer", content="", prompt_override="Check the build."),
            create_tool_complete_event(job_id=None, content=""),
            create_user_input_event("TASK C"),
        ]
        expected = (
            "[Tool bash_1 completed]\nearly\n\n"
            + SENT_SEPARATELY.format(2)
            + "[User message 1 of 2]\nTASK B\n\n"
            "[End of user message]\nCheck the build.\n\n"
            "[User message 2 of 2]\nTASK C"
        )
        assert _model_view(events) == expected
        assert _model_view(events, before="[jobs]") == f"[jobs]\n\n{expected}"

    def test_one_user_message_is_unchanged_whatever_comes_with_it(self):
        result = create_tool_complete_event(job_id="bash_1", content="out")
        typed = create_user_input_event("TASK B")
        blank = create_user_input_event("  ")
        restart = create_user_input_event("The server restarted.", source="resume")
        for events in (
            [typed],
            [typed, result],
            [result, typed],
            [blank, typed],
            [restart, typed],
        ):
            content = format_events_for_context(events)
            assert opening_message_notes(events, content) == []

    def test_a_lead_note_goes_before_the_numbered_user_messages(self):
        events = [create_user_input_event("TASK B"), create_user_input_event("TASK C")]
        content = format_events_for_context(events)
        view = render_model_notes(
            content, opening_message_notes(events, content, lead=("LEAD",))
        )
        assert view == (
            "LEAD\n\n"
            + SENT_SEPARATELY.format(2)
            + "[User message 1 of 2]\nTASK B\n\n[User message 2 of 2]\nTASK C"
        )

    def test_a_lead_note_without_user_text_attaches_nothing(self):
        result = create_tool_complete_event(job_id="bash_1", content="out")
        events = [create_user_input_event("  "), result]
        content = format_events_for_context(events)
        assert opening_message_notes(events, content, lead=("LEAD",)) == []

    def test_parts_without_separators_are_split_by_the_notes(self):
        image = ImagePart(url="https://x/a.png")
        events = [
            create_user_input_event([image]),
            create_user_input_event("TASK C"),
            create_tool_complete_event(job_id="bash_1", content="out"),
        ]
        for before in (None, "[jobs]"):
            view = _model_view(events, before=before)
            lead = SENT_SEPARATELY.format(2) + "[User message 1 of 2]\n"
            assert [part.get("text", part["type"]) for part in view] == (
                [before, f"\n\n{lead}"] if before else [lead]
            ) + [
                "image_url",
                "\n\n[User message 2 of 2]\n",
                "TASK C",
                "\n\n[End of user message]\n",
                "[Tool bash_1 completed]\nout",
            ]


async def test_turn_opened_by_several_messages(tmp_path):
    async with queued_turns(tmp_path, ["first", "second"]) as turns:
        turns.send("TASK A")
        await turns.settle()
        turns.send("TASK B", "TASK C")
        await turns.settle()
        first, second = turns.llm.call_log
        assert user_contents(first) == ["TASK A"]
        assert user_contents(second) == [
            "TASK A",
            SENT_SEPARATELY.format(2) + "[User message 1 of 2]\nTASK B\n\n"
            "[User message 2 of 2]\nTASK C",
        ]
        assert typed_contents(turns.agent) == ["TASK A", "TASK B\n\nTASK C"]
