"""Unit tests for :mod:`kohakuterrarium.core.conversation.model_notes`."""

import json
import re

from kohakuterrarium.core.conversation.conversation import Conversation
from kohakuterrarium.core.conversation.model_notes import (
    MODEL_NOTES_KEY,
    WORKING_NOTE,
    interrupted_note,
    notes_after_drop,
    place_user_notes,
    render_model_notes,
    request_excerpt,
    separate_messages_note,
    without_model_notes,
    without_note_text,
)
from kohakuterrarium.llm.message import FilePart, ImagePart, TextPart
from kohakuterrarium.session.store import SessionStore
from tests.helpers.queued_turns import (
    CALL_GATE,
    queued_turns,
    typed_contents,
    user_contents,
)

NOTES = [[0, "<a>"], [3, "<b>"]]
PARTS = [{"type": "text", "text": "one"}, {"type": "image_url", "image_url": {}}]
CUT_A = (
    "[The user paused your work to have the input below handled first, so this is "
    'not finished: "TASK A". Before you end this turn, return to it or at least say '
    "that it is still unfinished, unless the user says otherwise or stops you.]"
)
CUT_AB = (
    "[The user paused your work to have the input below handled first, so not all of "
    'this is finished: "TASK A"; "TASK B". Before you end this turn, return to it or '
    "at least say that it is still unfinished, unless the user says otherwise or "
    "stops you.]"
)
CUT_GENERIC = (
    "[The user paused your work to have the input below handled first, so that work "
    "is not finished. Before you end this turn, return to it or at least say that "
    "it is still unfinished, unless the user says otherwise or stops you.]"
)


def _note(text):
    return {"type": "text", "text": text}


class TestPlacement:
    def test_one_user_entry_without_a_lead_needs_no_note(self):
        assert place_user_notes([(0, True)]) == []
        assert place_user_notes([(0, False), (9, True), (12, False)]) == []

    def test_lead_goes_before_the_first_thing_the_user_wrote(self):
        assert place_user_notes([(0, False), (9, True), (12, False)], lead=("L",)) == [
            [9, "L\n\n"],
            [12, "[End of user message]\n"],
        ]
        assert place_user_notes([(0, False)], lead=("L",)) == []

    def test_entries_without_blank_lines_between_them_get_one(self):
        notes = place_user_notes(
            [(0, True), (2, False), (3, True)], lead=("L",), separated=False
        )
        assert [position for position, _ in notes] == [0, 2, 3]
        assert notes[0][1].startswith("L\n\n[The user sent these 2 messages")
        assert notes[0][1].endswith("[User message 1 of 2]\n")
        assert notes[1][1] == "\n\n[End of user message]\n"
        assert notes[2][1] == "\n\n[User message 2 of 2]\n"


class TestRendering:
    def test_text_and_part_lists_keep_their_shape(self):
        assert render_model_notes("onetwo", NOTES) == "<a>one<b>two"
        assert render_model_notes(PARTS, [[0, "<a>"], [1, "<b>"]]) == [
            _note("<a>"),
            PARTS[0],
            _note("<b>"),
            PARTS[1],
        ]
        assert len(PARTS) == 2

    def test_nothing_to_insert_returns_the_content_itself(self):
        assert render_model_notes(PARTS, None) is PARTS
        assert render_model_notes(None, NOTES) is None

    def test_positions_past_the_end_stay_in_order(self):
        assert render_model_notes("x", [[0, "<a>"], [9, "<b>"], [4, "<c>"]]) == (
            "<a>x<b><c>"
        )


def test_quoted_notes_are_removed_from_a_text():
    blocks = [(0, True), (3, False), (11, True)]
    quoted = render_model_notes(
        "B\n\nstatus\n\nC", place_user_notes(blocks, lead=(WORKING_NOTE,))
    )
    assert WORKING_NOTE in quoted and separate_messages_note(2) in quoted
    assert "[End of user message]" in quoted
    cut = render_model_notes(
        "B\n\nstatus\n\nC",
        place_user_notes(blocks, lead=(interrupted_note(["TASK A"]), WORKING_NOTE)),
    )
    assert CUT_A in cut and WORKING_NOTE in cut
    assert without_note_text(cut).split() == ["B", "status", "C"]
    assert without_note_text(quoted).split() == ["B", "status", "C"]
    for text in ("", "[user] said [User message] and [The user sent this]"):
        assert without_note_text(text) == text


class TestInterruptedNote:
    def test_one_request_is_quoted(self):
        assert interrupted_note(["TASK A"]) == CUT_A

    def test_several_requests_say_not_all_of_this_is_finished(self):
        assert interrupted_note(["TASK A", "TASK B"]) == CUT_AB

    def test_no_request_leaves_the_work_unnamed(self):
        assert interrupted_note([]) == CUT_GENERIC
        assert interrupted_note(None) == CUT_GENERIC


class TestRequestExcerpt:
    def test_long_text_is_one_short_line_with_an_ellipsis(self):
        long = "word " * 60
        excerpt = request_excerpt(long)
        assert excerpt.endswith("…")
        assert len(excerpt) <= 200
        assert "\n" not in excerpt
        assert request_excerpt(long, full=True) == " ".join(long.split())

    def test_quotes_and_file_tokens_are_made_plain(self):
        text = 'say "hi"\nnow'
        assert request_excerpt(text) == "say 'hi' now"
        assert request_excerpt("see [[file:0]]") == "see [file: 0]]"
        assert re.search(r"\[\[file:", request_excerpt("[[file:0]]")) is None
        assert request_excerpt('Please follow the "commit" skill: x') == (
            "Please follow the 'commit' skill: x"
        )

    def test_an_image_only_request_keeps_its_placeholder(self):
        assert request_excerpt([ImagePart(url="u")]) == "[image]"


def test_positions_move_with_dropped_parts():
    assert notes_after_drop([[0, "a"], [2, "b"], [3, "c"]], [True, False, True]) == [
        [0, "a"],
        [1, "b"],
        [2, "c"],
    ]


def test_stored_messages_lose_only_the_notes():
    plain = {"role": "user", "content": "x"}
    stored = [
        {**plain, "metadata": {MODEL_NOTES_KEY: NOTES, "turn_index": 2}},
        {**plain, "metadata": {MODEL_NOTES_KEY: NOTES}},
        plain,
    ]
    assert without_model_notes(stored) == [
        {**plain, "metadata": {"turn_index": 2}},
        plain,
        plain,
    ]
    assert stored[0]["metadata"][MODEL_NOTES_KEY] is NOTES


class TestNote3State:
    def _pending(self):
        conversation = Conversation()
        conversation.append("user", "TASK A")
        conversation.append("assistant", "working")
        conversation.record_note3_cut(["TASK A"], turn=1, branch=1)
        return conversation

    def test_taken_once_and_forgotten_afterwards(self):
        conversation = self._pending()
        assert conversation.take_note3_lead(turn=2, branch=1) == CUT_A
        assert conversation.take_note3_lead(turn=2, branch=1) is None

    def test_clear_and_truncate_forget_a_pending_cut(self):
        for action in (
            lambda c: c.clear(),
            lambda c: c.truncate_from(1),
        ):
            conversation = self._pending()
            action(conversation)
            assert conversation.take_note3_lead(turn=2, branch=1) is None

    def test_an_internal_repair_keeps_a_pending_cut(self):
        conversation = self._pending()
        conversation.adopt_contents(Conversation.from_json(conversation.to_json()))
        assert conversation.take_note3_lead(turn=2, branch=1) == CUT_A

    def test_an_internal_repair_keeps_the_requests_the_turn_carried(self):
        conversation = Conversation()
        conversation.record_note3_cut(["TASK A"], turn=1, branch=1)
        assert conversation.take_note3_lead(turn=2, branch=1) == CUT_A
        conversation.adopt_contents(Conversation.from_json(conversation.to_json()))
        conversation.record_note3_cut(["TASK B"], turn=2, branch=1)
        assert conversation.take_note3_lead(turn=3, branch=1) == CUT_AB

    def test_a_later_cut_in_the_same_turn_carries_its_requests(self):
        conversation = Conversation()
        conversation.record_note3_cut(["TASK A"], turn=1, branch=1)
        assert conversation.take_note3_lead(turn=2, branch=1) == CUT_A
        conversation.record_note3_cut(["TASK B"], turn=2, branch=1)
        assert conversation.take_note3_lead(turn=3, branch=1) == CUT_AB
        conversation.record_note3_cut(["TASK D"], turn=4, branch=1)
        assert conversation.take_note3_lead(turn=5, branch=1) == interrupted_note(
            ["TASK D"]
        )

    def test_a_cut_on_another_turn_does_not_carry_older_requests(self):
        conversation = Conversation()
        conversation.record_note3_cut(["TASK A"], turn=1, branch=1)
        conversation.take_note3_lead(turn=2, branch=1)
        conversation.record_note3_cut(["TASK D"], turn=3, branch=1)
        assert conversation.take_note3_lead(turn=4, branch=1) == interrupted_note(
            ["TASK D"]
        )

    def test_a_cut_in_the_turn_that_carried_the_note_keeps_its_request(self):
        conversation = Conversation()
        conversation.record_note3_cut(["TASK A"], turn=1, branch=1)
        conversation.take_note3_lead(turn=2, branch=1)
        conversation.record_note3_cut([], turn=2, branch=1, generic=True)
        assert conversation.take_note3_lead(turn=3, branch=1) == CUT_A

    def test_generic_cut_needs_no_request(self):
        conversation = Conversation()
        conversation.record_note3_cut([], turn=1, branch=1, generic=True)
        assert conversation.take_note3_lead(turn=2, branch=1) == CUT_GENERIC

    def test_nothing_is_recorded_without_requests_or_generic(self):
        conversation = Conversation()
        conversation.record_note3_cut([], turn=1, branch=1, generic=False)
        assert conversation.take_note3_lead(turn=2, branch=1) is None

    def test_pending_cuts_merge_without_duplicates(self):
        conversation = Conversation()
        conversation.record_note3_cut(["TASK A"], turn=1, branch=1)
        conversation.record_note3_cut(["TASK A", "TASK B"], turn=1, branch=1)
        assert conversation.take_note3_lead(turn=2, branch=1) == CUT_AB

    def test_state_is_not_saved_in_a_snapshot(self):
        loaded = Conversation.from_json(self._pending().to_json())
        assert loaded.take_note3_lead(turn=2, branch=1) is None


class TestConversation:
    def _conversation(self):
        conversation = Conversation()
        conversation.append("system", "sys")
        conversation.append("user", "onetwo", metadata={MODEL_NOTES_KEY: NOTES})
        conversation.append(
            "user",
            [FilePart(name="a.txt", content="A"), ImagePart(url="u"), TextPart("end")],
            metadata={MODEL_NOTES_KEY: [[0, "<a>"], [2, "<b>"]]},
        )
        return conversation

    def test_only_a_model_request_shows_the_notes(self):
        conversation = self._conversation()
        plain = conversation.to_messages()
        assert "<a>" not in json.dumps(plain)
        assert conversation.snapshot_messages()[1]["content"] == "onetwo"
        request = conversation.to_messages(model_notes=True)
        assert request[1] == {"role": "user", "content": "<a>one<b>two"}
        assert [p.get("text", p["type"]) for p in request[2]["content"]] == [
            "<a>",
            "file",
            "image_url",
            "<b>",
            "end",
        ]
        assert request[0] == plain[0]
        assert conversation.to_messages() == plain

    def test_json_round_trip_keeps_notes_beside_the_same_parts(self):
        # Conversation JSON drops file parts, so later positions move up.
        loaded = Conversation.from_json(self._conversation().to_json())
        request = loaded.to_messages(model_notes=True)
        assert request[1]["content"] == "<a>one<b>two"
        assert [p.get("text", p["type"]) for p in request[2]["content"]] == [
            "<a>",
            "image_url",
            "<b>",
            "end",
        ]

    def test_workspace_notice_next_to_a_noted_message_keeps_both(self):
        conversation = Conversation()
        conversation.append("user", "moved", metadata={"kind": "workspace_moved"})
        conversation.append("user", "onetwo", metadata={MODEL_NOTES_KEY: NOTES})
        assert conversation.to_messages(model_notes=True) == [
            {"role": "user", "content": "moved\n\n<a>one<b>two"}
        ]


async def test_edit_and_regenerate_find_and_resend_what_was_typed(tmp_path):
    store = SessionStore(tmp_path / "notes.kohakutr")
    store.init_meta("notes", "agent", "", str(tmp_path), ["queued"])
    script = [CALL_GATE, "opened", "same", "only B", CALL_GATE, "folded", "edited"]
    try:
        async with queued_turns(tmp_path, script, store=store) as turns:
            agent = turns.agent
            await turns.start("TASK A")
            turns.send("TASK B", "TASK C")
            agent.interrupt()
            await turns.settle()
            opened = turns.llm.call_log[-1]
            assert user_contents(opened)[-1].endswith(
                "[User message 1 of 2]\nTASK B\n\n[User message 2 of 2]\nTASK C"
            )

            await agent.regenerate_last_response()
            assert turns.llm.call_log[-1] == opened

            await agent.regenerate_last_response(turn_index=2)
            assert user_contents(turns.llm.call_log[-1])[-1] == "TASK B"

            turns.gate.release.clear()
            await turns.start("TASK D")
            turns.send("TASK E", "TASK F")
            turns.gate.release.set()
            await turns.settle()
            folded = user_contents(turns.llm.call_log[-1])[-2]
            assert folded.endswith("[User message 2 of 2]\nTASK F")

            assert await agent.edit_and_rerun(-1, "TASK D2", turn_index=3)
            contents = user_contents(turns.llm.call_log[-1])
            assert contents[-2:] == ["TASK B", "TASK D2"]
            assert typed_contents(agent) == contents
            assert "[User message" not in repr(store.get_events("queued"))
    finally:
        store.close()
