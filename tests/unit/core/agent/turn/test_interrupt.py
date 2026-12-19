"""Unit tests for :mod:`kohakuterrarium.core.agent.turn.interrupt`."""

import asyncio

from kohakuterrarium.core.compact.splice import splice_conversation
from kohakuterrarium.core.conversation.model_notes import interrupted_note
from kohakuterrarium.core.event_inbox import EventEnvelope
from kohakuterrarium.core.events import (
    TriggerEvent,
    create_tool_complete_event,
    create_user_input_event,
)
from kohakuterrarium.session.store import SessionStore
from kohakuterrarium.testing.llm import ScriptEntry
from tests.helpers.queued_turns import (
    CALL_GATE,
    queued_turns,
    typed_contents,
    user_contents,
)
from tests.helpers.waiting import wait_until

CUT_A = (
    "[The user paused your work to have the input below handled first, so this is "
    'not finished: "TASK A". Before you end this turn, return to it or at least say '
    "that it is still unfinished, unless the user says otherwise or stops you.]"
)
CUT_B = (
    "[The user paused your work to have the input below handled first, so this is "
    'not finished: "TASK B". Before you end this turn, return to it or at least say '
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
WHILE_WORKING = (
    "[The user sent the following while you were working. Your current tasks still "
    "stand unless the user says otherwise or stops you.]"
)
SENT_SEPARATELY = (
    "[The user sent these {} messages separately. Handle every one of them; a later "
    "message overrides an earlier one only where they conflict.]"
)


async def test_send_now_names_the_cut_request_to_the_next_message(tmp_path):
    async with queued_turns(tmp_path, [CALL_GATE, "done"]) as turns:
        await turns.start("TASK A")
        turns.send("TASK B")
        turns.agent.interrupt(send_now=True)
        await turns.settle()
        assert user_contents(turns.llm.call_log[-1])[-1] == CUT_A + "\n\nTASK B"
        assert typed_contents(turns.agent)[-1] == "TASK B"


async def test_the_cut_note_never_changes_in_later_requests(tmp_path):
    async with queued_turns(tmp_path, [CALL_GATE, "done", "more"]) as turns:
        await turns.start("TASK A")
        turns.send("TASK B")
        turns.agent.interrupt(send_now=True)
        await turns.settle()
        turns.send("TASK C")
        await turns.settle()
        _, second, third = turns.llm.call_log
        assert user_contents(second)[-1] == CUT_A + "\n\nTASK B"
        assert third[: len(second)] == second


async def test_send_now_after_the_final_answer_records_nothing(tmp_path):
    async with queued_turns(tmp_path, ["done", "next"]) as turns:
        real_drain = turns.agent._drain_mid_turn_pending_inputs
        reached = asyncio.Event()

        async def _drain(controller):
            reached.set()
            await asyncio.Event().wait()

        turns.agent._drain_mid_turn_pending_inputs = _drain
        turns.send("TASK A")
        await asyncio.wait_for(reached.wait(), 10)
        turns.agent.interrupt(send_now=True)
        turns.agent._drain_mid_turn_pending_inputs = real_drain
        await turns.settle()
        turns.send("TASK B")
        await turns.settle()
        assert user_contents(turns.llm.call_log[-1])[-1] == "TASK B"


async def test_compaction_between_the_cut_and_the_next_message_keeps_note3(tmp_path):
    async with queued_turns(tmp_path, [CALL_GATE, "done"]) as turns:
        await turns.start("TASK A")
        turns.agent.interrupt(send_now=True)
        await wait_until(
            lambda: not turns.agent.is_processing
            and not getattr(turns.agent, "_interrupt_finalizers", ()),
            timeout=10,
            what="cut turn and its finalizer to end",
        )
        conversation = turns.agent.controller.conversation
        boundary = len(conversation.get_messages())
        assert splice_conversation(conversation, boundary, "old summary", 1) is True
        turns.send("TASK B")
        await turns.settle()
        assert user_contents(turns.llm.call_log[-1])[-1] == CUT_A + "\n\nTASK B"


async def test_plain_stop_names_nothing(tmp_path):
    async with queued_turns(tmp_path, [CALL_GATE, "done"]) as turns:
        await turns.start("TASK A")
        turns.send("TASK B")
        turns.agent.interrupt()
        await turns.settle()
        assert user_contents(turns.llm.call_log[-1])[-1] == "TASK B"


async def test_stop_then_send_now_in_the_same_turn_names_nothing(tmp_path):
    async with queued_turns(tmp_path, [CALL_GATE, "done"]) as turns:
        await turns.start("TASK A")
        turns.send("TASK B")
        turns.agent.interrupt()
        turns.agent.interrupt(send_now=True)
        await turns.settle()
        assert user_contents(turns.llm.call_log[-1])[-1] == "TASK B"


async def test_stop_after_send_now_forgets_the_cut(tmp_path):
    async with queued_turns(tmp_path, [CALL_GATE, "done"]) as turns:
        await turns.start("TASK A")
        turns.agent.interrupt(send_now=True)
        await wait_until(
            lambda: not turns.agent.is_processing, timeout=10, what="cut turn to end"
        )
        turns.agent.interrupt()
        turns.send("TASK B")
        await turns.settle()
        assert user_contents(turns.llm.call_log[-1])[-1] == "TASK B"


async def test_send_now_while_idle_names_nothing(tmp_path):
    async with queued_turns(tmp_path, ["done"]) as turns:
        turns.agent.interrupt(send_now=True)
        turns.send("TASK B")
        await turns.settle()
        assert user_contents(turns.llm.call_log[-1])[-1] == "TASK B"


async def test_send_now_names_only_the_unanswered_request(tmp_path):
    answer = ScriptEntry("A is finished.", chunk_size=20, delay_per_chunk=0.5)
    async with queued_turns(tmp_path, [answer, CALL_GATE, "done"]) as turns:
        turns.send("TASK A")
        await wait_until(lambda: turns.llm.call_count == 1)
        turns.send("TASK B")
        await asyncio.wait_for(turns.gate.started.wait(), 10)
        turns.send("TASK C")
        turns.agent.interrupt(send_now=True)
        await turns.settle()
        assert user_contents(turns.llm.call_log[-1])[-1] == CUT_B + "\n\nTASK C"


async def test_a_second_send_now_carries_the_earlier_requests(tmp_path):
    async with queued_turns(tmp_path, [CALL_GATE, CALL_GATE, "done"]) as turns:
        await turns.start("TASK A")
        turns.send("TASK B")
        turns.agent.interrupt(send_now=True)
        turns.gate.started.clear()
        await asyncio.wait_for(turns.gate.started.wait(), 10)
        assert user_contents(turns.llm.call_log[1])[-1] == CUT_A + "\n\nTASK B"
        turns.send("TASK C")
        turns.agent.interrupt(send_now=True)
        await turns.settle()
        assert user_contents(turns.llm.call_log[2])[-1] == CUT_AB + "\n\nTASK C"


async def test_send_now_at_the_fence_quotes_the_waiting_batch_in_full(tmp_path):
    long_b = " ".join(["word"] * 80)
    async with queued_turns(tmp_path, [CALL_GATE, "done"]) as turns:
        finalizer_gate = asyncio.Event()

        async def _hold_finalizer(job_id):
            await finalizer_gate.wait()

        turns.agent._finalize_interrupted_direct_job = _hold_finalizer
        await turns.start("TASK A")
        turns.send(long_b)
        turns.agent.interrupt(send_now=True)
        await wait_until(
            lambda: turns.agent._turn_lock_holder is None
            and (turns.agent._active_event_run or [None])[0] is not None
            and turns.agent._active_event_run[0].event.content == long_b,
            timeout=10,
            what="next batch at the interrupt fence",
        )
        turns.send("TASK C")
        turns.agent.interrupt(send_now=True)
        finalizer_gate.set()
        await turns.settle()
        assert turns.llm.call_count == 2
        expected = (
            "[The user paused your work to have the input below handled first, so not "
            f'all of this is finished: "TASK A"; "{long_b}". Before you end this turn, '
            "return to it or at least say that it is still unfinished, unless the user "
            "says otherwise or stops you.]"
        )
        assert user_contents(turns.llm.call_log[-1])[-1] == expected + "\n\nTASK C"


async def test_a_cut_request_is_quoted_as_a_short_excerpt(tmp_path):
    long_a = " ".join(["word"] * 80)
    async with queued_turns(tmp_path, [CALL_GATE, "done"]) as turns:
        turns.send(long_a)
        await asyncio.wait_for(turns.gate.started.wait(), 10)
        turns.send("TASK B")
        turns.agent.interrupt(send_now=True)
        await turns.settle()
        note = user_contents(turns.llm.call_log[-1])[-1].split("\n\nTASK B")[0]
        assert '…".' in note
        assert long_a not in note
        assert len(note) < 500


async def test_a_withdrawn_request_is_not_named(tmp_path):
    async with queued_turns(tmp_path, ["done"]) as turns:
        agent = turns.agent
        kept = EventEnvelope(create_user_input_event("KEPT", source="web"))
        gone = EventEnvelope(create_user_input_event("GONE", source="web"))
        gone.withdrawn = True
        agent._record_send_now_cut([gone, kept], full=False, answered=0)
        assert agent.controller.conversation.take_note3_lead(
            turn=9, branch=1
        ) == interrupted_note(["KEPT"])


async def test_cut_turn_without_a_user_request_gets_the_generic_note(tmp_path):
    async with queued_turns(tmp_path, [CALL_GATE, "done"]) as turns:
        turns.send(create_tool_complete_event(job_id="bash_1", content="late result"))
        await asyncio.wait_for(turns.gate.started.wait(), 10)
        turns.agent.interrupt(send_now=True)
        turns.send("TASK B")
        await turns.settle()
        assert user_contents(turns.llm.call_log[-1])[-1] == CUT_GENERIC + "\n\nTASK B"


async def test_cut_drive_turn_gets_no_note(tmp_path):
    drive = TriggerEvent(
        type="drive_task",
        content="drive work",
        prompt_override="do drive work",
    )
    async with queued_turns(tmp_path, [CALL_GATE, "done"]) as turns:
        turns.send(drive)
        await asyncio.wait_for(turns.gate.started.wait(), 10)
        turns.agent.interrupt(send_now=True)
        turns.send("TASK B")
        await turns.settle()
        assert user_contents(turns.llm.call_log[-1])[-1] == "TASK B"


async def test_a_resume_nudge_is_not_quoted(tmp_path):
    restart = create_user_input_event("The server restarted.", source="resume")
    async with queued_turns(tmp_path, [CALL_GATE, "done"]) as turns:
        turns.send(restart)
        await asyncio.wait_for(turns.gate.started.wait(), 10)
        turns.agent.interrupt(send_now=True)
        turns.send("TASK B")
        await turns.settle()
        assert user_contents(turns.llm.call_log[-1])[-1] == CUT_GENERIC + "\n\nTASK B"


async def test_an_awaited_run_is_not_quoted(tmp_path):
    awaited = create_user_input_event("AWAITED", source="web", await_turn=True)
    async with queued_turns(tmp_path, [CALL_GATE, "done"]) as turns:
        turns.send(awaited)
        await asyncio.wait_for(turns.gate.started.wait(), 10)
        turns.agent.interrupt(send_now=True)
        turns.send("TASK B")
        await turns.settle()
        assert user_contents(turns.llm.call_log[-1])[-1] == CUT_GENERIC + "\n\nTASK B"


async def test_a_fold_takes_note3_then_note2_then_note1(tmp_path):
    async with queued_turns(tmp_path, [CALL_GATE, CALL_GATE, "done"]) as turns:
        await turns.start("TASK A")
        turns.agent.interrupt(send_now=True)
        await wait_until(
            lambda: not turns.agent.is_processing, timeout=10, what="cut turn to end"
        )
        turns.gate.started.clear()
        turns.send(create_tool_complete_event(job_id="bash_1", content="late result"))
        await asyncio.wait_for(turns.gate.started.wait(), 10)
        turns.send("TASK B", "TASK C")
        turns.gate.release.set()
        await turns.settle()
        expected = (
            CUT_A
            + "\n\n"
            + WHILE_WORKING
            + "\n\n"
            + SENT_SEPARATELY.format(2)
            + "\n\n[User message 1 of 2]\nTASK B\n\n[User message 2 of 2]\nTASK C"
        )
        assert expected in user_contents(turns.llm.call_log[-1])


async def test_cut_note_stays_out_of_records_and_typed_text(tmp_path):
    store = SessionStore(tmp_path / "cut.kohakutr")
    store.init_meta(
        session_id="cut",
        config_type="agent",
        config_path="",
        pwd=str(tmp_path),
        agents=["queued"],
    )
    try:
        async with queued_turns(tmp_path, [CALL_GATE, "done"], store=store) as turns:
            await turns.start("TASK A")
            turns.send("TASK B")
            turns.agent.interrupt(send_now=True)
            await turns.settle()
            assert typed_contents(turns.agent)[-1] == "TASK B"
            events = store.get_events("queued")
            assert "paused your work" not in repr(events)
            assert "not finished" not in repr(events)
    finally:
        store.close()
