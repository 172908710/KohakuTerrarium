"""Agent interrupt, per-job cancel and foreground-to-background promotion."""

import asyncio
from typing import Any

from kohakuterrarium.core.asyncio_compat import request_cancellation
from kohakuterrarium.core.conversation.model_notes import request_excerpt
from kohakuterrarium.core.event_inbox import TurnOutcome
from kohakuterrarium.utils.logging import get_logger

logger = get_logger(__name__)


def _sent_by_user(event: Any) -> bool:
    """Whether ``event`` is a user message that was not awaited or a resume nudge."""
    if getattr(event, "type", None) != "user_input":
        return False
    context = getattr(event, "context", None) or {}
    if context.get("await_turn") or context.get("source") == "resume":
        return False
    return True


def _last_user_request(conversation: Any, *, full: bool) -> list[str]:
    """The last message the user typed, for a rerun without a new text."""
    for message in reversed(conversation.get_messages()):
        if getattr(message, "role", None) != "user":
            continue
        metadata = getattr(message, "metadata", None) or {}
        if metadata.get("kind") or metadata.get("tool_result_phase") == "final":
            continue
        text = request_excerpt(message.content, full=full)
        if text:
            return [text]
    return []


class AgentInterruptMixin:
    """Stop the active turn, cancel single jobs, promote direct jobs."""

    def _init_interrupt_state(self) -> None:
        # Interrupt: flag + task reference for immediate cancellation
        self._interrupt_requested = False
        self._processing_task: asyncio.Task | None = None
        self._turn_completion: asyncio.Future[None] | None = None
        # How many events of the active run the model has finished answering.
        self._answered_events = 0
        self._branch_request_id: str | None = None
        self._branch_execution_error: tuple[str | None, str] | None = None

        self._active_handles: dict[str, Any] = {}
        self._interrupt_finalizers: set[asyncio.Task] = set()
        self._interrupt_finalizer_error: str | None = None
        self._interrupt_fence_wakeup = asyncio.Event()
        self._direct_job_meta: dict[str, dict[str, Any]] = {}
        self._bg_controller_notify: dict[str, bool] = {}
        # Turn that spawned each running job — the clear flow cancels jobs
        # whose spawn turn the mutation discards; None = unknown (retained).
        self._job_spawn_turn: dict[str, int | None] = {}
        # Jobs whose completion notifications the clear flow drops.
        self._cleared_job_ids: set[str] = set()
        # Deliverable background jobs (notify=True, non-stateful/-interactive)
        # this turn spawned; the output-wiring guard defers only on these.
        self._turn_dispatched_bg: set[str] = set()

    def interrupt(self, *, send_now: bool = False) -> None:
        """Cancel the active turn; background jobs untouched.

        ``send_now`` marks the cut so the next user message can name the
        interrupted requests; a plain stop forgets a pending note. The
        consumer's turn body swallows the cancellation, finalizes, and
        loops — so any events still queued on the inbox process as the next
        fresh turn (no explicit re-fire needed). Queued Drive deliveries
        are dropped WITHOUT running and settle as user-interrupted, so the
        dispatcher pauses their drive instead of redelivering."""
        active = getattr(self, "_active_event_run", None)
        if send_now:
            if active and not active[0].event.context.get("interrupted_by_user"):
                active[0].event.context["send_now"] = True
        else:
            self._clear_note3_state()
            for envelope in active or []:
                envelope.event.context.pop("send_now", None)
        if active:
            active[0].event.context["interrupted_by_user"] = True
        self._interrupt_active_turn()
        if self.plugins:
            asyncio.create_task(self.plugins.notify("on_interrupt"))
        dropped = self._event_inbox.remove_where(
            lambda ev: ev.type.startswith("drive_")
        )
        for env in dropped:
            fut = env.future
            if fut is not None and not fut.done():
                fut.set_result(
                    TurnOutcome(
                        status="interrupted",
                        was_primary=False,
                        interrupted_by_user=True,
                    )
                )
        if dropped:
            logger.info(
                "Dropped queued Drive deliveries after user interrupt",
                count=len(dropped),
            )
        logger.info("Agent interrupted", agent_name=self.config.name)

    def _clear_note3_state(self) -> None:
        """Forget a Send-now note that has not been delivered yet."""
        conversation = getattr(getattr(self, "controller", None), "conversation", None)
        if conversation is not None:
            conversation.clear_note3_state()

    def _record_send_now_cut(
        self, run: list[Any], *, full: bool, answered: int
    ) -> None:
        """Record the requests a confirmed Send-now interrupt cut off."""
        conversation = getattr(getattr(self, "controller", None), "conversation", None)
        if conversation is None:
            return
        requests: list[str] = []
        for index, envelope in enumerate(run):
            if index < answered or envelope.withdrawn:
                continue
            event = envelope.event
            if not _sent_by_user(event):
                continue
            text = request_excerpt(event.content, full=full)
            if text:
                requests.append(text)
        primary = run[0].event if run else None
        if not requests and primary is not None:
            context = primary.context or {}
            if str(primary.type).startswith("drive_"):
                return
            if context.get("rerun") and not context.get("edited"):
                requests = _last_user_request(conversation, full=full)
        if not requests and answered >= len(run):
            return
        conversation.record_note3_cut(
            requests,
            turn=getattr(self, "_turn_index", None),
            branch=getattr(self, "_branch_id", None),
            generic=not requests,
        )

    def _interrupt_active_turn(self) -> None:
        """Cancel the current controller and its foreground jobs."""
        already_requested = self._interrupt_requested
        self._interrupt_requested = True
        self.controller._interrupted = True
        self._interrupt_fence_wakeup.set()
        processing = getattr(self, "_processing_task", None)
        if processing and not processing.done() and not already_requested:
            request_cancellation(processing)
        for job_id in list(self._active_handles.keys()):
            self._interrupt_direct_job(job_id)

    def _cancel_job(self, job_id: str, job_name: str) -> None:
        """Cancel a single running job by ID (tool or sub-agent).

        Called from the TUI running panel click handler.
        """
        cancelled = self._interrupt_direct_job(job_id)

        if not cancelled:
            # Try executor (tools) first
            task = self.executor._tasks.get(job_id)
            if task and not task.done():
                request_cancellation(task)
                cancelled = True

            # Try sub-agent manager. Use cooperative cancellation so
            # any tokens accumulated before cancellation are preserved in
            # the final SubAgentResult and session trace.
            if not cancelled:
                sa_task = self.subagent_manager._tasks.get(job_id)
                if sa_task and not sa_task.done():
                    job = self.subagent_manager._jobs.get(job_id)
                    if job and hasattr(job, "subagent"):
                        job.subagent.cancel()
                    request_cancellation(sa_task)
                    cancelled = True

        if cancelled:
            logger.info(
                "Job cancelled via TUI",
                job_id=job_id,
                job_name=job_name,
                agent_name=self.config.name,
            )
            # Notify output so the running panel updates
            self.output_router.notify_activity(
                "job_cancel_requested",
                f"Cancellation requested: {job_name}",
                metadata={"job_id": job_id, "job_name": job_name},
            )

    def _promote_handle(self, job_id: str) -> bool:
        """Promote a direct task to background. Thread-safe (TUI + API)."""
        handle = self._active_handles.get(job_id)
        if not handle:
            return False

        def promote_if_unclaimed() -> bool:
            if (
                self._active_handles.get(job_id) is not handle
                or self._direct_job_meta.get(job_id, {}).get("settlement_owner")
                == "finalizer"
            ):
                return False
            if not handle.promote():
                return False
            self.output_router.notify_activity(
                "task_promoted",
                f"[{job_id}] Moved to background",
                metadata={"job_id": job_id},
            )
            logger.info("Task promoted via UI", job_id=job_id)
            return True

        # Thread-safe promotion: asyncio.Event.set() must run on the
        # event loop thread. TUI calls this from Textual's thread.
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            # TUI thread — schedule on the loop captured at ``start()``.
            # ``asyncio.get_event_loop()`` is unsafe on Python 3.14+.
            loop = getattr(self, "_loop", None)
            if loop is None or loop.is_closed():
                try:
                    loop = asyncio.get_event_loop()
                except RuntimeError:
                    return False
            loop.call_soon_threadsafe(promote_if_unclaimed)
            return True
        return promote_if_unclaimed()
