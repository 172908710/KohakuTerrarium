"""Observe cancellation during POSIX subprocess creation without source edits."""

import argparse
import asyncio
import contextlib
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from kohakuterrarium.builtins.plugins.sandbox import plugin


def emit(event, **details):
    print(json.dumps({"event": event, **details}, default=str), flush=True)


def await_chain(coroutine):
    result = []
    seen = set()
    while coroutine is not None and id(coroutine) not in seen:
        seen.add(id(coroutine))
        frame = getattr(coroutine, "cr_frame", None)
        result.append(
            {
                "awaitable": repr(coroutine),
                "file": frame.f_code.co_filename if frame else None,
                "line": frame.f_lineno if frame else None,
            }
        )
        coroutine = getattr(coroutine, "cr_await", None) or getattr(
            coroutine, "gi_yieldfrom", None
        )
    return result


def process_group_members(pgid):
    result = subprocess.run(
        ["ps", "-axo", "pid,ppid,pgid,stat,command"],
        capture_output=True,
        text=True,
        check=True,
        timeout=5,
    )
    return [
        line
        for line in result.stdout.splitlines()[1:]
        if len(line.split(None, 4)) >= 3 and line.split(None, 4)[2] == str(pgid)
    ]


async def wait_fifo(fd, expected):
    while True:
        try:
            data = os.read(fd, 1)
        except BlockingIOError:
            pass
        else:
            if data == expected:
                return
            if data != b"":
                raise AssertionError(f"Unexpected FIFO byte: {data!r}")
        await asyncio.sleep(0.01)


async def probe(mode):
    loop = asyncio.get_running_loop()
    original_spawn = asyncio.create_subprocess_exec
    original_popen = subprocess.Popen
    original_connect = loop.connect_read_pipe
    original_terminate = plugin.terminate_process_tree
    events = []
    pids = []
    spawn_returned = asyncio.Event()
    started = time.monotonic()

    def record(event, **details):
        item = {"phase": event, "elapsed": time.monotonic() - started, **details}
        events.append(item)
        emit("phase", mode=mode, **item)

    def observe_popen(*args, **kwargs):
        process = original_popen(*args, **kwargs)
        if kwargs.get("start_new_session"):
            pids.append(process.pid)
            record("os_process_started", pid=process.pid)
        return process

    async def observe_spawn(*args, **kwargs):
        record("async_spawn_enter")
        try:
            process = await original_spawn(*args, **kwargs)
        except asyncio.CancelledError:
            record("async_spawn_cancelled")
            raise
        record("async_spawn_returned", pid=process.pid)
        spawn_returned.set()
        return process

    async def delayed_pipe(*args, **kwargs):
        record("pipe_connect_enter")
        if mode != "natural":
            await asyncio.sleep(0.15)
        result = await original_connect(*args, **kwargs)
        record("pipe_connect_returned")
        return result

    async def observe_terminate(process):
        record("project_tree_cleanup_enter", pid=process.pid)
        try:
            return await original_terminate(process)
        finally:
            record("project_tree_cleanup_exit", pid=process.pid)

    task = None
    intervention = False
    observed_failure = False
    with tempfile.TemporaryDirectory(prefix="pr663-spawn-") as directory:
        fifo = Path(directory) / "child.fifo"
        os.mkfifo(fifo)
        fd = os.open(fifo, os.O_RDONLY | os.O_NONBLOCK)
        asyncio.create_subprocess_exec = observe_spawn
        subprocess.Popen = observe_popen
        loop.connect_read_pipe = delayed_pipe
        plugin.terminate_process_tree = observe_terminate
        try:
            task = asyncio.create_task(
                plugin.SandboxPlugin(os_enforce="off").run_subprocess_exec(
                    [
                        "/bin/sh",
                        "-c",
                        '{ printf r; exec sleep 60; } >"$1" &\nwait',
                        "sh",
                        str(fifo),
                    ],
                    cwd=directory,
                ),
                name="observed-original-sandbox-call",
            )
            await asyncio.wait_for(wait_fifo(fd, b"r"), timeout=5)
            record("child_fifo_ready", async_spawn_returned=spawn_returned.is_set())
            if mode == "post_spawn_control":
                await asyncio.wait_for(spawn_returned.wait(), timeout=5)
            window_missed = mode == "during_spawn" and spawn_returned.is_set()
            record(
                "caller_cancels",
                async_spawn_returned=spawn_returned.is_set(),
                intended_window_missed=window_missed,
            )
            task.cancel()
            _, pending = await asyncio.wait({task}, timeout=12)
            members = {pid: process_group_members(pid) for pid in pids}
            try:
                fifo_eof = os.read(fd, 1) == b""
            except BlockingIOError:
                fifo_eof = False
            observed_failure = (
                window_missed or bool(pending) or not task.cancelled() or not fifo_eof
            )
            intervention = bool(pending) or not fifo_eof
            unexpected_exception = (
                repr(task.exception()) if task.done() and not task.cancelled() else None
            )
            emit(
                "observation",
                mode=mode,
                pending_after_12_seconds=bool(pending),
                task_cancelled=task.cancelled(),
                unexpected_exception=unexpected_exception,
                intended_window_missed=window_missed,
                fifo_eof=fifo_eof,
                project_cleanup_entered=any(
                    item["phase"] == "project_tree_cleanup_enter" for item in events
                ),
                process_groups=members,
                await_chain=await_chain(task.get_coro()),
            )
            if pending:
                intervention = True
                record("diagnostic_cleanup_intervention")
                for pid in pids:
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(pid, signal.SIGKILL)
                _, pending = await asyncio.wait({task}, timeout=5)
                emit(
                    "after_group_kill",
                    mode=mode,
                    pending=bool(pending),
                    task_cancelled=task.cancelled(),
                )
            if task.done():
                await asyncio.gather(task, return_exceptions=True)
        finally:
            asyncio.create_subprocess_exec = original_spawn
            subprocess.Popen = original_popen
            loop.connect_read_pipe = original_connect
            plugin.terminate_process_tree = original_terminate
            for pid in pids:
                members = process_group_members(pid)
                if members:
                    intervention = True
                    record("finalizer_group_cleanup", pid=pid, members=members)
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(pid, signal.SIGKILL)
            if task is not None and not task.done():
                task.cancel()
                _, pending = await asyncio.wait({task}, timeout=5)
                if pending:
                    emit("cleanup_did_not_settle", mode=mode)
                    os._exit(2)
            os.close(fd)
    emit("probe_finished", mode=mode, external_cleanup_required=intervention)
    if observed_failure:
        raise RuntimeError(
            "Cancellation did not settle the process tree before cleanup"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "mode", choices=["natural", "during_spawn", "post_spawn_control"]
    )
    args = parser.parse_args()
    if os.name != "posix":
        raise SystemExit("This diagnostic needs a real POSIX runtime")
    emit(
        "environment",
        platform=sys.platform,
        python=sys.version,
        source=plugin.__file__,
        note="Diagnostic instrumentation, not a test-suite pass or proposed fix",
    )
    asyncio.run(probe(args.mode))


if __name__ == "__main__":
    main()
