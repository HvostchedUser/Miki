from __future__ import annotations

import asyncio
import math
import os
import signal
from typing import Any, Callable

from .common import maybe_await, truncate_text
from .tools import ToolResult


async def sh(
    command: str,
    timeout: int | None = None,
    on_output: Callable[[str, str], Any] | None = None,
    cwd: str | None = None,
) -> ToolResult:
    """Run a shell command."""
    timeout_seconds: float | None = None
    if timeout is not None:
        if isinstance(timeout, bool):
            raise ValueError("timeout must be a positive number of seconds")
        try:
            timeout_seconds = float(timeout)
        except (TypeError, ValueError) as exc:
            raise ValueError("timeout must be a positive number of seconds") from exc
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("timeout must be a positive number of seconds")

    process_options: dict[str, Any] = {}
    if os.name != "nt":
        # A tool command may start children of its own.  Giving the shell an
        # isolated process group lets Stop/timeout terminate the whole command
        # tree instead of reaping only `/bin/sh` while a grandchild keeps the
        # output pipes (and therefore the agent run) alive.
        process_options["start_new_session"] = True
    process = await asyncio.create_subprocess_shell(
        command,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        cwd=cwd,
        **process_options,
    )
    stdout_parts: list[str] = []
    stderr_parts: list[str] = []

    async def collect(
        reader: asyncio.StreamReader | None, stream_name: str, parts: list[str]
    ) -> None:
        if reader is None:
            return
        while True:
            data = await reader.read(4096)
            if not data:
                break
            text = data.decode("utf-8", errors="replace")
            parts.append(text)
            if on_output:
                await maybe_await(on_output(text, stream_name))

    stdout_task = asyncio.create_task(collect(process.stdout, "stdout", stdout_parts))
    stderr_task = asyncio.create_task(collect(process.stderr, "stderr", stderr_parts))
    timed_out = False

    async def stop_and_reap() -> None:
        if process.returncode is None:
            try:
                if os.name != "nt":
                    os.killpg(process.pid, signal.SIGKILL)
                else:
                    process.kill()
            except ProcessLookupError:
                pass
        # Always await the child lifecycle.  Leaving Process.wait() as a bare
        # coroutine on an argument/error/cancellation path produces a runtime
        # warning and can retain the subprocess transport until interpreter
        # shutdown.
        await process.wait()

    try:
        if timeout_seconds is None:
            await process.wait()
        else:
            await asyncio.wait_for(process.wait(), timeout=timeout_seconds)
    except asyncio.TimeoutError:
        timed_out = True
        await stop_and_reap()
    except BaseException:
        await stop_and_reap()
        await asyncio.gather(stdout_task, stderr_task, return_exceptions=True)
        raise
    else:
        # Process.wait() is complete, but the pipe readers may still have a
        # final buffered chunk to deliver.
        pass
    await asyncio.gather(stdout_task, stderr_task, return_exceptions=True)

    out = "".join(stdout_parts)
    err = "".join(stderr_parts)
    timeout_label = f"{timeout_seconds:g}" if timeout_seconds is not None else ""
    status = f"[timed out after {timeout_label}s]" if timed_out else f"[exit {process.returncode}]"
    text = f"$ {command}\n{status}\n"
    if out:
        text += out
    if err:
        text += ("\n[stderr]\n" if out else "[stderr]\n") + err
    return ToolResult(
        truncate_text(text),
        is_error=timed_out or process.returncode != 0,
        meta={"exit_code": process.returncode, "timed_out": timed_out, "timeout": timeout_seconds},
    )


def setup(ext: Any) -> None:
    async def run_sh(
        command: str, timeout: int | None = None, on_output: Callable[[str, str], Any] | None = None
    ) -> ToolResult:
        return await sh(command, timeout=timeout, on_output=on_output, cwd=ext.agent.cwd)

    ext.tool("sh", run_sh, "Run a shell command.")
