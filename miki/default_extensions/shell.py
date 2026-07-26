from __future__ import annotations

import asyncio
from typing import Any, Callable

from ..core import maybe_await, truncate_text


async def sh(
    command: str,
    timeout: int | None = None,
    on_output: Callable[[str, str], Any] | None = None,
    cwd: str | None = None,
) -> str:
    """Run a shell command."""
    process = await asyncio.create_subprocess_shell(
        command,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        cwd=cwd,
    )
    stdout_parts: list[str] = []
    stderr_parts: list[str] = []

    async def collect(reader: asyncio.StreamReader | None, stream_name: str, parts: list[str]) -> None:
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
    try:
        await asyncio.wait_for(process.wait(), timeout=timeout)
    except asyncio.TimeoutError:
        timed_out = True
        process.kill()
        await process.wait()
    await asyncio.gather(stdout_task, stderr_task, return_exceptions=True)

    out = "".join(stdout_parts)
    err = "".join(stderr_parts)
    status = f"[timed out after {timeout}s]" if timed_out else f"[exit {process.returncode}]"
    text = f"$ {command}\n{status}\n"
    if out:
        text += out
    if err:
        text += ("\n[stderr]\n" if out else "[stderr]\n") + err
    return truncate_text(text)


def setup(agent: Any) -> None:
    async def run_sh(command: str, timeout: int | None = None, on_output: Callable[[str, str], Any] | None = None) -> str:
        return await sh(command, timeout=timeout, on_output=on_output, cwd=getattr(agent, "cwd", None))

    agent.add_tool("sh", run_sh, "Run a shell command.")
