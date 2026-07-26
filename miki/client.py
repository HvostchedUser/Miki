from __future__ import annotations

import asyncio
import hashlib
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable, Iterable

from .common import json_dumps, positive_int, truncate_text

DEFAULT_BASE_URL = "http://127.0.0.1:18100/v1"
DEFAULT_STARLIGHT_BASE_URL = "http://127.0.0.1:18100/starlight/v1"
DEFAULT_MODEL = "gemma4-26b-a4b-qat:vision"
DEFAULT_CONTEXT_WINDOW = 65_536
DEFAULT_OPENAI_RETRIES = 5
TOKENIZE_MIN_CHARS = 512
TOKENIZE_PAYLOAD_KEYS = ("content", "prompt", "input")
CONTEXT_OVERFLOW_MARKERS = (
    "context_length_exceeded",
    "context window",
    "context limit",
    "maximum context length",
    "too many tokens",
    "token limit",
    "prompt is too long",
    "prompt too long",
    "input is too long",
    "request too large",
)
CONTEXT_WINDOW_KEYS = (
    "context",
    "context_window",
    "context_length",
    "max_context_length",
    "max_context_len",
    "max_model_len",
    "max_sequence_length",
    "input_token_limit",
    "max_input_tokens",
    "n_ctx",
    "num_ctx",
    "ctx_size",
    "context_size",
    "n_ctx_train",
)


class APIError(RuntimeError):
    def __init__(self, method: str, path: str, detail: str, status: int | None = None):
        self.method = method
        self.path = path
        self.detail = detail
        self.status = status
        self.error_fields = api_error_fields(detail)
        prefix = f"HTTP {status}" if status is not None else "Request failed"
        super().__init__(f"{prefix}: {method} {path}: {detail}")

    @property
    def is_context_overflow(self) -> bool:
        values = " ".join(str(value).lower() for value in self.error_fields.values() if value)
        return bool(values) and any(marker in values for marker in CONTEXT_OVERFLOW_MARKERS)


def api_error_fields(detail: str) -> dict[str, Any]:
    try:
        payload = json.loads(detail)
    except json.JSONDecodeError:
        return {"message": detail}
    if not isinstance(payload, dict):
        return {"message": detail}
    error = payload.get("error")
    if isinstance(error, str):
        return {"message": error}
    if isinstance(error, dict):
        return {
            key: error.get(key)
            for key in ("message", "code", "type", "param")
            if error.get(key) is not None
        }
    return {
        key: payload.get(key)
        for key in ("message", "code", "type", "detail")
        if payload.get(key) is not None
    } or {"message": detail}


def is_context_overflow_error(error: BaseException) -> bool:
    if isinstance(error, APIError):
        return error.is_context_overflow
    message = str(error).lower()
    return any(marker in message for marker in CONTEXT_OVERFLOW_MARKERS)


def token_count_from_response(response: Any) -> int | None:
    if isinstance(response, list):
        return len(response)
    if not isinstance(response, dict):
        return None
    for key in ("token_count", "count", "n_tokens", "num_tokens"):
        count = positive_int(response.get(key))
        if count is not None:
            return count
    tokens = response.get("tokens")
    if isinstance(tokens, list):
        return len(tokens)
    usage = response.get("usage")
    if isinstance(usage, dict):
        for key in ("prompt_tokens", "input_tokens", "total_tokens"):
            count = positive_int(usage.get(key))
            if count is not None:
                return count
    return None


def context_window_from_model_metadata(model: dict[str, Any]) -> int | None:
    seen: set[int] = set()

    def walk(value: Any) -> int | None:
        if isinstance(value, dict):
            marker = id(value)
            if marker in seen:
                return None
            seen.add(marker)
            for key in CONTEXT_WINDOW_KEYS:
                found = positive_int(value.get(key))
                if found:
                    return found
            for nested_key in ("metadata", "meta", "extra", "config", "model_info", "info"):
                found = walk(value.get(nested_key))
                if found:
                    return found
        return None

    return walk(model)


class OpenAIClient:
    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        extra_body: dict[str, Any] | None = None,
        timeout: int = 600,
        retries: int = DEFAULT_OPENAI_RETRIES,
        retry_delay: float = 0.05,
    ):
        self.base_url = (base_url or os.environ.get("MIKI_BASE_URL") or os.environ.get("OPENAI_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
        self.api_key = api_key if api_key is not None else os.environ.get("MIKI_API_KEY", os.environ.get("OPENAI_API_KEY", ""))
        self.model = model or os.environ.get("MIKI_MODEL") or os.environ.get("OPENAI_MODEL") or DEFAULT_MODEL
        self.timeout = timeout
        self.retries = max(0, retries)
        self.retry_delay = max(0.0, retry_delay)
        self.extra_body = dict(extra_body or {})
        self._tokenize_unavailable = False
        self._tokenize_payload_key: str | None = None

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _retry_delay(self, attempt: int) -> None:
        if self.retry_delay <= 0:
            return
        time.sleep(min(0.8, self.retry_delay * (2 ** attempt)))

    def _request_json_once(self, method: str, path: str, payload: dict[str, Any] | None = None) -> Any:
        data = None if payload is None else json_dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}{path}",
            data=data,
            headers=self._headers(),
            method=method,
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = response.read().decode("utf-8")
        except urllib.error.HTTPError as error:
            try:
                detail = error.read().decode("utf-8", errors="replace")
            finally:
                error.close()
            raise APIError(method, path, detail, status=error.code) from error
        except urllib.error.URLError as error:
            raise APIError(method, path, str(error.reason)) from error
        try:
            return json.loads(body) if body else None
        except json.JSONDecodeError as error:
            detail = truncate_text(body, 1_000)
            raise RuntimeError(f"Invalid JSON from {method} {path}: {detail}") from error

    def _request_json(self, method: str, path: str, payload: dict[str, Any] | None = None) -> Any:
        for attempt in range(self.retries + 1):
            try:
                return self._request_json_once(method, path, payload)
            except Exception:
                if attempt >= self.retries:
                    raise
                self._retry_delay(attempt)
        raise RuntimeError("unreachable retry state")

    def _request_json_url_once(self, method: str, url: str, payload: dict[str, Any] | None = None) -> Any:
        data = None if payload is None else json_dumps(payload).encode("utf-8")
        path = urllib.parse.urlparse(url).path or url
        request = urllib.request.Request(
            url,
            data=data,
            headers=self._headers(),
            method=method,
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = response.read().decode("utf-8")
        except urllib.error.HTTPError as error:
            try:
                detail = error.read().decode("utf-8", errors="replace")
            finally:
                error.close()
            raise APIError(method, path, detail, status=error.code) from error
        except urllib.error.URLError as error:
            raise APIError(method, path, str(error.reason)) from error
        try:
            return json.loads(body) if body else None
        except json.JSONDecodeError as error:
            detail = truncate_text(body, 1_000)
            raise RuntimeError(f"Invalid JSON from {method} {path}: {detail}") from error

    def _request_json_url(self, method: str, url: str, payload: dict[str, Any] | None = None) -> Any:
        for attempt in range(self.retries + 1):
            try:
                return self._request_json_url_once(method, url, payload)
            except Exception:
                if attempt >= self.retries:
                    raise
                self._retry_delay(attempt)
        raise RuntimeError("unreachable retry state")

    def _server_root(self) -> str:
        if self.base_url.endswith("/v1"):
            return self.base_url[:-3].rstrip("/")
        return self.base_url

    def _post_json_url_once(self, url: str, payload: dict[str, Any]) -> Any:
        path = urllib.parse.urlparse(url).path or url
        request = urllib.request.Request(
            url,
            data=json_dumps(payload).encode("utf-8"),
            headers=self._headers(),
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = response.read().decode("utf-8")
        except urllib.error.HTTPError as error:
            try:
                detail = error.read().decode("utf-8", errors="replace")
            finally:
                error.close()
            raise APIError("POST", path, detail, status=error.code) from error
        except urllib.error.URLError as error:
            raise APIError("POST", path, str(error.reason)) from error
        return json.loads(body) if body else None

    def list_models(self) -> list[dict[str, Any]]:
        payload = self._request_json("GET", "/models")
        if isinstance(payload, dict) and isinstance(payload.get("data"), list):
            return payload["data"]
        return []

    def context_window_for_model(self, model: str | None = None) -> int | None:
        wanted = model or self.model
        try:
            models = self.list_models()
        except Exception:
            return None
        selected = next((item for item in models if item.get("id") == wanted), None)
        if selected is None and models:
            selected = models[0] if len(models) == 1 else None
        return context_window_from_model_metadata(selected or {})

    def token_count(self, text: str, model: str | None = None) -> int | None:
        if not text or self._tokenize_unavailable:
            return None
        url = os.environ.get("MIKI_TOKENIZE_URL") or f"{self._server_root()}/tokenize"
        payload_keys = [self._tokenize_payload_key] if self._tokenize_payload_key else list(TOKENIZE_PAYLOAD_KEYS)
        for key in [candidate for candidate in payload_keys if candidate]:
            payload: dict[str, Any] = {key: text, "model": model or self.model}
            try:
                response = self._post_json_url_once(url, payload)
            except Exception:
                continue
            count = token_count_from_response(response)
            if count is not None:
                self._tokenize_payload_key = key
                return count
        self._tokenize_unavailable = True
        return None

    def _apply_extra_body(self, payload: dict[str, Any]) -> None:
        reserved = {"model", "messages", "stream", "tools", "tool_choice"}
        for key, value in self.extra_body.items():
            if key not in reserved:
                payload[key] = value

    async def complete_text(
        self,
        messages: list[dict[str, Any]],
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
    ) -> str:
        payload: dict[str, Any] = {
            "model": model or self.model,
            "messages": messages,
            "stream": False,
        }
        if tools:
            payload["tools"] = tools
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice
        self._apply_extra_body(payload)
        response = await asyncio.to_thread(self._request_json, "POST", "/chat/completions", payload)
        try:
            message = response["choices"][0]["message"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(f"Unexpected chat completion response: {response!r}") from exc
        content = (
            message.get("content")
            or message.get("reasoning_content")
            or message.get("reasoning")
            or message.get("reasoning_text")
            or ""
        )
        return content or ""

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        tool_choice: str | dict[str, Any] | None = None,
    ):
        payload: dict[str, Any] = {
            "model": model or self.model,
            "messages": messages,
            "stream": True,
        }
        if tools:
            payload["tools"] = tools
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice
        self._apply_extra_body(payload)
        async for chunk in self._iterate_in_thread(lambda: self._stream_chat_sync(payload)):
            yield chunk

    async def stream_chat_stateless(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        tool_choice: str | dict[str, Any] | None = None,
    ):
        async for chunk in self.stream_chat(messages, tools=tools, model=model, tool_choice=tool_choice):
            yield chunk

    async def _iterate_in_thread(self, iterator_factory: Callable[[], Iterable[Any]]):
        queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
        loop = asyncio.get_running_loop()

        def worker() -> None:
            try:
                for item in iterator_factory():
                    loop.call_soon_threadsafe(queue.put_nowait, ("item", item))
            except BaseException as exc:
                loop.call_soon_threadsafe(queue.put_nowait, ("error", exc))
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, ("done", None))

        task = asyncio.create_task(asyncio.to_thread(worker))
        finished = False
        try:
            while True:
                kind, value = await queue.get()
                if kind == "done":
                    finished = True
                    break
                if kind == "error":
                    raise value
                yield value
        finally:
            if finished:
                await task
            elif not task.done():
                task.cancel()

    def _stream_chat_sync(self, payload: dict[str, Any]) -> Iterable[dict[str, Any]]:
        for attempt in range(self.retries + 1):
            yielded = False
            try:
                for chunk in self._stream_chat_once(payload):
                    yielded = True
                    yield chunk
                return
            except Exception:
                if yielded or attempt >= self.retries:
                    raise
                self._retry_delay(attempt)

    def _stream_chat_once(self, payload: dict[str, Any]) -> Iterable[dict[str, Any]]:
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json_dumps(payload).encode("utf-8"),
            headers=self._headers(),
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                for raw_line in response:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line or line.startswith(":"):
                        continue
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        yield json.loads(data)
                    except json.JSONDecodeError as error:
                        detail = truncate_text(data, 1_000)
                        raise RuntimeError(f"Invalid streaming JSON from POST /chat/completions: {detail}") from error
        except urllib.error.HTTPError as error:
            try:
                detail = error.read().decode("utf-8", errors="replace")
            finally:
                error.close()
            raise APIError("POST", "/chat/completions", detail, status=error.code) from error
        except urllib.error.URLError as error:
            raise APIError("POST", "/chat/completions", str(error.reason)) from error


def _stable_message_json(message: dict[str, Any]) -> str:
    return json.dumps(message, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def _rough_token_count(text: str) -> int:
    if not text:
        return 0
    non_ascii = sum(1 for char in text if ord(char) > 127)
    ascii_chars = len(text) - non_ascii
    return max(1, ascii_chars // 4 + non_ascii)


def _valid_chat_prefix_len(messages: list[dict[str, Any]]) -> int:
    for index, message in enumerate(messages):
        if message.get("role") == "system" and index != 0:
            return index
    return len(messages)


class StarlightClient(OpenAIClient):
    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        extra_body: dict[str, Any] | None = None,
        timeout: int = 600,
        retries: int = DEFAULT_OPENAI_RETRIES,
        retry_delay: float = 0.05,
        session_id: str | None = None,
    ):
        super().__init__(
            base_url=base_url or os.environ.get("MIKI_STARLIGHT_BASE_URL") or DEFAULT_STARLIGHT_BASE_URL,
            api_key=api_key,
            model=model,
            extra_body=extra_body,
            timeout=timeout,
            retries=retries,
            retry_delay=retry_delay,
        )
        self.session_id = session_id or os.environ.get("MIKI_STARLIGHT_SESSION", "")
        self._remote_ready = False
        self._remote_messages: list[dict[str, Any]] = []
        self._remote_message_ids: list[str] = []
        self._remote_usage: dict[str, Any] = {}

    def _server_root(self) -> str:
        if self.base_url.endswith("/starlight/v1"):
            return self.base_url[: -len("/starlight/v1")].rstrip("/")
        return super()._server_root()

    def _openai_base_url(self) -> str:
        return f"{self._server_root()}/v1"

    def configure_session(self, session_path: str) -> None:
        if not self.session_id:
            digest = hashlib.sha256(str(session_path).encode("utf-8", errors="ignore")).hexdigest()[:32]
            self.session_id = f"miki:{digest}"

    def list_models(self) -> list[dict[str, Any]]:
        payload = self._request_json_url("GET", f"{self._openai_base_url()}/models")
        if isinstance(payload, dict) and isinstance(payload.get("data"), list):
            return payload["data"]
        return []

    async def complete_text(
        self,
        messages: list[dict[str, Any]],
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
    ) -> str:
        client = OpenAIClient(
            base_url=self._openai_base_url(),
            api_key=self.api_key,
            model=model or self.model,
            extra_body=self.extra_body,
            timeout=self.timeout,
            retries=self.retries,
            retry_delay=self.retry_delay,
        )
        return await client.complete_text(messages, model=model or self.model, tools=tools, tool_choice=tool_choice)

    async def stream_chat_stateless(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        tool_choice: str | dict[str, Any] | None = None,
    ):
        client = OpenAIClient(
            base_url=self._openai_base_url(),
            api_key=self.api_key,
            model=model or self.model,
            extra_body=self.extra_body,
            timeout=self.timeout,
            retries=self.retries,
            retry_delay=self.retry_delay,
        )
        async for chunk in client.stream_chat(messages, tools=tools, model=model or self.model, tool_choice=tool_choice):
            yield chunk

    def _ensure_session(self, model: str | None = None) -> None:
        if not self.session_id:
            self.session_id = "miki:ad-hoc:" + hashlib.sha256(str(time.time_ns()).encode()).hexdigest()[:24]
        if self._remote_ready:
            return
        payload = self._request_json(
            "POST",
            "/sessions",
            {"id": self.session_id, "model": model or self.model, "include_messages": True},
        )
        if not isinstance(payload, dict):
            raise RuntimeError(f"Unexpected Starlight session response: {payload!r}")
        self.session_id = str(payload.get("id") or self.session_id)
        messages = payload.get("messages") or []
        ids = payload.get("message_ids") or []
        self._remote_messages = [message for message in messages if isinstance(message, dict)]
        self._remote_message_ids = [str(item) for item in ids]
        if len(self._remote_message_ids) != len(self._remote_messages):
            self._remote_messages = []
            self._remote_message_ids = []
        valid_prefix = _valid_chat_prefix_len(self._remote_messages)
        if valid_prefix < len(self._remote_messages):
            self._remote_messages = self._remote_messages[:valid_prefix]
            self._remote_message_ids = self._remote_message_ids[:valid_prefix]
        usage = payload.get("usage")
        self._remote_usage = usage if isinstance(usage, dict) else {}
        self._remote_ready = True

    def _prefix_len(self, messages: list[dict[str, Any]]) -> int:
        limit = min(len(messages), len(self._remote_messages))
        index = 0
        while index < limit:
            if _stable_message_json(messages[index]) != _stable_message_json(self._remote_messages[index]):
                break
            index += 1
        return index

    def _response_request(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        model: str | None,
        tool_choice: str | dict[str, Any] | None,
        stream: bool,
    ) -> tuple[dict[str, Any], int, list[dict[str, Any]]]:
        self._ensure_session(model or self.model)
        prefix_len = self._prefix_len(messages)
        parent = self._remote_message_ids[prefix_len - 1] if prefix_len else None
        suffix = messages[prefix_len:]
        payload: dict[str, Any] = {
            "model": model or self.model,
            "parent": parent,
            "input": suffix,
            "stream": stream,
        }
        if tools:
            payload["tools"] = tools
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice
        self._apply_extra_body(payload)
        return payload, prefix_len, suffix

    def _accept_done(self, done: dict[str, Any], prefix_len: int, suffix: list[dict[str, Any]]) -> None:
        input_ids = [str(item) for item in done.get("input_message_ids") or []]
        assistant = done.get("assistant")
        assistant_id = done.get("assistant_id")
        messages = self._remote_messages[:prefix_len] + list(suffix)
        ids = self._remote_message_ids[:prefix_len] + input_ids
        if isinstance(assistant, dict) and assistant_id:
            messages.append(assistant)
            ids.append(str(assistant_id))
        self._remote_messages = messages
        self._remote_message_ids = ids
        usage = done.get("usage")
        self._remote_usage = usage if isinstance(usage, dict) else {}
        self._remote_ready = True

    def session_token_count(self, messages: list[dict[str, Any]], model: str | None = None) -> int | None:
        self._ensure_session(model or self.model)
        base = positive_int(self._remote_usage.get("estimated_head_tokens"))
        if base is None:
            base = positive_int(self._remote_usage.get("prompt_tokens"))
        if base is None:
            return None
        prefix_len = self._prefix_len(messages)
        if prefix_len < len(self._remote_messages):
            return None
        suffix = messages[prefix_len:]
        suffix_tokens = sum(_rough_token_count(_stable_message_json(message)) for message in suffix)
        return base + suffix_tokens

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        tool_choice: str | dict[str, Any] | None = None,
    ):
        payload, prefix_len, suffix = self._response_request(messages, tools, model, tool_choice, stream=True)
        async for chunk in self._iterate_in_thread(lambda: self._stream_starlight_sync(payload, prefix_len, suffix)):
            yield chunk

    def _stream_starlight_sync(self, payload: dict[str, Any], prefix_len: int, suffix: list[dict[str, Any]]) -> Iterable[dict[str, Any]]:
        for attempt in range(self.retries + 1):
            yielded = False
            try:
                for chunk in self._stream_starlight_once(payload, prefix_len, suffix):
                    yielded = True
                    yield chunk
                return
            except Exception:
                self._remote_ready = False
                if yielded or attempt >= self.retries:
                    raise
                self._retry_delay(attempt)

    def _stream_starlight_once(
        self,
        payload: dict[str, Any],
        prefix_len: int,
        suffix: list[dict[str, Any]],
    ) -> Iterable[dict[str, Any]]:
        done_seen = False
        request = urllib.request.Request(
            f"{self.base_url}/sessions/{urllib.parse.quote(self.session_id, safe=':')}/responses",
            data=json_dumps(payload).encode("utf-8"),
            headers=self._headers(),
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                event = "message"
                data_lines: list[str] = []
                for raw_line in response:
                    line = raw_line.decode("utf-8", errors="replace").rstrip("\n")
                    if not line:
                        parsed = self._handle_starlight_event(event, "\n".join(data_lines), prefix_len, suffix)
                        event = "message"
                        data_lines = []
                        if parsed is None:
                            continue
                        kind, value = parsed
                        if kind == "chunk":
                            yield value
                        elif kind == "error":
                            raise APIError("POST", "/starlight/v1/responses", json_dumps(value), status=response.status)
                        elif kind == "done":
                            done_seen = True
                        continue
                    if line.startswith("event:"):
                        event = line.split(":", 1)[1].strip()
                    elif line.startswith("data:"):
                        data_lines.append(line.split(":", 1)[1].lstrip())
            if not done_seen:
                self._remote_ready = False
                raise APIError("POST", "/starlight/v1/responses", "stream ended before Starlight done event")
        except urllib.error.HTTPError as error:
            try:
                detail = error.read().decode("utf-8", errors="replace")
            finally:
                error.close()
            self._remote_ready = False
            raise APIError("POST", "/starlight/v1/responses", detail, status=error.code) from error
        except urllib.error.URLError as error:
            self._remote_ready = False
            raise APIError("POST", "/starlight/v1/responses", str(error.reason)) from error

    def _handle_starlight_event(
        self,
        event: str,
        data: str,
        prefix_len: int,
        suffix: list[dict[str, Any]],
    ) -> tuple[str, Any] | None:
        if not data:
            return None
        if event == "chunk":
            return "chunk", json.loads(data)
        if event == "done":
            payload = json.loads(data)
            self._accept_done(payload, prefix_len, suffix)
            return "done", payload
        if event == "error":
            return "error", json.loads(data)
        return None
