from __future__ import annotations

import asyncio
import json
import os
import socket
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable, Iterable

from .common import json_dumps, positive_int, truncate_text
from .model import ModelClient

DEFAULT_BASE_URL = "http://127.0.0.1:18100/v1"
DEFAULT_MODEL = ""
DEFAULT_CONTEXT_WINDOW = 65_536
DEFAULT_OPENAI_RETRIES = 5
TOKENIZE_PAYLOAD_KEYS = ("content", "prompt", "input")
APPROXIMATE_IMAGE_TOKENS = 1_024
IMAGE_CONTENT_TYPES = frozenset({"image", "image_url", "input_image"})
IMAGE_VALUE_KEYS = frozenset({"data", "file_id", "image", "image_url", "source", "url"})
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
VISION_CONTEXT_WINDOW_KEYS = (
    "vision_context",
    "vision_context_window",
    "image_context",
    "image_context_window",
    "multimodal_context",
    "multimodal_context_window",
)


class ResponseStreamCancelled(Exception):
    pass


class ResponseStreamControl:
    """Close a blocking urllib response when its async consumer goes away."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cancelled = False
        self._response: Any | None = None

    @property
    def cancelled(self) -> bool:
        with self._lock:
            return self._cancelled

    def attach(self, response: Any) -> bool:
        with self._lock:
            if self._cancelled:
                should_close = True
            else:
                self._response = response
                should_close = False
        if should_close:
            try:
                response.close()
            except Exception:
                pass
            return False
        return True

    def detach(self, response: Any) -> None:
        with self._lock:
            if self._response is response:
                self._response = None

    def cancel(self) -> None:
        with self._lock:
            self._cancelled = True
            response = self._response
            self._response = None
        if response is not None:
            try:
                raw = getattr(getattr(response, "fp", None), "raw", None)
                connection = getattr(raw, "_sock", None)
                if connection is not None:
                    connection.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                response.close()
            except Exception:
                pass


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


def is_retryable_request_error(error: BaseException) -> bool:
    if not isinstance(error, APIError):
        return True
    status = error.status
    return status is None or status in {408, 409, 425, 429} or status >= 500


def stream_chunk_commits_response(chunk: Any) -> bool:
    """Return whether retrying the request could duplicate model output.

    Some OpenAI-compatible gateways send an assistant-role frame before the
    model is ready.  That frame carries no user-visible output, so a transport
    failure after it is still safe to retry.  Text, reasoning, tool-call data,
    provider state, usage, or a finish reason commits the response.
    """

    if not isinstance(chunk, dict):
        return True
    if chunk.get("provider_state") is not None or chunk.get("usage") is not None:
        return True
    choices = chunk.get("choices")
    if not isinstance(choices, list):
        return bool(chunk)
    for choice in choices:
        if not isinstance(choice, dict):
            return True
        if choice.get("finish_reason") is not None:
            return True
        delta = choice.get("delta")
        if not isinstance(delta, dict):
            continue
        for key, value in delta.items():
            if key == "role":
                continue
            if value not in (None, "", [], {}):
                return True
    return False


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


def _context_window_from_model_metadata(
    model: dict[str, Any],
    keys: tuple[str, ...],
) -> int | None:
    seen: set[int] = set()

    def walk(value: Any) -> int | None:
        if isinstance(value, dict):
            marker = id(value)
            if marker in seen:
                return None
            seen.add(marker)
            for key in keys:
                found = positive_int(value.get(key))
                if found:
                    return found
            for nested_key in ("metadata", "meta", "extra", "config", "model_info", "info"):
                found = walk(value.get(nested_key))
                if found:
                    return found
        return None

    return walk(model)


def context_window_from_model_metadata(model: dict[str, Any]) -> int | None:
    return _context_window_from_model_metadata(model, CONTEXT_WINDOW_KEYS)


def vision_context_window_from_model_metadata(
    model: dict[str, Any],
) -> int | None:
    """Return a provider's image-bearing context ceiling when advertised."""

    return _context_window_from_model_metadata(model, VISION_CONTEXT_WINDOW_KEYS)


def messages_without_provider_state(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove Miki-only continuation metadata before OpenAI-compatible requests."""

    return [
        {key: value for key, value in message.items() if key != "provider_state"}
        for message in messages
        if isinstance(message, dict)
    ]


def _token_countable_value(
    value: Any,
    *,
    image_scope: bool = False,
    field_name: str = "",
) -> tuple[Any, int]:
    """Replace image payload bytes with a stable marker for token estimates."""

    if isinstance(value, dict):
        content_type = str(value.get("type") or "").strip().lower()
        item_is_image = content_type in IMAGE_CONTENT_TYPES
        nested_image_scope = image_scope or item_is_image
        image_count = int(item_is_image and not image_scope)
        result: dict[str, Any] = {}
        for key, nested in value.items():
            scrubbed, nested_count = _token_countable_value(
                nested,
                image_scope=nested_image_scope,
                field_name=str(key).lower(),
            )
            result[key] = scrubbed
            image_count += nested_count
        return result, image_count
    if isinstance(value, list):
        result: list[Any] = []
        image_count = 0
        for nested in value:
            scrubbed, nested_count = _token_countable_value(
                nested,
                image_scope=image_scope,
            )
            result.append(scrubbed)
            image_count += nested_count
        return result, image_count
    if isinstance(value, str):
        inline_image = value.startswith("data:image/") and ";base64," in value[:128]
        if inline_image:
            marker = "[image]" if image_scope else "[inline image]"
            return marker, 0 if image_scope else 1
        if image_scope and field_name in IMAGE_VALUE_KEYS:
            return "[image]", 0
    return value, 0


def messages_for_token_count(messages: list[dict[str, Any]]) -> tuple[str, int]:
    """Serialize model messages without treating base64 image bytes as text."""

    scrubbed, image_count = _token_countable_value(messages_without_provider_state(messages))
    return (
        json.dumps(
            scrubbed,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        ),
        image_count,
    )


class OpenAIClient(ModelClient):
    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        extra_body: dict[str, Any] | None = None,
        timeout: int = 600,
        retries: int = DEFAULT_OPENAI_RETRIES,
        retry_delay: float = 0.05,
        ca_file: str | None = None,
        api_key_file: str | None = None,
    ):
        self.base_url = (base_url if base_url is not None else DEFAULT_BASE_URL).rstrip("/")
        self.api_key = api_key or ""
        if api_key_file and not self.api_key:
            from pathlib import Path

            self.api_key = Path(api_key_file).expanduser().read_text(encoding="utf-8").strip()
            if not self.api_key:
                raise ValueError(f"API key file is empty: {api_key_file}")
        self.model = model if model is not None else DEFAULT_MODEL
        self.timeout = timeout
        self.retries = max(0, retries)
        self.retry_delay = max(0.0, retry_delay)
        self.extra_body = dict(extra_body or {})
        configured_ca_file = (ca_file or "").strip()
        self.ca_file = (
            os.path.abspath(os.path.expanduser(configured_ca_file)) if configured_ca_file else ""
        )
        self._ssl_context = (
            ssl.create_default_context(cafile=self.ca_file) if self.ca_file else None
        )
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
        time.sleep(min(0.8, self.retry_delay * (2**attempt)))

    def _open_request(self, request: urllib.request.Request):
        options: dict[str, Any] = {"timeout": self.timeout}
        if self._ssl_context is not None:
            options["context"] = self._ssl_context
        return urllib.request.urlopen(request, **options)

    def _request_json_once(
        self, method: str, path: str, payload: dict[str, Any] | None = None
    ) -> Any:
        url = path if path.startswith(("http://", "https://")) else f"{self.base_url}{path}"
        return self._request_json_url_once(method, url, payload)

    def _request_json(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        *,
        max_retries: int | None = None,
    ) -> Any:
        retry_limit = (
            self.retries if max_retries is None else min(self.retries, max(0, max_retries))
        )
        for attempt in range(retry_limit + 1):
            try:
                return self._request_json_once(method, path, payload)
            except Exception as exc:
                if attempt >= retry_limit or not is_retryable_request_error(exc):
                    raise
                self._retry_delay(attempt)
        raise RuntimeError("unreachable retry state")

    def _request_json_url_once(
        self, method: str, url: str, payload: dict[str, Any] | None = None
    ) -> Any:
        data = None if payload is None else json_dumps(payload).encode("utf-8")
        path = urllib.parse.urlparse(url).path or url
        request = urllib.request.Request(
            url,
            data=data,
            headers=self._headers(),
            method=method,
        )
        try:
            with self._open_request(request) as response:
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

    def _server_root(self) -> str:
        if self.base_url.endswith("/v1"):
            return self.base_url[:-3].rstrip("/")
        return self.base_url

    def list_models(self) -> list[dict[str, Any]]:
        payload = self._request_json("GET", "/models")
        if isinstance(payload, dict) and isinstance(payload.get("data"), list):
            return payload["data"]
        return []

    def _selected_model(self, model: str | None = None) -> str:
        if model or self.model:
            return model or self.model
        models = self.list_models()
        selected = next(
            (item for item in models if item.get("is_default")), models[0] if models else {}
        )
        self.model = str(selected.get("id") or "")
        if not self.model:
            raise ValueError("No model available; set model or pass --model.")
        return self.model

    def context_window_for_model(self, model: str | None = None) -> int | None:
        wanted = model or self.model
        try:
            models = self.list_models()
        except Exception:
            return None
        selected = next((item for item in models if item.get("id") == wanted), None)
        if selected is None and models:
            selected = models[0] if not wanted or len(models) == 1 else None
        if not wanted and selected:
            self.model = str(selected.get("id") or "")
        return context_window_from_model_metadata(selected or {})

    def token_count(self, text: str, model: str | None = None) -> int | None:
        if not text or self._tokenize_unavailable:
            return None
        url = os.environ.get("MIKI_TOKENIZE_URL") or f"{self._server_root()}/tokenize"
        payload_keys = (
            [self._tokenize_payload_key]
            if self._tokenize_payload_key
            else list(TOKENIZE_PAYLOAD_KEYS)
        )
        for key in [candidate for candidate in payload_keys if candidate]:
            payload: dict[str, Any] = {key: text, "model": model or self.model}
            try:
                response = self._request_json_url_once("POST", url, payload)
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

    @staticmethod
    def _apply_output_limit(payload: dict[str, Any], limit: int | None) -> None:
        requested = positive_int(limit)
        if requested is None:
            return
        # Preserve an explicitly configured legacy field for local servers
        # that have not adopted max_completion_tokens.  Otherwise use the
        # current Chat Completions field, which also bounds reasoning tokens.
        field = "max_tokens" if "max_tokens" in payload else "max_completion_tokens"
        other_field = "max_completion_tokens" if field == "max_tokens" else "max_tokens"
        configured_values = [
            value
            for value in (
                positive_int(payload.get(field)),
                positive_int(payload.get(other_field)),
            )
            if value is not None
        ]
        configured = min(configured_values) if configured_values else None
        payload.pop(other_field, None)
        payload[field] = min(requested, configured) if configured else requested

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        *,
        independent: bool = False,
        max_output_tokens: int | None = None,
        max_retries: int | None = None,
    ):
        selected_model = model or self.model or await asyncio.to_thread(self._selected_model)
        payload: dict[str, Any] = {
            "model": selected_model,
            "messages": messages_without_provider_state(messages),
            "stream": True,
        }
        if tools:
            payload["tools"] = tools
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice
        self._apply_extra_body(payload)
        self._apply_output_limit(payload, max_output_tokens)
        control = ResponseStreamControl()
        try:
            async for chunk in self._iterate_in_thread(
                lambda: self._stream_chat_sync(payload, max_retries=max_retries, control=control)
            ):
                yield chunk
        finally:
            control.cancel()

    async def _iterate_in_thread(self, iterator_factory: Callable[[], Iterable[Any]]):
        queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
        loop = asyncio.get_running_loop()
        stopped = threading.Event()

        def publish(kind, value):
            if not stopped.is_set():
                loop.call_soon_threadsafe(queue.put_nowait, (kind, value))

        def worker() -> None:
            try:
                for item in iterator_factory():
                    if stopped.is_set():
                        break
                    publish("item", item)
            except BaseException as exc:
                publish("error", exc)
            finally:
                publish("done", None)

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
            stopped.set()
            if finished:
                await task
            elif not task.done():
                task.cancel()

    def _stream_chat_sync(
        self,
        payload: dict[str, Any],
        max_retries: int | None = None,
        control: ResponseStreamControl | None = None,
    ) -> Iterable[dict[str, Any]]:
        retry_limit = (
            self.retries if max_retries is None else min(self.retries, max(0, max_retries))
        )
        for attempt in range(retry_limit + 1):
            response_committed = False
            try:
                stream = (
                    self._stream_chat_once(payload, control)
                    if control
                    else self._stream_chat_once(payload)
                )
                for chunk in stream:
                    if control is not None and control.cancelled:
                        return
                    response_committed = response_committed or stream_chunk_commits_response(chunk)
                    yield chunk
                return
            except Exception as exc:
                if control is not None and control.cancelled:
                    return
                if (
                    response_committed
                    or attempt >= retry_limit
                    or not is_retryable_request_error(exc)
                ):
                    raise
                self._retry_delay(attempt)

    def _stream_chat_once(
        self, payload: dict[str, Any], control: ResponseStreamControl | None = None
    ) -> Iterable[dict[str, Any]]:
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json_dumps(payload).encode("utf-8"),
            headers=self._headers(),
            method="POST",
        )
        try:
            with self._open_request(request) as response:
                if control is not None and not control.attach(response):
                    return
                for raw_line in response:
                    if control is not None and control.cancelled:
                        return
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
                        raise RuntimeError(
                            f"Invalid streaming JSON from POST /chat/completions: {detail}"
                        ) from error
        except urllib.error.HTTPError as error:
            try:
                detail = error.read().decode("utf-8", errors="replace")
            finally:
                error.close()
            raise APIError("POST", "/chat/completions", detail, status=error.code) from error
        except urllib.error.URLError as error:
            raise APIError("POST", "/chat/completions", str(error.reason)) from error
