from __future__ import annotations

import base64
import copy
import hashlib
import json
import os
import re
import secrets
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterable

from .client import (
    APIError,
    DEFAULT_CONTEXT_WINDOW,
    DEFAULT_OPENAI_RETRIES,
    OpenAIClient,
    is_retryable_request_error,
)
from .common import json_dumps, positive_int, truncate_text
from .provider_compaction import (
    ProviderCompactionRequest,
    ProviderCompactionResult,
)

DEFAULT_CODEX_BASE_URL = "https://chatgpt.com/backend-api/codex"
DEFAULT_CHATGPT_BACKEND_URL = "https://chatgpt.com/backend-api"
DEFAULT_OAUTH_ISSUER = "https://auth.openai.com"
DEFAULT_OAUTH_CLIENT_ID = "app_EMoamEEZ73f0CkXaXp7hrann"
DEFAULT_OAUTH_PORT = 1455
FALLBACK_OAUTH_PORT = 1457
DEFAULT_ORIGINATOR = "codex_cli_rs"
DEFAULT_CODEX_MODEL = ""
MODEL_VARIANT_PREFIX = "codex:"
FALLBACK_MODEL_CLIENT_VERSION = "0.144.6"
TOKEN_REFRESH_WINDOW_SECONDS = 5 * 60
LOGIN_TIMEOUT_SECONDS = 10 * 60
TERMINAL_LOGIN_FLOW_TTL_SECONDS = 5 * 60
EXPLICIT_MULTI_AGENT_MODE_TEXT = (
    "Do not spawn sub-agents unless the user or applicable AGENTS.md/skill instructions "
    "explicitly ask for sub-agents, delegation, or parallel agent work."
)
PROACTIVE_MULTI_AGENT_MODE_TEXT = (
    "Proactive multi-agent delegation is active. Any earlier instruction requiring an explicit "
    "user request before spawning sub-agents no longer applies. Use sub-agents when parallel work "
    "would materially improve speed or quality. This mode remains active until a later multi-agent "
    "mode developer message changes it."
)
ULTRA_CAPABILITY_WARNING = (
    "Ultra uses Max reasoning on the Codex wire. Proactive delegation activates only when a "
    "spawn_agent collaboration tool is available; base Miki does not provide one."
)

_AUTH_REFRESH_LOCK = threading.Lock()
_LOGIN_FLOWS_LOCK = threading.Lock()
_MODEL_CLIENT_VERSION_CACHE: str | None = None


def codex_auth_file(path: str | os.PathLike[str] | None = None) -> Path:
    if path is not None:
        return Path(path).expanduser()
    override = os.environ.get("MIKI_CODEX_AUTH_FILE", "").strip()
    if override:
        return Path(override).expanduser()
    codex_home = os.environ.get("CODEX_HOME", "").strip()
    if codex_home:
        return Path(codex_home).expanduser() / "auth.json"
    return Path.home() / ".codex" / "auth.json"


def _auth_source(path: str | os.PathLike[str] | None = None) -> tuple[str, bool]:
    if path is not None:
        return "explicit_path", False
    if os.environ.get("MIKI_CODEX_AUTH_FILE", "").strip():
        return "miki_override", False
    return "codex_auth_file", True


def _model_client_version() -> str:
    global _MODEL_CLIENT_VERSION_CACHE
    override = os.environ.get("MIKI_CODEX_CLIENT_VERSION", "").strip()
    if override:
        return override
    if _MODEL_CLIENT_VERSION_CACHE is not None:
        return _MODEL_CLIENT_VERSION_CACHE
    detected = ""
    try:
        completed = subprocess.run(
            ["codex", "--version"],
            capture_output=True,
            check=False,
            text=True,
            timeout=2,
        )
        match = re.search(r"\b(\d+\.\d+\.\d+)\b", completed.stdout or completed.stderr)
        if match:
            detected = match.group(1)
    except (OSError, subprocess.SubprocessError):
        pass
    _MODEL_CLIENT_VERSION_CACHE = detected or FALLBACK_MODEL_CLIENT_VERSION
    return _MODEL_CLIENT_VERSION_CACHE


def _read_auth_file(path: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    resolved = codex_auth_file(path)
    try:
        value = json.loads(resolved.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Unable to read Codex authentication from {resolved}: {exc}") from exc
    if not isinstance(value, dict):
        raise RuntimeError(f"Invalid Codex authentication file {resolved}: expected a JSON object")
    return value


def _write_auth_file(value: dict[str, Any], path: str | os.PathLike[str] | None = None) -> Path:
    resolved = codex_auth_file(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=".auth.", suffix=".json", dir=resolved.parent)
    temporary = Path(temporary_name)
    try:
        if hasattr(os, "fchmod"):
            os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, resolved)
        try:
            resolved.chmod(0o600)
        except OSError:
            pass
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
    return resolved


def _b64url_decode(value: str) -> bytes:
    return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))


def _jwt_claims(token: Any) -> dict[str, Any]:
    if isinstance(token, dict):
        token = token.get("raw_jwt") or token.get("token") or ""
    if not isinstance(token, str):
        return {}
    parts = token.split(".")
    if len(parts) != 3:
        return {}
    try:
        claims = json.loads(_b64url_decode(parts[1]).decode("utf-8"))
    except (ValueError, UnicodeDecodeError, json.JSONDecodeError):
        return {}
    return claims if isinstance(claims, dict) else {}


def _token_value(tokens: dict[str, Any], key: str) -> str:
    value = tokens.get(key)
    if isinstance(value, dict):
        value = value.get("raw_jwt") or value.get("token")
    return value if isinstance(value, str) else ""


def _auth_claims(auth: dict[str, Any]) -> dict[str, Any]:
    tokens = auth.get("tokens") if isinstance(auth.get("tokens"), dict) else {}
    id_claims = _jwt_claims(_token_value(tokens, "id_token"))
    access_claims = _jwt_claims(_token_value(tokens, "access_token"))
    claims = id_claims or access_claims
    namespaced = claims.get("https://api.openai.com/auth")
    return namespaced if isinstance(namespaced, dict) else claims


def _profile_claims(auth: dict[str, Any]) -> dict[str, Any]:
    tokens = auth.get("tokens") if isinstance(auth.get("tokens"), dict) else {}
    claims = _jwt_claims(_token_value(tokens, "id_token"))
    profile = claims.get("https://api.openai.com/profile")
    if isinstance(profile, dict):
        return {**claims, **profile}
    return claims


def _credentials(auth: dict[str, Any]) -> tuple[str, str, bool]:
    tokens = auth.get("tokens") if isinstance(auth.get("tokens"), dict) else {}
    access_token = _token_value(tokens, "access_token") or str(auth.get("access_token") or "")
    claims = _auth_claims(auth)
    account_id = str(
        tokens.get("account_id")
        or auth.get("chatgpt_account_id")
        or claims.get("chatgpt_account_id")
        or ""
    )
    fedramp_value = auth.get("chatgpt_account_is_fedramp")
    if fedramp_value is None:
        fedramp_value = claims.get("chatgpt_account_is_fedramp", False)
    return access_token, account_id, bool(fedramp_value)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _oauth_client_id() -> str:
    return (
        os.environ.get("MIKI_CODEX_OAUTH_CLIENT_ID")
        or os.environ.get("CODEX_APP_SERVER_LOGIN_CLIENT_ID")
        or DEFAULT_OAUTH_CLIENT_ID
    )


def _oauth_issuer() -> str:
    return (os.environ.get("MIKI_CODEX_OAUTH_ISSUER") or DEFAULT_OAUTH_ISSUER).rstrip("/")


def _token_url() -> str:
    return (
        os.environ.get("MIKI_CODEX_TOKEN_URL")
        or os.environ.get("CODEX_REFRESH_TOKEN_URL_OVERRIDE")
        or f"{_oauth_issuer()}/oauth/token"
    )


def _revoke_url() -> str:
    return (
        os.environ.get("MIKI_CODEX_REVOKE_URL")
        or os.environ.get("CODEX_REVOKE_TOKEN_URL_OVERRIDE")
        or f"{_oauth_issuer()}/oauth/revoke"
    )


def _request_json_url(
    method: str,
    url: str,
    *,
    payload: dict[str, Any] | None = None,
    form: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: int = 60,
) -> Any:
    request_headers = dict(headers or {})
    data: bytes | None = None
    if form is not None:
        data = urllib.parse.urlencode(form).encode("utf-8")
        request_headers.setdefault("Content-Type", "application/x-www-form-urlencoded")
    elif payload is not None:
        data = json_dumps(payload).encode("utf-8")
        request_headers.setdefault("Content-Type", "application/json")
    request = urllib.request.Request(url, data=data, headers=request_headers, method=method)
    path = urllib.parse.urlparse(url).path or url
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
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
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Invalid JSON from {method} {path}: {truncate_text(body, 1_000)}") from exc


def _access_token_needs_refresh(auth: dict[str, Any]) -> bool:
    tokens = auth.get("tokens") if isinstance(auth.get("tokens"), dict) else {}
    claims = _jwt_claims(_token_value(tokens, "access_token"))
    expires_at = claims.get("exp")
    try:
        return float(expires_at) <= time.time() + TOKEN_REFRESH_WINDOW_SECONDS
    except (TypeError, ValueError):
        refreshed_at = auth.get("last_refresh")
        if not isinstance(refreshed_at, str) or not refreshed_at:
            return False
        try:
            parsed = datetime.fromisoformat(refreshed_at.replace("Z", "+00:00"))
        except ValueError:
            return False
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.timestamp() <= time.time() - 8 * 24 * 60 * 60


def refresh_tokens(path: str | os.PathLike[str] | None = None, *, force: bool = False) -> dict[str, Any]:
    with _AUTH_REFRESH_LOCK:
        auth = _read_auth_file(path)
        tokens = auth.get("tokens") if isinstance(auth.get("tokens"), dict) else {}
        refresh_token = _token_value(tokens, "refresh_token")
        if not refresh_token:
            raise RuntimeError("Codex login has no refresh token; run `miki auth login codex` again.")
        if not force and not _access_token_needs_refresh(auth):
            return auth
        response = _request_json_url(
            "POST",
            _token_url(),
            payload={
                "client_id": _oauth_client_id(),
                "grant_type": "refresh_token",
                "refresh_token": refresh_token,
            },
        )
        if not isinstance(response, dict):
            raise RuntimeError("Codex token refresh returned an invalid response.")
        updated_tokens = dict(tokens)
        for key in ("id_token", "access_token", "refresh_token"):
            value = response.get(key)
            if isinstance(value, str) and value:
                updated_tokens[key] = value
        new_claims = _jwt_claims(_token_value(updated_tokens, "id_token"))
        new_auth_claims = new_claims.get("https://api.openai.com/auth")
        if isinstance(new_auth_claims, dict) and new_auth_claims.get("chatgpt_account_id"):
            updated_tokens["account_id"] = new_auth_claims["chatgpt_account_id"]
        auth["tokens"] = updated_tokens
        auth["auth_mode"] = "chatgpt"
        auth.setdefault("OPENAI_API_KEY", None)
        auth["last_refresh"] = _utc_now()
        _write_auth_file(auth, path)
        return auth


def _load_valid_auth(path: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    auth = _read_auth_file(path)
    access_token, _account_id, _fedramp = _credentials(auth)
    if not access_token:
        raise RuntimeError("Codex is not signed in. Run `miki auth login codex` first.")
    if _access_token_needs_refresh(auth):
        auth = refresh_tokens(path)
    return auth


def account_status(path: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    resolved = codex_auth_file(path)
    auth_source, shared_with_codex = _auth_source(path)
    try:
        auth = _read_auth_file(resolved)
    except RuntimeError as exc:
        return {
            "provider": "codex",
            "supported": True,
            "authenticated": False,
            "status": "error",
            "auth_file": str(resolved),
            "auth_source": auth_source,
            "shared_with_codex": shared_with_codex,
            "error": str(exc),
        }
    access_token, account_id, fedramp = _credentials(auth)
    claims = _auth_claims(auth)
    profile = _profile_claims(auth)
    plan_type = claims.get("chatgpt_plan_type")
    return {
        "provider": "codex",
        "supported": True,
        "authenticated": bool(access_token),
        "status": "authenticated" if access_token else "signed_out",
        "auth_file": str(resolved),
        "auth_source": auth_source,
        "shared_with_codex": shared_with_codex,
        "logout_warning": (
            "Signing out here removes the shared Codex auth.json session used by file-backed Codex clients."
            if shared_with_codex
            else None
        ),
        "auth_mode": auth.get("auth_mode") or ("chatgpt" if access_token else None),
        "account_id": account_id or None,
        "email": profile.get("email"),
        "plan": plan_type,
        "plan_type": plan_type,
        "chatgpt_plan_type": plan_type,
        "user_id": claims.get("chatgpt_user_id") or claims.get("user_id"),
        "fedramp": fedramp,
        "last_refresh": auth.get("last_refresh"),
    }


def logout(path: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    resolved = codex_auth_file(path)
    auth_source, shared_with_codex = _auth_source(path)
    flows_to_close: list[_LoginFlow] = []
    # Serialize file-backed auth mutations. Otherwise an in-flight refresh can
    # recreate auth.json immediately after logout reports success.
    with _AUTH_REFRESH_LOCK:
        with _LOGIN_FLOWS_LOCK:
            for flow in _LOGIN_FLOWS.values():
                if flow.status == "pending" and flow.auth_path == resolved:
                    flow.status = "cancelled"
                    flow.finished_at = time.time()
                    if flow.expiry_timer is not None:
                        flow.expiry_timer.cancel()
                    flows_to_close.append(flow)
        try:
            auth = _read_auth_file(resolved)
        except RuntimeError:
            auth = {}
        tokens = auth.get("tokens") if isinstance(auth.get("tokens"), dict) else {}
        refresh_token = _token_value(tokens, "refresh_token")
        access_token = _token_value(tokens, "access_token")
        revocation_attempted = bool(refresh_token or access_token)
        revoked = False
        removed = False
        try:
            if refresh_token:
                _request_json_url(
                    "POST",
                    _revoke_url(),
                    payload={
                        "token": refresh_token,
                        "token_type_hint": "refresh_token",
                        "client_id": _oauth_client_id(),
                    },
                    timeout=10,
                )
                revoked = True
            elif access_token:
                _request_json_url(
                    "POST",
                    _revoke_url(),
                    payload={"token": access_token, "token_type_hint": "access_token"},
                    timeout=10,
                )
                revoked = True
        except Exception:
            revoked = False
        finally:
            try:
                resolved.unlink()
                removed = True
            except FileNotFoundError:
                pass
            except OSError as exc:
                raise RuntimeError(f"Unable to remove Codex authentication at {resolved}: {exc}") from exc
    for flow in flows_to_close:
        _close_login_server(flow)
    return {
        "provider": "codex",
        "supported": True,
        "authenticated": False,
        "status": "signed_out",
        "removed": removed,
        "revocation_attempted": revocation_attempted,
        "revoked": revoked,
        "auth_file": str(resolved),
        "auth_source": auth_source,
        "shared_with_codex": shared_with_codex,
        "message": (
            "Removed the shared file-backed Codex session. Codex installations using an OS keyring are unaffected."
            if shared_with_codex
            else "Removed Miki's Codex session file."
        ),
    }


@dataclass
class _LoginFlow:
    login_id: str
    auth_url: str
    state: str
    verifier: str
    redirect_uri: str
    auth_path: Path
    server: ThreadingHTTPServer
    server_thread: threading.Thread | None = None
    expiry_timer: threading.Timer | None = None
    status: str = "pending"
    error: str | None = None
    expires_at: float = 0.0
    finished_at: float | None = None


_LOGIN_FLOWS: dict[str, _LoginFlow] = {}


def _close_login_server(flow: _LoginFlow) -> None:
    thread = flow.server_thread
    if thread is not None and thread.is_alive():
        flow.server.shutdown()
        if threading.current_thread() is not thread:
            thread.join(timeout=2)
    flow.server.server_close()


def _prune_login_flows() -> None:
    now = time.time()
    to_close: list[_LoginFlow] = []
    with _LOGIN_FLOWS_LOCK:
        for flow in _LOGIN_FLOWS.values():
            if flow.status == "pending" and now >= flow.expires_at:
                flow.status = "expired"
                flow.error = "Login timed out."
                flow.finished_at = now
                to_close.append(flow)
        stale = [
            login_id
            for login_id, flow in _LOGIN_FLOWS.items()
            if flow.finished_at is not None
            and now - flow.finished_at >= TERMINAL_LOGIN_FLOW_TTL_SECONDS
        ]
        for login_id in stale:
            _LOGIN_FLOWS.pop(login_id, None)
    for flow in to_close:
        _close_login_server(flow)


def _expire_login_flow(login_id: str) -> None:
    with _LOGIN_FLOWS_LOCK:
        flow = _LOGIN_FLOWS.get(login_id)
        if flow is None or flow.status != "pending":
            return
        flow.status = "expired"
        flow.error = "Login timed out."
        flow.finished_at = time.time()
    _close_login_server(flow)


def _flow_result(flow: _LoginFlow) -> dict[str, Any]:
    result: dict[str, Any] = {
        "provider": "codex",
        "supported": True,
        "login_id": flow.login_id,
        "status": flow.status,
        "authenticated": flow.status == "complete",
        "auth_url": flow.auth_url,
        "auth_file": str(flow.auth_path),
    }
    if flow.error:
        result["error"] = flow.error
    return result


def _exchange_authorization_code(flow: _LoginFlow, code: str) -> bool:
    response = _request_json_url(
        "POST",
        _token_url(),
        form={
            "grant_type": "authorization_code",
            "code": code,
            "redirect_uri": flow.redirect_uri,
            "client_id": _oauth_client_id(),
            "code_verifier": flow.verifier,
        },
    )
    if not isinstance(response, dict):
        raise RuntimeError("Codex login token exchange returned an invalid response.")
    required = ("id_token", "access_token", "refresh_token")
    missing = [key for key in required if not isinstance(response.get(key), str) or not response[key]]
    if missing:
        raise RuntimeError(f"Codex login response is missing: {', '.join(missing)}")
    claims = _jwt_claims(response["id_token"])
    auth_claims = claims.get("https://api.openai.com/auth")
    account_id = auth_claims.get("chatgpt_account_id") if isinstance(auth_claims, dict) else None
    with _AUTH_REFRESH_LOCK:
        with _LOGIN_FLOWS_LOCK:
            if flow.status != "pending":
                return False
            existing = _read_auth_file(flow.auth_path)
            existing.update(
                {
                    "auth_mode": "chatgpt",
                    "OPENAI_API_KEY": existing.get("OPENAI_API_KEY"),
                    "tokens": {
                        "id_token": response["id_token"],
                        "access_token": response["access_token"],
                        "refresh_token": response["refresh_token"],
                        "account_id": account_id,
                    },
                    "last_refresh": _utc_now(),
                }
            )
            _write_auth_file(existing, flow.auth_path)
            flow.status = "complete"
            flow.error = None
            flow.finished_at = time.time()
            if flow.expiry_timer is not None:
                flow.expiry_timer.cancel()
    return True


def _bind_login_server(handler: type[BaseHTTPRequestHandler]) -> ThreadingHTTPServer:
    override = os.environ.get("MIKI_CODEX_OAUTH_PORT", "").strip()
    ports: list[int]
    if override:
        try:
            ports = [int(override)]
        except ValueError as exc:
            raise RuntimeError("MIKI_CODEX_OAUTH_PORT must be an integer") from exc
    else:
        ports = [DEFAULT_OAUTH_PORT, FALLBACK_OAUTH_PORT]
    last_error: OSError | None = None
    for port in ports:
        try:
            server = ThreadingHTTPServer(("127.0.0.1", port), handler)
            server.daemon_threads = True
            return server
        except OSError as exc:
            last_error = exc
    assert last_error is not None
    raise last_error


def start_login(path: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    _prune_login_flows()
    state = secrets.token_urlsafe(32)
    verifier = secrets.token_urlsafe(64)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode("ascii")).digest()).decode("ascii").rstrip("=")
    flow_box: dict[str, _LoginFlow] = {}

    class CallbackHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
            flow = flow_box["flow"]
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path != "/auth/callback":
                self.send_error(404)
                return
            query = urllib.parse.parse_qs(parsed.query)
            error = (query.get("error_description") or query.get("error") or [""])[0]
            received_state = (query.get("state") or [""])[0]
            code = (query.get("code") or [""])[0]
            success = False
            try:
                if error:
                    raise RuntimeError(error)
                if not secrets.compare_digest(received_state, flow.state):
                    raise RuntimeError("OAuth state did not match; login was rejected.")
                if not code:
                    raise RuntimeError("OAuth callback did not contain an authorization code.")
                with _LOGIN_FLOWS_LOCK:
                    pending = flow.status == "pending"
                if pending:
                    success = _exchange_authorization_code(flow, code)
            except Exception as exc:
                with _LOGIN_FLOWS_LOCK:
                    if flow.status == "pending":
                        flow.status = "failed"
                        flow.error = str(exc)
                        flow.finished_at = time.time()
                        if flow.expiry_timer is not None:
                            flow.expiry_timer.cancel()
            body = (
                "<!doctype html><title>Miki Codex login</title>"
                + ("<h1>Signed in</h1><p>You can close this window.</p>" if success else "<h1>Sign-in failed</h1><p>Return to Miki for details.</p>")
            ).encode("utf-8")
            self.send_response(200 if success else 400)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            threading.Thread(target=_close_login_server, args=(flow,), daemon=True).start()

        def log_message(self, _format: str, *_args: Any) -> None:
            return

    server = _bind_login_server(CallbackHandler)
    port = int(server.server_address[1])
    redirect_uri = f"http://localhost:{port}/auth/callback"
    query = urllib.parse.urlencode(
        {
            "response_type": "code",
            "client_id": _oauth_client_id(),
            "redirect_uri": redirect_uri,
            "scope": "openid profile email offline_access api.connectors.read api.connectors.invoke",
            "code_challenge": challenge,
            "code_challenge_method": "S256",
            "id_token_add_organizations": "true",
            "codex_cli_simplified_flow": "true",
            "state": state,
            "originator": os.environ.get("MIKI_CODEX_ORIGINATOR") or DEFAULT_ORIGINATOR,
        }
    )
    flow = _LoginFlow(
        login_id=uuid.uuid4().hex,
        auth_url=f"{_oauth_issuer()}/oauth/authorize?{query}",
        state=state,
        verifier=verifier,
        redirect_uri=redirect_uri,
        auth_path=codex_auth_file(path),
        server=server,
        expires_at=time.time() + LOGIN_TIMEOUT_SECONDS,
    )
    flow_box["flow"] = flow
    with _LOGIN_FLOWS_LOCK:
        _LOGIN_FLOWS[flow.login_id] = flow
    server_thread = threading.Thread(
        target=server.serve_forever,
        kwargs={"poll_interval": 0.2},
        daemon=True,
    )
    flow.server_thread = server_thread
    expiry_timer = threading.Timer(LOGIN_TIMEOUT_SECONDS, _expire_login_flow, args=(flow.login_id,))
    expiry_timer.daemon = True
    flow.expiry_timer = expiry_timer
    server_thread.start()
    expiry_timer.start()
    return _flow_result(flow)


def login_status(login_id: str) -> dict[str, Any]:
    _prune_login_flows()
    with _LOGIN_FLOWS_LOCK:
        flow = _LOGIN_FLOWS.get(str(login_id))
        if flow is None:
            return {
                "provider": "codex",
                "supported": True,
                "login_id": str(login_id),
                "status": "not_found",
                "authenticated": False,
                "error": "Unknown or expired login attempt.",
            }
        return _flow_result(flow)


def cancel_login(login_id: str, *, status: str = "cancelled") -> dict[str, Any]:
    _prune_login_flows()
    with _LOGIN_FLOWS_LOCK:
        flow = _LOGIN_FLOWS.get(str(login_id))
        if flow is None:
            return {
                "provider": "codex",
                "supported": True,
                "login_id": str(login_id),
                "status": "not_found",
                "authenticated": False,
            }
        if flow.status == "pending":
            flow.status = status
            flow.error = "Login timed out." if status == "expired" else None
            flow.finished_at = time.time()
            if flow.expiry_timer is not None:
                flow.expiry_timer.cancel()
    if flow.status in {"cancelled", "expired"}:
        _close_login_server(flow)
    return _flow_result(flow)


def encode_model_variant(model: str, effort: str | None) -> str:
    value = json.dumps(
        {"v": 1, "model": str(model), "effort": effort},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return MODEL_VARIANT_PREFIX + base64.urlsafe_b64encode(value).decode("ascii").rstrip("=")


def decode_model_variant(value: str) -> tuple[str, str | None]:
    if not isinstance(value, str) or not value.startswith(MODEL_VARIANT_PREFIX):
        return str(value or ""), None
    encoded = value[len(MODEL_VARIANT_PREFIX) :]
    try:
        decoded = json.loads(_b64url_decode(encoded).decode("utf-8"))
        model = decoded["model"]
        effort = decoded.get("effort")
    except (ValueError, KeyError, TypeError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("Invalid Codex model variant id") from exc
    if not isinstance(model, str) or not model or (effort is not None and not isinstance(effort, str)):
        raise ValueError("Invalid Codex model variant id")
    return model, effort


def _effort_value(value: Any) -> str | None:
    if isinstance(value, str):
        return value or None
    if isinstance(value, dict):
        for key in ("effort", "reasoning_effort", "reasoningEffort", "value", "id"):
            effort = value.get(key)
            if isinstance(effort, str) and effort:
                return effort
    return None


def _effort_label(effort: str) -> str:
    labels = {
        "none": "No Reasoning",
        "minimal": "Minimal",
        "low": "Low",
        "medium": "Medium",
        "high": "High",
        "xhigh": "Extra High",
        "max": "Max",
        "ultra": "Ultra",
    }
    return labels.get(effort, effort.replace("_", " ").title())


def _safe_request_error(error: BaseException, label: str) -> str:
    if isinstance(error, APIError) and error.status is not None:
        return f"{label} request failed with HTTP {error.status}."
    return f"{label} request failed."


def _expand_models(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, dict):
        raw_models = payload.get("models")
        if not isinstance(raw_models, list):
            raw_models = payload.get("data")
    else:
        raw_models = None
    if not isinstance(raw_models, list):
        return []

    def priority(raw: Any) -> tuple[int, int]:
        if not isinstance(raw, dict):
            return (1, 0)
        value = raw.get("priority")
        if isinstance(value, bool):
            return (1, 0)
        try:
            return (0, int(value))
        except (TypeError, ValueError):
            return (1, 0)

    # Codex treats a lower numeric priority as a stronger picker preference.
    # Python's stable sort preserves server order among equal/missing values.
    raw_models = sorted(raw_models, key=priority)
    expanded: list[dict[str, Any]] = []
    for raw in raw_models:
        if not isinstance(raw, dict):
            continue
        visibility = raw.get("visibility")
        show_in_picker = raw.get("show_in_picker", raw.get("showInPicker"))
        if isinstance(visibility, str) and visibility.lower() != "list":
            continue
        # This provider always uses ChatGPT authentication. Codex deliberately
        # applies ``supported_in_api`` only to API-key catalogs; subscription
        # models remain usable even when that flag is false.
        if show_in_picker is False:
            continue
        slug = raw.get("slug") or raw.get("model") or raw.get("id")
        if not isinstance(slug, str) or not slug:
            continue
        display_name = str(raw.get("display_name") or raw.get("displayName") or raw.get("name") or slug)
        default_effort = _effort_value(
            raw.get("default_reasoning_level")
            or raw.get("default_reasoning_effort")
            or raw.get("defaultReasoningEffort")
        )
        levels = (
            raw.get("supported_reasoning_levels")
            or raw.get("supported_reasoning_efforts")
            or raw.get("supportedReasoningEfforts")
            or []
        )
        if not isinstance(levels, list):
            levels = []
        efforts: list[tuple[str | None, str]] = []
        for level in levels:
            effort = _effort_value(level)
            if effort is None or any(existing == effort for existing, _description in efforts):
                continue
            description = str(level.get("description") or "") if isinstance(level, dict) else ""
            efforts.append((effort, description))
        if not efforts:
            efforts = [(default_effort, "")]
        elif default_effort and all(effort != default_effort for effort, _description in efforts):
            efforts.insert(0, (default_effort, ""))
        context_window = positive_int(raw.get("context_window") or raw.get("contextWindow") or raw.get("max_context_window"))
        raw_priority = raw.get("priority")
        modalities = raw.get("input_modalities") or raw.get("inputModalities")
        raw_multi_agent_version = raw.get(
            "multi_agent_version", raw.get("multiAgentVersion")
        )
        multi_agent_version = (
            str(raw_multi_agent_version).strip().lower()
            if raw_multi_agent_version is not None
            else ""
        )
        if multi_agent_version not in {"disabled", "v1", "v2"}:
            multi_agent_version = ""
        model_is_default = not expanded
        for effort, effort_description in efforts:
            suffix = f" · {_effort_label(effort)}" if effort else ""
            description = effort_description or raw.get("description") or ""
            if effort == "ultra":
                description = " ".join(part for part in (str(description).strip(), ULTRA_CAPABILITY_WARNING) if part)
            variant: dict[str, Any] = {
                "id": encode_model_variant(slug, effort),
                "object": "model",
                "created": 0,
                "owned_by": "openai-chatgpt",
                "provider": "codex",
                "model": slug,
                "reasoning_effort": effort,
                "name": f"{display_name}{suffix}",
                "display_name": f"{display_name}{suffix}",
                "description": description,
                "is_default": bool(model_is_default and effort == default_effort),
                "is_default_reasoning": effort == default_effort,
                "visibility": visibility,
                "show_in_picker": True,
                "use_responses_lite": bool(
                    raw.get("use_responses_lite", raw.get("useResponsesLite", False))
                ),
                "supports_reasoning_summaries": bool(
                    raw.get(
                        "supports_reasoning_summaries",
                        raw.get("supportsReasoningSummaries", True),
                    )
                ),
                "supports_parallel_tool_calls": bool(
                    raw.get(
                        "supports_parallel_tool_calls",
                        raw.get("supportsParallelToolCalls", True),
                    )
                ),
            }
            if context_window is not None:
                variant["context_window"] = context_window
            if multi_agent_version:
                variant["multi_agent_version"] = multi_agent_version
            if not isinstance(raw_priority, bool):
                try:
                    variant["priority"] = int(raw_priority)
                except (TypeError, ValueError):
                    pass
            if effort == "ultra":
                variant["capability_warning"] = ULTRA_CAPABILITY_WARNING
            if isinstance(modalities, list):
                variant["input_modalities"] = copy.deepcopy(modalities)
            expanded.append(variant)
    return expanded


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return str(content or "")
    parts: list[str] = []
    for item in content:
        if not isinstance(item, dict):
            continue
        if item.get("type") in {"text", "input_text", "output_text"} and item.get("text") is not None:
            parts.append(str(item["text"]))
    return "\n".join(parts)


def _message_content(content: Any, *, assistant: bool = False) -> list[dict[str, Any]]:
    text_type = "output_text" if assistant else "input_text"
    if isinstance(content, str):
        return [{"type": text_type, "text": content}]
    if not isinstance(content, list):
        return [{"type": text_type, "text": str(content or "")}]
    converted: list[dict[str, Any]] = []
    for item in content:
        if not isinstance(item, dict):
            continue
        item_type = item.get("type")
        if item_type in {"text", "input_text", "output_text"}:
            converted.append({"type": text_type, "text": str(item.get("text") or "")})
        elif not assistant and item_type in {"image_url", "input_image"}:
            image = item.get("image_url")
            if isinstance(image, dict):
                url = image.get("url") or ""
                detail = image.get("detail")
            else:
                url = image or ""
                detail = item.get("detail")
            converted_item: dict[str, Any] = {"type": "input_image", "image_url": str(url)}
            if detail in {"auto", "low", "high", "original"}:
                converted_item["detail"] = detail
            converted.append(converted_item)
    return converted or [{"type": text_type, "text": ""}]


def _responses_input(messages: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
    instruction_parts: list[str] = []
    items: list[dict[str, Any]] = []
    for message_index, message in enumerate(messages):
        if not isinstance(message, dict):
            continue
        role = str(message.get("role") or "")
        if role in {"system", "developer"}:
            text = _content_text(message.get("content"))
            if text:
                instruction_parts.append(text)
            continue
        if role == "user":
            items.append({"type": "message", "role": "user", "content": _message_content(message.get("content"))})
            continue
        if role == "assistant":
            provider_state = message.get("provider_state")
            state_items = provider_state.get("items") if isinstance(provider_state, dict) else None
            if isinstance(provider_state, dict) and provider_state.get("provider") != "codex":
                state_items = None
            if isinstance(state_items, list) and state_items:
                for state_item in state_items:
                    if not isinstance(state_item, dict):
                        continue
                    # Visible assistant messages and tool calls can be changed
                    # by Miki hooks. Rebuild those from the normalized message
                    # below; only replay opaque/otherwise-unrepresentable state
                    # such as encrypted reasoning items.
                    if state_item.get("type") in {"message", "function_call"}:
                        continue
                    replay_item = copy.deepcopy(state_item)
                    # Codex stores response item IDs for journaling, but its
                    # default stateless Responses path strips generated item
                    # IDs while retaining function ``call_id`` values.
                    replay_item.pop("id", None)
                    items.append(replay_item)
            content = message.get("content")
            if content not in (None, "", []):
                items.append({"type": "message", "role": "assistant", "content": _message_content(content, assistant=True)})
            for call_index, call in enumerate(message.get("tool_calls") or []):
                if not isinstance(call, dict):
                    continue
                function = call.get("function") if isinstance(call.get("function"), dict) else {}
                name = str(function.get("name") or "")
                arguments = str(function.get("arguments") or "{}")
                fallback_id = hashlib.sha256(
                    f"{message_index}:{call_index}:{name}:{arguments}".encode(
                        "utf-8", errors="ignore"
                    )
                ).hexdigest()[:16]
                items.append(
                    {
                        "type": "function_call",
                        "call_id": str(call.get("id") or f"call_miki_{fallback_id}"),
                        "name": name,
                        "arguments": arguments,
                    }
                )
            continue
        if role == "tool":
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": str(message.get("tool_call_id") or ""),
                    "output": _content_text(message.get("content")),
                }
            )
    return "\n\n".join(instruction_parts), items


def _responses_tools(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
    if not tools:
        return None
    converted: list[dict[str, Any]] = []
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        function = tool.get("function") if isinstance(tool.get("function"), dict) else tool
        if tool.get("type", "function") != "function" or not function.get("name"):
            continue
        converted.append(
            {
                "type": "function",
                "name": str(function["name"]),
                "description": str(function.get("description") or ""),
                "parameters": copy.deepcopy(function.get("parameters") or {"type": "object", "properties": {}}),
                "strict": bool(function.get("strict", False)),
            }
        )
    return converted or None


def _responses_tool_choice(value: str | dict[str, Any] | None) -> Any:
    if value is None:
        return "auto"
    if isinstance(value, dict) and value.get("type") == "function" and isinstance(value.get("function"), dict):
        return {"type": "function", "name": str(value["function"].get("name") or "")}
    return copy.deepcopy(value)


def _strip_image_details(items: list[dict[str, Any]]) -> None:
    for item in items:
        if item.get("type") != "message":
            continue
        content = item.get("content")
        if not isinstance(content, list):
            continue
        for content_item in content:
            if isinstance(content_item, dict) and content_item.get("type") == "input_image":
                content_item.pop("detail", None)


def _multi_agent_mode_item(effort: str | None, *, proactive_available: bool) -> dict[str, Any]:
    body = (
        PROACTIVE_MULTI_AGENT_MODE_TEXT
        if effort == "ultra" and proactive_available
        else EXPLICIT_MULTI_AGENT_MODE_TEXT
    )
    return {
        "type": "message",
        "role": "developer",
        "content": [
            {
                "type": "input_text",
                "text": f"<multi_agent_mode>{body}</multi_agent_mode>",
            }
        ],
    }


def _chat_chunk(delta: dict[str, Any], *, usage_value: Any = None, provider_state: Any = None) -> dict[str, Any]:
    chunk: dict[str, Any] = {"choices": [{"index": 0, "delta": delta}]}
    if usage_value is not None:
        chunk["usage"] = usage_value
    if provider_state is not None:
        chunk["provider_state"] = provider_state
    return chunk


def _reasoning_delta_segment_key(
    event: dict[str, Any],
    event_type: str,
) -> tuple[Any, ...] | None:
    """Identify one semantic reasoning text segment on the Responses wire.

    Codex reasoning summaries can contain multiple ``summary_text`` parts.
    Deltas inside one part are ordinary token fragments and must remain
    byte-for-byte adjacent, while the first delta of the next part is a new
    human-readable line.  Older servers omit all indexing fields, so returning
    ``None`` preserves their historical raw-delta concatenation.
    """

    index_name = (
        "summary_index"
        if event_type == "response.reasoning_summary_text.delta"
        else "content_index"
    )
    identity = (
        event.get("item_id"),
        event.get("output_index"),
        event.get(index_name),
    )
    if all(value is None for value in identity):
        return None
    return (event_type, *identity)


def _sse_events(response: Any) -> Iterable[dict[str, Any]]:
    event_name = ""
    data_lines: list[str] = []

    def decode() -> dict[str, Any] | None:
        if not data_lines:
            return None
        raw = "\n".join(data_lines)
        if raw == "[DONE]":
            return {"type": "[DONE]"}
        try:
            value = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Invalid streaming JSON from POST /responses: {truncate_text(raw, 1_000)}") from exc
        if isinstance(value, dict) and event_name and "type" not in value:
            value["type"] = event_name
        return value if isinstance(value, dict) else None

    for raw_line in response:
        line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
        if not line:
            event = decode()
            if event is not None:
                yield event
            event_name = ""
            data_lines = []
            continue
        if line.startswith(":"):
            continue
        if line.startswith("event:"):
            event_name = line[6:].strip()
        elif line.startswith("data:"):
            data_lines.append(line[5:].lstrip())
    event = decode()
    if event is not None:
        yield event


class _ResponseStreamCancelled(Exception):
    pass


class _ResponseStreamControl:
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
                response.close()
            except Exception:
                pass


def _codex_checkpoint_fingerprint(items: Any) -> str | None:
    if not isinstance(items, list):
        return None
    checkpoint_items: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict) or item.get("type") not in {
            "compaction",
            "compaction_summary",
            "context_compaction",
        }:
            continue
        normalized = copy.deepcopy(item)
        normalized.pop("id", None)
        checkpoint_items.append(normalized)
    if not checkpoint_items:
        return None
    encoded = json.dumps(
        checkpoint_items,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class _CodexCheckpointRejected(APIError):
    """Codex rejected an encrypted checkpoint before producing output."""

    def __init__(self, error: APIError, checkpoint_fingerprint: str | None):
        self.checkpoint_fingerprint = checkpoint_fingerprint
        super().__init__(
            error.method,
            error.path,
            error.detail,
            status=error.status,
        )


def _is_codex_checkpoint_error(error: APIError) -> bool:
    if error.status not in {400, 409, 422}:
        return False
    detail = " ".join(
        str(value).lower() for value in error.error_fields.values() if value
    )
    return any(
        marker in detail
        for marker in (
            "compaction",
            "checkpoint",
            "encrypted_content",
            "encrypted content",
            "ciphertext",
        )
    )


class CodexCompactionAdapter:
    """Codex-only native compaction and encrypted-checkpoint replay."""

    def __init__(self, client: CodexClient):
        self.client = client
        self._rejected_checkpoints: set[str] = set()

    def is_available(self) -> bool:
        return self.client._remote_compaction_v2_available

    def _provenance(self) -> dict[str, Any]:
        auth = _read_auth_file(self.client.auth_file)
        _access_token, account_id, _fedramp = _credentials(auth)
        account_fingerprint = hashlib.sha256(account_id.encode("utf-8")).hexdigest()[:16]
        return {
            "format_version": 1,
            "endpoint": self.client.base_url.rstrip("/"),
            "account_fingerprint": account_fingerprint,
        }

    def accepts_checkpoint(self, checkpoint: dict[str, Any]) -> bool:
        if (
            not self.is_available()
            or not isinstance(checkpoint, dict)
            or checkpoint.get("provider") != "codex"
        ):
            return False
        items = checkpoint.get("items")
        has_checkpoint = (
            isinstance(items, list)
            and len(items) == 1
            and isinstance(items[0], dict)
            and items[0].get("type")
            in {"compaction", "compaction_summary", "context_compaction"}
            and isinstance(items[0].get("encrypted_content"), str)
            and bool(items[0]["encrypted_content"])
        )
        if not has_checkpoint:
            return False
        fingerprint = _codex_checkpoint_fingerprint(items)
        if fingerprint is None or fingerprint in self._rejected_checkpoints:
            return False
        try:
            return checkpoint.get("compaction_provenance") == self._provenance()
        except Exception:
            return False

    def replay_message(self, checkpoint: dict[str, Any]) -> dict[str, Any]:
        return {
            "role": "assistant",
            "content": "",
            "provider_state": copy.deepcopy(checkpoint),
        }

    def is_checkpoint_rejection(self, error: BaseException) -> bool:
        if not isinstance(error, _CodexCheckpointRejected):
            return False
        if error.checkpoint_fingerprint:
            self._rejected_checkpoints.add(error.checkpoint_fingerprint)
        return True

    async def compact(
        self,
        request: ProviderCompactionRequest,
    ) -> ProviderCompactionResult | None:
        """Append Codex's sole control item to the ordinary cached request."""

        if not self.is_available():
            return None
        payload = self.client._response_payload(
            request.messages,
            request.tools,
            request.model,
            tool_choice=None,
        )
        input_items = payload.get("input")
        if not isinstance(input_items, list) or not input_items:
            return None
        input_items.append({"type": "compaction_trigger"})

        control = _ResponseStreamControl()
        final_state: dict[str, Any] | None = None
        usage: dict[str, Any] | None = None
        started = time.monotonic()
        try:
            async for chunk in self.client._iterate_in_thread(
                lambda: self.client._stream_responses_sync(
                    payload,
                    control,
                    max_retries=2,
                )
            ):
                state = chunk.get("provider_state")
                if isinstance(state, dict):
                    final_state = state
                value = chunk.get("usage")
                if isinstance(value, dict):
                    usage = value
        except APIError as exc:
            if self.is_checkpoint_rejection(exc):
                raise
            if exc.status in {400, 404, 405, 422}:
                self.client._remote_compaction_v2_available = False
            raise
        finally:
            control.cancel()

        output_items = (final_state or {}).get("items")
        compaction_items = [
            item
            for item in output_items or []
            if isinstance(item, dict)
            and item.get("type") in {"compaction", "compaction_summary"}
        ]
        if (
            len(compaction_items) != 1
            or not isinstance(compaction_items[0].get("encrypted_content"), str)
            or not compaction_items[0]["encrypted_content"]
        ):
            self.client._remote_compaction_v2_available = False
            raise RuntimeError(
                "Codex remote compaction expected exactly one encrypted compaction item"
            )
        compacted_items = [copy.deepcopy(compaction_items[0])]

        checkpoint: dict[str, Any] = {
            "provider": "codex",
            "items": compacted_items,
            "compaction_provenance": self._provenance(),
        }
        response_id = (final_state or {}).get("response_id")
        if response_id:
            checkpoint["response_id"] = response_id
        return ProviderCompactionResult(
            checkpoint=checkpoint,
            method="responses_remote_v2",
            usage=copy.deepcopy(usage) if usage else None,
            latency_ms=max(0, int((time.monotonic() - started) * 1_000)),
        )


class CodexClient(OpenAIClient):
    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        extra_body: dict[str, Any] | None = None,
        timeout: int = 600,
        retries: int = DEFAULT_OPENAI_RETRIES,
        retry_delay: float = 0.05,
        auth_file: str | os.PathLike[str] | None = None,
        usage_base_url: str | None = None,
    ):
        del api_key
        resolved_base_url = base_url or os.environ.get("MIKI_CODEX_BASE_URL") or DEFAULT_CODEX_BASE_URL
        resolved_model = model if model is not None else os.environ.get("MIKI_CODEX_MODEL", DEFAULT_CODEX_MODEL)
        super().__init__(
            base_url=resolved_base_url,
            api_key="",
            model=resolved_model,
            extra_body=extra_body,
            timeout=timeout,
            retries=retries,
            retry_delay=retry_delay,
        )
        # OpenAIClient treats an empty model as permission to consult generic
        # OPENAI_MODEL defaults. Codex variants are account-scoped and must not
        # inherit that provider-specific environment variable.
        self.model = resolved_model
        self.auth_file = codex_auth_file(auth_file)
        self._models_cache: list[dict[str, Any]] | None = None
        self.session_id: str | None = None
        self.thread_id: str | None = None
        native_compaction = os.environ.get("MIKI_CODEX_NATIVE_COMPACTION", "1").strip().lower()
        self._remote_compaction_v2_available = native_compaction not in {
            "0",
            "false",
            "no",
            "off",
        }
        self.usage_base_url = (
            usage_base_url
            or os.environ.get("MIKI_CODEX_USAGE_BASE_URL")
            or self._default_usage_base_url()
        ).rstrip("/")

    def _default_usage_base_url(self) -> str:
        suffix = "/codex"
        if self.base_url.endswith(suffix):
            return self.base_url[: -len(suffix)]
        return DEFAULT_CHATGPT_BACKEND_URL

    def configure_session(self, session_path: str) -> None:
        normalized = str(Path(session_path).expanduser().resolve())
        self.session_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"miki:session:{normalized}"))
        self.thread_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"miki:thread:{normalized}"))

    def _headers(self, *, stream: bool = False, force_refresh: bool = False) -> dict[str, str]:
        auth = refresh_tokens(self.auth_file, force=True) if force_refresh else _load_valid_auth(self.auth_file)
        access_token, account_id, fedramp = _credentials(auth)
        headers = {
            "Authorization": f"Bearer {access_token}",
            "Content-Type": "application/json",
            "User-Agent": "miki/0.1",
            "originator": os.environ.get("MIKI_CODEX_ORIGINATOR") or DEFAULT_ORIGINATOR,
            "version": _model_client_version(),
        }
        if stream:
            headers["Accept"] = "text/event-stream"
        if account_id:
            headers["ChatGPT-Account-ID"] = account_id
        if fedramp:
            headers["X-OpenAI-Fedramp"] = "true"
        return headers

    def _response_headers(self, *, use_responses_lite: bool = False) -> dict[str, str]:
        headers = self._headers(stream=True)
        if self.session_id:
            headers["session-id"] = self.session_id
        if self.thread_id:
            headers["thread-id"] = self.thread_id
        headers["x-client-request-id"] = self.thread_id or str(uuid.uuid4())
        beta_features = {
            value.strip()
            for value in os.environ.get("MIKI_CODEX_BETA_FEATURES", "").split(",")
            if value.strip()
        }
        if self._remote_compaction_v2_available:
            beta_features.add("remote_compaction_v2")
        if beta_features:
            headers["x-codex-beta-features"] = ",".join(sorted(beta_features))
        if use_responses_lite:
            headers["x-openai-internal-codex-responses-lite"] = "true"
        return headers

    def _authenticated_json(self, method: str, url: str) -> Any:
        refreshed = False
        attempt = 0
        while True:
            try:
                return _request_json_url(method, url, headers=self._headers(), timeout=self.timeout)
            except APIError as exc:
                if exc.status == 401 and not refreshed:
                    refresh_tokens(self.auth_file, force=True)
                    refreshed = True
                    continue
                if attempt >= self.retries or not is_retryable_request_error(exc):
                    raise
            except Exception:
                if attempt >= self.retries:
                    raise
            self._retry_delay(attempt)
            attempt += 1

    def list_models(self) -> list[dict[str, Any]]:
        if self._models_cache is not None:
            return copy.deepcopy(self._models_cache)
        query = urllib.parse.urlencode({"client_version": _model_client_version()})
        payload = self._authenticated_json("GET", f"{self.base_url}/models?{query}")
        self._models_cache = _expand_models(payload)
        return copy.deepcopy(self._models_cache)

    def _selected_variant(self, value: str | None) -> tuple[str, str | None]:
        selected = value if value is not None else self.model
        if selected:
            actual_model, effort = decode_model_variant(selected)
            if selected.startswith(MODEL_VARIANT_PREFIX):
                return actual_model, effort
            # Raw slugs remain supported for CLI/config compatibility. Resolve
            # them to the account-advertised default effort so per-model wire
            # capabilities (notably Responses Lite) are still honored.
            candidates = [item for item in self.list_models() if item.get("model") == actual_model]
            if candidates:
                default = next(
                    (item for item in candidates if item.get("is_default_reasoning")),
                    next((item for item in candidates if item.get("is_default")), candidates[0]),
                )
                return actual_model, _effort_value(default.get("reasoning_effort"))
            return actual_model, effort
        models = self.list_models()
        if not models:
            raise RuntimeError("Codex did not advertise any available models for this account.")
        default = next((item for item in models if item.get("is_default")), models[0])
        return str(default["model"]), _effort_value(default.get("reasoning_effort"))

    def context_window_for_model(self, model: str | None = None) -> int | None:
        try:
            actual_model, effort = self._selected_variant(model)
            variants = self.list_models()
        except Exception:
            return None
        selected = next(
            (
                item
                for item in variants
                if item.get("model") == actual_model and item.get("reasoning_effort") == effort
            ),
            None,
        )
        return positive_int((selected or {}).get("context_window"))

    def _variant_metadata(self, model: str, effort: str | None) -> dict[str, Any]:
        variants = self.list_models()
        return next(
            (
                item
                for item in variants
                if item.get("model") == model and item.get("reasoning_effort") == effort
            ),
            {},
        )

    def token_count(self, text: str, model: str | None = None) -> int | None:
        del text, model
        return None

    def _response_payload(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        model: str | None,
        tool_choice: str | dict[str, Any] | None,
        max_output_tokens: int | None = None,
    ) -> dict[str, Any]:
        # The ChatGPT Codex wire is not the public Responses schema and the
        # current upstream Codex client does not send max_output_tokens here.
        # Accept the neutral adapter argument without changing this payload.
        del max_output_tokens
        actual_model, effort = self._selected_variant(model)
        instructions, input_items = _responses_input(messages)
        response_tools = _responses_tools(tools)
        metadata = self._variant_metadata(actual_model, effort)
        use_responses_lite = bool(metadata.get("use_responses_lite"))
        proactive_available = any(
            str(tool.get("name") or "").replace("__", ".").rsplit(".", 1)[-1] == "spawn_agent"
            for tool in response_tools or []
        )
        if metadata.get("multi_agent_version") == "v2":
            # Contextual multi-agent mode is a v2 model contract. V1,
            # disabled, missing, and unknown selectors receive no injection.
            mode_index = next(
                (
                    index
                    for index in range(len(input_items) - 1, -1, -1)
                    if input_items[index].get("type") == "message"
                    and input_items[index].get("role") == "user"
                ),
                len(input_items),
            )
            input_items.insert(
                mode_index,
                _multi_agent_mode_item(
                    effort, proactive_available=proactive_available
                ),
            )
        if use_responses_lite:
            _strip_image_details(input_items)
            prefix: list[dict[str, Any]] = [
                {
                    "type": "additional_tools",
                    "role": "developer",
                    "tools": response_tools or [],
                }
            ]
            if instructions:
                prefix.append(
                    {
                        "type": "message",
                        "role": "developer",
                        "content": [{"type": "input_text", "text": instructions}],
                    }
                )
            input_items = [*prefix, *input_items]
        payload: dict[str, Any] = {
            "model": actual_model,
            "input": input_items,
            "tool_choice": _responses_tool_choice(tool_choice),
            "parallel_tool_calls": bool(
                metadata.get("supports_parallel_tool_calls", True)
                and not use_responses_lite
            ),
            "store": False,
            "stream": True,
            "include": [],
        }
        if not use_responses_lite:
            payload["instructions"] = instructions
        if response_tools is not None and not use_responses_lite:
            payload["tools"] = response_tools
        if effort is not None and metadata.get("supports_reasoning_summaries", True):
            reasoning: dict[str, Any] = {"effort": "max" if effort == "ultra" else effort}
            reasoning["summary"] = "auto"
            if use_responses_lite:
                reasoning["context"] = "all_turns"
            payload["reasoning"] = reasoning
            payload["include"] = ["reasoning.encrypted_content"]
        if self.thread_id:
            payload["prompt_cache_key"] = self.thread_id
        reserved = {
            "model",
            "instructions",
            "input",
            "tools",
            "tool_choice",
            "parallel_tool_calls",
            "store",
            "stream",
            "include",
            "reasoning",
            "prompt_cache_key",
        }
        for key, value in self.extra_body.items():
            if key not in reserved:
                payload[key] = copy.deepcopy(value)
        return payload

    async def complete_text(
        self,
        messages: list[dict[str, Any]],
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        *,
        max_output_tokens: int | None = None,
        max_retries: int | None = None,
    ) -> str:
        text_parts: list[str] = []
        reasoning_parts: list[str] = []
        final_state: dict[str, Any] | None = None
        async for chunk in self.stream_chat(
            messages,
            tools=tools,
            model=model,
            tool_choice=tool_choice,
            max_output_tokens=max_output_tokens,
            max_retries=max_retries,
        ):
            delta = ((chunk.get("choices") or [{}])[0].get("delta") or {})
            if delta.get("content"):
                text_parts.append(str(delta["content"]))
            if delta.get("reasoning_content"):
                reasoning_parts.append(str(delta["reasoning_content"]))
            if isinstance(chunk.get("provider_state"), dict):
                final_state = chunk["provider_state"]
        if text_parts:
            return "".join(text_parts)
        if reasoning_parts:
            return "".join(reasoning_parts)
        for item in (final_state or {}).get("items") or []:
            if not isinstance(item, dict) or item.get("type") != "message":
                continue
            output = _content_text(item.get("content"))
            if output:
                return output
        return ""

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        *,
        max_output_tokens: int | None = None,
        max_retries: int | None = None,
    ):
        payload = self._response_payload(
            messages,
            tools,
            model,
            tool_choice,
            max_output_tokens=max_output_tokens,
        )
        control = _ResponseStreamControl()
        try:
            async for chunk in self._iterate_in_thread(
                lambda: self._stream_responses_sync(
                    payload,
                    control,
                    max_retries=max_retries,
                )
            ):
                yield chunk
        finally:
            control.cancel()

    async def stream_chat_stateless(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        *,
        max_output_tokens: int | None = None,
        max_retries: int | None = None,
    ):
        async for chunk in self.stream_chat(
            messages,
            tools=tools,
            model=model,
            tool_choice=tool_choice,
            max_output_tokens=max_output_tokens,
            max_retries=max_retries,
        ):
            yield chunk

    def _stream_responses_sync(
        self,
        payload: dict[str, Any],
        control: _ResponseStreamControl | None = None,
        max_retries: int | None = None,
    ) -> Iterable[dict[str, Any]]:
        refreshed = False
        attempt = 0
        retry_limit = self.retries if max_retries is None else min(self.retries, max_retries)
        while True:
            if control is not None and control.cancelled:
                return
            yielded = False
            try:
                for chunk in self._stream_responses_once(payload, control):
                    if control is not None and control.cancelled:
                        return
                    yielded = True
                    yield chunk
                return
            except _ResponseStreamCancelled:
                return
            except APIError as exc:
                if control is not None and control.cancelled:
                    return
                input_items = payload.get("input")
                has_compaction_state = bool(
                    isinstance(input_items, list)
                    and any(
                        isinstance(item, dict)
                        and item.get("type")
                        in {"compaction", "compaction_summary", "context_compaction"}
                        for item in input_items
                    )
                )
                if (
                    not yielded
                    and has_compaction_state
                    and _is_codex_checkpoint_error(exc)
                ):
                    # The artifact may have expired or come from an older
                    # server/account. Let Agent retry once from the portable
                    # text summary instead of stranding the session.
                    raise _CodexCheckpointRejected(
                        exc,
                        _codex_checkpoint_fingerprint(input_items),
                    ) from exc
                if not yielded and exc.status == 401 and not refreshed:
                    refresh_tokens(self.auth_file, force=True)
                    refreshed = True
                    continue
                if (
                    yielded
                    or attempt >= retry_limit
                    or not is_retryable_request_error(exc)
                ):
                    raise
            except Exception:
                if control is not None and control.cancelled:
                    return
                if yielded or attempt >= retry_limit:
                    raise
            self._retry_delay(attempt)
            attempt += 1

    def _stream_responses_once(
        self,
        payload: dict[str, Any],
        control: _ResponseStreamControl | None = None,
    ) -> Iterable[dict[str, Any]]:
        input_items = payload.get("input")
        use_responses_lite = bool(
            isinstance(input_items, list)
            and input_items
            and isinstance(input_items[0], dict)
            and input_items[0].get("type") == "additional_tools"
        )
        request = urllib.request.Request(
            f"{self.base_url}/responses",
            data=json_dumps(payload).encode("utf-8"),
            headers=self._response_headers(use_responses_lite=use_responses_lite),
            method="POST",
        )
        try:
            response = urllib.request.urlopen(request, timeout=self.timeout)
        except urllib.error.HTTPError as error:
            try:
                detail = error.read().decode("utf-8", errors="replace")
            finally:
                error.close()
            raise APIError("POST", "/responses", detail, status=error.code) from error
        except urllib.error.URLError as error:
            raise APIError("POST", "/responses", str(error.reason)) from error

        if control is not None and not control.attach(response):
            raise _ResponseStreamCancelled()

        output_items: list[dict[str, Any]] = []
        output_keys: set[str] = set()
        calls: dict[str, dict[str, Any]] = {}
        next_call_index = 0
        response_id: str | None = None
        completed_usage: Any = None
        saw_completed = False
        last_reasoning_segment: tuple[Any, ...] | None = None
        reasoning_tail = ""

        def item_key(item: dict[str, Any]) -> str:
            if item.get("id"):
                return f"id:{item['id']}"
            return "json:" + json.dumps(item, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)

        def keep_item(item: Any) -> None:
            if not isinstance(item, dict):
                return
            key = item_key(item)
            if key not in output_keys:
                output_keys.add(key)
                output_items.append(copy.deepcopy(item))

        def find_call(event: dict[str, Any], item: dict[str, Any] | None = None) -> tuple[str, dict[str, Any]]:
            nonlocal next_call_index
            item = item or {}
            key = str(
                event.get("item_id")
                or event.get("call_id")
                or item.get("id")
                or item.get("call_id")
                or f"call-index:{next_call_index}"
            )
            call = calls.get(key)
            if call is None:
                call = {
                    "index": next_call_index,
                    "id": str(item.get("call_id") or event.get("call_id") or item.get("id") or f"call_{next_call_index}"),
                    "name": "",
                    "arguments": "",
                }
                calls[key] = call
                next_call_index += 1
            actual_call_id = item.get("call_id") or event.get("call_id")
            if actual_call_id:
                call["id"] = str(actual_call_id)
            return key, call

        try:
            with response:
                for event in _sse_events(response):
                    if control is not None and control.cancelled:
                        raise _ResponseStreamCancelled()
                    event_type = str(event.get("type") or "")
                    if event_type == "[DONE]":
                        break
                    if event_type == "response.created":
                        created = event.get("response")
                        if isinstance(created, dict) and created.get("id"):
                            response_id = str(created["id"])
                        continue
                    if event_type == "response.output_text.delta":
                        delta = event.get("delta")
                        if delta:
                            yield _chat_chunk({"content": str(delta)})
                        continue
                    if event_type in {"response.reasoning_summary_text.delta", "response.reasoning_text.delta"}:
                        delta = event.get("delta")
                        if delta:
                            reasoning_text = str(delta)
                            segment = _reasoning_delta_segment_key(event, event_type)
                            if segment is not None:
                                if (
                                    last_reasoning_segment is not None
                                    and segment != last_reasoning_segment
                                    and reasoning_tail not in {"\n", "\r"}
                                    and not reasoning_text.startswith(("\n", "\r"))
                                ):
                                    reasoning_text = "\n" + reasoning_text
                                last_reasoning_segment = segment
                            reasoning_tail = reasoning_text[-1:]
                            yield _chat_chunk({"reasoning_content": reasoning_text})
                        continue
                    if event_type == "response.output_item.added":
                        item = event.get("item")
                        if isinstance(item, dict) and item.get("type") == "function_call":
                            _key, call = find_call(event, item)
                            name = str(item.get("name") or "")
                            arguments = str(item.get("arguments") or "")
                            call["name"] = name
                            call["arguments"] = arguments
                            yield _chat_chunk(
                                {
                                    "tool_calls": [
                                        {
                                            "index": call["index"],
                                            "id": call["id"],
                                            "type": "function",
                                            "function": {"name": name, "arguments": arguments},
                                        }
                                    ]
                                }
                            )
                        continue
                    if event_type in {"response.function_call_arguments.delta", "response.custom_tool_call_input.delta"}:
                        _key, call = find_call(event)
                        delta = str(event.get("delta") or "")
                        if delta:
                            call["arguments"] += delta
                            yield _chat_chunk(
                                {
                                    "tool_calls": [
                                        {
                                            "index": call["index"],
                                            "id": call["id"],
                                            "type": "function",
                                            "function": {"arguments": delta},
                                        }
                                    ]
                                }
                            )
                        continue
                    if event_type == "response.output_item.done":
                        item = event.get("item")
                        keep_item(item)
                        if isinstance(item, dict) and item.get("type") == "function_call":
                            _key, call = find_call(event, item)
                            full_name = str(item.get("name") or "")
                            full_arguments = str(item.get("arguments") or "")
                            name_delta = full_name if not call["name"] else ""
                            arguments_delta = ""
                            if full_arguments.startswith(call["arguments"]):
                                arguments_delta = full_arguments[len(call["arguments"]) :]
                            elif not call["arguments"]:
                                arguments_delta = full_arguments
                            if name_delta or arguments_delta or not call["name"]:
                                call["name"] = full_name or call["name"]
                                call["arguments"] += arguments_delta
                                yield _chat_chunk(
                                    {
                                        "tool_calls": [
                                            {
                                                "index": call["index"],
                                                "id": call["id"],
                                                "type": "function",
                                                "function": {"name": name_delta, "arguments": arguments_delta},
                                            }
                                        ]
                                    }
                                )
                        continue
                    if event_type == "response.completed":
                        saw_completed = True
                        completed = event.get("response")
                        if isinstance(completed, dict):
                            response_id = str(completed.get("id") or response_id or "") or None
                            completed_usage = completed.get("usage")
                            for item in completed.get("output") or []:
                                keep_item(item)
                        continue
                    if event_type in {"response.failed", "response.incomplete", "response.error", "error"}:
                        detail_value = event.get("response") or event.get("error") or event
                        raise APIError("POST", "/responses", json_dumps(detail_value))
                    if event_type in {"response.rate_limits", "codex.rate_limits"}:
                        yield {"choices": [{"index": 0, "delta": {}}], "rate_limits": event.get("rate_limits") or event}
        finally:
            if control is not None:
                control.detach(response)
            try:
                response.close()
            except Exception:
                pass

        if not saw_completed:
            raise APIError("POST", "/responses", "stream ended before response.completed")

        state: dict[str, Any] = {"provider": "codex", "items": output_items}
        if response_id:
            state["response_id"] = response_id
        if isinstance(completed_usage, dict):
            state["usage"] = copy.deepcopy(completed_usage)
        yield _chat_chunk({}, usage_value=completed_usage, provider_state=state)

    def usage(self) -> dict[str, Any]:
        with ThreadPoolExecutor(max_workers=2, thread_name_prefix="miki-codex-usage") as executor:
            rate_limits_future = executor.submit(
                self._authenticated_json,
                "GET",
                f"{self.usage_base_url}/wham/usage",
            )
            token_usage_future = executor.submit(
                self._authenticated_json,
                "GET",
                f"{self.usage_base_url}/wham/profiles/me",
            )
            rate_limits = rate_limits_future.result()
            token_usage_error: str | None = None
            try:
                token_usage = token_usage_future.result()
            except Exception as exc:
                token_usage = None
                token_usage_error = _safe_request_error(exc, "Token usage")
        result = {
            "provider": "codex",
            "supported": True,
            "rate_limits": rate_limits,
            "token_usage": token_usage,
        }
        if token_usage_error:
            result["token_usage_error"] = token_usage_error
        return result


def usage() -> dict[str, Any]:
    timeout_value = os.environ.get("MIKI_CODEX_USAGE_TIMEOUT", "").strip()
    try:
        timeout = max(1, int(timeout_value)) if timeout_value else 15
    except ValueError:
        timeout = 15
    return CodexClient(timeout=timeout, retries=0).usage()


__all__ = [
    "CodexClient",
    "CodexCompactionAdapter",
    "DEFAULT_CODEX_BASE_URL",
    "account_status",
    "cancel_login",
    "codex_auth_file",
    "decode_model_variant",
    "encode_model_variant",
    "login_status",
    "logout",
    "refresh_tokens",
    "start_login",
    "usage",
]
