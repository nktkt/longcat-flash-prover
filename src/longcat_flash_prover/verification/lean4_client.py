"""Lean4 verification client (V_syn).

Communicates with a Lean4 compilation server (Kimina-Lean-Server style) over
HTTP/JSON to check syntax, run code, and report compilation diagnostics.
"""

from __future__ import annotations

import enum
import http.client
import json
import logging
import socket
import time
import urllib.parse
from dataclasses import dataclass, field

from longcat_flash_prover.config import VerificationConfig

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

class SyntaxStatus(enum.Enum):
    """Result of a Lean4 syntax/compilation check."""

    PASS = "PASS"
    SORRY = "SORRY"
    FAIL = "FAIL"


@dataclass(frozen=True)
class ErrorLocation:
    """Source location attached to a Lean4 diagnostic."""

    line: int
    column: int
    end_line: int | None = None
    end_column: int | None = None


@dataclass(frozen=True)
class SyntaxResult:
    """Outcome of :pymeth:`Lean4Client.check_syntax`."""

    status: SyntaxStatus
    errors: list[str] = field(default_factory=list)
    locations: list[ErrorLocation] = field(default_factory=list)


@dataclass(frozen=True)
class RunResult:
    """Outcome of :pymeth:`Lean4Client.run_code`."""

    success: bool
    stdout: str = ""
    stderr: str = ""
    return_code: int | None = None
    timed_out: bool = False


# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------

class _HTTPError(Exception):
    """Wrapper for HTTP-level errors from the Lean server."""

    def __init__(self, status: int, body: str) -> None:
        self.status = status
        self.body = body
        super().__init__(f"HTTP {status}: {body}")


def _post_json(
    url: str,
    payload: dict,
    timeout: int,
) -> dict:
    """Send a JSON POST request and return the decoded response body.

    Uses only the stdlib ``http.client`` so that the package carries no
    heavy HTTP dependency.
    """
    parsed = urllib.parse.urlparse(url)
    host = parsed.hostname or "localhost"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    path = parsed.path or "/"

    body = json.dumps(payload).encode()
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
    }

    if parsed.scheme == "https":
        conn = http.client.HTTPSConnection(host, port, timeout=timeout)
    else:
        conn = http.client.HTTPConnection(host, port, timeout=timeout)

    try:
        conn.request("POST", path, body=body, headers=headers)
        resp = conn.getresponse()
        resp_body = resp.read().decode()
        if resp.status >= 400:
            raise _HTTPError(resp.status, resp_body)
        return json.loads(resp_body)
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------

class Lean4Client:
    """Client for a Kimina-Lean-Server style Lean4 compilation service.

    Parameters
    ----------
    config:
        A :class:`VerificationConfig` that supplies ``lean4_server_url``,
        ``timeout_seconds``, and ``max_retries``.
    """

    def __init__(self, config: VerificationConfig | None = None) -> None:
        config = config or VerificationConfig()
        self._url = config.lean4_server_url.rstrip("/")
        self._timeout = config.timeout_seconds
        self._max_retries = config.max_retries

    # -- public API --------------------------------------------------------

    def check_syntax(self, code: str) -> SyntaxResult:
        """Compile *code* on the Lean4 server and classify the result.

        Returns a :class:`SyntaxResult` whose ``status`` is one of:

        * ``PASS``  - compiles cleanly with no sorries or errors.
        * ``SORRY`` - compiles but contains ``sorry`` placeholders.
        * ``FAIL``  - does not compile (one or more errors).
        """
        payload = {"code": code, "mode": "check"}
        data = self._request("/check", payload)

        diagnostics: list[dict] = data.get("diagnostics", [])
        errors: list[str] = []
        locations: list[ErrorLocation] = []
        has_sorry = False

        for diag in diagnostics:
            severity: str = diag.get("severity", "")
            message: str = diag.get("message", "")

            if severity == "error":
                errors.append(message)
                locations.append(_parse_location(diag))
            elif "sorry" in message.lower() or (severity == "warning" and "sorry" in message.lower()):
                has_sorry = True

        # Also detect sorry in source directly (models sometimes use plain
        # ``sorry`` which generates a warning, not an error).
        if not has_sorry and "sorry" in code:
            has_sorry = True

        if errors:
            return SyntaxResult(
                status=SyntaxStatus.FAIL,
                errors=errors,
                locations=locations,
            )
        if has_sorry:
            return SyntaxResult(status=SyntaxStatus.SORRY)

        return SyntaxResult(status=SyntaxStatus.PASS)

    def run_code(self, code: str, timeout: int | None = None) -> RunResult:
        """Execute *code* on the Lean4 server and return captured output.

        Parameters
        ----------
        code:
            Lean4 source code to run.
        timeout:
            Per-request timeout in seconds.  Falls back to the global
            ``timeout_seconds`` from the config.
        """
        effective_timeout = timeout or self._timeout
        payload = {"code": code, "mode": "run", "timeout": effective_timeout}

        try:
            data = self._request("/run", payload, timeout_override=effective_timeout)
        except TimeoutError:
            return RunResult(success=False, timed_out=True)

        return RunResult(
            success=data.get("success", False),
            stdout=data.get("stdout", ""),
            stderr=data.get("stderr", ""),
            return_code=data.get("return_code"),
            timed_out=False,
        )

    # -- internals ---------------------------------------------------------

    def _request(
        self,
        endpoint: str,
        payload: dict,
        timeout_override: int | None = None,
    ) -> dict:
        """POST to *endpoint* with retries and exponential back-off."""
        url = f"{self._url}{endpoint}"
        timeout = timeout_override or self._timeout
        last_exc: Exception | None = None

        for attempt in range(1, self._max_retries + 1):
            try:
                return _post_json(url, payload, timeout=timeout)
            except (
                _HTTPError,
                socket.timeout,
                TimeoutError,
                ConnectionError,
                OSError,
            ) as exc:
                last_exc = exc
                if isinstance(exc, (socket.timeout, TimeoutError)):
                    logger.warning(
                        "Lean4 server timeout (attempt %d/%d): %s",
                        attempt,
                        self._max_retries,
                        exc,
                    )
                else:
                    logger.warning(
                        "Lean4 server error (attempt %d/%d): %s",
                        attempt,
                        self._max_retries,
                        exc,
                    )
                if attempt < self._max_retries:
                    time.sleep(min(2 ** (attempt - 1), 30))

        # Exhausted retries.
        if isinstance(last_exc, (socket.timeout, TimeoutError)):
            raise TimeoutError(
                f"Lean4 server timed out after {self._max_retries} attempts"
            ) from last_exc
        raise ConnectionError(
            f"Lean4 server unreachable after {self._max_retries} attempts: {last_exc}"
        ) from last_exc


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _parse_location(diag: dict) -> ErrorLocation:
    pos = diag.get("position", {})
    end_pos = diag.get("endPosition", {})
    return ErrorLocation(
        line=pos.get("line", 0),
        column=pos.get("column", 0),
        end_line=end_pos.get("line") if end_pos else None,
        end_column=end_pos.get("column") if end_pos else None,
    )
