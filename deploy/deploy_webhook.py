#!/usr/bin/env python3
"""
Host-side HMAC-SHA256 deploy webhook listener for lyrics-sync.

Runs directly on the Docker host (e.g. via systemd), NOT inside the app container,
so it can execute `git pull --ff-only` and `docker compose up -d --build` safely.

Security & semi-automatic signal rules:
- Refuses to start if DEPLOY_WEBHOOK_SECRET is unset or shorter than 16 chars.
- Verifies constant-time HMAC-SHA256 over the raw request body via either:
    - `X-Hub-Signature-256: sha256=<hex>` (GitHub Webhooks native format)
    - `X-Deploy-Signature: sha256=<hex>` (with optional `X-Deploy-Timestamp` replay guard)
- Semi-automatic GitHub filtering:
    - `X-GitHub-Event: ping` -> 200 pong
    - `X-GitHub-Event: release` -> triggers only on `action == "published"`
    - `X-GitHub-Event: push` -> triggers only when `ref` starts with DEPLOY_REF_PREFIX
      (default: `refs/tags/deploy-`), so regular pushes to `main` never auto-deploy
- Direct signed POSTs without `X-GitHub-Event` trigger immediately.
- Non-blocking lock prevents overlapping builds (returns 409 if already running).
- Authenticated `GET /_deploy/status` (`X-Deploy-Token` or `Authorization: Bearer`)
  returns the latest deploy state and tail of output.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import subprocess
import threading
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [deploy-webhook] %(levelname)s %(message)s",
)
logger = logging.getLogger("deploy_webhook")

MAX_BODY_BYTES = 256 * 1024
TIMESTAMP_SKEW_SECONDS = 300
MIN_SECRET_LENGTH = 16


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def compute_hmac_sha256(secret: str, payload: bytes) -> str:
    digest = hmac.new(secret.encode("utf-8"), payload, hashlib.sha256).hexdigest()
    return f"sha256={digest}"


def verify_signature(
    secret: str,
    payload: bytes,
    headers: Dict[str, str],
    *,
    now_ts: Optional[float] = None,
) -> Tuple[bool, str]:
    """
    Verify HMAC-SHA256 signature from either GitHub (`X-Hub-Signature-256`)
    or direct trigger (`X-Deploy-Signature`, optionally bound to `X-Deploy-Timestamp`).
    """
    lower = {k.lower(): v.strip() for k, v in headers.items()}

    gh_sig = lower.get("x-hub-signature-256", "")
    if gh_sig:
        expected = compute_hmac_sha256(secret, payload)
        if hmac.compare_digest(gh_sig.lower(), expected.lower()):
            return True, "github-hmac"
        return False, "invalid_github_signature"

    deploy_sig = lower.get("x-deploy-signature", "")
    if deploy_sig:
        ts_raw = lower.get("x-deploy-timestamp", "")
        signed_bytes = payload
        if ts_raw:
            try:
                ts_val = float(ts_raw)
            except ValueError:
                return False, "invalid_timestamp"
            current = time.time() if now_ts is None else now_ts
            if abs(current - ts_val) > TIMESTAMP_SKEW_SECONDS:
                return False, "timestamp_out_of_window"
            signed_bytes = ts_raw.encode("utf-8") + b"." + payload

        expected = compute_hmac_sha256(secret, signed_bytes)
        if hmac.compare_digest(deploy_sig.lower(), expected.lower()):
            return True, "deploy-hmac"
        return False, "invalid_deploy_signature"

    return False, "missing_signature"


def verify_status_token(secret: str, headers: Dict[str, str]) -> bool:
    lower = {k.lower(): v.strip() for k, v in headers.items()}
    token = lower.get("x-deploy-token", "")
    if not token:
        auth = lower.get("authorization", "")
        if auth.lower().startswith("bearer "):
            token = auth[7:].strip()
    if not token:
        return False
    return hmac.compare_digest(token, secret)


def evaluate_signal(
    headers: Dict[str, str],
    body: bytes,
    *,
    allowed_ref_prefix: str = "refs/tags/deploy-",
) -> Tuple[str, str]:
    """
    Decide whether an authenticated POST should trigger a deploy.
    Returns `(action, reason)` where action is `"deploy"`, `"pong"`, or `"ignore"`.
    """
    lower = {k.lower(): v.strip() for k, v in headers.items()}
    gh_event = lower.get("x-github-event", "").lower()

    if not gh_event:
        return "deploy", "direct_signal"

    if gh_event == "ping":
        return "pong", "github_ping"

    try:
        payload = json.loads(body.decode("utf-8")) if body else {}
    except Exception:
        payload = {}

    if gh_event == "release":
        if isinstance(payload, dict) and payload.get("action") == "published":
            tag = ((payload.get("release") or {}).get("tag_name")) or "unknown"
            return "deploy", f"github_release:{tag}"
        return "ignore", f"github_release_action:{payload.get('action') if isinstance(payload, dict) else 'unknown'}"

    if gh_event == "push":
        ref = str(payload.get("ref") or "") if isinstance(payload, dict) else ""
        if allowed_ref_prefix and ref.startswith(allowed_ref_prefix):
            return "deploy", f"github_tag:{ref}"
        return "ignore", f"github_push_ignored:{ref or 'unknown'}"

    return "ignore", f"github_event_ignored:{gh_event}"


class DeployRunner:
    """Runs `git pull --ff-only` + `docker compose up -d --build` under a single lock."""

    def __init__(
        self,
        repo_dir: str,
        branch: str = "main",
        command_runner: Optional[Callable[[list[str], str], Tuple[int, str]]] = None,
    ) -> None:
        self.repo_dir = str(Path(repo_dir).resolve())
        self.branch = branch
        self._lock = threading.Lock()
        self._command_runner = command_runner or self._default_run
        self._state: Dict[str, Any] = {
            "status": "idle",
            "reason": None,
            "started_at": None,
            "finished_at": None,
            "exit_code": None,
            "output_tail": "",
        }

    @staticmethod
    def _default_run(cmd: list[str], cwd: str) -> Tuple[int, str]:
        proc = subprocess.run(
            cmd,
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            timeout=900,
        )
        return proc.returncode, proc.stdout or ""

    def snapshot(self) -> Dict[str, Any]:
        return dict(self._state)

    def trigger_async(self, reason: str) -> bool:
        if not self._lock.acquire(blocking=False):
            return False

        self._state = {
            "status": "running",
            "reason": reason,
            "started_at": _now_iso(),
            "finished_at": None,
            "exit_code": None,
            "output_tail": "",
        }
        thread = threading.Thread(target=self._run_locked, args=(reason,), daemon=True)
        thread.start()
        return True

    def _run_locked(self, reason: str) -> None:
        logs: list[str] = []
        exit_code = 0
        steps = [
            ["git", "fetch", "--prune", "origin"],
            ["git", "pull", "--ff-only", "origin", self.branch],
            ["docker", "compose", "up", "-d", "--build"],
            ["docker", "compose", "exec", "-T", "nginx", "nginx", "-s", "reload"],
        ]
        try:
            logger.info("Starting deploy (reason=%s, dir=%s)", reason, self.repo_dir)
            for cmd in steps:
                logs.append(f"$ {' '.join(cmd)}")
                rc, out = self._command_runner(cmd, self.repo_dir)
                if out:
                    logs.append(out.strip())
                if rc != 0:
                    exit_code = rc
                    logger.error("Deploy step failed (rc=%d): %s", rc, " ".join(cmd))
                    break
        except Exception as exc:
            exit_code = 1
            logs.append(f"ERROR: {exc}")
            logger.exception("Deploy crashed")
        finally:
            combined = "\n".join(logs)
            tail = "\n".join(combined.splitlines()[-40:])
            self._state = {
                "status": "succeeded" if exit_code == 0 else "failed",
                "reason": reason,
                "started_at": self._state.get("started_at"),
                "finished_at": _now_iso(),
                "exit_code": exit_code,
                "output_tail": tail,
            }
            logger.info("Deploy finished (status=%s, exit_code=%d)", self._state["status"], exit_code)
            self._lock.release()


def create_handler(secret: str, runner: DeployRunner, allowed_ref_prefix: str):
    class DeployWebhookHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args) -> None:
            logger.info("%s - %s", self.address_string(), fmt % args)

        def _send_json(self, code: int, payload: Dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path != "/_deploy/status":
                self._send_json(404, {"error": "not_found"})
                return
            if not verify_status_token(secret, dict(self.headers.items())):
                self._send_json(403, {"error": "forbidden"})
                return
            self._send_json(200, runner.snapshot())

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            if path != "/_deploy":
                self._send_json(404, {"error": "not_found"})
                return

            try:
                content_length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(400, {"error": "invalid_content_length"})
                return

            if content_length < 0 or content_length > MAX_BODY_BYTES:
                self._send_json(413, {"error": "payload_too_large"})
                return

            raw_body = self.rfile.read(content_length) if content_length > 0 else b""
            headers_dict = dict(self.headers.items())

            ok, auth_reason = verify_signature(secret, raw_body, headers_dict)
            if not ok:
                logger.warning("Rejected deploy webhook (%s) from %s", auth_reason, self.address_string())
                self._send_json(403, {"error": "forbidden"})
                return

            action, signal_reason = evaluate_signal(
                headers_dict,
                raw_body,
                allowed_ref_prefix=allowed_ref_prefix,
            )
            if action == "pong":
                self._send_json(200, {"status": "pong"})
                return
            if action == "ignore":
                logger.info("Ignored webhook signal (%s)", signal_reason)
                self._send_json(202, {"status": "ignored", "reason": signal_reason})
                return

            if not runner.trigger_async(signal_reason):
                self._send_json(409, {"status": "already_running"})
                return

            self._send_json(202, {"status": "accepted", "reason": signal_reason})

    return DeployWebhookHandler


def main() -> None:
    secret = os.environ.get("DEPLOY_WEBHOOK_SECRET", "").strip()
    if len(secret) < MIN_SECRET_LENGTH:
        raise SystemExit(
            f"DEPLOY_WEBHOOK_SECRET must be set and at least {MIN_SECRET_LENGTH} characters long."
        )

    bind_host = os.environ.get("DEPLOY_BIND_HOST", "0.0.0.0").strip() or "0.0.0.0"
    bind_port = int(os.environ.get("DEPLOY_BIND_PORT", "9876"))
    repo_dir = os.environ.get("DEPLOY_REPO_DIR", str(Path(__file__).resolve().parent.parent))
    branch = os.environ.get("DEPLOY_BRANCH", "main").strip() or "main"
    allowed_ref_prefix = os.environ.get("DEPLOY_REF_PREFIX", "refs/tags/deploy-").strip()

    runner = DeployRunner(repo_dir=repo_dir, branch=branch)
    handler_cls = create_handler(secret, runner, allowed_ref_prefix)
    server = ThreadingHTTPServer((bind_host, bind_port), handler_cls)
    logger.info(
        "Listening on %s:%d (repo=%s, branch=%s, ref_prefix=%s)",
        bind_host,
        bind_port,
        runner.repo_dir,
        branch,
        allowed_ref_prefix,
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
