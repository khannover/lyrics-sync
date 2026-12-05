import json
import threading
import time
from http.server import ThreadingHTTPServer

import httpx

import deploy.deploy_webhook as wh

SECRET = "super-secret-deploy-key-123456"


def test_verify_github_hmac_signature():
    body = b'{"ref":"refs/tags/deploy-2026-12-05"}'
    sig = wh.compute_hmac_sha256(SECRET, body)
    ok, reason = wh.verify_signature(SECRET, body, {"X-Hub-Signature-256": sig})
    assert ok is True
    assert reason == "github-hmac"

    ok_bad, _ = wh.verify_signature(SECRET, body, {"X-Hub-Signature-256": "sha256=deadbeef"})
    assert ok_bad is False


def test_verify_deploy_hmac_with_timestamp_replay_guard():
    body = b'{"trigger":"manual"}'
    now = 1_700_000_000.0
    ts = str(int(now))
    sig = wh.compute_hmac_sha256(SECRET, f"{ts}.".encode("utf-8") + body)

    ok, reason = wh.verify_signature(
        SECRET,
        body,
        {"X-Deploy-Timestamp": ts, "X-Deploy-Signature": sig},
        now_ts=now + 30,
    )
    assert ok is True
    assert reason == "deploy-hmac"

    # Expired timestamp (> 300s skew) must be rejected
    ok_old, reason_old = wh.verify_signature(
        SECRET,
        body,
        {"X-Deploy-Timestamp": ts, "X-Deploy-Signature": sig},
        now_ts=now + 600,
    )
    assert ok_old is False
    assert reason_old == "timestamp_out_of_window"


def test_evaluate_signal_semi_automatic_rules():
    assert wh.evaluate_signal({}, b'{"trigger":"manual"}')[0] == "deploy"
    assert wh.evaluate_signal({"X-GitHub-Event": "ping"}, b"{}")[0] == "pong"
    assert (
        wh.evaluate_signal(
            {"X-GitHub-Event": "push"},
            json.dumps({"ref": "refs/heads/main"}).encode(),
        )[0]
        == "ignore"
    )
    assert (
        wh.evaluate_signal(
            {"X-GitHub-Event": "push"},
            json.dumps({"ref": "refs/tags/deploy-2026-12-05"}).encode(),
        )[0]
        == "deploy"
    )
    assert (
        wh.evaluate_signal(
            {"X-GitHub-Event": "release"},
            json.dumps({"action": "published", "release": {"tag_name": "v1.2.3"}}).encode(),
        )[0]
        == "deploy"
    )
    assert (
        wh.evaluate_signal(
            {"X-GitHub-Event": "release"},
            json.dumps({"action": "created"}).encode(),
        )[0]
        == "ignore"
    )


def test_http_endpoint_auth_trigger_lock_and_status(tmp_path):
    executed = []
    release_build = threading.Event()

    def _fake_cmd(cmd, cwd):
        executed.append(cmd)
        if cmd[:2] == ["docker", "compose"]:
            release_build.wait(timeout=5.0)
        return 0, f"ok: {' '.join(cmd)}"

    runner = wh.DeployRunner(repo_dir=str(tmp_path), branch="main", command_runner=_fake_cmd)
    handler_cls = wh.create_handler(SECRET, runner, "refs/tags/deploy-")
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    port = server.server_address[1]
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()

    try:
        base = f"http://127.0.0.1:{port}"
        body = b'{"trigger":"manual"}'

        # Unsigned request -> 403
        r_unauth = httpx.post(f"{base}/_deploy", content=body)
        assert r_unauth.status_code == 403

        # Unauthenticated status -> 403
        assert httpx.get(f"{base}/_deploy/status").status_code == 403

        # Valid signed request -> 202 Accepted
        ts = str(int(time.time()))
        sig = wh.compute_hmac_sha256(SECRET, f"{ts}.".encode("utf-8") + body)
        headers = {"X-Deploy-Timestamp": ts, "X-Deploy-Signature": sig}
        r_ok = httpx.post(f"{base}/_deploy", content=body, headers=headers)
        assert r_ok.status_code == 202
        assert r_ok.json()["status"] == "accepted"

        # Overlapping request while build is in progress -> 409 Conflict
        r_dup = httpx.post(f"{base}/_deploy", content=body, headers=headers)
        assert r_dup.status_code == 409

        # Let build finish and check authenticated status
        release_build.set()
        for _ in range(50):
            st = httpx.get(f"{base}/_deploy/status", headers={"X-Deploy-Token": SECRET})
            assert st.status_code == 200
            if st.json()["status"] != "running":
                break
            time.sleep(0.05)

        final_state = st.json()
        assert final_state["status"] == "succeeded"
        assert final_state["exit_code"] == 0
        assert executed == [
            ["git", "fetch", "--prune", "origin"],
            ["git", "pull", "--ff-only", "origin", "main"],
            ["docker", "compose", "up", "-d", "--build"],
            ["docker", "compose", "exec", "-T", "nginx", "nginx", "-s", "reload"],
        ]
    finally:
        release_build.set()
        server.shutdown()
        server.server_close()
