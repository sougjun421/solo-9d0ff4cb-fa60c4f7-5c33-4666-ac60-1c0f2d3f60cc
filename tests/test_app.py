"""HTTP-level tests for the Flask drill UI."""

from __future__ import annotations

import pytest

from rehearsal.app import create_app

BAD = "registry.example.com/payments-api:1.5.0-rc3"


@pytest.fixture()
def client(tmp_path):
    app = create_app({"VOLUME_ROOT": str(tmp_path / "vol"), "TESTING": True})
    return app.test_client()


def get_state(client):
    return client.get("/api/state").get_json()


def pod(state, ordinal):
    return next(p for p in state["pods"] if p["ordinal"] == ordinal)["pod"]


def test_index_renders_three_pods(client):
    res = client.get("/")
    assert res.status_code == 200
    html = res.get_data(as_text=True)
    assert "StatefulSet 升级与撤回演练" in html
    assert html.count('class="ordinal-row"') == 3


def test_full_upgrade_via_http(client):
    res = client.post("/api/upgrade", json={"image": BAD})
    assert res.status_code == 200
    state = res.get_json()["state"]
    assert state["rollout"]["current"] == 2
    for ordinal in (2, 1, 0):
        uid = pod(state, ordinal)["uid"]
        res = client.post(f"/api/pods/{ordinal}/ready", json={"uid": uid})
        assert res.status_code == 200
        state = res.get_json()["state"]
    assert state["rollout"]["phase"] == "completed"
    assert {p["pod"]["image"] for p in state["pods"]} == {BAD}


def test_stale_uid_is_rejected_with_409(client):
    state = client.post("/api/upgrade", json={"image": BAD}).get_json()["state"]
    old_uid = pod(state, 2)["uid"]
    res = client.post("/api/pods/2/ready", json={"uid": old_uid})
    assert res.status_code == 200  # first report is fine
    res = client.post("/api/pods/2/ready", json={"uid": old_uid})
    assert res.status_code == 409
    body = res.get_json()
    assert body["ok"] is False
    assert body["state"]["rollout"]["current"] == 1


def test_brake_point_then_rollback_via_http(client):
    state = client.post(
        "/api/upgrade", json={"image": BAD, "pause_between": True}
    ).get_json()["state"]
    assert state["rollout"]["stage"] == "awaiting_create"
    rid = state["rollout"]["id"]
    state = client.post("/api/rollback", json={"rollout_id": rid}).get_json()["state"]
    assert state["rollout"]["kind"] == "rollback"
    # ordinal 2 has no pod: rollback rebuilds it from baseline
    assert pod(state, 2)["image"] == "registry.example.com/payments-api:1.4.2"
    assert client.get("/api/state").get_json()["invariants"]["ok"]


def test_rollback_with_stale_rollout_id_is_rejected(client):
    client.post("/api/upgrade", json={"image": BAD})
    res = client.post("/api/rollback", json={"rollout_id": 999})
    assert res.status_code == 409


def test_continue_requires_paused_step(client):
    client.post("/api/upgrade", json={"image": BAD})
    res = client.post("/api/continue", json={})
    assert res.status_code == 409
    body = res.get_json()
    assert "拆" in body["error"] or "暂停" in body["error"]


def test_reset_endpoint(client):
    client.post("/api/upgrade", json={"image": BAD})
    state = client.post("/api/reset").get_json()["state"]
    assert state["rollout"] is None
    assert all(p["pod"]["ready"] for p in state["pods"])


def test_healthz(client):
    res = client.get("/healthz")
    assert res.status_code == 200
    assert res.get_json()["ok"] is True


def _post(client, path, payload=None):
    return client.post(path, json=payload or {})


def test_disk_fault_blocks_teardown_and_retry_resumes(client):
    assert _post(client, "/api/disk-fault", {"enabled": True}).get_json()["state"]["disk_fault"] is True
    res = _post(client, "/api/upgrade", {"image": BAD})
    assert res.status_code == 200
    state = res.get_json()["state"]
    rollout = state["rollout"]
    assert rollout["phase"] == "blocked"
    assert rollout["stage"] == "teardown_failed"
    assert rollout["failure"]["ordinal"] == 2
    # Old baseline pod still ready and still owns the claim.
    stuck = next(p for p in state["pods"] if p["ordinal"] == 2)
    assert stuck["pod"]["ready"] is True
    assert stuck["volume"]["owner"] == stuck["pod"]["uid"]
    # Retrying before recovery keeps it blocked.
    res = _post(client, "/api/retry", {"rollout_id": rollout["id"]})
    assert res.get_json()["state"]["rollout"]["phase"] == "blocked"
    # Recover the disk and retry from the stuck step.
    assert _post(client, "/api/disk-fault", {"enabled": False}).get_json()["state"]["disk_fault"] is False
    res = _post(client, "/api/retry", {"rollout_id": rollout["id"]})
    state = res.get_json()["state"]
    assert state["rollout"]["stage"] == "awaiting_ready"
    for ordinal in (2, 1, 0):
        uid = pod(state, ordinal)["uid"]
        state = _post(client, f"/api/pods/{ordinal}/ready", {"uid": uid}).get_json()["state"]
    assert state["rollout"]["phase"] == "completed"
    assert client.get("/api/state").get_json()["invariants"]["ok"]


def test_disk_fault_blocks_create_and_renders_stuck_step(client):
    state = _post(
        client, "/api/upgrade", {"image": BAD, "pause_between": True}
    ).get_json()["state"]
    rid = state["rollout"]["id"]
    _post(client, "/api/disk-fault", {"enabled": True})
    res = _post(client, "/api/continue", {"rollout_id": rid})
    state = res.get_json()["state"]
    assert state["rollout"]["phase"] == "blocked"
    assert state["rollout"]["stage"] == "create_failed"
    stuck = next(p for p in state["pods"] if p["ordinal"] == 2)
    assert stuck["pod"] is None and stuck["volume"]["owner"] is None
    # The page shell renders the disk-fault panel; the stuck step itself is
    # rendered by the JS bundle from the initial state payload.
    html = client.get("/").get_data(as_text=True)
    assert "磁盘故障注入" in html
    js = client.get("/static/app.js").get_data(as_text=True)
    assert "卡在写盘失败" in js
    assert "建新写盘失败" in js
    assert 'data-action="retry"' in js
    _post(client, "/api/disk-fault", {"enabled": False})
    state = _post(client, "/api/retry", {"rollout_id": rid}).get_json()["state"]
    assert state["rollout"]["stage"] == "awaiting_ready"
    assert client.get("/api/state").get_json()["invariants"]["ok"]


def test_retry_without_blocked_step_returns_409(client):
    _post(client, "/api/upgrade", {"image": BAD})
    res = _post(client, "/api/retry")
    assert res.status_code == 409
    assert res.get_json()["ok"] is False


def test_reset_refused_while_disk_failing(client):
    _post(client, "/api/disk-fault", {"enabled": True})
    res = _post(client, "/api/reset")
    assert res.status_code == 409
    body = res.get_json()
    assert body["ok"] is False and "磁盘" in body["error"]
    _post(client, "/api/disk-fault", {"enabled": False})
    assert _post(client, "/api/reset").status_code == 200


def test_index_renders_disk_fault_panel(client):
    html = client.get("/").get_data(as_text=True)
    # The panel container is server-rendered; its buttons are rendered by JS.
    assert "磁盘故障注入" in html
    assert 'id="disk-body"' in html
    js = client.get("/static/app.js").get_data(as_text=True)
    assert 'data-action="disk-fault"' in js
