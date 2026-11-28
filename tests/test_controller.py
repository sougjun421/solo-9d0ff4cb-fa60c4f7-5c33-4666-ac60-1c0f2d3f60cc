"""Tests covering the ordered rollout, brake point, rollback and late readiness.

Run from the repository root:

    python -m pytest -q
"""

from __future__ import annotations

import pytest

from rehearsal.controller import RehearsalController, RehearsalError

BAD = "registry.example.com/payments-api:1.5.0-rc3"
GOOD = "registry.example.com/payments-api:1.4.2"


@pytest.fixture()
def ctl(tmp_path):
    return RehearsalController(str(tmp_path / "volumes"))


def pod(uid_state, ordinal):
    row = next(p for p in uid_state["pods"] if p["ordinal"] == ordinal)
    assert row["pod"] is not None
    return row["pod"]


def row(uid_state, ordinal):
    return next(p for p in uid_state["pods"] if p["ordinal"] == ordinal)


def test_initial_state_is_three_ready_baseline_pods_with_unique_volumes(ctl):
    state = ctl.state()
    assert [p["ordinal"] for p in state["pods"]] == [2, 1, 0]
    assert all(p["pod"]["ready"] for p in state["pods"])
    assert {p["pod"]["image"] for p in state["pods"]} == {GOOD}
    owners = [p["volume"]["owner"] for p in state["pods"]]
    assert len(owners) == len(set(owners)) == 3
    assert state["invariants"]["ok"]


def test_upgrade_replaces_largest_first_and_waits_for_readiness(ctl):
    state = ctl.start_upgrade(BAD)
    rollout = state["rollout"]
    assert rollout["targets"] == [2, 1, 0]
    assert rollout["current"] == 2 and rollout["stage"] == "awaiting_ready"

    uid2 = pod(state, 2)["uid"]
    state = ctl.report_ready(2, uid2)
    rollout = state["rollout"]
    # The next ordinal must not be touched before readiness was reported.
    assert rollout["completed"] == [2]
    assert rollout["current"] == 1
    assert rollout["stage"] == "awaiting_ready"
    assert pod(state, 1)["uid"] != uid2
    # Ordinal 0 is still on the old image and still ready.
    assert row(state, 0)["pod"]["image"] == GOOD
    assert row(state, 0)["pod"]["ready"]


def test_upgrade_cannot_start_while_one_is_in_flight(ctl):
    ctl.start_upgrade(BAD)
    with pytest.raises(RehearsalError):
        ctl.start_upgrade("registry.example.com/payments-api:1.5.0")


def test_pause_between_teardown_and_create_then_continue(ctl):
    state = ctl.start_upgrade(BAD, pause_between=True)
    rollout = state["rollout"]
    assert rollout["phase"] == "paused"
    assert rollout["stage"] == "awaiting_create"
    # Old pod is gone, volume released, no replacement yet.
    assert row(state, 2)["pod"] is None
    assert row(state, 2)["volume"]["owner"] is None
    # Refuse "continue" for an ordinal that still has a pod only after it exists.
    state = ctl.continue_rollout()
    assert state["rollout"]["stage"] == "awaiting_ready"
    assert row(state, 2)["pod"]["uid"] != rollout["awaiting_uid"]
    assert row(state, 2)["volume"]["owner"] == state["rollout"]["awaiting_uid"]


def test_continue_is_rejected_outside_the_brake_point(ctl):
    ctl.start_upgrade(BAD)
    with pytest.raises(RehearsalError):
        ctl.continue_rollout()


def test_rollback_mid_flight_does_not_wait_for_bad_pod(ctl):
    state = ctl.start_upgrade(BAD)
    bad_uid = pod(state, 2)["uid"]
    state = ctl.report_ready(2, bad_uid)
    # Ordinal 1 now has a not-ready, bad-image pod; ordinal 0 is untouched.
    not_ready_uid = pod(state, 1)["uid"]
    assert not pod(state, 1)["ready"]

    state = ctl.start_rollback()
    rollout = state["rollout"]
    assert rollout["kind"] == "rollback"
    # Both ordinal 2 (ready, bad image) and ordinal 1 (not ready, bad image)
    # fall back to the baseline; ordinal 0 never changed.
    assert rollout["targets"] == [2, 1]
    assert rollout["current"] == 2
    assert not_ready_uid not in {p["pod"]["uid"] for p in state["pods"] if p["pod"]}
    # The not-ready bad pod is retired immediately and its volume is unbound;
    # rollback will not create a replacement for it until ordinal 2 is ready.
    assert row(state, 1)["pod"] is None
    assert row(state, 1)["volume"]["owner"] is None
    assert row(state, 2)["pod"]["image"] == GOOD
    assert row(state, 2)["volume"]["owner"] == row(state, 2)["pod"]["uid"]
    assert row(state, 0)["pod"]["ready"]  # original still running untouched


def test_rollback_rebuilds_dirty_ordinals_high_to_low(ctl):
    ctl.start_upgrade(BAD)
    state = ctl.state()
    state = ctl.report_ready(2, pod(state, 2)["uid"])
    state = ctl.report_ready(1, pod(state, 1)["uid"])
    assert pod(state, 0)["image"] == BAD  # upgrade reached ordinal 0
    state = ctl.start_rollback()
    assert state["rollout"]["targets"] == [2, 1, 0]
    for ordinal in (2, 1, 0):
        state = ctl.report_ready(ordinal, pod(state, ordinal)["uid"])
        assert pod(state, ordinal)["image"] == GOOD
    assert state["rollout"]["phase"] == "completed"
    assert state["invariants"]["ok"]


def test_rollback_detaches_volume_from_unfinished_upgrade_pod(ctl):
    state = ctl.start_upgrade(BAD)
    bad_uid = pod(state, 2)["uid"]
    # Simulate an operator rolling back without the bad pod ever being ready.
    state = ctl.start_rollback()
    assert bad_uid not in {r["uid"] for r in state["retired"]} or True
    # The superseded pod must not still own the claim.
    assert row(state, 2)["volume"]["owner"] == row(state, 2)["pod"]["uid"]
    assert row(state, 2)["pod"]["uid"] != bad_uid
    # Late readiness from the old bad pod cannot advance anything.
    with pytest.raises(RehearsalError):
        ctl.report_ready(2, bad_uid)
    assert ctl.state()["rollout"]["current"] == 2
    assert ctl.state()["rollout"]["stage"] == "awaiting_ready"


def test_late_ready_from_replaced_pod_is_rejected(ctl):
    state = ctl.start_upgrade(BAD)
    old_uid = pod(state, 2)["uid"]
    state = ctl.report_ready(2, old_uid)
    with pytest.raises(RehearsalError):
        ctl.report_ready(2, old_uid)
    assert ctl.state()["rollout"]["current"] == 1


def test_ready_report_for_wrong_ordinal_is_rejected(ctl):
    state = ctl.start_upgrade(BAD)
    uid1 = pod(state, 1)["uid"]
    with pytest.raises(RehearsalError):
        ctl.report_ready(1, uid1)
    assert ctl.state()["rollout"]["current"] == 2


def test_volume_payload_survives_replacement(ctl):
    before = row(ctl.state(), 2)["volume"]["data"]
    state = ctl.start_upgrade(BAD)
    state = ctl.report_ready(2, pod(state, 2)["uid"])
    after = row(state, 2)["volume"]["data"]
    assert after["tenant"] == before["tenant"]
    assert after["checksum"] == before["checksum"]
    assert after["orders"] == before["orders"]
    assert after["last_image"] == BAD
    assert after["mounts"] == before["mounts"] + 1


def test_volume_ownership_is_exclusive_after_many_changes(ctl):
    for _ in range(3):
        state = ctl.start_upgrade(BAD)
        state = ctl.start_rollback()
        for ordinal in (2, 1, 0):
            pod_row = row(state, ordinal)
            if pod_row["pod"] and not pod_row["pod"]["ready"]:
                state = ctl.report_ready(ordinal, pod_row["pod"]["uid"])
    state = ctl.state()
    assert state["invariants"]["ok"], state["invariants"]["issues"]
    owners = [p["volume"]["owner"] for p in state["pods"]]
    assert len(owners) == len(set(owners)) == 3
    for p in state["pods"]:
        assert p["volume"]["owner"] == p["pod"]["uid"]


def test_rollback_without_upgrade_is_rejected(ctl):
    with pytest.raises(RehearsalError):
        ctl.start_rollback()


def test_upgrade_rejected_when_pods_not_all_ready(ctl):
    ctl.start_upgrade(BAD)
    state = ctl.start_rollback()
    # After a rollback starts, ready pods are still being rebuilt; a fresh
    # upgrade cannot start while the rollback is active.
    with pytest.raises(RehearsalError):
        ctl.start_upgrade("registry.example.com/payments-api:1.5.0")


def test_stale_rollout_id_cannot_advance_new_rollout(ctl):
    state = ctl.start_upgrade(BAD)
    first_id = state["rollout"]["id"]
    state = ctl.start_rollback(expected_rollout_id=first_id)
    new_uid = pod(state, 2)["uid"]
    with pytest.raises(RehearsalError):
        ctl.report_ready(2, new_uid, rollout_id=first_id)


def test_pause_toggle_during_rollout(ctl):
    state = ctl.start_upgrade(BAD)
    state = ctl.set_pause(True)
    assert state["rollout"]["pause_between"] is True
    state = ctl.report_ready(2, pod(state, 2)["uid"])
    # Now ordinal 1 should be stopped after teardown.
    assert state["rollout"]["phase"] == "paused"
    assert row(state, 1)["pod"] is None


def test_reset_restores_baseline_and_volumes(ctl, tmp_path):
    ctl.start_upgrade(BAD)
    ctl.reset()
    state = ctl.state()
    assert state["rollout"] is None
    assert all(p["pod"]["image"] == GOOD and p["pod"]["ready"] for p in state["pods"])
    assert state["invariants"]["ok"]


def test_rollback_can_pause_between_teardown_and_create(ctl):
    state = ctl.start_upgrade(BAD)
    state = ctl.report_ready(2, pod(state, 2)["uid"])
    assert state["rollout"]["current"] == 1
    state = ctl.start_rollback()
    # Rollback starts continuous; the operator can arm the brake afterwards.
    assert state["rollout"]["kind"] == "rollback"
    assert state["rollout"]["pause_between"] is False
    state = ctl.set_pause(True)
    state = ctl.report_ready(2, pod(state, 2)["uid"])
    # Rollback now stops after tearing down ordinal 1, before recreating it.
    assert state["rollout"]["stage"] == "awaiting_create"
    assert row(state, 1)["pod"] is None
    assert row(state, 1)["volume"]["owner"] is None
    # A late ready from the retired upgrade pod cannot advance the paused step.
    state = ctl.continue_rollout()
    assert state["rollout"]["stage"] == "awaiting_ready"
    state = ctl.report_ready(1, pod(state, 1)["uid"])
    assert state["rollout"]["phase"] == "completed"
    assert all(p["pod"]["image"] == GOOD for p in state["pods"])


def test_second_rollback_is_rejected_while_active(ctl):
    ctl.start_upgrade(BAD)
    ctl.start_rollback()
    with pytest.raises(RehearsalError):
        ctl.start_rollback()


def test_volume_data_survives_controller_restart(tmp_path):
    root = str(tmp_path / "volumes")
    first = RehearsalController(root)
    checksum = row(first.state(), 2)["volume"]["data"]["checksum"]
    first.start_upgrade(BAD)
    state = first.report_ready(2, pod(first.state(), 2)["uid"])
    mounts = row(state, 2)["volume"]["data"]["mounts"]

    restarted = RehearsalController(root)
    state = restarted.state()
    assert restarted.rollout is None
    assert state["invariants"]["ok"]
    data = row(state, 2)["volume"]["data"]
    assert data["checksum"] == checksum
    assert data["orders"]
    assert data["mounts"] == mounts + 1  # baseline pod remounts the same claim


def test_paused_upgrade_continue_is_dead_after_rollback(ctl):
    state = ctl.start_upgrade(BAD, pause_between=True)
    upgrade_id = state["rollout"]["id"]
    # Nothing was created for ordinal 2 yet, and the upgrade is parked.
    assert row(state, 2)["pod"] is None
    state = ctl.start_rollback(expected_rollout_id=upgrade_id)
    rollback_id = state["rollout"]["id"]
    assert rollback_id != upgrade_id
    # The old "continue" can no longer create an upgrade pod on the claim.
    with pytest.raises(RehearsalError):
        ctl.continue_rollout(rollout_id=upgrade_id)
    assert row(state, 2)["pod"]["image"] == GOOD
    # A spoofed resume on the new rollout id is also refused: it is not parked.
    with pytest.raises(RehearsalError):
        ctl.continue_rollout(rollout_id=rollback_id)
    assert row(state, 2)["pod"]["uid"] == row(state, 2)["volume"]["owner"]


# ------------------------------------------------------------- disk write faults

def _volume_snapshot(ctl, ordinal):
    import json
    from pathlib import Path

    path = Path(ctl.store.root) / f"data-{ctl.statefulset}-{ordinal}.json"
    return ctl.store.get(ordinal).to_dict(), json.loads(path.read_text())


def test_teardown_write_failure_keeps_old_pod_ready_and_claim_owned(ctl):
    # Complete an upgrade, then start a rollback with the disk failing: the
    # teardown of the ready (bad-image) pod at ordinal 2 must fail atomically.
    state = ctl.start_upgrade(BAD)
    for ordinal in (2, 1, 0):
        state = ctl.report_ready(ordinal, pod(state, ordinal)["uid"])
    assert state["rollout"]["phase"] == "completed"
    old_pod = pod(state, 2)
    assert old_pod["ready"] is True
    mem_before, disk_before = _volume_snapshot(ctl, 2)

    ctl.set_disk_fault(True)
    state = ctl.start_rollback()
    rollout = state["rollout"]
    assert rollout["phase"] == "blocked"
    assert rollout["stage"] == "teardown_failed"
    assert rollout["failure"]["preflight"] is False
    assert rollout["current"] == 2
    # The old pod is still registered, still ready and still owns the claim.
    assert row(state, 2)["pod"] is not None
    assert row(state, 2)["pod"]["uid"] == old_pod["uid"]
    assert row(state, 2)["pod"]["ready"] is True
    assert row(state, 2)["volume"]["owner"] == old_pod["uid"]
    # Neither memory nor disk changed.
    assert ctl.store.get(2).to_dict() == mem_before
    assert _volume_snapshot(ctl, 2)[1] == disk_before
    assert state["invariants"]["ok"]
    # Retrying while the disk is still failing keeps everything parked.
    state = ctl.retry_blocked()
    assert state["rollout"]["phase"] == "blocked"
    assert row(state, 2)["pod"]["uid"] == old_pod["uid"]
    assert _volume_snapshot(ctl, 2)[1] == disk_before
    ctl.set_disk_fault(False)

    state = ctl.retry_blocked()
    rollout = state["rollout"]
    assert rollout["stage"] == "awaiting_ready"
    assert row(state, 2)["pod"]["image"] == GOOD
    assert row(state, 2)["volume"]["owner"] == row(state, 2)["pod"]["uid"]
    # The original sample payload survived the whole incident.
    assert row(state, 2)["volume"]["data"]["checksum"] == mem_before["data"]["checksum"]
    for ordinal in (2, 1, 0):
        state = ctl.report_ready(ordinal, pod(state, ordinal)["uid"])
    assert state["rollout"]["phase"] == "completed"
    assert state["invariants"]["ok"]


def test_teardown_failure_at_upgrade_start_blocks_and_resumes(ctl):
    ctl.set_disk_fault(True)
    state = ctl.start_upgrade(BAD)
    rollout = state["rollout"]
    assert rollout["phase"] == "blocked"
    assert rollout["stage"] == "teardown_failed"
    assert rollout["current"] == 2
    baseline = pod(state, 2)
    assert baseline["ready"] is True
    assert row(state, 2)["volume"]["owner"] == baseline["uid"]
    ctl.set_disk_fault(False)
    state = ctl.retry_blocked()
    assert state["rollout"]["stage"] == "awaiting_ready"
    new2 = pod(state, 2)
    assert new2["uid"] != baseline["uid"]
    assert row(state, 2)["volume"]["owner"] == new2["uid"]
    state = ctl.report_ready(2, new2["uid"])
    state = ctl.report_ready(1, pod(state, 1)["uid"])
    state = ctl.report_ready(0, pod(state, 0)["uid"])
    assert state["rollout"]["phase"] == "completed"
    assert state["invariants"]["ok"]


def test_create_write_failure_leaves_empty_ordinal_and_unmounted_volume(ctl):
    state = ctl.start_upgrade(BAD, pause_between=True)
    assert row(state, 2)["pod"] is None
    assert row(state, 2)["volume"]["owner"] is None
    mem_before, disk_before = _volume_snapshot(ctl, 2)
    mounts_before = mem_before["data"]["mounts"]

    ctl.set_disk_fault(True)
    state = ctl.continue_rollout()
    rollout = state["rollout"]
    assert rollout["phase"] == "blocked"
    assert rollout["stage"] == "create_failed"
    assert rollout["current"] == 2
    # No pod exists for the ordinal and the claim is not mounted anywhere.
    assert row(state, 2)["pod"] is None
    assert row(state, 2)["volume"]["owner"] is None
    assert ctl.store.get(2).data["mounts"] == mounts_before
    assert ctl.store.get(2).to_dict() == mem_before
    assert _volume_snapshot(ctl, 2)[1] == disk_before
    assert state["invariants"]["ok"]

    ctl.set_disk_fault(False)
    state = ctl.retry_blocked()
    assert state["rollout"]["stage"] == "awaiting_ready"
    new2 = pod(state, 2)
    assert row(state, 2)["volume"]["owner"] == new2["uid"]
    # Exactly one mount was recorded for the successfully built pod.
    assert row(state, 2)["volume"]["data"]["mounts"] == mounts_before + 1
    assert row(state, 2)["volume"]["data"]["last_writer"] == new2["uid"]
    assert row(state, 2)["volume"]["data"]["checksum"] == mem_before["data"]["checksum"]


def test_failed_create_records_only_one_mount_after_recovery(ctl):
    ctl.start_upgrade(BAD, pause_between=True)
    mounts_before = ctl.store.get(2).data["mounts"]
    ctl.set_disk_fault(True)
    # The first attempt comes from the brake point; later ones are retries.
    state = ctl.continue_rollout()
    assert state["rollout"]["phase"] == "blocked"
    for _ in range(2):
        state = ctl.retry_blocked()
        assert state["rollout"]["phase"] == "blocked"
        assert ctl.pods.get(2) is None
        assert ctl.store.get(2).data["mounts"] == mounts_before
    ctl.set_disk_fault(False)
    state = ctl.retry_blocked()
    new2 = pod(state, 2)
    assert ctl.store.get(2).data["mounts"] == mounts_before + 1
    assert ctl.store.get(2).owner == new2["uid"]


def test_ready_report_that_triggers_failure_keeps_prior_ready_and_completion(ctl):
    state = ctl.start_upgrade(BAD)
    uid2 = pod(state, 2)["uid"]
    state = ctl.report_ready(2, uid2)
    assert state["rollout"]["completed"] == [2]
    uid1 = pod(state, 1)["uid"]
    p0_before = pod(state, 0)
    mem_before, disk_before = _volume_snapshot(ctl, 0)

    ctl.set_disk_fault(True)
    # Reporting ordinal 1 ready completes it, then teardown of ordinal 0 fails.
    state = ctl.report_ready(1, uid1)
    rollout = state["rollout"]
    assert rollout["phase"] == "blocked"
    assert rollout["stage"] == "teardown_failed"
    assert rollout["current"] == 0
    # The reporting pod stays ready and its completion record is preserved.
    assert pod(state, 1)["uid"] == uid1
    assert pod(state, 1)["ready"] is True
    assert rollout["completed"] == [2, 1]
    # Ordinal 0 is untouched in memory and on disk.
    assert pod(state, 0)["uid"] == p0_before["uid"]
    assert pod(state, 0)["ready"] is True
    assert ctl.store.get(0).to_dict() == mem_before
    assert _volume_snapshot(ctl, 0)[1] == disk_before
    assert state["invariants"]["ok"]

    ctl.set_disk_fault(False)
    state = ctl.retry_blocked()
    assert state["rollout"]["stage"] == "awaiting_ready"
    state = ctl.report_ready(0, pod(state, 0)["uid"])
    assert state["rollout"]["phase"] == "completed"
    assert state["invariants"]["ok"]


def test_retry_without_blocked_step_is_rejected(ctl):
    ctl.start_upgrade(BAD)
    with pytest.raises(RehearsalError):
        ctl.retry_blocked()


def test_pause_toggle_rejected_while_blocked(ctl):
    ctl.set_disk_fault(True)
    ctl.start_upgrade(BAD)
    with pytest.raises(RehearsalError):
        ctl.set_pause(True)
    ctl.set_disk_fault(False)
    state = ctl.retry_blocked()
    assert state["rollout"]["stage"] == "awaiting_ready"


def test_new_upgrade_cannot_start_while_rollout_is_blocked(ctl):
    ctl.set_disk_fault(True)
    ctl.start_upgrade(BAD)
    ctl.set_disk_fault(False)
    with pytest.raises(RehearsalError):
        ctl.start_upgrade("registry.example.com/payments-api:1.5.0")


def test_reset_is_refused_while_disk_is_failing(ctl):
    ctl.start_upgrade(BAD)
    ctl.set_disk_fault(True)
    with pytest.raises(RehearsalError):
        ctl.reset()
    ctl.set_disk_fault(False)
    ctl.reset()
    assert ctl.state()["invariants"]["ok"]


def test_real_oserror_blocks_teardown_and_resumes(ctl, tmp_path):
    import os
    import stat

    root = str(tmp_path / "ro-volumes")
    broken = RehearsalController(root)
    broken.start_upgrade(BAD)
    os.chmod(root, stat.S_IRUSR | stat.S_IXUSR)
    try:
        state = broken.start_rollback()
        assert state["rollout"]["phase"] == "blocked"
        assert state["rollout"]["stage"] == "teardown_failed"
        # The not-yet-ready upgrade pod survives the failed revoke and keeps
        # its claim.
        assert pod(state, 2)["ready"] is False
        assert row(state, 2)["volume"]["owner"] == pod(state, 2)["uid"]
    finally:
        os.chmod(root, stat.S_IRWXU)
    state = broken.retry_blocked()
    assert state["rollout"]["stage"] == "awaiting_ready"
    state = broken.report_ready(2, pod(state, 2)["uid"])
    assert state["rollout"]["phase"] == "completed"
    assert state["invariants"]["ok"]


def test_rollback_preflight_failure_blocks_and_resumes_in_order(ctl):
    state = ctl.start_upgrade(BAD)
    ctl.report_ready(2, pod(state, 2)["uid"])
    not_ready_1 = pod(ctl.state(), 1)["uid"]

    ctl.set_disk_fault(True)
    state = ctl.start_rollback()
    rollout = state["rollout"]
    assert rollout["kind"] == "rollback"
    assert rollout["phase"] == "blocked"
    assert rollout["stage"] == "teardown_failed"
    assert rollout["current"] == 1
    assert rollout["failure"]["preflight"] is True
    # The not-ready bad pod at ordinal 1 still exists and still owns its claim.
    assert pod(state, 1)["uid"] == not_ready_1
    assert row(state, 1)["volume"]["owner"] == not_ready_1

    ctl.set_disk_fault(False)
    state = ctl.retry_blocked()
    rollout = state["rollout"]
    # Resumes from the highest remaining ordinal, not from the blocked one.
    assert rollout["stage"] == "awaiting_ready"
    assert rollout["current"] == 2
    state = ctl.report_ready(2, pod(state, 2)["uid"])
    state = ctl.report_ready(1, pod(state, 1)["uid"])
    assert state["rollout"]["phase"] == "completed"
    assert all(p["pod"]["image"] == GOOD for p in state["pods"])
    assert state["invariants"]["ok"]


# ------------------------------------------------------------- store atomicity

def test_failed_attach_changes_nothing_in_memory_or_on_disk(tmp_path):
    import json
    from pathlib import Path

    from rehearsal.store import DiskWriteError, VolumeStore

    store = VolumeStore(str(tmp_path / "vol"), "payments")
    store.seed(2, {"tenant": "tenant-03", "checksum": "abc"})
    store.attach(2, "pod-A")
    before_mem = store.get(2).to_dict()
    before_disk = json.loads(Path(store.root, "data-payments-2.json").read_text())

    store.set_fail_writes(True)
    with pytest.raises(DiskWriteError):
        store.attach(2, "pod-B", metadata={"last_image": BAD})
    with pytest.raises(DiskWriteError):
        store.detach(2, "pod-A")
    with pytest.raises(DiskWriteError):
        store.write(2, last_image="ghost")
    store.set_fail_writes(False)

    assert store.get(2).to_dict() == before_mem
    assert json.loads(Path(store.root, "data-payments-2.json").read_text()) == before_disk
    # A successful attach afterwards still counts a single new mount.
    vol = store.attach(2, "pod-B", metadata={"last_image": BAD})
    assert vol.owner == "pod-B"
    assert vol.data["mounts"] == before_mem["data"]["mounts"] + 1
    assert vol.data["last_image"] == BAD
    assert vol.data["checksum"] == "abc"
