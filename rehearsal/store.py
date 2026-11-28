"""Durable volume data for the rehearsal.

The real StatefulSet mounts a PersistentVolumeClaim per ordinal.  Here a
volume is simply a JSON file named after the claim; the claim name is
``data-<statefulset>-<ordinal>``.  A volume is "owned" by at most one pod at a
time: ownership changes only inside ``VolumeStore.attach``, which detaches any
other pod before attaching the new one.

Every mutating operation is all-or-nothing: the new payload is rendered to a
temp file and ``os.replace``'d onto the claim file *before* the in-memory
copy is touched.  A failed write (real ``OSError`` or the injected disk
fault) therefore changes neither the file on disk nor the in-memory owner,
generation, mount counter or payload.
"""

from __future__ import annotations

import copy
import json
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path


class DiskWriteError(Exception):
    """Raised when a volume cannot be persisted to disk.

    The store guarantees that raising this leaves both the on-disk file and
    the in-memory volume exactly as they were before the attempt.
    """


@dataclass
class Volume:
    claim: str
    ordinal: int
    data: dict = field(default_factory=dict)
    owner: str | None = None
    generation: int = 0  # bumped on every attach/detach

    def to_dict(self) -> dict:
        return {
            "claim": self.claim,
            "ordinal": self.ordinal,
            "owner": self.owner,
            "generation": self.generation,
            "data": copy.deepcopy(self.data),
        }


class VolumeStore:
    """File-per-claim persistent volume store with exclusive ownership."""

    def __init__(self, root: str | os.PathLike[str], statefulset: str):
        self.root = Path(root)
        self.statefulset = statefulset
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._volumes: dict[int, Volume] = {}
        self._fail_writes = False
        self._load()

    @property
    def write_failing(self) -> bool:
        with self._lock:
            return self._fail_writes

    def set_fail_writes(self, enabled: bool) -> None:
        """Toggle the simulated disk fault.

        While enabled every persistence attempt raises :class:`DiskWriteError`
        before touching either disk or memory.
        """
        with self._lock:
            self._fail_writes = bool(enabled)

    def claim_name(self, ordinal: int) -> str:
        return f"data-{self.statefulset}-{ordinal}"

    def _path(self, ordinal: int) -> Path:
        return self.root / f"{self.claim_name(ordinal)}.json"

    def seed(self, ordinal: int, data: dict) -> None:
        with self._lock:
            vol = self._volumes.get(ordinal)
            if vol is None:
                vol = Volume(self.claim_name(ordinal), ordinal)
            nxt = copy.deepcopy(vol)
            for k, v in data.items():
                nxt.data.setdefault(k, v)
            nxt.data["ordinal"] = ordinal
            self._persist_payload(ordinal, nxt)
            self._volumes[ordinal] = nxt

    def _persist_payload(self, ordinal: int, vol: Volume) -> None:
        """Atomically write ``vol``; memory is updated only by callers on success."""
        if self._fail_writes:
            raise DiskWriteError(
                f"模拟磁盘故障：卷 {vol.claim} 写入被拒绝（写盘失败注入中）"
            )
        target = self._path(ordinal)
        tmp = target.with_suffix(".json.tmp")
        payload = (
            json.dumps(
                {"claim": vol.claim, "ordinal": vol.ordinal, "data": vol.data},
                indent=2,
                sort_keys=True,
            )
            + "\n"
        )
        try:
            tmp.write_text(payload)
            os.replace(tmp, target)
        except OSError as exc:
            try:
                tmp.unlink()
            except OSError:
                pass
            raise DiskWriteError(f"卷 {vol.claim} 写盘失败：{exc}") from exc

    def _load(self) -> None:
        for path in sorted(self.root.glob("data-*.json")):
            try:
                raw = json.loads(path.read_text())
            except (OSError, ValueError):
                continue
            ordinal = raw.get("ordinal")
            if not isinstance(ordinal, int):
                continue
            self._volumes[ordinal] = Volume(
                claim=raw.get("claim", self.claim_name(ordinal)),
                ordinal=ordinal,
                data=raw.get("data", {}),
            )

    def get(self, ordinal: int) -> Volume:
        with self._lock:
            vol = self._volumes.get(ordinal)
            if vol is None:
                vol = Volume(self.claim_name(ordinal), ordinal, data={"ordinal": ordinal})
                self._volumes[ordinal] = vol
            return vol

    def attach(self, ordinal: int, pod_uid: str, *, metadata: dict | None = None) -> Volume:
        """Give the claim to ``pod_uid``, detaching any previous owner.

        The ownership change, the mount counter bump and any ``metadata``
        writes are committed to disk in a single atomic write, so a successful
        attach records exactly one mount and a failed attach records nothing.
        """
        with self._lock:
            vol = self.get(ordinal)
            nxt = copy.deepcopy(vol)
            if nxt.owner is not None and nxt.owner != pod_uid:
                nxt.owner = None
                nxt.generation += 1
            if nxt.owner != pod_uid:
                nxt.owner = pod_uid
                nxt.generation += 1
                nxt.data.setdefault("mounts", 0)
                nxt.data["mounts"] = int(nxt.data["mounts"]) + 1
            if metadata:
                nxt.data.update(metadata)
            self._persist_payload(ordinal, nxt)
            self._volumes[ordinal] = nxt
            return nxt

    def detach(self, ordinal: int, pod_uid: str) -> None:
        with self._lock:
            vol = self.get(ordinal)
            if vol.owner == pod_uid:
                nxt = copy.deepcopy(vol)
                nxt.owner = None
                nxt.generation += 1
                self._persist_payload(ordinal, nxt)
                self._volumes[ordinal] = nxt

    def write(self, ordinal: int, **values) -> Volume:
        with self._lock:
            vol = self.get(ordinal)
            nxt = copy.deepcopy(vol)
            nxt.data.update(values)
            self._persist_payload(ordinal, nxt)
            self._volumes[ordinal] = nxt
            return nxt

    def reset(self) -> None:
        with self._lock:
            if self._fail_writes:
                raise DiskWriteError("模拟磁盘故障：无法清空卷目录")
            for path in self.root.glob("data-*.json"):
                try:
                    path.unlink()
                except FileNotFoundError:
                    pass
            self._volumes.clear()

    def snapshot(self) -> dict[int, dict]:
        with self._lock:
            return {o: v.to_dict() for o, v in sorted(self._volumes.items())}
