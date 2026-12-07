from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from soca.asr.qwen_artifacts import QWEN_RELEASE_ARTIFACT
from soca.asr.qwen_readiness import QwenReadinessState, inspect_qwen_readiness
from soca.asr.qwen_store import ArtifactInspection, ArtifactState


def _runtime(tmp_path: Path):
    root = tmp_path / "runtime"
    python = root / ".venv" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.touch()
    lock = root / "uv.lock"
    lock.write_text("locked", encoding="utf-8")
    digest = hashlib.sha256(lock.read_bytes()).hexdigest()
    receipt = root / ".runtime-receipt.json"
    receipt.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "python": "3.11.14",
                "uv": "0.11.16",
                "lock_sha256": digest,
                "soca_wheel_sha256": "a" * 64,
                "environment": str(root / ".venv"),
            }
        ),
        encoding="utf-8",
    )
    receipt.chmod(0o600)
    return root, replace(QWEN_RELEASE_ARTIFACT, runtime_lock_digest=digest)


def test_static_readiness_reports_unsupported_without_loading_model(tmp_path: Path) -> None:
    before = set(sys.modules)

    result = inspect_qwen_readiness(
        QWEN_RELEASE_ARTIFACT,
        store_root=tmp_path / "store",
        runtime_root=tmp_path / "runtime",
        system="Linux",
        machine="x86_64",
    )

    assert result.state is QwenReadinessState.UNSUPPORTED
    assert result.no_fallback_attempted is True
    assert "qwen_asr" not in set(sys.modules) - before


def test_static_readiness_distinguishes_missing_and_invalid_runtime(tmp_path: Path) -> None:
    runtime, spec = _runtime(tmp_path)
    missing = inspect_qwen_readiness(
        spec,
        store_root=tmp_path / "store",
        runtime_root=runtime,
        system="Darwin",
        machine="arm64",
    )
    assert missing.state is QwenReadinessState.MISSING

    (runtime / ".runtime-receipt.json").chmod(0o644)
    invalid = inspect_qwen_readiness(
        spec,
        store_root=tmp_path / "store",
        runtime_root=runtime,
        system="Darwin",
        machine="arm64",
    )
    assert invalid.state is QwenReadinessState.INVALID
    assert "private" in invalid.detail


def test_runtime_receipt_survives_a_relocated_checkout(tmp_path: Path) -> None:
    """Moving the checkout must not invalidate an unchanged worker runtime.

    The receipt recorded the absolute `.venv` path at provisioning time. Moving
    the repository — observed on 2026-12-07 when the checkout moved from an
    internal volume to an external one — changed that string while the lock
    digest, the interpreter and every resident package stayed identical. The
    readiness probe reported `invalid` for fourteen weeks on the default voice
    profile for a reason that has nothing to do with the runtime's contents.

    `missing` is the pass condition: it proves the runtime check was cleared and
    only the absent artifact remains.
    """
    runtime, spec = _runtime(tmp_path)
    receipt_path = runtime / ".runtime-receipt.json"
    payload = json.loads(receipt_path.read_text(encoding="utf-8"))
    payload["environment"] = "/previous/volume/runtime/.venv"
    receipt_path.write_text(json.dumps(payload), encoding="utf-8")
    receipt_path.chmod(0o600)

    result = inspect_qwen_readiness(
        spec,
        store_root=tmp_path / "store",
        runtime_root=runtime,
        system="Darwin",
        machine="arm64",
    )

    assert result.state is QwenReadinessState.MISSING


def test_runtime_lock_drift_remains_invalid_after_a_relocation(tmp_path: Path) -> None:
    """The negative control for the test above.

    Dropping the path comparison must not widen what the probe accepts. A lock
    that no longer matches its recorded digest is still a content mismatch and
    stays terminal.
    """
    runtime, spec = _runtime(tmp_path)
    receipt_path = runtime / ".runtime-receipt.json"
    payload = json.loads(receipt_path.read_text(encoding="utf-8"))
    payload["environment"] = "/previous/volume/runtime/.venv"
    receipt_path.write_text(json.dumps(payload), encoding="utf-8")
    receipt_path.chmod(0o600)
    (runtime / "uv.lock").write_text("relocked", encoding="utf-8")

    result = inspect_qwen_readiness(
        spec,
        store_root=tmp_path / "store",
        runtime_root=runtime,
        system="Darwin",
        machine="arm64",
    )

    assert result.state is QwenReadinessState.INVALID
    assert "identity" in result.detail


@pytest.mark.parametrize(
    ("artifact_state", "expected"),
    [
        (ArtifactState.PROVISIONED, QwenReadinessState.PROVISIONED),
        (ArtifactState.INVALID, QwenReadinessState.INVALID),
    ],
)
def test_static_readiness_maps_artifact_state(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    artifact_state: ArtifactState,
    expected: QwenReadinessState,
) -> None:
    runtime, spec = _runtime(tmp_path)

    class FakeStore:
        def __init__(self, root: Path) -> None:
            self.root = root

        def inspect(self, selected):
            return ArtifactInspection(
                selected.key,
                artifact_state,
                selected.model_path(self.root),
                "fixture detail",
            )

    monkeypatch.setattr("soca.asr.qwen_readiness.QwenArtifactStore", FakeStore)
    result = inspect_qwen_readiness(
        spec,
        store_root=tmp_path / "store",
        runtime_root=runtime,
        system="Darwin",
        machine="arm64",
    )

    assert result.state is expected
    if expected is QwenReadinessState.PROVISIONED:
        assert "service stopped" in result.detail
