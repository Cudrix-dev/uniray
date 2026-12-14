"""Platform-neutral OptiX prebuilt manifest and installation diagnostics."""

from __future__ import annotations

import json
import platform
from pathlib import Path

import pytest

from uniray import cli
from uniray.backends.optix import native


def _manifest() -> dict[str, object]:
    return {
        "format_version": 1,
        "platform": "linux",
        "architecture": platform.machine(),
        "source_hash": native.native_source_hash(),
        "core_library": native._CORE_NAME,
        "ptx": native._PTX_NAME,
        "gpu_architectures": ["sm_89", "compute_75"],
    }


def test_prebuilt_manifest_checks_platform_source_and_files(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(native, "_PREBUILT_DIR", tmp_path)
    manifest = _manifest()
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert "missing" in native._prebuilt_compatibility(manifest)
    (tmp_path / native._CORE_NAME).write_bytes(b"core")
    (tmp_path / native._PTX_NAME).write_bytes(b"ptx")
    loaded, error = native._read_prebuilt_manifest()
    assert error == ""
    assert native._prebuilt_compatibility(loaded) == ""
    manifest["source_hash"] = "different"
    assert "source_hash" in native._prebuilt_compatibility(manifest)
    manifest["source_hash"] = native.native_source_hash()
    manifest["architecture"] = "unsupported"
    assert "architecture" in native._prebuilt_compatibility(manifest)


def test_info_includes_optix_without_building(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(native, "_LOAD_INFO", {})

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("uniray info must not compile OptiX")

    monkeypatch.setattr(native, "ensure_optix_core", forbidden)
    assert cli.main(["info"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["optix"]["loaded"] == {}
    assert Path(report["optix"]["cache_directory"]).is_absolute()
    assert "prebuilt_compatibility" in report["optix"]
