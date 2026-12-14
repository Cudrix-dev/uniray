"""Platform-neutral tests for Metal installation and diagnostics."""

from __future__ import annotations

import json
import platform
import sys
from pathlib import Path

import pytest

from uniray import cli
from uniray.backends.metal import native


def test_user_cache_override(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("UNIRAY_CACHE_DIR", str(tmp_path / "cache"))
    assert native._cache_root() == (tmp_path / "cache").resolve()


def test_default_cache_does_not_depend_on_cwd(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.delenv("UNIRAY_CACHE_DIR", raising=False)
    monkeypatch.delenv("UNIRAY_BUILD_DIR", raising=False)
    monkeypatch.chdir(tmp_path)
    expected = (
        tmp_path / "Library" / "Caches" / "uniray"
        if sys.platform == "darwin"
        else tmp_path / ".cache" / "uniray"
    )
    assert native._cache_root() == expected


def test_prebuilt_manifest_checks_python_torch_and_source(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(native, "_PREBUILT_DIR", tmp_path)
    extension = tmp_path / "uniray_metal_native.so"
    extension.write_bytes(b"test")
    (tmp_path / native._CORE_NAME).write_bytes(b"core")
    manifest = {
        "format_version": 2,
        "python_tag": native._python_tag(),
        "torch_version": "2.14.1",
        "platform": "darwin",
        "architecture": platform.machine(),
        "source_hash": native.native_source_hash(),
        "extension": extension.name,
        "core_library": native._CORE_NAME,
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    loaded, error = native._read_prebuilt_manifest()
    assert error == ""
    assert native._prebuilt_compatibility(loaded, "2.14.1") == ""
    assert "torch_version" in native._prebuilt_compatibility(loaded, "different")
    assert "python_tag" not in native._prebuilt_compatibility(loaded, "2.14.1")


def test_info_command_is_json_and_does_not_build(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(native, "_LOAD_INFO", {})
    assert cli.main(["info"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["uniray_version"] == "0.3.0"
    assert report["metal"]["loaded"] == {}
    assert Path(report["metal"]["cache_directory"]).is_absolute()


def test_compile_fails_closed_on_non_macos(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    assert cli.main(["compile"]) == 1
    assert "available only on macOS" in capsys.readouterr().err
