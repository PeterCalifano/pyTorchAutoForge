"""Public wheels/sdists must exclude private configuration even when present."""

import io
import tarfile
import zipfile

import pytest

from scripts.check_distribution_contents import (
    PRIVATE_CONFIG,
    TYPING_MARKER,
    Inspect_distribution,
)


@pytest.mark.parametrize("kind", ["wheel", "sdist"])
@pytest.mark.parametrize("private", [False, True])
def test_wheel_check_rejects_a_private_config_file(tmp_path, kind, private):
    # A minimal package: the typing marker and one module, plus the private name when asked.
    files = {TYPING_MARKER: b"", "pyTorchAutoForge/__init__.py": b'"""Fixture."""\n'}
    if private:
        files[PRIVATE_CONFIG] = b"inert test placeholder; no original private file is accessed"
    if kind == "wheel":
        path = tmp_path / "fixture-py3-none-any.whl"
        with zipfile.ZipFile(path, "w") as archive:
            for name, data in files.items():
                archive.writestr(name, data)
    else:
        # A source distribution puts the package under a top folder.
        path = tmp_path / "fixture.tar.gz"
        with tarfile.open(path, "w:gz") as archive:
            for name, data in files.items():
                member = tarfile.TarInfo("fixture/" + name)
                member.size = len(data)
                archive.addfile(member, io.BytesIO(data))
    if private:
        with pytest.raises(ValueError, match="private configuration path"):
            Inspect_distribution(path)
    else:
        receipt = Inspect_distribution(path)
        assert receipt.typing_markers == 1
        assert receipt.members == 2  # the marker and __init__.py
        assert len(receipt.sha256) == 64


def test_missing_typing_marker_rejects_incomplete_artifact(tmp_path):
    path = tmp_path / "fixture.whl"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("pyTorchAutoForge/__init__.py", b"")
    with pytest.raises(ValueError, match=r"exactly one py\.typed"):
        Inspect_distribution(path)
