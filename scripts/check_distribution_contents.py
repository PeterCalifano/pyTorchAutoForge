"""Inspect public distribution member names without reading private configuration.

Example:
    ``python scripts/check_distribution_contents.py dist/*.whl dist/*.tar.gz``
    checks both artifact types and prints their checksums and marker counts.
"""

from __future__ import annotations

import argparse
import json
import sys
import tarfile
import zipfile
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath

# Make the source package available when invoked directly before a wheel is installed.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pyTorchAutoForge._file_io import Sha256

PRIVATE_CONFIG = "pyTorchAutoForge/api/telegram/bot_token_private.json"
TYPING_MARKER = "pyTorchAutoForge/py.typed"
WORK_IN_PROGRESS_SUFFIX = ".wip"


@dataclass(frozen=True)
class DistributionInspection:
    """Record public artifact provenance after checking member names only.

    Attributes:
        artifact: Absolute path of the artifact.
        sha256: SHA-256 hex digest of the artifact file.
        members: Number of members in the archive.
        typing_markers: Number of ``py.typed`` markers in the package.

    Example:
        >>> DistributionInspection('package.whl', 'digest', 3, 1).typing_markers
        1
    """

    artifact: str
    sha256: str
    members: int
    typing_markers: int


def Inspect_distribution(path: Path) -> DistributionInspection:
    """Reject a private configuration or `.wip` member, or a missing/duplicate PEP561 marker.

    Args:
        path: A built wheel or gzip-compressed source distribution.

    Returns:
        Artifact checksum and member/marker counts; member contents are not decoded.

    Raises:
        ValueError: Artifact type, private-path or work-in-progress exclusion, or marker
            contract fails.

    Example:
        The artifact regression builds inert wheel/sdist fixtures, verifies valid
        public members, and rejects the exact forbidden name in either archive.
    """
    # Read the member names only. The file name gives the archive type.
    if path.suffix == ".whl":
        with zipfile.ZipFile(path) as archive_:
            names_ = archive_.namelist()
    elif path.name.endswith(".tar.gz"):
        with tarfile.open(path, "r:gz") as archive_:
            names_ = archive_.getnames()
    else:
        raise ValueError("Expected a .whl or .tar.gz distribution")

    # Cut each name to its path from the package folder on, so that the checks below see
    # the same names in a wheel and in a source distribution, which adds a top folder.
    package_names_: list[str] = []
    for name_ in names_:
        parts_ = PurePosixPath(name_).parts
        if "pyTorchAutoForge" in parts_:
            start_ = parts_.index("pyTorchAutoForge")
            package_names_.append(PurePosixPath(*parts_[start_:]).as_posix())

    # Reject the private configuration and any work-in-progress file.
    if PRIVATE_CONFIG in package_names_:
        raise ValueError(
            f"Public distribution contains private configuration path: {PRIVATE_CONFIG}"
        )
    work_in_progress_ = sorted(name_ for name_ in names_ if name_.endswith(WORK_IN_PROGRESS_SUFFIX))
    if work_in_progress_:
        raise ValueError(
            f"Public distribution contains work-in-progress files: {work_in_progress_}"
        )

    # Require exactly one PEP 561 typing marker.
    markers_ = package_names_.count(TYPING_MARKER)
    if markers_ != 1:
        raise ValueError("Public distribution must contain exactly one py.typed marker")

    return DistributionInspection(str(path.resolve()), Sha256(path), len(names_), markers_)


def main(arguments: Sequence[str] | None = None) -> None:
    """Validate actual build artifacts and emit a compact JSON receipt.

    Args:
        arguments: Command-line arguments. None reads ``sys.argv``.

    Raises:
        ValueError: If an artifact fails a check.

    Example:
        ``python scripts/check_distribution_contents.py --help`` shows usage.
    """
    parser_ = argparse.ArgumentParser(description=__doc__)
    parser_.add_argument("artifacts", nargs="+", type=Path)
    parsed_ = parser_.parse_args(arguments)
    print(json.dumps([asdict(Inspect_distribution(path)) for path in parsed_.artifacts], indent=2))


if __name__ == "__main__":
    main()
