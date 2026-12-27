"""Check files and replace them atomically using the Python standard library."""

from __future__ import annotations

import hashlib
import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import BinaryIO


def Sha256(source: Path | BinaryIO) -> str:
    """Hash a file or the remaining bytes of a caller's binary stream.

    Args:
        source: Path to open or a stream already positioned at the first byte
            to hash. A supplied stream remains open at the end of the data.

    Returns:
        The hexadecimal SHA-256 digest.

    Raises:
        OSError: If the file cannot be opened or read.
    """
    # Open a path here, but leave a caller's stream open so the caller can rewind it and
    # load the same bytes.
    digest_ = hashlib.sha256()
    stream_context_ = source.open("rb") if isinstance(source, Path) else nullcontext(source)

    with stream_context_ as stream_:
        # Read 1 MiB chunks to bound memory use for large checkpoints and exported graphs.
        while chunk_ := stream_.read(1024 * 1024):
            digest_.update(chunk_)

    return digest_.hexdigest()


@contextmanager
def Atomic_write(path: Path) -> Iterator[BinaryIO]:
    """Yield a stream whose content replaces ``path`` only if the block succeeds.

    If the block raises, ``path`` keeps its old content and the temporary file is removed.

    Args:
        path: Destination file. Missing parent folders are created.

    Yields:
        A binary stream opened for writing and reading.

    Raises:
        IsADirectoryError: If the destination is a directory.
    """
    # Raise before creating a temporary file, so that a caller writing weights and sidecar
    # together fails before writing either.
    if path.is_dir():
        raise IsADirectoryError(path)

    # Create missing parent folders before creating the temporary file in them.
    path.parent.mkdir(parents=True, exist_ok=True)

    # Create the temporary file in the destination folder. A rename is atomic only within
    # one file system, and the same folder guarantees that. The leading dot hides the
    # file from ordinary listings.
    descriptor_, temporary_name_ = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary_ = Path(temporary_name_)

    try:
        # Open in "w+b" mode so the caller can read the written bytes back, for a digest.
        with os.fdopen(descriptor_, "w+b") as stream_:
            yield stream_

            # Push the bytes to disk before the rename. Otherwise a crash after the rename
            # could leave the destination name pointing at incomplete data.
            stream_.flush()
            os.fsync(stream_.fileno())

        # Replace the destination in one step. Readers see the old file or the new one.
        temporary_.replace(path)

        # Sync the folder so that the rename itself survives a crash. Only POSIX systems
        # can open a folder this way. Windows has no O_DIRECTORY and skips this step.
        if hasattr(os, "O_DIRECTORY"):
            directory_fd_ = os.open(path.parent, os.O_DIRECTORY)
            try:
                os.fsync(directory_fd_)
            finally:
                os.close(directory_fd_)
    finally:
        # After a failure this removes the partial file. After a success the temporary
        # name no longer exists, and missing_ok makes the call a no-op.
        temporary_.unlink(missing_ok=True)


def Verify_file(source: Path | BinaryIO, expected_sha256: str, size: int | None = None) -> None:
    """Verify a file or a seekable binary stream and rewind it for reading.

    Args:
        source: File to open or a stream controlled by the caller.
        expected_sha256: SHA-256 of the entire file.
        size: Expected size in bytes, when known.

    Raises:
        ValueError: The size or digest differs from the expected value.
    """
    # Verify the same descriptor that the caller will load, even after a rename.
    stream_context_ = source.open("rb") if isinstance(source, Path) else nullcontext(source)

    with stream_context_ as stream_:
        # Name the stream in error messages. A BytesIO has no name.
        name_ = getattr(stream_, "name", "binary stream")

        # Check the size first. Seeking to the end is cheaper than hashing the whole file.
        if size is not None:
            actual_size_ = stream_.seek(0, os.SEEK_END)
            if actual_size_ != size:
                raise ValueError(f"Unexpected size for {name_}. Expected {size} bytes.")

        # Hash from the first byte.
        stream_.seek(0)
        if Sha256(stream_) != expected_sha256:
            raise ValueError(f"SHA-256 mismatch for {name_}.")

        # Rewind, so that the caller loads the verified bytes from the start.
        stream_.seek(0)
