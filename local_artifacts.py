"""Publish complete local text exports atomically without replacing a file."""

from contextlib import contextmanager
import errno
import os
from pathlib import Path
from tempfile import mkstemp
from typing import Iterator, TextIO


@contextmanager
def atomic_text_output(path: Path, *, encoding: str, newline: str | None = None) -> Iterator[TextIO]:
    """Write a private same-directory temporary file, then publish by hard link.

    A killed writer can leave a hidden .tmp file, never a partially written
    final export. The final link also refuses a destination created by another
    process while this export was being written. Unsupported filesystems must
    use a local export followed by a separate copy; there is no unsafe fallback.
    """
    path = Path(path)
    if path.exists() or path.is_symlink():
        raise FileExistsError(errno.EEXIST, "Output already exists", str(path))
    descriptor, name = mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding=encoding, newline=newline) as stream:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, path)
        except OSError as error:
            if error.errno in {errno.ENOTSUP, errno.EOPNOTSUPP, errno.EPERM, errno.EXDEV, errno.ENOSYS}:
                raise OSError(
                    error.errno,
                    "This destination cannot publish an export using an atomic hard link. "
                    "Export to a local disk first, then copy the completed file to this destination.",
                    str(path),
                ) from error
            raise
    finally:
        temporary.unlink(missing_ok=True)
