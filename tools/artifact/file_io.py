"""Keep large offline transfers from retaining whole artifacts in Linux's page cache."""

from __future__ import annotations

import os
import threading

IO_CHUNK_BYTES = 8 * 1024 * 1024
WRITEBACK_BYTES = 64 * 1024 * 1024
_PAGE_BYTES = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 4096
BINARY_RDONLY = os.O_RDONLY | getattr(os, "O_BINARY", 0)
_IO_LOCK = threading.RLock()


def pread(fd: int, count: int, offset: int) -> bytes:
    """Positioned binary read portable across POSIX and Windows."""
    if hasattr(os, "pread"):
        return os.pread(fd, count, offset)
    with _IO_LOCK:
        os.lseek(fd, offset, os.SEEK_SET)
        chunks: list[bytes] = []
        remaining = count
        while remaining > 0:
            chunk = os.read(fd, remaining)
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)


def pread_into(fd: int, buf: bytearray | memoryview, offset: int) -> int:
    """Positioned read into a preallocated buffer, portable across POSIX and Windows."""
    if hasattr(os, "preadv"):
        return os.preadv(fd, [buf], offset)
    view = memoryview(buf).cast("B")
    total = len(view)
    done = 0
    with _IO_LOCK:
        os.lseek(fd, offset, os.SEEK_SET)
        while done < total:
            chunk = os.read(fd, total - done)
            if not chunk:
                break
            n = len(chunk)
            view[done : done + n] = chunk
            done += n
    return done


def pwrite(fd: int, data: bytes | bytearray | memoryview, offset: int) -> int:
    """Positioned binary write portable across POSIX and Windows."""
    if hasattr(os, "pwrite"):
        return os.pwrite(fd, data, offset)
    with _IO_LOCK:
        os.lseek(fd, offset, os.SEEK_SET)
        return os.write(fd, data)


def discard_cached_pages(fd: int, offset: int = 0, count: int | None = None) -> None:
    if not hasattr(os, "posix_fadvise"):
        return
    if count is None:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    elif count > 0:
        begin = offset // _PAGE_BYTES * _PAGE_BYTES
        end = (offset + count + _PAGE_BYTES - 1) // _PAGE_BYTES * _PAGE_BYTES
        os.posix_fadvise(fd, begin, end - begin, os.POSIX_FADV_DONTNEED)


class Writeback:
    """Bound dirty output across all open shards; release clean pages after writeback."""

    def __init__(self) -> None:
        self._bytes = 0
        self._fds: set[int] = set()

    def written(self, fd: int, count: int) -> None:
        self._fds.add(fd)
        self._bytes += count
        if self._bytes >= WRITEBACK_BYTES:
            self.flush()

    def flush(self) -> None:
        sync_fn = os.fdatasync if hasattr(os, "fdatasync") else os.fsync
        for fd in self._fds:
            sync_fn(fd)
            discard_cached_pages(fd)
        self._fds.clear()
        self._bytes = 0
