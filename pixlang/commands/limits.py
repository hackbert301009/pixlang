"""Upper bound on the size of any one image or buffer a run may create, and on all live buffers together.

The limits are carried in a context variable that ``Executor.run`` sets, so
commands that allocate (RESIZE, PAD, ALLOC, ...) can check them without the
executor passing them through every signature. The executor also says which
buffers are alive, so a new array is checked against what the run already holds.
"""
from __future__ import annotations

import contextlib
import struct
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, Iterator, Optional, Tuple

import numpy as np

from .errors import CommandError

MIB = 1024 * 1024


MAX_KERNEL_SIDE = 255
MAX_ITERATIONS = 1000
TEXT_FACTOR = 2         # a C header spends 4 to 6 characters per byte of pixels; twice the per-array limit leaves room for every format
MAX_BLOBS = 10_000      # the per-blob Python loop costs ~10 us each and builds one dict or array per blob


@dataclass(frozen=True)
class ArrayLimits:
    max_pixels: int = 64_000_000
    max_bytes: int = 512 * MIB
    max_total_bytes: int = 2048 * MIB      # every live buffer and temporary of the run together
    max_text_bytes: Optional[int] = None   # a text file a command generates from an image; None: twice max_bytes

    def export_limit(self) -> int:
        """Largest generated text file, in bytes."""
        return self.max_bytes * TEXT_FACTOR if self.max_text_bytes is None else self.max_text_bytes


DEFAULT_LIMITS = ArrayLimits()

_current: ContextVar[ArrayLimits] = ContextVar("pixlang_array_limits", default=DEFAULT_LIMITS)

# The executor's view of what the run holds: id of the owning array -> its bytes.
LiveBuffers = Callable[[], Dict[int, int]]
_live: ContextVar[Optional[LiveBuffers]] = ContextVar("pixlang_live_buffers", default=None)

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_JPEG_NO_SIZE_MARKERS = {0xC4, 0xC8, 0xCC}          # DHT, JPG, DAC share the SOF range
_JPEG_HEADER_SCAN_BYTES = 64 * 1024


@contextlib.contextmanager
def enforce(limits: ArrayLimits, live: Optional[LiveBuffers] = None) -> Iterator[None]:
    token = _current.set(limits)
    live_token = _live.set(live)
    try:
        yield
    finally:
        _live.reset(live_token)
        _current.reset(token)


def _size_text(nbytes: int) -> str:
    return f"{nbytes / MIB:,.0f} MiB" if nbytes >= MIB else f"{nbytes / 1024:,.0f} KiB"


def owner_of(array: np.ndarray) -> np.ndarray:
    """The array that owns the memory *array* is a view of."""
    while isinstance(array.base, np.ndarray):
        array = array.base
    return array


def check_live(cmd: str, nbytes: int, operands: Iterable[object] = ()) -> None:
    """Raise when *nbytes* more, next to the live buffers and *operands*, pass the run's total.

    ``operands`` are arrays an operation reads while it makes its result; the
    ones the run does not already hold (temporaries) still take memory.
    """
    limits = _current.get()
    live = _live.get()
    held = dict(live()) if live is not None else {}
    for operand in operands:
        if isinstance(operand, np.ndarray):
            owner = owner_of(operand)
            held.setdefault(id(owner), owner.nbytes)
    total = sum(held.values()) + int(nbytes)
    if total > limits.max_total_bytes:
        raise CommandError(
            cmd, f"the live buffers would hold {_size_text(total)}, more than the limit of "
                 f"{_size_text(limits.max_total_bytes)} per run; FREE buffers you no longer need")


def check_result(cmd: str, count: int, itemsize: int, operands: Iterable[object] = ()) -> None:
    """Check an array of *count* values made from *operands* against both the per-array and the run limits."""
    check_elements(cmd, "the result", count, itemsize)
    check_live(cmd, int(count) * int(itemsize), operands)


def check_array(cmd: str, height: int, width: int, channels: int = 1, itemsize: int = 1) -> None:
    """Raise ``ValueError`` when an array of this shape would exceed the limits."""
    limits = _current.get()
    pixels = int(height) * int(width)
    nbytes = pixels * int(channels) * int(itemsize)
    if pixels > limits.max_pixels or nbytes > limits.max_bytes:
        raise CommandError(
            cmd, f"a {int(width)}x{int(height)} image ({pixels / 1e6:.1f} Mpx, "
                 f"{nbytes / MIB:.0f} MiB) exceeds the limit of {limits.max_pixels / 1e6:g} Mpx / "
                 f"{limits.max_bytes // MIB} MiB per image")
    check_live(cmd, nbytes)


def kernel_limit(image) -> int:
    """Largest kernel side a filter may use on *image*: ``min(255, 2*max(height, width)+1)``.

    A kernel twice the image already averages over everything; beyond it the
    cost grows with the kernel while the result no longer changes, and the
    native call cannot be interrupted.
    """
    height, width = image.shape[:2]
    return min(MAX_KERNEL_SIDE, 2 * max(height, width) + 1)


def check_kernel(cmd: str, side: int, image, what: str = "kernel size") -> None:
    limit = kernel_limit(image)
    if side > limit:
        height, width = image.shape[:2]
        raise CommandError(
            cmd, f"{what} {side} is too large for a {width}x{height} image (limit {limit} = "
                 f"min({MAX_KERNEL_SIDE}, 2*max(width, height)+1)); use a smaller value")


def check_iterations(cmd: str, iterations: int) -> None:
    if iterations > MAX_ITERATIONS:
        raise CommandError(cmd, f"iterations {iterations} is more than the limit of {MAX_ITERATIONS}")


def check_blob_count(cmd: str, count: int) -> None:
    if count > MAX_BLOBS:
        raise CommandError(
            cmd, f"{count} blobs is more than the limit of {MAX_BLOBS}; threshold the image "
                 f"first or raise min_area so noise is not counted as blobs")


def check_elements(cmd: str, what: str, count: int, itemsize: int) -> None:
    """Raise when *count* elements of *itemsize* bytes would exceed the per-array limits."""
    limits = _current.get()
    nbytes = int(count) * int(itemsize)
    if count > limits.max_pixels or nbytes > limits.max_bytes:
        raise CommandError(
            cmd, f"{what} would hold {int(count):,} values ({nbytes / MIB:,.0f} MiB), more than the "
                 f"limit of {limits.max_pixels:,} values / {limits.max_bytes // MIB} MiB per array")


def check_text_output(cmd: str, what: str, nbytes: int) -> None:
    """Raise when generated text of *nbytes* (*what* says what it is) would pass the output limit."""
    limit = _current.get().export_limit()
    if nbytes > limit:
        raise CommandError(
            cmd, f"{what} would be {_size_text(nbytes)} of text, more than the limit of "
                 f"{_size_text(limit)}; use a smaller image, or SAVE_RAW for the bytes themselves")


def check_image_file(cmd: str, path: str) -> None:
    """Reject an oversized image from its header, before the decoder allocates it."""
    size = read_image_size(path)
    if size is not None:
        check_array(cmd, size[1], size[0])


def read_image_size(path: str) -> Optional[Tuple[int, int]]:
    """``(width, height)`` from the file header of a PNG, JPEG, GIF or BMP, else ``None``."""
    try:
        with open(path, "rb") as f:
            head = f.read(32)
            if head.startswith(_PNG_SIGNATURE) and head[12:16] == b"IHDR":
                return struct.unpack(">II", head[16:24])
            if head[:6] in (b"GIF87a", b"GIF89a"):
                return struct.unpack("<HH", head[6:10])
            if head[:2] == b"BM":
                w, h = struct.unpack("<ii", head[18:26])
                return w, abs(h)
            if head[:2] == b"\xff\xd8":
                return _jpeg_size(head + f.read(_JPEG_HEADER_SCAN_BYTES))
    except (OSError, ValueError, struct.error):   # ValueError: a NUL in the name
        pass
    return None


def _jpeg_size(data: bytes) -> Optional[Tuple[int, int]]:
    i = 2
    while i + 9 < len(data):
        if data[i] != 0xFF:
            i += 1
            continue
        marker = data[i + 1]
        if marker == 0xFF:
            i += 1
        elif marker in (0x01, *range(0xD0, 0xDA)):
            i += 2
        elif 0xC0 <= marker <= 0xCF and marker not in _JPEG_NO_SIZE_MARKERS:
            h, w = struct.unpack(">HH", data[i + 5:i + 9])
            return w, h
        else:
            i += 2 + struct.unpack(">H", data[i + 2:i + 4])[0]
    return None
