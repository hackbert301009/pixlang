"""Image and depth helpers shared by commands, the executor and plugins.

An image travels through a pipeline either as a bare ndarray or as a
"wrapped" dict ``{"_image": array, ...metadata}``; ``wrap`` / ``unwrap``
convert between the two and are what plugin authors should use.
"""
from __future__ import annotations

import functools
import os
import tempfile
from pathlib import Path
from typing import Iterable, Optional, Union

import cv2
import numpy as np

from .errors import CommandError

FLOAT_FORMATS = {".tif", ".tiff", ".exr", ".hdr", ".pfm"}
U16_FORMATS = {".png", ".tif", ".tiff", ".pgm", ".ppm", ".pnm", ".jp2"}
# Extensions worth offering in an "unsupported format" message; the build decides which encode
WRITE_CANDIDATES = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp", ".jp2",
                    ".ppm", ".pgm", ".pbm", ".exr", ".hdr", ".pfm", ".sr", ".ras")
CONTROL_LIMIT = 0x20     # characters below a space: tab, newline, carriage return, NUL, ...
NO_ALPHA_FORMATS = {".jpg", ".jpeg", ".jpe", ".ppm", ".pgm", ".pnm"}


def require_image(cmd: str, image):
    if image is None:
        raise RuntimeError(
            f"[{cmd}] No image loaded. Did you forget LOAD?"
        )


def wrap(image, meta: Optional[dict] = None) -> dict:
    """Wrap an ndarray in a thin dict so metadata can travel alongside it.

    Never mutates its input: a wrapped dict is shallow-copied.
    """
    if isinstance(image, dict):
        out = dict(image)
    else:
        out = {"_image": image}
    if meta:
        for k, v in meta.items():
            if k != "_image":
                out[k] = v
    return out


def unwrap(image):
    """Extract (ndarray, metadata_dict) from either a raw array or a wrapped dict."""
    if isinstance(image, dict):
        img = image["_image"]
        meta = {k: v for k, v in image.items() if k != "_image"}
        return img, meta
    return image, {}


def dtype_max(dtype) -> float:
    dtype = np.dtype(dtype)
    if dtype == np.bool_:
        return 1
    if np.issubdtype(dtype, np.integer):
        return np.iinfo(dtype).max
    return 1.0


def float_max(img: np.ndarray) -> float:
    """Assumed full-scale value of a float image: 1.0 if max <= 1 else 255.0."""
    if img.size == 0:
        return 1.0
    return 1.0 if float(np.nanmax(img)) <= 1.0 else 255.0


def value_max(img: np.ndarray) -> float:
    """Full-scale value of *img* (255, 65535, 1.0 or 255.0 for floats)."""
    if np.issubdtype(img.dtype, np.floating):
        return float_max(img)
    return dtype_max(img.dtype)


def cast(values: np.ndarray, dtype) -> np.ndarray:
    """Round/clip float values into *dtype* (saturating like OpenCV)."""
    dtype = np.dtype(dtype)
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        return np.clip(np.rint(values), info.min, info.max).astype(dtype)
    if dtype == np.bool_:
        return values > 0
    return np.asarray(values).astype(dtype)


def to_u8(img: np.ndarray) -> np.ndarray:
    """Scale any depth to uint8 by its convention (uint16 /257, float [0,1] *255)."""
    if img.dtype == np.uint8:
        return img
    if img.dtype == np.bool_:
        return img.astype(np.uint8) * 255
    if img.dtype == np.uint16:
        return ((img.astype(np.uint32) + 128) // 257).astype(np.uint8)
    if np.issubdtype(img.dtype, np.floating):
        scale = 255.0 if float_max(img) <= 1.0 else 1.0
        return cast(np.nan_to_num(img.astype(np.float64)) * scale, np.uint8)
    if np.issubdtype(img.dtype, np.integer):
        return cast(img.astype(np.float64), np.uint8)
    raise ValueError(f"Unsupported dtype {img.dtype}")


def to_float01(img: np.ndarray, scale: Optional[float] = None) -> np.ndarray:
    """Return float32 values in [0, 1] according to the depth convention.

    A caller that converts a picture piece by piece passes the *scale* of the
    whole picture: a float image's scale depends on its largest value, which a
    piece may not hold.
    """
    return (img.astype(np.float32) / np.float32(value_max(img) if scale is None else scale))


def from_float01(values: np.ndarray, like: np.ndarray, scale: Optional[float] = None) -> np.ndarray:
    """Inverse of to_float01 using *like*'s dtype/scale (or the whole picture's *scale*)."""
    values = np.clip(values, 0.0, 1.0)
    return cast(values * (value_max(like) if scale is None else scale), like.dtype)


def split_alpha(img: np.ndarray):
    """(colour part, alpha or None) for BGRA images; others pass through."""
    if img.ndim == 3 and img.shape[2] == 4:
        return img[:, :, :3], img[:, :, 3]
    return img, None


def merge_alpha(color: np.ndarray, alpha: Optional[np.ndarray]) -> np.ndarray:
    if alpha is None:
        return color
    if color.ndim == 2:
        color = np.stack([color] * 3, axis=-1)
    if alpha.dtype != color.dtype:
        alpha = from_float01(to_float01(alpha), color)
    return np.dstack([color, alpha])


def where(path: Union[str, os.PathLike[str]]) -> str:
    """The absolute form of *path*, with the current directory when *path* is relative.

    A bare file name in an error leaves the reader guessing which folder the run
    looked in, and that depends on where pixlang was started.
    """
    given = Path(path)
    absolute = Path(os.path.abspath(given))
    if given.is_absolute():
        text = repr(str(absolute))
    else:
        text = f"{str(absolute)!r}; relative paths start at the current directory {os.getcwd()!r}"
    return text + backslash_hint(path)


def backslash_hint(path: Union[str, os.PathLike[str]]) -> str:
    """A sentence for a path with a control character, which a Windows path in a string produces.

    The escapes for tab and newline turn a path such as C:, temp, new.png written with single
    backslashes into one with control characters; the error would otherwise show only a path
    that looks almost right.
    """
    if not any(ord(ch) < CONTROL_LIMIT for ch in os.fspath(path)):
        return ""
    return ("; the path contains a control character (a tab, newline or similar), which usually "
            "means a backslash path written in a string: use forward slashes, which work on "
            "Windows too, or double each backslash")


def unreadable_reason(path: Union[str, os.PathLike[str]]) -> str:
    """Why *path* could not be read as an image, with where it was looked for."""
    if Path(path).is_file():
        return f"the file exists but is not an image OpenCV can decode: {where(path)}"
    if Path(path).exists():
        return f"not a file: {where(path)}"
    return f"file does not exist: {where(path)}"


def read_image(path: Union[str, os.PathLike[str]],
               flags: int = cv2.IMREAD_UNCHANGED) -> Optional[np.ndarray]:
    """Decode an image file, or ``None`` when it is missing or not an image.

    Reads the bytes in Python and hands them to ``imdecode``: ``cv2.imread``
    takes the path through a C string and crashes the process on a name that
    is not valid UTF-8 (Python carries such bytes as lone surrogates). Callers
    keep their ``check_image_file`` size check in front of this.
    """
    try:
        data = np.fromfile(os.fspath(path), np.uint8)
    except (OSError, ValueError):
        return None
    if data.size == 0:
        return None
    return cv2.imdecode(data, flags)


def encode_image(ext: str, img: np.ndarray) -> Optional[bytes]:
    """The bytes of *img* in the format of *ext* (``".png"``), or ``None`` if it cannot be encoded."""
    try:
        ok, buf = cv2.imencode(ext, img)
    except cv2.error:
        return None
    return buf.tobytes() if ok else None


def write_bytes_atomic(path: Union[str, os.PathLike[str]], data: bytes) -> Path:
    """Write *data* so a reader never sees half a file: temp file in the same folder, then rename.

    The rename replaces a symlink at *path* instead of writing through it.
    """
    target = Path(path)
    handle, temp_name = tempfile.mkstemp(dir=target.parent, prefix=".pixlang.", suffix=".tmp")
    done = False
    try:
        with os.fdopen(handle, "wb") as out:
            out.write(data)
        os.replace(temp_name, target)
        done = True
    finally:
        if not done:
            Path(temp_name).unlink(missing_ok=True)
    return target


def write_text_atomic(path: Union[str, os.PathLike[str]], chunks: Iterable[str]) -> Path:
    """Write the text in *chunks* like :func:`write_bytes_atomic`, one chunk at a time.

    *chunks* is consumed lazily, so a generator can produce a file far larger than memory and stop
    (by raising) halfway: the temp file goes and the file at *path* stays as it was.
    """
    target = Path(path)
    handle, temp_name = tempfile.mkstemp(dir=target.parent, prefix=".pixlang.", suffix=".tmp")
    done = False
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as out:
            for chunk in chunks:
                out.write(chunk)
        os.replace(temp_name, target)
        done = True
    finally:
        if not done:
            Path(temp_name).unlink(missing_ok=True)
    return target


@functools.lru_cache(maxsize=1)
def supported_write_extensions() -> tuple:
    """The extensions of ``WRITE_CANDIDATES`` this OpenCV build can encode."""
    probe = np.zeros((2, 2), np.uint8)
    return tuple(ext for ext in WRITE_CANDIDATES if encode_image(ext, probe) is not None)


def make_parent_folder(cmd: str, path: Path) -> None:
    """Create the folder *path* goes into, naming the path (and the likely cause) when that fails."""
    try:
        if path.parent and not path.parent.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
    except (OSError, ValueError) as exc:
        reason = exc.strerror if isinstance(exc, OSError) and exc.strerror else exc
        raise OSError(f"[{cmd}] Cannot create the folder for {str(path)!r} ({reason})"
                      f"{backslash_hint(path)}") from None


def write_image(cmd: str, path: str, img: np.ndarray) -> Path:
    """imwrite with parent-dir creation, depth adaptation and clear errors."""
    p = Path(path)
    ext = p.suffix.lower()
    if not ext:
        raise CommandError(cmd, f"Output path {path!r} has no file extension "
                                f"(e.g. .png, .jpg, .tif).")
    out = img
    if out.dtype == np.bool_:
        out = out.astype(np.uint8) * 255
    elif np.issubdtype(out.dtype, np.floating):
        out = out.astype(np.float32) if ext in FLOAT_FORMATS else to_u8(out)
    elif out.dtype == np.uint16:
        if ext not in U16_FORMATS:
            out = to_u8(out)
    elif out.dtype != np.uint8:
        out = to_u8(out)
    if ext in NO_ALPHA_FORMATS and out.ndim == 3 and out.shape[2] == 4:
        out = out[:, :, :3]
    make_parent_folder(cmd, p)
    try:
        ok, buf = cv2.imencode(ext, out)
    except cv2.error as exc:
        if ext not in supported_write_extensions():
            raise CommandError(cmd, f"Cannot write {path!r}: {ext!r} is not an image format "
                                    f"OpenCV can write. Use one of: "
                                    f"{', '.join(supported_write_extensions())}") from None
        raise OSError(f"[{cmd}] Cannot write {path!r}: unsupported format "
                      f"or data ({str(exc).strip().splitlines()[-1]})") from None
    if not ok:
        raise OSError(f"[{cmd}] Failed to write: {path!r}")
    try:
        buf.tofile(os.fspath(p))     # imwrite would take the name through a C string
    except OSError as exc:
        raise OSError(f"[{cmd}] Failed to write: {path!r} ({exc.strerror or exc}); "
                      f"{where(path)}") from None
    return p


def to_display(img: np.ndarray, max_side: int) -> np.ndarray:
    """8-bit BGR(A) copy of *img* for PNG preview, downscaled to *max_side*.

    Unlike ``to_u8`` (fixed depth conventions, used when saving files), this
    stretches wide integers and floats outside [0, 255] by their min-max so
    that any buffer is visible on screen; the result is never written back.
    """
    if img.dtype != np.uint8:
        if img.dtype == np.bool_:
            img = img.astype(np.uint8) * 255
        else:
            f = img.astype(np.float32)
            lo, hi = float(np.nanmin(f)), float(np.nanmax(f))
            if 0.0 <= lo and hi <= 1.0 and img.dtype.kind == "f":
                f = f * 255.0
            elif hi > 255 or lo < 0:
                f = (f - lo) / (hi - lo or 1.0) * 255.0
            img = np.clip(f, 0, 255).astype(np.uint8)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.ndim == 3 and img.shape[2] == 1:
        img = cv2.cvtColor(img[:, :, 0], cv2.COLOR_GRAY2BGR)
    h, w = img.shape[:2]
    if max(h, w) > max_side:
        s = max_side / max(h, w)
        img = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))),
                         interpolation=cv2.INTER_AREA)
    return img
