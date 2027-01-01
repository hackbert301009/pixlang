"""Builders and invokers shared by the command tests."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from pixlang.commands import registry
from pixlang.commands.image import unwrap

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_IMAGE = (REPO_ROOT / "examples" / "sample.jpg").as_posix()


def pxl_path(path) -> str:
    """*path* as a pipeline string literal can hold it.

    A Windows temporary path has backslashes, which the string escapes read as a tab, a newline
    or a carriage return; forward slashes name the same file on every platform.
    """
    return Path(path).as_posix()


def launch_url_for(server, app) -> str:
    """The address of a running werkzeug *server* with the editor's launch secret in its fragment.

    The page answers 403 without it; the browser turns it into the session cookie and reloads.
    """
    secret = app.config["PIXLANG_LAUNCH_SECRET"]
    return f"http://127.0.0.1:{server.server_port}/#launch={secret}"


def bgr(h: int, w: int, seed: int = 0) -> np.ndarray:
    """Seeded random 3-channel uint8 image; the size is always explicit."""
    return np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8)


def gray(h: int, w: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, (h, w), dtype=np.uint8)


def bgra(h: int, w: int, seed: int = 0, alpha: int = 77) -> np.ndarray:
    return np.dstack([bgr(h, w, seed), np.full((h, w), alpha, np.uint8)])


def run_command(name, image, *args, ctx=None):
    """Invoke one registered command the way the executor does."""
    return registry.invoke(name, image, list(args),
                           ctx if ctx is not None else {"checkpoints": {}, "vars": {}})


def arr(result) -> np.ndarray:
    """The pixel array of a command result, whether or not it carries metadata."""
    return unwrap(result)[0]


def run_isolated(code: str, *args: str, timeout: float = 60.0, memory_mb: int = 0,
                 cwd=None) -> subprocess.CompletedProcess[str]:
    """Run Python *code* in a child process so a native crash or runaway fails one test.

    ``memory_mb`` caps the child's address space; a timeout raises like any hung test.
    """
    env = dict(os.environ, PYTHONPATH=str(REPO_ROOT))
    preexec = None
    if memory_mb:
        if sys.platform != "linux":
            import pytest
            pytest.skip("an address-space limit needs RLIMIT_AS: Windows has no setrlimit "
                        "and macOS refuses the limit")
        def preexec():
            import resource
            limit = memory_mb * 1024 * 1024
            resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    return subprocess.run([sys.executable, "-c", code, *args], capture_output=True, text=True,
                          timeout=timeout, env=env, cwd=cwd, preexec_fn=preexec)


def odd_named_file(folder: Path, raw_name: bytes = b"bad\xff.png") -> Path:
    """A file whose name is not valid UTF-8, or skip the test where the filesystem refuses it."""
    import pytest
    if sys.platform == "win32":
        pytest.skip("Windows file names are UTF-16, so a name that is not valid UTF-8 cannot exist")
    path = Path(os.fsdecode(os.fsencode(folder) + b"/" + raw_name))
    try:
        path.write_bytes(b"")
    except OSError:
        pytest.skip("the filesystem does not accept non-UTF-8 file names")
    return path


def write_named(path: Path, data: bytes) -> None:
    """Write *data* to a file whose name may be hostile, or skip where the filesystem refuses the name.

    Windows rejects some control characters in names that POSIX filesystems accept.
    """
    import pytest
    try:
        path.write_bytes(data)
    except OSError:
        pytest.skip("the filesystem does not accept this file name")


def symlink(target, link, directory: bool = False) -> None:
    """``os.symlink(target, link)``, or skip the test where this account may not make links.

    Windows allows it only to administrators or with developer mode on.
    """
    import pytest
    try:
        os.symlink(target, link, target_is_directory=directory)
    except (OSError, NotImplementedError):
        pytest.skip("this account cannot create symbolic links")


def reference_match(img, n):
    """Channel matching of gray, BGR and BGRA images as the mixing commands did it before they were banded."""
    if img.ndim == 3 and img.shape[2] == n or n == 1 and img.ndim == 2:
        return img
    color = img[:, :, :3] if img.ndim == 3 else img
    if color.ndim == 2:
        color = np.stack([color] * 3, axis=-1)
    return color


def same_bits(actual, expected):
    """True when two arrays or scalars hold the same bits, except that every NaN equals every other.

    Which sign bit a NaN gets depends on the SIMD path and the alignment of the array in older
    NumPy releases, so the same computation can print different NaN bytes from one run to the next.
    The sign and payload of a NaN carry no meaning, everything else must match to the last bit.
    """
    a, b = np.asarray(actual), np.asarray(expected)
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if a.dtype.kind in "fc":
        nan_a, nan_b = np.isnan(a), np.isnan(b)
        if not np.array_equal(nan_a, nan_b):
            return False
        keep = ~nan_a
        return a[keep].tobytes() == b[keep].tobytes()
    return a.tobytes() == b.tobytes()


PEAK_SCRIPT = """
import sys
def high_water_kib():
    try:
        with open("/proc/self/status") as status:
            return next(int(line.split()[1]) for line in status if line.startswith("VmHWM"))
    except FileNotFoundError:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak // 1024 if sys.platform == "darwin" else peak      # macOS counts bytes, Linux KiB

{setup}
before = high_water_kib()
{call}
print(high_water_kib() - before)
"""


def peak_growth_kib(setup: str, call: str) -> int:
    """How far *call* raises the resident-memory peak of a fresh process that has run *setup*.

    The peak comes from /proc (VmHWM) where there is one, else from ``ru_maxrss``, which macOS
    reports in bytes. ``ru_maxrss`` of a child also holds the size its parent had when it forked,
    so a parent that is already large hides the growth being measured; only the difference after
    *setup* is used. Skips where the platform has neither (Windows).
    """
    if sys.platform == "win32":
        import pytest
        pytest.skip("Windows has neither /proc nor getrusage")
    script = PEAK_SCRIPT.format(setup=setup, call=call)
    env = dict(os.environ, PYTHONIOENCODING="utf-8")      # COMPARE prints box-drawing characters
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                            check=True, env=env, encoding="utf-8")
    return int(result.stdout.split()[-1])      # a command may print before the number
