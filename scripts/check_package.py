"""Check the built sdist and wheel the way a user meets them: contents, then a clean install.

    python -m build --outdir dist && python scripts/check_package.py dist

Creates throwaway virtual environments, so it needs network access to install the dependencies.
"""
from __future__ import annotations

import argparse
import http.cookiejar
import json
import re
import socket
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

WHEEL_MUST_CONTAIN = [
    "pixlang/editor/static/index.html",
    "pixlang/editor/static/vendor/cm6.js",
    "pixlang/editor/static/js/app.js",
    "pixlang/editor/static/css/editor.css",
    "pixlang/examples/edge_detection.pxl",
    "pixlang/examples/sample.jpg",
]
STARTUP_SECONDS = 30


def fail(message: str) -> None:
    print(f"FAIL: {message}", file=sys.stderr)
    sys.exit(1)


def run(cmd, **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run([str(c) for c in cmd], capture_output=True, text=True, **kwargs)


def check_contents(wheel: Path, sdist: Path) -> None:
    names = set(zipfile.ZipFile(wheel).namelist())
    missing = [n for n in WHEEL_MUST_CONTAIN if n not in names]
    if missing:
        fail(f"{wheel.name} lacks {missing}")
    members = tarfile.open(sdist).getnames()
    for needed in ("examples/sample.jpg", "pixlang/editor/static/index.html", "setup.py"):
        if not any(m.endswith(needed) for m in members):
            fail(f"{sdist.name} lacks {needed}")
    print(f"ok: {wheel.name} and {sdist.name} hold the editor files and the examples")


def make_venv(root: Path, name: str) -> Path:
    path = root / name
    done = run([sys.executable, "-m", "venv", path])
    if done.returncode:
        fail(f"venv: {done.stderr}")
    return path / ("Scripts" if sys.platform == "win32" else "bin")


def pip_install(bindir: Path, requirement: str) -> None:
    done = run([bindir / "python", "-m", "pip", "install", "--quiet", requirement])
    if done.returncode:
        fail(f"pip install {requirement}: {done.stderr[-1500:]}")


def check_without_extras(wheel: Path, root: Path) -> None:
    bindir = make_venv(root, "plain")
    pip_install(bindir, str(wheel))
    pixlang = bindir / "pixlang"
    for argv in (["--version"], ["commands"]):
        done = run([pixlang, *argv])
        if done.returncode:
            fail(f"pixlang {' '.join(argv)} exited {done.returncode}: {done.stderr[-500:]}")
    done = run([pixlang, "editor", "--no-browser"], cwd=root)
    if done.returncode == 0 or 'pip install "flask>=3.0"' not in done.stderr:
        fail(f"pixlang editor without flask should explain how to install it, got: {done.stderr!r}")
    pipeline = root / "infer.pxl"
    pipeline.write_text('LOAD "in.png"\nINFER "model.onnx"\n')
    (root / "model.onnx").write_bytes(b"not a model")
    run([bindir / "python", "-c", "import cv2, numpy; cv2.imwrite('in.png', numpy.zeros((8, 8, 3), numpy.uint8))"],
        cwd=root)
    done = run([pixlang, "run", pipeline], cwd=root)
    if "onnxruntime is not installed" not in done.stdout + done.stderr:
        fail(f"INFER without onnxruntime should say so, got: {(done.stdout + done.stderr)[-800:]!r}")
    print("ok: a wheel without extras runs, and names what to install for the editor and INFER")


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def fetch(url: str, token: str | None = None) -> tuple[int, str]:
    request = urllib.request.Request(url, headers={"X-PixLang-Token": token} if token else {})
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            return response.status, response.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        return exc.code, ""


def launch_secret(server: subprocess.Popen) -> str:
    """The secret in the address `pixlang editor` prints (it ends in #launch=...)."""
    for line in server.stdout:
        found = re.search(r"#launch=([A-Za-z0-9_-]+)", line)
        if found:
            return found.group(1)
    fail("pixlang editor printed no address with a launch secret")


def check_editor(wheel: Path, root: Path) -> None:
    bindir = make_venv(root, "editor")
    pip_install(bindir, f"pixlang[editor] @ {wheel.resolve().as_uri()}")
    workspace = root / "workspace"
    workspace.mkdir()
    port = free_port()
    server = subprocess.Popen(
        [str(bindir / "pixlang"), "editor", "--no-browser", "--port", str(port),
         "--workspace", str(workspace)], cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True)
    base = f"http://127.0.0.1:{port}"
    try:
        secret = launch_secret(server)
        deadline = time.time() + STARTUP_SECONDS
        status, page = 0, ""
        jar = http.cookiejar.CookieJar()
        opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))
        while time.time() < deadline and server.poll() is None:
            try:
                if fetch(base + "/")[0] != 403:
                    fail("GET / without the launch secret did not answer 403")
                unlock = urllib.request.Request(
                    base + "/launch", data=json.dumps({"secret": secret}).encode("utf-8"),
                    headers={"Content-Type": "application/json"}, method="POST")
                opener.open(unlock, timeout=5).close()
                with opener.open(base + "/", timeout=5) as response:
                    status, page = response.status, response.read().decode("utf-8", "replace")
                break
            except OSError:
                time.sleep(0.3)
        if status != 200:
            fail(f"GET / answered {status}; editor output: {server.stdout.read() if server.poll() is not None else ''}")
        for path in ("/static/vendor/cm6.js", "/static/js/app.js", "/static/css/editor.css"):
            if fetch(base + path)[0] != 200:
                fail(f"GET {path} did not answer 200")
        token = re.search(r'name="pixlang-token" content="([^"]+)"', page)
        if not token:
            fail("the page carries no token")
        status, body = fetch(base + "/api/examples", token.group(1))
        names = [e["name"] for e in json.loads(body)["examples"]] if status == 200 else []
        if "edge_detection" not in names:
            fail(f"/api/examples lists {names}")
    finally:
        server.terminate()
        server.wait(timeout=10)
    print("ok: the installed editor serves its page, scripts and examples")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dist", type=Path, help="directory with the built sdist and wheel")
    args = parser.parse_args()
    wheels, sdists = sorted(args.dist.glob("*.whl")), sorted(args.dist.glob("*.tar.gz"))
    if len(wheels) != 1 or len(sdists) != 1:
        fail(f"expected one wheel and one sdist in {args.dist}, found {wheels + sdists}")
    check_contents(wheels[0], sdists[0])
    with tempfile.TemporaryDirectory() as tmp:
        check_without_extras(wheels[0], Path(tmp))
        check_editor(wheels[0], Path(tmp))


if __name__ == "__main__":
    main()
