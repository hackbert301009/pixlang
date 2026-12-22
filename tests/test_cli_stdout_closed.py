"""`pixlang commands | head -1` must end quietly once the reader has gone."""
import os
import subprocess
import sys

BROKEN_PIPE_EXIT = 141          # 128 + SIGPIPE, what a shell reports for a writer the pipe killed


def test_a_closed_stdout_ends_quietly():
    read_end, write_end = os.pipe()
    os.close(read_end)
    try:
        done = subprocess.run([sys.executable, "-m", "pixlang.cli", "commands"],
                              stdout=write_end, stderr=subprocess.PIPE, text=True)
    finally:
        os.close(write_end)
    assert done.stderr == ""
    assert done.returncode == BROKEN_PIPE_EXIT
