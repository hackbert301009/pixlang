"""`pixlang commands | head -1` must end quietly once the reader has gone."""
import os
import subprocess
import sys

BROKEN_PIPE_EXIT = 141          # 128 + SIGPIPE, what a shell reports for a writer the pipe killed

FLOOD = ("from pixlang import cli\n"
         "cli._cmd_list_commands = lambda *a: [print('x' * 100) for _ in range(5000)]\n"
         "cli.main(['commands'])\n")


def run_with_closed_reader(*command):
    read_end, write_end = os.pipe()
    os.close(read_end)
    try:
        env = {k: v for k, v in os.environ.items() if k != "PYTHONUNBUFFERED"}   # buffered, like a user's
        return subprocess.run([sys.executable, *command], stdout=write_end,
                              stderr=subprocess.PIPE, text=True, env=env)
    finally:
        os.close(write_end)


def test_a_closed_stdout_ends_quietly():
    done = run_with_closed_reader("-m", "pixlang.cli", "commands")
    assert done.stderr == ""
    assert done.returncode == BROKEN_PIPE_EXIT


def test_output_that_fits_the_buffer_ends_quietly_too():
    """A short listing is flushed only at exit, where the failure used to escape as a warning."""
    done = run_with_closed_reader("-m", "pixlang.cli", "commands", "--category", "Filter")
    assert done.stderr == ""
    assert done.returncode == BROKEN_PIPE_EXIT


def test_output_that_fills_the_pipe_ends_quietly():
    done = run_with_closed_reader("-c", FLOOD)
    assert done.stderr == ""
    assert done.returncode == BROKEN_PIPE_EXIT


def test_a_bad_output_path_is_not_taken_for_a_closed_pipe(tmp_path):
    from pixlang import cli
    error = OSError(22, "Invalid argument", str(tmp_path / "x?.png"))
    assert not cli._is_closed_pipe_error(error)


def test_windows_reports_a_closed_pipe_as_a_write_error_without_a_file_name(monkeypatch):
    from pixlang import cli
    monkeypatch.setattr(cli.sys, "platform", "win32")
    assert cli._is_closed_pipe_error(OSError(22, "Invalid argument"))
    assert not cli._is_closed_pipe_error(OSError(22, "Invalid argument", "out.png"))
    monkeypatch.setattr(cli.sys, "platform", "linux")
    assert not cli._is_closed_pipe_error(OSError(22, "Invalid argument"))
