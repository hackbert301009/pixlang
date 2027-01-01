#!/usr/bin/env python3
# pixlang/cli.py
"""
PixLang CLI

Commands:
    run      pipeline.pxl [--verbose] [--no-plugins] [--trust-plugins] [--var k=v ...]
                          [--profile] [--report FILE ...]
    batch    pipeline.pxl [--verbose] [--no-plugins] [--trust-plugins] [--var k=v ...]
                          [--report FILE ...]
    test     pipeline.pxl --dataset DIR [--golden DIR] [--expect FILE] [--repeat N] [--follow-symlinks]
                          [--var k=v ...] [--report FILE ...] [--trust-plugins]
    lint     pipeline.pxl
    watch    pipeline.pxl [--verbose] [--interval 0.5] [--trust-plugins] [--var k=v ...]
    validate pipeline.pxl
    commands [--source SRC] [--category CAT]
    plugins  [--trust-plugins]
    new      <name>
    editor   [--port 7478] [--no-browser]
    --version

Exit codes of run and batch: 0 every check passed (PASS), 1 the inspection
rejected the part (FAIL), 2 the pipeline could not run (ERROR). A batch exits
with the worst result of its files.

A pipeline file that does not exist is exit 2 in every command; lint, validate
and link use 1 for what they found wrong in a file that does.

Exit codes of test: 0 every image got its expected verdict, 1 a mismatch (a
false accept, false reject, deviating measurement or golden image), 2 an error
or an unusable dataset.

Output conventions: results go to stdout, errors to stderr. ANSI colours are
used only on a TTY and never when NO_COLOR is set; the banner is shown only
for interactive top-level help and `run`.
"""
from __future__ import annotations

import argparse
import errno
import io
import os
import shutil
import sys
import traceback
from pathlib import Path
from typing import NoReturn

from pixlang._style import Style, is_tty
from pixlang.display import escape_controls

# Lint errors that make a run pointless (a call that cannot bind fails at run time anyway); the rest stay advisory.
PREFLIGHT_CODES = ("PX011", "PX017", "PARSE")
PROGRESS_MODES = ("auto", "always", "never")
BROKEN_PIPE_EXIT = 141          # 128 + SIGPIPE, what a shell reports for a writer a closed pipe killed


MAX_PORT = 65535


def _port(text: str) -> int:
    """argparse type for a TCP port; the server would silently wrap a larger number."""
    try:
        port = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"port must be a number, got {text!r}") from None
    if not 1 <= port <= MAX_PORT:
        raise argparse.ArgumentTypeError(f"port must be between 1 and {MAX_PORT}, got {port}")
    return port


def _version() -> str:
    from pixlang import __version__
    return __version__


def _add_plugin_options(p: argparse.ArgumentParser) -> None:
    p.add_argument("--no-plugins", action="store_true", help="Do not load any plugins")
    p.add_argument("--trust-plugins", action="store_true",
                   help="Allow local <stem>.plugins.py and ~/.pixlang/plugins/*.py "
                        "(arbitrary Python code)")


def _add_run_options(p: argparse.ArgumentParser) -> None:
    p.add_argument("file")
    p.add_argument("--verbose", "-v", action="store_true")
    _add_plugin_options(p)
    _add_var_option(p)
    p.add_argument("--no-preflight", action="store_true",
                   help="Skip the unknown-command and link check that runs before execution")


def _add_profile_option(p: argparse.ArgumentParser) -> None:
    p.add_argument("--profile", action="store_true",
                   help="Print time, image size and memory per line after the run, and add a "
                        "`profile` section to JSON and text reports")


def _add_report_option(p: argparse.ArgumentParser) -> None:
    p.add_argument("--report", action="append", default=[], metavar="FILE",
                   help="Write the results to FILE; format by extension (.json, .csv, "
                        ".txt). Repeatable. In a batch, fields such as {stem}, {name}, {parent}, "
                        "{hash} and {index} in the path write one file per input")


def _add_input_var_option(p: argparse.ArgumentParser) -> None:
    p.add_argument("--input-var", default="input", metavar="NAME",
                   help="Variable that holds the image path: `pixlang test` sets it for each "
                        "image, `run` records its value as the report's input, `lint` treats "
                        "it as defined (default: input)")


def _add_require_checks_option(p: argparse.ArgumentParser) -> None:
    p.add_argument("--require-checks", type=int, default=0, metavar="N",
                   help="Make a PASS with fewer than N evaluated CHECK/ASSERT statements an ERROR "
                        "(exit 2): a branch that skipped the checks must not accept the part")


def _add_var_option(p: argparse.ArgumentParser) -> None:
    p.add_argument("--var", action="append", default=[], metavar="KEY=VALUE",
                   help="Set a pipeline variable (repeatable); overrides pixlang.toml")


def _add_test_options(p: argparse.ArgumentParser) -> None:
    p.add_argument("--dataset", required=True, metavar="DIR",
                   help="Folder with pass/ (must pass) and fail/ (must be rejected) images")
    p.add_argument("--allow-no-checks", action="store_true",
                   help="Do not treat an image whose run evaluated no CHECK or ASSERT as a mismatch")
    p.add_argument("--expect", metavar="FILE",
                   help="CSV input,measure,expected,tol pinning measurements per image")
    p.add_argument("--repeat", type=int, default=1, metavar="N",
                   help="Run every image N times and require identical results")
    p.add_argument("--follow-symlinks", action="store_true",
                   help="Accept dataset files that are links to files outside the dataset")
    p.add_argument("--golden", metavar="DIR", help="Compare each final image with a stored PNG")
    p.add_argument("--update-golden", action="store_true",
                   help="Write the golden images instead of comparing")
    p.add_argument("--max-diff", type=int, default=0, metavar="N",
                   help="Per-pixel difference allowed against a golden image (default: 0)")
    p.add_argument("--max-changed-pct", type=float, default=0.0, metavar="P",
                   help="Percentage of pixels allowed to exceed --max-diff (default: 0)")
    p.add_argument("--artifacts", metavar="DIR",
                   help="Write actual, expected and difference images of failed golden checks")
    p.add_argument("--max-failures", type=int, metavar="N",
                   help="Stop after N images did not match; the run is reported as incomplete")
    p.add_argument("--progress", choices=PROGRESS_MODES, default="auto",
                   help="Progress on stderr: an updating line on a terminal, plain lines "
                        "elsewhere (auto: no plain lines for a short dataset)")
    p.add_argument("--quiet", action="store_true",
                   help="No progress; the report lists only images that did not match")


def _tolerate_unencodable_output() -> None:
    """Print '?' for a character the console encoding lacks, instead of crashing on the ✓ marks."""
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(errors="replace")


def main(argv=None):
    _tolerate_unencodable_output()
    ap = argparse.ArgumentParser(
        prog="pixlang", description="PixLang — Computer Vision Pipeline DSL",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--version", action="version", version=f"%(prog)s {_version()}")
    sub = ap.add_subparsers(dest="command")

    rp = sub.add_parser("run",      help="Execute a .pxl pipeline")
    _add_run_options(rp)
    _add_profile_option(rp)
    _add_report_option(rp)
    _add_input_var_option(rp)
    _add_require_checks_option(rp)

    bp = sub.add_parser("batch",    help="Run a LOAD_GLOB pipeline once per matched file")
    _add_run_options(bp)
    _add_report_option(bp)
    _add_input_var_option(bp)
    _add_require_checks_option(bp)

    tp = sub.add_parser("test", help="Check a pipeline against a pass/ and fail/ image dataset")
    _add_run_options(tp)
    _add_report_option(tp)
    _add_input_var_option(tp)
    _add_test_options(tp)

    lp = sub.add_parser("lint",     help="Lint a pipeline without running it")
    lp.add_argument("file")
    _add_var_option(lp)
    _add_plugin_options(lp)
    _add_input_var_option(lp)
    lp.add_argument("--format", choices=("text", "json"), default="text",
                    help="json prints {file, diagnostics: [{code, severity, message, line, col, "
                         "file}]} on stdout, for editors (default: text)")

    wp = sub.add_parser("watch",    help="Re-run pipeline on file changes")
    _add_run_options(wp)
    wp.add_argument("--interval", type=float, default=0.5, metavar="SEC")
    wp.add_argument("--no-lint", action="store_true")

    kp = sub.add_parser("link", help="Link a pipeline and report symbols/diagnostics")
    kp.add_argument("file")
    kp.add_argument("--map", action="store_true", help="print the symbol map")

    vp = sub.add_parser("validate", help="Parse-check without executing")
    vp.add_argument("file")
    _add_var_option(vp)

    cp = sub.add_parser("commands", help="List available DSL commands")
    cp.add_argument("--source", metavar="SRC")
    cp.add_argument("--category", metavar="CAT")

    pp = sub.add_parser("plugins", help="Show discovered plugins")
    pp.add_argument("file", nargs="?",
                    help="Pipeline whose <stem>.plugins.py to show (default: the *.plugins.py "
                         "files in the current directory)")
    pp.add_argument("--trust-plugins", action="store_true",
                    help="Also load ~/.pixlang/plugins/*.py")

    np_ = sub.add_parser("new",     help="Scaffold a new pipeline project")
    np_.add_argument("name", help="Project / pipeline name; the folder is the lower-cased name with "
                                  "spaces turned into _ (a / makes a subfolder)")

    ep = sub.add_parser("editor",  help="Launch the visual editor in a browser")
    ep.add_argument("--port", type=_port, default=7478, metavar="PORT",
                    help="Port to listen on (default: 7478)")
    ep.add_argument("--no-browser", action="store_true",
                    help="Do not open browser automatically")
    ep.add_argument("--workspace", metavar="DIR", default=None,
                    help="Directory the editor may read/write (default: current directory)")
    ep.add_argument("--timeout", type=float, default=30.0, metavar="SECONDS",
                    help="Time limit for a single pipeline run (default: 30)")
    ep.add_argument("--no-plugins", action="store_true",
                    help="Do not load plugins inside the editor")

    args = ap.parse_args(argv)
    if args.command is None:
        _print_banner()
        ap.print_help()
        sys.exit(0)

    if args.command == "run":
        _print_banner()

    handlers = {
        "run":      lambda: _cmd_run(args, force_batch=False),
        "batch":    lambda: _cmd_run(args, force_batch=True),
        "test":     lambda: _cmd_test(args),
        "lint":     lambda: _cmd_lint(args),
        "watch":    lambda: _cmd_watch(args),
        "validate": lambda: _cmd_validate(args.file, args.var),
        "link":     lambda: _cmd_link(args.file, args.map),
        "commands": lambda: _cmd_list_commands(args.source, args.category),
        "plugins":  lambda: _cmd_plugins(args.trust_plugins, args.file),
        "new":      lambda: _cmd_new(args.name),
        "editor":   lambda: _cmd_editor(args.port, args.no_browser, args.workspace,
                                       args.timeout, args.no_plugins),
    }
    handler = handlers.get(args.command)
    if handler is None:   # a subcommand registered elsewhere
        ap.print_help()
        sys.exit(2)
    try:
        handler()
        sys.stdout.flush()      # output that fits the buffer would otherwise fail at interpreter exit
    except BrokenPipeError:
        _leave_closed_stdout()
    except Exception as exc:        # CLI boundary: a crash must not look like a FAIL verdict (exit 1)
        if _is_closed_pipe_error(exc):
            _leave_closed_stdout()
        from pixlang.executor.results import EXIT_ERROR
        if getattr(args, "verbose", False):
            traceback.print_exception(type(exc), exc, exc.__traceback__)
        _error(f"Unexpected {type(exc).__name__}: {exc}", EXIT_ERROR)


def _is_closed_pipe_error(exc: Exception) -> bool:
    """Windows reports a write to a pipe nobody reads as EINVAL, where POSIX raises BrokenPipeError.

    A failed file operation carries the file name; a failed write to a stream does not, so this
    does not mistake a bad output path for a closed pipe.
    """
    return (sys.platform == "win32" and isinstance(exc, OSError)
            and exc.errno == errno.EINVAL and exc.filename is None)


def _leave_closed_stdout() -> NoReturn:
    """`pixlang commands | head`: the reader left. Exit like a process killed by SIGPIPE.

    Stdout is pointed at the null device first, so the flush at interpreter exit has nowhere
    to fail again.
    """
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, sys.stdout.fileno())
    os.close(devnull)
    sys.exit(BROKEN_PIPE_EXIT)


def parse_var(spec: str, code: int = 1):
    """``key=value`` → (key, typed value): int, float, true/false, else string."""
    if "=" not in spec:
        _error(f"--var expects KEY=VALUE, got {spec!r}", code)
    key, raw = spec.split("=", 1)
    key = key.strip().lstrip("$")
    if not key.isidentifier():
        _error(f"--var: invalid variable name {key!r}", code)
    raw = raw.strip()
    if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in "\"'":
        return key, raw[1:-1]
    low = raw.lower()
    if low in ("true", "false"):
        return key, low == "true"
    for cast in (int, float):
        try:
            return key, cast(raw)
        except ValueError:
            pass
    return key, raw


def _variables(cfg, var_specs, code: int = 1) -> dict:
    variables = dict(cfg.variables)
    for spec in var_specs or []:
        k, v = parse_var(spec, code)
        variables[k] = v
    return variables


def _make_loader(args, path: Path, cfg):
    """PluginLoader honouring --no-plugins, pixlang.toml and --trust-plugins."""
    from pixlang import registry
    from pixlang.plugins import PluginLoader, trust_from_config
    if args.no_plugins or not cfg.plugins:
        return None
    trust = bool(args.trust_plugins) or trust_from_config(path.parent)
    return PluginLoader(registry, trust_local=trust)


def _cmd_run(args, force_batch: bool = False):
    from pixlang import Executor, registry
    from pixlang.batch.engine import BatchRunner, find_glob_commands
    from pixlang.commands.templates import TemplateError
    from pixlang.config import load_config
    from pixlang.executor.profile import Profiler, format_table
    from pixlang.executor.reports import (
        ReportError,
        format_summary,
        report_for,
        validate_report_spec,
    )
    from pixlang.executor.results import EXIT_ERROR, enforce_required_checks, exit_code

    path = _require_file(args.file, EXIT_ERROR)
    cfg  = load_config(path)
    verbose = args.verbose or cfg.verbose
    variables = _variables(cfg, args.var, EXIT_ERROR)
    loader = _make_loader(args, path, cfg)
    try:
        for spec in args.report:
            validate_report_spec(spec)
    except ReportError as exc:
        _error(str(exc), EXIT_ERROR)

    print(f"  Pipeline  : {path.name}")
    if cfg.source_path:
        print(f"  Config    : {cfg.source_path.name}")
    plugins = "off" if loader is None else ("on (trusted)" if loader.trust_local else "on")
    print(f"  Verbose   : {verbose}  |  Plugins: {plugins}")

    pipeline = _parse_or_die(path, EXIT_ERROR)
    if not args.no_preflight:
        _preflight(pipeline, path, loader)
    has_glob = bool(find_glob_commands(pipeline))
    if force_batch and not has_glob:
        _error("`pixlang batch` needs a pipeline with LOAD_GLOB \"pattern\".", EXIT_ERROR)

    profile = args.command == "run" and args.profile
    if has_glob and profile:
        _error("--profile profiles one run; a LOAD_GLOB pipeline runs once per file. "
               "Profile it on a single image with LOAD.", EXIT_ERROR)
    if has_glob:
        print("  Mode      : batch\n")
        runner = BatchRunner(pipeline, registry, verbose=verbose,
                             plugin_loader=loader, pipeline_path=path,
                             variables=variables, require_checks=args.require_checks)
        try:
            runner.check_outputs(args.report)
        except (ReportError, TemplateError) as exc:
            _error(str(exc), EXIT_ERROR)
        except (FileNotFoundError, RuntimeError):
            pass                    # run() explains a pattern that matches nothing or is unusable
        try:
            runner.run()
        except Exception as e:      # CLI boundary: any failure becomes an exit code
            _fail(e, verbose, EXIT_ERROR)
        _write_reports(args.report, runner.reports, batch=True)
        _exit_unless_pass(runner.exit_code)
        return

    print("  Mode      : single\n")
    if verbose:
        print(f"  {'CMD':<26}{'ARGS':<22}{'SHAPE':<19}{'DEPTH':<9}{'IMAGE':>9}{'TIME':>9}  PEAK RSS")
        print(f"  {chr(0x2500)*96}")

    ex = Executor(registry=registry, verbose=verbose,
                  plugin_loader=loader, pipeline_path=path,
                  profiler=Profiler() if profile else None)
    ex.context["vars"].update(variables)

    failure = None
    try:
        ex.run(pipeline)
    except Exception as e:          # CLI boundary: any failure becomes an exit code
        failure = e
        _print_error(_failure_message(e, verbose))

    given = ex.context["vars"].get(args.input_var)
    report = enforce_required_checks(
        report_for(ex, failure, input_path=given if isinstance(given, str) and given else None),
        args.require_checks)
    if failure is None and report.error:
        _print_error(report.error)
    print()
    print(format_summary(report, Style()), end="")
    if report.profile is not None:
        print("\n  Profile")
        print(format_table(report.profile), end="")
    _write_reports(args.report, [report], batch=False)
    _exit_unless_pass(exit_code([report.verdict]))


def _cmd_test(args):
    from pixlang.config import load_config
    from pixlang.executor.reports import ReportError, validate_report_spec
    from pixlang.executor.results import EXIT_ERROR
    from pixlang.testing import (
        DatasetError,
        format_console,
        format_timing,
        run_dataset,
        write_dataset_reports,
    )

    path = _require_file(args.file, EXIT_ERROR)
    cfg = load_config(path)
    variables = _variables(cfg, args.var, EXIT_ERROR)
    loader = _make_loader(args, path, cfg)
    try:
        for spec in args.report:
            validate_report_spec(spec)
    except ReportError as exc:
        _error(str(exc), EXIT_ERROR)
    pipeline = _parse_or_die(path, EXIT_ERROR)
    if not args.no_preflight:
        _preflight(pipeline, path, loader)

    progress = _make_progress(args)
    try:
        result = run_dataset(
            path, Path(args.dataset), variables=variables, input_var=args.input_var,
            plugin_loader=loader, expect=Path(args.expect) if args.expect else None,
            golden=Path(args.golden) if args.golden else None,
            update_golden=args.update_golden, max_diff=args.max_diff,
            max_changed_pct=args.max_changed_pct,
            artifacts=Path(args.artifacts) if args.artifacts else None, repeat=args.repeat,
            follow_symlinks=args.follow_symlinks,
            allow_no_checks=args.allow_no_checks, max_failures=args.max_failures,
            on_image=progress.update if progress else None)
    except DatasetError as exc:
        _error(str(exc), EXIT_ERROR)
    finally:
        if progress:
            progress.close()
    print(format_console(result, Style(), quiet=args.quiet), end="")
    if not args.quiet:
        print(format_timing(result), end="", file=sys.stderr)
    try:
        write_dataset_reports(args.report, result)
    except OSError as exc:
        _error(f"Cannot write report: {exc}", EXIT_ERROR)
    _exit_unless_pass(result.exit_code)


def _make_progress(args):
    """The progress line for `pixlang test`, or None when stderr should stay quiet."""
    from pixlang.testing.progress import PLAIN_EVERY, Progress

    if args.quiet or args.progress == "never":
        return None
    live = sys.stderr.isatty()
    if not live and args.progress == "auto" and _dataset_size(args.dataset) <= PLAIN_EVERY:
        return None
    return Progress(sys.stderr, live=live, columns=_stderr_columns())


def _stderr_columns() -> int:
    """Width of the terminal the progress line is drawn on, which is stderr's, not stdout's.

    With stdout redirected, ``shutil.get_terminal_size()`` finds no terminal and
    assumes 80 columns, and a line that long wraps on a narrower stderr.
    """
    try:
        columns = os.get_terminal_size(sys.stderr.fileno()).columns
    except (OSError, ValueError):       # stderr is not a terminal, or has no file descriptor
        columns = 0
    return columns or shutil.get_terminal_size().columns


def _dataset_size(dataset: str) -> int:
    from pixlang.testing import DatasetError, collect_samples
    try:
        return len(collect_samples(Path(dataset)))
    except DatasetError:
        return 0


def _exit_unless_pass(code: int) -> None:
    if code:
        sys.exit(code)


def _write_reports(specs, reports, batch: bool) -> None:
    from pixlang.executor.reports import ReportError, write_reports
    from pixlang.executor.results import EXIT_ERROR
    try:
        write_reports(specs, reports, batch=batch)
    except (ReportError, OSError) as exc:
        _error(f"Cannot write report: {exc}", EXIT_ERROR)


def _preflight(pipeline, path: Path, loader) -> None:
    """Fail before the first command runs on mistakes that would otherwise
    surface only after slow steps such as LOAD have finished."""
    from pixlang import registry
    from pixlang.executor.results import EXIT_ERROR
    from pixlang.linter import Linter, Severity

    if loader is not None:
        loader.load_entrypoints()
        loader.load_local(path)
        loader.load_directory()
    blocking = [d for d in Linter(registry).lint(pipeline, path=path)
                if d.severity is Severity.ERROR
                and (d.code in PREFLIGHT_CODES or d.code.startswith("LNK"))]
    if not blocking:
        return
    S = Style(sys.stderr)
    for d in blocking:
        print(f"  {S.red}{escape_controls(f'{d.file or path}:{d.line}:{d.col}: {d.message}')}{S.reset}",
              file=sys.stderr)
    _error(f"{len(blocking)} problem(s) found before running "
           f"(skip this check with --no-preflight).", EXIT_ERROR)


def _cmd_lint(args):
    from pixlang import registry
    from pixlang.config import load_config
    from pixlang.linter import Linter

    S = Style()
    path     = _require_file(args.file)
    as_json  = args.format == "json"
    if as_json:
        pipeline = _parse_for_json(path)
        if isinstance(pipeline, list):
            return _print_lint_json(path, pipeline)
    else:
        pipeline = _parse_or_die(path)
    cfg      = load_config(path.resolve())
    variables = _variables(cfg, args.var)
    # `pixlang test` sets this variable for every image, and the pipelines it
    # checks read it; a lint that flagged it would fail on every such file
    variables.setdefault(args.input_var, "")
    # plugins add commands, so they load before the names are checked
    loader = _make_loader(args, path.resolve(), cfg)
    if loader is not None:
        loader.load_entrypoints()
        loader.load_local(path)
        loader.load_directory()
    unloaded = loader.skipped if loader is not None else ()
    if args.no_plugins:
        # a plugin file that --no-plugins keeps out is the likely home of an unknown command
        from pixlang.plugins import local_plugin_path
        candidate = local_plugin_path(path)
        unloaded = [candidate] if candidate.exists() else ()
    linter   = Linter(registry, config_vars=variables, untrusted_plugins=unloaded)
    diags    = linter.lint(pipeline, path=path)

    if as_json:
        return _print_lint_json(path, diags)

    if not diags:
        print(f"  {path.name}  ({linter.rule_count} rules checked)\n")
        _success("No issues found.")
        return

    errors = warns = infos = 0
    for d in diags:
        if d.severity.value == "error":
            print(f"  {S.red}{d}{S.reset}")
            errors += 1
        elif d.severity.value == "warning":
            print(f"  {S.yellow}{d}{S.reset}")
            warns += 1
        else:
            print(f"  {S.dim}{d}{S.reset}")
            infos += 1

    print()
    summary = f"  {errors} error(s)  {warns} warning(s)  {infos} info(s)"
    if errors:
        print(f"{S.red}{summary}{S.reset}")
        sys.exit(1)
    else:
        print(f"{S.yellow}{summary}{S.reset}")


def _parse_for_json(path: Path):
    """The parsed pipeline, or a one-item diagnostic list when it does not parse."""
    from pixlang import parse
    from pixlang.linter.engine import Diagnostic, Severity
    try:
        source = path.read_text(encoding="utf-8")
    except OSError as e:
        _error(f"Cannot read {path}: {e}", 1)
    try:
        return parse(source, filename=str(path))
    except SyntaxError as e:
        return [Diagnostic("PARSE", Severity.ERROR, getattr(e, "msg", None) or str(e),
                           line=e.lineno or 1, col=e.offset or 0, file=e.filename or str(path))]
    except RecursionError:
        return [Diagnostic("PARSE", Severity.ERROR,
                           "pipeline is nested too deeply (recursion limit reached)", line=1)]


def _print_lint_json(path: Path, diags) -> None:
    """Print the report; errors exit 1 like the text format."""
    import json
    print(json.dumps({"file": str(path), "diagnostics": [
        {"code": d.code, "severity": d.severity.value, "message": d.message,
         "line": d.line, "col": d.col, "file": d.file} for d in diags]}))
    if any(d.severity.value == "error" for d in diags):
        sys.exit(1)


def _cmd_watch(args):
    from pixlang import registry
    from pixlang.config import load_config
    from pixlang.executor.results import EXIT_ERROR
    from pixlang.watcher import Watcher

    path = _require_file(args.file, EXIT_ERROR)
    cfg = load_config(path)
    loader = _make_loader(args, path, cfg)
    Watcher(path, registry, verbose=args.verbose or cfg.verbose,
            interval=args.interval, lint=not args.no_lint,
            plugin_loader=loader if loader is not None else False,
            variables=_variables(cfg, args.var, EXIT_ERROR)).run()


def _cmd_validate(filepath, var_specs=()):
    path     = _require_file(filepath)
    for spec in var_specs:
        parse_var(spec)           # same spec check as the other commands
    pipeline = _parse_or_die(path)
    print(f"  Statements parsed: {len(pipeline.commands)}\n")
    _dump_stmts(pipeline.commands, indent=4)
    print()
    _success("Syntax OK.")


def _dump_stmts(stmts, indent=4):
    from pixlang.parser.ast_nodes import ASTNode, Command, IfBlock, RepeatBlock, SetVar
    S = Style()
    pad = " " * indent
    for s in stmts:
        line = s.line
        if isinstance(s, Command):
            named = f" {s.named}" if s.named else ""
            print(f"{pad}line {line:>3}  {S.cyan}{s.name}{S.reset}  {S.dim}{s.args}{named}{S.reset}")
        elif isinstance(s, SetVar):
            print(f"{pad}line {line:>3}  {S.yellow}SET{S.reset}  {s.var_name} = {s.value!r}")
        elif isinstance(s, IfBlock):
            print(f"{pad}line {line:>3}  {S.yellow}IF{S.reset}  ${s.var_name} {s.op} {s.cmp_value!r}")
            _dump_stmts(s.body, indent + 4)
            print(f"{pad}        {S.yellow}ENDIF{S.reset}")
        elif isinstance(s, RepeatBlock):
            print(f"{pad}line {line:>3}  {S.yellow}REPEAT{S.reset}  {s.count!r}")
            _dump_stmts(s.body, indent + 4)
            print(f"{pad}        {S.yellow}END{S.reset}")
        else:
            label = type(s).__name__.replace("Stmt", "").replace("Block", "").upper()
            print(f"{pad}line {line:>3}  {S.yellow}{label}{S.reset}")
            for value in vars(s).values():
                if isinstance(value, list) and any(isinstance(v, ASTNode) for v in value):
                    _dump_stmts([v for v in value if isinstance(v, ASTNode)], indent + 4)


def _cmd_link(filepath, show_map=False):
    from pixlang import registry
    from pixlang.config import load_config
    from pixlang.linker import Linker

    path = _require_file(filepath)
    cfg  = load_config(path.resolve())
    try:
        prog = Linker(registry, cfg.link_search_paths).link(path, raise_on_error=False)
    except SyntaxError as e:
        _error(e.pretty() if hasattr(e, "pretty") else str(e))
    except RuntimeError as e:
        _error(str(e))

    if show_map:
        print(prog.symbol_map()); print()
    S = Style()
    for d in prog.diagnostics:
        colour = S.red if d.severity == "error" else S.yellow
        print(f"{colour}{d}{S.reset}")
    if prog.diagnostics:
        print()
    print(f"  {len(prog.units)} unit(s), {len(prog.functions)} function(s), "
          f"{len(prog.errors)} error(s), {len(prog.warnings)} warning(s)")
    if prog.errors:
        sys.exit(1)
    _success("Link OK.")


def _cmd_list_commands(source_filter, category_filter=None):
    from pixlang import registry
    S = Style()
    infos = registry.list_info()
    if source_filter:
        infos = [i for i in infos if source_filter.lower() in i.source.lower()]
        if not infos:
            _error(f"No commands from source '{source_filter}'.")
    if category_filter:
        infos = [i for i in infos if category_filter.lower() == (i.category or "").lower()]
        if not infos:
            _error(f"No commands in category '{category_filter}'.")
    groups = {}
    for info in infos:
        groups.setdefault(info.category or "Other", []).append(info)
    print(f"  {len(infos)} commands registered:\n")
    for cat in sorted(groups):
        print(f"  {S.cyan}[{cat}]{S.reset}")
        for info in groups[cat]:
            src = "" if info.source == "builtin" else f"  {S.dim}({info.source}){S.reset}"
            summary = f"  {S.dim}{info.summary}{S.reset}" if info.summary else ""
            print(f"    {info.usage}{src}")
            if summary:
                print(f"      {summary.strip()}")
        print()


def _cmd_plugins(trust: bool = False, file=None):
    from pixlang import registry
    from pixlang.plugins import PluginLoader, trust_from_config
    from pixlang.plugins.loader import ENTRY_POINT_GROUP, _resolve_plugin_dir
    S = Style()
    if file:
        pipelines = [_require_file(file)]
    else:   # no pipeline named: every local plugin file of this folder
        pipelines = [p.with_name(p.name[:-len(".plugins.py")] + ".pxl")
                     for p in sorted(Path.cwd().glob("*.plugins.py"))]
    start = pipelines[0].resolve().parent if pipelines else Path.cwd()
    loader = PluginLoader(registry, trust_local=trust or trust_from_config(start))
    loader.load_entrypoints()
    for pipeline in pipelines:
        loader.load_local(pipeline)
    loader.load_directory()
    if not loader.manifests and not loader.skipped:
        print(f"  {S.dim}No plugins discovered.{S.reset}\n")
        print(f"  Entry-point group : {ENTRY_POINT_GROUP}")
        print(f"  Plugin directory  : {_resolve_plugin_dir()}\n")
        return
    for m in loader.manifests:
        st = f"{S.green}✓{S.reset}" if m.ok else f"{S.red}✗{S.reset}"
        print(f"  {st}  {S.bold}{m.name}{S.reset}  {S.dim}[{m.source_type}]{S.reset}")
        print(f"       path     : {m.source_path}")
        if m.commands:
            print(f"       commands : {', '.join(m.commands)}")
        if not m.ok:
            print(f"       {S.red}error    : {m.error}{S.reset}")
        print()
    for p in loader.skipped:
        print(f"  {S.yellow}-{S.reset}  {S.bold}{p.stem}{S.reset}  {S.dim}[directory, not trusted]{S.reset}")
        print(f"       path     : {p}\n")


def _cmd_new(name: str):
    """Scaffold a minimal but complete project that runs as printed."""
    import cv2
    import numpy as np

    from pixlang.commands.image import write_image

    S = Style()
    slug = name.lower().replace(" ", "_")
    root = Path(slug)

    if root.exists():
        _error(f"Directory '{slug}' already exists.")

    (root / "images").mkdir(parents=True)
    (root / "output").mkdir(parents=True)

    # A synthetic starter image so the scaffold runs out of the box.
    canvas = np.full((480, 640, 3), 30, np.uint8)
    cv2.circle(canvas, (180, 240), 90, (60, 180, 255), -1)
    cv2.rectangle(canvas, (360, 140), (560, 340), (255, 200, 60), -1)
    write_image("new", str(root / "images" / "input.png"), canvas)

    safe_title = name.replace('"', "'")
    pipeline_content = f"""\
# {name}
# Generated by: pixlang new {name}
# Usage (from this directory): pixlang run pipeline.pxl --verbose
# Paths are relative to the directory you run pixlang from.

LOAD "images/input.png"
RESIZE 640 480
PRINT_INFO

GRAYSCALE
BLUR 5

THRESHOLD_OTSU
FIND_CONTOURS
DRAW_BOUNDING_BOXES

CUSTOM_CMD

DRAW_TEXT "{safe_title}" 12 35 1.0 255 255 255 2 "duplex"

SAVE "output/result.png"
"""

    plugin_content = f"""\
# {slug}/pipeline.plugins.py
# Local plugin — loaded alongside pipeline.pxl because pixlang.toml sets
# [plugins] trust_local = true (or run with --trust-plugins).
# Add custom commands for this project here.

def register(registry):
    @registry.register("CUSTOM_CMD", source="{slug}-local")
    def cmd_custom(image):
        \"\"\"CUSTOM_CMD — replace with your own processing logic.\"\"\"
        return image
"""

    toml_content = """\
# pixlang.toml — project configuration
[defaults]
verbose = false

[plugins]
# This project's own pipeline.plugins.py is trusted code.
trust_local = true

[variables]
# Injected into every run; override with --var key=value
"""

    readme_content = f"""\
# {name}

A PixLang computer vision pipeline.

## Run

```bash
cd {slug}
pixlang run pipeline.pxl --verbose
```

Replace `images/input.png` with your own image (keep the name or edit
`pipeline.pxl`). The result is written to `output/result.png`.

## Lint / watch

```bash
pixlang lint pipeline.pxl
pixlang watch pipeline.pxl
```

## Custom commands

Edit `pipeline.plugins.py`. It is loaded because `pixlang.toml` sets
`[plugins] trust_local = true`.
"""

    (root / "pipeline.pxl").write_text(pipeline_content, encoding="utf-8")
    (root / "pipeline.plugins.py").write_text(plugin_content, encoding="utf-8")
    (root / "pixlang.toml").write_text(toml_content, encoding="utf-8")
    (root / "README.md").write_text(readme_content, encoding="utf-8")

    print(f"  {S.green}✓{S.reset}  Project '{name}' created at {S.cyan}./{slug}/{S.reset}\n")
    print(f"  {S.dim}Structure:{S.reset}")
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root)
        indent = "  " * len(rel.parts)
        print(f"  {S.dim}{indent}{rel.name}{S.reset}")
    print()
    print(f"  {S.dim}Next steps:{S.reset}")
    print(f"  1. {S.cyan}cd {slug}{S.reset}")
    print(f"  2. {S.cyan}pixlang run pipeline.pxl --verbose{S.reset}")
    print("  3. Replace images/input.png with your own image")


def _broad_workspace_warning(ws: Path):
    """The editor reads, writes and runs anything under its workspace; a folder this wide is rarely meant."""
    if ws == ws.parent:
        return "the workspace is the filesystem root, so the editor can read and write any file. Use --workspace DIR."
    if ws == Path.home().resolve():
        return ("the workspace is your home directory, so the editor can read and write everything in it. "
                "Use --workspace DIR for a project folder.")
    return None


def _cmd_editor(port: int = 7478, no_browser: bool = False, workspace=None,
                timeout: float = 30.0, no_plugins: bool = False):
    try:
        from flask import Flask  # noqa: F401
    except ImportError:
        _error(
            "Flask is required for the editor.\n"
            "  From a source checkout:  pip install -e \".[editor]\"\n"
            "  Or directly:             pip install \"flask>=3.0\""
        )

    from pixlang.editor.server import EXAMPLES_DIR, STATIC_DIR, create_app, launch_url

    if not (STATIC_DIR / "index.html").is_file():
        _error(f"The editor's files are missing ({STATIC_DIR / 'index.html'} not found).\n"
               "  The installation is incomplete; reinstall pixlang.")
    ws = Path(workspace).resolve() if workspace else Path.cwd()
    if not ws.is_dir():
        _error(f"Workspace is not a directory: {ws}")
    warning = _broad_workspace_warning(ws)
    if warning:
        print(f"  Warning: {warning}", file=sys.stderr)
    app = create_app(workspace=ws, run_timeout=timeout, plugins=not no_plugins)

    S = Style()
    address = launch_url(port, app.config["PIXLANG_LAUNCH_SECRET"])
    print(f"  Editor    : {S.cyan}{address}{S.reset}")
    print(f"  {S.dim}Open exactly this address; the editor refuses a browser without the code in it.{S.reset}")
    print(f"  Workspace : {S.dim}{ws}{S.reset}")
    print(f"  Examples  : {S.dim}{EXAMPLES_DIR}{S.reset}")
    print(f"  Static    : {S.dim}{STATIC_DIR}{S.reset}")
    print(f"  Press {S.bold}Ctrl+C{S.reset} to stop\n", flush=True)

    if not no_browser:
        import threading
        import time as _time
        import webbrowser

        def _open():
            _time.sleep(1.0)
            webbrowser.open(address)
        threading.Thread(target=_open, daemon=True).start()

    # use_reloader=False prevents double-import of the command registry
    app.run(host="127.0.0.1", port=port, debug=False, use_reloader=False)


_BANNER = """
  ██████╗ ██╗██╗  ██╗██╗      █████╗ ███╗   ██╗ ██████╗
  ██╔══██╗██║╚██╗██╔╝██║     ██╔══██╗████╗  ██║██╔════╝
  ██████╔╝██║ ╚███╔╝ ██║     ███████║██╔██╗ ██║██║  ███╗
  ██╔═══╝ ██║ ██╔██╗ ██║     ██╔══██║██║╚██╗██║██║   ██║
  ██║     ██║██╔╝ ██╗███████╗██║  ██║██║ ╚████║╚██████╔╝
  ╚═╝     ╚═╝╚═╝  ╚═╝╚══════╝╚═╝  ╚═╝╚═╝  ╚═══╝ ╚═════╝"""


def _print_banner():
    if not is_tty(sys.stdout):
        return
    S = Style()
    print(f"{S.cyan}{S.bold}{_BANNER}{S.reset}")
    print(f"{S.dim}  Computer Vision Pipeline DSL  v{_version()}{S.reset}\n")


def _require_file(filepath, code: int = 2):
    p = Path(filepath)
    if not p.exists():
        _error(f"File not found: {filepath}", code)
    return p


def _parse_or_die(path: Path, code: int = 1):
    from pixlang import parse
    from pixlang.parser.errors import PixSyntaxError
    from pixlang.watcher.engine import format_syntax_error
    try:
        source = path.read_text(encoding="utf-8")
    except OSError as e:
        _error(f"Cannot read {path}: {e}", code)
    try:
        return parse(source, filename=str(path))
    except (SyntaxError, RecursionError) as e:
        if isinstance(e, SyntaxError) and not e.filename:
            e.filename = str(path)
        _error(e.pretty() if isinstance(e, PixSyntaxError) else format_syntax_error(e, path), code)


def _fail(exc: BaseException, verbose: bool = False, code: int = 1):
    _error(_failure_message(exc, verbose), code)


def _failure_message(exc: BaseException, verbose: bool = False) -> str:
    from pixlang.parser import PixAssertionError, PixRuntimeError
    from pixlang.watcher.engine import format_syntax_error
    if isinstance(exc, (SyntaxError, RecursionError)):
        msg = format_syntax_error(exc)
    else:
        msg = str(exc) or type(exc).__name__
    # Rejected inspections and user mistakes are explained by their message;
    # a traceback only helps when the failure is a bug in PixLang itself.
    expected = isinstance(exc, (PixAssertionError, PixRuntimeError, SyntaxError))
    if verbose and not expected:
        traceback.print_exception(type(exc), exc, exc.__traceback__)
    return msg


def _print_error(msg: str) -> None:
    S = Style(sys.stderr)
    print(f"\n  {S.red}✗ Error:{S.reset} {escape_controls(str(msg))}\n", file=sys.stderr)


def _error(msg, code: int = 1):
    _print_error(msg)
    sys.exit(code)


def _success(msg):
    S = Style()
    print(f"  {S.green}✓{S.reset} {msg}")


if __name__ == "__main__":
    main()
