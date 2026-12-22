# pixlang/batch/engine.py
"""Batch runs: one pipeline run per file matched by the pipeline's LOAD_GLOB.

BatchRunner statically walks the AST (recursively through every block type)
for a LOAD_GLOB command and expands its literal pattern relative to the
pipeline file; nothing is executed for discovery. It then runs the whole
pipeline once per matched file with ``ctx["batch_override"]`` set, which
LOAD_GLOB (pixlang.commands.batchio) loads instead of re-globbing. Config and
--var variables apply to every run and the plugin loader is shared.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Iterator, List, Optional, Sequence

from pixlang.commands.batchio import BATCH_OUTPUTS_KEY, expand_pattern, update_batch_ctx
from pixlang.commands.templates import (
    TemplateError,
    common_base,
    input_fields,
    refuse_collisions,
    render_template,
)
from pixlang.display import escape_controls, escape_name
from pixlang.executor.reports import format_operands, report_for
from pixlang.executor.results import RunReport, Verdict, enforce_required_checks, exit_code


def iter_commands(nodes: Any) -> Iterator[Any]:
    """Yield every Command node in source order, recursing into nested blocks.

    Any attribute holding an AST node, or a list/tuple containing AST nodes
    (``body``, ``else_body``, ``elifs`` ...), is traversed, so block types
    added later are covered without changes here.
    """
    from pixlang.parser.ast_nodes import ASTNode, Command

    stack = [nodes]
    seen = set()
    while stack:
        item = stack.pop()
        if isinstance(item, (list, tuple)):
            stack.extend(reversed(item))
            continue
        if not isinstance(item, ASTNode) or id(item) in seen:
            continue
        seen.add(id(item))
        if isinstance(item, Command):
            yield item
            continue
        children = [v for v in vars(item).values() if isinstance(v, (ASTNode, list, tuple))]
        stack.extend(reversed(children))


def find_glob_commands(pipeline: Any) -> list:
    root = getattr(pipeline, "commands", pipeline)
    return [c for c in iter_commands(root) if c.name.upper() == "LOAD_GLOB"]


def _literal_template(cmd: Any) -> Optional[str]:
    """The template of a SAVE_EACH call written as a string literal, else ``None``."""
    from pixlang.parser.ast_nodes import Literal
    if cmd.name.upper() != "SAVE_EACH":
        return None
    arg = cmd.args[0] if cmd.args else cmd.named.get("template")
    arg = arg.value if isinstance(arg, Literal) else arg
    return arg if isinstance(arg, str) else None


def _literal_vars(pipeline: Any, variables: Optional[dict]) -> dict:
    """Variables known statically: config/--var values, then top-level SET literals."""
    from pixlang.parser.ast_nodes import ASTNode, SetVar
    known = dict(variables or {})
    for stmt in getattr(pipeline, "commands", []):
        if isinstance(stmt, SetVar) and not isinstance(stmt.value, ASTNode):
            known[stmt.var_name] = stmt.value
    return known


def static_glob_pattern(pipeline: Any, variables: Optional[dict] = None) -> Optional[str]:
    """Return the LOAD_GLOB pattern of *pipeline* without executing it (or None)."""
    from pixlang.parser.ast_nodes import BareIdent, VarRef
    cmds = find_glob_commands(pipeline)
    if not cmds:
        return None
    cmd = cmds[0]
    if len({repr((c.args, c.named)) for c in cmds}) > 1:
        print(f"  warning: {len(cmds)} different LOAD_GLOB commands; batch uses the one "
              f"on line {cmd.line}", file=sys.stderr)
    given = list(cmd.args) + ([cmd.named["pattern"]] if "pattern" in cmd.named else [])
    if len(given) != 1:
        raise RuntimeError(f"[Batch] LOAD_GLOB (line {cmd.line}) takes exactly one pattern")
    arg = given[0]
    known = _literal_vars(pipeline, variables)
    if isinstance(arg, VarRef):
        if arg.var_name not in known:
            raise RuntimeError(
                f"[Batch] LOAD_GLOB pattern ${arg.var_name} (line {cmd.line}) must be a "
                f"string literal or a variable set by SET/config/--var."
            )
        arg = known[arg.var_name]
    elif isinstance(arg, BareIdent):
        arg = known.get(arg.name, arg.name)
    return str(arg)


class BatchRunner:
    """
    Run a pipeline once per file matched by its LOAD_GLOB pattern.

    Usage (internal, called from CLI):
        runner = BatchRunner(pipeline, registry, verbose=True,
                             plugin_loader=loader, pipeline_path=path,
                             variables=cfg.variables)
        summary = runner.run()
    """

    def __init__(self, pipeline, registry, verbose=False, plugin_loader=None,
                 pipeline_path=None, variables: Optional[dict] = None, stream=None,
                 require_checks: int = 0):
        self.pipeline       = pipeline
        self.registry       = registry
        self.verbose        = verbose
        self.plugin_loader  = plugin_loader
        self.pipeline_path  = Path(pipeline_path) if pipeline_path else None
        self.variables      = dict(variables or {})
        self.stream         = stream
        self.require_checks = require_checks
        self.reports: List[RunReport] = []
        self.model_sessions: dict = {}   # shared, so a model is loaded once per batch
        self.outputs: dict = {}          # SAVE_EACH target -> input that wrote it, for the whole batch

    @property
    def exit_code(self) -> int:
        return exit_code(r.verdict for r in self.reports)

    @property
    def pipeline_dir(self) -> Path:
        return self.pipeline_path.parent if self.pipeline_path else Path(".")

    def discover(self) -> List[Path]:
        """Statically resolve the files this batch will process."""
        pattern = static_glob_pattern(self.pipeline, self.variables)
        if pattern is None:
            return []
        return expand_pattern(pattern, self.pipeline_dir)

    def check_outputs(self, report_specs: Sequence[str] = ()) -> None:
        """Refuse a batch whose output templates give two inputs one file, before it runs.

        Covers the ``--report`` templates and every SAVE_EACH whose template is
        a literal; templates that read variables are checked while the batch runs.
        """
        from pixlang.executor.reports import check_report_templates
        files = [str(f) for f in self.discover()]
        check_report_templates(report_specs, files)
        base = common_base(files)
        known = _literal_vars(self.pipeline, self.variables)
        for cmd in iter_commands(getattr(self.pipeline, "commands", self.pipeline)):
            template = _literal_template(cmd)
            if template is None:
                continue
            targets = []
            for index, source in enumerate(files):
                fields = {**known, **input_fields(source, index, base)}
                try:
                    targets.append(render_template(template, fields))
                except TemplateError:
                    break                    # reads a variable only the run knows
            else:
                refuse_collisions(targets, files, template, "SAVE_EACH")

    def _executor(self):
        from pixlang.commands.ml import SESSIONS_KEY
        from pixlang.executor import Executor
        ex = Executor(
            registry=self.registry, verbose=self.verbose,
            plugin_loader=self.plugin_loader, pipeline_path=self.pipeline_path,
        )
        ex.context["pipeline_dir"] = self.pipeline_dir
        ex.context["verbose"] = self.verbose
        ex.context["vars"].update(self.variables)
        ex.context[SESSIONS_KEY] = self.model_sessions
        ex.context[BATCH_OUTPUTS_KEY] = self.outputs
        return ex

    def run(self) -> dict:
        """
        Execute the batch pipeline.

        If the pipeline contains LOAD_GLOB, runs once per matched file.
        Otherwise falls back to a single normal run.

        Returns a summary dict: {total, ok, failed, files}.
        """
        from pixlang._style import Style
        out = self.stream if self.stream is not None else sys.stdout
        st = Style(out)

        self.reports = []
        if not find_glob_commands(self.pipeline):
            ex = self._executor()
            ex.run(self.pipeline)
            self.reports.append(enforce_required_checks(ex.report(), self.require_checks))
            return {"total": 1, "ok": 1, "failed": 0, "files": []}

        batch_files = self.discover()
        if not batch_files:
            pattern = static_glob_pattern(self.pipeline, self.variables)
            raise FileNotFoundError(
                f"[Batch] LOAD_GLOB pattern '{pattern}' matched no files "
                f"(searched from {self.pipeline_dir})."
            )

        results = {"total": len(batch_files), "ok": 0, "failed": 0, "files": []}
        print(f"\n  Batch mode: {len(batch_files)} file(s)\n", file=out)

        for idx, file_path in enumerate(batch_files):
            label = f"[{idx+1}/{len(batch_files)}] {file_path.name}"
            ex = self._executor()
            failure = None
            try:
                ex.context["batch_files"] = batch_files
                ex.context["batch_override"] = file_path
                update_batch_ctx(ex.context, file_path, idx)
                ex.run(self.pipeline)
                results["ok"] += 1
                results["files"].append({"path": str(file_path), "ok": True})
            except Exception as e:      # one bad file must not end the batch
                failure = e
                results["failed"] += 1
                results["files"].append({"path": str(file_path), "ok": False, "error": str(e)})
            report = enforce_required_checks(report_for(ex, failure, input_path=str(file_path)),
                                    self.require_checks)
            self.reports.append(report)
            print(self._file_line(report, label, st), file=out)

        counts = {v: sum(r.verdict is v for r in self.reports) for v in Verdict}
        print(f"\n  {len(batch_files)} files: {counts[Verdict.PASS]} pass, "
              f"{counts[Verdict.FAIL]} fail, {counts[Verdict.ERROR]} error\n", file=out)
        return results

    @staticmethod
    def _file_line(report: RunReport, label: str, st) -> str:
        label = escape_name(label)
        if report.verdict is Verdict.PASS:
            note = "" if report.checks_evaluated else f"  {st.yellow}(no check evaluated){st.reset}"
            return f"  {st.green}✓{st.reset}  PASS   {label}{note}"
        if report.verdict is Verdict.ERROR:
            first = escape_controls((report.error or "").splitlines()[0]) if report.error else ""
            return f"  {st.yellow}✗{st.reset}  ERROR  {label}  → {first}"
        failed = report.failed_checks
        why = escape_controls(failed[0].message or failed[0].text)
        more = f" (+{len(failed) - 1} more)" if len(failed) > 1 else ""
        values = (f"  [{format_operands(failed[0])}]"
                  if failed[0].operands and not failed[0].message else "")
        return f"  {st.red}✗{st.reset}  FAIL   {label}  → {why}{values}{more}"
