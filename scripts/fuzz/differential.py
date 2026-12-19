"""One program, three front ends: the library (Executor.run and Executor.report), the command
line (`pixlang run --report json`) and the editor (`/api/run`). Verdict, measurements and
checks must agree, and the editor's reply must be strict JSON.

Usage: python scripts/fuzz/differential.py [programs=1500] [seed=1]
Runtime: about two minutes for 1500 programs. The editor needs `pip install -e ".[editor]"`.
"""
import contextlib
import io
import json
import math
import os
import random
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _support import CaseTimeout, Findings, cap_memory, time_limit  # noqa: E402

from pixlang import cli  # noqa: E402
from pixlang.commands import registry  # noqa: E402
from pixlang.editor.server import create_app  # noqa: E402
from pixlang.executor import Executor  # noqa: E402
from pixlang.parser import PixAssertionError, parse  # noqa: E402

TRICKY = ['a,b', 'q\\"uote', 'line1\\nline2', '=1+1', '@SUM(A1)', '+cmd', '-5', '\\t', 'é',
          '\u202e', '', '  lead', 'trail  ', '😀', 'semi;colon', 'back\\\\slash', 'cr\\rx',
          'nul\\0x', '$', '$$', '${x}', '$x:.2f', '#hash', "it's", 'a b', '0x10', '1e3', 'nan']
VALUES = ['1', '-1', '0', '2.5', '1e30', '(1e400 - 1e400)', '1e400', '-1e400', '(1 << 70)',
          '-(1 << 70)', 'true', 'false', '0.1', '-0.0', '1e-320']
NAMES = ["m1", "m2", "width_mm", "input", "verdict", "error", "failed_checks", "measure_input"]


def statement(rnd, depth=0):
    def text():
        return '"' + rnd.choice(TRICKY) + '"'

    kind = rnd.randrange(14)
    name = rnd.choice(NAMES)
    if kind in (0, 1):
        return f"MEASURE {name} {rnd.choice(VALUES)} {rnd.choice(['', 'mm', 'px', text()])}"
    if kind == 2:
        return f"MEASURE {name} {text()}"
    if kind == 3:
        return f"CHECK 1 < 2 {rnd.choice(['', text()])}"
    if kind in (4, 5):
        cond = rnd.choice(["1 > 2", "$x > 5", "3 < $x < 4", "$x == 99", "0"])
        return f"CHECK {cond} {rnd.choice(['', text()])}"
    if kind == 6:
        return f"VERDICT FAIL {text()}"
    if kind == 7:
        return "VERDICT"
    if kind == 8:
        return f"ASSERT {rnd.choice(['1 > 2', '$x > 5', '0'])} {rnd.choice(['', text()])}"
    if kind == 9:
        return f"ASSERT 1 < 2 {rnd.choice(['', text()])}"
    if kind == 10:
        return rnd.choice(["SET q (1 / 0)", "SET q $undefined", "SET q (1 << -1)", "BLUR 3",
                           "UNKNOWN_CMD 1"])
    if kind == 11:
        return f"CHECK ($undefined > 1) {text()}"
    if kind == 12 and depth < 2:
        body = "\n".join(" " + line for _ in range(rnd.randint(1, 3))
                         for line in statement(rnd, depth + 1).split("\n"))
        if rnd.random() < 0.5:
            return f"IF $x == 1\n{body}\nENDIF"
        return f"REPEAT {rnd.randint(0, 3)}\n{body}\nEND"
    return f"MEASURE {name} {rnd.choice(VALUES)}"


def finite(value):
    return None if isinstance(value, float) and not math.isfinite(value) else value


def canonical(doc):
    results = [(m["name"], finite(m["value"]), m["unit"] or None, m["line"])
               for m in doc["results"]]
    checks = [(c["text"], c["passed"], c["message"], [finite(o) for o in c["operands"]],
               c["line"]) for c in doc["checks"]]
    return doc["verdict"], results, checks


def library_form(source):
    executor = Executor(registry)
    error = None
    try:
        executor.run(parse(source))
    except Exception as exc:     # the run's error is part of the report being compared
        error = exc
    # a failed ASSERT is already a failed check, so it is a FAIL and not an ERROR
    report = executor.report(error=None if isinstance(error, PixAssertionError) else error)
    doc = {
        "verdict": report.verdict.value,
        "results": [{"name": m.name, "value": m.value, "unit": m.unit, "line": m.line}
                    for m in report.measurements],
        "checks": [{"text": c.text, "passed": c.passed, "message": c.message,
                    "operands": list(c.operands), "line": c.line} for c in report.checks],
    }
    return canonical(doc)


def refuse_constant(constant):
    raise ValueError(f"non-JSON constant {constant}")


def main(argv):
    programs = int(argv[1]) if len(argv) > 1 else 1500
    rnd = random.Random(int(argv[2]) if len(argv) > 2 else 1)
    cap_memory()
    findings = Findings()
    workdir = tempfile.mkdtemp(prefix="differential_")
    app = create_app(workdir, token="t", run_timeout=20.0)
    with app.test_client() as client:
        client.environ_base["HTTP_X_PIXLANG_TOKEN"] = "t"
        for n in range(programs):
            body = [statement(rnd) for _ in range(rnd.randint(1, 9))]
            source = "SET x 1\n" + "\n".join(body) + "\n"
            try:
                with time_limit(10):
                    library = library_form(source)
            except CaseTimeout:
                findings.note("TIMEOUT", source)
                continue
            path = os.path.join(workdir, f"p{n}.pxl")
            with open(path, "w", encoding="utf-8") as f:
                f.write(source)
            report_path = os.path.join(workdir, f"r{n}.json")
            try:
                with contextlib.redirect_stdout(io.StringIO()), \
                        contextlib.redirect_stderr(io.StringIO()):
                    cli.main(["run", path, "--no-preflight", "--report", report_path])
            except SystemExit:
                pass
            with open(report_path, encoding="utf-8") as f:
                command_line = canonical(json.load(f))
            reply = client.post("/api/run", json={"code": source})
            raw = reply.get_data(as_text=True)
            if reply.status_code != 200:
                findings.note(f"EDITOR HTTP {reply.status_code}", source + "\n" + raw[:200])
                continue
            try:
                payload = json.loads(raw, parse_constant=refuse_constant)
            except ValueError as exc:
                findings.note(f"EDITOR INVALID JSON ({str(exc)[:30]})", source + "\n" + str(exc))
                payload = json.loads(raw)
            editor = canonical(payload)
            findings.count("compared")
            if library != command_line:
                findings.note("LIBRARY vs CLI", f"{library}\n{command_line}\n{source}")
            elif library != editor:
                findings.note("LIBRARY vs EDITOR", f"{library}\n{editor}\n{source}")
            else:
                findings.count("agree")
    return findings.report(f"differential programs={programs}")


if __name__ == "__main__":
    sys.exit(main(sys.argv))
