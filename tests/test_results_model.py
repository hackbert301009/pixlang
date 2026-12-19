"""Verdicts, exit codes and report files of generated inspection programs against a small model."""
import csv
import io
import json
import random

import pytest

from pixlang import cli

PROGRAMS = 50
TRICKY = ['a,b', 'q\\"uote', 'line1\\nline2', '=1+1', '@SUM(A1)', '+cmd', '-5', '\\t', 'é',
          '', '  lead', 'trail  ', 'semi;colon', 'back\\\\slash', '$', '#hash', "it's", 'a b',
          '0x10', '1e3', 'nan', 'True']
VALUES = ['1', '-1', '0', '2.5', '1e30', '(1 << 70)', '-(1 << 70)', 'true', 'false', '0.1',
          '-0.0', '1e-320']
NAMES = ["m1", "m2", "width_mm", "input", "verdict", "error", "failed_checks", "xx"]
EXIT_CODES = {"PASS": 0, "FAIL": 1, "ERROR": 2}


def generate(rnd, depth=0):
    kind = rnd.randrange(14)
    name = rnd.choice(NAMES)

    def text():
        return '"' + rnd.choice(TRICKY) + '"'

    if kind in (0, 1):
        return ("M", f"MEASURE {name} {rnd.choice(VALUES)} {rnd.choice(['', 'mm', 'px', text()])}")
    if kind == 2:
        return ("M", f"MEASURE {name} {text()}")
    if kind == 3:
        return ("C+", f"CHECK 1 < 2 {rnd.choice(['', text()])}")
    if kind in (4, 5):
        cond = rnd.choice(["1 > 2", "$x > 5", "3 < $x < 4", "$x == 99", "0"])
        return ("C-", f"CHECK {cond} {rnd.choice(['', text()])}")
    if kind == 6:
        return ("V-", f"VERDICT FAIL {text()}")
    if kind == 7:
        return ("V", "VERDICT")
    if kind == 8:
        return ("A-", f"ASSERT {rnd.choice(['1 > 2', '$x > 5', '0'])} {rnd.choice(['', text()])}")
    if kind == 9:
        return ("A+", f"ASSERT 1 < 2 {rnd.choice(['', text()])}")
    if kind == 10:
        return ("E", rnd.choice(["SET q (1 / 0)", "SET q $undefined", "SET q (1 << -1)",
                                 "BLUR 3", "UNKNOWN_CMD 1"]))
    if kind == 11:
        return ("CE", f"CHECK ($undefined > 1) {text()}")
    if kind == 12 and depth < 2:
        body = [generate(rnd, depth + 1) for _ in range(rnd.randint(1, 3))]
        if rnd.random() < 0.5:
            return ("IF", "IF $x == 1", body)
        return ("REP", f"REPEAT {rnd.randint(0, 3)}", body)
    return ("M", f"MEASURE {name} {rnd.choice(VALUES)}")


def lines(stmts, indent=""):
    out = []
    for s in stmts:
        if s[0] in ("IF", "REP"):
            out.append(indent + s[1])
            out += lines(s[2], indent + "  ")
            out.append(indent + ("ENDIF" if s[0] == "IF" else "END"))
        else:
            out.append(indent + s[1])
    return out


def model_verdict(stmts):
    """ERROR beats FAIL beats PASS; a failed ASSERT or an error ends the run."""
    state = {"fail": False, "error": False, "stop": False}

    def run(block, repeat=1):
        for _ in range(repeat):
            for s in block:
                if state["stop"]:
                    return
                kind = s[0]
                if kind in ("C-", "V-"):
                    state["fail"] = True
                elif kind == "A-":
                    state["fail"] = state["stop"] = True
                elif kind in ("E", "CE"):
                    state["error"] = state["stop"] = True
                elif kind == "IF":
                    run(s[2])
                elif kind == "REP":
                    run(s[2], int(s[1].split()[1]))

    run(stmts)
    return "ERROR" if state["error"] else "FAIL" if state["fail"] else "PASS"


def strict_json(text):
    def refuse(constant):
        raise ValueError(f"non-standard JSON constant {constant}")
    return json.loads(text, parse_constant=refuse)


def invoke(*argv):
    try:
        cli.main(list(argv))
    except SystemExit as exc:
        return exc.code or 0
    return 0


def programs():
    rnd = random.Random(1)
    for _ in range(PROGRAMS):
        stmts = [generate(rnd) for _ in range(rnd.randint(1, 10))]
        yield stmts, "SET x 1\n" + "\n".join(lines(stmts)) + "\n"


def test_verdict_exit_code_and_reports_follow_the_model(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    seen = set()
    for n, (stmts, source) in enumerate(programs()):
        want = model_verdict(stmts)
        seen.add(want)
        script = tmp_path / f"p{n}.pxl"
        script.write_text(source, encoding="utf-8")
        reports = {ext: tmp_path / f"r{n}.{ext}" for ext in ("json", "csv", "txt")}
        argv = ["run", str(script), "--no-preflight"]
        for path in reports.values():
            argv += ["--report", str(path)]
        assert invoke(*argv) == EXIT_CODES[want], source
        capsys.readouterr()

        doc = strict_json(reports["json"].read_text(encoding="utf-8"))
        assert doc["verdict"] == want, source

        with open(reports["csv"], encoding="utf-8", newline="") as f:
            rows = list(csv.reader(io.StringIO(f.read())))
        assert len(rows) == 2 and all(len(r) == len(rows[0]) for r in rows), source
        header = dict(zip(rows[0], rows[1]))
        if len(set(rows[0])) == len(rows[0]):      # see test_csv_headers_are_unique
            assert header["verdict"] == want, source
        assert want in reports["txt"].read_text(encoding="utf-8")
    assert seen == {"PASS", "FAIL", "ERROR"}


@pytest.mark.xfail(strict=True, reason="measurements named like fixed CSV columns repeat a "
                   "header; fixed by the reports work on the verdict branch (F10)")
def test_csv_headers_are_unique(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "p.pxl").write_text("MEASURE input 1\nMEASURE measure_input 2\n")
    invoke("run", "p.pxl", "--no-preflight", "--report", "r.csv")
    header = next(csv.reader((tmp_path / "r.csv").open(encoding="utf-8", newline="")))
    assert len(set(header)) == len(header), header
