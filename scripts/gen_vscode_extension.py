"""Generate the registry-derived files of the VS Code extension in editors/vscode.

    python scripts/gen_vscode_extension.py           # write the files
    python scripts/gen_vscode_extension.py --check   # fail when the committed files are stale

The extension has no build step and no runtime dependencies, so what it knows about the language
(command names, signatures, parameter help, the grammar's command list) is copied out of the
registry and committed. tests/test_vscode_extension_data.py runs the check.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXTENSION = ROOT / "editors" / "vscode"
COMMANDS_JSON = EXTENSION / "data" / "commands.json"
GRAMMAR_JSON = EXTENSION / "syntaxes" / "pixlang.tmLanguage.json"

# Keywords that open, close or redirect a block of statements.
CONTROL = ["IF", "ELIF", "ELSE", "ENDIF", "REPEAT", "WHILE", "FOR", "TO", "STEP", "END",
           "FUNC", "ENDFUNC", "RETURN", "BREAK", "CONTINUE", "ROI", "ROI_RESET", "FRAME", "WITH"]
# Module keywords get the scope themes give to `import`.
MODULE = ["IMPORT", "EXPORT", "FROM", "AS", "INCLUDE", "GLOBAL"]
# Statements that are not commands: they declare, check or select.
STATEMENT = ["SET", "ALLOC", "BUF", "USE", "FREE", "ASSERT", "MEASURE", "CHECK", "VERDICT",
             "LOAD_GLOB", "SAVE_EACH"]
OPERATOR_WORDS = ["and", "or", "not"]
CONSTANTS = ["true", "false"]
# Statements whose next word names a variable they create.
DECLARING = ["SET", "ALLOC", "BUF", "FOR", "GLOBAL"]

FILE_TYPE = "pixlang"
SCOPE = "source.pixlang"

IDENT = r"[A-Za-z_][A-Za-z0-9_]*"


def language_payload() -> dict:
    """What the editor's /api/language route serves, read through the public route."""
    from pixlang.editor.server import create_app
    token = "generator"
    with tempfile.TemporaryDirectory() as workspace:
        app = create_app(workspace, token=token, plugins=False)
        client = app.test_client()
        response = client.get("/api/language", headers={"X-PixLang-Token": token})
        if response.status_code != 200:
            raise SystemExit(f"/api/language answered {response.status_code}")
        return response.get_json()


def build_commands(payload: dict) -> dict:
    from pixlang.memory import DTYPES
    commands = []
    for c in payload["commands"]:
        if c["source"] != "builtin":
            continue
        params = [{"name": p["name"], "type": p["type"], "default": p["default"],
                   "optional": p["optional"], "choices": p["choices"], "unit": p["unit"],
                   "doc": p["doc"]} for p in c["params"]]
        commands.append({"name": c["name"], "category": c["category"], "usage": c["usage"],
                         "summary": c["summary"], "params": params, "defines": c["defines"]})
    return {"keywords": payload["keywords"], "dtypes": list(DTYPES), "commands": commands}


def classify_keywords(keywords) -> None:
    known = set(CONTROL + MODULE + STATEMENT + OPERATOR_WORDS + CONSTANTS)
    unplaced = sorted(set(keywords) - known)
    if unplaced:
        raise SystemExit(
            f"Keywords without a grammar scope: {', '.join(unplaced)}. "
            "Add them to a list at the top of scripts/gen_vscode_extension.py.")
    stale = sorted(known - set(keywords))
    if stale:
        raise SystemExit(f"The generator lists words the lexer no longer reserves: {', '.join(stale)}.")


def words(names) -> str:
    return r"\b(" + "|".join(sorted(names, key=lambda n: (-len(n), n))) + r")\b"


def build_grammar(data: dict) -> dict:
    classify_keywords(data["keywords"])
    command_names = [c["name"] for c in data["commands"]]

    def name(scope: str) -> str:
        return f"{scope}.{FILE_TYPE}"

    repository = {
        "line-continuation": {
            "match": r"\\(?=[ \t]*(#.*)?$)",
            "name": name("punctuation.separator.continuation.line")},
        "comment": {
            "begin": "#", "end": "$", "name": name("comment.line.number-sign"),
            "beginCaptures": {"0": {"name": name("punctuation.definition.comment")}}},
        "string": {
            "begin": '"', "end": '"|$', "name": name("string.quoted.double"),
            "beginCaptures": {"0": {"name": name("punctuation.definition.string.begin")}},
            "endCaptures": {"0": {"name": name("punctuation.definition.string.end")}},
            "patterns": [{"match": r"\\(x[0-9A-Fa-f]{2}|u[0-9A-Fa-f]{4}|.)",
                          "name": name("constant.character.escape")}]},
        "variable": {
            "match": r"(\$)[A-Za-z_][A-Za-z0-9_]*",
            "name": name("variable.other.readwrite"),
            "captures": {"1": {"name": name("punctuation.definition.variable")}}},
        "number": {"patterns": [
            {"match": r"(?<![\w.)\]])-?0[xX][0-9A-Fa-f_]+(?![\w.])",
             "name": name("constant.numeric.hex")},
            {"match": r"(?<![\w.)\]])-?0[bB][01_]+(?![\w.])",
             "name": name("constant.numeric.binary")},
            {"match": r"(?<![\w.)\]])-?(?:\d+\.\d+(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?"
                      r"|\d+[eE][+-]?\d+)(?![\w.])",
             "name": name("constant.numeric.float")},
            {"match": r"(?<![\w.)\]])-?\d+(?![\w.])", "name": name("constant.numeric.integer")}]},
        "constant": {"match": words(CONSTANTS), "name": name("constant.language")},
        "function-definition": {
            "match": rf"\b(FUNC)\s+({IDENT})",
            "captures": {"1": {"name": name("keyword.control")},
                         "2": {"name": name("entity.name.function")}}},
        "declaration": {
            "match": rf"\b({'|'.join(DECLARING)})[ \t]+({IDENT})",
            "captures": {"1": {"patterns": [{"include": "#control"}, {"include": "#module"},
                                            {"include": "#statement"}]},
                         "2": {"name": name("variable.other.readwrite")}}},
        "control": {"match": words(CONTROL), "name": name("keyword.control")},
        "module": {"match": words(MODULE), "name": name("keyword.control.import")},
        "statement": {"match": words(STATEMENT), "name": name("keyword.other")},
        "operator-word": {"match": words(OPERATOR_WORDS),
                          "name": name("keyword.operator.logical")},
        "command": {"match": words(command_names), "name": name("support.function")},
        "other-command": {"match": r"\b[A-Z][A-Z0-9_]+\b(?=[ \t]|$)",
                          "name": name("entity.name.function")},
        "function-call": {"match": rf"(?<![\w$]){IDENT}(?=\()",
                          "name": name("entity.name.function.call")},
        "named-argument": {"match": rf"\b({IDENT})(?==(?!=))",
                           "name": name("variable.parameter")},
        "dtype": {"match": words(data["dtypes"]), "name": name("storage.type")},
        "register": {"match": r"(?<![\w$])_(?!\w)", "name": name("variable.language")},
        "operator": {"patterns": [
            {"match": r"==|!=|<=|>=|<(?!<)|>(?!>)", "name": name("keyword.operator.comparison")},
            {"match": r"&&|\|\||!", "name": name("keyword.operator.logical")},
            {"match": r"<<|>>|&|\||\^|~", "name": name("keyword.operator.bitwise")},
            {"match": r"//|[+\-*/%]", "name": name("keyword.operator.arithmetic")},
            {"match": "=", "name": name("keyword.operator.assignment")}]},
        "punctuation": {"patterns": [
            {"match": r"[()\[\]]", "name": name("punctuation.section.brackets")},
            {"match": r"[,:.]", "name": name("punctuation.separator")}]},
        "bare-word": {"match": IDENT, "name": name("variable.other.bare")},
    }
    order = ["line-continuation", "comment", "string", "variable", "number", "constant",
             "function-definition", "declaration", "control", "module", "statement",
             "operator-word", "command", "other-command", "function-call", "named-argument",
             "dtype", "register", "operator", "punctuation", "bare-word"]
    return {"$schema": "https://raw.githubusercontent.com/martinring/tmlanguage/master/"
                       "tmlanguage.json",
            "name": "PixLang", "scopeName": SCOPE, "fileTypes": ["pxl"],
            "patterns": [{"include": f"#{key}"} for key in order],
            "repository": repository}


def render(document: dict) -> str:
    return json.dumps(document, indent=2, ensure_ascii=False) + "\n"


def generated_files() -> dict:
    data = build_commands(language_payload())
    return {COMMANDS_JSON: render(data), GRAMMAR_JSON: render(build_grammar(data))}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true",
                        help="write nothing; exit 1 when a committed file differs")
    args = parser.parse_args(argv)
    stale = []
    for path, text in generated_files().items():
        current = path.read_text(encoding="utf-8") if path.exists() else None
        if current == text:
            continue
        stale.append(path)
        if not args.check:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
    for path in stale:
        shown = path.relative_to(ROOT) if ROOT in path.parents else path
        print(f"{'stale' if args.check else 'wrote'}: {shown}")
    if stale and args.check:
        print("Run: python scripts/gen_vscode_extension.py", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
