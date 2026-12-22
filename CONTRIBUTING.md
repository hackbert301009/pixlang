# Contributing to PixLang

## Setup

```bash
git clone https://github.com/hackbert301009/pixlang && cd pixlang
pip install -e ".[dev,editor]"      # dev: pytest, pytest-cov, ruff, playwright; editor: flask
```

Python 3.9 to 3.13 are supported and CI runs all of them, so no syntax newer than 3.9.

## Tests and lint

```bash
pytest                              # whole suite; must stay green
pytest tests/test_chained_comparison.py -k middle   # one file / one test
ruff check pixlang tests scripts    # must report nothing
```

CI (`.github/workflows/ci.yml`, on pushes to `main` and on pull requests; a newer push cancels the older run) has these jobs:

- `test`: `pytest --cov=pixlang` on Python 3.9 to 3.13, then a check that the run left no untracked files in the checkout.
- `lowest-versions`: the suite on Python 3.9 with the oldest version every dependency allows.
- `package`: builds the sdist and wheel, runs `twine check --strict`, and installs the wheel into clean environments (`scripts/check_package.py`): without extras, to see the messages for a missing flask or onnxruntime, then with `[editor]`, to start the editor and request its page, a script and the examples. Run it locally with `python -m build --outdir dist && python scripts/check_package.py dist`.
- `lint`: `ruff check pixlang tests scripts`.

Actions are pinned by tag. Pinning them to commit SHAs is a follow-up. Run the commands above before you push,
and run the suite once on the oldest supported Python, because some standard-library calls only exist in
newer versions (`Path.read_text(newline=)` is 3.13+, which CI caught after local runs on 3.13 passed):

```bash
uv venv --python 3.9 .venv39 && uv pip install --python .venv39/bin/python -e ".[dev,editor]"
.venv39/bin/python -m pytest
```

## Browser tests

The editor's front end is tested in a real Chromium through Playwright (`tests/test_editor_*_ui.py`,
`test_editor_accessibility.py`, `test_editor_phone_layout.py`, ...). Playwright comes with the `dev` extra;
the browser does not. Either let Playwright download one, or point at one you already have:

```bash
python -m playwright install --with-deps chromium       # downloads into Playwright's cache
export PIXLANG_TEST_CHROMIUM=/path/to/chrome            # optional: use this executable instead
pytest -k "editor and not api"                          # or the whole suite
```

Without Playwright or a Chromium these tests skip, so a run on a laptop stays green. When `CI` or
`PIXLANG_REQUIRE_BROWSER=1` is set, a missing browser fails the run instead; CI sets the first, so the
browser tests cannot silently stop running. `PIXLANG_REQUIRE_BROWSER=0` turns that off again, which the
matrix jobs without a browser use. Tests that touch the browser take the `chromium` fixture (or
`playwright_api()` and `launch_chromium()` from `tests/conftest.py`) and never launch it themselves.

CI runs the whole suite with a browser on Python 3.12 and the rest of the matrix without, to keep the
five jobs short (a browser adds a download and a few minutes). Python version does not change what
the browser sees.

## Dependency floors

`pyproject.toml` names the oldest versions PixLang supports, and CI installs exactly those on Python 3.9
(`uv pip install --resolution lowest-direct -e ".[dev,editor]"`) next to the newest ones. Raise a floor only
with evidence: the first version that passes the whole suite. OpenCV 4.10.0.84 is the floor because earlier
wheels cannot be imported next to NumPy 2. OpenCV 4.x and 5.x differ in text metrics, rasteriser strokes and
fixed-point interpolation, so tests that read pixels must not assume one release's exact values.

## Code style

- No banner or section-divider comments. They add noise and go stale.
- Comments say why, never what. The code already says what.
- No version numbers in code, names, docstrings or test file names. They are wrong after the next release.
- Docstrings only where the name and signature do not already say it. No `Returns:` blocks, and `Args:` only in a command's docstring (see below), where the editor shows it on hover.
- No `except Exception` outside a thread or process boundary. Catch what you can handle, so bugs stay visible.
- No `getattr(x, "attr", None)` for attributes the type defines. It hides typos and type changes.
- Search for an existing helper before writing one.
- Name magic numbers (`DISPLAY_DIGITS = 6`). The name says what the number means.

## Public API

What a package exports (its `__init__.py` / `__all__`) is the public API. Names with a leading underscore are private to their module's package: never import them from another package. If you need one, export a proper name instead.

## Error messages

- Say what went wrong and what to do, in one line: `Unknown command 'TRESHOLD'. Did you mean: THRESHOLD?`
- Point at the source: `file:line:col`, or `line N` inside a running pipeline.
- Command handlers reject bad arguments or input with `raise CommandError("LOAD", "Could not read image: 'a.png'")` (`pixlang.commands.errors`). It renders as `[LOAD] Could not read image: 'a.png'`, carries `command` and `message`, and is a `ValueError`, so `except ValueError` keeps working. Do not write the bracket prefix by hand.
- The executor wraps command failures as `[PixLang] Error at line N ... (CMD args): reason`; read `exc.message` / `exc.command` rather than stripping prefixes from the text.
- Expected failures (a failed ASSERT, a user typo, a bad file) print the message only. A traceback is for bugs in PixLang itself.
- Quote the user's value and show valid choices when there is a fixed set.

## Adding a command

1. Write the function in `pixlang/commands/builtin.py` (or `lowlevel.py` for hardware-near ones) inside the `_register_*` function of its theme (`_register_filters`, `_register_geometry`, ...), decorated with `@_command(r, "NAME")`. The first parameter is the image. Later ones are the DSL arguments; type annotations drive argument coercion and the usage line. Add `_ctx` to receive the executor context.
2. Add the name to `CATEGORIES` in `builtin.py`; it is what `pixlang commands` and the editor group by.
3. Make the docstring's first line `NAME args — description`. It becomes the command summary shown by `pixlang commands` and the editor hover. Describe the parameters in an `Args:` section, one `name (unit): sentence` entry each (the unit is optional; a deeper-indented line continues the sentence). The editor shows them when a user hovers an argument or types in a call, so every parameter of a measuring command needs one. `tests/test_param_docs.py` checks that the names match the declared parameters.
4. Parameters that hold file paths are called `path`, as in `LOAD`, `SAVE` and `HISTOGRAM_SAVE`. Write images with `write_image` from `pixlang.commands.image`, which checks the extension and creates directories.
5. Return a new array and keep metadata (contours, ...); `_command` carries it over for bare arrays. Commands that move pixels (resize, crop, rotate, ...) go into `GEOMETRY_CHANGING`; the registry then drops contours and components. `tests/test_command_geometry.py` lists every command, so add yours there. Plugins pass `geometry="preserves"` to `register` when output pixels stay where they were (the default is `"changes"`).
6. A command that writes variables or buffers into the context declares them: `defines=("cal_n", ...)` and `buffers=("cal_edges",)`, with `{param}` for names built from an argument (`"{prefix}_mean"`). The linter and the editor's autocomplete rely on it, `tests/test_command_declarations.py` runs each declaring command and compares, and the docstring must mention every declared name.
7. Parameters that are image positions are declared as `points=(("x", "y"),)` (one pair per position; `("x", None)` for a single axis), so that `FRAME` can move them. A parameter pair named like a position (`x`, `y`, `x1`, `cx`, `search_x`, ...) must be declared, or the command says `points=()` when it means something else; `tests/test_frame_points.py` fails otherwise.
8. A command that can run for long (loops over blobs or pixels, native model runs) takes `_ctx` and calls `check_cancel(_ctx)` from `pixlang.commands.cancel` between units of work. The editor puts its cancel `threading.Event` into the context under `CANCEL_KEY` (`"cancel"`); the call raises `RunCancelled` once the time limit has passed, and does nothing when the run cannot be cancelled. A single native call that never returns (a huge kernel) cannot be interrupted, so bound its input instead (`pixlang.commands.limits`).
9. Add tests next to the related ones (`tests/test_cmd_builtin_robust.py`, `tests/test_commands_lowlevel.py`) using `registry.invoke(name, image, args, ctx)`.
10. List the command in `README.md` / `docs/LANGUAGE.md` if users need to know about it, and add a CHANGELOG entry.

Plugins register commands the same way through `registry.register("NAME", source="my_plugin")`; see `plugins_example/`.

## Adding a test

- Name the file after its subject (`test_chained_comparison.py`), never after a release.
- Write the failing regression test first, watch it fail, then fix.
- Assert observable results (values, output, exit codes), not private state. Use the public API: `parse`, `Executor`, `Linter`, `cli.main(argv)`.
- Call the CLI in-process through `pixlang.cli.main(argv)` with `capsys` and `monkeypatch.chdir(tmp_path)`. Keep subprocess tests for smoke checks.
- Build files under `tmp_path` and anchor other paths on `Path(__file__)`. Tests must pass from any working directory.
- Seed randomness (`np.random.default_rng(0)`). A test that fails sometimes is worse than none.
- Property tests use `hypothesis` with the shared settings in `tests/strategies.py` (`property_settings`: seeded, no deadline, no example database), strategies from the same module, and bounded sizes instead of clocks. Slow fuzzers live in `scripts/fuzz/`.
- Mark known bugs with `@pytest.mark.xfail(strict=True, reason=...)` so the fix flips the test.

## Commits and pull requests

- Small, separate commits; each one builds and passes the tests. Do not mix a refactor with a fix.
- A fix comes with its test, in the same commit or the one before it.
- Commit subject in the imperative; the body explains why.
- User-visible changes (syntax, CLI flags, messages, new commands) get an entry in `CHANGELOG.md` under `[Unreleased]` and an update to `docs/LANGUAGE.md` or the README.
- In the pull request, say what changed, why, and how you checked it.
