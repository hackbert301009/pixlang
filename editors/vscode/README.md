# PixLang for Visual Studio Code

Highlighting, hover help, completion and lint problems for [PixLang](../../README.md) pipelines (`.pxl` files).

> **Not published yet.** The extension is not on the Visual Studio Marketplace or Open VSX. Install it
> from a `.vsix` you build yourself (below).

## What you get

- **Highlighting** for every registered command, block keywords (`IF`/`ELIF`/`ELSE`/`ENDIF`, `REPEAT`, `WHILE`, `FOR`, `END`, `FUNC`/`ENDFUNC`, `ROI`/`ROI_RESET`, `FRAME`, `WITH`), `IMPORT`/`EXPORT`, strings, numbers, `$variables`, `name=value` arguments, `#` comments, operators, bare words (`any`, `h`) and dtype words (`u8`, `f32`).
- **Editing**: `#` comment toggling, bracket and quote pairs, indentation after block keywords, folding by block, and a word pattern that keeps the `$` of a variable.
- **Hover** on a command shows its usage line, summary and the help of every parameter (type, unit, default, choices). Hover on an argument, by position or as `name=value`, shows that parameter.
- **Completion** of command names and keywords at the start of a line, of `name=` for the parameters a call has not given yet, of the choices of a parameter (after `polarity=`, or at the next positional slot), and of `$variables`.
- **Problems** from `pixlang lint`, shown when a file is opened and when it is saved.

## Install from a `.vsix`

```bash
cd editors/vscode
npx @vscode/vsce package          # writes pixlang-<version>.vsix
code --install-extension pixlang-*.vsix
```

Or run it straight from the folder: open `editors/vscode` in VS Code and press `F5` (Extension Development Host).

The package holds only `extension.js`, `lib/`, `data/commands.json`, the grammar, the language configuration, the icons and this file (`.vscodeignore` lists them). It has no runtime dependencies and no build step.

## Settings

| Setting | Default | Meaning |
|---|---|---|
| `pixlang.path` | `pixlang` | The executable that lints. A bare name is looked up on `PATH`; use a full path for a virtual environment. Machine scope: a workspace cannot set it. |
| `pixlang.lint.enabled` | `true` | Run `pixlang lint` on open and save. |

When the executable cannot be found you get one message per session and linting stays off; everything else keeps working. Linting is also off in an untrusted workspace, because `pixlang lint` reads the project's `pixlang.toml`. The extension never lets a plugin run: it always passes `--no-plugins`, so a command from a project's `*.plugins.py` shows up as a PX011 warning that names the file instead of being loaded. A bare `pixlang.path` is resolved against `PATH` only (on Windows the working directory is not searched, so a `pixlang.exe` next to a downloaded pipeline is ignored), and a report that is not the documented shape is ignored (at most 5000 findings are shown). The command **PixLang: Lint This File** runs it on demand. It reads the file from disk, so unsaved edits show up after a save.

## Colours

The grammar uses standard TextMate scopes, so every theme colours it. The choices are deliberate:

| Token | Scope |
|---|---|
| command (`BLUR`, `CALIPER`) | `support.function` |
| block keyword (`IF`, `END`, `FRAME`) | `keyword.control` |
| `IMPORT`, `EXPORT`, `FROM`, `INCLUDE` | `keyword.control.import` |
| `SET`, `ALLOC`, `ASSERT`, `CHECK` | `keyword.other` |
| `and`, `or`, `not` | `keyword.operator.logical` |
| `$variable`, a name after `SET` / `FOR` | `variable.other.readwrite` |
| `name=` of a named argument | `variable.parameter` |
| bare word (`any`, `mode`) | `variable.other.bare` |
| number | `constant.numeric.integer` / `.float` / `.hex` / `.binary` |
| `true`, `false` | `constant.language` |
| dtype (`u8`, `f32`) | `storage.type` |
| `"string"`, escape | `string.quoted.double`, `constant.character.escape` |
| `# comment` | `comment.line.number-sign` |
| user function (`FUNC name`, `name(`) and plugin commands | `entity.name.function` |
| `_` (the current image) | `variable.language` |

## Where the data comes from

What the extension knows about the language is generated from the command registry, the same source as the browser editor's `/api/language`:

- `data/commands.json`: command names, categories, usage lines, summaries and the parameter help.
- `syntaxes/pixlang.tmLanguage.json`: the grammar, with the command list filled in.

After adding or changing a command, regenerate and commit both:

```bash
python scripts/gen_vscode_extension.py           # from the repository root
python scripts/gen_vscode_extension.py --check   # what the test suite runs
```

`tests/test_vscode_extension_data.py` fails while the committed files differ from the registry. Plugin commands are not included.

## Developing

Hover, completion and lint ranges are plain functions in `lib/` that run under node without VS Code; `test/extension.test.js` drives `extension.js` against a stand-in for the `vscode` module. The grammar is tested with the real TextMate engine, which needs two developer-only packages:

```bash
cd editors/vscode
npm ci            # vscode-textmate and vscode-oniguruma; never packaged
npm test          # node --test; the grammar tests skip themselves without npm ci
```

`test/grammar-cases.json` lists input lines and the scopes their tokens must get.
