# Changelog

All notable changes to PixLang are documented here.
Format: [Semantic Versioning](https://semver.org)

## [Unreleased] — 0.5.1

### Added
- **Inspection tests** ([docs/TESTING.md](docs/TESTING.md)). `pixlang test PIPELINE --dataset DIR` runs a pipeline over `DIR/pass/*` (must pass) and `DIR/fail/*` (must be rejected) with each image path in `$input` (`--input-var`), counts true and false accepts and rejects (false accepts are printed first, in red) and exits 0 when every image matches, 1 on a mismatch, 2 on an error or an unusable dataset. `--expect FILE` pins measurements per image (`input,measure,expected,tol`, absolute or `5%`); `--golden DIR` compares the final image with stored PNGs (`--max-diff`, `--max-changed-pct`, `--update-golden`, difference images in `--artifacts DIR`); `--repeat N` requires identical verdicts, measurements and images over N runs and reports the spread of any that vary; `--report FILE` writes `.json`, `.csv` or `.txt`. The same machinery is `pixlang.testing.run_dataset` / `assert_inspection` for pytest. `scripts/make_test_dataset.py` generates a synthetic dataset for `examples/v05/dataset/check_bar.pxl`.
- **Named arguments.** After the positional arguments a call can set parameters by name: `CALIPER 20 50 160 1 polarity=dark_to_bright min_edges=0`, `THRESHOLD 120 mode=inv`, `IN_RANGE l1=40 l2=80 l3=80 h1=85 h2=255 h3=255`. Names are the parameter names `pixlang commands` lists (FUNC parameters for FUNC calls); skipped parameters take their default; a wrong name is reported at the name with the closest parameter and the usage line. `CommandRegistry.invoke` and the new `CommandRegistry.bind` take `named=`; `Command` nodes gain `named` and `name_locs` (positional `args` are unchanged). Linter rule PX017 reports unknown, repeated and missing names; the rules that read a particular argument (PX004, PX005, PX016) understand names. Editor: flow nodes show `name=value`, autocomplete offers the parameters still free as `name=`, hover explains one. See `docs/LANGUAGE.md` section 4.
- **FRAME blocks.** `FRAME x y` ... `END` makes the declared position parameters of the commands inside relative to the origin: `FRAME $tpl_x $tpl_y` after `FIND_TEMPLATE` replaces the hand-written `ROI ($tpl_x + 195) ...` offsets. Frames nest and add up; sizes and other values are never moved; whole-pixel parameters move by the origin rounded to a pixel; `ROI` and `WITH` bodies, which work on a crop, are not moved; FUNCs called inside inherit the origin; `BREAK`, `CONTINUE`, `RETURN` and errors restore it. **Results stay in image coordinates.** Translation only: `FRAME x y angle` is rejected as not supported yet. Commands declare their positions with `registry.register(..., points=(("x", "y"),))` (`CROP`, `CALIPER`, `DRAW_TEXT`, `LINE_PROFILE`, `CALIBRATE_FROM`, `WARP_PERSPECTIVE`, `FIND_TEMPLATE` search window); a command with position-like parameter names that neither declares them nor says `points=()` is refused inside a `FRAME`. PX016 covers an origin read from `FIND_TEMPLATE` results without a `$tpl_found` test. Editor: flow block, `Coordinate frame` in the debugger's variables. See `docs/LANGUAGE.md` and `examples/v05/fixture.pxl`.
- **Blob analysis.** `BLOBS [min_area] [max_area] [polarity] [connectivity]` measures the connected components of a binary mask into the float64 buffer `blobs` (x, y, w, h, cx, cy, area, perimeter, angle, circularity, aspect; largest first) and sets `blobs_n` / `blobs_total_area`; the kept contours are attached to the image for `DRAW_BOUNDING_BOXES`, `DRAW_CONTOURS` and `_.contour_count`. With a variable `mm_per_px`, millimetre columns are appended. `SORT_BLOBS <column> [asc|desc]` orders the table and contours (left to right: `SORT_BLOBS x`), `DRAW_BLOBS [thickness] [numbers]` draws them numbered. See `docs/LANGUAGE.md` section 15 and `examples/v05/count_parts.pxl`.
- **ONNX model inference** (optional: `pip install "pixlang[ml]"`). `INFER model [conf] [iou] [labels]` runs a detector or classifier with onnxruntime and attaches `detections` (`class_id`, `label`, `confidence`, `bbox` in image pixels), `inference` and the raw `outputs` to the image; it reads the model's input (NCHW/NHWC, float32/float16/float64/uint8, 1 or 3 channels, fixed or dynamic size) and understands YOLOv8/v11, YOLOv5 and already-suppressed `[N, 6]` outputs, plus single score vectors as `classification`. `FILTER_DETECTIONS`, `DRAW_DETECTIONS`, `CROP_DETECTION` and `DETECTIONS_TO_VARS [prefix]` (`det_count`, `det_best_label`, `det_best_conf`, `det_best_x/y/w/h`) work on the list; `ASSERT` / `CHECK` read `detection_count` and expressions read `_.detection_count`. A model is loaded once per run or batch. See `docs/LANGUAGE.md` section 17, `scripts/make_demo_onnx.py` (a synthetic demo model, not a trained one) and `examples/v05/detect.pxl`.
- Detections are geometric metadata like contours: `RESIZE`, `CROP`, `ROTATE` and the other commands that move pixels drop them, and `ROI ... ROI_RESET` moves the boxes found inside by the region's offset.
- Linter rule PX016 also covers `DETECTIONS_TO_VARS`: `$det_best_x` and the other best-detection values are 0 when nothing was found, so `$det_count` has to be read first.
- Commands declare `geometry="preserves"|"changes"` when registered (default `"changes"`).
- **Metrology commands.** `CALIBRATE` / `CALIBRATE_FROM` set `mm_per_px`; `CALIPER` finds edges in a rectangle to sub-pixel accuracy (`cal_pos1`, `cal_pos2`, `cal_dist`, `cal_dist_mm`, buffer `cal_edges`); `LINE_PROFILE` samples intensity along a line into the buffer `profile`; `FIT_RECT` (`rect_cx rect_cy rect_w rect_h rect_angle`, `ROTATE $rect_angle expand` levels the part) and `FIT_CIRCLE` fit the largest blob; `FIND_TEMPLATE` locates a template image by normalised cross-correlation (`tpl_found tpl_x tpl_y tpl_cx tpl_cy tpl_score`). Measuring regions must lie inside the image; `CALIPER` stops the run when it finds fewer than `min_edges` edges. Conventions are in the new Metrology section of `docs/LANGUAGE.md`; `examples/v05/measure_width.pxl` is a worked example.
- **Inspection results and verdicts** ([docs/RESULTS.md](docs/RESULTS.md)). `MEASURE name <expr> [unit]` records a named value and sets `$name`; `CHECK <condition> ["message"]` records pass or fail and lets the run continue, so every failure is reported and a rejected part still reaches its `SAVE` / `SAVE_EACH`; `VERDICT` marks the end of the checks and `VERDICT FAIL "reason"` rejects from logic. The run's verdict is PASS, FAIL (a check or `ASSERT` failed) or ERROR (could not run). `Executor.results`, `Executor.verdict` and `Executor.report()` expose them.
- `pixlang run` / `batch` print the measurements, checks and verdict after every run and take `--report FILE` (`.json`, `.csv`, `.txt`; repeatable; `{stem}`, `{name}`, `{index}` write one file per batch input). Reports are written atomically. A batch visits every file and ends with `N files: P pass, F fail, E error`.
- Editor: a Results tab (verdict badge, measurements, checks; click to jump to the line), and `verdict`, `results` and `checks` in the `/api/run` response and the debugger's final payload. Flow nodes for `MEASURE`, `CHECK` and `VERDICT`.
- Commands declare the variables and buffers they write (`registry.register(..., defines=(...), buffers=(...))`, `{param}` placeholders for names built from an argument). PX005 treats a declared variable as defined from that command onwards, so `$cal_n`, `$blobs_n` or `$circle_r` no longer need a `SET` or a bare word; the editor's autocomplete offers them after the command; `/api/language` lists them as `defines` and `buffers`. `examples/v05` no longer works around the gap.
- Linter rule PX016: `CALIPER` with `min_edges 0` whose `$cal_n` is never read afterwards, and `FIND_TEMPLATE` results (`$tpl_x`, `$tpl_score`, ...) used without reading `$tpl_found`. A missing edge or template is `-1`, which passes a test like `$cal_dist < 6.1`.
- Linter rules PX014 (same `MEASURE` name twice in one block) and PX015 (`CHECK` that cannot depend on the part); PX005 knows that `MEASURE` defines its variable.
- **Editor step debugger.** Breakpoints (gutter click / `F9`, optional condition as a PixLang expression), Continue / Step Over / Step Into / Step Out / Pause / Stop (`F8`, `F10`, `F11`, `Shift+F11`, `F6`, `Shift+F5`; start with `Ctrl/Cmd+Shift+D`). A Debug side view shows the call stack, typed variables, user Watch expressions (read-only evaluation: assignments, commands and FUNC calls are rejected), buffers with change-aware thumbnails and breakpoints; the current line, preview image, flow diagram, Output and Timing follow each pause. Sessions run under the normal sandbox, count only running time towards the run timeout and are stopped after 10 idle minutes.
- Editor API: `POST /api/debug/start`, `GET /api/debug/<id>/state?wait=<seq>&timeout=<s>` (long-poll), `POST /api/debug/<id>/{control,breakpoints,watch,evaluate}`, `POST /api/debug/stop`. The final state carries the same payload as `/api/run`.
- `pixlang run` / `batch` check the pipeline before executing anything: unknown commands (with did-you-mean) and link errors are reported as `file:line:col` up front instead of after a slow `LOAD`. Plugins are loaded first, honouring the trust model. `--no-preflight` skips the check.

- `_.contour_count`, `_.min` and `_.max` read image properties in any expression (`SET n _.contour_count`).
- Linter rule PX013: a `SET` value that is a bare image property (`SET n contour_count`) or command name is stored as a string; the warning points at `_.contour_count` / quoting.

- `ASSERT` messages can interpolate variables: `ASSERT $m > $min "slot $i empty (mean $m:.2f)"` (`$name`, `${name}`, `$name:.2f`, `$$`).

### Security
- **The editor confines pipelines to its workspace.** Commands declare their path parameters with `registry.register(..., paths={"path": "read" | "write" | "glob" | "template"})`; the editor's executor passes every declared path through a `PathGuard` (`pixlang.commands.confine`), which refuses absolute paths outside the workspace, `..` and symlink escapes, and anything that is not a regular file (FIFOs, devices). `IMPORT`/`FROM` are checked the same way, `.pxl` files only. The bundled examples stay readable. A plugin command whose parameter is named like a path (`path`, `file`, `template`, ...) but is not declared is refused in the editor.
- A per-image size limit (64 Mpx / 512 MiB, lower in the editor) applies to `ALLOC`, `ZEROS`, `RESIZE`, `RESIZE_PERCENT`, `ROTATE`, `PAD`, `WARP_PERSPECTIVE`, `CONVERT_DEPTH`, `LOAD` and `LOAD_GLOB`; PNG, JPEG, GIF and BMP headers are checked before decoding. `Executor(array_limits=ArrayLimits(...))` changes it.
- **A file whose name is not valid UTF-8 no longer kills the process.** `cv2.imread` crashed the interpreter (SIGSEGV) on such names, so a stray file in a workspace or dataset took down the editor, `pixlang run`, `batch` and `test`. Every image is now read and written through bytes (`pixlang.commands.image.read_image`, `write_image`), and `LOAD_GLOB`, `pixlang batch`, `--dataset` and the editor's path confinement refuse such a name with a message naming the file.
- `--update-golden` and `--artifacts` never write through a symbolic link (a linked file or a linked `pass/` / `fail/` folder); the image fails with a message naming the link. Files are written atomically.
- **`pixlang test` datasets and symbolic links.** A linked sample keeps its own name for labels, `--expect` and golden files (it used to take the target's); a link whose target leaves the dataset folder is an error unless `--follow-symlinks` is given. `--repeat N` keeps one image plus hashes instead of N images, and a golden PNG's header is checked before it is decoded.
- The linker stops at 2000 linked files (LNK017) and 200 `IMPORT` / `FROM` statements per file (LNK016); a tree of 20 000 imports used to cost 24 s of CPU in `pixlang link`.
- **Kernel sizes are bounded by the image.** `BLUR 2000001` or `MEDIAN_BLUR 20001` on a small image kept a core busy for the whole run timeout and could not be cancelled. `BLUR`, `MEDIAN_BLUR`, `ADAPTIVE_THRESHOLD`, `DILATE`, `ERODE`, `MORPH` and `FILTER2D` now reject a kernel above `min(255, 2*max(width, height)+1)` and `DILATE` / `ERODE` more than 1000 iterations, with an error naming the limit (see "Resource limits" in `docs/LANGUAGE.md`).
- `BLOBS` and `CONNECTED_COMPONENTS` refuse more than 10 000 blobs (a 2000x2000 checkerboard took 17 s and 1.2 GB) and stop when the editor cancels the run. Commands that can run long read the run's cancel event from the context (`pixlang.commands.cancel.check_cancel`, key `CANCEL_KEY`; see CONTRIBUTING).
- `INFER` stops a model that never finishes (for example a huge ONNX `Loop`) when the editor's time limit passes: a watcher sets `RunOptions.terminate` on the run's cancel event. Before, the worker kept a core busy until the editor was restarted.
- Editor: three stuck runs no longer lock the editor until restart. Abandoned workers count against a budget of three for five minutes (the error says when runs are accepted again) and stop counting when they finish; only twelve workers alive at once ask for a restart.
- **ONNX models.** `INFER` refuses a model whose declared output shape needs more than the array limits (a 216-byte `ConstantOfShape` model produced a 1.6 GiB output), and a labels file above 1 MiB or 10 000 lines. onnxruntime's load-time constant folding is switched off so an oversized constant is refused instead of allocated. Memory allocated during the run for undeclared sizes is not bounded; `docs/LANGUAGE.md` says what is and is not covered. onnxruntime before 1.24.1 follows `external_data` paths out of the model folder; the `ml` extra now requires 1.24.1 on Python 3.11+ (older Pythons cannot install it).

### Fixed
- **`pixlang watch` prints the run summary.** Every re-run now lists the measurements, checks and verdict (PASS, FAIL, ERROR) exactly as `pixlang run` does, from the same code, and the loop keeps going after a FAIL or an ERROR. A missing pipeline file exits with the same code 2 as `run`; Ctrl-C still exits 0. `Watcher.run_once()` returns `True` only for a PASS.
- **Editor at phone width.** The Problems view and its Results, Output and Timing tabs rendered blank below 640 px (the bottom panel was laid out in a zero-height grid row), and at 320 px the page scrolled sideways. Every view of the bottom bar now shows its content at 390x844 and 320x568.
- Editor accessibility: the resize splitters report `aria-valuenow` / `aria-valuemin` / `aria-valuemax`, and the activity bar and bottom panel `tablist`s contain only tabs (the flow toggle is now a pressed button).
- **Failure messages no longer hide the difference.** `ASSERT $area_mm == 6` with 6.000000000000001 reported `but got 6`; a float that rounds to the same text as a different value it is compared with is now shown with its shortest exact digits, in the `ASSERT` message, the verbose trace, and the operands listed for a failed `CHECK` (console and batch). JSON report operands were already exact. `docs/LANGUAGE.md` recommends range comparisons for measured floats.
- **Contours found inside `ROI` now line up with the image.** They stayed in the region's own coordinates after `ROI_RESET`, so `DRAW_BOUNDING_BOXES` drew them in the wrong place. Contours and the `CONNECTED_COMPONENTS` component list are moved by the region's offset; the label image (as small as the region) is dropped, as is anything the body produced after resizing the region. Contours of the whole image are no longer visible inside the `ROI` body.
- **Contours no longer outlive their image.** After `RESIZE`, `CROP`, `ROTATE`, `ROTATE90`, `FLIP`, `PAD`, `AUTO_CROP` or `WARP_PERSPECTIVE`, `_.contour_count` kept reporting the contours of the old geometry; contours and `CONNECTED_COMPONENTS` results are now dropped when a command changes geometry. A plugin command that does not declare `geometry="preserves"` is treated as changing it, so it also drops them.
- **Chained comparisons now work.** `ASSERT 0 < $n < 10` used to parse as `(0 < n) < 10` and always passed; it now means `0 < n and n < 10` with the middle operand evaluated once. Comparing a bool with a number using `<`, `>`, `<=` or `>=` is now an error (`==` / `!=` still work).

- `--verbose` no longer prints a Python traceback for a failed `ASSERT`, a runtime error, a syntax error or a link error; only unexpected internal exceptions get one.

- `pixlang lint` reported PX005 for variables supplied with `--var`; `lint` and `validate` now accept `--var key=value` and the linter treats those variables as defined.

- A failed `ASSERT` shows floats with 6 significant digits (`but got 339`, not `338.99999999999994`).
- A non-literal ASSERT message (`ASSERT x == 1 "a" + $i`) now says the message must be a string literal and points at interpolation instead of the generic "each statement must end" error.
- A run that ignores its time limit is abandoned instead of blocking every later run; the editor no longer changes the process working directory or redirects `sys.stdout` for all threads.
- Editor: `/api/files` survives symlinks that leave the workspace, non-ASCII token headers, deeply nested input (400), malformed JSON (400) and oversized chunked bodies (413); `/api/language` marks parameters that default to `None` as optional; errors inside imported modules are marked at the call site; a mangled `pixlang.*` browser-storage key no longer stops the editor from loading; the UI reports an unreachable server or expired session.

### Changed
- **Behaviour change: exit codes of `pixlang run` and `pixlang batch`.** They used to exit 1 for every failure. Now 0 means PASS, 1 means the inspection rejected the part (a failed `ASSERT` or `CHECK`), and 2 means the pipeline could not run (syntax or link error, unknown command, runtime error, missing file, bad `--var` or `--report`). A batch exits with its worst file, 2 over 1. Scripts that tested for exactly 1 must test for non-zero.
- `ASSERT` evaluates every operand of a chained comparison, so a failed assert and the report show all of them.
- `MEASURE`, `CHECK` and `VERDICT` are reserved words.
- `pixlang.editor.server.app` is now created on first access instead of at import time.
- The editor keeps display-sized copies of the last three runs' images instead of full-size arrays.

## [0.5.0] — Hardware-near language, linker & new editor

### Language
- Expressions (`+ - * / // % & | ^ ~ << >>`, comparisons, `and`/`or`/`not`) in `SET`, `IF`, `WHILE`, `FOR`, `ASSERT`, `RETURN`; parenthesised expressions in command arguments
- `IF/ELIF/ELSE`, `WHILE`, `FOR … TO … STEP`, `REPEAT n AS i`, `BREAK`, `CONTINUE`
- `FUNC`/`RETURN`/`GLOBAL` — command-style (ALL_CAPS) and expression functions, call-stack traces
- **Linker:** `IMPORT`/`FROM … IMPORT`/`EXPORT`, `pixlang link [--map]`; reports cycles, duplicate exports, undefined symbols, unused imports
- **Typed buffers & pointers:** `ALLOC`, `BUF`, `USE`, `FREE`, pixel PEEK/POKE, `&`/`*` live views, `WITH`, `AS`/`CAST`/`SIZEOF`, hardware-style integer wraparound, use-after-free detection
- Compiler-style diagnostics with `file:line:col` and a caret; `PixSyntaxError`, `PixRuntimeError`, `PixAssertionError`, `PixLinkError`
- Newlines now terminate statements (use `\` to continue a command)

### Commands
- 36 new commands: `CONVERT_DEPTH`, `BITWISE_*`, `SHIFT_*`, `BIT_PLANE`, `MASK`, `GAMMA`, `POSTERIZE`, `LUT`, `DITHER`, `EXTRACT_CHANNEL`, `MERGE_CHANNELS`, `SWAP_RB`, `DROP_ALPHA`, `ADD_ALPHA`, `SAVE_RAW`, `LOAD_RAW`, `EXPORT_C_ARRAY`, `BYTESWAP`, `STATS`, `CVT_COLOR`, `IN_RANGE`, `CLAHE`, `FILTER2D`, `SOBEL`, `LAPLACIAN`, `MORPH`, `PAD`, `ROTATE90`, `WARP_PERSPECTIVE`, `CONNECTED_COMPONENTS`, `ABSDIFF`, …
- `THRESHOLD` modes, `ROTATE … expand`; arguments are type-coerced and validated with usage hints and typo suggestions
- uint16/float32/BGRA images supported; metadata (contours, …) survives every built-in
- `pixlang batch`, `--var k=v`, `pixlang commands --category`

### Editor
- Complete redesign: dark/light theme, resizable panes, command palette, autocomplete, hover docs, lint gutter, Problems/Output/Timing panels, compare slider, nested flow diagram
- Hardened server: token + Origin/Host checks, strict JSON, workspace confinement, run timeout, CSP

### Changed
- **Local (`*.plugins.py`) and directory plugins are opt-in:** `--trust-plugins` or `[plugins] trust_local = true`
- Errors go to stderr; colour/banner respect `NO_COLOR` and non-TTY output
- `LOAD`/`SAVE` etc. unchanged; `INCLUDE` resolves relative to the including file

### Fixed
- Parser hang on stray `END`/`ENDIF`/`ROI_RESET`; `INCLUDE` cycles and nested relative paths; CRLF sources; negative/hex/exponent numbers; string escapes; `$ITER` clobbering in nested loops
- Batch mode processed only the first file N times; batch dry run executed the pipeline
- `HISTOGRAM_SAVE` on OpenCV 5; watch mode re-running forever after an error
- Many linter false positives (ROI/INCLUDE bodies, PX001/PX005); ignored `lint.ignore` config
- Editor CSRF/DNS-rebinding exposure and `INCLUDE` file disclosure

---

## [0.4.0] — Pipeline Composition & Validation

### Added
- `INCLUDE "other.pxl"` — inline sub-pipelines with shared executor context
- `ASSERT subject op value ["message"]` — runtime image validation (width, height, channels, min, max, contour_count)
- `ROI x y w h … ROI_RESET` — process a masked region, auto-paste result back
- `LOAD_GLOB "pattern"` — batch multi-file input with glob expansion
- `SAVE_EACH "template"` — batch output with `{stem}`, `{index}`, `{index1}`, `{ext}`, `{dir}` templates
- `AUTO_CROP [padding]` — crop to bounding box of non-zero content
- `COMPARE ["checkpoint"]` — compute PSNR + MAD vs saved reference; stores diff
- `BLEND "checkpoint" [alpha] [mode]` — 7 compositing modes: normal, difference, multiply, screen, add, lighten, darken
- `pixlang.toml` — project-level config (variables, lint ignore, defaults)
- `BatchRunner` — automatic multi-file execution when `LOAD_GLOB` is present
- `pixlang run --batch` flag for explicit batch mode

### Changed
- CLI version → 0.4.0
- `pixlang run` auto-detects batch mode from pipeline AST

---

## [0.3.0] — Language Control Flow

### Added
- `SET name value` — named variables
- `$name` — variable references in command arguments
- `IF var op value … ENDIF` — conditional execution
- `REPEAT n … END` — loop with `$ITER` / `$ITER1` built-ins
- `RESIZE_PERCENT pct` — proportional resize
- `HISTOGRAM_SAVE ["path"]` — save intensity histogram as PNG
- `PIPELINE_STATS` — print per-command timing table
- `pixlang lint` — 11-rule static analyser (PX001–PX011)
- `pixlang watch` — file-change polling with auto-rerun
- `pixlang new <name>` — project scaffold generator
- Linter integrated into watch mode

---

## [0.2.0] — Plugin Architecture

### Added
- Three-tier plugin discovery: entry-points, local `.plugins.py`, directory
- `CommandInfo` with source tracking on every registration
- `ConflictError` on duplicate command names
- `allow_override=True` escape hatch
- `HEATMAP [colormap]` — false-color intensity visualization (8 colormaps)
- `DRAW_TEXT "label" x y …` — full text annotation (7 fonts, RGB color)
- `CHECKPOINT ["name"]` / `OVERLAY ["name"] alpha` — named snapshots + alpha composite
- `pixlang plugins` — list discovered plugins
- `pixlang commands --source` — filter by origin
- `--no-plugins` run flag
- Example plugin: `pixlang-denoise` (NLM_DENOISE, BILATERAL)

---

## [0.1.0] — Initial MVP

### Added
- Line-based DSL: `LOAD`, `SAVE`, `RESIZE`, `GRAYSCALE`, `THRESHOLD`, `THRESHOLD_OTSU`, `ADAPTIVE_THRESHOLD`, `BLUR`, `MEDIAN_BLUR`, `SHARPEN`, `CANNY`, `DILATE`, `ERODE`, `NORMALIZE`, `EQUALIZE_HIST`, `INVERT`, `CROP`, `ROTATE`, `FLIP`, `FIND_CONTOURS`, `DRAW_BOUNDING_BOXES`, `DRAW_CONTOURS`, `PRINT_INFO`
- Recursive tokenizer + AST-based parser
- Command registry with `@register` decorator
- OpenCV-backed execution engine
- `pixlang run`, `pixlang validate`, `pixlang commands`
- 24 tests (parser + executor)
