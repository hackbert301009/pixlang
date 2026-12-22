# Changelog

All notable changes to PixLang are documented here.
Format: [Semantic Versioning](https://semver.org)

## [Unreleased] — 0.5.1

### Changed
- **Output never fails on the console's encoding.** With stdout or stderr redirected under `PYTHONIOENCODING=ascii` (or a Windows code page), every summary containing a check mark or dash ended in `Unexpected UnicodeEncodeError` and exit 2. The CLI now prints `?` for a character the encoding lacks.
- **A missing pipeline file exits 2 in `validate`, `lint`, `link` and `plugins`** as it does in `run`, `test` and `watch` (it was 1, the code for "the file has problems").
- **`pixlang test` summary counts right verdicts with another mismatch.** With only missing goldens the line read `0 as expected (0%), 0 false accept, 0 false reject` although every true accept had run; it now adds `N right verdict but another mismatch`.
- **`pixlang editor --port`** accepts 1 to 65535 and exits 2 with a clear message otherwise (a larger number silently wrapped to another port while the banner printed the typed one).
- **`SAVE` with an unknown extension lists the formats it can write** (`SAVE "x.bmpp"` showed OpenCV's raw `could not find encoder` text).
- **The check before `run` also covers argument errors.** `BLUR 3 5` (or `BLUR ksiz=3`) was reported only when its line was reached, after every slower `LOAD` before it; PX017 now blocks the run up front, like PX011. `--no-preflight` skips it.
- **Undefined-variable messages say what defines the variable.** `$cal_dist_mm` and other `_mm` / `_mm2` results explain that `mm_per_px` is not set and suggest `CALIBRATE` or `SET mm_per_px`; `$input` points at `--var input=...` and `pixlang test`; `IF width > 100` suggests `_.width`.
- **File errors name the path that was tried.** `LOAD`, `FIND_TEMPLATE`, `INFER` and a failed `SAVE` show the absolute path and, for a relative one, the current directory it was resolved against; `LOAD` tells a missing file from one that exists but is not an image. The helpers are `pixlang.commands.image.where` and `unreadable_reason`.
- **`[defaults] lint` and `[batch] output_dir` are no longer parsed.** Both were in the README's `pixlang.toml` example, but nothing read them. They are removed from the loader and the docs (unknown keys are ignored, so an existing file still loads). Use `--no-lint` (watch) and `--no-preflight` (run); `SAVE_EACH` paths stay relative to the current directory.
- **`lint`, `watch` and `plugins` load plugins like `run`.** A project made by `pixlang new` linted with `PX011 Unknown command 'CUSTOM_CMD'` and `pixlang watch` never ran it, because only `run` loaded `pipeline.plugins.py`. `lint` takes `--trust-plugins` and `--no-plugins`, `watch` loads plugins before its lint, and `plugins` takes an optional pipeline (without one it shows the `*.plugins.py` files of the current folder). Trust is unchanged: the flag or `[plugins] trust_local`. While a plugin file exists but is not trusted, PX011 is a warning that names the file. `watch` also lints with its `--var` variables, so `$input` no longer gives PX005.
- **`SAVE_EACH` needs a batch file.** Outside a `LOAD_GLOB` run it wrote `unknown.png` without a word; it now stops with `No batch file is current: run LOAD_GLOB first, or use SAVE for a single image`.
- **`THRESHOLD_OTSU` of a single-valued image gives an all-0 mask.** It gave all-255 for any non-zero value (OpenCV's level is 0 then), so an empty scene read as one blob the size of the frame and `ASSERT $blobs_n == 1` passed. Now no pixel is above the level, as `THRESHOLD` at the image's own value would give.
- **`depth` is the bit depth.** `_.depth` and `ASSERT depth == 8` were an alias of `channels`; they now give the bits per sample (8, 16, 32 or 64), as `buffer.depth` does. Use `channels` for the number of channels. See `docs/LANGUAGE.md` sections 3 and 8.
- **`FRAME x y angle=a` rotates the coordinate system.** The coordinates inside the block are given in the part's own system, turned by `a` degrees about the origin (the angle `FIT_RECT` reports, so `FRAME $rect_cx $rect_cy angle=$rect_angle` follows a part in any pose). Nested frames add their angles and turn their offsets. Points (`LINE_PROFILE`, `CALIBRATE_FROM`, `WARP_PERSPECTIVE`, `DRAW_TEXT`) are turned and `CALIPER` scans along the turned axes; commands that cut or search an axis-aligned region (`CROP`, `ROI`, `FIND_TEMPLATE` with a search window) are refused inside a rotated frame with a message that says what to do, and linter rule PX021 reports it before the run. Commands declare how they follow with `registry.register(..., rotation="points"|"frame")`; a command with positions and no declaration is refused in a rotated frame. `FRAME x y 30` (a third positional value) now says to write `angle=30`. Without an angle nothing changes. `CALIPER` also writes `cal_x1`, `cal_y1`, `cal_x2` and `cal_y2`, the image positions of its two edges. See `docs/LANGUAGE.md` section 4.
- **`DETECTIONS_TO_VARS` writes NaN, not 0, when nothing was detected.** `det_best_conf`, `det_best_x`, `det_best_y`, `det_best_w` and `det_best_h` were `0`, so `CHECK $det_best_w < 500` passed on an empty scene. They are NaN now (the label stays `""`), a failing `CHECK` names the cause (`operand is not a number: det_best_w (nothing was detected)`), and PX016 says "NaN or empty". Pipelines that compared the box to 0 to detect nothing should test `$det_count` instead.

### Added
- **`pixlang lint --input-var NAME`** (default `input`) names the variable `pixlang test` sets for each image. Lint treats it as defined, so a dataset pipeline that starts with `LOAD $input` no longer fails PX005. `run` still needs `--var input=...`.
- **`pixlang test` summary.** The console report ends with the counts per folder (`pass/  5 images, 5 as expected`); the five slowest images and the total time are written to stderr (not into stdout or report files, which stay identical from run to run). `run_dataset` takes `clock=`; `ImageResult.seconds` and `DatasetResult.seconds` hold the durations; `pixlang.testing.format_timing` renders them.
- **`pixlang test --max-failures N`** stops after N images did not match. The run is reported as incomplete (`INCOMPLETE: ... images not run`, `summary.complete` false and `summary.not_run` in JSON) and never exits 0. The JSON `summary` gains `complete` and `not_run`.
- **`pixlang test` shows progress.** `--progress {auto,always,never}` writes an updating `[ 37/120] pass/bar_03.png  ✓ 36 ✗ 1  ETA 0:12` line to stderr on a terminal and plain lines (every 10 images and every mismatch) elsewhere; stdout and report files are unchanged. `--quiet` turns progress off and lists only mismatching images in the console report. `pixlang.testing.run_dataset` takes `on_image=`. See `docs/TESTING.md`.
- **Parameter help in the editor.** Hovering any argument of a call (by position or `name=value`) shows the parameter's type, default, unit, accepted words and a one-line description, with the parameter marked in the usage line; while typing in a call, a card above the line marks the parameter being filled. `FUNC` parameters show their defaults. Descriptions come from an `Args:` section in the command's docstring (`name (unit): sentence`); `/api/language` carries `doc`, `unit` and `choices` for each parameter, and the measuring, geometry, threshold, filter, morphology and blob commands are documented. `CommandInfo.param_docs` exposes them. See `docs/LANGUAGE.md` section 3.
- **The step debugger steps into imported and `INCLUDE`d FUNCs.** Step Into on a call of an imported `FUNC` enters its body: the editor shows the imported file read-only over the edited one (a bar names the file and offers "Back to main.pxl"), the call stack lists `file:line` per frame, Variables shows the callee's locals and the globals, Step Over runs the call as one step and Step Out returns to the caller's file. An error inside an imported `FUNC` is shown at its own file and line. Breakpoints can be set in imported files (open the file, or click the gutter while paused) and are remembered per file; a breakpoint in a linked file replaces the stop on entry. An `INCLUDE` counts as one more step level. Only files the linker resolved inside the workspace can be shown: an `IMPORT` through `..` or a symlink that leaves it stays a link error. API: `file_breakpoints` (`{"ws:lib/x.pxl": [12, {"line": 14, "condition": "$i == 2"}]}`) on `POST /api/debug/start` and `.../breakpoints`; snapshots carry `location.file`, `location.entry_site`, `stack[].file`, `files` and `file_breakpoints`, and `location.line` is now the line in the file named by `location.file` (the call site in the edited file is `location.entry_site`); `GET /api/debug/<id>/source?file=<id>` serves the text of a linked file. `ObjectUnit` gains `source`. See `docs/LANGUAGE.md` section 7.
- **`CLASSIFY_TO_VARS [prefix=cls]`** turns the score vector of a classifier model (`INFER` reads it as `classification`) into variables: `cls_label`, `cls_conf` and `cls_index` of the best class and `cls_1_label` ... `cls_3_index` for the best three. A rank the model cannot fill and scores that are not numbers give an empty label and NaN, never `-1`. A detector's result is refused with a pointer to `DETECTIONS_TO_VARS`. See `docs/LANGUAGE.md` section 17.
- **FUNC parameter defaults.** `FUNC GRID(cols, rows=4)`: a call may leave out trailing parameters (`GRID 3`, `GRID cols=2`). A default is a constant expression (literals and arithmetic of literals), evaluated at each call that omits it; a parameter without a default after one with a default is a syntax error. The arity error names the missing parameter, PX017 checks the range, and the editor's flow block, `name=` completion and the debugger's call stack show the defaults. `FuncDef` gains `defaults` (a mapping from parameter name to expression), `required`, `signature` and `usage`; `params` is still the list of names. See `docs/LANGUAGE.md` section 6.
- `CALIPER ... edges=outer` (also `strongest`, the default and today's behaviour, `first`, `last`) chooses which two edges become `cal_pos1` / `cal_pos2`. `outer` measures a part between its outermost edges even when inner structure has stronger ones. See `docs/LANGUAGE.md` section 16.
- Linter rule PX020 (warning): a `WHILE` whose condition holds only variables and literals, where nothing in the body sets those variables and there is no `BREAK`, `RETURN` or call that could, never ends (the run stops at the iteration limit).
- Linter rule PX014 also reports a `MEASURE` name that an enclosing block already recorded (`MEASURE a` before a loop, `IF` or `ROI` that measures `a` again). Sibling branches and a name recorded in only one branch are still fine.
- Linter rule PX019 (warning): a statement after `BREAK`, `CONTINUE` or `RETURN` in the same block, or after an `IF` ... `ELSE` whose every arm leaves, can never run.
- Linter rule PX016 also covers `CALIPER` whose `min_edges` is a variable or expression that can be 0 (`SET n 0` ... `min_edges=$n`, `($ITER - 1)`), not only the literal 0. A variable that nothing in the pipeline sets (`--var`, toml, FUNC parameter) is not guessed at.
- Linter rule PX005 also warns when a variable is set on only some paths: written in one `IF` branch, in a loop that can run zero times or `BREAK`s before the write, or in a `FUNC` that writes it conditionally, then read afterwards. A branch that ends in `BREAK` / `CONTINUE` / `RETURN` is not a path, and a read under the same condition as the write is accepted. A branch also no longer sees the variables its sibling branches set (`ELSE` reading what the `IF` body wrote is an error).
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
- Linter rule PX016: `CALIPER` with `min_edges 0` whose `$cal_n` is never read afterwards, and `FIND_TEMPLATE` results (`$tpl_x`, `$tpl_score`, ...) used without reading `$tpl_found`. A missing edge or template is NaN, which `CHECK` and `ASSERT` refuse.
- Linter rules PX014 (same `MEASURE` name twice in one block) and PX015 (`CHECK` that cannot depend on the part); PX005 knows that `MEASURE` defines its variable.
- **Editor step debugger.** Breakpoints (gutter click / `F9`, optional condition as a PixLang expression), Continue / Step Over / Step Into / Step Out / Pause / Stop (`F8`, `F10`, `F11`, `Shift+F11`, `F6`, `Shift+F5`; start with `Ctrl/Cmd+Shift+D`). A Debug side view shows the call stack, typed variables, user Watch expressions (read-only evaluation: assignments, commands and FUNC calls are rejected), buffers with change-aware thumbnails and breakpoints; the current line, preview image, flow diagram, Output and Timing follow each pause. Sessions run under the normal sandbox, count only running time towards the run timeout and are stopped after 10 idle minutes.
- Editor API: `POST /api/debug/start`, `GET /api/debug/<id>/state?wait=<seq>&timeout=<s>` (long-poll), `POST /api/debug/<id>/{control,breakpoints,watch,evaluate}`, `POST /api/debug/stop`. The final state carries the same payload as `/api/run`.
- `pixlang run` / `batch` check the pipeline before executing anything: unknown commands (with did-you-mean) and link errors are reported as `file:line:col` up front instead of after a slow `LOAD`. Plugins are loaded first, honouring the trust model. `--no-preflight` skips the check.

- `_.contour_count`, `_.min` and `_.max` read image properties in any expression (`SET n _.contour_count`).
- Linter rule PX013: a `SET` value that is a bare image property (`SET n contour_count`) or command name is stored as a string; the warning points at `_.contour_count` / quoting.

- `ASSERT` messages can interpolate variables: `ASSERT $m > $min "slot $i empty (mean $m:.2f)"` (`$name`, `${name}`, `$name:.2f`, `$$`).

### Fixed
- The editor's Timing tab no longer files the commands of an imported `FUNC` under the same line numbers of the edited file.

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
- **CSV reports end rows with CRLF (RFC 4180).** Before, a bare carriage return inside a text cell was written unquoted on older Python versions (3.9) and split the row when read back; with CRLF row ends the csv module always quotes such a cell.
- **Editor Output tab no longer says "Finished" for a rejected part.** A run that ends with verdict FAIL or ERROR prints `Finished with verdict FAIL` in red instead of the green check mark.
- **Documentation corrections.** `MEASURE` inside a `FUNC` is local like `SET` (RESULTS.md); `DRAW_DETECTIONS`, `FILTER_DETECTIONS` and `DETECTIONS_TO_VARS` stop only when `INFER` never ran, and `CROP_DETECTION` stops when there is no detection (LANGUAGE.md section 17); `CALIPER` always uses the 0-255 scale while `THRESHOLD` uses the image's own units, now noted in the `THRESHOLD` help and the Metrology section.
- **`pixlang test --expect` with a broken CSV exits 2 with a message.** A field over the CSV size limit or a file that is not UTF-8 ended in a Python traceback and exit 1; both are now an expectations error naming the file (exit 2).
- **Terminal escape injection.** A measurement string, check message, unit, input or file name containing ESC, BEL, a carriage return or another control character (an OSC 52 clipboard write, a clear-screen) reached the terminal verbatim through the run summary, batch lines, `pixlang test` output and error messages. Control characters other than tab and newline are now printed as visible `\x1b` text there; JSON and CSV reports keep the raw value (CSV is quoted as above).
- **CSV formula injection.** A text cell of a `run`, `batch` or `test` CSV report that starts with `=`, `+`, `-`, `@`, a tab or a carriage return (a `MEASURE` string, a check message, an input file name, a mismatch text) is written with a leading `'`, so a spreadsheet shows it instead of running it. Numbers are untouched; JSON and text reports keep the raw value.
- **Format-spec bombs.** `CHECK 1 == 2 "v=$x:>400000000d"` allocated memory until it failed, and a report or `SAVE_EACH` template such as `{stem.__class__}` or `{x[0]}` could read object attributes. A width or precision above 1000 and a result above 64 KiB are errors that name the limit; report and `SAVE_EACH` templates share one formatter (`pixlang.commands.templates`) that refuses attribute and index access.
- **Scalar growth is bounded.** `SET x ((1 << 64000000) - 1)` followed by `$x * $x` held the interpreter for half a minute where no timeout can reach it, and `1 << 4000000000` or a doubled string allocated gigabytes. `<<` and `*` on integers are refused when the result is certain to exceed 4096 bits, `+` on strings above 16 MiB (`pixlang.memory.MAX_INT_BITS`, `MAX_STRING_CHARS`), with a message naming the limit, before any work is done.
- **A crash is no longer a verdict.** A measurement holding a 20000-bit integer (`MEASURE n 0xFFFF...`) ended in a Python traceback with exit 1, the exit code of a rejected part, and wrote no report. Integers too long for Python to print are shown as `<int, 20001 bits>` in the summary, reports and the editor's variable views; every other uncaught exception at the CLI boundary prints `Unexpected <Type>: message` and exits 2 (ERROR); the editor's `/api/run` answers a result it cannot build with the structured error payload instead of HTTP 500.
- **`FIT_CIRCLE` and `FIT_RECT` require a binary mask.** On a gray image they fitted the outline of the whole frame (a radius of 132.7 on a 200x200 picture) and reported it as a measurement. They now use the same check as `BLOBS` and stop with a message that points at `THRESHOLD` / `THRESHOLD_OTSU`; a threshold is needed again after `ROTATE`. `FIND_TEMPLATE` rejects a `min_score` outside -1..1.
- **Linter false positives.** PX005 no longer flags `$cal_dist` after a call to a FUNC whose body runs `CALIPER` (the variables the commands of a FUNC write, followed through the FUNCs it calls, are defined after the call); PX012 knows the buffers commands declare (`profile[0, 3]`); PX010 is an INFO hint that ends at anything that makes the image gray (it was a warning although `THRESHOLD` converts to gray itself); PX006 compares neighbours within one block only and skips measuring commands. PX017 now also reports a call with too few or too many positional arguments (`CALIPER 10 20 300`) before the run, for commands and FUNCs.
- **`run --report` records the input.** The report had `input: null` and an empty CSV cell when the image came in through `--var input=part.png`. The value of the variable `input` (renamed with `--input-var NAME`, now accepted by `run`, `batch` and `test`) is written to the JSON, CSV and text report.
- **Batch outputs can no longer overwrite each other.** `pixlang batch p.pxl --report "rep/{stem}.json"` over `in/a/x.png` and `in/b/x.png` wrote one file and looked complete; `SAVE_EACH "out/{stem}.png"` did the same with images. Both are now refused before the batch runs (exit 2, the inputs and the shared path are listed); templates that read variables are checked while the batch runs. New template fields `{parent}`, `{path}` (path below the batch folder, separators as `__`) and `{hash}` (8 hex digits of the SHA-256 of the resolved input path) tell equal names apart.
- **A variable no longer replaces a fixed-choice word.** `SET h 100` then `CALIPER 10 20 250 50 h any 20 1.0` failed with `direction must be one of h, v, got '100'` (and broke any FUNC with a parameter `h` that calls CALIPER). Parameters with a closed set of words declare them with `registry.register(..., choices=...)`; a bare word that is one of them is that word, `$h` reads the variable. `/api/language` lists `choices` and the editor completes them after `name=`. Linter rule PX018 warns when a bare word in any other text parameter is also a variable.
- **A PASS needs evidence.** `MEASURE w 126` / `IF 0 == 1` / `CHECK $w < 122` / `ENDIF` was PASS with exit 0. Runs now count the `CHECK` and `ASSERT` statements they evaluated: the summary reads `Verdict: PASS (3 checks)`, a PASS with none prints `warning: no CHECK or ASSERT was evaluated — this PASS proves nothing`, JSON has `checks_evaluated` and CSV a `checks_evaluated` column after `verdict`. `pixlang run` / `batch --require-checks N` makes a PASS with fewer evaluated checks an ERROR (exit 2). `pixlang test` reports an accepted image that evaluated no check as a mismatch of kind `no_checks` unless `--allow-no-checks` is given. The editor's Results tab shows the count and the warning.
- **Missing results are NaN, not -1.** `CALIPER` with `min_edges 0` wrote `cal_dist -1`, so `CHECK $w < 6.1` passed on a part with no edges, and `FRAME $tpl_x $tpl_y` after a failed `FIND_TEMPLATE` measured at the wrong place. Positions, distances and scores that could not be measured (`cal_pos1/2`, `cal_dist`, `cal_dist_mm`, `cal_score1/2`, `tpl_x/y`, `tpl_cx/cy`) are now NaN. A `CHECK` or `ASSERT` whose evaluated operands include a NaN always fails (`operand is not a number: cal_dist_mm (no edge was found)`), also for `!=` and `not (a > 6)`; `MEASURE` records NaN as JSON `null`, an empty CSV cell and `NaN` on the console with a warning; `FRAME` names the variable that made its origin NaN. The editor never emits a bare `NaN` or `Infinity` token. `tests/test_caliper.py` and `tests/test_find_template.py` assert NaN instead of -1.
- The expression printer behind diagnostics and `Check.text` printed text that did not parse back to the same expression: a carriage return in a string, `(~.5 AS i16).x`, `AS` or `not` as an operand, an infinite float literal. It now parenthesises where the grammar needs it and writes infinity as `1e999`.
- A chain of more than 100 nested imports or includes (a long ring included) raised `RecursionError` from the linker; it is now the diagnostic LNK018.
- An integer literal of more than 4300 digits crashed `run`, `lint` and the editor with a `ValueError`; and about 330 nested parentheses (or 250 nested `REPEAT`, ...) raised `RecursionError` from `parse()`. Both are now syntax errors: integer literals are limited to 4000 digits (`MAX_INT_LITERAL_DIGITS`) and nesting to 100 levels (`MAX_NESTING`), each counted by the parser rather than caught after the fact.
- `round(0, -100000000)` never returned; `round()` now refuses an `ndigits` outside -400..400 with a clear error.
- `ROI x=1 ...` and `FRAME x=1 ...` say the statement takes no names; `mean()` of an empty buffer is NaN without NumPy warnings on stderr; the `ROI` out-of-bounds error shortens huge coordinates; nested `FRAME` offsets that overflow to infinity are rejected with the `[FRAME]` message.
- A parameter named with a single capital letter, `ADAPTIVE_THRESHOLD 11 C=2`, could not be named: the word was read as a command. A command-looking word directly followed by `=` is a name.
- `RESIZE 1_000 2` was read as the arguments `1`, `_000`, `2`; a number glued to a word in command arguments is now the same syntax error `SET` reports. `ZEROS(0, 3)` made an empty buffer; it now refuses non-positive dimensions like `ALLOC`.
- A `FRAME` offset of 0.49999999999999994 moved whole-pixel parameters by one pixel instead of none; rounding to the nearest pixel (halves up) is now exact.
- `FOR` with a fractional `STEP` no longer drifts (`FOR i = 0 TO 0.3 STEP 0.1` ran three times instead of four): the iteration count is computed up front and each value is `start + k * STEP`. A step too small to change the start is an error instead of a loop that never advances.
- `//` and `%` of an integer buffer by zero silently gave 0; they now raise `division by zero` like the scalar operators (float buffers keep `inf` / `nan`).
- Comparing two strings no longer converts both to numbers: `"1.0" == "1"`, `"10" < "9"`, `"inf" == "Infinity"` and `"1_0" == "10"` now compare as text. A string against a number still coerces, but only plain ASCII decimal or float text (no underscores, `inf`/`nan`, or non-ASCII digits).
- A pointer taken from a pointer (`&p[1:2, 1:2]`) now follows the buffer's lifetime: after `FREE`, re-`ALLOC` or `BUF` over it, using it is a use-after-free / dangling-pointer error. `WITH *p` whose body frees or replaces the buffer raises instead of writing into the old array.
- `BREAK`, `CONTINUE` and `RETURN` inside `ROI` or `WITH` left `_` as the cropped region (and skipped the paste-back). The block now ends as if the body had finished, then the signal goes on; an error restores the whole image.
- **`pixlang watch` prints the run summary.** Every re-run now lists the measurements, checks and verdict (PASS, FAIL, ERROR) exactly as `pixlang run` does, from the same code, and the loop keeps going after a FAIL or an ERROR. A missing pipeline file exits with the same code 2 as `run`; Ctrl-C still exits 0. `Watcher.run_once()` returns `True` only for a PASS.
- **Editor at phone width.** The Problems view and its Results, Output and Timing tabs rendered blank below 640 px (the bottom panel was laid out in a zero-height grid row), and at 320 px the page scrolled sideways. Every view of the bottom bar now shows its content at 390x844 and 320x568.
- Editor accessibility (axe audit): the page has a single `h1`, the menu button is named "PixLang menu" at phone width, the Run button and the status colours reach WCAG AA text contrast in both themes (the Run button's hover now darkens instead of lightening), and on phones the menu offers Start debugging and the step controls, since the toolbar's Debug button is hidden below 640 px.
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
