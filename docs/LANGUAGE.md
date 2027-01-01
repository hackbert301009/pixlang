# PixLang v0.5 Language Reference

PixLang is a small DSL for OpenCV image pipelines. A program is a list of
statements, one per line. Most statements are *commands* that transform the
current image; v0.5 adds expressions, functions, modules, typed buffers and
pointers.

```
LOAD "examples/sample.jpg"
SET w 640
RESIZE $w ($w * 3 // 4)
GRAYSCALE
SAVE "out.png"
```

Contents: [Lexical structure](#1-lexical-structure) ·
[Values and types](#2-values-and-types) · [Expressions](#3-expressions) ·
[Statements](#4-statements) · [Control flow](#5-control-flow) ·
[Functions](#6-functions) · [Modules and the linker](#7-modules-and-the-linker) ·
[Buffers, pointers and memory](#8-buffers-pointers-and-memory) ·
[Builtin functions](#9-builtin-functions) · [Errors](#10-errors-and-diagnostics) ·
[Linter](#11-linter) · [Configuration](#12-configuration-pixlangtoml) ·
[Grammar](#13-grammar) · [Compatibility](#14-compatibility-with-v04) ·
[Blob analysis](#15-blob-analysis) · [Metrology](#16-metrology) ·
[ML inference](#17-ml-inference)

---

## 1. Lexical structure

* **Statements end at the end of the line.** A trailing `\` continues the
  statement on the next line. Blank lines and `#` comments are ignored.
  CRLF / CR line endings are accepted.
* **Words** are `[A-Za-z_][A-Za-z0-9_]*`. An ALL-CAPS word is a *command
  name* (`BLUR`, `SHARPEN_TWICE`, `X`); anything else is an identifier
  (`width`, `Foo_bar`). Reserved words (`KEYWORDS` in `pixlang.parser.lexer`)
  cannot be used as names. **Name positions** (after `SET`, `FOR`, `FUNC`,
  parameters, buffer names...) accept any non-reserved word.
* **Numbers**: `42`, `-7`, `1.5`, `-1.5`, `.5`, `1e3`, `2.5e-3`, `0xFF`,
  `0b1010`, underscores in hex/binary (`0x1_0`). A `-` glued to the previous
  value is binary minus: `5-3` is `2`, while `ROTATE -90` passes `-90`.
* **Size limits.** Scalar integers are exact but stop at 4096 bits: `<<` and
  `*` fail with an error naming the limit when the result is certain to be
  wider. A string made with `+` stops at 16 MiB. Ordinary 64-bit arithmetic is
  never affected.
* **Number literals.** A number glued to a word (`1_000`, `3px`) is a syntax
  error. Integer literals have at most 4000 digits (`MAX_INT_LITERAL_DIGITS`).
* **Nesting**: blocks and parenthesised or prefixed expressions nest at most
  100 deep (`MAX_NESTING`, counted together); deeper source is a syntax error
  `nested too deeply (limit 100)`.
* **Strings**: `"text"` with escapes `\"` `\\` `\n` `\t` `\r` `\0`. Unknown
  escapes are kept verbatim (so `"C:\data"` works). Strings may span lines.
* **Variables**: `$name` reads a variable.
* **Keywords**:
  `SET IF ELIF ELSE ENDIF REPEAT WHILE FOR TO STEP AS END BREAK CONTINUE
  INCLUDE ASSERT MEASURE CHECK VERDICT ROI ROI_RESET FRAME WITH FUNC ENDFUNC RETURN
  GLOBAL EXPORT IMPORT FROM ALLOC BUF USE FREE LOAD_GLOB SAVE_EACH` and the lowercase expression
  words `and or not true false`.

### Windows paths

Write file paths with forward slashes: `LOAD "C:/data/new.png"` and
`INCLUDE "lib/common.pxl"` work on Windows, macOS and Linux alike, because
Windows accepts `/` wherever it accepts `\`. A backslash inside a string
starts an escape, so `"C:\temp\new.png"` holds a tab and a newline where the
folder and file names begin. If you want backslashes, double each one
(`"C:\\temp\\new.png"`). The escapes are not changed for paths. A path that
cannot be found and contains a control character gets an error that says so
and suggests the two fixes.

## 2. Values and types

| Type      | Examples                          | Notes |
|-----------|-----------------------------------|-------|
| int       | `42`, `0xFF`, `-3`                | arbitrary precision (Python int) |
| float     | `1.5`, `1e3`                      | |
| str       | `"inspect"`                       | |
| bool      | `true`, `false`                   | result of comparisons |
| buffer    | `ALLOC`, `BUF`, `CAST(...)`        | numpy array with a dtype; see section 8 |
| pointer   | `&buf[10:20, 0:5]`                | live view into a buffer |
| none      | result of a FUNC without RETURN   | |

**dtypes**: `u8 i8 u16 i16 i32 u32 f32 f64`.

Scalars are copied on assignment and call. Buffers and pointers are passed by
reference (see slice-copy rules in section 8).

**Variables**: `SET name <expr>` writes a variable. Globals live in
`executor.context["vars"]`. Each FUNC call has its own frame; see section 6.

**The current image `_`** is a register holding the image commands operate on.
Read it in expressions as `_` (`_.width`, `max(_)`), replace it with
`USE <buffer>` or `SET _ <buffer>`.

## 3. Expressions

Expressions appear after `SET`, in `IF` / `ELIF` / `WHILE` / `ASSERT` /
`RETURN`, in `FOR` bounds, `REPEAT` counts, index lists, call arguments, and
**inside parentheses in command arguments**:

```
RESIZE ($w / 2) 480          # parenthesised expression as an argument
BLUR -1                      # bare literal; no expression parsing
```

### Precedence (low to high)

| Level | Operators                                  | Assoc |
|-------|--------------------------------------------|-------|
| 1     | `expr AS dtype` (reinterpret)              | left  |
| 2     | `or`                                       | left  |
| 3     | `and`                                      | left  |
| 4     | `not`                                      | prefix|
| 5     | `==  !=  <  >  <=  >=`                     | chained (see below) |
| 6     | `\|`                                       | left  |
| 7     | `^`                                        | left  |
| 8     | `&`                                        | left  |
| 9     | `<<  >>`                                   | left  |
| 10    | `+  -`                                     | left  |
| 11    | `*  /  //  %`                              | left  |
| 12    | unary `-  ~  &  *`                         | prefix|
| 13    | postfix `[...]` index/slice, `.attr`, `(...)` call | left |

`and` / `or` short-circuit and return the deciding operand. `/` is true
division, `//` floor division. `+` concatenates when either side is a string.
Two strings compare as text (`"10" < "9"` is true, `"1.0" == "1"` is false).
A string against a number coerces when the text is plain ASCII decimal or
float syntax (`"120" > 100` is true, kept from v0.3); text such as `"1_0"`,
`"inf"` or non-ASCII digits is not a number, so `==` is false for it; other
mismatches raise an error. A bool and a number
can be compared with `==` / `!=` only; `true < 10` is an error so an
accidental `(a < b) < c` can never pass silently.

### Chained comparisons

Comparisons at level 5 chain like Python: `a < b <= c != d` means
`a < b and b <= c and c != d`, with every operand evaluated at most once and
evaluation stopping at the first false link. Any mix of the six operators is
allowed, in `SET`, `IF` / `ELIF` / `WHILE` / `ASSERT` and inside parenthesised
command arguments. A parenthesised comparison is a value, not part of the
chain: `(a < b) < c` compares a bool with `c` and is an error.

```
ASSERT 0 < $n < 10 "n out of range"
IF 0 <= $x < $width
```

### Bare identifiers (legacy)

In command arguments and expressions a bare word `name` resolves, in order:
variable, buffer slot, `_`, else the string `"name"` (`HEATMAP jet`). The left
side of an `IF` comparison must be defined (error otherwise); in `ASSERT` it
falls back to the image properties `width height channels depth min max
contour_count detection_count ndim`. The linter warns (PX012) when such a word looks like a
typo of a variable.

Outside `ASSERT` a bare `contour_count` or `width` is just the string
`"contour_count"`, so `SET n contour_count` stores text. Read image
properties with `_.width`, `_.height`, `_.channels` (samples per pixel),
`_.depth` (bits per sample: 8, 16, 32 or 64), `_.ndim`, `_.min`, `_.max`, `_.contour_count` and `_.detection_count` (`SET n _.contour_count`); the linter
warns (PX013) when a `SET` value is a bare property or command name.

**Fixed-choice parameters.** A parameter that accepts a closed set of words
(`CALIPER` direction and polarity, `THRESHOLD` mode, `MORPH` op and shape,
`CVT_COLOR` space, `PAD` / `ROTATE` / `BLEND` mode, `CONVERT_DEPTH` depth,
`LOAD_RAW` / `SAVE_RAW` format and endian, `BLOBS` polarity, `SORT_BLOBS`
column and order, `HEATMAP` colormap, `DRAW_TEXT` font) declares them with
`registry.register(..., choices={"direction": ("h", "v")})`. A bare word that
is one of the choices is that word even when a variable of the same name
exists (`SET h 100` then `CALIPER 10 20 250 50 h` scans horizontally); `$h`
still reads the variable. `/api/language` lists `choices` and the editor offers
them after `name=`. For every other text parameter the old rule stays, and the
linter warns (PX018) when a bare word there is also a variable: write `$name`
or `"name"`.

**Parameter documentation.** A command's docstring can describe its
parameters in an `Args:` section, one `name (unit): sentence` entry each (the
unit is optional). `/api/language` sends each parameter's `doc`, `unit`,
`choices`, type and default. In the editor, hovering any argument of a call
(by position, or as `name=value`) shows that card, and so does typing in a
call: a small card above the line marks the parameter being filled (Escape
closes it). `FUNC` parameters show their declared default.

## 4. Statements

| Statement | Meaning |
|-----------|---------|
| `COMMAND args...` | run a command (builtin, plugin or user FUNC) |
| `SET name <expr>` / `SET name = <expr>` | assign a variable |
| `SET buf[y, x, c] <expr>` | POKE (section 8) |
| `SET *p <expr>` / `*p = <expr>` | write through a pointer |
| `INCLUDE "file.pxl"` | splice another file (link-time) |
| `ASSERT <expr> ["message"]` | fail the run if false |
| `ROI x y w h` ... `ROI_RESET` | run the body on a crop and paste it back |
| `FRAME x y` ... `END` | positions inside the body are relative to the origin (x, y) |
| `WITH *p` ... `END` | run the body in place on a pointed region |
| `ALLOC` `BUF` `USE` `FREE` | buffers (section 8) |
| `FUNC` `RETURN` `GLOBAL` `IMPORT` `FROM` | functions and modules |

`ASSERT` keeps the v0.4 forms: `ASSERT width == 640 "msg"` where `width` may
be a variable or an image property.

### Named arguments

A parameter can be given by name after the positional ones, as `name=value`.
That sets a late optional parameter without repeating the ones before it, and
spells out which number is which:

```
CALIPER 20 50 160 1 polarity=dark_to_bright min_edges=0
THRESHOLD 120 mode=inv
IN_RANGE l1=40 l2=80 l3=80 h1=85 h2=255 h3=255
STATS prefix=hole
```

* The names are the parameter names `pixlang commands` shows (`CALIPER <x:int>
  <y:int> ... [min_edges:int=1]`). A FUNC called like a command takes its own
  parameter names. Names are case-sensitive; a capital such as the `C` of
  `ADAPTIVE_THRESHOLD 11 C=2` is a name when `=` follows it directly.
* Positional arguments come first. A name may appear once and may not repeat a
  parameter that was already given by position; a positional argument after a
  named one is a syntax error. Required parameters are still required, named
  or positional.
* Parameters skipped on the way to a named one take their default, so
  `CALIPER 20 50 160 1 min_edges=0` equals `CALIPER 20 50 160 1 h any 20 1.0 0`.
* The value is anything a positional argument can be: a literal, `$var`, a
  bare word, a string or a parenthesised expression (`width=($w / 2)`).
  Write `name=value` without spaces around `=`; `==` and the other
  comparison operators are unaffected, and so are `SET` and `MEASURE`.
* A mistake in a name is reported at the name, with the closest parameter and
  the usage line: `unknown argument 'polaritty'. Did you mean: polarity?`
  The linter finds it before the run (PX017).
* `ROI` and the other statements with a fixed shape do not take names.

### ASSERT messages

The message is a single string literal. It may refer to variables, so a failure
inside a loop can say which iteration failed:

```
ASSERT $slot_mean > $dark_min "slot $i empty (mean $slot_mean:.2f)"
```

| Written | Result |
|---------|--------|
| `$name`, `${name}` | the variable's value (floats keep 6 significant digits, bools print `true` / `false`) |
| `$name:.2f`, `${name:03d}` | Python format spec; must end in a type letter, falls back to plain text if the value cannot take it |
| `$$` | a literal `$` |

A `$` not followed by a name stays as written, and so does a `$name` that is
not defined (the failure itself is still reported). Use `${i}` before text
that could be read as a format spec: `"slot ${i}:empty"`. A message without
`$` is used as is. Interpolation applies to `ASSERT` messages only; command
arguments are not interpolated. The "but got" part of a failure shows floats
with 6 significant digits (`got 339`, not `got 338.99999999999994`), unless
that would look the same as the value it was compared with: `ASSERT $area == 6`
with 6.000000000000001 says `but got 6.000000000000001`. A failed `CHECK` lists
its operands the same way; the `operands` of a JSON report are always exact.

Measured values carry rounding noise, so an `==` on one fails for no visible
reason. Compare against a range, using the chained form:

```
ASSERT 5.999 < $area_mm < 6.001
CHECK 14.75 <= $width_mm <= 15.25 "width $width_mm:.3f out of tolerance"
```

### Results and verdicts

`ASSERT` stops the run at the first failure. For inspection, record what was
measured and let every check run:

| Statement | Meaning |
|-----------|---------|
| `MEASURE name <expr> [unit]` | record a named number and set `$name`; the unit is a bare word or a string |
| `CHECK <expr> ["message"]` | record pass or fail with the same condition and message rules as `ASSERT`; the run continues |
| `VERDICT` | optional marker after the checks; no effect |
| `VERDICT FAIL "reason"` | reject the part from logic (inside an `IF`); the run continues |

```
MEASURE width_mm ($px * $mm_per_px) mm
CHECK 14.75 <= $width_mm <= 15.25 "width $width_mm:.3f out of tolerance"
CHECK contour_count == 7 "expected 7 parts, found $n"
```

The verdict is `PASS` when the run completed and every check passed, `FAIL`
when a `CHECK`, `VERDICT FAIL` or `ASSERT` failed (a failed `ASSERT` still
stops the run), and `ERROR` when the pipeline could not run. `pixlang run` and
`pixlang batch` print the results and the verdict, and exit **0** for PASS,
**1** for FAIL and **2** for ERROR (a batch exits with its worst file).
`--report FILE` writes JSON, CSV or text. A runtime error inside a `CHECK`
condition is an `ERROR`, not a failed check. The linter warns about a name
measured twice in one block (PX014) and a `CHECK` that contains no variable or
image value (PX015). Details and the report schema: [RESULTS.md](RESULTS.md).

`ROI` clamps to the image, converts gray/colour mismatches, resizes a body
result back to the region, and merges metadata exactly as in v0.4.

`BREAK`, `CONTINUE` and `RETURN` inside a `ROI` or `WITH` leave the block as
if the body had ended there: the region the body produced so far is pasted
back (metadata moved as at `ROI_RESET`), `_` is the whole image again, and
only then does the loop or function end. An error inside a `ROI` also restores
`_` to the whole image, so a debugger sees it, but pastes nothing back.

### FRAME

`FRAME x y [angle=a]` ... `END` makes the positions in its body relative to
an origin, and optionally turned by `a` degrees, so a measurement is written
once and follows the part. After a mark has been
located, every region no longer has to be offset by hand:

```
FIND_TEMPLATE "fiducial.png" 0.8
ASSERT $tpl_found == 1 "fiducial not found"
FRAME $tpl_x $tpl_y            # origin, in image coordinates
    ROI 195 105 30 30          # the hole, as drawn on the master picture
        STATS hole
    ROI_RESET
    CALIPER 40 10 80 20 h any 20 1.0 2
END
```

**The rule.** Inside the block, each *position* parameter of a command is
moved by the origin: the corner of `ROI`, the `x y` of `CALIPER`, `CROP`,
`DRAW_TEXT` and `FIND_TEMPLATE`'s search window, the end points of
`LINE_PROFILE` and `CALIBRATE_FROM`, the four corners of `WARP_PERSPECTIVE`.
Sizes (`w`, `h`, `width`), thresholds and every other value are never moved.
Each command declares which of its parameters are positions (plugins do it
with `points=` when they register, see CONTRIBUTING):

| Command | Positions moved |
|---------|-----------------|
| `ROI` | `x y` |
| `CROP`, `CALIPER`, `DRAW_TEXT` | `x y` |
| `LINE_PROFILE`, `CALIBRATE_FROM` | `x1 y1`, `x2 y2` |
| `WARP_PERSPECTIVE` | `x1 y1` to `x4 y4` |
| `FIND_TEMPLATE` | `search_x search_y` (when a search window is given) |

Frames nest: inside `FRAME 10 0` inside
`FRAME 5 5` the origin is (15, 5). The origin is evaluated when the block
starts and may be any expression (`FRAME $tpl_x ($tpl_y + 5)`).

**Rotation.** `FRAME x y angle=a` also turns the coordinate system by `a`
degrees about the origin, so the coordinates inside the block are written in
the part's own system, whatever the part's pose:

```
LOAD "part.png"
GRAYSCALE
THRESHOLD_OTSU
FIT_RECT                          # rect_cx, rect_cy, rect_w, rect_h, rect_angle
LOAD "part.png"                   # the gray picture again, to measure on
GRAYSCALE
FRAME $rect_cx $rect_cy angle=$rect_angle
    CALIPER -20 -40 41 80 direction=v edges=outer   # across the part, its width
    CALIPER -80 -10 161 21 direction=h              # along it, its length
END
```

* **The angle** is in degrees, positive from the x axis towards the y axis
  (clockwise on the screen, because y points down): exactly what `FIT_RECT`
  reports as `rect_angle` for the long side, so `FRAME $rect_cx $rect_cy
  angle=$rect_angle` puts the x axis along the part. A point (u, v) inside the
  block is at the image position `origin + (u cos a - v sin a, u sin a + v cos a)`.
  Multiples of 90 degrees are exact. It is any expression of one finite number
  and defaults to 0; with no angle the block is the translation described
  above, bit for bit.
* **Nesting.** Angles add and an inner origin is turned by the frames around it:
  inside `FRAME 10 0 angle=90`, `FRAME 5 0 angle=-90` has its origin at (10, 5)
  and no rotation left. `ROI` and `WITH` bodies still start a coordinate system
  of their own (no rotation, no origin), and FUNCs called inside inherit the
  rotation like they inherit the origin.
* **What follows a rotation.** A turned rectangle is no longer a rectangle
  of whole pixel rows, so each command says how it takes part:

  | Command | In a rotated FRAME |
  |---------|--------------------|
  | `CALIPER` | the rectangle and its scan axes turn with the frame: `h` scans along the frame's x axis, `v` along its y axis; the strip is sampled bilinearly |
  | `LINE_PROFILE`, `CALIBRATE_FROM`, `WARP_PERSPECTIVE` | every point is turned |
  | `DRAW_TEXT` | the anchor point is turned; the text itself stays upright |
  | `CROP`, `ROI`, `FIND_TEMPLATE` with a search window | **refused**: they cut or search an axis-aligned region |

  The refusal is an error at the command (`[CROP] takes an axis-aligned
  region, so it cannot run inside the rotated FRAME of line 12 (angle 30). Level
  the picture with ROTATE first, or put the command outside the FRAME. Commands
  that follow it: ...`) and the linter reports it before the run (PX021) when
  the angles are constants, also in a `FUNC` of the same file that is called from
  the frame. An angle that is a variable (`angle=$a`) or a `FUNC` imported from
  another file is not followed by the linter, which cannot know the value; the
  run refuses the command. Nothing is silently approximated: there is no
  bounding box and no rounding of the rectangle to the pixel grid. Positions
  of whole-pixel parameters (`DRAW_TEXT x y`) take the turned position rounded
  to the nearest pixel, halves up. A command with positions that has no
  rule (a plugin without `rotation=`) is refused the same way; commands without
  any position (`BLUR`, `THRESHOLD`, ...) are not affected.
* **Results are still in image coordinates.** `$cal_pos1` and `$cal_pos2` are
  the edges' coordinates along the scan axis, measured in image pixels
  (the image x for `h` without rotation, the image y for `v`); `$cal_x1`,
  `$cal_y1`, `$cal_x2` and `$cal_y2` are the image positions of the two edges, in
  the middle of the region, so they can be drawn or used as the origin of the
  next block. `$cal_dist` is the distance along the scan axis whatever the angle.
  Inside a rotated frame `$cal_pos1` and `$cal_pos2` are projections on that
  scan axis, which may run against the image axis: for `angle=180` a bar at
  y 180 to 220 gives `cal_pos` -220 and -180. Use `$cal_x1`, `$cal_y1`,
  `$cal_x2`, `$cal_y2` for positions and `$cal_dist` or `$cal_dist_mm` for sizes.
* **The region must stay inside the image**: a turned `CALIPER` region with a
  corner outside is an error that names the frame and its angle.
* **Angles that cancel** (`angle=30` inside `angle=-30`) are no rotation, and
  the translation rules apply again.

**Results are in image coordinates.** A FRAME moves what goes *into* a
command, never what comes out: `$cal_pos1`, `$tpl_x`, `blobs[...]`, the
`cal_edges` buffer, `MEASURE` values and everything else a command writes are
positions in the picture, exactly as without the block. A `CALIPER` inside
`FRAME 100 50` that finds an edge 20 px into its region reports `cal_pos1`
as about 120.0, not 20.0. Nothing is converted back and forth behind your
back, so a result can be used as the origin of the next frame.

* **Whole-pixel parameters** (`CALIPER x y`, `CROP x y`, `ROI`, `DRAW_TEXT`)
  move by the origin rounded to the nearest pixel, halves up, because a
  sub-pixel template position such as 100.43 cannot address a pixel;
  floating-point parameters (`LINE_PROFILE`, `WARP_PERSPECTIVE`,
  `CALIBRATE_FROM`) move by the exact origin. A position left at its default
  (`DRAW_TEXT "A"`) moves from the default; one that is unset
  (`FIND_TEMPLATE` without a search window) stays unset.
* **ROI and WITH inside a FRAME.** Their corner moves with the frame, but
  inside them `_` is a crop with coordinates of its own, so the origin does
  not apply there (the example above measures the hole inside the crop at
  position 0, 0 relative to the crop). A `FRAME` inside a `ROI` is relative
  to the crop.
* **FUNCs called inside a FRAME inherit it**, like `ROI`: the origin is part
  of the dynamic context, so a FUNC that measures can be called from any
  frame. Its arguments are not positions and are not moved.
* **Buffer indexing is not moved.** `SET b[y, x] ...`, `b[y, x]` and pointers
  address buffer cells, not picture positions; `FRAME` does not touch them.
* **A region that falls outside the image behaves as the command does
  without a FRAME**: `CALIPER` and `LINE_PROFILE` stop with their usual error
  (it names the shifted coordinates), `ROI` is clamped or reports a region
  outside the image.
* **`BREAK`, `CONTINUE`, `RETURN` and errors** leave the block like any other
  and restore the origin.
* The origin must be two finite numbers; `NaN`, infinity, text and booleans
  are errors. A failed locate leaves `$tpl_x` and `$tpl_y` NaN, so the block
  stops with an error that names the variable and says the template was not
  found; test `$tpl_found` before the block to branch instead. The linter
  warns (PX016) when the origin uses a result that can be NaN without that test.
* The block does not follow geometry changes made inside it: after a `CROP`
  the picture has new coordinates, but the origin stays where it was.
* **Without `angle=` the origin only translates**, and everything above about
  rounding, `ROI` and the commands applies as it always did.
* A command whose parameters are named like positions (`x`, `y`, `x1`, ...)
  but that does not declare them is refused inside a `FRAME` rather than run
  with unshifted coordinates.

The editor draws a `FRAME` as a block like `ROI`, and its debugger lists the
active origins under Variables, "Coordinate frame". A complete example that
finds a mark in four pictures and measures a bar with one caliper is
`examples/v05/fixture.pxl`.

### Where relative paths point

`pixlang run` and `pixlang batch` use two bases, so run a pipeline from the
folder its paths are written for:

| Path | Relative to |
|---|---|
| `LOAD`, `SAVE`, `SAVE_EACH`, `HISTOGRAM_SAVE`, `FIND_TEMPLATE`, `INFER` and the other file arguments of commands | the current working directory |
| `LOAD_GLOB` | the folder of the pipeline file given on the command line |
| `INCLUDE`, `IMPORT`, `FROM` | the folder of the file that contains the statement (`IMPORT` also searches `[link] search_paths`) |

So `pixlang run sub/p.pxl` with `LOAD "img/a.jpg"` reads `./img/a.jpg`, while
`LOAD_GLOB "img/*.jpg"` in the same file reads `sub/img/`.

The editor resolves every one of them against the folder of the opened file
instead. A read that finds nothing there is tried again in the workspace
folder. The bundled examples read from the folder that holds `examples/`, and
their output goes into the workspace.

### Files the editor may write

Inside the workspace the editor still refuses to write some files, because the
tools around it run or trust them: a path with a component that starts with a
dot (`.git`, `.vscode`, `.github`, `.env`; checked as written and after symbolic
links), `pixlang.toml`, `CMakeLists.txt`, `requirements.txt`, and every type a
command does not document. `SAVE`, `SAVE_EACH` and `HISTOGRAM_SAVE` write
`.png .jpg .jpeg .bmp .tif .tiff .webp`; `SAVE_RAW` writes `.bin` and `.raw`;
`EXPORT_C_ARRAY` writes `.h`, `.c` and `.txt`. Names compare in lower case. A
plugin command declares its types with `register(..., paths={"path": "write"},
extensions=(".csv",))`; without `extensions` it gets the picture types. The
limits exist only in the editor: `pixlang run` writes wherever you tell it.

### Image geometry notes

* `ROTATE 90` and `ROTATE 270` swap width and height in the default `crop`
  mode too (a 400x300 image becomes 300x400): they are a lossless transpose,
  and only other angles keep the canvas size.
* `LOAD` ignores the EXIF orientation tag. A photo saved sideways with the
  tag "rotate 90" arrives as stored, so a viewer or `cv2.imread` may show it
  turned differently; fix it with `ROTATE` or `FLIP` where the camera is known.

## 5. Control flow

```
IF $mode == "a"            # any expression; legacy `IF name op value` works
    ...
ELIF $x > 3 and $x < 9
    ...
ELSE
    ...
ENDIF

REPEAT 3 [AS i]            # count must be an integer >= 0
WHILE <expr>               # capped at 1,000,000 iterations by default
FOR i = a TO b [STEP s]    # inclusive; STEP may be negative or fractional
    BREAK | CONTINUE
END
```

* `$ITER` (0-based) and `$ITER1` (1-based) describe the **innermost**
  `REPEAT`; they are restored after the loop and never leak. `REPEAT n AS i`
  and `FOR i` bind loop variables in a per-loop scope that disappears when the
  loop ends and never clobbers an outer variable of the same name.
* The `WHILE` / `FOR` cap is `[run] max_loop_iterations` in `pixlang.toml`
  or `Executor(max_loop_iterations=...)`; exceeding it raises an error.
* `FOR` works out how many values it visits before the first pass and takes
  each as `start + k * STEP`, so `FOR i = 0 TO 0.3 STEP 0.1` runs four times
  (the stop value counts when it is reached within a relative 1e-9). Integer
  bounds and step give integers. A step too small to change the start
  (`FOR i = 1e16 TO 1e16 + 3`) is an error, and a count above the cap fails
  before the body runs.
* `BREAK` / `CONTINUE` outside a loop is a syntax error.

## 6. Functions

```
EXPORT FUNC SHARPEN_TWICE(k)     # ALL_CAPS: command-style
    SHARPEN
    BLUR $k
ENDFUNC

FUNC clamp(v, lo, hi)            # lowercase: expression function
    IF $v < $lo
        RETURN $lo
    ENDIF
    RETURN min($v, $hi)
ENDFUNC

SHARPEN_TWICE 3
SET y clamp($x, 0, 255)
```

A parameter can have a default, which a call may leave out:

```
FUNC GRID(cols, rows=4)
    ...
ENDFUNC

GRID 3                 # rows is 4
GRID 3 5
GRID cols=2            # parameters can be named, as with commands (section 4)
GRID 2 rows=6
```

* A default is a **constant expression**: literals and arithmetic of
  literals (`rows=4`, `scale=2 * 0.5`, `mode="fast"`). It cannot read a
  variable, a buffer or another function, so it means the same in every call
  and scope; the parser rejects anything else, `&` and `*` (the address and
  dereference operators, so `2**3` is not a power) included. It is evaluated
  at each call that leaves the parameter out, and once when the program
  starts, so a default that cannot be computed (`b=1/0`) fails at its `FUNC`
  line (`default for parameter b of f: division by zero`) whether or not it
  is called. A trailing comma in the parameter list (`FUNC f(a,)`) is a syntax
  error.
* Parameters with defaults come last: a parameter without one after a
  parameter with one is a syntax error.
* Calling with too few arguments names the missing parameter
  (`GRID() takes 1 to 2 arguments (cols, rows=4), got 0, missing 'cols'`);
  the linter reports it before the run (PX017). The same holds for an
  `EXPORT`ed FUNC called through `IMPORT` or `FROM ... IMPORT`.

* **Command FUNCs** (ALL_CAPS) are called like commands. They receive the
  caller's current image as `_` and the caller sees the callee's final image.
  `RETURN <image>` replaces it. They cannot be used inside expressions.
* **Expression FUNCs** (any other name) return a value (`none` without
  `RETURN`) and leave the caller's image untouched. They can also be called as
  statements.
* `FUNC` may appear only at the top level of a file. Arity is checked, defaults included.
* **Frames**: each call has its own variable frame. Parameters are locals;
  scalars are passed by value, buffers by reference. `SET` inside a function
  writes a local unless the name is declared `GLOBAL name`. Reads fall back to
  globals. Recursion is allowed up to depth 256.
* **Lookup order** for a command name: user FUNC (local, `FROM` imported,
  `alias.NAME`) then the command registry (plugins/builtins). The linker warns
  (LNK012) when a FUNC shadows a registered command.
* Errors raised inside functions carry a call stack
  (`file:line:col: in caller: call callee` per frame).

## 7. Modules and the linker

```
FROM "lib/filters.pxl" IMPORT SHARPEN_TWICE, clamp
IMPORT "lib/filters.pxl" AS f          # alias defaults to the file stem
f.SHARPEN_TWICE 3
SET y f.clamp($x, 0, 255)
```

* Namespaced calls are `alias.NAME args` (statement) and `alias.name(args)`
  (expression); the alias must be a plain word with no space before `.`.
* Only `EXPORT`ed functions are importable. If a file has no `EXPORT` at all,
  all its functions are public.
* Top-level `SET` statements in an imported module are **global initialisers**,
  run once before the entry file, dependencies first. Other executable
  statements are rejected in imported modules (LNK006).
* `IMPORT` / `FROM` must be top-level statements.

### Linking

`pixlang.linker.link(path)` compiles each file into an **ObjectUnit**
(`path`, `sha256`, `funcs`, `exports`, `imports`, `globals`, `body`, `refs`
with locations) and links them by depth-first search from the entry file.
Module paths resolve relative to the importing file, then the
`[link] search_paths` of `pixlang.toml`. `INCLUDE` is a link-time splice:
cycle-checked, resolved relative to the *including* file, with file-tagged
locations. The result, a **LinkedProgram** (function table, per-unit symbol
tables, global initialisers, entry body, diagnostics), runs without touching
the file system:

```python
prog = link("main.pxl")
Executor(registry=registry).run(prog)
```

`Executor.run()` also accepts a bare `Pipeline` (what `parse()` returns); it
is linked on the fly and `INCLUDE`s are resolved at run time relative to the
including file, as before.

| Code   | Severity | Meaning |
|--------|----------|---------|
| LNK001 | error    | module not found |
| LNK002 | error    | duplicate definition / import name clash |
| LNK003 | error    | import or INCLUDE cycle (full chain reported) |
| LNK004 | error    | INCLUDE file not found |
| LNK005 | error    | FUNC / IMPORT in a file INCLUDEd inside a block |
| LNK006 | error    | executable statement in an imported module |
| LNK007 | error    | imported name does not exist (with suggestion) |
| LNK008 | error    | imported name is not exported |
| LNK009 | error    | command FUNC used in an expression |
| LNK010 | error    | undefined function / unknown module member |
| LNK011 | warning  | unknown command (not a FUNC, not registered) |
| LNK012 | warning  | FUNC shadows a registered command |
| LNK013 | warning  | unused import |
| LNK014 | warning  | global initialised by several modules |
| LNK016 | error    | more than 200 `IMPORT` / `FROM` statements in one file |
| LNK017 | error    | more than 2000 files linked in one program |
| LNK018 | error    | import or INCLUDE chain nested more than 100 files deep |
| LNK019 | error    | a linked file (`IMPORT`, `INCLUDE`, the entry file) larger than 2 MiB |
| LNK020 | error    | `INCLUDE` expands to more than 5000 inclusions or 200 000 statements in one program |

CLI: `pixlang link file.pxl [--map]` prints diagnostics (and the symbol map)
and exits 1 on errors.

### Debugging imported code

The editor's step debugger steps through imported and `INCLUDE`d code like
the edited file's own. Step Into on a call of an imported `FUNC` enters its
body and the editor shows that file read-only over the edited one (a bar names
the file and offers a way back); Step Over runs the call as one step; Step Out
returns to the caller's file. An `INCLUDE` counts as one more level, so Step
Over skips the included statements and Step Into enters them. The call stack
lists `file:line` for each frame, Variables shows the callee's locals and the
globals (including a module's initialisers), and an error inside an imported
`FUNC` is shown at its own file and line.

Breakpoints are set per file: open the file in the editor, or click the gutter
of the imported file while paused. They are remembered per file like the edited
file's, and apply whenever the program links that file. Two `FUNC`s with the
same name in different files are told apart by file, and a module imported
twice (under two names, or from two files) is linked once, so a breakpoint in
it hits for every caller. Module initialisers run before the first statement
of the edited file and do not take the stop on entry; a breakpoint in them
does pause.

The debugger shows only files the linker resolved inside the editor's
workspace (or its bundled examples): an `IMPORT` through `..` or a symlink that
leaves the workspace is a link error, and no other file can be requested.

## 8. Buffers, pointers and memory

### Buffers

Named buffer slots live in `executor.context["checkpoints"]` (also
`context["buffers"]`), the same store `CHECKPOINT`, `OVERLAY`, `BLEND`,
`COMPARE` and `BITWISE_*` use. A slot holds an n-dimensional numpy array,
shape `(height, width)` or `(height, width, channels)`.

```
ALLOC canvas 640 480 3 u8 0   # name width height [channels] [dtype] [fill]
BUF orig                      # store a copy of _ in slot orig
BUF mask (orig & 0xF0)        # store a copy of an expression result
USE canvas                    # _ := a copy of canvas
FREE orig, mask               # release slots
```

`ALLOC name w h` defaults to 1 channel, `u8`, fill 0. A buffer name used in an
expression yields the array itself (by reference); a *variable* of the same
name wins.

### PEEK and POKE

```
SET v orig[12, 40, 2]         # (y, x, channel); integers only; negatives allowed
SET orig[12, 40, 2] 255       # POKE
SET orig[0:2, :] 0            # slice assignment (scalar or buffer)
```

Reading a slice (`SET s orig[0:2, 0:2]`) yields a **copy**; use `&` for a
live view. Stores convert with a C-style cast: **integer stores wrap around**
(`u8` 256 becomes 0, -1 becomes 255; `i8` 200 becomes -56).

### Attributes

`width height channels depth dtype nbytes stride itemsize size ndim shape addr`.
`stride` is bytes per row (of the parent for views), `itemsize` bytes per
element, `size` the element count, `addr` the address of the first byte
(stable while the buffer lives, for display). Pointers also have `offset`
(bytes from the start of the base buffer). `channels` is the samples per pixel and `depth` the bits per sample (`itemsize * 8`).

### Pointers

A pointer is a live numpy view into a buffer, made with `&`:

```
SET p &orig[10:110, 20:220]   # region of a buffer
SET q &orig                   # whole buffer
SET r &p[1:5, 1:5]            # pointer into a pointer
*p = 7                        # or SET *p 7 : write through (broadcasts)
SET v *p                      # read the current contents (a view / scalar)
WITH *p                       # run the body on the region, in place
    BLUR 5
END
```

* Pointers carry `(slot, generation, index)`; a pointer made from a pointer
  inherits the parent's slot and generation, and `WITH *p` checks the pointer
  again before writing the body's result back.
* `FREE`, re-`ALLOC`, and `BUF`
  over an existing slot bump the slot's generation; using a stale pointer
  raises `use-after-free (line N)` (names the line of the `FREE` and where the
  pointer was taken) or `dangling pointer` (slot reallocated).
* `WITH` runs its body with `_` set to a copy of the region, then writes the
  result back through the view (gray/colour and size mismatches are
  converted). The caller's `_` is untouched.
* `ROI x y w h ... ROI_RESET` behaves exactly as in v0.4 (it crops `_`).
* Pointer arithmetic (`p + n`) is not supported; use slices.
* `&_` is rejected (store `_` with `BUF` first).

### Reinterpreting and converting

```
SET raw orig AS u32           # same bytes, no copy; sizes validated
SET f   CAST(orig, f32)       # converting copy (wrapping C-style cast)
SIZEOF(u16)                   # 2
```

`AS` first tries a numpy view along the last axis, then a flat view of a
contiguous buffer; otherwise it raises `cannot reinterpret N bytes ...`.
Writes through the view are visible in the original.

### Whole-buffer arithmetic

All operators work element-wise on buffers (and buffer/scalar):

```
SET mask (orig & 0xF0) | (orig >> 4)
```

Integer buffers keep their dtype and **wrap like hardware registers**: a
Python int operand is converted to the buffer dtype first, so `u8 250 + 10`
is `4`, `i16 32767 + 1` is `-32768`, `u8 0x81 << 1` is `2`. Bitwise operators
require integer buffers. Comparisons give boolean masks; a multi-element
buffer has no truth value (use `any()` / `all()`). Shape mismatches raise a
clear error. `//` and `%` of integer buffers by zero (a zero element of the
divisor included) raise `division by zero` like the scalar operators; float
buffers keep NumPy's `inf` / `nan`, and `/` is always a float division.

## 9. Builtin functions

| Function | Notes |
|----------|-------|
| `min(a, b, ...)`, `max(...)` | scalars, buffers (element-wise), or one buffer (reduction) |
| `abs(x)`, `sqrt(x)`, `floor(x)`, `ceil(x)`, `round(x[, n])` | numbers or buffers; `n` must be within -400 and 400 |
| `clamp(v, lo, hi)` | numbers or buffers |
| `int(x)`, `float(x)`, `str(x)`, `hex(n)`, `bin(n)` | conversions (`int("0x10")` works) |
| `len(x)` | string length / buffer height |
| `sum(buf)`, `mean(buf)`, `any(buf)`, `all(buf)`, `copy(buf)` | reductions (`sum` cannot overflow) |
| `CAST(x, dtype)` | converting copy |
| `SIZEOF(dtype)` | bytes per element |
| `ZEROS(w, h[, c[, dtype]])` | new buffer |

User FUNCs shadow builtins of the same name inside their unit.

## 10. Errors and diagnostics

* **`PixSyntaxError(SyntaxError)`**: `.lineno`, `.offset` (1-based column),
  `.filename`, `.msg`, plus `.line`, `.col`, `.file`, `.pretty()`.
* **`PixRuntimeError(RuntimeError)`**: `.line`, `.col`, `.file`, `.msg`,
  `.trace` (call stack). Message prefix: `[PixLang] Error at line N, col C ...`;
  command failures read `[PixLang] Error at line N ... (CMD args): reason`.
* **`PixAssertionError(AssertionError)`** for failed `ASSERT`;
  **`PixLinkError(PixRuntimeError)`** with `.diagnostics`.

Diagnostics render compiler-style:

```
pipeline.pxl:3:7: error: unexpected int '5' ...
    BLUR 3 5
           ^
```

Common syntax errors: `END without REPEAT, WHILE, FOR or WITH`,
`unterminated IF block opened at line N (expected ENDIF)`, `INCLUDE cycle:
a.pxl → b.pxl → a.pxl`, `unterminated string literal`.

### Resource limits

Commands refuse work that would run for minutes or exhaust memory, with an
error that names the limit:

| Limit | Value | Applies to |
|---|---|---|
| Image size | 64 Mpx / 512 MiB (lower in the editor) | `LOAD`, `RESIZE`, `PAD`, `ALLOC`, ... |
| Buffer size | the same limits, applied to what `CAST`, `copy`, arithmetic on buffers and the other buffer functions make | expressions (`CAST(big, f64)`, `a * b`) |
| Live buffers | 2048 MiB per run (512 MiB in the editor): every buffer, array variable, the current image and the temporaries of the expression being evaluated, together | `ALLOC`, `BUF`, `CHECKPOINT`, `SET x CAST(...)`, expressions; the error says the live buffers would hold N MiB and to `FREE` what is no longer needed |
| Kernel side | `min(255, 2*max(width, height)+1)` of the image | `BLUR`, `MEDIAN_BLUR`, `ADAPTIVE_THRESHOLD` (block size), `DILATE`, `ERODE`, `MORPH`, `FILTER2D` |
| Morphology iterations | 1000 | `DILATE`, `ERODE` |
| Blobs | 10 000 kept blobs | `BLOBS`, `CONNECTED_COMPONENTS` (threshold or raise `min_area` first) |
| Linked files | 2000, 200 imports per file, 2 MiB per file | `IMPORT`, `FROM`, `INCLUDE` (LNK016, LNK017, LNK019) |
| Generated text | 1 GiB per file (twice the per-array byte limit; the editor may set less) | `EXPORT_C_ARRAY`: refused from the image size before anything is written; written in bands, cancellable |
| Glob walk | 100 000 folders looked through, 1 000 000 matches, 2 separate `**` parts in a pattern (consecutive `**` count once); `**` does not enter linked folders | `LOAD_GLOB`, `pixlang batch` |
| Include expansion | 5000 inclusions and 200 000 spliced statements per program, counted over the whole include tree (a file included ten times by ten files counts a hundred times) | `INCLUDE` when linking and linting (LNK020) |

A value above a limit is an error, never silently clamped.

`LOAD_GLOB` matches linked files but `**` does not descend into a linked folder, so a link that
points back up (`img/up -> ..`) cannot make a pattern run forever; name the linked folder in the
pattern (`img/up/*.png`) to read through it. Results are sorted as before and hidden names match only
a pattern part that starts with a dot.

### Measuring time and memory

`pixlang run p.pxl --profile` prints, per source line, the time, the image after
the line and how far the line pushed the process's peak memory
(`docs/RESULTS.md`, "Profile"); `--verbose` prints the image size and the peak
after every command. Look at the `peak +MB` column to see which command a
run's memory goes to, then free what it holds (`FREE`), or load and process a
smaller image.

What the numbers say, measured on synthetic 8 to 64 Mpx PNG and JPEG images
(gray and colour) on a 4-core machine:

| Pipeline on a 20 Mpx colour PNG (57 MiB decoded) | wall time | peak resident memory |
|---|---|---|
| `LOAD` alone | 0.53 s | 206 MiB |
| `LOAD`, `GRAYSCALE`, `BLUR 5`, `THRESHOLD 128`, `SAVE` | 0.80 s | 207 MiB |
| `LOAD`, `GRAYSCALE`, `THRESHOLD_OTSU`, `DILATE`, `ERODE`, `BLOBS` | 0.96 s | 218 MiB |
| `LOAD`, `CHECKPOINT`, `GRAYSCALE`, `BLUR`, `INVERT`, `BLEND` | 0.8 s | 256 MiB |

- The decode is about 85 % of the time of a typical pipeline, and it is also the
  memory peak: adding `GRAYSCALE`, `BLUR` and `THRESHOLD` to a `LOAD` of a 64 Mpx
  colour PNG left the process peak at 535 MiB, the same as `LOAD` alone.
  Single-image commands that filter or convert need one to three times the
  image beside it for as long as they run.
- `BLEND`, `OVERLAY` and `COMPARE` work on bands of rows, so they no longer copy both
  images to float. Beside the inputs, `BLEND` and `OVERLAY` need one more image
  (their result: 3 times a colour image's size in all, 61 MiB beyond the inputs for 20 Mpx,
  150 MiB for 50 Mpx; they were 28 times, 1.6 GiB and 4 GiB, and take less than half the time).
  `COMPARE` needs about 4.5 times beyond the inputs (255 MiB for 20 Mpx), because the float32
  difference stays whole: a mean over bands would round differently from the mean over the
  array, and results must not change. A layer of another size is resampled whole first, which
  adds a float32 copy of the result's size. Results are bit for bit what they were.
- `STATS` holds one float64 copy of the image (8 times a colour image's size, 458 MiB for 20 Mpx;
  it was 16 times) for the same reason: the standard deviation is summed over the whole copy.
  A command's inner temporaries are not part of the live-buffer budget above; the result
  arrays of `BLEND`, `OVERLAY` and `COMPARE` are, and are checked before they are allocated.
- `DITHER` (error diffusion) needs the size of its result beyond the input: 1.0 times (58 MiB for a
  20 Mpx colour image, 145 MiB for 50 Mpx; it was 32 times, 1.8 GiB and 4.5 GiB, in the same time). Only
  the pixels of one anti-diagonal are in flight, so it keeps four columns of running sums per row
  instead of a float copy of the image, and rounds into the output depth as it goes. The additions to
  each pixel are in the same order as before, so the result is bit for bit the same.
- `BLOBS` needs the 32-bit label image (4 bytes per pixel) and the mask OpenCV labels, so about 6 times a
  gray mask beyond the input (118 MiB for 20 Mpx, 291 MiB for 50 Mpx; it was 8 times, 155 and 339 MiB):
  the mask is built in bands straight into bytes and freed after the labelling, and the outline of
  each blob is traced on its bounding box only. What stays is the label image itself, OpenCV's
  tables while it labels, and for a blob as large as the image a box-sized patch with OpenCV's
  bordered copy of it. A mask of thousands of tiny blobs also costs OpenCV's statistics (about
  18 bytes per label, found before the 10 000-blob limit is applied). Prefer `BLOBS` on a `RESIZE`d or
  `CROP`ped image when the full size is not needed.

Two ideas from the issue "Lazy image loading & memory profiling" were examined
and **not** implemented, because the measurements show no gain that survives
PixLang's rules:

- **Deferred decoding of `LOAD`.** Of the eleven shipped examples that `LOAD` a file, nine
  run `RESIZE` straight after it and one asserts on the width, and nearly every
  pipeline processes the image at once, so the decode would only move to the next line and a line with an error
  would change. The header check that refuses oversized images and the
  unreadable-file error must stay at the `LOAD` line (the error names the line
  that read the file, and the editor shows the loaded image for it); a decode
  deferred past `CHECKPOINT`, `ROI`, `FRAME` or a `FUNC` call would also raise a
  corrupt-body error far from the file it belongs to. Decoding at reduced
  resolution (`IMREAD_REDUCED_*`) is faster only for JPEG (50 Mpx colour: 502 ms
  full, 327 ms at half size, 282 ms at a quarter) and not at all for PNG (1252 ms
  full, 1276 ms at half size: the decoder reads everything and shrinks it), and it
  gives other pixel values than `LOAD` followed by `RESIZE`, so a pipeline's
  measurements and calibration would depend on the file format.
- **Tiled processing of images above 50 Mpx** (a `TILES n halo=h ... END` block).
  Splitting the work cannot lower the process peak here, because the whole image
  is decoded into memory by `LOAD` and stays there as the current image, and the
  decode is the peak (see above); a tile would save only the filter's own one to
  three image copies, never the load. It would be sound only for a command that
  declares that each output pixel depends on a fixed neighbourhood (pointwise
  commands, `BLUR`, `MEDIAN_BLUR`, `DILATE`, `ERODE`, `SOBEL` ... with the halo no
  smaller than the kernel radius and the image border handled as untiled), and it
  would have to refuse every global command (`THRESHOLD_OTSU`, `EQUALIZE_HIST`,
  `NORMALIZE`, `BLOBS`, `STATS`, `RESIZE`, `ROTATE`, `FIND_TEMPLATE`, ...) by name.
  The commands that really hit the memory ceiling are exactly those (`BLOBS`,
  `STATS`) or take two images (`BLEND`, `OVERLAY`, `COMPARE`). What would help is
  banded evaluation inside `BLEND`, `OVERLAY` and `COMPARE`, with a test that
  the result is identical to the whole-image computation, and a decoder that
  streams rows, which OpenCV does not offer.

## 11. Linter

| Rule | Severity | Checks |
|------|----------|--------|
| PX000 | warning | a rule crashed (reported instead of hidden) |
| PX001 | error | the pipeline does not start with `LOAD`, `LOAD_GLOB`, `USE`, `ALLOC`, `INCLUDE` or a call of a user `FUNC` |
| PX002 | warning | no `SAVE` / `SAVE_EACH` |
| PX003 | warning | `FIND_CONTOURS` not followed by a draw command |
| PX004 | error / warning | `OVERLAY` / `BLEND` / `COMPARE` use a checkpoint that does not exist yet (error), or that is created on only some paths: one `IF` branch, a loop that may run zero times (warning) |
| PX005 | error / warning | a variable is used before anything defines it, or is set on only some paths (see below) |
| PX006 | info | the same command twice in a row in one block (not across a block boundary, not a measuring command) |
| PX007 | warning | `RESIZE` after a filtering step |
| PX008 | error / warning | `REPEAT` with a negative or non-integer count / `REPEAT 0` |
| PX009 | info | empty pipeline (PX002 is reported for it as well) |
| PX010 | info | `THRESHOLD` on an image that may still be colour (a `LOAD` cannot be known to be gray, so this is a hint; anything that makes the image gray ends it) |
| PX011 | error | unknown command; also an unknown function in an expression when the linter runs without a file (with a file the linker reports it as LNK010) |
| PX012 | warning | a bare word becomes a string but looks like a defined variable |
| PX013 | warning | a `SET` value is a bare image property or command name |
| PX014 | warning | the same `MEASURE` name twice on one path: in one block, or again inside a loop, `IF` or `ROI` below an earlier one (sibling branches are fine) |
| PX015 | warning | a `CHECK` that cannot depend on the part |
| PX016 | warning | a "nothing found" result (`NaN`) is used without the test that says whether it is real |
| PX018 | warning | a bare word in a text parameter is also a variable name (write `$name` or `"name"`) |
| PX017 | error | a `name=value` argument names no parameter, repeats a positional one, or a required parameter is missing; a call with too few or too many positional arguments, also of a `FUNC` called inside an expression (`SET a area()`) and, when linting a file, of a `FUNC` imported from another file |
| PX019 | warning | a statement after `BREAK` / `CONTINUE` / `RETURN`, or after an `IF` / `ELSE` whose every arm leaves, which no path reaches |
| PX020 | warning | a `WHILE` whose condition (variables and literals only) nothing in the body can change, and the body has no `BREAK` / `RETURN`, FUNC call or function call |
| PX021 | error | `CROP`, `ROI` or another command that takes an axis-aligned region inside a `FRAME` whose angle is a constant other than 0, also in a `FUNC` of the same file called from there; a variable angle and imported `FUNC`s are not checked (section 4) |
| PX022 | warning | a `FUNC` (or one it calls) reads a global that no statement before the call defines but a later one does, so the call fails at run time; only calls between top-level statements are judged, a definition that may come first (in a block, in a loop) means no warning |

The linker adds its own LNK codes (see `pixlang/linter/engine.py` for the
details of each rule). Blocks and included files are analysed.

PX005 is order-aware: a variable is defined from the `SET`, `FOR`, `MEASURE`
or command that defines it onwards, and knows the variables of `pixlang.toml`.
Commands declare the variables they write (`CALIPER` writes `cal_n`,
`STATS img` writes `img_mean`, ...), so `$cal_n` is fine after `CALIPER` and an
error before it. The same declarations feed the editor's autocomplete.

A variable that only some paths set is a warning ("may be undefined"): written in
one branch of an `IF` (or in an `IF` without `ELSE`, or in all but one `ELIF`
arm), in a loop that can run zero times (`REPEAT $n`, `WHILE`, a `FOR` with
variable bounds) or that `BREAK`s before the write, or in a `FUNC` that writes it
on only one path. Writing it in every branch, or before the `IF` or loop, ends
the doubt. A branch that ends in `BREAK`, `CONTINUE` or `RETURN` does not count
as a path, `IF 1` / `IF 0` and loops with literal bounds that surely run are
taken at their word, and a read that sits under the same `IF` condition as the
write is accepted. A name used in a loop before the statement that sets it later
in the body is accepted (it comes from the previous iteration).

PX016 covers three ways of reading a missing value as a real one. `CALIPER` with
`min_edges 0` (or a `min_edges` variable or expression that can be 0: a variable
the pipeline sets to 0 somewhere, or to something computed; a variable nothing in
the pipeline sets is not guessed at) does not stop when there is no edge and reports `cal_dist` as
NaN, which `CHECK` and `ASSERT` refuse; the rule asks for a read of `$cal_n`
after the call so that the pipeline decides what a missing edge means.
`FIND_TEMPLATE` never stops: `$tpl_x`, `$tpl_y`, `$tpl_cx`,
`$tpl_cy` are NaN and `$tpl_score` is whatever scored best when nothing was
found, so using any of them needs a read of `$tpl_found` after the call.
`DETECTIONS_TO_VARS` writes NaN numbers and an empty label when nothing was
found, so using `$det_best_x` and its siblings in arithmetic needs a read of
`$det_count` (or of the prefix you gave it) after the call. A later call of the same command ends the
range that is searched.

`pixlang run` and `pixlang batch` apply the PX011, PX017 (argument count and
names) and linker error checks before executing (after loading plugins); `--no-preflight` skips them.
`pixlang lint` and `pixlang validate` accept `--var key=value` (repeatable, as
for `run`); PX005 treats those variables and the `[variables]` of
`pixlang.toml` as defined. `pixlang watch` lints with its `--var` variables too.
`[lint] ignore = [...]` is honoured when a file path is known
(`Linter.lint(pipeline, path=...)` / `lint_file`).
`pixlang lint` and `pixlang watch` load plugins by the rules of `run`
(entry-points always, local and directory plugins with `--trust-plugins` or
`[plugins] trust_local = true`; `lint` also takes `--no-plugins`). While a
plugin file exists but is not trusted, an unknown command is reported by PX011
as a warning that names the file instead of an error, because the file may be
the one that defines it.

## 12. Configuration (`pixlang.toml`)

```toml
[defaults]   verbose = false
[variables]  width = 640            # injected before the run
[lint]       ignore = ["PX006"]
[link]       search_paths = ["lib"] # relative to the toml file
[run]        max_loop_iterations = 1000000
[defaults]   plugins = true         # false: load no plugins
[plugins]    trust_local = false    # true: load <stem>.plugins.py and the plugin directory
```

Keys that are not listed here are ignored. There is no `[defaults] lint` or
`[batch] output_dir`: switch the lint of `watch` off with `--no-lint` and the
check before `run` with `--no-preflight`; `SAVE_EACH` paths are relative to
the current directory.

Uses `tomllib` (3.11+), `tomli` when installed, else a built-in reader that
handles tables, strings, numbers, booleans, arrays and trailing comments.

## 13. Grammar

```
pipeline   := (statement NL)*
statement  := command | SET target ['='] expr | '*' unary '=' expr
            | IF expr NL block (ELIF expr NL block)* [ELSE NL block] ENDIF
            | REPEAT expr [AS word] NL block END
            | WHILE expr NL block END
            | FOR word ['='] expr TO expr [STEP expr] NL block END
            | BREAK | CONTINUE
            | ROI arg arg arg arg NL block ROI_RESET
            | FRAME arg arg [angle '=' arg] NL block END
            | WITH expr NL block END
            | INCLUDE STRING | ASSERT expr [STRING]
            | MEASURE word expr [word | STRING]
            | CHECK expr [STRING]
            | VERDICT [FAIL STRING]
            | [EXPORT] FUNC word ['(' [param (',' param)*] ')'] NL block ENDFUNC
            | RETURN [expr] | GLOBAL word (',' word)*
            | IMPORT STRING [AS word] | FROM STRING IMPORT word (',' word)*
            | ALLOC word arg arg [arg] [dtype] [arg]
            | BUF word [expr] | USE expr | FREE word (',' word)*
param      := word ['=' constant-expr]         # defaults come last; literals and arithmetic only
command    := (COMMAND | word '.' COMMAND) arg* named*
named      := word '=' arg                     # no spaces around '='; after all positional args
arg        := INT | FLOAT | STRING | VAR | word | true | false | '(' expr ')'
target     := word ['[' index (',' index)* ']'] | '*' unary
index      := expr | [expr] ':' [expr] [':' [expr]]
expr       := Pratt expression; precedence table in section 3
comparison := operand (('==' | '!=' | '<' | '>' | '<=' | '>=') operand)+   # chained
```

## 14. Compatibility with v0.4

* All v0.4 programs that put each statement on its own line (or use `\`) run
  unchanged. **Newlines now end statements**: `BLUR 3` followed by a line
  starting with a number is a syntax error instead of an extra argument.
* In command arguments an expression must be parenthesised.
* `$ITER` / `$ITER1` now refer to the innermost loop and are removed after it.
* Legacy AST shapes (`Command`, `SetVar`, `IfBlock.var_name/op/cmp_value`,
  `RepeatBlock`, `RoiBlock`, `IncludeStmt`, `AssertStmt`) are preserved; v0.5
  adds fields and node types (`ast_nodes.py` docstring). Literal arguments
  and `SET` values are still plain Python values; expressions are `Expr`
  nodes.
* Not in v0.5 (next steps): a bytecode / IR backend, an on-disk compile
  cache, and pointer arithmetic.

## 15. Blob analysis

`BLOBS`, `SORT_BLOBS` and `DRAW_BLOBS` count and measure the objects of a
binary mask, with a size filter.

```
THRESHOLD_OTSU
BLOBS 50                      # ignore anything under 50 px
ASSERT blobs_n == 6 "expected six parts"
SORT_BLOBS x                  # slot 0 is the leftmost blob
SET first_width blobs[0, 2]
DRAW_BLOBS
```

`BLOBS [min_area=0] [max_area=0] [polarity=bright] [connectivity=8]`

* The image must be a mask: every non-zero pixel has the same value (255, 1,
  65535, 1.0 ...) and counts as foreground. `polarity=dark` makes the **zero**
  pixels foreground instead. A grayscale or colour image with several non-zero
  levels is rejected with a pointer to `THRESHOLD` / `THRESHOLD_OTSU`: an
  automatic Otsu level would silently change results with the lighting.
  `THRESHOLD_OTSU` of an image with a single value (an empty scene) gives an
  all-0 mask, so `blobs_n` is 0, not one blob the size of the frame.
  Colour and BGRA masks are reduced to gray first (alpha is ignored).
* `min_area` and `max_area` are inclusive and in **pixels**; `max_area=0` means
  no upper limit. `connectivity` is 4 or 8 (diagonal pixels touch).
* The image is left unchanged. The kept blobs' outer contours are attached to
  it, so `_.contour_count`, `DRAW_BOUNDING_BOXES` and `DRAW_CONTOURS` work on
  them. Any earlier contours are replaced.
* Variables: `blobs_n` (blobs kept) and `blobs_total_area` (pixels, holes
  excluded).
* Buffer `blobs`: float64, one row per kept blob, **largest area first** (equal
  areas in reading order), replaced by every `BLOBS` run. Zero blobs give a
  buffer with zero rows (`blobs.height == 0`); `ALLOC` still refuses empty
  buffers, `BLOBS` is the only way to get one. Use another `BUF name blobs`
  before the next `BLOBS` to keep a second analysis.

| col | name | meaning |
|----:|------|---------|
| 0 | `x` | left edge of the bounding box (px) |
| 1 | `y` | top edge |
| 2 | `w` | box width |
| 3 | `h` | box height |
| 4 | `cx` | centroid x (pixel centres are integers) |
| 5 | `cy` | centroid y |
| 6 | `area` | pixel count; holes are not counted |
| 7 | `perimeter` | length of the outer contour through pixel centres; holes ignored |
| 8 | `angle` | direction of the long side of the minimum-area rectangle, `[0, 180)` degrees, measured from the x axis towards the bottom of the image; squares report `[0, 90)` |
| 9 | `circularity` | `4*pi*area / perimeter^2`, at most 1; 0 for a single pixel |
| 10 | `aspect` | long side / short side of that rectangle, at least 1 |

Calibration hook: when the variable `mm_per_px` is set to a positive number
(for example by a calibration step, or `SET mm_per_px 0.05`) `BLOBS` appends
two columns, `11` = `area_mm2` and `12` = `perimeter_mm`, and sets
`blobs_total_area_mm2`. Without it the table has 11 columns and no mm names.

`SORT_BLOBS <column> [asc|desc]` reorders the `blobs` table **and** the image's
contours by a column name (`x y w h cx cy area perimeter angle circularity
aspect`). A buffer's rows cannot be permuted from the language, hence the
command. Ties keep their order. It fails if the image's contours are not the
ones `BLOBS` produced.

`DRAW_BLOBS [thickness=2] [numbers=1]` outlines every blob of the image in the
colour of its index (a fixed palette, so index 0 is always the same colour)
and writes the index next to it; `numbers=0` omits the digits. Gray, BGRA,
16-bit and float images are handled as in `DRAW_BOUNDING_BOXES`.

### Contours and geometry

Contours (and `CONNECTED_COMPONENTS` results) are pixel coordinates of one
image. Commands that move pixels (`RESIZE`, `CROP`, `ROTATE`, `ROTATE90`,
`FLIP`, `PAD`, `AUTO_CROP`, `WARP_PERSPECTIVE`, the loaders) drop them, so
`_.contour_count` is 0 afterwards; commands that keep geometry (`BLUR`,
`THRESHOLD`, `MORPH`, `CVT_COLOR`, drawing ...) keep them. `_.contour_count`
is also 0 before any contour search.

`ROI` is a crop for the body: contours and components of the whole image are
not visible inside it (`_.contour_count` is 0 until the body finds some), and
what the body finds is moved back by the region's offset at `ROI_RESET`, so
`FIND_CONTOURS` inside a `ROI` followed by `DRAW_BOUNDING_BOXES` after
`ROI_RESET` draws where the parts are. Contours and the component list are
translated; the label image of `CONNECTED_COMPONENTS` is as small as the region
and is dropped, and nothing is kept when the body resized the region. Contours
found before the `ROI` stay as they were unless the body finds new ones.
`WITH *p` runs on a copy without metadata and leaves the image's contours
alone. The `blobs` buffer is a snapshot and is
not touched by later geometry changes: its coordinates belong to the image
`BLOBS` saw.

## 16. Metrology

Commands in the `Metrology` category measure; none of them changes the
image. **Scale warning:** `CALIPER` always works on the 0-255 scale, whatever
the depth of the image (a 16-bit or float image is scaled first), so its
`threshold` is in 8-bit gray levels. `THRESHOLD` works in the image's own
units (0-65535 for uint16, 0-1 for normalised floats); do not copy a number
from one to the other on a non-uint8 image. Results land in variables (like `STATS`) and, for vectors, in typed
buffers. Read results with `$name` (`ASSERT $cal_dist_mm < 6.1`) or a bare
name. Every command declares what it writes, so the linter (PX005) and the
editor's autocomplete know `$cal_n` after `CALIPER` and not before.

### Conventions

* **Pixel centres.** The pixel with index `i` is centred on coordinate `i`:
  index 0 is 0.0, an edge between pixels 9 and 10 is at 9.5, a region
  `x w` covers the centres `x .. x+w-1`, and the width of a blob is counted
  to the pixel edges. This is the OpenCV drawing convention.
* **Intensity** is on a 0-255 scale for every depth (uint16 and float images
  are scaled, colour is converted to gray) so thresholds do not depend on depth.
* **Angles** are in degrees, measured from the x axis towards the y axis
  (clockwise on screen, y points down). `ROTATE` is counter-clockwise, so
  `ROTATE $rect_angle expand` levels a part measured by `FIT_RECT`.
* **Regions** must lie inside the image: a fixture that drifts out of frame is
  an error, never silently clamped. Coordinates are relative to the current
  image (inside `ROI` that is the cropped region) and, inside a `FRAME`, to the
  frame origin; results are always in image coordinates.
* **Missing results are `NaN`.** A value that could not be measured (an edge
  position, a distance, an edge score, the position of a template that was not
  found) is NaN, never a number such as `-1` that a limit could accept.
  `CALIPER` raises when it finds fewer than `min_edges` edges (default 1), so
  a lost part stops the run; use `min_edges 0` to branch on `cal_n` instead.
  `FIND_TEMPLATE` reports `tpl_found = 0` and NaN positions. Every ordinary
  comparison with NaN is false, but `!=` and `not (a > 6)` would be true, so a
  `CHECK` or `ASSERT` whose evaluated operands include a NaN always fails with
  `operand is not a number: cal_dist_mm (no edge pair was found)`. That holds
  wherever the NaN sits: a variable, a buffer element, a function result or an
  arithmetic result, inside `not`, `and`, `or`, nested or chained comparisons.
  An operand that short-circuiting does not evaluate (`true or $m > 1`) is not
  looked at. `MEASURE` of a NaN records it (JSON `null`, CSV empty cell, `NaN`
  on the console with a warning marker) and does not change the verdict by
  itself. `IF`, `ELIF` and `WHILE` follow the same rule with the opposite
  outcome: a condition whose evaluated operands include a NaN is false for
  every operator, so `IF $m != 1`, `IF not ($m > 1)` and `IF $m` do not run
  their branch and `WHILE $m != 1` does not loop; test `$cal_n` or
  `$tpl_found` to branch on a missing result. What a called `FUNC` reads inside
  its own body does not count, only the values it returns. Only scalar NaN
  counts; a buffer that holds NaN compares element by element as before.
  `FRAME` with a NaN origin is an error that names the
  variable. `DETECTIONS_TO_VARS` follows the same rule: with nothing detected
  `det_best_conf`, `det_best_x`, `det_best_y`, `det_best_w` and `det_best_h` are
  NaN and `det_best_label` is `""` (a string has no NaN), so a `CHECK` on a box
  fails and `$det_count` tells the pipeline why.
  A NaN or infinite value for a float parameter of any command (`ROTATE $cal_dist`,
  `GAMMA`, `THRESHOLD`, `CALIPER` sigma and threshold, ...) is an error that names
  the command and the parameter, as integer parameters always were; it used to
  flow into the filter and blank the image with a PASS. Test `$cal_n` or
  `$tpl_found` first.
* **Calibration.** `CALIBRATE` / `CALIBRATE_FROM` define `mm_per_px` and
  `px_per_mm`. A command that measures a length (`CALIPER`) also writes a
  `..._mm` variable while `mm_per_px` is defined; blob analysis writes
  `<prefix>_area_mm2` in the same situation.

| Command | Writes |
|---------|--------|
| `CALIBRATE <mm_per_px>` | `mm_per_px`, `px_per_mm` |
| `CALIBRATE_FROM <x1> <y1> <x2> <y2> <known_mm>` | same, from two points a known distance apart |
| `CALIPER <x> <y> <w> <h> [direction=h] [polarity=any] [threshold=20] [sigma=1.0] [min_edges=1] [edges=strongest]` | `cal_n`, `cal_pos1`, `cal_pos2` (the two edges `edges` selects, in scan order), `cal_x1`, `cal_y1`, `cal_x2`, `cal_y2` (their image positions), `cal_dist`, `cal_dist_mm`, `cal_score1`, `cal_score2`, buffer `cal_edges` (rows: position, strength, polarity) |
| `LINE_PROFILE <x1> <y1> <x2> <y2> [width=1]` | buffer `profile` (1 x N, read `profile[0, i]`), `profile_len`, `profile_min`, `profile_max`, `profile_mean` |
| `FIT_RECT` | `rect_cx`, `rect_cy`, `rect_w` (>= `rect_h`), `rect_h`, `rect_angle` in (-90, 90] |
| `FIT_CIRCLE` | `circle_cx`, `circle_cy`, `circle_r`, `circle_err` |
| `FIND_TEMPLATE <path> [min_score=0.8] [search_x search_y search_w search_h]` | `tpl_found`, `tpl_score`, `tpl_x`, `tpl_y`, `tpl_cx`, `tpl_cy` |

**CALIPER** averages the rectangle across the scan direction (`h`: left to
right, `v`: top to bottom), smooths with a Gaussian of `sigma` pixels and
takes the peaks of the gradient that reach `threshold` gray levels per pixel;
each peak is refined to sub-pixel with a parabola. Polarity is along the scan
direction: `dark_to_bright` is a rising intensity. The gradient peak of a
step of height H is about 0.4 H / sigma, so lower the threshold when raising
sigma. `cal_edges` is removed when no edge is found.

`edges` chooses which two of the found edges become `cal_pos1` and `cal_pos2`:
`strongest` (default) takes the two with the highest gradient, `outer` the
first and the last edge, `first` the two nearest to the start of the scan line
and `last` the two nearest to its end. Use `outer` to measure the width of a
part between its outermost edges when something inside it (a hole, a step, a
print) has stronger edges than the outline; `cal_n` and `cal_edges` still hold
every edge. With fewer than two edges `cal_pos2` and `cal_dist` are NaN, as
for any selection, and `CHECK` on them fails.

`cal_pos1` and `cal_pos2` are the edge coordinates along the scan axis in image
pixels: the image x for `direction=h`, the image y for `v`. `cal_x1`, `cal_y1`
and `cal_x2`, `cal_y2` are the same two edges as image positions, taken in the
middle of the region across the scan, and are NaN when the edge is missing. In a
rotated `FRAME` (section 4) the region and its axes turn with the frame and
`cal_pos` is the coordinate along the turned scan axis (negative for `angle=180`
or 90, where the axis runs against the image's); the two points are what to
draw or chain, and `cal_dist` what to check.

*Accuracy, measured* on synthetic bars drawn with 64 x 64 supersampling (16-bit,
so rounding does not enter), 50 px long, background 40 and bar 200, a bar width
of 30 px plus a random fraction, a random sub-pixel origin (`FRAME cx cy
angle=a` with the bar's true centre), `direction=v`, `sigma=1`, `threshold=10`,
24 bars per angle. The error is `cal_dist` minus the true width:

| angle of the frame | mean | worst |
|---|---|---|
| 0 | -0.002 px | 0.012 px |
| 90, 180, 270 | -0.035 px | 0.10 px |
| 17, 30, 45, 123.4 | -0.02 px | 0.06 px |

So a measurement is good to about 0.01 px without a frame and to about 0.1 px
in a rotated one; at exact quarter turns with a fractional origin the width
reads about 0.03 px too small on average, a bias that repeats and is not noise. Do not read more digits of
`cal_dist` than the bias allows, and calibrate on a gauge measured the same
way when an absolute error below 0.1 px matters.

*Narrow bars are read too wide*, because the smoothing merges the two edge
peaks and pushes them apart. Measured with `threshold=2`, no frame, 12 bars:

| bar width | error, `sigma=1` | error, `sigma=2` |
|---|---|---|
| 2 px | +0.94 px | +2.50 px |
| 3 px | +0.33 px | +1.68 px |
| 4 px | +0.06 px | +1.05 px |
| 6 px | 0.00 px | +0.24 px |
| 8 px | 0.00 px | +0.01 px |
| 12 px and wider | 0.00 px | 0.00 px |

As a rule of thumb keep the bar at least `4 * sigma` pixels wide (8 px for
`sigma=2`) for an error below 0.1 px, or lower `sigma`; a narrower bar reads wider than it is. The numbers
were made on a fixed seed with a synthetic edge of contrast 160; real edges add
blur and noise of their own, so check a known part.

**FIT_RECT** and **FIT_CIRCLE** use the largest 8-connected blob of nonzero
pixels of a binary mask, exactly like `BLOBS`: a gray image (more than one
non-zero level) is an error that points at `THRESHOLD` / `THRESHOLD_OTSU`
(after a `ROTATE` threshold again, interpolation makes gray edges).
`rect_angle` is the direction of the long side; for
a square (sides within 0.5 px) it is folded into (-45, 45], the smallest
rotation that levels it. The circle radius is that of the pixel edge. An outline
that lies on a line (a blob one pixel wide) is an error, not a circle.

`FIT_RECT` encloses the staircase of a tilted edge, so a tilted bar comes out
wider than it is: a 200 x 40.25 px bar (drawn eight times larger and averaged
down, threshold 127) measures `rect_h` 40.0 at 0 degrees, 41.5 at 5, 41.6 at
15, 41.7 at 25 and 41.0 at 45 degrees, and `rect_w` up to 1.4 px too long. Use
`FIT_RECT` for position and angle, and measure sizes with `CALIPER` in a
`FRAME` turned by `rect_angle` (section 4): on the same bars it reads 40.32 to
40.38 px.

**FIND_TEMPLATE** (`min_score` must be between -1 and 1) matches translation only, on gray, with normalised
cross-correlation (brightness and contrast changes do not matter).
`tpl_x`, `tpl_y` are the centre of the template's top-left pixel and
`tpl_cx`, `tpl_cy` the centre of the template, all sub-pixel. They are
floats; use `round()` where an integer is needed. Only the best match is
reported.

```
CALIBRATE_FROM 20 40 120 40 5            # 100 px are 5 mm
FIND_TEMPLATE "fixture.png" 0.85
ASSERT tpl_found == 1 "fixture not found"
FRAME $tpl_x $tpl_y                      # positions below are relative to the template
    CALIPER 40 10 200 60 h any 20 1.5 2
END
ASSERT cal_dist_mm > 5.95 and cal_dist_mm < 6.05
```

A complete example is `examples/v05/measure_width.pxl`.

## 17. ML inference

Commands in the `ML` category run an ONNX model on the current image and work
with what it found. They need the optional dependency (the `ml` extra, `pip install -e ".[ml]"`
in a checkout, or `pip install onnxruntime`); without it `INFER` stops with
`onnxruntime is not installed` and the other commands still work on detections
that are already there.

```
LOAD "frame.jpg"
INFER "yolov8n.onnx" 0.30 0.45 "coco.names"   # model [conf] [iou] [labels file]
FILTER_DETECTIONS person 0.5
DRAW_DETECTIONS 2
DETECTIONS_TO_VARS                            # det_count, det_best_label, ...
CHECK detection_count >= 1 "nothing found"
SAVE "detected.jpg"
```

| Command | Effect |
|---|---|
| `INFER model [conf=0.25] [iou=0.45] [labels]` | runs the model; the image is unchanged, `detections` and `inference` are attached |
| `FILTER_DETECTIONS label [min_conf=0]` | keeps the detections with that label (any case), that class id, or `"*"` for any, at `min_conf` or better |
| `DRAW_DETECTIONS [thickness=2] [min_conf=0]` | draws each box and a `label 0.87` chip in a colour per class; gray becomes BGR, alpha is kept, other depths are scaled |
| `CROP_DETECTION [index=0] [padding=0]` | crops to the index-th most confident detection (0 is the best), grown by `padding` pixels and clamped to the image |
| `DETECTIONS_TO_VARS [prefix=det]` | sets `{prefix}_count`, `{prefix}_best_conf`, `{prefix}_best_label`, `{prefix}_best_x`, `{prefix}_best_y`, `{prefix}_best_w`, `{prefix}_best_h` |
| `CLASSIFY_TO_VARS [prefix=cls]` | for a classifier: sets `{prefix}_label`, `{prefix}_conf`, `{prefix}_index` of the best class and, for the best three, `{prefix}_1_label`, `{prefix}_1_conf`, `{prefix}_1_index`, `{prefix}_2_label`, `{prefix}_2_conf`, `{prefix}_2_index`, `{prefix}_3_label`, `{prefix}_3_conf`, `{prefix}_3_index` |

`ASSERT` and `CHECK` read the number of detections as `detection_count`, and
expressions as `_.detection_count`; it is 0 before any inference.
`DETECTIONS_TO_VARS` sets the number and the most confident detection; with
nothing detected the numbers are NaN (a `CHECK` on them fails, with the reason
in its message) and the label is `""`; the linter (PX016) wants you to rule
this out with `$det_count` before using the box in arithmetic.

`CLASSIFY_TO_VARS` is the same for a classifier model, whose output is a score
vector: `INFER model conf iou labels` reads it as `classification` (scores
inside 0..1 are kept as they are, so sigmoid and quantised probabilities stay
what the model said, also when rounding pushed one by up to 1e-6 past 0 or 1;
any score further outside 0..1 makes the vector logits and applies a softmax;
the class names come from the labels file, else `class_<id>`), and the command
turns the best three into variables. **Limit:** a vector of true logits that
all lie in 0..1 (`[0.2, 0.9]`) cannot be told from probabilities and is kept
as they are, so its confidence is overstated (0.9 instead of 0.67); a model
that should be read with certainty ends in a softmax inside its graph. `{prefix}_label` is the name of the best class, `{prefix}_conf` its
confidence (a probability for softmax output) and `{prefix}_index` its class number; `{prefix}_1_*`, `{prefix}_2_*`
and `{prefix}_3_*` are the best, second and third (rank 1 repeats the best).
A rank the model cannot fill (a two-class model has no third) and scores that are
not numbers give an empty label and NaN for `conf` and `index`, never `-1`, so
`CHECK $cls_conf >= 0.9` fails instead of passing. Only the top three are
written; use the `classification` metadata through a plugin for more.

```
LOAD "part.png"
INFER "ok_nok.onnx" labels="ok_nok.names"
CLASSIFY_TO_VARS
CHECK $cls_label == "ok" "classified as $cls_label ($cls_conf:.2f)"
CHECK $cls_conf >= 0.9 "not sure enough"
```


### What INFER feeds the model

The model's declared input decides: NCHW or NHWC, rank 3 or 4, float32,
float16, float64 or uint8, one or three channels. The image is converted from
BGR to RGB (gray, BGRA with the alpha dropped, 16-bit and float images are
accepted) and scaled to 0..1; a uint8 model gets the raw 0..255 values. With
fixed height and width the image is scaled to fit and centred on a gray
(114) canvas. With a dynamic size the image is scaled down only when its
longest side exceeds 1280 pixels, then padded to multiples of 32. Models with
more than one input are refused. The tensor is held to the per-image size
limit.

### What INFER understands

| Output | Read as |
|---|---|
| `[1, 4+N, M]` or `[1, M, 4+N]` | YOLOv8 / v11: centre x, y, width, height, then one score per class |
| `[1, M, 5+N]` | YOLOv5: confidence is objectness times class score |
| `[1, M, 6]`, `[M, 6]` | already suppressed: x1, y1, x2, y2, score, class |
| one score vector (`[1, K]`, `[K]`) | classification: top five in `classification`; scores inside 0..1 are kept, any score outside it gets a softmax; a model with one class is a classifier too |

Boxes given as 0..1 fractions are scaled to the model input. Candidates under
`conf` are dropped, the best 3000 go to class-wise non-maximum suppression at
`iou`, and at most 300 detections remain, best first. Boxes are mapped back
through the letterbox to the original image, clamped, rounded to integers, and
dropped when nothing is left of them.

For a two-dimensional output the channel axis is the one that matches the
labels file (`4+N` or `5+N`), else 84 or 85 (the COCO models), else the
shorter one. A tensor with fewer candidates than channels is therefore
misread; pass a labels file with one line per class and the right axis is
found. An output that is not recognised yields no detections and a `note` in
`inference` instead of an error. Exported detectors that rescale boxes to the
original image themselves are not supported.

Class names come from the labels file (one per line, UTF-8 with or without a
byte order mark), else the COCO names for an 80-class model, else `class_<id>`.
Blank lines at the end are ignored; a blank line in the middle is an error that
names the line, because it would take a class number and show up as an empty
label.

### Metadata

`INFER` attaches to the image, which `SAVE` and the drawing commands ignore:

* `detections`: a list of `{class_id, label, confidence, bbox}`, `bbox` being
  `[x, y, w, h]` in pixels of the image INFER saw;
* `inference`: `model`, `input_shape`, `outputs` (shape and dtype of each),
  `ms`, and `note` when the output was not understood;
* `outputs`: the raw output arrays; `classification` for score vectors.

Plugins can read them with the registry (`image["detections"]`).

### Detections and geometry

`detections` are pixel coordinates, so they follow the same rules as contours
(see the geometry notes in section 15). Commands that move pixels (`RESIZE`,
`CROP`, `ROTATE`, `FLIP`, `PAD`, `CROP_DETECTION` ...) drop them and
`_.detection_count` is 0 afterwards; commands that keep geometry (`BLUR`,
`GRAYSCALE`, drawing ...) keep them. `DRAW_DETECTIONS`, `FILTER_DETECTIONS`,
`DETECTIONS_TO_VARS` and `CROP_DETECTION` stop with a message only when `INFER`
never ran on this image (or its detections were dropped by a command that moves
pixels), so run `INFER` after the last command that changes the size of the
image. An `INFER` that found nothing is not an error for the first three (they
draw nothing, keep nothing, write NaN); `CROP_DETECTION` stops, because
there is nothing to crop to.

Inside `ROI`, `INFER` sees only the region, and at `ROI_RESET` the boxes it
found are moved by the region's offset, which is exact for boxes. Detections
of the whole image are not visible inside the body and survive a body that
finds none. That makes tiling easy: run the model on each region and
`DRAW_DETECTIONS` once at the end.

### Models and files

The model and labels paths are file paths; the editor only reads them from its
workspace. A model is loaded once per run and reused by `REPEAT`, `FOR` and
every image of a batch; it is loaded again when the file changes. No model is
shipped with PixLang. `python scripts/make_demo_onnx.py models/demo_detector.onnx`
writes a synthetic detector that returns the same person and dog whatever the
image, for trying the commands; `examples/v05/detect.pxl` uses it.

A model may keep its weights in a separate file (ONNX external data). onnxruntime
before 1.24.1 reads that file from any path the model names, so in the editor `INFER`
refuses such a model while an older onnxruntime is installed (Python 3.9 and 3.10 cannot
get 1.24.1); run it with `pixlang run`, use Python 3.11 or newer, or save the model with
its weights inside. Models without external data are not affected.

**A model is code, not data.** onnxruntime executes the graph, so run only
models you trust. What PixLang bounds: the model path is confined to the
workspace in the editor; a model whose *declared* output shape already needs
more than the per-array limit (64 Mpx values / 512 MiB, lower in the editor)
is refused before it runs; the labels file may hold at most 1 MiB and 10 000
lines; the editor's time limit stops a model between nodes and inside `Loop`
iterations (`RunOptions.terminate`). What it does not bound: memory that a
model allocates *during* the run for tensors whose size depends on the input
or is not declared (an `Expand`, `ConstantOfShape` or `Tile` feeding a
reduction), and the time a single huge node takes before the stop is seen.
onnxruntime offers no per-run memory limit, and `RLIMIT_AS` is process-wide, so
a hostile model can still use a lot of memory. External weights
(`external_data` locations) are resolved by onnxruntime: releases before 1.24.1
follow `..` and absolute locations out of the model's folder (checked against
1.19.2, 1.21.1, 1.22.1 and 1.23.2; 1.24.1 and later reject them). onnxruntime 1.24.1 and later need Python 3.11 or newer, so on
Python 3.9 and 3.10 only the unpatched releases can be installed: do not
load models from untrusted sources there.
