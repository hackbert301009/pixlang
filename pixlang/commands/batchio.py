"""LOAD_GLOB and SAVE_EACH, the DSL commands that pair up in a batch run.

LOAD_GLOB expands its pattern relative to the pipeline file and, in a batch,
loads the file the runner chose (``ctx["batch_override"]``) instead of
re-globbing. SAVE_EACH formats its output path from ``{name}``, ``{stem}``,
``{ext}``, ``{index}``, ``{index1}``, ``{dir}`` and any pipeline variable.
The loop itself lives in pixlang.batch.
"""
from __future__ import annotations

import glob
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List

from .confine import is_utf8_path
from .errors import CommandError
from .image import read_image, require_image, unwrap, write_image
from .limits import check_image_file
from .templates import TemplateError, common_base, input_fields, render_template

BATCH_OUTPUTS_KEY = "batch_outputs"     # shared by the runs of one batch: target -> input that wrote it

if TYPE_CHECKING:
    from .registry import CommandRegistry


def register_batch_commands(registry: CommandRegistry) -> None:
    """Register LOAD_GLOB and SAVE_EACH into the given registry."""

    def cmd_load_glob(image, pattern: str, _ctx: dict = None):
        """LOAD_GLOB "frames/*.jpg"  — load all files matching a glob pattern.

        Expands the pattern (relative to the pipeline file) and stores the
        matched file list in the pipeline context. In batch mode the runner
        selects the file for each run (``batch_override``); otherwise the
        first match is loaded.

        In the context, sets:
            batch_files   : list of matched Path objects
            batch_index   : current index (0-based)
            batch_current : Path of the current file
            name, stem    : filename without extension
            ext           : file extension
            dir           : parent directory

        Args:
            pattern: glob pattern for the files, relative to the pipeline file; ** matches folders.

        Examples:
            LOAD_GLOB "images/*.jpg"
            LOAD_GLOB "frames/frame_*.png"
            LOAD_GLOB "/data/scans/**/*.tiff"
        """
        if _ctx is None:
            raise RuntimeError("[LOAD_GLOB] Requires executor context.")
        _ctx.setdefault("vars", {})

        override = _ctx.get("batch_override")
        if override is not None:
            current = Path(override)
            files = list(_ctx.get("batch_files") or [current])
            index = _ctx.get("batch_index")
            if index is None:
                index = files.index(current) if current in files else 0
        else:
            base_dir = _ctx.get("pipeline_dir", Path("."))
            files = expand_pattern(pattern, base_dir)
            guard = _ctx.get("path_guard")
            if guard is not None:
                files = [f for f in files if guard.allows(f)]   # symlinks can lead out
            if not files:
                raise FileNotFoundError(
                    f"[LOAD_GLOB] No files matched pattern: '{pattern}'\n"
                    f"  Searched from: {base_dir}"
                )
            current, index = files[0], 0

        _ctx["batch_files"] = files
        update_batch_ctx(_ctx, current, index)

        check_image_file("LOAD_GLOB", str(current))
        loaded = read_image(current)
        if loaded is None:
            raise OSError(f"[LOAD_GLOB] Cannot read: {current}")
        return loaded

    cmd_load_glob.fresh_image = True
    registry.register("LOAD_GLOB", category="I/O", paths={"pattern": "glob"},
                      geometry="changes")(cmd_load_glob)

    @registry.register("SAVE_EACH", category="I/O", paths={"template": "template"},
                       geometry="preserves")
    def cmd_save_each(image, template: str, _ctx: dict = None):
        """SAVE_EACH "output/{stem}_result.png"  — save each batch image with template name.

        Template variables:
            {name} / {stem}  — filename without extension
            {ext}            — original file extension (e.g. ".jpg")
            {index}          — zero-based batch index
            {index1}         — one-based batch index (supports {index1:03d})
            {dir}            — original file's parent directory
            {parent}         — name of the original file's directory
            {path}           — the file's path below the common folder of the batch,
                               separators written as "__" (a/x.png -> a__x.png)
            {hash}           — first 8 hex digits of the SHA-256 of the resolved path
            {<var>}          — any pipeline variable

        The output directory is created automatically if it does not exist.
        LOAD_GLOB must have run first; for a single image use SAVE.

        Args:
            template: output path with {name}, {stem}, {ext}, {index}, {index1}, {dir}, {parent}, {path}, {hash} or {variable} placeholders.

        Examples:
            SAVE_EACH "output/{stem}.png"
            SAVE_EACH "results/{name}_processed{ext}"
            SAVE_EACH "batch_{index1:03d}_{stem}.png"
        """
        require_image("SAVE_EACH", image)
        if _ctx is None:
            raise RuntimeError("[SAVE_EACH] Requires executor context.")

        img, _ = unwrap(image)
        if not _ctx.get("batch_current"):
            # the template fields come from the current batch file; without one every
            # run would write the same "unknown" name
            raise RuntimeError("[SAVE_EACH] No batch file is current: run LOAD_GLOB first, "
                               "or use SAVE for a single image")
        current = Path(_ctx["batch_current"])
        idx = int(_ctx.get("batch_index", 0))
        fields: Dict[str, Any] = dict(_ctx.get("vars", {}))
        fields.update(input_fields(current, idx, common_base(_ctx.get("batch_files") or [current])))
        try:
            out_path = render_template(template, fields)
        except TemplateError as e:
            raise RuntimeError(f"[SAVE_EACH] {e}") from None
        _claim_output(_ctx, out_path, str(current), template)

        guard = _ctx.get("path_guard")
        if guard is not None:       # variables can turn a harmless template into any path
            out_path = guard.resolve(out_path, "write")
        written = write_image("SAVE_EACH", out_path, img)
        if _ctx.get("verbose"):
            print(f"       → {written}")
        return image


def _claim_output(ctx: dict, target: str, source: str, template: str) -> None:
    """Refuse a target another input of this batch already wrote: the earlier result would be lost."""
    outputs = ctx.get(BATCH_OUTPUTS_KEY)
    if outputs is None:
        return
    key = str(Path(target).resolve())
    earlier = outputs.setdefault(key, source)
    if earlier != source:
        raise RuntimeError(
            f"[SAVE_EACH] {source} and {earlier} would both be written to {target!r}; add "
            f"{{parent}}, {{path}} or {{hash}} to the template {template!r}")


def update_batch_ctx(ctx: dict, file_path: Path, index: int) -> None:
    """Sync batch context variables for the current file."""
    ctx["batch_current"] = file_path
    ctx["batch_index"]   = index
    v = ctx.setdefault("vars", {})
    v["name"]   = file_path.stem
    v["stem"]   = file_path.stem
    v["ext"]    = file_path.suffix
    v["index"]  = index
    v["index1"] = index + 1
    v["dir"]    = str(file_path.parent)


def expand_pattern(pattern: str, base_dir: Any = ".") -> List[Path]:
    """Expand *pattern* (relative to *base_dir* unless absolute); sorted, files only."""
    p = Path(str(pattern)).expanduser()
    resolved = p if p.is_absolute() else Path(base_dir) / p
    found = sorted(Path(m) for m in glob.glob(str(resolved), recursive=True)
                   if Path(m).is_file())
    for match in found:
        if not is_utf8_path(match):
            raise CommandError("LOAD_GLOB", f"file name {str(match)!r} is not valid UTF-8; rename the file")
    return found
