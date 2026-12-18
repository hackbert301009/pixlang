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
            {<var>}          — any pipeline variable

        The output directory is created automatically if it does not exist.

        Examples:
            SAVE_EACH "output/{stem}.png"
            SAVE_EACH "results/{name}_processed{ext}"
            SAVE_EACH "batch_{index1:03d}_{stem}.png"
        """
        require_image("SAVE_EACH", image)
        if _ctx is None:
            raise RuntimeError("[SAVE_EACH] Requires executor context.")

        img, _ = unwrap(image)
        current = Path(_ctx.get("batch_current") or "unknown.jpg")
        idx = int(_ctx.get("batch_index", 0))
        fields: Dict[str, Any] = dict(_ctx.get("vars", {}))
        fields.update({
            "name": current.stem, "stem": current.stem, "ext": current.suffix,
            "index": idx, "index1": idx + 1, "dir": str(current.parent),
        })
        try:
            out_path = template.format(**fields)
        except (KeyError, ValueError, IndexError) as e:
            raise RuntimeError(f"[SAVE_EACH] Template error in '{template}': {e}") from None

        guard = _ctx.get("path_guard")
        if guard is not None:       # variables can turn a harmless template into any path
            out_path = guard.resolve(out_path, "write")
        written = write_image("SAVE_EACH", out_path, img)
        if _ctx.get("verbose"):
            print(f"       → {written}")
        return image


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
