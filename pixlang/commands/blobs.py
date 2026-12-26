"""Blob analysis: connected components of a binary mask, measured and drawn."""
from __future__ import annotations

import math
from typing import Optional

import cv2
import numpy as np

from .builtin import (
    CATEGORIES,
    _color,
    _color_canvas,
    _command,
    _ensure_gray_raw,
    _put_text,
    _row_bands,
)
from .cancel import check_cancel
from .errors import CommandError
from .image import require_image, unwrap, wrap
from .limits import check_array, check_blob_count
from .registry import CommandRegistry

BLOB_COLUMNS = ("x", "y", "w", "h", "cx", "cy", "area", "perimeter",
                "angle", "circularity", "aspect")
MM_COLUMNS = ("area_mm2", "perimeter_mm")
BLOBS_BUFFER = "blobs"
SCALE_VARIABLE = "mm_per_px"
POLARITIES = ("bright", "dark")
ORDERS = ("asc", "desc")
CONNECTIVITIES = (4, 8)
LABEL_ITEMSIZE = np.dtype(np.int32).itemsize
TABLE_ITEMSIZE = np.dtype(np.float64).itemsize
AXIS_PERIOD_DEG = 180.0
SQUARE_PERIOD_DEG = 90.0

# BGR in 8-bit units; a blob always gets the colour of its index modulo the palette
PALETTE = ((0, 200, 255), (0, 255, 80), (255, 160, 0), (255, 0, 200),
           (0, 120, 255), (255, 255, 0), (80, 80, 255), (200, 255, 0))
LABEL_FONT = cv2.FONT_HERSHEY_SIMPLEX
LABEL_SCALE = 0.5
LABEL_THICKNESS = 1
LABEL_GAP_PX = 4
LABEL_BASELINE_PX = 12

CANCEL_CHECK_EVERY = 256     # blobs between looks at the cancel event

CATEGORIES.update({"BLOBS": "Analysis", "SORT_BLOBS": "Analysis", "DRAW_BLOBS": "Annotation"})


def foreground_mask(cmd: str, img: np.ndarray, polarity: str = "bright") -> np.ndarray:
    """Foreground of a binary mask as 0/1 bytes; shared by every command that measures a mask.

    Built in bands of rows: the non-zero levels of a whole image would be copied for the
    check, and a boolean mask plus its byte copy sit beside the label image otherwise.
    """
    gray = _ensure_gray_raw(img)
    mask = np.empty(gray.shape, np.uint8)
    level = None
    for first, end in _row_bands(gray.shape):
        band = gray[first:end]
        lit = band != 0
        levels = band[lit]
        if levels.size:
            # a NaN differs from everything, itself included, as it does for min() != max()
            if level is None:
                level = levels[0]
            if (levels != level).any():
                raise CommandError(
                    cmd, "the image is not a binary mask (it has more than one non-zero level). "
                         "Apply THRESHOLD or THRESHOLD_OTSU first.")
        mask[first:end] = lit if polarity == "bright" else ~lit
    return mask


def _scale(ctx: dict) -> Optional[float]:
    raw = ctx.get("vars", {}).get(SCALE_VARIABLE)
    if raw is None:
        return None
    try:
        scale = float(raw)
    except (TypeError, ValueError):
        scale = float("nan")
    if isinstance(raw, bool) or not scale > 0 or not math.isfinite(scale):
        raise CommandError("BLOBS", f"{SCALE_VARIABLE} must be a positive number, got {raw!r}")
    return scale


def _outline(labels: np.ndarray, x: int, y: int, w: int, h: int, label: int) -> np.ndarray:
    # a boolean array is 0/1 bytes already; a copy of the patch of a large blob would sit beside the label image
    patch = (labels[y:y + h, x:x + w] == label).view(np.uint8)
    found = cv2.findContours(patch, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE, offset=(x, y))[-2]
    return max(found, key=len)


def _orientation(rect) -> tuple:
    """(angle of the long axis in [0, 180), long/short side ratio) from a minAreaRect.

    Contour points are pixel centres, so the rectangle is one pixel short
    of the pixel extent in each direction; adding it back keeps one-pixel
    wide blobs from dividing by zero.
    """
    _, (rw, rh), angle = rect
    rw, rh = rw + 1.0, rh + 1.0
    if math.isclose(rw, rh):
        return angle % SQUARE_PERIOD_DEG, 1.0
    long_axis = angle if rw > rh else angle + SQUARE_PERIOD_DEG
    return long_axis % AXIS_PERIOD_DEG, max(rw, rh) / min(rw, rh)


def _measure(contour: np.ndarray, area: int) -> tuple:
    perimeter = cv2.arcLength(contour, True)
    angle, aspect = _orientation(cv2.minAreaRect(contour))
    circularity = min(1.0, 4 * math.pi * area / perimeter ** 2) if perimeter > 0 else 0.0
    return perimeter, angle, circularity, aspect


def _store_buffer(ctx: dict, name: str, table: np.ndarray) -> None:
    # same bookkeeping as the executor's own buffer writes, so stale pointers are caught
    gens = ctx.setdefault("buffer_gen", {})
    gens[name] = gens.get(name, 0) + 1
    ctx.setdefault("buffer_freed", {}).pop(name, None)
    ctx.setdefault("checkpoints", {})[name] = (table, {})


def _check_window(min_area: int, max_area: int) -> None:
    if min_area < 0 or max_area < 0:
        raise CommandError("BLOBS", f"min_area must be >= 0 and max_area must be >= 0 "
                                    f"(0 means unlimited), got {min_area} and {max_area}")
    if max_area and max_area < min_area:
        raise CommandError("BLOBS", f"max_area {max_area} is smaller than min_area {min_area}")


def register_blobs(r: CommandRegistry) -> None:

    @_command(r, "BLOBS", choices={"polarity": POLARITIES}, defines=("blobs_n", "blobs_total_area", "blobs_total_area_mm2"),
              buffers=(BLOBS_BUFFER,))
    def cmd_blobs(image, min_area: int = 0, max_area: int = 0, polarity: str = "bright",
                  connectivity: int = 8, _ctx: dict = None):
        """BLOBS [min_area] [max_area] [polarity] [connectivity]  — measure the connected blobs of a binary mask.

        Non-zero pixels are foreground (polarity "dark" makes the zero
        pixels foreground); any other image must be thresholded first.
        max_area 0 means no upper limit. Areas are in pixels.

        Writes the kept blobs, largest first, to the float64 buffer "blobs",
        one row each, with columns
            x y w h cx cy area perimeter angle circularity aspect
        (bounding box, centroid, pixel count without holes, outer contour
        length, long-axis angle in [0, 180) degrees clockwise from the
        x axis, 4*pi*area/perimeter^2 capped at 1, long/short side of the
        minimum-area rectangle), the variables blobs_n and blobs_total_area,
        and attaches their contours to the image for DRAW_BOUNDING_BOXES,
        DRAW_CONTOURS and _.contour_count. If the variable mm_per_px is
        set, two more columns hold area_mm2 and perimeter_mm and
        blobs_total_area_mm2 is set too.

        Args:
            min_area (px²): smaller blobs are dropped; 0 keeps all.
            max_area (px²): larger blobs are dropped; 0 means no upper limit.
            polarity: bright takes the non-zero pixels as foreground, dark the zero pixels.
            connectivity: 4 joins pixels only through their edges, 8 also through corners.

        Example:
            THRESHOLD_OTSU
            BLOBS 50
            ASSERT blobs_n == 6 "expected six parts"
        """
        require_image("BLOBS", image)
        if _ctx is None:
            raise RuntimeError("[BLOBS] Requires executor context.")
        _check_window(min_area, max_area)
        if polarity not in POLARITIES:
            raise CommandError("BLOBS", f"polarity {polarity!r} is not one of {', '.join(POLARITIES)}")
        if connectivity not in CONNECTIVITIES:
            raise CommandError("BLOBS", f"connectivity must be 4 or 8, got {connectivity}")
        scale = _scale(_ctx)
        img, _ = unwrap(image)
        check_array("BLOBS", img.shape[0], img.shape[1], 1, LABEL_ITEMSIZE)
        mask = foreground_mask("BLOBS", img, polarity)
        _, labels, stats, centroids = cv2.connectedComponentsWithStats(
            mask, connectivity=connectivity)
        del mask

        areas = stats[1:, cv2.CC_STAT_AREA]
        keep = areas >= min_area
        if max_area:
            keep &= areas <= max_area
        # stable, so equal areas stay in reading order
        order = (np.flatnonzero(keep) + 1)[np.argsort(-areas[keep], kind="stable")]
        check_blob_count("BLOBS", len(order))
        columns = len(BLOB_COLUMNS) + (len(MM_COLUMNS) if scale else 0)
        check_array("BLOBS", len(order), columns, 1, TABLE_ITEMSIZE)

        table = np.zeros((len(order), columns), np.float64)
        contours = []
        for row, label in enumerate(order):
            if row % CANCEL_CHECK_EVERY == 0:
                check_cancel(_ctx)
            x, y, w, h, area = (int(v) for v in stats[label][:5])
            contour = _outline(labels, x, y, w, h, label)
            contours.append(contour)
            perimeter, angle, circularity, aspect = _measure(contour, area)
            table[row, :len(BLOB_COLUMNS)] = (x, y, w, h, *centroids[label], area,
                                              perimeter, angle, circularity, aspect)
            if scale:
                table[row, len(BLOB_COLUMNS):] = (area * scale ** 2, perimeter * scale)

        _store_buffer(_ctx, BLOBS_BUFFER, table)
        found = _ctx.setdefault("vars", {})
        found["blobs_n"] = len(order)
        found["blobs_total_area"] = int(areas[order - 1].sum())
        if scale:
            found["blobs_total_area_mm2"] = float(table[:, len(BLOB_COLUMNS)].sum())
        result = wrap(image)
        result["contours"] = contours
        return result

    @_command(r, "SORT_BLOBS", choices={"column": BLOB_COLUMNS, "order": ORDERS}, buffers=(BLOBS_BUFFER,))
    def cmd_sort_blobs(image, column: str, order: str = "asc", _ctx: dict = None):
        """SORT_BLOBS <column> [asc|desc]  — reorder the "blobs" table and the image's contours by a column.

        Columns: x y w h cx cy area perimeter angle circularity aspect.
        Equal values keep their current order. Use "x" for left-to-right
        slot logic; there is no way to permute a buffer's rows otherwise.

        Args:
            column: the blobs-table column to sort by.
            order: asc sorts small to large, desc large to small.
        """
        require_image("SORT_BLOBS", image)
        if column not in BLOB_COLUMNS:
            raise CommandError("SORT_BLOBS", f"unknown column {column!r}. "
                                             f"Valid: {', '.join(BLOB_COLUMNS)}")
        if order not in ORDERS:
            raise CommandError("SORT_BLOBS", f"order {order!r} is not one of {', '.join(ORDERS)}")
        entry = (_ctx or {}).get("checkpoints", {}).get(BLOBS_BUFFER)
        if entry is None:
            raise CommandError("SORT_BLOBS", f"there is no '{BLOBS_BUFFER}' table; run BLOBS first")
        table = entry[0]
        img, meta = unwrap(image)
        contours = meta.get("contours", [])
        if len(contours) != len(table):
            raise CommandError(
                "SORT_BLOBS", f"the image has {len(contours)} contours but the '{BLOBS_BUFFER}' "
                              f"table has {len(table)} rows; run BLOBS again")
        keys = table[:, BLOB_COLUMNS.index(column)]
        # negating keeps a descending sort stable for ties
        permutation = np.argsort(-keys if order == "desc" else keys, kind="stable")
        _store_buffer(_ctx, BLOBS_BUFFER, table[permutation])
        result = wrap(image)
        result["contours"] = [contours[i] for i in permutation]
        return result

    @_command(r, "DRAW_BLOBS")
    def cmd_draw_blobs(image, thickness: int = 2, numbers: bool = True):
        """DRAW_BLOBS [thickness] [numbers]  — outline each blob of the image in its own colour, numbered by index.

        The index is the row of the "blobs" table, so it matches
        blobs[i, ...] after BLOBS or SORT_BLOBS. numbers=0 draws outlines only.

        Args:
            thickness (px): line width of the outlines; 1 or more.
            numbers: true writes each blob's index next to its outline, false draws outlines only.
        """
        require_image("DRAW_BLOBS", image)
        if thickness < 1:
            raise CommandError("DRAW_BLOBS", f"thickness must be >= 1, got {thickness}")
        img, meta = unwrap(image)
        canvas = _color_canvas(img)
        for index, contour in enumerate(meta.get("contours", [])):
            colour = _color(canvas, *PALETTE[index % len(PALETTE)])
            cv2.drawContours(canvas, [contour], -1, colour, thickness)
            if numbers:
                x, y, _, _ = cv2.boundingRect(contour)
                above = y - LABEL_GAP_PX
                origin = (x, above if above >= LABEL_BASELINE_PX else y + LABEL_BASELINE_PX)
                canvas = _put_text(canvas, str(index), origin, LABEL_FONT, LABEL_SCALE,
                                   colour, LABEL_THICKNESS)
        return wrap(canvas, meta)
