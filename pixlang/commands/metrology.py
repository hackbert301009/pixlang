# pixlang/commands/metrology.py
"""
Measurement commands: calibration, edge location, profiles, shape fits and
template matching.

Coordinates are pixel-centre based: the pixel with index ``i`` is centred on
``i`` (index 0 is 0.0), so a step between pixels 9 and 10 sits at 9.5 and a
region ``x w`` covers the centres ``x .. x+w-1``. Intensities are reported on
a 0-255 scale whatever the image depth. None of these commands changes the
image; results go to variables (``ctx["vars"]``) and typed buffers
(``ctx["checkpoints"]``).
"""
from __future__ import annotations

import math
from typing import Any, Iterable, Optional

import cv2
import numpy as np

from pixlang.memory import make_slot_entry

from .blobs import foreground_mask
from .builtin import CATEGORIES, _command, _ensure_gray_raw
from .cancel import check_cancel
from .errors import CommandError
from .frames import FRAME_KEY, Frame
from .image import read_image, require_image, unreadable_reason, unwrap, value_max
from .limits import check_array, check_image_file

CATEGORIES.update({
    "CALIBRATE": "Metrology", "CALIBRATE_FROM": "Metrology", "CALIPER": "Metrology",
    "LINE_PROFILE": "Metrology", "FIT_RECT": "Metrology", "FIT_CIRCLE": "Metrology",
    "FIND_TEMPLATE": "Metrology",
})

GRAY_FULL_SCALE = 255.0
MISSING = math.nan               # not measured; every ordinary comparison with it is false, and CHECK/ASSERT reject it outright
MISSING_REASONS_KEY = "missing_reasons"
GAUSSIAN_RADIUS_SIGMAS = 3
MAX_SUBPIXEL_OFFSET = 0.5
COLLINEAR_RATIO = 0.01          # minor over major spread of an outline that counts as one line
SQUARE_TOLERANCE_PX = 0.5        # sides this close are a square: the long side is then arbitrary
PIXEL_HALF = 0.5
EDGE_POLARITIES = ("any", "dark_to_bright", "bright_to_dark")
SCAN_DIRECTIONS = ("h", "v")
BORDER_TOLERANCE_PX = 1e-9        # a region may touch the image border; this absorbs float noise from turning it
EDGE_SELECTIONS = ("strongest", "outer", "first", "last")


def _vars(cmd: str, ctx: Optional[dict]) -> dict:
    if ctx is None:
        raise RuntimeError(f"[{cmd}] Requires executor context.")
    return ctx.setdefault("vars", {})


def _mark_missing(ctx: dict, names: Iterable[str], reason: str) -> None:
    """Remember why *names* are NaN, so a failing CHECK can say so."""
    reasons = ctx.setdefault(MISSING_REASONS_KEY, {})
    for name in names:
        reasons[name] = reason


def _store_buffer(ctx: dict, name: str, arr: Optional[np.ndarray]) -> None:
    """Replace slot *name* (or remove it for ``None``); bumping the generation flags stale pointers."""
    slots = ctx.setdefault("checkpoints", {})
    gens = ctx.setdefault("buffer_gen", {})
    gens[name] = gens.get(name, 0) + 1
    if arr is None:
        slots.pop(name, None)
    else:
        slots[name] = make_slot_entry(arr)


def _gray255(img: np.ndarray) -> np.ndarray:
    gray = _ensure_gray_raw(img)
    return gray.astype(np.float64) * (GRAY_FULL_SCALE / value_max(gray))


def _choice(cmd: str, name: str, value: Any, choices: tuple) -> str:
    key = str(value).strip().lower()
    if key not in choices:
        raise CommandError(cmd, f"{name} must be one of {', '.join(choices)}, got {value!r}")
    return key


def _parabolic_peak(left: float, centre: float, right: float):
    """Offset (-0.5..0.5) and height of the parabola through three samples around a maximum."""
    denom = left - 2.0 * centre + right
    if denom == 0.0:
        return 0.0, centre
    offset = float(np.clip(0.5 * (left - right) / denom, -MAX_SUBPIXEL_OFFSET, MAX_SUBPIXEL_OFFSET))
    return offset, centre - 0.25 * (left - right) * offset


def _smooth(profile: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return profile
    radius = max(1, math.ceil(GAUSSIAN_RADIUS_SIGMAS * sigma))
    x = np.arange(-radius, radius + 1)
    kernel = np.exp(-0.5 * (x / sigma) ** 2)
    kernel /= kernel.sum()
    return np.convolve(np.pad(profile, radius, mode="edge"), kernel, mode="valid")


def find_edges(profile: np.ndarray, sigma: float, threshold: float, polarity: str) -> np.ndarray:
    """Edges of a 1-D profile as rows ``(position, strength, polarity)`` sorted by position."""
    smooth = _smooth(profile, sigma)
    grad = (smooth[2:] - smooth[:-2]) / 2.0     # grad[k] belongs to sample k+1
    signs = {"dark_to_bright": (1,), "bright_to_dark": (-1,), "any": (1, -1)}[polarity]
    rows = []
    for sign in signs:
        g = sign * grad
        left = np.concatenate(([-np.inf], g[:-1]))
        right = np.concatenate((g[1:], [-np.inf]))
        for k in np.nonzero((g >= threshold) & (g > left) & (g >= right))[0]:
            if 0 < k < len(g) - 1:
                offset, strength = _parabolic_peak(g[k - 1], g[k], g[k + 1])
            else:
                offset, strength = 0.0, g[k]
            rows.append((k + 1 + offset, strength, sign))
    rows.sort()
    return np.array(rows, dtype=np.float64).reshape(-1, 3)


def select_edges(edges: np.ndarray, how: str) -> np.ndarray:
    """The (up to) two edges that `how` names, in scan order."""
    if how == "strongest":
        chosen = edges[np.argsort(-edges[:, 1], kind="stable")[:2]]
        return chosen[np.argsort(chosen[:, 0])]
    if how == "first":
        return edges[:2]
    if how == "last":
        return edges[-2:]
    return edges if len(edges) < 2 else edges[[0, -1]]


def _bilinear(gray: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Intensities at pixel-centre coordinates (xs, ys), all inside the image."""
    ih, iw = gray.shape
    x0 = np.clip(np.floor(xs).astype(np.intp), 0, iw - 1)
    y0 = np.clip(np.floor(ys).astype(np.intp), 0, ih - 1)
    x1, y1 = np.minimum(x0 + 1, iw - 1), np.minimum(y0 + 1, ih - 1)
    fx, fy = xs - x0, ys - y0
    top = gray[y0, x0] * (1.0 - fx) + gray[y0, x1] * fx
    bottom = gray[y1, x0] * (1.0 - fx) + gray[y1, x1] * fx
    return top * (1.0 - fy) + bottom * fy


def _turned_profile(img: np.ndarray, frame: Frame, x: int, y: int, w: int, h: int, direction: str):
    """Profile of a region given in a rotated frame's coordinates, and how it sits in the image.

    Returns ``(corner, along, across, profile)``: the image position of the
    region's corner, the image directions of the scan axis and of the axis it is
    averaged over (unit vectors), and the mean across the region at each pixel
    step along the scan axis. The samples are bilinear, which keeps an edge
    where it is because the kernel is symmetric.
    """
    ih, iw = img.shape[:2]
    corner = frame.to_image(x, y)
    x_axis, y_axis = frame.axes()
    along, across = (x_axis, y_axis) if direction == "h" else (y_axis, x_axis)
    steps, spread = (w, h) if direction == "h" else (h, w)
    reach = [(corner[0] + a * (steps - 1) * along[0] + b * (spread - 1) * across[0],
              corner[1] + a * (steps - 1) * along[1] + b * (spread - 1) * across[1])
             for a in (0, 1) for b in (0, 1)]
    xs_all, ys_all = zip(*reach)
    if (min(xs_all) < -BORDER_TOLERANCE_PX or min(ys_all) < -BORDER_TOLERANCE_PX
            or max(xs_all) > iw - 1 + BORDER_TOLERANCE_PX or max(ys_all) > ih - 1 + BORDER_TOLERANCE_PX):
        raise CommandError("CALIPER", f"region x={x} y={y} w={w} h={h} of the FRAME at "
                                      f"({frame.x:g}, {frame.y:g}), angle {frame.angle:g}, is not "
                                      f"inside the {iw}x{ih} image")
    if steps < 3:
        raise CommandError("CALIPER", f"the region is only {steps} px long along the scan direction (need 3)")
    i, j = np.arange(steps)[None, :], np.arange(spread)[:, None]
    xs = corner[0] + i * along[0] + j * across[0]
    ys = corner[1] + i * along[1] + j * across[1]
    profile = _bilinear(_gray255(img), xs, ys).mean(axis=0)
    return corner, along, across, profile


def _largest_blob(cmd: str, image: Any):
    """Contour and pixel-edge corner hull of the largest connected foreground (nonzero) blob."""
    require_image(cmd, image)
    img, _ = unwrap(image)
    mask = foreground_mask(cmd, img)
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count < 2:
        raise CommandError(cmd, "No foreground (nonzero) pixels in the image. Apply THRESHOLD "
                                "or THRESHOLD_OTSU first.")
    biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    contours, _ = cv2.findContours((labels == biggest).astype(np.uint8),
                                   cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return max(contours, key=len)


def _angle_of(vector: np.ndarray) -> float:
    """Direction of *vector* in degrees (x right, y down), folded into (-90, 90]."""
    angle = math.degrees(math.atan2(vector[1], vector[0]))
    if angle <= -90.0:
        angle += 180.0
    elif angle > 90.0:
        angle -= 180.0
    return angle


def register(r):
    """Register the metrology commands."""
    scale_names = ("mm_per_px", "px_per_mm")

    @_command(r, "CALIBRATE", defines=scale_names)
    def cmd_calibrate(image, mm_per_px: float, _ctx: dict = None):
        """CALIBRATE <mm_per_px> — set the scale: $mm_per_px and $px_per_mm.

        Commands that measure lengths or areas (CALIPER, blob analysis) add
        calibrated results (..._mm, ..._mm2) while $mm_per_px is defined.

        Args:
            mm_per_px (mm/px): size of one pixel; above 0.
        """
        if not (math.isfinite(mm_per_px) and mm_per_px > 0):
            raise CommandError("CALIBRATE", f"mm_per_px must be > 0, got {mm_per_px!r}")
        v = _vars("CALIBRATE", _ctx)
        v["mm_per_px"] = float(mm_per_px)
        v["px_per_mm"] = 1.0 / mm_per_px
        return image

    @_command(r, "CALIBRATE_FROM", defines=scale_names, points=(("x1", "y1"), ("x2", "y2")),
              rotation="points")
    def cmd_calibrate_from(image, x1: float, y1: float, x2: float, y2: float,
                           known_mm: float, _ctx: dict = None):
        """CALIBRATE_FROM <x1> <y1> <x2> <y2> <known_mm> — set the scale from two points a known distance apart.

        Sets $mm_per_px and $px_per_mm like CALIBRATE.

        Args:
            x1 (px): first point, x.
            y1 (px): first point, y.
            x2 (px): second point, x.
            y2 (px): second point, y.
            known_mm (mm): real distance between the two points; above 0.
        """
        length = math.hypot(x2 - x1, y2 - y1)
        if length == 0:
            raise CommandError("CALIBRATE_FROM", "the two points are identical")
        if not (math.isfinite(known_mm) and known_mm > 0):
            raise CommandError("CALIBRATE_FROM", f"known_mm must be > 0, got {known_mm!r}")
        return cmd_calibrate(image, known_mm / length, _ctx=_ctx)

    @_command(r, "CALIPER", choices={"direction": SCAN_DIRECTIONS, "polarity": EDGE_POLARITIES,
                                     "edges": EDGE_SELECTIONS},
              buffers=("cal_edges",), points=(("x", "y"),), rotation="frame",
              defines=("cal_n", "cal_pos1", "cal_pos2", "cal_dist", "cal_dist_mm",
                       "cal_score1", "cal_score2", "cal_x1", "cal_y1", "cal_x2", "cal_y2"))
    def cmd_caliper(image, x: int, y: int, w: int, h: int, direction: str = "h",
                    polarity: str = "any", threshold: float = 20.0, sigma: float = 1.0,
                    min_edges: int = 1, edges: str = "strongest", _ctx: dict = None):
        """CALIPER <x> <y> <w> <h> [direction=h] [polarity=any] [threshold=20] [sigma=1.0] [min_edges=1] [edges=strongest] — sub-pixel edge positions in a rectangle.

        The rectangle is averaged across the scan direction (h: left to right,
        v: top to bottom), smoothed with a Gaussian of `sigma` pixels and
        searched for gradient peaks of at least `threshold` gray levels per
        pixel (0-255 scale; peak height scales with 1/sigma). polarity is
        any, dark_to_bright or bright_to_dark along the scan direction.

        `edges` picks the two edges that become $cal_pos1 / $cal_pos2:
        strongest (the two with the highest gradient), outer (the first and
        the last edge, so a part is measured between its outermost edges
        whatever structure lies between them), first or last (the two
        nearest to either end of the scan line).

        Inside a FRAME with an angle the rectangle and the scan axes turn with
        the frame: h scans along the frame's x axis, v along its y axis.

        Writes $cal_n, $cal_pos1 / $cal_pos2 (the selected edges in scan
        order, image pixels along the scan axis), $cal_x1 / $cal_y1 and
        $cal_x2 / $cal_y2 (the image position of each of them, in the middle
        of the region), $cal_dist, $cal_dist_mm (only while $mm_per_px
        is set), $cal_score1 / $cal_score2 and the buffer cal_edges (rows of
        position, strength, polarity +1 for dark_to_bright). A value that
        could not be measured (a missing edge, the distance of fewer than two
        edges) is NaN, so `CHECK $cal_dist < 6.1` fails instead of passing;
        cal_edges is removed when nothing is found.
        Fewer than `min_edges` edges is an error; use min_edges 0 to branch
        on $cal_n instead. A rectangle not inside the image is an error.

        Args:
            x (px): left edge of the search rectangle.
            y (px): top edge of the search rectangle.
            w (px): width of the search rectangle.
            h (px): height of the search rectangle.
            direction: h scans left to right, v top to bottom; the rectangle is averaged across it.
            polarity: which edges count along the scan: dark to bright, bright to dark, or any.
            threshold (gray/px): smallest gradient that counts as an edge, on the 0-255 scale whatever the image depth.
            sigma (px): width of the Gaussian smoothing before edges are searched; larger suppresses noise but blurs close edges.
            min_edges: fewer edges than this is an error; 0 never fails, test $cal_n instead.
            edges: which two edges become cal_pos1 and cal_pos2.
        """
        require_image("CALIPER", image)
        v = _vars("CALIPER", _ctx)
        img, _ = unwrap(image)
        direction = _choice("CALIPER", "direction", direction, SCAN_DIRECTIONS)
        polarity = _choice("CALIPER", "polarity", polarity, EDGE_POLARITIES)
        selection = _choice("CALIPER", "edges", edges, EDGE_SELECTIONS)
        if threshold <= 0 or sigma < 0:
            raise CommandError("CALIPER", "threshold must be > 0 and sigma >= 0")
        ih, iw = img.shape[:2]
        if w <= 0 or h <= 0:
            raise CommandError("CALIPER", f"width and height must be > 0, got {w}x{h}")
        frame = _ctx.get(FRAME_KEY) if _ctx else None
        if frame is not None and frame.rotated:
            corner, along, across, profile = _turned_profile(img, frame, x, y, w, h, direction)
        else:
            if x < 0 or y < 0 or x + w > iw or y + h > ih:
                raise CommandError("CALIPER", f"region x={x} y={y} w={w} h={h} is not inside the "
                                              f"{iw}x{ih} image")
            region = _gray255(img[y:y + h, x:x + w])
            corner = (float(x), float(y))
            along, across = ((1.0, 0.0), (0.0, 1.0)) if direction == "h" else ((0.0, 1.0), (1.0, 0.0))
            profile = region.mean(axis=0) if direction == "h" else region.mean(axis=1)
            if len(profile) < 3:
                raise CommandError("CALIPER", f"the region is only {len(profile)} px long along the scan direction (need 3)")
        origin = corner[0] * along[0] + corner[1] * along[1]
        middle = ((h if direction == "h" else w) - 1) / 2.0
        found = find_edges(profile, sigma, threshold, polarity)
        found[:, 0] += origin
        if len(found) < min_edges:
            raise CommandError("CALIPER", f"found {len(found)} edge(s), expected at least {min_edges} "
                                          f"(threshold {threshold:g}, polarity {polarity}); lower the threshold "
                                          f"or check the fixture position")

        chosen = select_edges(found, selection)
        pos = [float(e[0]) for e in chosen] + [MISSING] * (2 - len(chosen))
        score = [float(e[1]) for e in chosen] + [MISSING] * (2 - len(chosen))
        both = len(chosen) == 2
        dist = pos[1] - pos[0] if both else MISSING
        points = [(corner[0] + (p - origin) * along[0] + middle * across[0],
                   corner[1] + (p - origin) * along[1] + middle * across[1]) if not math.isnan(p)
                  else (MISSING, MISSING) for p in pos]
        v.update(cal_n=len(found), cal_pos1=pos[0], cal_pos2=pos[1], cal_dist=dist,
                 cal_score1=score[0], cal_score2=score[1],
                 cal_x1=points[0][0], cal_y1=points[0][1], cal_x2=points[1][0], cal_y2=points[1][1])
        scale = v.get("mm_per_px")
        if isinstance(scale, (int, float)) and not isinstance(scale, bool) and scale > 0:
            v["cal_dist_mm"] = dist * scale if both else MISSING
        else:
            v.pop("cal_dist_mm", None)
        if not both:
            reason = "no edge was found" if not len(chosen) else "only one edge was found"
            _mark_missing(_ctx, ("cal_pos2", "cal_dist", "cal_dist_mm", "cal_score2", "cal_x2", "cal_y2")
                          + (("cal_pos1", "cal_score1", "cal_x1", "cal_y1") if not len(chosen) else ()),
                          reason)
        _store_buffer(_ctx, "cal_edges", found if len(found) else None)
        return image

    @_command(r, "LINE_PROFILE", buffers=("profile",), points=(("x1", "y1"), ("x2", "y2")),
              rotation="points",
              defines=("profile_len", "profile_min", "profile_max", "profile_mean"))
    def cmd_line_profile(image, x1: float, y1: float, x2: float, y2: float, width: int = 1,
                         _ctx: dict = None):
        """LINE_PROFILE <x1> <y1> <x2> <y2> [width=1] — intensity along a line (bilinear, averaged over width px).

        Colour images are converted to gray; values are on a 0-255 scale.
        Writes the 1 x N buffer `profile` (N = ceil(length) + 1 samples about
        one pixel apart, read as profile[0, i]) and $profile_len,
        $profile_min, $profile_max, $profile_mean. The line, including its
        width, must lie inside the image.

        Args:
            x1 (px): start of the line, x.
            y1 (px): start of the line, y.
            x2 (px): end of the line, x.
            y2 (px): end of the line, y.
            width (px): number of pixels averaged across the line; 1 or more.
        """
        require_image("LINE_PROFILE", image)
        v = _vars("LINE_PROFILE", _ctx)
        img, _ = unwrap(image)
        length = math.hypot(x2 - x1, y2 - y1)
        if length == 0:
            raise CommandError("LINE_PROFILE", "the line has zero length")
        if width < 1:
            raise CommandError("LINE_PROFILE", f"width must be >= 1, got {width}")
        count = math.ceil(length) + 1
        check_array("LINE_PROFILE", width, count, 1, np.dtype(np.float32).itemsize)
        t = np.linspace(0.0, 1.0, count)
        across = np.arange(width) - (width - 1) / 2.0
        ux, uy = (x2 - x1) / length, (y2 - y1) / length
        xs = x1 + np.outer(across * -uy, np.ones(count)) + np.outer(np.ones(width), t * (x2 - x1))
        ys = y1 + np.outer(across * ux, np.ones(count)) + np.outer(np.ones(width), t * (y2 - y1))
        ih, iw = img.shape[:2]
        if xs.min() < 0 or ys.min() < 0 or xs.max() > iw - 1 or ys.max() > ih - 1:
            raise CommandError("LINE_PROFILE", f"the line ({x1:g},{y1:g})-({x2:g},{y2:g}) with width "
                                               f"{width} leaves the {iw}x{ih} image")
        samples = cv2.remap(_gray255(img).astype(np.float32), xs.astype(np.float32),
                            ys.astype(np.float32), cv2.INTER_LINEAR)
        profile = samples.mean(axis=0).astype(np.float32)
        _store_buffer(_ctx, "profile", profile.reshape(1, -1))
        v.update(profile_len=int(count), profile_min=float(profile.min()),
                 profile_max=float(profile.max()), profile_mean=float(profile.mean()))
        return image

    @_command(r, "FIT_RECT",
              defines=("rect_cx", "rect_cy", "rect_w", "rect_h", "rect_angle"))
    def cmd_fit_rect(image, _ctx: dict = None):
        """FIT_RECT — minimum-area rectangle around the largest foreground blob.

        The image must be a binary mask (THRESHOLD or THRESHOLD_OTSU first);
        foreground is its nonzero pixels. The
        rectangle includes the full extent of the boundary pixels. Writes
        $rect_cx, $rect_cy (centre), $rect_w >= $rect_h and $rect_angle: the
        direction of the long side in degrees in (-90, 90], measured from the
        x axis towards the y axis (clockwise on screen). `ROTATE $rect_angle
        expand` therefore levels the part. For a square (sides within
        0.5 px) the angle is folded into (-45, 45].

        The rectangle encloses the staircase of a tilted edge, so a tilted bar
        reads wider and longer than it is (about 1.5 px for a 40 px bar at 25
        degrees). Use it for position and angle; for sizes put CALIPER in a
        FRAME turned by $rect_angle.
        """
        v = _vars("FIT_RECT", _ctx)
        contour = _largest_blob("FIT_RECT", image)
        hull = cv2.convexHull(contour).reshape(-1, 2).astype(np.float32)
        corners = np.concatenate([hull + np.float32((dx, dy)) * PIXEL_HALF
                                  for dx in (-1, 1) for dy in (-1, 1)])
        rect = cv2.minAreaRect(corners)
        (cx, cy) = rect[0]
        box = cv2.boxPoints(rect)
        edge_a, edge_b = box[1] - box[0], box[2] - box[1]
        long_edge, short_edge = (edge_a, edge_b) if np.hypot(*edge_a) >= np.hypot(*edge_b) else (edge_b, edge_a)
        rect_w, rect_h = float(np.hypot(*long_edge)), float(np.hypot(*short_edge))
        angle = _angle_of(long_edge)
        if rect_w - rect_h < SQUARE_TOLERANCE_PX:
            angle = 45.0 - (45.0 - angle) % 90.0
        v.update(rect_cx=float(cx), rect_cy=float(cy), rect_w=rect_w, rect_h=rect_h,
                 rect_angle=float(angle))
        return image

    @_command(r, "FIT_CIRCLE",
              defines=("circle_cx", "circle_cy", "circle_r", "circle_err"))
    def cmd_fit_circle(image, _ctx: dict = None):
        """FIT_CIRCLE — least-squares circle through the outline of the largest foreground blob.

        The image must be a binary mask (THRESHOLD or THRESHOLD_OTSU first).

        Writes $circle_cx, $circle_cy, $circle_r and $circle_err (RMS distance
        of the outline from the circle, px). The outline is shifted half a
        pixel outwards so that the radius is that of the pixel edge.
        """
        v = _vars("FIT_CIRCLE", _ctx)
        pts = _largest_blob("FIT_CIRCLE", image).reshape(-1, 2).astype(np.float64)
        if len(pts) < 3:
            raise CommandError("FIT_CIRCLE", "the blob has fewer than 3 outline points")
        # points on one line fit a circle of enormous radius with a large error, not a circle
        spread = np.linalg.svd(pts - pts.mean(axis=0), compute_uv=False)
        if spread[1] < COLLINEAR_RATIO * spread[0]:
            raise CommandError("FIT_CIRCLE", "the outline is not circular enough to fit "
                                             "(its points lie on a line)")
        # Algebraic fit x^2 + y^2 + a*x + b*y + c = 0, solved linearly.
        design = np.column_stack((pts, np.ones(len(pts))))
        target = -(pts ** 2).sum(axis=1)
        (a, b, c), *_ = np.linalg.lstsq(design, target, rcond=None)
        cx, cy = -a / 2.0, -b / 2.0
        radius_sq = cx * cx + cy * cy - c
        if radius_sq <= 0:
            raise CommandError("FIT_CIRCLE", "the outline is not circular enough to fit")
        radius = math.sqrt(radius_sq)
        residual = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) - radius
        v.update(circle_cx=float(cx), circle_cy=float(cy), circle_r=float(radius) + PIXEL_HALF,
                 circle_err=float(math.sqrt(np.mean(residual ** 2))))
        return image

    @_command(r, "FIND_TEMPLATE", paths={"path": "read"}, points=(("search_x", "search_y"),),
              defines=("tpl_found", "tpl_score", "tpl_x", "tpl_y", "tpl_cx", "tpl_cy"))
    def cmd_find_template(image, path: str, min_score: float = 0.8, search_x: int = None,
                          search_y: int = None, search_w: int = None, search_h: int = None,
                          _ctx: dict = None):
        """FIND_TEMPLATE <path> [min_score=0.8] [search_x search_y search_w search_h] — locate a template image (translation only).

        Normalised cross-correlation on gray, optionally inside a search
        rectangle, refined to sub-pixel with a parabola through the peak.
        Writes $tpl_found (1 when the best score >= min_score), $tpl_score,
        $tpl_x / $tpl_y (centre of the template's top-left pixel) and
        $tpl_cx / $tpl_cy (centre of the template). Not found is no error:
        $tpl_x, $tpl_y, $tpl_cx and $tpl_cy are then NaN (so a FRAME or a
        CHECK using them fails) and $tpl_score is still the best score.

        Args:
            path: template image file to look for.
            min_score: lowest correlation, -1 to 1, that counts as found; $tpl_found is 1 at or above it.
            search_x (px): left edge of the search rectangle; give all four search values or none.
            search_y (px): top edge of the search rectangle.
            search_w (px): width of the search rectangle.
            search_h (px): height of the search rectangle.
        """
        require_image("FIND_TEMPLATE", image)
        v = _vars("FIND_TEMPLATE", _ctx)
        img, _ = unwrap(image)
        rect = (search_x, search_y, search_w, search_h)
        if any(p is not None for p in rect) and any(p is None for p in rect):
            raise CommandError("FIND_TEMPLATE", "give all four of search_x search_y search_w search_h or none")
        if not -1.0 <= min_score <= 1.0:
            raise CommandError("FIND_TEMPLATE", f"min_score must be between -1 and 1, got {min_score:g}")
        check_image_file("FIND_TEMPLATE", str(path))
        tpl_img = read_image(path)
        if tpl_img is None:
            raise FileNotFoundError(f"[FIND_TEMPLATE] Could not read template image: "
                                    f"{path!r} ({unreadable_reason(path)})")
        template = _gray255(tpl_img).astype(np.float32)
        if template.std() == 0:
            raise CommandError("FIND_TEMPLATE", f"template {path!r} is flat; correlation needs contrast")
        ih, iw = img.shape[:2]
        sx, sy, sw, sh = rect if search_x is not None else (0, 0, iw, ih)
        if sw <= 0 or sh <= 0 or sx < 0 or sy < 0 or sx + sw > iw or sy + sh > ih:
            raise CommandError("FIND_TEMPLATE", f"search region x={sx} y={sy} w={sw} h={sh} is not "
                                                f"inside the {iw}x{ih} image")
        th, tw = template.shape
        if th > sh or tw > sw:
            raise CommandError("FIND_TEMPLATE", f"template ({tw}x{th}) is larger than the search "
                                                f"region ({sw}x{sh})")
        check_array("FIND_TEMPLATE", sh - th + 1, sw - tw + 1, 1, np.dtype(np.float32).itemsize)
        scene = _gray255(img[sy:sy + sh, sx:sx + sw]).astype(np.float32)
        check_cancel(_ctx)      # matchTemplate itself cannot be interrupted
        scores = np.nan_to_num(cv2.matchTemplate(scene, template, cv2.TM_CCOEFF_NORMED),
                               nan=-1.0, posinf=-1.0, neginf=-1.0)
        py, px = np.unravel_index(int(np.argmax(scores)), scores.shape)
        best = float(scores[py, px])
        dx = dy = 0.0
        if 0 < px < scores.shape[1] - 1:
            dx, _ = _parabolic_peak(scores[py, px - 1], best, scores[py, px + 1])
        if 0 < py < scores.shape[0] - 1:
            dy, _ = _parabolic_peak(scores[py - 1, px], best, scores[py + 1, px])
        found = best >= min_score
        left, top = sx + px + dx, sy + py + dy
        if not found:
            _mark_missing(_ctx, ("tpl_x", "tpl_y", "tpl_cx", "tpl_cy"),
                          f"the template was not found (best score {best:.2f}, wanted {min_score:g})")
        v.update(tpl_found=int(found), tpl_score=min(best, 1.0),
                 tpl_x=left if found else MISSING, tpl_y=top if found else MISSING,
                 tpl_cx=left + (tw - 1) / 2.0 if found else MISSING,
                 tpl_cy=top + (th - 1) / 2.0 if found else MISSING)
        return image
