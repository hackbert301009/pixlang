# pixlang/commands/builtin.py
"""
Built-in PixLang commands backed by OpenCV + NumPy.

Each function signature:
    fn(image: np.ndarray | dict | None, *args[, _ctx]) -> np.ndarray | dict

Conventions shared by all built-ins:

* **Metadata** — an image may travel as a "wrapped" dict ``{"_image": arr, ...meta}``
  (e.g. ``contours`` from FIND_CONTOURS). Every built-in that returns a bare
  array is decorated so the input's metadata is re-attached automatically;
  only loaders (LOAD, LOAD_GLOB, LOAD_RAW) start with fresh metadata.
* **Depth** — uint8, uint16 and float images are accepted. Floats are
  treated as [0, 1] when their max is <= 1, otherwise as [0, 255]. Commands
  that OpenCV only implements for 8-bit data convert to uint8 internally
  and say so in their docstring. Unsupported combinations raise a
  ``ValueError`` naming the dtype.
* **Alpha** — BGRA images keep their alpha channel: colour operations
  (INVERT, NORMALIZE, OVERLAY, BLEND, GAMMA, ...) only touch B, G, R and
  drawing commands draw with alpha = opaque.
* **Kernel sizes** — BLUR / MEDIAN_BLUR / ADAPTIVE_THRESHOLD need odd
  kernels. Even sizes are rounded *up* to the next odd number (4 -> 5);
  sizes below the minimum raise an error, and sizes above ``kernel_limit``
  (``pixlang.commands.limits``) too, since a huge kernel cannot be interrupted.
"""
from __future__ import annotations

import functools
import math
from typing import Any, Optional, Tuple

import cv2
import numpy as np

from .cancel import check_cancel
from .errors import CommandError
from .image import (
    cast,
    dtype_max,
    float_max,
    from_float01,
    merge_alpha,
    read_image,
    require_image,
    split_alpha,
    to_float01,
    to_u8,
    unreadable_reason,
    unwrap,
    value_max,
    wrap,
    write_image,
)
from .limits import check_array, check_image_file, check_iterations, check_kernel, check_live
from .registry import CHANGES_GEOMETRY, PRESERVES_GEOMETRY, CommandRegistry, _carry_meta

# Plugins in the wild do ``from pixlang.commands.builtin import _unwrap, _wrap``
# (the README used to say so); keep the old names importable. New code uses
# pixlang.commands.image.
_wrap = wrap
_unwrap = unwrap

# Command name → category, used by `pixlang commands` and the editor.
CATEGORIES = {
    "LOAD": "I/O", "SAVE": "I/O", "HISTOGRAM_SAVE": "I/O",
    "RESIZE": "Geometry", "RESIZE_PERCENT": "Geometry", "CROP": "Geometry",
    "ROTATE": "Geometry", "FLIP": "Geometry", "AUTO_CROP": "Geometry",
    "GRAYSCALE": "Color", "INVERT": "Color", "NORMALIZE": "Color",
    "HEATMAP": "Color", "EQUALIZE_HIST": "Color",
    "THRESHOLD": "Threshold", "THRESHOLD_OTSU": "Threshold",
    "ADAPTIVE_THRESHOLD": "Threshold",
    "BLUR": "Filter", "MEDIAN_BLUR": "Filter", "SHARPEN": "Filter", "CANNY": "Filter",
    "DILATE": "Morphology", "ERODE": "Morphology",
    "FIND_CONTOURS": "Analysis", "PRINT_INFO": "Analysis", "PIPELINE_STATS": "Analysis",
    "COMPARE": "Analysis",
    "DRAW_BOUNDING_BOXES": "Annotation", "DRAW_CONTOURS": "Annotation",
    "DRAW_TEXT": "Annotation",
    "CHECKPOINT": "Composition", "OVERLAY": "Composition", "BLEND": "Composition",
}

# Commands whose output pixels do not sit where the input pixels did. Anything
# not listed keeps geometry; tests/test_command_geometry.py pins every command.
GEOMETRY_CHANGING = {
    "LOAD", "RESIZE", "RESIZE_PERCENT", "CROP", "ROTATE", "FLIP", "AUTO_CROP",
    "LOAD_RAW", "PAD", "ROTATE90", "WARP_PERSPECTIVE", "CROP_DETECTION",
}


MAX_TEXT_POSITION = 2 ** 31 - 1      # OpenCV takes the text origin as a C int


def _command(r: CommandRegistry, name: str, *, fresh: bool = False,
             paths: Optional[dict] = None, defines: tuple = (), buffers: tuple = (),
             points: Optional[tuple] = None, choices: Optional[dict] = None,
             rotation: Optional[str] = None, extensions: Optional[tuple] = None):
    """Register a built-in, preserving input metadata on bare-array results.

    ``fresh=True`` marks loaders whose result must not inherit metadata.
    """
    def deco(fn):
        if fresh:
            fn.fresh_image = True
            target = fn
        else:
            @functools.wraps(fn)
            def target(image, *args, **kwargs):
                return _carry_meta(fn, image, fn(image, *args, **kwargs))
        geometry = CHANGES_GEOMETRY if name in GEOMETRY_CHANGING else PRESERVES_GEOMETRY
        r.register(name, category=CATEGORIES.get(name, ""), paths=paths,
                   geometry=geometry, defines=defines, buffers=buffers,
                   points=points, choices=choices, rotation=rotation,
                   extensions=extensions)(target)
        return target
    return deco


def _register_io(r: CommandRegistry):
    @_command(r, "LOAD", fresh=True, paths={"path": "read"})
    def cmd_load(image, path: str):
        """LOAD "path/to/image.png"  — loads image from disk (any depth, keeps alpha).

        The EXIF orientation tag is ignored: a photo stored sideways is loaded
        sideways. Use ROTATE or FLIP to turn it.

        Args:
            path: image file to read (any depth, alpha is kept).
        """
        check_image_file("LOAD", str(path))
        img = read_image(path)
        if img is None:
            raise FileNotFoundError(
                f"[LOAD] Could not read image: {path!r} ({unreadable_reason(path)})")
        check_array("LOAD", *img.shape[:2], _channels(img), img.itemsize)
        return img

    @_command(r, "SAVE", paths={"path": "write"})
    def cmd_save(image, path: str):
        """SAVE "output.png"  — writes current image to disk (creates parent dirs).

        Depth is adapted to the format: float images are written as float
        only to .tif/.tiff/.exr/.hdr/.pfm, otherwise scaled to 8-bit;
        16-bit is kept for PNG/TIFF/PNM/JP2 and reduced to 8-bit for JPEG etc.

        Args:
            path: output file; the extension picks the format, missing folders are created.
        """
        require_image("SAVE", image)
        img, _ = unwrap(image)
        write_image("SAVE", str(path), img)
        return image  # pass through unchanged


def _register_geometry(r: CommandRegistry):
    @_command(r, "RESIZE")
    def cmd_resize(image, width: int, height: int):
        """RESIZE 640 480  — resize to width × height pixels (both > 0).

        Args:
            width (px): new width; must be above 0.
            height (px): new height; must be above 0.
        """
        require_image("RESIZE", image)
        img, _ = unwrap(image)
        if width <= 0 or height <= 0:
            raise CommandError("RESIZE", f"width and height must be > 0, got {width}x{height}")
        check_array("RESIZE", height, width, _channels(img), img.itemsize)
        return _cv("RESIZE", img, cv2.resize, img, (width, height),
                   interpolation=cv2.INTER_AREA)

    @_command(r, "CROP", points=(("x", "y"),))
    def cmd_crop(image, x: int, y: int, w: int, h: int):
        """CROP x y width height  — crops the part of a rectangle that lies inside the image.

        The result is the overlap of the rectangle with the image, so it is
        smaller than width x height when the rectangle starts left of or above
        the image (negative x/y) or runs past its right or bottom edge: CROP -5
        -5 20 20 on a 60x60 image gives 15x15. width/height must be > 0. A
        rectangle that does not overlap the image raises.

        Args:
            x (px): left edge of the rectangle; the part left of the image is cut off.
            y (px): top edge of the rectangle; the part above the image is cut off.
            w (px): width of the rectangle; must be above 0, the part right of the image is cut off.
            h (px): height of the rectangle; must be above 0, the part below the image is cut off.
        """
        require_image("CROP", image)
        img, _ = unwrap(image)
        if w <= 0 or h <= 0:
            raise CommandError("CROP", f"width and height must be > 0, got {w}x{h}")
        ih, iw = img.shape[:2]
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(iw, x + w), min(ih, y + h)
        if x2 <= x1 or y2 <= y1:
            raise CommandError(
                "CROP", f"Region x={x} y={y} w={w} h={h} does not overlap the "
                        f"{iw}x{ih} image."
            )
        return img[y1:y2, x1:x2].copy()

    @_command(r, "ROTATE", choices={"mode": ("crop", "expand")})
    def cmd_rotate(image, angle: float, mode: str = "crop"):
        """ROTATE angle [expand]  — rotate counter-clockwise by angle degrees.

        Multiples of 90° use a lossless transpose (width/height swap for
        90/270, also in the default mode). Other angles rotate about the exact
        image centre; by default the canvas size is kept (corners are cut
        off), with ``expand`` the canvas grows to fit the whole rotated image.

        Args:
            angle (deg): counter-clockwise rotation about the image centre.
            mode: crop keeps the canvas size and cuts off the corners, expand grows the canvas to fit.

        Examples:
            ROTATE 90
            ROTATE 30 expand
        """
        require_image("ROTATE", image)
        img, _ = unwrap(image)
        mode = str(mode).lower()
        if mode not in ("crop", "expand"):
            raise CommandError("ROTATE", f"mode must be 'crop' or 'expand', got {mode!r}")
        a = float(angle) % 360.0
        if a == 0:
            return img.copy()
        if a % 90 == 0:
            code = {90: cv2.ROTATE_90_COUNTERCLOCKWISE, 180: cv2.ROTATE_180,
                    270: cv2.ROTATE_90_CLOCKWISE}[int(a)]
            return cv2.rotate(img, code)
        h, w = img.shape[:2]
        center = ((w - 1) / 2.0, (h - 1) / 2.0)
        M = cv2.getRotationMatrix2D(center, float(angle), 1.0)
        out_w, out_h = w, h
        if mode == "expand":
            cos, sin = abs(M[0, 0]), abs(M[0, 1])
            out_w = int(math.ceil(h * sin + w * cos))
            out_h = int(math.ceil(h * cos + w * sin))
            M[0, 2] += (out_w - 1) / 2.0 - center[0]
            M[1, 2] += (out_h - 1) / 2.0 - center[1]
        check_array("ROTATE", out_h, out_w, _channels(img), img.itemsize)
        return _cv("ROTATE", img, cv2.warpAffine, img, M, (out_w, out_h))

    @_command(r, "FLIP")
    def cmd_flip(image, axis: int):
        """FLIP axis  — mirror the image: 0 top to bottom, 1 left to right, -1 both.

        Args:
            axis: 0 flips top to bottom, 1 left to right, -1 both.
        """
        require_image("FLIP", image)
        img, _ = unwrap(image)
        if axis not in (-1, 0, 1):
            raise CommandError(
                "FLIP", f"axis must be 0 (vertical), 1 (horizontal) or -1 (both), got {axis}"
            )
        return cv2.flip(img, axis)


def _register_color(r: CommandRegistry):
    @_command(r, "GRAYSCALE")
    def cmd_grayscale(image):
        """GRAYSCALE  — converts to single-channel grayscale."""
        require_image("GRAYSCALE", image)
        img, _ = unwrap(image)
        return _ensure_gray_raw(img)

    @_command(r, "INVERT")
    def cmd_invert(image):
        """INVERT  — invert colour values (max - x); alpha is left untouched.

        uint8 → 255-x, uint16 → 65535-x, float in [0,1] → 1-x,
        float in [0,255] → 255-x.
        """
        require_image("INVERT", image)
        img, _ = unwrap(image)
        color, alpha = split_alpha(img)
        if color.dtype == np.bool_:
            inv = ~color
        elif np.issubdtype(color.dtype, np.unsignedinteger):
            inv = np.iinfo(color.dtype).max - color
        elif np.issubdtype(color.dtype, np.floating):
            if color.size and color.min() < 0:
                raise CommandError("INVERT", "float images must be non-negative to invert")
            inv = (float_max(color) - color).astype(color.dtype)
        else:
            raise CommandError("INVERT", f"Unsupported dtype {color.dtype}; "
                                         f"use CONVERT_DEPTH u8 first.")
        return merge_alpha(inv, alpha)

    @_command(r, "NORMALIZE")
    def cmd_normalize(image):
        """NORMALIZE  — stretch values to the full range (uint8 0-255, uint16 0-65535, float 0-1)."""
        require_image("NORMALIZE", image)
        img, _ = unwrap(image)
        color, alpha = split_alpha(img)
        if color.dtype == np.uint8:
            out = cv2.normalize(color, None, 0, 255, cv2.NORM_MINMAX)
        else:
            if not (np.issubdtype(color.dtype, np.integer)
                    or np.issubdtype(color.dtype, np.floating)):
                raise CommandError("NORMALIZE", f"Unsupported dtype {color.dtype}")
            f = color.astype(np.float64)
            lo, hi = (float(f.min()), float(f.max())) if f.size else (0.0, 0.0)
            top = 1.0 if np.issubdtype(color.dtype, np.floating) else dtype_max(color.dtype)
            if hi > lo:
                f = (f - lo) * (top / (hi - lo))
            else:
                f = np.zeros_like(f)
            out = cast(f, color.dtype)
        return merge_alpha(out, alpha)


def _register_threshold(r: CommandRegistry):
    @_command(r, "THRESHOLD", choices={"mode": tuple(_THRESH_MODES)})
    def cmd_threshold(image, value: float, mode: str = "binary"):
        """THRESHOLD value [mode]  — threshold at value (mode: binary|inv|trunc|tozero|tozero_inv).

        The value is in the image's own units (0-255 for uint8, 0-65535 for
        uint16, 0-1 for normalised floats). Output keeps the input depth;
        "on" pixels get the depth's maximum.

        Note: CALIPER's threshold is always on the 0-255 scale, whatever the
        depth, so the two numbers differ on 16-bit and float images.

        Args:
            value: level in the image's own units; pixels above it count as "on".
            mode: what happens to pixels above and below the level; binary turns
                them on and the rest off, inv the opposite.

        Examples:
            THRESHOLD 120
            THRESHOLD 120 inv
        """
        require_image("THRESHOLD", image)
        gray = _ensure_gray(image)
        m = str(mode).lower()
        if m not in _THRESH_MODES:
            raise CommandError("THRESHOLD", f"Unknown mode '{mode}'. "
                                            f"Valid: {', '.join(sorted(set(_THRESH_MODES) - {'binary_inv'}))}")
        maxval = value_max(gray)
        if gray.dtype in (np.uint8, np.float32):
            _, result = cv2.threshold(gray, float(value), maxval, _THRESH_MODES[m])
            return result
        v = gray.astype(np.float64)
        t = float(value)
        if m == "binary":
            out = np.where(v > t, maxval, 0)
        elif m in ("inv", "binary_inv"):
            out = np.where(v > t, 0, maxval)
        elif m == "trunc":
            out = np.minimum(v, t)
        elif m == "tozero":
            out = np.where(v > t, v, 0)
        else:
            out = np.where(v > t, 0, v)
        return cast(out, gray.dtype)

    @_command(r, "THRESHOLD_OTSU")
    def cmd_threshold_otsu(image):
        """THRESHOLD_OTSU  — automatic Otsu binarisation (output uint8).

        An image with a single value has no level to split at; the mask is all 0
        (no pixel is above the level), so an empty scene does not read as one part.
        """
        require_image("THRESHOLD_OTSU", image)
        gray = to_u8(_ensure_gray(image))
        if gray.min() == gray.max():
            # OpenCV picks level 0 here, which turns every non-zero pixel on.
            return np.zeros_like(gray)
        _, result = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return result

    @_command(r, "ADAPTIVE_THRESHOLD")
    def cmd_adaptive_threshold(image, block_size: int = 11, C: int = 2):
        """ADAPTIVE_THRESHOLD 11 2  — local adaptive binarisation (block odd ≥ 3, output uint8).

        Args:
            block_size (px): side of the neighbourhood the local level is taken from; odd, 3 or more (even values round up).
            C: constant subtracted from the local weighted mean before comparing; a pixel is on when it is brighter than mean - C, so a larger C turns more pixels on.
        """
        require_image("ADAPTIVE_THRESHOLD", image)
        k = _odd_kernel("ADAPTIVE_THRESHOLD", block_size, minimum=3)
        check_kernel("ADAPTIVE_THRESHOLD", k, unwrap(image)[0], "block size")
        gray = to_u8(_ensure_gray(image))
        return cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, k, C
        )


def _register_filters(r: CommandRegistry):
    @_command(r, "BLUR")
    def cmd_blur(image, ksize: int = 5):
        """BLUR 5  — Gaussian blur with kernel size ksize×ksize (even sizes round up).

        Args:
            ksize (px): side of the square kernel; larger blurs more. Even values round up to odd.
        """
        require_image("BLUR", image)
        img, _ = unwrap(image)
        k = _odd_kernel("BLUR", ksize)
        check_kernel("BLUR", k, img)
        return _cv("BLUR", img, cv2.GaussianBlur, img, (k, k), 0)

    @_command(r, "MEDIAN_BLUR")
    def cmd_median_blur(image, ksize: int = 5):
        """MEDIAN_BLUR 5  — salt-and-pepper noise removal (even sizes round up).

        uint8 supports any size; uint16/float support only 3 and 5.

        Args:
            ksize (px): side of the square window; larger removes bigger specks. Even values round up to odd.
        """
        require_image("MEDIAN_BLUR", image)
        img, _ = unwrap(image)
        k = _odd_kernel("MEDIAN_BLUR", ksize)
        check_kernel("MEDIAN_BLUR", k, img)
        if img.dtype == np.float64:
            img = img.astype(np.float32)
        if img.dtype != np.uint8:
            if img.dtype not in (np.uint16, np.float32):
                raise CommandError("MEDIAN_BLUR", f"Unsupported dtype {img.dtype}; "
                                                  f"use CONVERT_DEPTH u8 first.")
            if k > 5:
                raise CommandError(
                    "MEDIAN_BLUR", f"ksize {k} needs a uint8 image (got {img.dtype}, "
                                   f"which supports only 3 or 5). Use CONVERT_DEPTH u8 first."
                )
        return _cv("MEDIAN_BLUR", img, cv2.medianBlur, img, k)

    @_command(r, "SHARPEN")
    def cmd_sharpen(image):
        """SHARPEN  — unsharp mask sharpening."""
        require_image("SHARPEN", image)
        img, _ = unwrap(image)
        kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
        return _cv("SHARPEN", img, cv2.filter2D, img, -1, kernel)

    @_command(r, "CANNY")
    def cmd_canny(image, low: int = 50, high: int = 150):
        """CANNY 50 150  — Canny edge detector (thresholds in 8-bit units, output uint8).

        Args:
            low: lower hysteresis threshold, in 8-bit units, not above high; weaker edges are kept only when they touch a strong one.
            high: upper hysteresis threshold, in 8-bit units; edges stronger than this always count.
        """
        require_image("CANNY", image)
        if low > high:
            raise CommandError("CANNY", f"low ({low}) must not be above high ({high}); "
                                        "OpenCV would swap them silently")
        gray = to_u8(_ensure_gray(image))
        return cv2.Canny(gray, low, high)

    @_command(r, "DILATE")
    def cmd_dilate(image, ksize: int = 3, iterations: int = 1):
        """DILATE 3 1  — morphological dilation (ksize ≥ 1, iterations ≥ 1).

        Args:
            ksize (px): side of the square structuring element; 1 or more.
            iterations: how often the dilation is applied; 1 or more.
        """
        require_image("DILATE", image)
        img, _ = unwrap(image)
        kernel = _morph_kernel("DILATE", ksize, iterations, img)
        return _cv("DILATE", img, cv2.dilate, img, kernel, iterations=iterations)

    @_command(r, "ERODE")
    def cmd_erode(image, ksize: int = 3, iterations: int = 1):
        """ERODE 3 1  — morphological erosion (ksize ≥ 1, iterations ≥ 1).

        Args:
            ksize (px): side of the square structuring element; 1 or more.
            iterations: how often the erosion is applied; 1 or more.
        """
        require_image("ERODE", image)
        img, _ = unwrap(image)
        kernel = _morph_kernel("ERODE", ksize, iterations, img)
        return _cv("ERODE", img, cv2.erode, img, kernel, iterations=iterations)

    @_command(r, "EQUALIZE_HIST")
    def cmd_equalize_hist(image):
        """EQUALIZE_HIST  — histogram equalisation for contrast enhancement (output uint8 gray)."""
        require_image("EQUALIZE_HIST", image)
        gray = to_u8(_ensure_gray(image))
        return cv2.equalizeHist(gray)


def _register_drawing(r: CommandRegistry):
    @_command(r, "FIND_CONTOURS")
    def cmd_find_contours(image):
        """FIND_CONTOURS  — detects contours; stores them in pipeline context."""
        require_image("FIND_CONTOURS", image)
        gray = to_u8(_ensure_gray(image))
        found = cv2.findContours(gray, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = found[-2]   # OpenCV 3 returned 3 values
        wrapper = wrap(image)
        wrapper["contours"] = contours
        return wrapper

    @_command(r, "DRAW_BOUNDING_BOXES")
    def cmd_draw_bounding_boxes(image):
        """DRAW_BOUNDING_BOXES  — draws green boxes around detected contours."""
        require_image("DRAW_BOUNDING_BOXES", image)
        img, meta = unwrap(image)
        contours = meta.get("contours", [])
        canvas = _color_canvas(img)
        colour = _color(canvas, 0, 255, 80)
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            cv2.rectangle(canvas, (x, y), (x + w, y + h), colour, 2)
        return wrap(canvas, meta)

    @_command(r, "DRAW_CONTOURS")
    def cmd_draw_contours(image):
        """DRAW_CONTOURS  — draws all contours in magenta."""
        require_image("DRAW_CONTOURS", image)
        img, meta = unwrap(image)
        contours = meta.get("contours", [])
        canvas = _color_canvas(img)
        cv2.drawContours(canvas, contours, -1, _color(canvas, 255, 0, 200), 2)
        return wrap(canvas, meta)

    @_command(r, "PRINT_INFO")
    def cmd_print_info(image):
        """PRINT_INFO  — prints image shape and dtype to stdout."""
        require_image("PRINT_INFO", image)
        img, meta = unwrap(image)
        print(f"  shape={img.shape}  dtype={img.dtype}  "
              f"min={img.min()}  max={img.max()}")
        return image

    _COLORMAPS = {
        "jet":     cv2.COLORMAP_JET,
        "inferno": cv2.COLORMAP_INFERNO,
        "plasma":  cv2.COLORMAP_PLASMA,
        "hot":     cv2.COLORMAP_HOT,
        "cool":    cv2.COLORMAP_COOL,
        "rainbow": cv2.COLORMAP_RAINBOW,
        "viridis": cv2.COLORMAP_VIRIDIS,
        "bone":    cv2.COLORMAP_BONE,
    }

    @_command(r, "HEATMAP", choices={"colormap": tuple(_COLORMAPS)})
    def cmd_heatmap(image, colormap: str = "inferno"):
        """HEATMAP [colormap]  — apply a false-color heatmap to a grayscale image.

        Converts intensity values to vivid colour for visual inspection of
        gradient fields, depth maps, and threshold proximity.

        Supported colormaps: jet, inferno (default), plasma, hot, cool,
                             rainbow, viridis, bone

        Args:
            colormap: colour map: jet, inferno, plasma, hot, cool, rainbow, viridis or bone.

        Examples:
            HEATMAP
            HEATMAP jet
            HEATMAP plasma
        """
        require_image("HEATMAP", image)
        img, meta = unwrap(image)
        cmap_key = colormap.lower()
        if cmap_key not in _COLORMAPS:
            valid = ", ".join(sorted(_COLORMAPS))
            raise CommandError(
                "HEATMAP", f"Unknown colormap '{colormap}'. Valid options: {valid}"
            )
        gray = _ensure_gray_raw(img).astype(np.float32)
        normalised = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
        colored = cv2.applyColorMap(normalised, _COLORMAPS[cmap_key])
        return wrap(colored, meta)

    _FONT_MAP = {
        "simplex":    cv2.FONT_HERSHEY_SIMPLEX,
        "plain":      cv2.FONT_HERSHEY_PLAIN,
        "duplex":     cv2.FONT_HERSHEY_DUPLEX,
        "complex":    cv2.FONT_HERSHEY_COMPLEX,
        "triplex":    cv2.FONT_HERSHEY_TRIPLEX,
        "small":      cv2.FONT_HERSHEY_COMPLEX_SMALL,
        "script":     cv2.FONT_HERSHEY_SCRIPT_SIMPLEX,
    }

    @_command(r, "DRAW_TEXT", points=(("x", "y"),), rotation="points",
              choices={"font": tuple(_FONT_MAP)})
    def cmd_draw_text(
        image,
        text:       str,
        x:          int   = 10,
        y:          int   = 30,
        scale:      float = 1.0,
        r_col:      int   = 255,
        g_col:      int   = 255,
        b_col:      int   = 255,
        thickness:  int   = 2,
        font:       str   = "simplex",
    ):
        """DRAW_TEXT "label" x y [scale] [R G B] [thickness] [font]  — draw a text string on the image.

        The text starts at pixel column x with its baseline on row y. All
        parameters after the text are optional and positional.
        Colours are given in 8-bit units and scaled for 16-bit/float images.

        Args:
            text: the string to draw.
            x (px): left edge of the text.
            y (px): baseline of the text: the letters are drawn above this row, descenders below it.
            scale: font size factor; 1 gives capital letters about 21 px tall in the default font.
            r_col: red part of the colour, 0 to 255 (scaled for 16-bit and float images).
            g_col: green part of the colour, 0 to 255.
            b_col: blue part of the colour, 0 to 255.
            thickness (px): stroke width; 1 or more.
            font: font face: simplex, plain, duplex, complex, triplex, small or script.

        Examples:
            DRAW_TEXT "Pass" 20 40
            DRAW_TEXT "Defect" 50 80 1.5
            DRAW_TEXT "OK" 10 30 1.0 0 255 0
            DRAW_TEXT "FAIL" 10 30 1.2 255 0 0 3 duplex
        """
        require_image("DRAW_TEXT", image)
        img, meta = unwrap(image)
        font_key = font.lower()
        if font_key not in _FONT_MAP:
            valid = ", ".join(sorted(_FONT_MAP))
            raise CommandError("DRAW_TEXT", f"Unknown font '{font}'. Valid: {valid}")
        for axis, position in (("x", x), ("y", y)):
            if not -MAX_TEXT_POSITION <= position <= MAX_TEXT_POSITION:
                raise CommandError("DRAW_TEXT", f"{axis} must be a whole number of pixels within "
                                                f"+-{MAX_TEXT_POSITION}, got {position}")
        canvas = _color_canvas(img)
        colour = _color(canvas, b_col, g_col, r_col)
        canvas = _put_text(canvas, str(text), (int(x), int(y)), _FONT_MAP[font_key],
                           float(scale), colour, max(1, int(thickness)))
        return wrap(canvas, meta)


def _register_composition(r: CommandRegistry):
    @_command(r, "CHECKPOINT", buffers=("{name}",))
    def cmd_checkpoint(image, name: str = "default", _ctx: dict = None):
        """CHECKPOINT [name]  — save a named snapshot of the current image state.

        Stores the current image in the pipeline context under the given name.
        Use OVERLAY / BLEND / COMPARE (or any command taking a buffer name)
        to use it later.

        Args:
            name: name the snapshot is stored under; saving again under the same name replaces it.

        Examples:
            CHECKPOINT
            CHECKPOINT original
            CHECKPOINT before_threshold
        """
        require_image("CHECKPOINT", image)
        if _ctx is None:
            raise RuntimeError("[CHECKPOINT] No executor context available.")
        img, meta = unwrap(image)
        check_live("CHECKPOINT", img.nbytes, (img,))
        _ctx.setdefault("checkpoints", {})[name] = (img.copy(), dict(meta))
        return image   # pass through unchanged

    @_command(r, "OVERLAY")
    def cmd_overlay(image, name: str = "default", alpha: float = 0.5, _ctx: dict = None):
        """OVERLAY [name] [alpha]  — blend a saved checkpoint onto the current image.

        Composites a previously saved CHECKPOINT back onto the current pipeline
        image using alpha blending:
            result = alpha * checkpoint + (1 - alpha) * current
        The current image's depth and alpha channel are preserved.

        Args:
            name: name of the checkpoint blended onto the current image.
            alpha: weight of the checkpoint layer, 0 to 1; 0.5 mixes both equally.

        Examples:
            OVERLAY
            OVERLAY original 0.3
            OVERLAY before_threshold 0.7
        """
        require_image("OVERLAY", image)
        if _ctx is None:
            raise RuntimeError("[OVERLAY] No executor context available.")
        saved_img, saved_meta = _get_buffer(_ctx, name, "OVERLAY", label="checkpoint named")
        current_img, current_meta = unwrap(image)
        out = _blend_banded("OVERLAY", current_img, saved_img, _blend_normal, float(alpha), _ctx)
        merged = dict(saved_meta)
        merged.update(current_meta)
        return wrap(out, merged)


BLEND_MODES = ("normal", "difference", "multiply", "screen", "add", "lighten", "darken")
_THRESH_MODES = {
    "binary": cv2.THRESH_BINARY, "inv": cv2.THRESH_BINARY_INV,
    "binary_inv": cv2.THRESH_BINARY_INV, "trunc": cv2.THRESH_TRUNC,
    "tozero": cv2.THRESH_TOZERO, "tozero_inv": cv2.THRESH_TOZERO_INV,
}



def _ensure_gray(image) -> np.ndarray:
    """Unwrap and convert to grayscale."""
    img, _ = unwrap(image)
    return _ensure_gray_raw(img)


def _ensure_gray_raw(img: np.ndarray) -> np.ndarray:
    """Convert a raw ndarray (gray, BGR or BGRA, any depth) to grayscale."""
    if img.ndim == 2:
        return img
    if img.ndim == 3 and img.shape[2] == 1:
        return img[:, :, 0]
    if img.ndim != 3 or img.shape[2] not in (3, 4):
        raise ValueError(f"Cannot convert image of shape {img.shape} to grayscale")
    if img.dtype in (np.uint8, np.uint16, np.float32):
        code = cv2.COLOR_BGR2GRAY if img.shape[2] == 3 else cv2.COLOR_BGRA2GRAY
        return cv2.cvtColor(img, code)
    weights = np.array([0.114, 0.587, 0.299])
    return cast(img[:, :, :3].astype(np.float64) @ weights, img.dtype)


def _get_buffer(ctx: Optional[dict], name: Any, cmd: str,
                label: str = "buffer/checkpoint") -> Tuple[np.ndarray, dict]:
    """Fetch a named buffer from ``ctx["checkpoints"]`` as (ndarray, meta).

    Accepts the CHECKPOINT tuple form ``(img, meta)``, a raw ndarray, a
    wrapped dict ``{"_image": ...}`` or any object exposing ``.data`` /
    ``.array`` / ``.image``.
    """
    if ctx is None:
        raise RuntimeError(f"[{cmd}] Requires executor context.")
    store = ctx.get("checkpoints", {})
    key = str(name)
    if key not in store:
        available = list(store.keys()) or ["(none)"]
        raise RuntimeError(
            f"[{cmd}] No {label} '{key}'. Available: {', '.join(map(str, available))}"
        )
    return _as_array(store[key], cmd, key)


def _as_array(entry: Any, cmd: str = "", key: str = "") -> Tuple[np.ndarray, dict]:
    if isinstance(entry, np.ndarray):
        return entry, {}
    if isinstance(entry, dict) and "_image" in entry:
        return unwrap(entry)
    if isinstance(entry, (tuple, list)) and entry and isinstance(entry[0], np.ndarray):
        meta = entry[1] if len(entry) > 1 and isinstance(entry[1], dict) else {}
        return entry[0], dict(meta)
    for attr in ("data", "array", "image"):
        val = getattr(entry, attr, None)
        if isinstance(val, np.ndarray):
            return val, dict(getattr(entry, "meta", {}) or {})
    raise TypeError(f"[{cmd}] Buffer '{key}' does not hold an image ({type(entry).__name__})")


def _cv(cmd: str, img: np.ndarray, fn, *args, **kwargs):
    """Call an OpenCV function, turning cv2.error into a readable ValueError."""
    try:
        return fn(*args, **kwargs)
    except cv2.error as exc:
        ch = 1 if img.ndim == 2 else img.shape[2]
        detail = str(exc).strip().splitlines()[-1] if str(exc).strip() else ""
        raise CommandError(
            cmd, f"OpenCV cannot process this image (dtype {img.dtype}, "
                 f"{ch} channel(s)). Try CONVERT_DEPTH u8 first. ({detail})"
        ) from None


def _odd_kernel(cmd: str, k: int, minimum: int = 1) -> int:
    """Validate a kernel size: >= minimum; even values round up to the next odd."""
    k = int(k)
    if k < minimum:
        raise CommandError(cmd, f"kernel size must be ≥ {minimum}, got {k}")
    return k if k % 2 == 1 else k + 1


def _morph_kernel(cmd: str, ksize: int, iterations: int, img: np.ndarray):
    if ksize < 1:
        raise CommandError(cmd, f"ksize must be ≥ 1, got {ksize}")
    if iterations < 1:
        raise CommandError(cmd, f"iterations must be ≥ 1, got {iterations}")
    check_iterations(cmd, iterations)
    check_kernel(cmd, ksize, img)
    return cv2.getStructuringElement(cv2.MORPH_RECT, (ksize, ksize))


def _channels(img: np.ndarray) -> int:
    return 1 if img.ndim == 2 else img.shape[2]


def _match_channels(img: np.ndarray, n: int) -> np.ndarray:
    """Convert *img* to n channels (1, 3 or 4) keeping its dtype; one channel comes back as (h, w)."""
    if img.ndim == 3 and img.shape[2] == 1:
        img = img[:, :, 0]
    c = _channels(img)
    if c == n:
        return img
    if n == 1:
        return _ensure_gray_raw(img)
    color, alpha = split_alpha(img)
    if color.ndim == 2:
        color = np.stack([color] * 3, axis=-1)
    elif color.shape[2] == 1:
        color = np.repeat(color, 3, axis=2)
    if n == 3:
        return color
    if alpha is None:
        alpha = np.full(color.shape[:2], value_max(img), dtype=img.dtype)
    return np.dstack([color, alpha])


# Float32 values per row band of a blend or comparison: 1 MiB per array, so the temporaries of one
# band stay in cache and the whole-image float copies (28 times a colour image) never exist.
BAND_ELEMENTS = 1 << 18


def _row_bands(shape):
    """(first, end) rows of consecutive bands of at most BAND_ELEMENTS values; one row at least."""
    per_row = max(1, math.prod(shape[1:]))
    rows = max(1, BAND_ELEMENTS // per_row)
    for first in range(0, shape[0], rows):
        yield first, min(shape[0], first + rows)


def _blend_banded(cmd: str, current: np.ndarray, layer: np.ndarray, formula, alpha: float, ctx) -> np.ndarray:
    """Blend *layer* onto *current* with ``formula(a, b, alpha)`` over float [0,1] bands of rows.

    Every pixel goes through the same float32 steps as a whole-image evaluation, so the result is
    the same bit for bit; only the temporaries are bounded. The layer is resampled as a whole when
    its size differs, because resampling mixes neighbouring rows.
    """
    base_color, base_alpha = split_alpha(current)
    layer_color, _ = split_alpha(layer)
    n = 3 if (_channels(base_color) >= 3 or _channels(layer_color) >= 3) else 1
    base_color = _match_channels(base_color, n)
    layer_color = _match_channels(layer_color, n)
    height, width = base_color.shape[:2]
    out_shape = base_color.shape if base_alpha is None else (height, width, 4)
    out_bytes = math.prod(out_shape) * base_color.dtype.itemsize
    resized = layer_color.shape[:2] != base_color.shape[:2]
    resampled_bytes = math.prod((height, width, *layer_color.shape[2:])) * 4 if resized else 0
    check_live(cmd, out_bytes + resampled_bytes, (current, layer))

    # Float images are scaled by their largest value, so the scale is read from the whole image.
    base_scale = value_max(base_color)
    if resized:
        layer_float = cv2.resize(to_float01(layer_color), (width, height), interpolation=cv2.INTER_LINEAR)
        layer_scale = None
    else:
        layer_scale = value_max(layer_color)

    out = np.empty(out_shape, dtype=base_color.dtype)
    colour_out = out if base_alpha is None else out[:, :, :3]
    for first, end in _row_bands(base_color.shape):
        check_cancel(ctx)
        a = to_float01(base_color[first:end], base_scale)
        b = layer_float[first:end] if resized else to_float01(layer_color[first:end], layer_scale)
        colour_out[first:end] = from_float01(formula(a, b, alpha), base_color, base_scale)
    if base_alpha is not None:
        out[:, :, 3] = base_alpha
    return out


def _blend_normal(a, b, al):
    return al * b + (1.0 - al) * a


def _blend_difference(a, b, al):
    return np.abs(a - b)


def _blend_multiply(a, b, al):
    return al * (a * b) + (1.0 - al) * a


def _blend_screen(a, b, al):
    return al * (1.0 - (1.0 - a) * (1.0 - b)) + (1.0 - al) * a


def _blend_add(a, b, al):
    return np.clip(a + al * b, 0, 1)


def _blend_lighten(a, b, al):
    return al * np.maximum(a, b) + (1.0 - al) * a


def _blend_darken(a, b, al):
    return al * np.minimum(a, b) + (1.0 - al) * a


_BLEND_FORMULAS = {
    "normal": _blend_normal, "difference": _blend_difference, "multiply": _blend_multiply,
    "screen": _blend_screen, "add": _blend_add, "lighten": _blend_lighten, "darken": _blend_darken,
}


def _color_canvas(img: np.ndarray) -> np.ndarray:
    """A drawable copy: gray → 3 channels (same dtype); BGR/BGRA copied."""
    if img.ndim == 2 or img.shape[2] == 1:
        return _match_channels(img, 3).copy()
    return img.copy()


def _color(canvas: np.ndarray, b: float, g: float, r: float) -> tuple:
    """A BGR(A) colour tuple given in 8-bit units, scaled to the canvas depth."""
    scale = value_max(canvas) / 255.0
    col = [float(b) * scale, float(g) * scale, float(r) * scale]
    if np.issubdtype(canvas.dtype, np.integer):
        col = [int(round(c)) for c in col]
    if _channels(canvas) == 4:
        top = value_max(canvas)
        col.append(int(top) if np.issubdtype(canvas.dtype, np.integer) else float(top))
    return tuple(col)


def _put_text(canvas: np.ndarray, text: str, origin: tuple, font: int, scale: float,
              colour: tuple, thickness: int) -> np.ndarray:
    """cv2.putText for any depth; returns the canvas (a new array for non-8-bit input)."""
    if canvas.dtype == np.uint8:
        cv2.putText(canvas, text, origin, font, scale, colour, thickness, cv2.LINE_AA)
        return canvas
    # Some OpenCV builds only rasterise text into 8-bit images: draw an
    # anti-aliased 8-bit coverage mask and composite it at full depth.
    mask = np.zeros(canvas.shape[:2], np.uint8)
    cv2.putText(mask, text, origin, font, scale, 255, thickness, cv2.LINE_AA)
    cov = (mask.astype(np.float64) / 255.0)[:, :, None]
    col = np.array(colour, dtype=np.float64)[None, None, :]
    return cast(canvas.astype(np.float64) * (1 - cov) + col * cov, canvas.dtype)


def _register_resize_percent(r: CommandRegistry):
    @_command(r, "RESIZE_PERCENT")
    def cmd_resize_percent(image, pct: float):
        """RESIZE_PERCENT 50  — resize to a percentage of current dimensions.

        Unlike RESIZE which requires absolute pixel dimensions, RESIZE_PERCENT
        scales proportionally. Useful inside REPEAT loops.

        Args:
            pct (%): new size as a percentage of the current size; above 0, 50 halves and 200 doubles it.

        Examples:
            RESIZE_PERCENT 50       # half size
            RESIZE_PERCENT 200      # double size
            RESIZE_PERCENT $scale   # variable scale
        """
        require_image("RESIZE_PERCENT", image)
        img, meta = unwrap(image)
        factor = float(pct) / 100.0
        if factor <= 0:
            raise CommandError("RESIZE_PERCENT", f"Percentage must be > 0, got {pct}")
        h, w = img.shape[:2]
        new_w = max(1, int(w * factor))
        new_h = max(1, int(h * factor))
        check_array("RESIZE_PERCENT", new_h, new_w, _channels(img), img.itemsize)
        interp = cv2.INTER_AREA if factor < 1.0 else cv2.INTER_CUBIC
        resized = _cv("RESIZE_PERCENT", img, cv2.resize, img, (new_w, new_h),
                      interpolation=interp)
        return wrap(resized, meta)


def _register_reports(r: CommandRegistry):
    @_command(r, "HISTOGRAM_SAVE", paths={"path": "write"})
    def cmd_histogram_save(image, path: str = "histogram.png"):
        """HISTOGRAM_SAVE ["output.png"]  — save a histogram plot of the current image.

        Generates a 256-bin pixel-intensity histogram over the full range of
        the image depth (0-255, 0-65535, or 0-1/0-255 for floats) and saves it
        as a PNG. Grayscale → single curve, BGR(A) → B/G/R curves (alpha is
        ignored). Passes the image through unchanged; parent dirs are created.

        Args:
            path: PNG file to write; missing folders are created.

        Examples:
            HISTOGRAM_SAVE
            HISTOGRAM_SAVE "reports/channel_hist.png"
        """
        require_image("HISTOGRAM_SAVE", image)
        img, meta = unwrap(image)

        hist_h, hist_w = 256, 512
        canvas = np.zeros((hist_h, hist_w, 3), dtype=np.uint8)
        color, _ = split_alpha(img)
        top = float(value_max(color))

        if color.ndim == 2 or color.shape[2] == 1:
            channels = [(color.reshape(color.shape[:2]), (200, 200, 200))]
        else:
            channels = [(color[:, :, 0], (255, 80, 80)),
                        (color[:, :, 1], (80, 255, 80)),
                        (color[:, :, 2], (80, 80, 255))]

        for ch_img, colour in channels:
            hist, _ = np.histogram(ch_img.ravel(), bins=256, range=(0.0, top + 1e-9
                                   if np.issubdtype(color.dtype, np.floating) else top + 1))
            hist = hist.astype(np.float64).ravel()
            peak = hist.max() if hist.size else 0
            if peak > 0:
                hist = hist * ((hist_h - 20) / peak)
            pts = np.array(
                [[int(x * (hist_w / 256)), hist_h - int(hist[x])] for x in range(256)],
                dtype=np.int32,
            )
            cv2.polylines(canvas, [pts.reshape(-1, 1, 2)], False, colour, 1, cv2.LINE_AA)

        # Axes
        cv2.line(canvas, (0, hist_h - 1), (hist_w, hist_h - 1), (60, 60, 60), 1)
        cv2.line(canvas, (0, 0), (0, hist_h), (60, 60, 60), 1)

        write_image("HISTOGRAM_SAVE", str(path), canvas)
        return wrap(img, meta)

    @_command(r, "PIPELINE_STATS")
    def cmd_pipeline_stats(image, _ctx: dict = None):
        """PIPELINE_STATS  — print execution statistics to stdout.

        Displays a formatted table of per-command timing totals drawn from
        the executor's stats context. Useful for identifying bottlenecks.

        Example:
            PIPELINE_STATS
        """
        require_image("PIPELINE_STATS", image)
        if _ctx is None or "stats" not in _ctx:
            print("  [PIPELINE_STATS] No stats available (not running via Executor).")
            return image

        stats = _ctx["stats"]
        cmd_times = stats.get("command_times", {})

        print(f"\n  {'─' * 60}")
        print(f"  {'PIPELINE STATS':^60}")
        print(f"  {'─' * 60}")
        print(f"  {'Command':<26} {'Calls':>5}  {'Total ms':>10}  {'Avg ms':>8}")
        print(f"  {'─' * 60}")

        rows = []
        for name, times in cmd_times.items():
            total = sum(times)
            avg   = total / len(times)
            rows.append((name, len(times), total, avg))

        rows.sort(key=lambda row: row[2], reverse=True)
        for name, calls, total, avg in rows:
            print(f"  {name:<26} {calls:>5}  {total:>10.1f}  {avg:>8.2f}")

        print(f"  {'─' * 60}")
        print(f"  {'TOTAL':<26} {stats['commands_executed']:>5}  "
              f"{stats['total_ms']:>10.1f}")
        print(f"  {'─' * 60}\n")

        return image

    @_command(r, "COMPARE", buffers=("diff",))
    def cmd_compare(image, checkpoint_name: str = "default", _ctx: dict = None):
        """COMPARE ["checkpoint"]  — compute diff metrics vs a named checkpoint.

        Calculates and prints (on a common 0-255 scale, alpha ignored):
          - PSNR (Peak Signal-to-Noise Ratio) — higher = more similar
          - MAD  (mean absolute difference)
          - Pixel-level difference image is stored as checkpoint "diff"

        Args:
            checkpoint_name: name of the checkpoint the current image is compared with.

        Examples:
            CHECKPOINT "reference"
            <processing...>
            COMPARE "reference"
        """
        require_image("COMPARE", image)
        if _ctx is None:
            raise RuntimeError("[COMPARE] Requires executor context (_ctx).")
        saved_img, _ = _get_buffer(_ctx, checkpoint_name, "COMPARE", label="checkpoint")
        current_img, _ = unwrap(image)

        psnr, mad, diff_gray = _compare_images(current_img, saved_img, _ctx)
        _ctx["checkpoints"]["diff"] = (diff_gray, {})

        print(_boxed(f"COMPARE vs '{checkpoint_name}'", [
            f"PSNR : {psnr:7.2f} dB   (∞ = identical)",
            f"MAD  : {mad:7.2f}      (0 = identical)",
            "diff checkpoint saved as 'diff'",
        ]))

        return image  # passthrough


def _compare_images(current: np.ndarray, saved: np.ndarray, ctx) -> Tuple[float, float, np.ndarray]:
    """PSNR, mean absolute difference (0-255 scale) and the 4x amplified gray difference image.

    The difference is built in row bands, but its float32 array is whole: np.mean sums with a
    pairwise tree that depends on where the array starts and ends, so summing bands separately
    would round differently. The float copies of both inputs and the temporaries a whole-image
    evaluation needs are what banding saves.
    """
    current_color = _match_channels(split_alpha(current)[0], 3)
    saved_color = _match_channels(split_alpha(saved)[0], 3)
    height, width = current_color.shape[:2]
    resized = saved_color.shape[:2] != current_color.shape[:2]
    diff_f_bytes = current_color.size * 4
    check_live("COMPARE", diff_f_bytes * (2 if resized else 1) + height * width, (current, saved))

    current_scale = value_max(current_color)
    if resized:
        saved_float = cv2.resize(to_float01(saved_color), (width, height))
        saved_scale = None
    else:
        saved_scale = value_max(saved_color)

    diff_f = np.empty(current_color.shape, dtype=np.float32)
    diff_gray = np.empty((height, width), dtype=np.uint8)
    for first, end in _row_bands(current_color.shape):
        check_cancel(ctx)
        a = to_float01(current_color[first:end], current_scale)
        b = saved_float[first:end] if resized else to_float01(saved_color[first:end], saved_scale)
        band = np.abs(a - b)
        diff_f[first:end] = band
        diff = cast(np.clip(band * 4 * 255, 0, 255), np.uint8)
        diff_gray[first:end] = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    mad = float(np.mean(diff_f)) * 255.0
    np.multiply(diff_f, diff_f, out=diff_f)
    mse = float(np.mean(diff_f))
    psnr = 100.0 if mse < 1e-12 else 10 * np.log10(1.0 / mse)
    return psnr, mad, diff_gray


def _boxed(title: str, lines: list) -> str:
    """Lines in a box whose right border follows the longest line (or the title), by len()."""
    width = max(max(len(line) for line in lines), len(title) + 1)
    top = f"┌─ {title} " + "─" * (width - len(title) - 1) + "┐"
    rows = [f"│ {line.ljust(width)} │" for line in lines]
    bottom = "└" + "─" * (width + 2) + "┘"
    return "\n" + "\n".join("  " + row for row in [top, *rows, bottom]) + "\n"


def _register_auto_crop(r: CommandRegistry):
    @_command(r, "AUTO_CROP")
    def cmd_auto_crop(image, padding: int = 5):
        """AUTO_CROP [padding]  — automatically crop to the bounding box of non-zero content.

        Finds the tight bounding box around all non-zero (colour) pixels and
        crops to it, with optional padding in pixels (≥ 0). An all-black
        image is passed through unchanged.

        Args:
            padding (px): margin kept around the bounding box of the non-zero content, limited by the image edges; 0 or more.

        Examples:
            AUTO_CROP
            AUTO_CROP 10
        """
        require_image("AUTO_CROP", image)
        if padding < 0:
            raise CommandError("AUTO_CROP", f"padding must be ≥ 0, got {padding}")
        img, meta = unwrap(image)
        color, _ = split_alpha(img)
        mask = color != 0
        if mask.ndim == 3:
            mask = mask.any(axis=2)
        rows = np.flatnonzero(mask.any(axis=1))
        cols = np.flatnonzero(mask.any(axis=0))
        if rows.size == 0:
            return image
        ih, iw = img.shape[:2]
        y1 = max(0, int(rows[0]) - padding)
        y2 = min(ih, int(rows[-1]) + 1 + padding)
        x1 = max(0, int(cols[0]) - padding)
        x2 = min(iw, int(cols[-1]) + 1 + padding)
        return wrap(img[y1:y2, x1:x2].copy(), meta)


def _register_blend(r: CommandRegistry):
    @_command(r, "BLEND", choices={"mode": BLEND_MODES})
    def cmd_blend(image, checkpoint_name: str, alpha: float = 0.5,
                  mode: str = "normal", _ctx: dict = None):
        """BLEND "checkpoint" [alpha] [mode]  — blend two images with a compositing mode.

        Unlike OVERLAY (which always uses linear alpha), BLEND supports multiple
        compositing modes. Works on any depth (computed in [0,1] floats and
        converted back to the current image's depth); the current alpha
        channel is preserved.

        Modes:
            normal     — standard alpha composite (same as OVERLAY)
            difference — absolute pixel difference
            multiply   — pixel-by-pixel multiply (darkens)
            screen     — inverted multiply (brightens)
            add        — additive blend (clamps at full scale)
            lighten    — max per-pixel value
            darken     — min per-pixel value

        Args:
            checkpoint_name: name of the checkpoint blended onto the current image.
            alpha: weight of the checkpoint layer, 0 to 1; difference ignores it.
            mode: compositing mode: normal, difference, multiply, screen, add, lighten or darken.

        Examples:
            BLEND "original" 0.5
            BLEND "original" 0.3 "difference"
            BLEND "mask" 1.0 "multiply"
        """
        require_image("BLEND", image)
        if _ctx is None:
            raise RuntimeError("[BLEND] Requires executor context.")
        saved_img, _ = _get_buffer(_ctx, checkpoint_name, "BLEND", label="checkpoint")
        current_img, current_meta = unwrap(image)
        formula = _BLEND_FORMULAS.get(mode.lower())
        if formula is None:
            raise CommandError("BLEND", f"Unknown mode '{mode.lower()}'. Valid: {', '.join(BLEND_MODES)}")
        out = _blend_banded("BLEND", current_img, saved_img, formula, float(alpha), _ctx)
        return wrap(out, current_meta)


def register_all(r: CommandRegistry):
    """Register the built-in commands.

    The order is the order `pixlang commands` lists them within a category.
    """
    _register_io(r)
    _register_geometry(r)
    _register_color(r)
    _register_threshold(r)
    _register_filters(r)
    _register_drawing(r)
    _register_composition(r)
    _register_resize_percent(r)
    _register_reports(r)
    _register_auto_crop(r)
    _register_blend(r)
