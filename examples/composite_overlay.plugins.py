# Local plugin for composite_overlay.pxl: adds the STAMP_VERSION command.
#
# PixLang loads <name>.plugins.py next to <name>.pxl, but only when you opt in,
# because a plugin is arbitrary Python:
#
#     pixlang run examples/composite_overlay.pxl --verbose --trust-plugins
#
# (or `[plugins] trust_local = true` in pixlang.toml). Verbose output lists the
# plugin. Without the opt-in the run stops at STAMP_VERSION as an unknown command.
#
# Only the helpers of pixlang.commands.image are used: they are public, the
# underscore names in pixlang.commands.builtin are not.

import cv2

from pixlang.commands.image import require_image, unwrap, wrap

MARGIN = 8
PADDING = 6
PILL_COLOR = (20, 20, 20)
PILL_OPACITY = 0.65
TEXT_COLOR = (180, 230, 255)


def register(registry):
    @registry.register("STAMP_VERSION", source="local:composite_overlay")
    def cmd_stamp_version(image, version_text: str = "dev"):
        """STAMP_VERSION ["text"] — stamp a small label in the bottom-right corner.

        Draws the text on a semi-transparent dark box, for tracing which build
        produced an output image.

        Args:
            version_text: label to print.

        Examples:
            STAMP_VERSION
            STAMP_VERSION "build-42"
        """
        require_image("STAMP_VERSION", image)
        img, meta = unwrap(image)

        canvas = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img.copy()
        height, width = canvas.shape[:2]
        font = cv2.FONT_HERSHEY_SIMPLEX
        label = f" {version_text} "
        (text_w, text_h), baseline = cv2.getTextSize(label, font, 0.5, 1)

        left = width - text_w - 2 * PADDING - MARGIN
        top = height - text_h - 2 * PADDING - MARGIN
        right, bottom = width - MARGIN, height - MARGIN

        # Blend a copy so the box is translucent; drawing it directly would hide the pixels below.
        box = canvas.copy()
        cv2.rectangle(box, (left, top), (right, bottom), PILL_COLOR, -1)
        cv2.addWeighted(box, PILL_OPACITY, canvas, 1 - PILL_OPACITY, 0, canvas)
        cv2.putText(canvas, label, (left + PADDING, bottom - PADDING - baseline), font, 0.5,
                    TEXT_COLOR, 1, cv2.LINE_AA)

        return wrap(canvas, meta)
