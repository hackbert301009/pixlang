"""Error locations, loop-variable scoping, IF and REPEAT type errors."""
import textwrap

import numpy as np
import pytest
from helpers import pxl_path

from pixlang.commands import registry as default_registry
from pixlang.executor import Executor
from pixlang.parser import PixRuntimeError, parse


def run(src, reg=None, path=None, **kw):
    ex = Executor(registry=reg or default_registry, pipeline_path=path, **kw)
    ex.run(parse(src, filename=str(path) if path else None))
    return ex


@pytest.fixture
def img_file(tmp_path):
    import cv2
    p = tmp_path / "img.png"
    cv2.imwrite(str(p), np.full((40, 60, 3), 100, dtype=np.uint8))
    return p


class TestRuntimeEdgeCases:

    def test_unknown_command_has_location(self, img_file):
        with pytest.raises(PixRuntimeError) as info:
            run(f'LOAD "{pxl_path(img_file)}"\n\n  FLY_TO_MOON 3')
        e = info.value
        assert e.line == 3 and e.col == 3
        assert "line 3" in str(e) and "FLY_TO_MOON" in str(e)

    def test_command_error_keeps_prefix(self):
        with pytest.raises(RuntimeError, match=r"\[PixLang\] Error at line 1"):
            run("GRAYSCALE")

    def test_iter_innermost_and_restored(self):
        ex = run(textwrap.dedent("""\
            SET seen ""
            REPEAT 2
                REPEAT 3
                    SET seen $seen + $ITER
                END
                SET seen $seen + "|" + $ITER
            END
        """))
        assert ex.context["vars"]["seen"] == "012|0012|1"
        assert "ITER" not in ex.context["vars"]
        assert "ITER1" not in ex.context["vars"]

    def test_iter_visible_to_commands(self):
        from pixlang.commands.registry import CommandRegistry
        reg = CommandRegistry()
        seen = []

        @reg.register("CAP")
        def _cap(image, _ctx=None):
            seen.append((_ctx["vars"]["ITER"], _ctx["vars"]["ITER1"]))
            return image

        run("REPEAT 2\nREPEAT 2\nCAP\nEND\nCAP\nEND", reg=reg)
        assert seen == [(0, 1), (1, 2), (0, 1), (0, 1), (1, 2), (1, 2)]

    def test_if_type_error_is_reported(self):
        with pytest.raises(PixRuntimeError, match="cannot compare str") as info:
            run('SET mode "fast"\nIF mode > 3\nENDIF')
        assert info.value.line == 2

    def test_if_string_number_coercion_still_works(self):
        ex = run('SET t "120"\nSET hit 0\nIF t > 100\nSET hit 1\nENDIF')
        assert ex.context["vars"]["hit"] == 1

    def test_if_undefined_variable(self):
        with pytest.raises(RuntimeError, match=r"Variable '\$nope' is not defined"):
            run("IF nope == 1\nENDIF")

    @pytest.mark.parametrize("count", ["2.9", "2.0", '"abc"', "true"])
    def test_repeat_non_integer(self, count):
        with pytest.raises(PixRuntimeError, match="must be an integer"):
            run(f"REPEAT {count}\nEND")

    def test_repeat_negative(self):
        with pytest.raises(PixRuntimeError, match="≥ 0"):
            run("REPEAT -1\nEND")
