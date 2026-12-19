"""BREAK, CONTINUE and RETURN leave ROI, WITH and FRAME blocks the way the body ending would."""
import pytest

from pixlang.commands import registry
from pixlang.commands.image import unwrap
from pixlang.executor import Executor
from pixlang.parser import PixRuntimeError, parse

PRELUDE = "ALLOC base 100 100 1 u8 5\nUSE base\nSET p &base[0:10, 0:10]\n"

BLOCKS = {
    "roi": ("ROI 10 10 20 20\n SET _ (_ + 1)\n {signal}\nROI_RESET\n", "after_roi"),
    "nested_roi": ("ROI 10 10 40 40\n ROI 2 2 20 20\n  SET _ (_ + 1)\n  {signal}\n"
                   " ROI_RESET\nROI_RESET\n", "after_roi"),
    "with": ("WITH *p\n SET _ (_ + 1)\n {signal}\nEND\n", "after_with"),
    "frame": ("FRAME 5 5\n SET _ (_ + 1)\n {signal}\nEND\n", "after_frame"),
}

LOOPS = {
    "repeat": "REPEAT 3\n{body}END\n",
    "for": "FOR i = 1 TO 3\n{body}END\n",
    "while": "SET n 0\nWHILE n < 3\n SET n (n + 1)\n{body}END\n",
}


def run(source):
    ex = Executor(registry)
    ex.run(parse(source))
    return ex.context["vars"], ex


def program(loop, block, signal):
    body = BLOCKS[block][0].format(signal=signal)
    if loop == "func":
        return PRELUDE + f"FUNC DOIT()\n{body}ENDFUNC\nDOIT\nSET w _.width\nSET v base[0, 0]\nSET u base[10, 10]\n"
    return PRELUDE + LOOPS[loop].format(body=body) + "SET w _.width\nSET v base[0, 0]\nSET u base[10, 10]\n"


CASES = ([(loop, sig) for loop in LOOPS for sig in ("BREAK", "CONTINUE")]
         + [(loop, "RETURN") for loop in ("func",)])


@pytest.mark.parametrize("block", ["roi", "nested_roi", "with", "frame"])
@pytest.mark.parametrize("loop,signal", CASES)
def test_image_is_whole_again_after_signal(loop, signal, block):
    variables, ex = run(program(loop, block, signal))
    assert variables["w"] == 100
    assert not ex.origins.entries


def test_roi_signal_pastes_back_like_a_normal_end():
    src = PRELUDE + "REPEAT 1\n ROI 10 10 20 20\n  SET _ (_ + 1)\n  BREAK\n ROI_RESET\nEND\nBUF out\nSET v out[15, 15]\nSET o out[5, 5]\n"
    variables, _ = run(src)
    assert variables["v"] == 6 and variables["o"] == 5


def test_with_signal_writes_the_region_back():
    src = PRELUDE + "REPEAT 1\n WITH *p\n  SET _ (_ + 4)\n  BREAK\n END\nEND\nSET v base[0, 0]\nSET o base[20, 20]\n"
    variables, _ = run(src)
    assert variables["v"] == 9 and variables["o"] == 5


def test_roi_error_restores_the_whole_image():
    ex = Executor(registry)
    with pytest.raises(PixRuntimeError, match="FAILHERE"):
        ex.run(parse(PRELUDE + "ROI 10 10 20 20\n FAILHERE\nROI_RESET\n"))
    assert unwrap(ex.image)[0].shape[1] == 100


def test_roi_return_in_function_with_value():
    src = PRELUDE + ("FUNC f()\n ROI 10 10 20 20\n  RETURN 7\n ROI_RESET\nENDFUNC\n"
                     "SET r f()\nSET w _.width\n")
    variables, _ = run(src)
    assert variables["r"] == 7 and variables["w"] == 100
