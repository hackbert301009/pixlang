"""Kernel sizes are bounded by the image: a huge ksize burns a core for minutes
and the native call cannot be interrupted."""
import time

import pytest
from helpers import gray, run_command

from pixlang.commands.errors import CommandError
from pixlang.commands.limits import MAX_KERNEL_SIDE, kernel_limit

SMALL = gray(20, 20)


def test_the_limit_follows_the_image_and_is_capped():
    assert kernel_limit(gray(20, 30)) == 61
    assert kernel_limit(gray(4000, 6000)) == MAX_KERNEL_SIDE == 255


@pytest.mark.parametrize("command,args", [
    ("BLUR", (2000001,)),
    ("MEDIAN_BLUR", (20001,)),
    ("ADAPTIVE_THRESHOLD", (200001, 2)),
    ("DILATE", (100001, 1)),
    ("ERODE", (100001, 1)),
    ("MORPH", ("open", 100001)),
    ("FILTER2D", (" ".join(["1"] * 129 * 129),)),
])
def test_oversized_kernels_are_refused_quickly(command, args):
    start = time.monotonic()
    with pytest.raises(CommandError, match="too large"):
        run_command(command, SMALL, *args)
    assert time.monotonic() - start < 1.0


def test_kernels_up_to_the_limit_still_work():
    run_command("BLUR", SMALL, 41)
    run_command("MEDIAN_BLUR", SMALL, 41)
    run_command("DILATE", SMALL, 41, 1)


def test_the_message_names_the_rule():
    with pytest.raises(CommandError, match=r"limit 41 .*min\(255, 2\*max"):
        run_command("BLUR", SMALL, 99)


def test_iterations_are_bounded():
    with pytest.raises(CommandError, match="iterations"):
        run_command("DILATE", SMALL, 3, 10**9)
