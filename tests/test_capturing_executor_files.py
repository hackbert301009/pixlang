"""The capturing executor reports lines and timing of the edited file only."""
from pixlang.commands import registry
from pixlang.executor.capture import CapturingExecutor
from pixlang.parser import parse

LIB = """\
EXPORT FUNC SMOOTH_TWICE()
    BLUR 3
    BLUR 3
ENDFUNC
"""

MAIN = """\
IMPORT "lib.pxl" AS l
ALLOC img 8 8 1 u8 9
USE img
l.SMOOTH_TWICE
"""


def test_timing_of_an_imported_func_is_not_filed_under_the_edited_files_lines(tmp_path):
    (tmp_path / "lib.pxl").write_text(LIB)
    ex = CapturingExecutor(registry=registry, pipeline_path=tmp_path / "main.pxl")
    ex.run(parse(MAIN))
    assert ex.line_times == {}
    assert ex.visited == {2, 3, 4}
