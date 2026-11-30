"""INCLUDE, ASSERT and ROI parse to the right nodes."""
import textwrap

from pixlang.parser import parse
from pixlang.parser.ast_nodes import AssertStmt, IfBlock, IncludeStmt, RepeatBlock, RoiBlock
from pixlang.parser.lexer import tokenize


class TestParserStatements:

    def test_parse_include(self):
        p = parse('INCLUDE "sub.pxl"')
        assert len(p.commands) == 1
        node = p.commands[0]
        assert isinstance(node, IncludeStmt)
        assert node.path == "sub.pxl"

    def test_parse_assert_basic(self):
        p = parse("ASSERT width == 640")
        node = p.commands[0]
        assert isinstance(node, AssertStmt)
        assert node.subject == "width"
        assert node.op      == "=="
        assert node.expected == 640

    def test_parse_assert_with_message(self):
        p = parse('ASSERT height >= 100 "Must be tall enough"')
        node = p.commands[0]
        assert node.message == "Must be tall enough"

    def test_parse_assert_all_subjects(self):
        for subject in ["width", "height", "channels", "min", "max", "contour_count"]:
            p = parse(f"ASSERT {subject} == 0")
            assert isinstance(p.commands[0], AssertStmt)
            assert p.commands[0].subject == subject

    def test_parse_assert_all_ops(self):
        for op in ["==", "!=", "<", ">", "<=", ">="]:
            p = parse(f"ASSERT width {op} 100")
            assert p.commands[0].op == op

    def test_parse_roi_block(self):
        src = "ROI 10 20 300 200\nGRAYSCALE\nROI_RESET"
        p   = parse(src)
        node = p.commands[0]
        assert isinstance(node, RoiBlock)
        assert node.x == 10
        assert node.y == 20
        assert node.w == 300
        assert node.h == 200
        assert len(node.body) == 1
        assert node.body[0].name == "GRAYSCALE"

    def test_parse_roi_with_vars(self):
        src = "SET x 0\nROI $x 0 320 240\nBLUR 5\nROI_RESET"
        p   = parse(src)
        roi = p.commands[1]
        from pixlang.parser.ast_nodes import VarRef
        assert isinstance(roi.x, VarRef)
        assert roi.x.var_name == "x"

    def test_parse_roi_nested_in_if(self):
        src = textwrap.dedent("""\
            SET flag 1
            IF flag == 1
              ROI 0 0 100 100
                GRAYSCALE
              ROI_RESET
            ENDIF
        """)
        p = parse(src)
        if_node = p.commands[1]
        assert isinstance(if_node, IfBlock)
        assert isinstance(if_node.body[0], RoiBlock)

    def test_parse_include_in_repeat(self):
        src = 'REPEAT 2\nINCLUDE "step.pxl"\nEND'
        p   = parse(src)
        rep = p.commands[0]
        assert isinstance(rep, RepeatBlock)
        assert isinstance(rep.body[0], IncludeStmt)

    def test_keyword_include_in_lexer(self):
        tokens = tokenize('INCLUDE "file.pxl"')
        assert tokens[0].type  == "KEYWORD"
        assert tokens[0].value == "INCLUDE"

    def test_keyword_assert_in_lexer(self):
        tokens = tokenize("ASSERT width == 100")
        assert tokens[0].type  == "KEYWORD"
        assert tokens[0].value == "ASSERT"
