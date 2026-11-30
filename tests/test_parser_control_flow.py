"""Lexer and parser for variables, SET, IF and REPEAT."""
import textwrap

from pixlang.parser import parse
from pixlang.parser.ast_nodes import IfBlock, RepeatBlock, SetVar, VarRef
from pixlang.parser.lexer import tokenize


class TestLexerVariables:

    def test_var_token(self):
        tokens = tokenize("RESIZE $width $height")
        types = [t.type for t in tokens]
        assert types == ["COMMAND", "VAR", "VAR"]

    def test_var_strips_dollar(self):
        tokens = tokenize("$myvar")
        assert tokens[0].value == "$myvar"   # raw value retained
        assert tokens[0].type  == "VAR"

    def test_keyword_set(self):
        tokens = tokenize("SET width 640")
        assert tokens[0].type  == "KEYWORD"
        assert tokens[0].value == "SET"

    def test_keywords_recognized(self):
        src = "SET x 1\nIF x == 1\nENDIF\nREPEAT 3\nEND"
        types = [t.type for t in tokenize(src) if t.type in ("KEYWORD","COMMAND","IDENT","INT","OP")]
        assert "KEYWORD" in types

    def test_op_tokens(self):
        tokens = tokenize("IF x == 5")
        ops = [t for t in tokens if t.type == "OP"]
        assert len(ops) == 1
        assert ops[0].value == "=="

    def test_all_ops(self):
        for op in ["==", "!=", "<", ">", "<=", ">="]:
            tokens = tokenize(f"IF x {op} 0")
            assert any(t.type == "OP" and t.value == op for t in tokens)

    def test_negative_int(self):
        tokens = tokenize("ROTATE -90")
        nums = [t for t in tokens if t.type == "INT"]
        assert nums[0].value == "-90"


class TestParserControlFlow:

    def test_parse_set(self):
        p = parse("SET width 640")
        assert len(p.commands) == 1
        s = p.commands[0]
        assert isinstance(s, SetVar)
        assert s.var_name == "width"
        assert s.value    == 640

    def test_parse_set_string(self):
        p = parse('SET mode "inspect"')
        s = p.commands[0]
        assert s.value == "inspect"

    def test_parse_var_ref_in_command(self):
        p = parse("RESIZE $width $height")
        cmd = p.commands[0]
        assert isinstance(cmd.args[0], VarRef)
        assert cmd.args[0].var_name == "width"

    def test_parse_if_block(self):
        src = "SET x 1\nIF x == 1\nGRAYSCALE\nENDIF"
        p   = parse(src)
        if_node = p.commands[1]
        assert isinstance(if_node, IfBlock)
        assert if_node.var_name  == "x"
        assert if_node.op        == "=="
        assert if_node.cmp_value == 1
        assert len(if_node.body) == 1
        assert if_node.body[0].name == "GRAYSCALE"

    def test_parse_all_ops_in_if(self):
        for op in ["==", "!=", "<", ">", "<=", ">="]:
            p = parse(f"SET n 1\nIF n {op} 0\nGRAYSCALE\nENDIF")
            assert isinstance(p.commands[1], IfBlock)
            assert p.commands[1].op == op

    def test_parse_repeat_block(self):
        src = "REPEAT 3\nBLUR 5\nEND"
        p   = parse(src)
        rep = p.commands[0]
        assert isinstance(rep, RepeatBlock)
        assert rep.count == 3
        assert rep.body[0].name == "BLUR"

    def test_parse_repeat_var_count(self):
        src = "SET n 5\nREPEAT $n\nGRAYSCALE\nEND"
        p   = parse(src)
        rep = p.commands[1]
        assert isinstance(rep.count, VarRef)
        assert rep.count.var_name == "n"

    def test_parse_nested_if_in_repeat(self):
        src = textwrap.dedent("""\
            SET flag 1
            REPEAT 2
              IF flag == 1
                GRAYSCALE
              ENDIF
            END
        """)
        p = parse(src)
        rep = p.commands[1]
        assert isinstance(rep, RepeatBlock)
        assert isinstance(rep.body[0], IfBlock)

    def test_parse_mixed_pipeline(self):
        src = textwrap.dedent("""\
            SET w 640
            SET h 480
            LOAD "img.png"
            RESIZE $w $h
            IF w == 640
              GRAYSCALE
            ENDIF
            REPEAT 2
              BLUR 3
            END
            SAVE "out.png"
        """)
        p = parse(src)
        types = [type(s).__name__ for s in p.commands]
        assert "SetVar"      in types
        assert "Command"     in types
        assert "IfBlock"     in types
        assert "RepeatBlock" in types
