"""PX005 knows the variables that commands declare they write."""
from pixlang.commands import registry
from pixlang.commands.registry import CommandRegistry
from pixlang.linter import Linter
from pixlang.parser import parse

HEAD = 'LOAD "a.png"\nSAVE "o.png"\n'


def undefined(source, reg=registry):
    diags = Linter(reg).lint(parse(HEAD + source))
    return [d.message for d in diags if d.code == "PX005"]


def test_variable_a_command_writes_is_defined_afterwards():
    assert undefined("BLOBS 10\nSET n ($blobs_n + 1)\n") == []


def test_variable_is_undefined_before_the_command_that_writes_it():
    found = undefined("SET n ($blobs_n + 1)\nBLOBS 10\n")
    assert len(found) == 1 and "blobs_n" in found[0]


def test_the_message_points_at_the_command_that_defines_it():
    found = undefined("SET n ($cal_n + 1)\nCALIPER 0 0 10 10\n")
    assert "CALIPER" in found[0]


def test_prefix_argument_names_the_variables():
    assert undefined('STATS cam\nSET m ($cam_mean + 1)\n') == []
    assert len(undefined('STATS cam\nSET m ($img_mean + 1)\n')) == 1


def test_default_prefix_is_used_when_the_argument_is_left_out():
    assert undefined("STATS\nSET m ($stats_mean + 1)\n") == []


def test_a_computed_prefix_defines_matching_names_only():
    source = 'SET p "cam"\nSTATS $p\nSET m ($cam_mean + 1)\nSET k ($cam_other + 1)\n'
    found = undefined(source)
    assert len(found) == 1 and "cam_other" in found[0]


def test_declared_variable_inside_a_branch_is_defined_afterwards():
    assert undefined("IF 1\n  FIT_CIRCLE\nENDIF\nSET r ($circle_r + 1)\n") == []


def test_declared_variable_is_visible_inside_a_func_body():
    source = "FUNC area()\n  SET a ($blobs_total_area + 1)\nENDFUNC\nBLOBS\n"
    assert undefined(source) == []


def test_declared_variable_set_in_a_loop_body_is_defined_for_the_next_pass():
    assert undefined("SET n 0\nREPEAT 2\n  SET m ($rect_w + 0)\n  FIT_RECT\nEND\n") == []


def test_plugin_command_declarations_are_used():
    reg = CommandRegistry()

    @reg.register("GAUGE", defines=("gauge_reading",))
    def gauge(image):
        return image

    assert undefined("GAUGE\nSET r ($gauge_reading + 1)\n", reg) == []
    assert len(undefined("SET r ($gauge_reading + 1)\nGAUGE\n", reg)) == 1
