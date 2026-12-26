"""Hypothesis strategies shared by the property tests."""
import dataclasses
import math
import operator

import numpy as np
from hypothesis import HealthCheck, settings
from hypothesis import strategies as st

from pixlang.parser.ast_nodes import ASTNode

# Same settings everywhere: seeded, no stored examples, no wall-clock deadline.
PROPERTY = dict(derandomize=True, deadline=None, database=None,
                suppress_health_check=[HealthCheck.too_slow])


def property_settings(max_examples=150):
    return settings(max_examples=max_examples, **PROPERTY)


SOURCE_POSITIONS = frozenset({"line", "col", "file", "func_ref"})


def ast_shape(node):
    """A comparable tree of *node* without source positions (floats by repr)."""
    if isinstance(node, ASTNode):
        return (type(node).__name__,) + tuple(
            (f.name, ast_shape(getattr(node, f.name)))
            for f in dataclasses.fields(node) if f.name not in SOURCE_POSITIONS)
    if isinstance(node, (list, tuple)):
        return tuple(ast_shape(x) for x in node)
    if isinstance(node, dict):
        return tuple(sorted((k, ast_shape(v)) for k, v in node.items()))
    if isinstance(node, float):
        return ("float", repr(node))
    return (type(node).__name__, node)


NAMES = st.sampled_from(["a", "b", "x1", "_", "Foo_bar", "width", "u8", "f32", "ALLCAPS"])
STRING_TEXT = st.lists(
    st.sampled_from(list('ab "\\\n\t\r\0\'$#')
                    + ["\u202e", "\U0001F600", "e\u0301", "\x7f", "\\n", "\u00e9"]),
    max_size=6).map("".join)


def quoted(text):
    """*text* as a PixLang string literal, escaping only quote and backslash."""
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def quoted_escaped(text):
    escaped = text.replace("\\", "\\\\").replace('"', '\\"')
    for raw, esc in (("\n", "\\n"), ("\t", "\\t"), ("\r", "\\r"), ("\0", "\\0")):
        escaped = escaped.replace(raw, esc)
    return '"' + escaped + '"'


NUMBER_TEXT = st.one_of(
    st.integers(0, 10**6).map(str),
    st.integers(0, 2**70).map(hex),
    st.integers(0, 255).map(bin),
    st.floats(0, 1e9, allow_nan=False, allow_infinity=False).map(repr),
    st.sampled_from(["1e3", ".5", "2.5e-3", "1e400", "0.0", "1E+2", "0x1_0", "0b1_1",
                     "007", "-0.0", "-1", "-0x10"]))

LEAF_SOURCE = st.one_of(
    NUMBER_TEXT, STRING_TEXT.map(quoted), STRING_TEXT.map(quoted_escaped),
    st.sampled_from(["true", "false"]), NAMES, NAMES.map(lambda n: "$" + n))

BINARY_OPS = ["or", "and", "|", "^", "&", "<<", ">>", "+", "-", "*", "/", "//", "%",
              "==", "!=", "<", ">", "<=", ">="]
COMPARISONS = ["<", "<=", "==", "!=", ">", ">="]


def _extend_source(sub):
    index_item = st.one_of(sub, st.just(":"), st.just("1:"), st.just(":2"), st.just("::2"),
                           st.just("1:2:3"), st.just("a:b"))
    return st.one_of(
        st.builds("{} {} {}".format, sub, st.sampled_from(BINARY_OPS), sub),
        st.builds("{} {} {} {} {}".format, sub, st.sampled_from(COMPARISONS), sub,
                  st.sampled_from(["<", "==", ">="]), sub),
        st.builds("{}{}".format, st.sampled_from(["-", "~", "&", "*", "+", "- ", "not ", "--"]),
                  sub),
        st.builds("({})".format, sub),
        st.builds("{} AS {}".format, sub, st.sampled_from(["u8", "i16", "f32"])),
        st.builds(lambda f, args: f"{f}({', '.join(args)})",
                  st.sampled_from(["f", "min", "m.g", "CAST"]), st.lists(sub, max_size=3)),
        st.builds(lambda a, i: f"{a}[{', '.join(i)}]", sub,
                  st.lists(index_item, min_size=1, max_size=3)),
        st.builds("{}.{}".format, sub, st.sampled_from(["width", "x", "dtype"])),
    )


# Source text over the whole expression grammar, much of it deliberately odd.
EXPRESSION_SOURCE = st.recursive(LEAF_SOURCE, _extend_source, max_leaves=8)


BIN = {"or": 1, "and": 2, "|": 4, "^": 5, "&": 6, "<<": 7, ">>": 7, "+": 8, "-": 8,
       "*": 9, "/": 9, "//": 9, "%": 9}
CMP_LEVEL = 3
UNARY_LEVEL = 10
NOT_LEVEL = 2.5
ATOM_LEVEL = 99
PY_OPS = {"+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv,
          "//": operator.floordiv, "%": operator.mod, "&": operator.and_, "|": operator.or_,
          "^": operator.xor, "<<": operator.lshift, ">>": operator.rshift}
CMP_OPS = {"==": operator.eq, "!=": operator.ne, "<": operator.lt, ">": operator.gt,
           "<=": operator.le, ">=": operator.ge}

INTS = st.one_of(st.integers(-5, 5), st.integers(-300, 300), st.integers(-2**70, 2**70),
                 st.sampled_from([0, 1, 255, 256, 2**31, 2**63, -2**63]))
FLOATS = st.one_of(
    st.sampled_from([0.0, -0.0, 0.5, -1.5, 2.5, 1e300, -1e300, 1e-300, 3.0, 7.25]),
    st.floats(-1e6, 1e6, allow_nan=False, allow_infinity=False))


def _literals(floats, bools):
    options = [st.builds(lambda v: ("lit", v), INTS)]
    if floats:
        options.append(st.builds(lambda v: ("lit", v), FLOATS))
    if bools:
        options.append(st.sampled_from([("lit", True), ("lit", False)]))
    return st.one_of(*options)


def _comparison_chain(operands):
    def make(n):
        return st.tuples(st.lists(operands, min_size=n, max_size=n),
                         st.lists(st.sampled_from(list(CMP_OPS)), min_size=n - 1, max_size=n - 1)
                         ).map(lambda t: ("cmp", t[0], t[1]))
    return st.integers(2, 4).flatmap(make)


def expression_trees(ops=None, floats=True, bools=True, logic=True, comparisons=True):
    """Tuples ``("lit"|"un"|"bin"|"cmp", ...)`` that :func:`render` prints and :func:`evaluate` runs."""
    ops = ops or [o for o in BIN if o not in ("and", "or")]
    leaf = _literals(floats, bools)

    def extend(sub):
        choices = [st.builds(lambda o, left, right: ("bin", o, left, right),
                             st.sampled_from(ops), sub, sub),
                   st.builds(lambda o, x: ("un", o, x), st.sampled_from(["-", "~"]), sub)]
        if logic:
            choices += [st.builds(lambda o, left, right: ("bin", o, left, right),
                                  st.sampled_from(["and", "or"]), sub, sub),
                        st.builds(lambda x: ("un", "not", x), sub)]
        if comparisons:
            choices.append(_comparison_chain(sub))
        return st.one_of(*choices)
    return st.recursive(leaf, extend, max_leaves=10)


def layered_trees(arith_ops=None, floats=True):
    """Arithmetic leaves, comparison chains over them, and/or/not over those.

    Booleans never feed arithmetic, so Python and PixLang agree on every result.
    """
    arith = expression_trees(ops=arith_ops or ["+", "-", "*", "/", "//", "%", "&", "|", "^"],
                             floats=floats, bools=False, logic=False, comparisons=False)
    base = st.one_of(_comparison_chain(arith), arith)

    def extend(sub):
        return st.one_of(st.builds(lambda o, left, right: ("bin", o, left, right),
                                   st.sampled_from(["and", "or"]), sub, sub),
                         st.builds(lambda x: ("un", "not", x), sub))
    return st.recursive(base, extend, max_leaves=5)


def _negative(value):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and (value < 0 or (isinstance(value, float) and math.copysign(1, value) < 0)))


def level(tree):
    kind = tree[0]
    if kind == "lit":
        return UNARY_LEVEL if _negative(tree[1]) else ATOM_LEVEL
    if kind == "bin":
        return BIN[tree[1]]
    if kind == "cmp":
        return CMP_LEVEL
    return NOT_LEVEL if tree[1] == "not" else UNARY_LEVEL


def literal_text(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value) if isinstance(value, int) else repr(value)


def render(tree, parent=0, side=None):
    """PixLang text with the fewest parentheses Python's precedence needs."""
    kind = tree[0]
    if kind == "lit":
        text = literal_text(tree[1])
    elif kind == "un":
        inner = render(tree[2], NOT_LEVEL if tree[1] == "not" else UNARY_LEVEL)
        if tree[1] == "not":
            text = "not " + inner
        else:
            text = ("- " + inner) if tree[1] == "-" and inner.startswith("-") else tree[1] + inner
    elif kind == "bin":
        own = BIN[tree[1]]
        text = render(tree[2], own, "l") + " " + tree[1] + " " + render(tree[3], own, "r")
    else:
        parts = [render(tree[1][0], CMP_LEVEL + 0.5)]
        for op, operand in zip(tree[2], tree[1][1:]):
            parts += [op, render(operand, CMP_LEVEL + 0.5)]
        text = " ".join(parts)
    own = level(tree)
    needs = own < parent or (kind == "bin" and own == parent and side == "r")
    return "(" + text + ")" if needs else text


def render_full(tree):
    """The same tree with every operation parenthesised."""
    kind = tree[0]
    if kind == "lit":
        text = literal_text(tree[1])
        return "(" + text + ")" if level(tree) != ATOM_LEVEL else text
    if kind == "un":
        return "(" + (tree[1] + " " if tree[1] == "not" else tree[1]) + render_full(tree[2]) + ")"
    if kind == "bin":
        return "(" + render_full(tree[2]) + " " + tree[1] + " " + render_full(tree[3]) + ")"
    parts = [render_full(tree[1][0])]
    for op, operand in zip(tree[2], tree[1][1:]):
        parts += [op, render_full(operand)]
    return "(" + " ".join(parts) + ")"


def evaluate(tree):
    """The value Python gives the tree; raises what Python raises."""
    kind = tree[0]
    if kind == "lit":
        return tree[1]
    if kind == "un":
        value = evaluate(tree[2])
        return (not value) if tree[1] == "not" else (-value if tree[1] == "-" else ~value)
    if kind == "bin":
        if tree[1] == "and":
            left = evaluate(tree[2])
            return left if not left else evaluate(tree[3])
        if tree[1] == "or":
            left = evaluate(tree[2])
            return left if left else evaluate(tree[3])
        return PY_OPS[tree[1]](evaluate(tree[2]), evaluate(tree[3]))
    left = evaluate(tree[1][0])
    result = True
    for op, operand in zip(tree[2], tree[1][1:]):
        right = evaluate(operand)
        result = CMP_OPS[op](left, right)
        if not result:
            break
        left = right
    return result


IMAGE_DTYPES = ("uint8", "uint16", "int16", "int32", "float32", "float64", "bool")
EDGE_FLOATS = (0.0, 1.0, 0.5, 255.0, -1.0, 1e-30, 3e38, float("nan"), float("inf"), float("-inf"))


def edge_image(rng, dtype, shape, edges=True):
    """Random image of *dtype* mixing full-range values with the ones that break saturating casts.

    Integer images get 0 and the type's maximum, float images also NaN, infinities, values
    above 1 (the 0 to 255 convention) and negatives.
    """
    dtype = np.dtype(dtype)
    if dtype == np.bool_:
        return rng.integers(0, 2, shape).astype(bool)
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        image = rng.integers(0, info.max, shape, dtype=dtype, endpoint=True)
        pool = np.array([0, info.max, info.max - 1, 1], dtype=dtype)
    else:
        scale = rng.choice([1.0, 255.0])
        image = (rng.random(shape) * scale).astype(dtype)
        pool = np.array(EDGE_FLOATS, dtype=dtype)
    if edges and image.size:
        flat = image.reshape(-1)
        picks = rng.integers(0, flat.size, max(1, flat.size // 8))
        flat[picks] = rng.choice(pool, picks.size)
    return image


@st.composite
def blend_cases(draw, same_size=None):
    """(current, saved, alpha) for the commands that mix two images; shapes, depths and sizes vary.

    The layer is another size about one time in four, which takes the resize path.
    """
    rng = np.random.default_rng(draw(st.integers(0, 2**32 - 1)))
    height = draw(st.integers(1, 9))
    width = draw(st.integers(1, 9))
    channels = draw(st.sampled_from([None, 3, 4]))
    layer_channels = draw(st.sampled_from([None, 3, 4]))
    resized = draw(st.booleans() if same_size is None else st.just(not same_size))
    layer_height = draw(st.integers(1, 9)) if resized else height
    layer_width = draw(st.integers(1, 9)) if resized else width

    def shape(h, w, c):
        return (h, w) if c is None else (h, w, c)

    current = edge_image(rng, draw(st.sampled_from(IMAGE_DTYPES)), shape(height, width, channels))
    saved = edge_image(rng, draw(st.sampled_from(IMAGE_DTYPES)), shape(layer_height, layer_width, layer_channels))
    alpha = draw(st.sampled_from([0.0, 0.25, 0.5, 1.0, 0.3333333, 1.5, -0.5]))
    return current, saved, alpha
