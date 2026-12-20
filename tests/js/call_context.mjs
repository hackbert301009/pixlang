// Run by tests/test_editor_named_arguments.py: how the editor reads the arguments of a call.
import assert from "node:assert/strict";

const { splitTokens, splitArguments, joinContinuations, freeParameters, parseParameters } =
  await import(process.argv[2]);

assert.deepEqual(splitTokens('RESIZE 10 20'), ["RESIZE", "10", "20"]);
assert.deepEqual(splitTokens('SAVE "my out.png"'), ["SAVE", '"my out.png"']);
assert.deepEqual(splitTokens('RESIZE ($w / 2) h=($h + 1)'), ["RESIZE", "($w / 2)", "h=($h + 1)"]);
assert.deepEqual(splitTokens('BLUR 3  # smooth'), ["BLUR", "3"]);
assert.deepEqual(splitTokens('SAVE "a\\"b"'), ["SAVE", '"a\\"b"']);

const words = (text) => splitArguments(splitTokens(text).slice(1));
assert.deepEqual(words("CALIPER 1 2 polarity=any min_edges=0"),
  { positional: ["1", "2"], named: { polarity: "any", min_edges: "0" } });
assert.deepEqual(words("THRESHOLD x==3"), { positional: ["x==3"], named: {} });
assert.deepEqual(words('SAVE path="o.png"'), { positional: [], named: { path: '"o.png"' } });
assert.deepEqual(words("RESIZE w=($a == 2)"), { positional: [], named: { w: "($a == 2)" } });

assert.deepEqual(joinContinuations(["CALIPER 1 2 \\", "   min_edges=0", "BLUR 3"]),
  ["CALIPER 1 2     min_edges=0", "BLUR 3"]);

const caliper = { name: "CALIPER", params: [
  { name: "x" }, { name: "y" }, { name: "w" }, { name: "h" },
  { name: "direction" }, { name: "polarity" }, { name: "min_edges" }] };
const free = (before) => freeParameters(caliper, before).map(p => p.name);
assert.deepEqual(free("CALIPER "), ["x", "y", "w", "h", "direction", "polarity", "min_edges"]);
assert.deepEqual(free("CALIPER 1 2 3 4 "), ["direction", "polarity", "min_edges"]);
assert.deepEqual(free("CALIPER 1 2 3 4 polarity=any "), ["direction", "min_edges"]);
assert.deepEqual(free("CALIPER x=1 "), ["y", "w", "h", "direction", "polarity", "min_edges"]);
assert.deepEqual(freeParameters({ name: "SUM", params: [{ name: "a" }, { name: "rest…" }] }, "SUM 1 ")
  .map(p => p.name), []);

assert.deepEqual(parseParameters("cols, rows=4"), [
  { name: "cols", type: "", optional: false, default: null },
  { name: "rows", type: "", optional: true, default: "4" }]);
assert.deepEqual(parseParameters("a, b = 2 * (3 + 1), c=\"x, y\"").map(p => [p.name, p.default]),
  [["a", null], ["b", "2 * (3 + 1)"], ["c", '"x, y"']]);
assert.deepEqual(parseParameters("$a, $b"), [
  { name: "a", type: "", optional: false, default: null },
  { name: "b", type: "", optional: false, default: null }]);
assert.deepEqual(parseParameters(""), []);
