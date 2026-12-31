// Run by tests/test_editor_named_arguments.py: how the editor reads the arguments of a call.
import assert from "node:assert/strict";
import { pathToFileURL } from "node:url";

const { splitTokens, splitArguments, joinContinuations, freeParameters, parseParameters,
  argumentAt, parameterFor, signatureLabel } =
  await import(pathToFileURL(process.argv[2]).href);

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

const at = (text, offset = text.length) => {
  const r = argumentAt(text, offset);
  return r && { kind: r.kind, name: r.name, position: r.position, word: r.span && r.span.text };
};
assert.equal(at("CALIPER 1", 3).kind, "command");
assert.equal(at("CALIPER", 7).kind, "command");
assert.equal(at("  CALIPER 1 2", 1), null);
assert.deepEqual(at("CALIPER "), { kind: "slot", name: null, position: 0, word: null });
assert.deepEqual(at("CALIPER 1 2 "), { kind: "slot", name: null, position: 2, word: null });
assert.deepEqual(at("CALIPER 1 2"), { kind: "argument", name: null, position: 1, word: "2" });
assert.deepEqual(at("CALIPER 1 2", 8), { kind: "argument", name: null, position: 0, word: "1" });
assert.deepEqual(at("CALIPER 1 polarity=any", 14),
  { kind: "argument", name: "polarity", position: 1, word: "polarity=any" });
assert.deepEqual(at("CALIPER polarity=any 5"), { kind: "argument", name: null, position: 0, word: "5" });
assert.deepEqual(at('SAVE "my out.png" 3', 9), { kind: "argument", name: null, position: 0, word: '"my out.png"' });
assert.deepEqual(at("RESIZE ($w / 2) 5", 10), { kind: "argument", name: null, position: 0, word: "($w / 2)" });
assert.deepEqual(at("THRESHOLD x==3"), { kind: "argument", name: null, position: 0, word: "x==3" });
assert.equal(at("BLUR 3  # smooth ", 15), null);
assert.deepEqual(at("BLUR 3  # smooth", 7), { kind: "slot", name: null, position: 1, word: null });

const sum = { name: "SUM", params: [{ name: "a" }, { name: "rest…" }] };
assert.equal(parameterFor(caliper, { name: null, position: 1 }).param.name, "y");
assert.equal(parameterFor(caliper, { name: "polarity", position: 0 }).index, 5);
assert.equal(parameterFor(caliper, { name: "nope", position: 0 }), null);
assert.equal(parameterFor(caliper, { name: null, position: 7 }), null);
assert.equal(parameterFor(sum, { name: null, position: 4 }).param.name, "rest…");

assert.equal(signatureLabel({ name: "x", optional: false }), "<x>");
assert.equal(signatureLabel({ name: "mode", optional: true, default: '"binary"' }), '[mode="binary"]');
assert.equal(signatureLabel({ name: "search_x", optional: true, default: null }), "[search_x]");
