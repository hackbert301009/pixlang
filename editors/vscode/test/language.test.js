"use strict";
// Plain node, no packages: hover, completion and lint ranges are pure functions of the committed data.
const test = require("node:test");
const assert = require("node:assert/strict");
const path = require("node:path");

const data = require(path.join(__dirname, "..", "data", "commands.json"));
const { createLanguage, diagnosticsFromReport } = require("../lib/language");
const { statementAt, positionOf } = require("../lib/call-context");

const language = createLanguage(data);
const labels = (result) => result.items.map((i) => i.label);

test("hovering a command shows its usage, summary and parameter help", () => {
  const hover = language.hover(["CALIPER 20 10 200 60 h any 20 1.5 2"], 0, 3);
  assert.deepEqual([hover.start, hover.end], [{ line: 0, character: 0 }, { line: 0, character: 7 }]);
  assert.match(hover.markdown, /^```pixlang\nCALIPER /);
  assert.match(hover.markdown, /\*\*Parameters\*\*/);
  assert.match(hover.markdown, /`x` \*\(int, px\)\* — left edge of the search rectangle\./);
  assert.match(hover.markdown, /one of `strongest`, `outer`, `first`, `last`/);
});

test("hovering an argument explains that parameter by position or by name", () => {
  const byPosition = language.hover(["CALIPER 20 10 200 60 h"], 0, 12);
  assert.match(byPosition.markdown, /`y` \*\(int, px\)\*/);
  const byName = language.hover(["CALIPER 20 10 200 60 polarity=any"], 0, 26);
  assert.match(byName.markdown, /`polarity`/);
  assert.match(byName.markdown, /`dark_to_bright`/);
  assert.deepEqual(byName.start, { line: 0, character: 21 });
});

test("hover is empty on comments, strings, unknown words and keywords", () => {
  assert.equal(language.hover(["BLUR 3  # CALIPER"], 0, 12), null);
  assert.equal(language.hover(["IF x > 1"], 0, 1), null);
  assert.equal(language.hover(["NOT_A_COMMAND 3"], 0, 2), null);
});

test("a call continued over lines still hovers its arguments", () => {
  const lines = ["CALIPER 20 10 200 60 \\", "    polarity=any"];
  const hover = language.hover(lines, 1, 6);
  assert.match(hover.markdown, /`polarity`/);
  assert.deepEqual(hover.start, { line: 1, character: 4 });
});

test("a line start completes command names and block keywords", () => {
  const result = language.complete(["GRAY"], 0, 4);
  assert.equal(result.length, 4);
  assert.ok(labels(result).includes("GRAYSCALE"));
  assert.ok(labels(result).includes("ENDIF"));
  assert.ok(!labels(result).includes("polarity="));
  const registered = new Set(labels(result));
  for (const command of data.commands) assert.ok(registered.has(command.name), command.name);
});

test("after a command word the free parameters complete as name=", () => {
  const result = language.complete(["CALIPER 20 10 200 60 "], 0, 21);
  const names = labels(result).filter((l) => l.endsWith("="));
  assert.deepEqual(names, ["direction=", "polarity=", "threshold=", "sigma=", "min_edges=", "edges="]);
  assert.ok(!names.includes("x="));
  assert.ok(labels(result).includes("h"), "the next positional parameter offers its choices");
});

test("a name already given is not offered again", () => {
  const result = language.complete(["CALIPER 20 10 200 60 polarity=any "], 0, 34);
  assert.ok(!labels(result).includes("polarity="));
  assert.ok(labels(result).includes("min_edges="));
});

test("after name= the choices of that parameter complete", () => {
  const result = language.complete(["CALIPER 1 2 3 4 polarity="], 0, 25);
  assert.deepEqual(labels(result), ["any", "dark_to_bright", "bright_to_dark"]);
  assert.equal(result.length, 0);
  const partial = language.complete(["CALIPER 1 2 3 4 polarity=da"], 0, 27);
  assert.equal(partial.length, 2);
});

test("a dollar sign completes variables the file and its commands define", () => {
  const lines = ["SET width 640", "CALIPER 1 2 3 4", "BLUR $w"];
  const result = language.complete(lines, 2, 7);
  assert.equal(result.length, 2);
  assert.ok(labels(result).includes("$width"));
  assert.ok(labels(result).includes("$cal_dist"));
  assert.ok(labels(result).includes("$ITER"));
});

test("nothing completes inside a comment or a string", () => {
  assert.deepEqual(language.complete(["BLUR 3 # GRAY"], 0, 13).items, []);
  assert.deepEqual(language.complete(['SAVE "out/GRAY'], 0, 14).items, []);
});

test("lint findings become ranges over the line or the word at the column", () => {
  const lines = ["LOAD \"a.png\"", "    RESIZE $w $h"];
  const found = diagnosticsFromReport({ diagnostics: [
    { code: "PX005", severity: "error", message: "m", line: 2, col: 12, file: null },
    { code: "PX002", severity: "warning", message: "n", line: 0, col: 0, file: null },
    { code: "PX999", severity: "info", message: "o", line: 99, col: 0, file: null },
  ] }, lines);
  assert.deepEqual(found[0], { line: 1, start: 11, end: 13, severity: "error", code: "PX005", message: "m" });
  assert.deepEqual([found[1].line, found[1].start, found[1].end], [0, 0, 12]);
  assert.equal(found[2].line, 1);
  assert.equal(found[2].severity, "info");
});

test("statement offsets map back to lines", () => {
  const statement = statementAt(["A \\", "  B"], 1);
  assert.equal(statement.first, 0);
  assert.deepEqual(positionOf(statement, statement.offsetOf(1, 2)), { line: 1, character: 2 });
});
