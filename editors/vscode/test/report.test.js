"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const { validateReport, lintArguments, MAX_DIAGNOSTICS } = require("../lib/report");

const good = { code: "PX005", severity: "error", message: "undefined", line: 1, col: 6, file: null };

test("the lint command line never lets plugins run", () => {
  const argv = lintArguments("/w/a.pxl");
  assert.ok(argv.includes("--no-plugins"));
  assert.deepEqual(argv.slice(0, 2), ["lint", "/w/a.pxl"]);
  assert.ok(argv.includes("--format") && argv.includes("json"));
});

test("a well-formed report passes through", () => {
  assert.deepEqual(validateReport({ file: "x", diagnostics: [good] }), [good]);
});

test("reports that are not objects with a diagnostics array are refused", () => {
  for (const bad of [null, undefined, 3, "text", true, [], [good], {}, { diagnostics: null }, { diagnostics: {} }, { diagnostics: "x" }]) {
    assert.equal(validateReport(bad), null, JSON.stringify(bad));
  }
});

test("entries of the wrong shape are dropped, the rest kept", () => {
  const report = { diagnostics: [null, 5, "x", [], good, { message: 3 }, { code: {}, message: "m" }] };
  assert.deepEqual(validateReport(report), [good, { code: "", severity: "warning", message: "m", line: 1, col: 0, file: null }]);
});

test("wrong field types fall back to safe values", () => {
  const [d] = validateReport({ diagnostics: [{ code: 7, severity: "catastrophe", message: "m", line: "3", col: -4 }] });
  assert.deepEqual(d, { code: "", severity: "warning", message: "m", line: 1, col: 0, file: null });
  const [e] = validateReport({ diagnostics: [{ message: "m", line: 1e308, col: NaN }] });
  assert.equal(e.line >= 1 && Number.isSafeInteger(e.line), true);
  assert.equal(e.col, 0);
});

test("a huge number of findings is capped", () => {
  const many = Array.from({ length: MAX_DIAGNOSTICS * 3 }, () => good);
  assert.equal(validateReport({ diagnostics: many }).length, MAX_DIAGNOSTICS);
});

test("a huge message is cut", () => {
  const [d] = validateReport({ diagnostics: [{ ...good, message: "x".repeat(1e6) }] });
  assert.ok(d.message.length <= 4100);
});

test("extra fields and prototype tricks are ignored", () => {
  const report = JSON.parse('{"diagnostics":[{"code":"PX1","severity":"error","message":"m","line":2,"col":1,"extra":{"a":1},"__proto__":{"polluted":true}}],"__proto__":{"x":1}}');
  const [d] = validateReport(report);
  assert.deepEqual(Object.keys(d).sort(), ["code", "col", "file", "line", "message", "severity"]);
  assert.equal({}.polluted, undefined);
});
