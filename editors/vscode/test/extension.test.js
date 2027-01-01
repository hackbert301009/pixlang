"use strict";
// extension.js against a stand-in for the `vscode` module: the wiring, not VS Code itself.
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const Module = require("node:module");

class Range { constructor(sl, sc, el, ec) { Object.assign(this, { sl, sc, el, ec }); } }
class Diagnostic { constructor(range, message, severity) { Object.assign(this, { range, message, severity }); } }
class CompletionItem { constructor(label, kind) { Object.assign(this, { label, kind }); } }
class Hover { constructor(contents, range) { Object.assign(this, { contents, range }); } }
class MarkdownString { constructor(value) { this.value = value; } }

function makeVscode(settings, docs) {
  const registered = { hover: null, completion: null, commands: {} };
  const diagnostics = new Map();
  const messages = [];
  const listeners = {};
  const on = (name) => (fn) => { (listeners[name] = listeners[name] || []).push(fn); return { dispose() {} }; };
  const vscode = {
    Range, Diagnostic, CompletionItem, Hover, MarkdownString,
    CompletionItemKind: { Function: 1, Keyword: 2, Property: 3, EnumMember: 4, Variable: 5 },
    DiagnosticSeverity: { Error: 0, Warning: 1, Information: 2 },
    window: {
      createOutputChannel: () => ({ appendLine() {}, dispose() {} }),
      showInformationMessage: (text) => messages.push(text),
      activeTextEditor: null,
    },
    languages: {
      createDiagnosticCollection: () => ({
        set: (uri, list) => diagnostics.set(uri.toString(), list),
        delete: (uri) => diagnostics.delete(uri.toString()),
        clear: () => diagnostics.clear(), dispose() {},
      }),
      registerHoverProvider: (_, provider) => { registered.hover = provider; return { dispose() {} }; },
      registerCompletionItemProvider: (_, provider) => { registered.completion = provider; return { dispose() {} }; },
    },
    commands: { registerCommand: (name, fn) => { registered.commands[name] = fn; return { dispose() {} }; } },
    workspace: {
      isTrusted: true,
      textDocuments: docs,
      getConfiguration: () => ({ get: (key) => settings[key] }),
      onDidOpenTextDocument: on("open"), onDidSaveTextDocument: on("save"),
      onDidCloseTextDocument: on("close"), onDidGrantWorkspaceTrust: on("trust"),
      onDidChangeConfiguration: on("config"),
    },
  };
  return { vscode, registered, diagnostics, messages, listeners };
}

function document(file, text) {
  const lines = text.split("\n");
  return {
    languageId: "pixlang", uri: { scheme: "file", fsPath: file, toString: () => "file://" + file },
    lineCount: lines.length, lineAt: (i) => ({ text: lines[i] }),
  };
}

function loadExtension(vscode) {
  const original = Module._load;
  Module._load = function (request, ...rest) {
    return request === "vscode" ? vscode : original.call(this, request, ...rest);
  };
  const file = require.resolve("../extension.js");
  delete require.cache[file];
  try { return require(file); } finally { Module._load = original; }
}

const subscriptions = [];
const eventually = async (check) => {
  for (let i = 0; i < 100; i++) { if (check()) return; await new Promise((r) => setTimeout(r, 20)); }
  assert.ok(check(), "timed out");
};

test("hover and completion providers answer from the data", () => {
  const doc = document("/w/a.pxl", "CALIPER 1 2 3 4 ");
  const env = makeVscode({ path: "pixlang", "lint.enabled": false }, [doc]);
  loadExtension(env.vscode).activate({ subscriptions });
  const hover = env.registered.hover.provideHover(doc, { line: 0, character: 2 });
  assert.match(hover.contents.value, /CALIPER/);
  const items = env.registered.completion.provideCompletionItems(doc, { line: 0, character: 16 });
  assert.ok(items.some((i) => i.label === "polarity=" && i.kind === 3));
  assert.equal(items[0].range.sc, 16);
});

test("lint findings from the executable become diagnostics, once per save", { skip: process.platform === "win32" }, async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "pixlang-ext-"));
  const exe = path.join(dir, "fake-pixlang");
  fs.writeFileSync(exe, `#!/bin/sh\necho '{"file":"x","diagnostics":[{"code":"PX005","severity":"error","message":"undefined","line":1,"col":6,"file":null}]}'\nexit 1\n`, { mode: 0o755 });
  const doc = document(path.join(dir, "a.pxl"), "BLUR $w");
  const env = makeVscode({ path: exe, "lint.enabled": true }, [doc]);
  loadExtension(env.vscode).activate({ subscriptions });
  await eventually(() => env.diagnostics.has(doc.uri.toString()));
  const [found] = env.diagnostics.get(doc.uri.toString());
  assert.equal(found.message, "undefined");
  assert.equal(found.code, "PX005");
  assert.deepEqual([found.range.sl, found.range.sc, found.range.ec], [0, 5, 7]);
});

test("a missing executable gives one friendly message and no diagnostics", async () => {
  const doc = document("/w/a.pxl", "BLUR 3");
  const env = makeVscode({ path: "/nonexistent/pixlang", "lint.enabled": true }, [doc]);
  loadExtension(env.vscode).activate({ subscriptions });
  await eventually(() => env.messages.length === 1);
  for (const save of env.listeners.save) save(doc);
  await new Promise((r) => setTimeout(r, 100));
  assert.equal(env.messages.length, 1);
  assert.match(env.messages[0], /pixlang\.path/);
  assert.equal(env.diagnostics.size, 0);
});

test("an untrusted workspace is not linted", async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "pixlang-ext-"));
  const marker = path.join(dir, "ran");
  const exe = path.join(dir, "fake-pixlang");
  fs.writeFileSync(exe, `#!/bin/sh\ntouch ${marker}\n`, { mode: 0o755 });
  const doc = document(path.join(dir, "a.pxl"), "BLUR 3");
  const env = makeVscode({ path: exe, "lint.enabled": true }, [doc]);
  env.vscode.workspace.isTrusted = false;
  loadExtension(env.vscode).activate({ subscriptions });
  await new Promise((r) => setTimeout(r, 200));
  assert.equal(fs.existsSync(marker), false);
});

function fakeExecutable(dir, body) {
  const exe = path.join(dir, "fake-pixlang");
  fs.writeFileSync(exe, `#!/bin/sh\n${body}\n`, { mode: 0o755 });
  return exe;
}

test("the spawned command line always carries --no-plugins", { skip: process.platform === "win32" }, async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "pixlang-ext-"));
  const record = path.join(dir, "argv");
  const exe = fakeExecutable(dir, `echo "$@" > ${record}\necho '{"diagnostics":[]}'`);
  const doc = document(path.join(dir, "a.pxl"), "BLUR 3");
  const env = makeVscode({ path: exe, "lint.enabled": true }, [doc]);
  loadExtension(env.vscode).activate({ subscriptions });
  await eventually(() => fs.existsSync(record));
  assert.match(fs.readFileSync(record, "utf8"), /^lint .*a\.pxl --format json --no-plugins\s*$/);
});

for (const [name, json] of [
  ["null", "null"], ["a number", "7"], ["an array", "[1,2]"], ["a string", '"x"'],
  ["no diagnostics", "{}"], ["diagnostics of the wrong type", '{"diagnostics":{"length":3}}'],
  ["entries of the wrong type", '{"diagnostics":[null,1,"x",{"message":5}]}'],
]) {
  test(`a report that is ${name} does not break the extension`, { skip: process.platform === "win32" }, async () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), "pixlang-ext-"));
    const exe = fakeExecutable(dir, `echo '${json}'`);
    const doc = document(path.join(dir, "a.pxl"), "BLUR 3");
    const env = makeVscode({ path: exe, "lint.enabled": true }, [doc]);
    const unhandled = [];
    const onError = (e) => unhandled.push(e);
    process.on("uncaughtException", onError);
    loadExtension(env.vscode).activate({ subscriptions });
    await new Promise((r) => setTimeout(r, 400));
    process.off("uncaughtException", onError);
    assert.deepEqual(unhandled, []);
    const shown = env.diagnostics.get(doc.uri.toString()) || [];
    assert.equal(shown.length, 0);
  });
}

test("thousands of findings are capped", { skip: process.platform === "win32" }, async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "pixlang-ext-"));
  const many = JSON.stringify({ diagnostics: Array.from({ length: 20000 }, () => ({ code: "PX1", severity: "error", message: "m", line: 1, col: 0 })) });
  fs.writeFileSync(path.join(dir, "report.json"), many);
  const exe = fakeExecutable(dir, `cat ${path.join(dir, "report.json")}`);
  const doc = document(path.join(dir, "a.pxl"), "BLUR 3");
  const env = makeVscode({ path: exe, "lint.enabled": true }, [doc]);
  loadExtension(env.vscode).activate({ subscriptions });
  await eventually(() => env.diagnostics.has(doc.uri.toString()));
  assert.equal(env.diagnostics.get(doc.uri.toString()).length, 5000);
});

test("a bare executable name that is not on PATH gives the friendly message", async () => {
  const doc = document("/w/a.pxl", "BLUR 3");
  const env = makeVscode({ path: "definitely-not-installed-pixlang", "lint.enabled": true }, [doc]);
  loadExtension(env.vscode).activate({ subscriptions });
  await eventually(() => env.messages.length === 1);
  assert.match(env.messages[0], /definitely-not-installed-pixlang/);
});
