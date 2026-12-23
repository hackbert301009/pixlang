"use strict";
// Needs the developer-only packages: `npm ci` in editors/vscode. Without them the test is skipped,
// because the extension itself has no runtime dependencies.
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");

const root = path.join(__dirname, "..");
let textmate, oniguruma;
try {
  textmate = require("vscode-textmate");
  oniguruma = require("vscode-oniguruma");
} catch (error) {
  if (error.code !== "MODULE_NOT_FOUND") throw error;
}

async function loadGrammar() {
  const wasm = fs.readFileSync(require.resolve("vscode-oniguruma/release/onig.wasm")).buffer;
  await oniguruma.loadWASM(wasm);
  const registry = new textmate.Registry({
    onigLib: Promise.resolve({
      createOnigScanner: (patterns) => new oniguruma.OnigScanner(patterns),
      createOnigString: (text) => new oniguruma.OnigString(text),
    }),
    loadGrammar: async (scope) => scope === "source.pixlang"
      ? textmate.parseRawGrammar(
        fs.readFileSync(path.join(root, "syntaxes", "pixlang.tmLanguage.json"), "utf8"),
        "pixlang.tmLanguage.json")
      : null,
  });
  return registry.loadGrammar("source.pixlang");
}

function tokenize(grammar, line) {
  const { tokens } = grammar.tokenizeLine(line, textmate.INITIAL);
  return tokens.map((t) => ({ text: line.slice(t.startIndex, t.endIndex), scopes: t.scopes }));
}

// A token of its own, or part of an unbroken run of tokens that carry the scope (a string or
// comment is several tokens: its quotes, escapes and text).
function hasScope(tokens, text, scope) {
  if (tokens.some((t) => t.text === text && t.scopes.includes(scope))) return true;
  const runs = [];
  let run = "";
  for (const t of tokens) {
    if (t.scopes.includes(scope)) run += t.text;
    else if (run) { runs.push(run); run = ""; }
  }
  if (run) runs.push(run);
  return runs.some((r) => r.includes(text));
}

test("every grammar case gets the scopes the table expects", { skip: !textmate }, async () => {
  const grammar = await loadGrammar();
  const cases = JSON.parse(fs.readFileSync(path.join(__dirname, "grammar-cases.json"), "utf8"));
  for (const { line, expect } of cases) {
    const tokens = tokenize(grammar, line);
    for (const [text, scope] of expect) {
      assert.ok(hasScope(tokens, text, `${scope}.pixlang`),
        `${line}: ${JSON.stringify(text)} should be ${scope} in ${JSON.stringify(tokens.map((t) => [t.text, t.scopes.slice(1)]))}`);
    }
  }
});

test("every command in the data is scoped as a function", { skip: !textmate }, async () => {
  const grammar = await loadGrammar();
  const { commands, keywords } = JSON.parse(
    fs.readFileSync(path.join(root, "data", "commands.json"), "utf8"));
  // LOAD_GLOB and SAVE_EACH are both reserved words and registered commands; the keyword wins
  for (const { name } of commands.filter((c) => !keywords.includes(c.name))) {
    const [first] = tokenize(grammar, `${name} 1`);
    assert.equal(first.text, name);
    assert.ok(first.scopes.includes("support.function.pixlang"), `${name}: ${first.scopes}`);
  }
});

test("an unterminated string ends at the line end", { skip: !textmate }, async () => {
  const grammar = await loadGrammar();
  const first = grammar.tokenizeLine('SAVE "oops', textmate.INITIAL);
  const second = grammar.tokenizeLine("BLUR 3", first.ruleStack);
  assert.ok(second.tokens[0].scopes.includes("support.function.pixlang"));
});
