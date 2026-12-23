"use strict";
// Hover text, completion items and lint ranges as plain data. Nothing here touches the `vscode`
// module, so it runs under plain node in the tests; extension.js turns the results into VS Code objects.

const { scan, argumentAt, parameterFor, freeParameters, statementAt, positionOf } = require("./call-context");

const BUILTIN_VARIABLES = ["ITER", "ITER1"];
const STATEMENT_START = /^\s*[A-Za-z_]*$/;
const WORD_AT_END = /(\$?[A-Za-z_]\w*)$/;
const NAMED_VALUE_AT_END = /(?:^|\s)([a-z_]\w*)=([^\s"]*)$/;

function parameterMarkdown(param) {
  const facts = [param.type, param.unit].filter(Boolean).join(", ");
  const head = "`" + param.name + "`" + (facts ? ` *(${facts})*` : "");
  const extras = [];
  if (param.default != null) extras.push(`default \`${param.default}\``);
  if (param.choices.length) extras.push("one of " + param.choices.map((c) => "`" + c + "`").join(", "));
  const text = [param.doc, ...extras.map((e) => e + ".")].filter(Boolean).join(" ");
  return text ? `${head} — ${text}` : head;
}

function commandMarkdown(command) {
  const lines = ["```pixlang", command.usage, "```"];
  if (command.summary) lines.push(command.summary);
  const documented = command.params.filter((p) => p.doc || p.choices.length || p.unit);
  if (documented.length) lines.push("", "**Parameters**", ...documented.map((p) => "- " + parameterMarkdown(p)));
  lines.push("", `*${command.category}*`);
  return lines.join("\n");
}

function createLanguage(data) {
  const commands = new Map(data.commands.map((c) => [c.name, c]));
  const statementKeywords = data.keywords.filter((k) => /^[A-Z]/.test(k) && !commands.has(k));

  function hover(lines, line, character) {
    const statement = statementAt(lines, line);
    const offset = statement.offsetOf(line, character);
    const at = argumentAt(statement.text, offset);
    if (!at || !at.span) return null;
    const first = scan(statement.text).spans[0];
    const command = commands.get(first.text);
    if (!command) return null;
    let markdown;
    if (at.kind === "command") {
      markdown = commandMarkdown(command);
    } else {
      const param = parameterFor(command, at);
      if (!param) return null;
      markdown = `**${command.name}** argument\n\n${parameterMarkdown(param)}`;
    }
    return { start: positionOf(statement, at.span.start), end: positionOf(statement, at.span.end), markdown };
  }

  function variableNames(lines) {
    const names = new Set(BUILTIN_VARIABLES);
    for (const line of lines) {
      const declared = /^\s*(?:SET|FOR|GLOBAL|ALLOC|BUF)\s+([A-Za-z_]\w*)/.exec(line);
      if (declared) names.add(declared[1]);
      const word = /^\s*([A-Z][A-Z0-9_]*)\b/.exec(line);
      const command = word && commands.get(word[1]);
      if (command) for (const name of command.defines) if (!name.includes("{")) names.add(name);
    }
    return [...names].sort();
  }

  function choiceItems(param, command) {
    return param.choices.map((choice) => ({
      label: choice, kind: "choice", insertText: choice,
      detail: `${command.name} ${param.name}`, documentation: parameterMarkdown(param),
    }));
  }

  function complete(lines, line, character) {
    const statement = statementAt(lines, line);
    const offset = statement.offsetOf(line, character);
    const before = statement.text.slice(0, offset);
    const { spans, comment, quoted } = scan(before);
    if (comment !== null || quoted) return { items: [], length: 0 };

    const typed = WORD_AT_END.exec(before);
    const length = typed ? typed[1].length : 0;

    if (STATEMENT_START.test(before)) {
      const items = [...commands.values()].map((c) => ({
        label: c.name, kind: "command", insertText: c.name, detail: c.category,
        documentation: commandMarkdown(c), sortText: "1" + c.name,
      }));
      for (const name of statementKeywords) {
        items.push({ label: name, kind: "keyword", insertText: name, detail: "keyword", sortText: "0" + name });
      }
      return { items, length };
    }

    if (typed && typed[1].startsWith("$")) {
      return { items: variableNames(lines).map((name) => ({
        label: "$" + name, kind: "variable", insertText: "$" + name, detail: "variable" })), length };
    }

    const command = spans.length ? commands.get(spans[0].text) : null;
    if (!command) return { items: [], length: 0 };

    const named = NAMED_VALUE_AT_END.exec(before);
    if (named) {
      const param = command.params.find((p) => p.name === named[1]);
      return { items: param ? choiceItems(param, command) : [], length: named[2].length };
    }

    const given = typed ? before.slice(0, before.length - length) : before;
    const items = freeParameters(command, given).map((param) => ({
      label: param.name + "=", kind: "parameter", insertText: param.name + "=",
      detail: [param.type, param.unit].filter(Boolean).join(", ") || "argument",
      documentation: parameterMarkdown(param), sortText: "1" + param.name,
    }));
    const at = argumentAt(given + " ", given.length + 1);
    const next = at && parameterFor(command, { ...at, kind: "slot", name: null });
    if (next && !next.name.endsWith("…")) items.push(...choiceItems(next, command).map((i) => ({ ...i, sortText: "0" + i.label })));
    return { items, length };
  }

  return { hover, complete, commands };
}

const SEVERITIES = { error: "error", warning: "warning", info: "info" };

/**
 * Lint report -> diagnostics with zero-based ranges. A finding without a column covers the
 * line's text; one with a column covers the word that starts there.
 */
function diagnosticsFromReport(report, lines) {
  return report.diagnostics.map((d) => {
    const line = Math.min(Math.max(d.line, 1), Math.max(lines.length, 1)) - 1;
    const text = lines[line] || "";
    let start, end;
    if (d.col > 0 && d.col - 1 < text.length) {
      start = d.col - 1;
      const word = /^\S+/.exec(text.slice(start));
      end = start + (word ? word[0].length : 1);
    } else {
      start = text.length - text.trimStart().length;
      end = text.trimEnd().length;
      if (end <= start) { start = 0; end = text.length; }
    }
    return { line, start, end, severity: SEVERITIES[d.severity] || "warning", code: d.code, message: d.message };
  });
}

module.exports = { createLanguage, diagnosticsFromReport, parameterMarkdown, commandMarkdown };
