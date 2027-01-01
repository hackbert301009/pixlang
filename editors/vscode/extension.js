"use strict";
// PixLang for VS Code. Highlighting and the language configuration are declarative (package.json);
// this file adds hover, completion and the diagnostics of `pixlang lint`. It needs no npm packages.

const vscode = require("vscode");
const path = require("node:path");
const { execFile } = require("node:child_process");

const data = require("./data/commands.json");
const { createLanguage, diagnosticsFromReport } = require("./lib/language");
const { resolveExecutable } = require("./lib/executable");
const { lintArguments, validateReport } = require("./lib/report");

const LANGUAGE_ID = "pixlang";
const LINT_TIMEOUT_MS = 30_000;
const LINT_OUTPUT_LIMIT = 8 * 1024 * 1024;
const NOT_FOUND_HINT = "Highlighting, hover and completion work without it. Install it with `pip install pixlang` "
  + "or set `pixlang.path`; problems from `pixlang lint` stay off until it is found.";

const COMPLETION_KINDS = {
  command: vscode.CompletionItemKind.Function,
  keyword: vscode.CompletionItemKind.Keyword,
  parameter: vscode.CompletionItemKind.Property,
  choice: vscode.CompletionItemKind.EnumMember,
  variable: vscode.CompletionItemKind.Variable,
};
const SEVERITIES = {
  error: vscode.DiagnosticSeverity.Error,
  warning: vscode.DiagnosticSeverity.Warning,
  info: vscode.DiagnosticSeverity.Information,
};

const language = createLanguage(data);

function documentLines(document) {
  const lines = [];
  for (let i = 0; i < document.lineCount; i++) lines.push(document.lineAt(i).text);
  return lines;
}

function markdown(text) {
  const md = new vscode.MarkdownString(text);
  md.isTrusted = false;
  return md;
}

const hoverProvider = {
  provideHover(document, position) {
    const found = language.hover(documentLines(document), position.line, position.character);
    if (!found) return null;
    const range = new vscode.Range(found.start.line, found.start.character, found.end.line, found.end.character);
    return new vscode.Hover(markdown(found.markdown), range);
  },
};

const completionProvider = {
  provideCompletionItems(document, position) {
    const { items, length } = language.complete(documentLines(document), position.line, position.character);
    const range = new vscode.Range(position.line, position.character - length, position.line, position.character);
    return items.map((item) => {
      const out = new vscode.CompletionItem(item.label, COMPLETION_KINDS[item.kind]);
      out.insertText = item.insertText;
      out.range = range;
      out.detail = item.detail;
      if (item.documentation) out.documentation = markdown(item.documentation);
      if (item.sortText) out.sortText = item.sortText;
      if (item.kind === "parameter") out.command = { command: "editor.action.triggerSuggest", title: "Suggest values" };
      return out;
    });
  },
};

function activate(context) {
  const output = vscode.window.createOutputChannel("PixLang");
  const diagnostics = vscode.languages.createDiagnosticCollection(LANGUAGE_ID);
  const latest = new Map();
  let notFoundShown = false;
  let executableMissing = false;

  const selector = { language: LANGUAGE_ID };
  context.subscriptions.push(
    output, diagnostics,
    vscode.languages.registerHoverProvider(selector, hoverProvider),
    vscode.languages.registerCompletionItemProvider(selector, completionProvider, "=", "$"));

  function settings() {
    const config = vscode.workspace.getConfiguration("pixlang");
    return { executable: config.get("path") || "pixlang", enabled: config.get("lint.enabled") !== false };
  }

  function showReport(document, findings) {
    const found = diagnosticsFromReport({ diagnostics: findings }, documentLines(document)).map((d) => {
      const diagnostic = new vscode.Diagnostic(new vscode.Range(d.line, d.start, d.line, d.end), d.message, SEVERITIES[d.severity]);
      diagnostic.code = d.code;
      diagnostic.source = "pixlang";
      return diagnostic;
    });
    diagnostics.set(document.uri, found);
  }

  function reportMissing(executable) {
    executableMissing = true;
    diagnostics.clear();
    if (notFoundShown) return;
    notFoundShown = true;
    vscode.window.showInformationMessage(`PixLang: could not run "${executable}". ${NOT_FOUND_HINT}`);
  }

  function lint(document) {
    const { executable: configured, enabled } = settings();
    if (document.languageId !== LANGUAGE_ID || document.uri.scheme !== "file") return;
    if (!enabled || !vscode.workspace.isTrusted || executableMissing) return;
    const executable = resolveExecutable(configured, process.env, process.platform);
    if (executable === null) return reportMissing(configured);
    const stamp = (latest.get(document.uri.toString()) || 0) + 1;
    latest.set(document.uri.toString(), stamp);
    execFile(executable, lintArguments(document.uri.fsPath), {
      cwd: path.dirname(document.uri.fsPath), timeout: LINT_TIMEOUT_MS, maxBuffer: LINT_OUTPUT_LIMIT, windowsHide: true,
    }, (error, stdout, stderr) => {
      if (latest.get(document.uri.toString()) !== stamp) return;
      if (error && error.code === "ENOENT") return reportMissing(configured);
      let report;
      try {
        report = JSON.parse(stdout);
      } catch (parseError) {
        output.appendLine(`pixlang lint ${document.uri.fsPath} gave no report: ${(stderr || String(error || parseError)).trim()}`);
        return;
      }
      const findings = validateReport(report);
      if (findings === null) {
        output.appendLine(`pixlang lint ${document.uri.fsPath} gave a report of an unexpected shape; ignored`);
        return;
      }
      showReport(document, findings);
    });
  }

  const lintOpenDocuments = () => vscode.workspace.textDocuments.forEach(lint);

  context.subscriptions.push(
    vscode.workspace.onDidOpenTextDocument(lint),
    vscode.workspace.onDidSaveTextDocument(lint),
    vscode.workspace.onDidCloseTextDocument((document) => {
      latest.delete(document.uri.toString());
      diagnostics.delete(document.uri);
    }),
    vscode.workspace.onDidGrantWorkspaceTrust(lintOpenDocuments),
    vscode.workspace.onDidChangeConfiguration((event) => {
      if (!event.affectsConfiguration("pixlang")) return;
      executableMissing = false;
      notFoundShown = false;
      diagnostics.clear();
      lintOpenDocuments();
    }),
    vscode.commands.registerCommand("pixlang.lint", () => {
      const editor = vscode.window.activeTextEditor;
      if (!editor || editor.document.languageId !== LANGUAGE_ID) return;
      executableMissing = false;
      lint(editor.document);
    }));

  lintOpenDocuments();
}

function deactivate() {}

module.exports = { activate, deactivate };
