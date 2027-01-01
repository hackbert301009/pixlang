"use strict";
// What the extension passes to `pixlang lint` and how it reads the answer. The report is output of
// a program that runs on files from a cloned project, so its shape is checked before use.

const SEVERITIES = new Set(["error", "warning", "info"]);
const MAX_DIAGNOSTICS = 5000;
const MAX_MESSAGE = 4000;
const MAX_CODE = 32;

// The extension must never cause a plugin to run: a `<pipeline>.plugins.py` or a plugin directory
// of a project the user merely opened is code. Findings from unknown plugin commands then come
// back as the linter's PX011 warning that names the file.
function lintArguments(file) {
  return ["lint", file, "--format", "json", "--no-plugins"];
}

const isRecord = (value) => value !== null && typeof value === "object" && !Array.isArray(value);
const whole = (value, fallback, min) => (Number.isSafeInteger(value) && value >= min ? value : fallback);

function cleanDiagnostic(raw) {
  if (!isRecord(raw) || typeof raw.message !== "string") return null;
  return {
    code: typeof raw.code === "string" ? raw.code.slice(0, MAX_CODE) : "",
    severity: SEVERITIES.has(raw.severity) ? raw.severity : "warning",
    message: raw.message.slice(0, MAX_MESSAGE),
    line: whole(raw.line, 1, 1),
    col: whole(raw.col, 0, 0),
    file: typeof raw.file === "string" ? raw.file.slice(0, MAX_MESSAGE) : null,
  };
}

/** The findings of a parsed `lint --format json` report, or null when it is not one. */
function validateReport(report) {
  if (!isRecord(report) || !Array.isArray(report.diagnostics)) return null;
  const found = [];
  for (const raw of report.diagnostics) {
    if (found.length >= MAX_DIAGNOSTICS) break;
    const clean = cleanDiagnostic(raw);
    if (clean) found.push(clean);
  }
  return found;
}

module.exports = { lintArguments, validateReport, MAX_DIAGNOSTICS };
