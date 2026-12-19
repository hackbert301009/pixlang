// pixlang/editor/static/js/results.js
// The Results tab: verdict, measurements and checks of the last run.

import { h, icon } from "./util.js";

const VALUE_DIGITS = 6;
const NO_CHECKS_WARNING = "No CHECK or ASSERT was evaluated — this PASS proves nothing.";

const VERDICTS = {
  PASS:  { cls: "pass", icon: "check-circle", label: "Pass" },
  FAIL:  { cls: "fail", icon: "x-circle", label: "Fail" },
  ERROR: { cls: "error", icon: "alert", label: "Error" },
};

export function formatValue(v) {
  if (v === null || v === undefined) return "n/a";
  if (typeof v === "number") return Number.isInteger(v) ? String(v) : String(Number(v.toPrecision(VALUE_DIGITS)));
  return String(v);
}

function plural(n, word) {
  return `${n} ${word}${n === 1 ? "" : "s"}`;
}

function summary(run) {
  const failed = run.checks.filter(c => !c.passed).length;
  const parts = [];
  if (run.results.length) parts.push(plural(run.results.length, "measurement"));
  if (run.checks.length) parts.push(failed ? `${failed} of ${plural(run.checks.length, "check")} failed` : `${plural(run.checks.length, "check")} passed`);
  parts.push(`${plural(run.checks_evaluated || 0, "check")} evaluated`);
  return parts.join(" · ");
}

/** True when the run recorded anything worth a tab badge. */
export function hasResults(run) {
  return !!run && Array.isArray(run.results) && (run.results.length > 0 || run.checks.length > 0 || run.verdict === "ERROR" || !run.checks_evaluated);
}

export function verdictBadge(run) {
  if (!hasResults(run)) return null;
  const v = VERDICTS[run.verdict] || VERDICTS.ERROR;
  return { text: run.verdict, cls: v.cls };
}

function where(entry) {
  return entry.file ? `${entry.file}:${entry.line}` : `Ln ${entry.line}`;
}

function measureRow(m, jump) {
  const label = h("span", { class: "res-name" }, m.name);
  const name = m.file
    ? label
    : h("button", { class: "res-link", onclick: () => jump(m.line), "aria-label": `${m.name}, go to line ${m.line}` }, m.name);
  return h("tr", null,
    h("th", { scope: "row" }, name),
    h("td", { class: "res-value" }, formatValue(m.value)),
    h("td", { class: "res-unit" }, m.unit || ""),
    h("td", { class: "res-line" }, where(m)));
}

function checkRow(c, jump) {
  const state = c.passed ? "passed" : "failed";
  const body = [
    h("span", { class: "check-text" }, c.text),
    c.message ? h("span", { class: "check-msg" }, c.message) : null,
    !c.passed && c.operands.length ? h("span", { class: "check-values" }, "values ", c.operands.map(formatValue).join(", ")) : null,
  ];
  const row = [
    icon(c.passed ? "check-circle" : "x-circle", "icon-sm"),
    h("span", { class: "check-body" }, body),
    h("span", { class: "res-line" }, where(c)),
  ];
  if (c.file) return h("li", { class: `check ${state}`, "aria-label": `${state}: ${c.text}` }, h("div", { class: "check-row" }, row));
  return h("li", { class: `check ${state}` },
    h("button", { class: "check-row", onclick: () => jump(c.line), "aria-label": `${state}: ${c.text}. Go to line ${c.line}` }, row));
}

function empty(text) {
  return h("div", { class: "bp-empty" }, icon("info", "icon-sm"), text);
}

/** Fill *host* with the results of *run* (a /api/run payload) or an empty state. */
export function renderResults(host, run, { jump, errorMessage }) {
  if (!run || !Array.isArray(run.results)) {
    host.replaceChildren(empty("Run the pipeline to see its measurements, checks and verdict."));
    return;
  }
  if (!hasResults(run)) {
    host.replaceChildren(empty("Nothing was measured. Add MEASURE and CHECK statements to get a verdict."));
    return;
  }
  const v = VERDICTS[run.verdict] || VERDICTS.ERROR;
  const vacuous = run.verdict === "PASS" && !run.checks_evaluated;
  const head = h("div", { class: `results-head ${v.cls}`, role: "status" },
    h("span", { class: `verdict ${v.cls}` }, icon(v.icon, "icon-sm"), run.verdict),
    h("span", { class: "results-sub" }, summary(run)),
    vacuous ? h("span", { class: "results-why" }, NO_CHECKS_WARNING) : null,
    run.verdict === "ERROR" && errorMessage ? h("span", { class: "results-why" }, errorMessage) : null);
  const measures = run.results.length ? h("table", { class: "res-table" },
    h("caption", { class: "res-cap" }, "Measurements"),
    h("thead", { class: "sr-only" }, h("tr", null,
      h("th", { scope: "col" }, "Name"), h("th", { scope: "col" }, "Value"),
      h("th", { scope: "col" }, "Unit"), h("th", { scope: "col" }, "Line"))),
    h("tbody", null, run.results.map(m => measureRow(m, jump)))) : null;
  const checks = run.checks.length ? h("section", { class: "res-checks", "aria-label": "Checks" },
    h("div", { class: "res-cap" }, "Checks"),
    h("ul", { class: "check-list" }, run.checks.map(c => checkRow(c, jump)))) : null;
  host.replaceChildren(h("div", { class: "results" }, head, measures, checks));
}
