"use strict";
// Reads the words of one command line: which arguments are given by position, which by name, and
// which parameters are still free. It follows pixlang/editor/static/js/callcontext.js, which the
// browser editor uses; the extension carries its own copy because it must run without a build step.

const NAMED = /^([a-z_]\w*)=(?!=)([\s\S]*)$/;
const NAME_ONLY = /^([a-z_]\w*)=(?!=)/;
const CONTINUATION = /\\[ \t]*$/;

/** The words of a text with the place each one occupies, and where a comment starts. */
function scan(text) {
  const spans = [];
  let word = "", start = 0, depth = 0, quoted = false, comment = null;
  const flush = (end) => {
    if (word) spans.push({ text: word, start, end });
    word = "";
  };
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (quoted) {
      word += ch;
      if (ch === "\\" && i + 1 < text.length) word += text[++i];
      else if (ch === '"') quoted = false;
      continue;
    }
    if (ch === "#" && depth === 0 && word === "") { comment = i; break; }
    if (/\s/.test(ch) && depth === 0) { flush(i); continue; }
    if (word === "") start = i;
    if (ch === '"') quoted = true;
    else if (ch === "(") depth++;
    else if (ch === ")") depth = Math.max(0, depth - 1);
    word += ch;
  }
  flush(text.length);
  return { spans, comment, quoted };
}

/** Positional values and a name -> value map out of the words after the command name. */
function splitArguments(words) {
  const positional = [], named = {};
  for (const word of words) {
    const m = NAMED.exec(word);
    if (m) named[m[1]] = m[2];
    else positional.push(word);
  }
  return { positional, named };
}

/**
 * What the cursor at `offset` is on: the command word, an argument (by position, or by name when
 * it reads `name=...`) or the gap where the next argument goes. null in a comment.
 */
function argumentAt(text, offset) {
  const { spans, comment } = scan(text);
  if (!spans.length || (comment !== null && offset > comment)) return null;
  let position = 0;
  for (let i = 0; i < spans.length; i++) {
    const span = spans[i];
    if (offset < span.start) return i === 0 ? null : { kind: "slot", name: null, position, span: null };
    const named = i > 0 ? NAME_ONLY.exec(span.text) : null;
    if (offset <= span.end) {
      return i === 0 ? { kind: "command", name: null, position: 0, span }
        : { kind: "argument", name: named ? named[1] : null, position, span };
    }
    if (i > 0 && !named) position++;
  }
  return { kind: "slot", name: null, position, span: null };
}

/** The parameter an `argumentAt` result stands for, or null when the call has none there. */
function parameterFor(command, at) {
  const params = command.params || [];
  let index;
  if (at.name !== null) index = params.findIndex((p) => p.name === at.name);
  else if (at.position < params.length) index = at.position;
  else index = params.length && params[params.length - 1].name.endsWith("…") ? params.length - 1 : -1;
  return index < 0 ? null : params[index];
}

/** Parameters a call may still name: not given by position, not named yet. */
function freeParameters(command, before) {
  const { positional, named } = splitArguments(scan(before).spans.map((s) => s.text).slice(1));
  return (command.params || []).filter((p, i) =>
    !p.name.endsWith("…") && i >= positional.length && !(p.name in named));
}

/**
 * The statement a line belongs to, with backslash continuations joined. `text` has one space where
 * a line break was, so offsets stay comparable; `starts[i]` is where line `first + i` begins in it.
 */
function statementAt(lines, index) {
  let first = index;
  while (first > 0 && CONTINUATION.test(lines[first - 1])) first--;
  let last = index;
  while (last < lines.length - 1 && CONTINUATION.test(lines[last])) last++;
  const starts = [];
  let text = "";
  for (let i = first; i <= last; i++) {
    starts.push(text.length);
    const line = lines[i];
    text += i < last ? line.replace(CONTINUATION, (m) => " ".repeat(m.length)) + " " : line;
  }
  return { text, first, starts, offsetOf: (lineIndex, character) => starts[lineIndex - first] + character };
}

/** Where an offset into a statement lies, as a line and a character. */
function positionOf(statement, offset) {
  let i = statement.starts.length - 1;
  while (i > 0 && statement.starts[i] > offset) i--;
  return { line: statement.first + i, character: offset - statement.starts[i] };
}

module.exports = { scan, splitArguments, argumentAt, parameterFor, freeParameters, statementAt, positionOf };
