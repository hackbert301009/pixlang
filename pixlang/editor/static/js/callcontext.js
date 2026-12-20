// Reads the words of one command line: which arguments are given by position,
// which by name, and which parameters are still free. Pure functions, no DOM.

const NAMED = /^([a-z_]\w*)=(?!=)([\s\S]*)$/;
const CONTINUATION = /\\\s*$/;

/**
 * The words of a line with the place each one occupies, and where a comment starts.
 * Words stay whole around "quoted text" and (parenthesised text).
 */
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
  return { spans, comment };
}

/** Split a line at spaces, keeping "quoted text" and (parenthesised text) in one piece. */
export function splitTokens(text) {
  return scan(text).spans.map(s => s.text);
}

/** Positional values and a name -> value map out of the words after the command name. */
export function splitArguments(words) {
  const positional = [], named = {};
  for (const word of words) {
    const m = NAMED.exec(word);
    if (m) named[m[1]] = m[2];
    else positional.push(word);
  }
  return { positional, named };
}

/** Lines of a document with backslash-continued lines joined into one. */
export function joinContinuations(lines) {
  const out = [];
  let pending = "";
  for (const line of lines) {
    const joined = pending + line;
    if (CONTINUATION.test(joined)) pending = joined.replace(CONTINUATION, " ");
    else { out.push(joined); pending = ""; }
  }
  if (pending) out.push(pending);
  return out;
}

/** The parameter list of a FUNC header, `cols, rows=4`, as the editor's parameter descriptions. */
export function parseParameters(text) {
  const out = [];
  let part = "", depth = 0, quoted = false;
  const flush = () => {
    const m = /^\s*\$?([A-Za-z_]\w*)\s*(?:=\s*([\s\S]*?))?\s*$/.exec(part);
    if (m) out.push({ name: m[1], type: "", optional: m[2] !== undefined, default: m[2] === undefined ? null : m[2] });
    part = "";
  };
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (quoted) {
      part += ch;
      if (ch === "\\" && i + 1 < text.length) part += text[++i];
      else if (ch === '"') quoted = false;
    } else if (ch === ",") {
      if (depth === 0) flush(); else part += ch;
    } else {
      if (ch === '"') quoted = true;
      else if (ch === "(") depth++;
      else if (ch === ")") depth--;
      part += ch;
    }
  }
  flush();
  return out;
}

/**
 * Parameters a call may still name: not given by position, not named yet.
 * `before` is the logical line up to the word being typed.
 */
export function freeParameters(command, before) {
  const { positional, named } = splitArguments(splitTokens(before).slice(1));
  return (command.params || []).filter((p, i) =>
    !p.name.endsWith("…") && i >= positional.length && !(p.name in named));
}

const NAME_ONLY = /^([a-z_]\w*)=(?!=)/;

/**
 * What the cursor at `offset` of a command line is on: the command word, an
 * argument (by position, or by name when it reads `name=...`) or the gap where
 * the next argument goes. null in a comment. `position` counts the arguments
 * given by position before it.
 */
export function argumentAt(text, offset) {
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

/** The parameter an `argumentAt` result stands for, with its index, or null when the call has none there. */
export function parameterFor(command, at) {
  const params = command.params || [];
  let index;
  if (at.name !== null) index = params.findIndex(p => p.name === at.name);
  else if (at.position < params.length) index = at.position;
  else index = params.length && params[params.length - 1].name.endsWith("…") ? params.length - 1 : -1;
  return index < 0 ? null : { param: params[index], index };
}

/** A parameter as written in a usage line: `<x>`, `[mode="binary"]`, `[rest…]`. */
export function signatureLabel(param) {
  if (!param.optional) return `<${param.name}>`;
  return param.default != null ? `[${param.name}=${param.default}]` : `[${param.name}]`;
}
