// Reads the words of one command line: which arguments are given by position,
// which by name, and which parameters are still free. Pure functions, no DOM.

const NAMED = /^([a-z_]\w*)=(?!=)([\s\S]*)$/;
const CONTINUATION = /\\\s*$/;

/** Split a line at spaces, keeping "quoted text" and (parenthesised text) in one piece. */
export function splitTokens(text) {
  const out = [];
  let word = "", depth = 0, quoted = false;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (quoted) {
      word += ch;
      if (ch === "\\" && i + 1 < text.length) word += text[++i];
      else if (ch === '"') quoted = false;
      continue;
    }
    if (ch === '"') quoted = true;
    else if (ch === "(") depth++;
    else if (ch === ")") depth = Math.max(0, depth - 1);
    else if (ch === "#" && depth === 0 && word === "") break;
    else if (/\s/.test(ch) && depth === 0) {
      if (word) out.push(word);
      word = "";
      continue;
    }
    word += ch;
  }
  if (word) out.push(word);
  return out;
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
