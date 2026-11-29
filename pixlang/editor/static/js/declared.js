// Variables and buffers that commands declare they write, read off the lines
// of a document. `commands` is the /api/language command list.

import { splitTokens, splitArguments, joinContinuations } from "./callcontext.js";

const NAME = /^[A-Za-z_]\w*$/;
const PLACEHOLDER = /\{(\w+)\}/g;

function argumentValues(command, { positional, named }) {
  const values = {};
  (command.params || []).forEach((param, i) => {
    const raw = i < positional.length ? positional[i]
      : param.name in named ? named[param.name] : param.default;
    const value = typeof raw === "string" ? raw.replace(/^"(.*)"$/, "$1") : null;
    values[param.name] = value !== null && NAME.test(value) ? value : null;
  });
  return values;
}

function expand(name, values) {
  let known = true;
  const out = name.replace(PLACEHOLDER, (_, param) => {
    if (!values[param]) known = false;
    return values[param];
  });
  return known ? out : null;
}

export function declaredNames(commands, lines) {
  const byName = new Map(commands.map(c => [c.name, c]));
  const variables = new Set();
  const buffers = new Set();
  for (const line of joinContinuations(lines)) {
    const tokens = splitTokens(line);
    const command = byName.get(tokens[0]);
    if (!command) continue;
    const values = argumentValues(command, splitArguments(tokens.slice(1)));
    for (const name of command.defines || []) {
      const resolved = expand(name, values);
      if (resolved) variables.add(resolved);
    }
    for (const name of command.buffers || []) {
      const resolved = expand(name, values);
      if (resolved) buffers.add(resolved);
    }
  }
  return { variables, buffers };
}
