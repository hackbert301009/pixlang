// Variables and buffers that commands declare they write, read off the lines
// of a document. `commands` is the /api/language command list.

const NAME = /^[A-Za-z_]\w*$/;
const PLACEHOLDER = /\{(\w+)\}/g;

function argumentValues(command, tokens) {
  const values = {};
  (command.params || []).forEach((param, i) => {
    const raw = i < tokens.length ? tokens[i] : param.default;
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
  for (const line of lines) {
    const tokens = line.replace(/\s#.*$/, "").trim().split(/\s+/);
    const command = byName.get(tokens[0]);
    if (!command) continue;
    const values = argumentValues(command, tokens.slice(1));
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
