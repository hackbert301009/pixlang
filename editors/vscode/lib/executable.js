"use strict";
// Finding `pixlang` without trusting the working directory. libuv on Windows looks in the
// current directory before PATH for a bare name, so a `pixlang.exe` lying next to a .pxl file of
// a cloned project would run. The extension resolves a bare name against PATH itself and hands
// execFile an absolute path. Pure except for the `exists` check, so it runs under plain node.

const fs = require("node:fs");

const WINDOWS_EXTENSIONS = [".exe", ".com"];     // execFile cannot start .bat or .cmd without a shell

function isFile(file) {
  try { return fs.statSync(file).isFile(); } catch (error) { return false; }
}

function isAbsolute(directory, platform) {
  return platform === "win32" ? /^(?:[A-Za-z]:[\\/]|\\\\)/.test(directory) : directory.startsWith("/");
}

function resolveExecutable(name, env, platform, exists = isFile) {
  if (typeof name !== "string" || !name.trim() || /[\0]/.test(name) || name.startsWith("-") || name === "..") return null;
  if (/[\\/]/.test(name) || isAbsolute(name, platform)) return name;      // the user chose this path
  const windows = platform === "win32";
  const key = windows ? Object.keys(env).find((k) => k.toLowerCase() === "path") : "PATH";
  const list = (key && env[key]) || "";
  const separator = windows ? ";" : ":";
  const lower = name.toLowerCase();
  const candidates = windows
    ? (WINDOWS_EXTENSIONS.some((ext) => lower.endsWith(ext)) ? [name] : WINDOWS_EXTENSIONS.map((ext) => name + ext))
    : [name];
  for (const raw of list.split(separator)) {
    const directory = raw.trim().replace(/^"(.*)"$/, "$1");
    if (!directory || !isAbsolute(directory, platform)) continue;         // "" and "." mean the working directory
    for (const candidate of candidates) {
      const file = directory.replace(/[\\/]+$/, "") + (windows ? "\\" : "/") + candidate;
      if (exists(file)) return file;
    }
  }
  return null;
}

module.exports = { resolveExecutable };
