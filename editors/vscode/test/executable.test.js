"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const { resolveExecutable } = require("../lib/executable");

const present = (...files) => (file) => files.includes(file);

test("a bare name is looked up in PATH only, never in the working directory", () => {
  const env = { PATH: "/usr/local/bin:/usr/bin" };
  assert.equal(resolveExecutable("pixlang", env, "linux", present("/usr/bin/pixlang", "pixlang", "./pixlang")), "/usr/bin/pixlang");
  assert.equal(resolveExecutable("pixlang", env, "linux", present("pixlang", "./pixlang")), null);
});

test("the first PATH entry wins", () => {
  const env = { PATH: "/a:/b" };
  assert.equal(resolveExecutable("pixlang", env, "linux", present("/a/pixlang", "/b/pixlang")), "/a/pixlang");
});

test("empty and relative PATH entries do not mean the working directory", () => {
  const env = { PATH: ":.:bin::/ok" };
  const seen = [];
  const exists = (file) => { seen.push(file); return file === "/ok/pixlang"; };
  assert.equal(resolveExecutable("pixlang", env, "linux", exists), "/ok/pixlang");
  assert.deepEqual(seen, ["/ok/pixlang"]);
});

test("an absolute path or a path with a separator is used as given", () => {
  assert.equal(resolveExecutable("/opt/px/pixlang", {}, "linux", present()), "/opt/px/pixlang");
  assert.equal(resolveExecutable("C:\\px\\pixlang.exe", {}, "win32", present()), "C:\\px\\pixlang.exe");
  assert.equal(resolveExecutable("tools/pixlang", {}, "linux", present()), "tools/pixlang");
});

test("on Windows the extension comes from a fixed list and Path is found in any case", () => {
  const env = { Path: "C:\\Python\\Scripts;C:\\Windows", PATHEXT: ".COM;.EXE;.BAT;.CMD" };
  const exists = present("C:\\Python\\Scripts\\pixlang.exe", "C:\\Python\\Scripts\\pixlang.bat");
  assert.equal(resolveExecutable("pixlang", env, "win32", exists), "C:\\Python\\Scripts\\pixlang.exe");
  assert.equal(resolveExecutable("pixlang", env, "win32", present("C:\\Python\\Scripts\\pixlang.bat")), null);
  assert.equal(resolveExecutable("pixlang.exe", env, "win32", exists), "C:\\Python\\Scripts\\pixlang.exe");
});

test("a pixlang.exe next to the document is not found on Windows", () => {
  const env = { Path: "C:\\Windows" };
  assert.equal(resolveExecutable("pixlang", env, "win32", present("pixlang.exe", ".\\pixlang.exe", "C:\\work\\pixlang.exe")), null);
});

test("quotes around a PATH entry are dropped and a missing PATH finds nothing", () => {
  assert.equal(resolveExecutable("pixlang", { Path: '"C:\\px"' }, "win32", present("C:\\px\\pixlang.exe")), "C:\\px\\pixlang.exe");
  assert.equal(resolveExecutable("pixlang", {}, "linux", present("/usr/bin/pixlang")), null);
});

test("an empty or hostile name finds nothing", () => {
  for (const name of ["", " ", "a\0b", "..", "-x"]) {
    assert.equal(resolveExecutable(name, { PATH: "/usr/bin" }, "linux", () => true), null, JSON.stringify(name));
  }
});
