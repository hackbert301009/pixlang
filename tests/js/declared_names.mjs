// Run by tests/test_editor_client_state.py: completion names from command declarations.
import assert from "node:assert/strict";
import { pathToFileURL } from "node:url";

const { declaredNames } = await import(pathToFileURL(process.argv[2]).href);

const commands = [
  { name: "STATS", params: [{ name: "prefix", default: '"stats"' }],
    defines: ["{prefix}_mean", "{prefix}_max"], buffers: [] },
  { name: "CALIPER", params: [{ name: "x", default: null }], defines: ["cal_n"], buffers: ["cal_edges"] },
  { name: "BLUR", params: [{ name: "k", default: null }] },
];

const names = (lines) => {
  const { variables, buffers } = declaredNames(commands, lines);
  return [[...variables].sort(), [...buffers].sort()];
};

assert.deepEqual(names(["CALIPER 1 2 3 4"]), [["cal_n"], ["cal_edges"]]);
assert.deepEqual(names(["STATS cam"]), [["cam_max", "cam_mean"], []]);
assert.deepEqual(names(['STATS "cam"  # note']), [["cam_max", "cam_mean"], []]);
assert.deepEqual(names(["STATS"]), [["stats_max", "stats_mean"], []]);
assert.deepEqual(names(["STATS $p"]), [[], []]);
assert.deepEqual(names(["BLUR 3", "# CALIPER 1", "  "]), [[], []]);

assert.deepEqual(names(["STATS prefix=cam"]), [["cam_max", "cam_mean"], []]);
assert.deepEqual(names(['STATS prefix="cam"']), [["cam_max", "cam_mean"], []]);
assert.deepEqual(names(["STATS \\", "   prefix=cam"]), [["cam_max", "cam_mean"], []]);
assert.deepEqual(names(["CALIPER 1 2 3 4 min_edges=0"]), [["cal_n"], ["cal_edges"]]);
