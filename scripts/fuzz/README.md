# Nightly fuzz scripts

Slow checks that do not belong in the test suite. Each one imports only the public API
(`pixlang`, `pixlang.parser`, `pixlang.linker`, `pixlang.linter`, `pixlang.executor`,
`pixlang.commands`, `pixlang.editor.server.create_app`), prints its counters and the shortest
example of each finding, and exits 1 when there is a finding. Run them from the repository
root with the package installed (`pip install -e ".[dev,editor]"`). They use `resource` and
`signal.SIGALRM` for time and memory limits, so they run on Linux and macOS only, not on Windows.

| Script | What it checks | Command | Runtime |
|--------|----------------|---------|---------|
| `buffer_programs.py` | Random ALLOC / BUF / pointer / WITH / CAST programs: only the three Pix errors escape a statement; no hang, no memory bomb, no native crash (batches run in child processes) | `python scripts/fuzz/buffer_programs.py [programs=20000] [seed=1]` | about 50 s |
| `linker_linter.py` | Random import graphs and INCLUDE rings, long chains, linter robustness on mutated examples (no PX000), PX005 false positives | `python scripts/fuzz/linker_linter.py [graphs=300] [programs=3000] [seed=1]` | about 2 s |
| `differential.py` | The same program through `Executor`, `pixlang run --report json` and the editor's `/api/run`: verdict, measurements and checks agree, and the editor reply is strict JSON | `python scripts/fuzz/differential.py [programs=1500] [seed=1]` | about 30 s |

The permanent, seeded versions of the other fuzz harnesses (expression oracle, FRAME and ROI
model, buffer oracle, verdict model, parser mutations) are ordinary tests in `tests/`.
