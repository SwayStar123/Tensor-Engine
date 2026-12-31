# Contributing

## Goal

The engine derives per-parameter scaling rules (init, multipliers, lr, Adam ε, weight decay, residual factors) for any
network built from supported primitives and any optimizer in its calculus; the README explains the derivation and the
library workflow. The engine's job ends at coefficients: no tuning helpers, no constant estimation. Formal work serves
coefficient correctness and must be tied to the shipped engine.

## Theory-only engine

Rules come purely from graph structure, primitive rules, optimizer descriptors and stated assumptions; never from a
training run, sweep or fitted constant. Experiments validate the theory and act as regression checks; they are never an
input. What the theory leaves open (base constants, alignment assumptions not yet derived) is reported as undetermined
or stated, never filled in empirically. Results resting on an approximation say so.

## Design principles

- **Fully general, no special cases.** Nothing specific to an architecture, a layer role or an optimizer. Knowledge
  lives only in per-primitive rules and per-transform rules; roles are derived from graph structure, never from names.
  Presets and test models are data. Supporting a new architecture or optimizer = one small rule; a growing set of
  base-class hooks for one family is the warning sign. Derive everything the engine can derive: tests, gates and
  experiments compare against the derivation's predictions, never hand-written exponents, constants or cases.
- **Assumptions are explicit** (`assumptions.py`, `Derivation.stated`), derived from structure where possible.
- **Formal work verifies the engine.** Each proof says what engine computation or assumption it verifies; a theorem
  about a separate model counts only as far as that model is tied to the shipped code.
- **Lean, readable code.** No dead code, duplication, unneeded abstraction, or `;`-chained lines. One concept per
  module. The LP is exact rational. Tests must test what they claim (no count-only asserts, no tolerances loosened to
  pass, no silent opt-outs).
- **Short docs.** Docstrings do not restate signatures; comments are one line where possible; overlong prose is bloat.
- **No backwards compatibility.** Never keep aliases, shims, deprecated paths or schema migrations; update callers in
  the same change.
- **Generated results live outside the source tree** (gitignored).

## Tests and experiment protocol

- Every test names the shipped behaviour it protects (coefficients, refusals, stated assumptions, public API,
  generated Lean/claims currency); a test that cannot is deleted.
- One suite, one command for every verification run (a change, a train, the release).
- Experiments that validated a finding are not kept as tests. The release replicas' rules are frozen by a per-change
  derivation golden (`tests/golden/`).
- Every primitive and optimizer transform has a numerical conformance case (`tests/test_conformance.py`). A
  primitive's case retires once its rule is Lean-credited and its torch op is differentially checked against Lean.
- A shipped check not proved in the verified core has a planted fault and a clean case (`tests/plants/`, enforced by
  `tests/test_plants.py`, which exempts a check whose verdict is a reply of an op the core proves sound,
  `core.proved`); a bool verdict names its polarity (`tensor_engine.checks`).
- A shipped check's statistic is calibrated against its null at the operating point; a closed-form null replaces the
  simulation. No fuzzers: a bug class worth hunting gets a proved decision procedure.
- Constants are selected on held-out data; baselines are tuned per condition; three seeds before a claim enters
  findings; validate the shipped code path, not a reimplementation.
- A conformance or first-step miss beyond its calibrated band is a failing test or a listed known miss
  (`tests/known_misses.py`: the list only shrinks, and is empty for the release models at release).

## Published rules are references, not ground truth

Papers contain errors (Complete(d)P found CompleteP's embedding ε) and disagree. Never tune or special-case the engine to
match a table. `tests/references.py` records each paper's claim separately from the engine's derivation; a mismatch is a
finding to explain (engine bug, differing assumption, or paper error), resolved in theory first, then by experiment.
Check every rule you attribute to a paper against the paper itself; never state a paper's rule from memory.

## Running

```bash
pip install -e ".[dev,torch]"          # pytest, pytest-xdist, mpmath; torch
pip install -e ".[experiments]"        # also matplotlib, for the experiments that plot
python tools/build_core.py             # the verified core (needs elan; prerequisites in its docstring)
```

`highspy` (the LP solver of the derivation) is a runtime dependency and comes with the base install. An experiment
runs as a module, e.g. `python -m experiments.coord_check --axis depth`.

### Tests

`tools/bootstrap.sh [--lean]` sets up a fresh Linux VM (with the apt packages the verified core's build needs: cmake,
libgmp-dev, libssl-dev, libuv1-dev) and ends with `BOOTSTRAP OK`. The suite needs the verified core
(`python tools/build_core.py`): without it the session fails at start.
`tools/golden_diff.py` classifies a derivation-golden change.
`python -m tools.code_check --list` runs the source checker (this file's rules as AST invariants over resolved
names, plus pinned ruff); `tests/test_code_check.py` fails on a site beyond `tools/code_check_allow.py` (BENIGN / DEFECTS), on a
stale entry, and on an entry absent from the merge base's list (needs `origin/master` fetched). The only exemption is a
`# boundary: float — <reason>` comment on an exact-layer statement or `def` header.
A tolerance the theory does not derive is a named constant with a `# budget: <what it allows> (measured DATE)`
comment giving the date it was measured; the maintainer records the measurement in a dated finding (a contributor
proposes the budget and its reason); the source checker accepts it as stated, not derived.

```bash
python -m pytest -n 14 --dist loadfile --basetemp=<dir> tests                         # the suite, on its reference box
python -m pytest -n 14 --dist loadfile --basetemp=<dir> --verdicts=PATH --record-times --record-reads tests  # tables
```

One suite, one command (`tests/conftest.py`'s docstring has the options). `--dist loadfile` hands out scheduling units
(`tests/schedule.py`: files, each test of a `PER_TEST` file, each first parameter of a `BY_FIRST_PARAMETER` file): the
units building a run's shared entry first (`FIRST`: the rulecheck corpus' shards, read by other units through
`tests/disk_cache.py`), then longest first by `tests/file_times.json`, each only while every worker's live memory
(`tree_gib`) plus its units' recorded increases (`tests/file_memory.json`) fit the memory budget. The units reading the
shards (`READERS`) wait until every shard has started, so no reader builds one. Time rows are seconds in the suite
command's run on the reference box (an xlarge, 16 vCPU, at `-n 14`): `--record-times` writes them only from that run,
and memory rows from any Linux run. `tests/test_file_times.py` fails a unit above 1,200 s or a measured reference run
(the table's `wall`, summed over a resumed run's segments) above 1 h. Each worker's intra-op threads default to its share of the cores (`OMP_NUM_THREADS`).
A Lean test aborts the run without `lake` on PATH (`TE_REQUIRE_LEAN=0` skips it; the summary prints `lean skips: N`).

The Lean proofs need Lean 4.34.1 and Mathlib v4.34.1. Build them with `cd formal && lake build`. A clean project build
takes hours. The module cache on a private S3 bucket (Cloudflare R2; set
`R2_ENDPOINT`, `R2_BUCKET`, `R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY`) shares builds module by module, and Lake
itself checks each entry's input hash, so a stale entry costs a rebuild, never a wrong result, as long as an
artifact holds what its entry says (the upload checks that, below; the cached proofs
themselves are not kernel-rechecked):

```bash
python tools/lean_cache.py build [targets...]   # Mathlib cache + module fetch, `lake build`, upload what was built
python tools/lean_cache.py build --no-cache     # release verification: the targets' closure elaborated locally
python tools/lean_cache.py fetch                # only the download
python tools/lean_cache.py gc                   # delete objects not written for 30 days
# Drop entries and artifacts that no object names.
python tools/lean_cache.py evict --input-hash H # or use --module M for the current object
```

`lake build -o` records, under each module's input hash, the `.ltar` already lying in `formal/.lake/build`, or packs one
from the files there, and a consumer unpacks it unchecked. Build directories shared between checkouts (a hardlinked copy
from `cp -al`, or `formal/.lake/build` or `formal/.lake` a symlink or junction) share their traces, which Lake rewrites
in place: one tree's rebuild gives the other's older olean the new input hash, and the archive made from it reaches
every machine. So the tool unlinks a linked build directory (refusing a linked `formal/.lake`; `formal/.lake/packages`
may be linked), clears one whose traces another path links to, shares nothing from one linked during the build, and
checks each pair new to a module object before it is published: the archive must hash to its name, hold what its trace
records and be the files of this build directory (a pair whose stored artifact has no regular local file to check is
refused).

`evict` drops entries and deletes artifacts; always pass `--ban` for hashes known to be bad. Without it only a pair that
fails the check above gets a tombstone, so a self-consistent archive of an old olean, which passes it, can be published
again by a machine whose Lake cache holds it. Tombstones never expire; the machine must also delete its `LAKE_CACHE_DIR`
and `formal/.lake/build`. Not detected: one input hash with two different archives. Oleans embed the checkout's path, so
the same source built in two checkouts gives two sound archives, and rejecting the pair would make every machine with
another path evict the others' modules.

Trust: a cached output proves no more than its uploader is trusted, i.e. anyone holding the bucket's write key. Lake
verifies each download against its content hash (64-bit, not cryptographic: it catches corruption and truncation, not
a forger); a stronger digest would not help, since a writer can also write the mapping that names it. Release
verification therefore runs `build --no-cache`, which re-elaborates and kernel-checks the selected targets' closure
locally (~70 min on 4 cores). A `leanchecker` kernel replay of the cached oleans costs more than that
(~4.5 s per module), so it is not used.

Trust boundary of `lean_cache.py`: the bucket's writers (the maintainers' machines) are trusted, so a forged artifact with a matching
mapping is out of scope; machines are single-user; toolchains are elan's and immutable (any other is refused before
building, also by `--no-cache`, as is one changed in place; a compiler replaced during a build fails it with exit 4).
Within it the tool never reports success for code that does not elaborate and never exposes credentials; outside it, it
refuses loudly.

After editing a claim, run
`python -m tensor_engine.claims --write` to regenerate the Lean statements.

## Release

The public repository is one squashed commit of the tree `tools/release_tree.py` exports: the files of HEAD on its
allowlist, each reference to a paper source rewritten into the paper's citation. It refuses while a shipped file holds
a secret-shaped string, a local path or a mention of a file the export drops; `tests/test_release_tree.py` keeps
secrets and local paths out of the tree at every commit.

1. Set the version in `tensor_engine/_version.py`. Check that the maintainers' formalization map is current
   (`python -m tools.formalization_map --check MAP`, MAP your copy of the map, which does not ship).
2. `python tools/release_tree.py <empty dir>`: fix every blocker it lists, commit, rerun until it writes the tree.
   It also refuses while a release model has a known conformance miss (`tests/known_misses.py`) or lacks a passing
   `python -m experiments.release.replica_gate --model <model>` run on the clean tree it exports (each run records
   its verdict under `results/replica_gate/`).
3. In the exported tree (`git init`, one commit), on Linux:
   - the full suite: `pip install -r tests/requirements-corpus.txt`, then `python -m pytest -n auto --dist loadfile`;
   - the release tier, left out of that run, over ~8 VMs (each building its own pinned measurement of every release
     replica, one after another: DeepSeek-V4.1's ~2.5 h, Kimi K3's ~4.5 h at 12.7 GB, plus the second sweep). The
     VM's declared memory caps that sweep's widest build (`TENSOR_ENGINE_RUNNER_MEMORY_GB`, default 16: ratio 16;
     64 or more: uncapped), refused where the process's cgroup or physical memory is below the tier's need; a sweep
     capped below its widest meeting fails the gate. VM I of 8
     runs `TENSOR_ENGINE_RUNNER_MEMORY_GB=64 python -m pytest --release -m release -n 3 --dist loadfile --shard I/8
     --junitxml=<file>`
     (`tools/shard_run.py` runs train tiers only);
   - `python tools/replica_digests.py --machines 8 <every VM's JUnit>` must find one digest per replica, the same on
     every VM that read it;
   - `python tools/package_check.py`: builds the sdist and wheel twice, checks they reproduce, installs each into fresh
     venvs with and without `[torch]` and runs the README's library workflow (active pip configuration; never uploads);
   - Lean: `python tools/lean_cache.py build --no-cache`, then `lake build TwoStepCert` in `formal/`;
4. Wheels with the verified core, from the exported tree (`[tool.cibuildwheel]` in `pyproject.toml`; each is
   installed and must load the core and its quadrature table): `pip install cibuildwheel==4.4.0` (the version pins the
   manylinux image), then `cibuildwheel --output-dir wheelhouse` on Linux
   (needs Docker; `manylinux_2_34_x86_64`), on macOS 15 (arm64 and x86_64 machines) and on Windows x86_64. A wheel
   from `python -m build` is not for upload.
5. The maintainer checks the execution golden on its reference machine
   (`python -m pytest tests/test_behaviour_dump_execution.py`); contributors never regenerate it.
6. Squash: the exported tree becomes the public repository's single commit, `Tensor Engine <version>`.

Owner actions:
- the licence: the tree ships Apache-2.0 (`LICENSE`, `NOTICE`, `pyproject.toml`) as a placeholder until confirmed;
- the papers' borderline licence rows (CC BY-SA, NC-ND, none stated), if any transcription is to ship;
- the licences of the libraries inside the platform wheels (GMP: LGPL-3.0 or GPL-2.0; libuv and mimalloc: MIT;
  Lean's runtime: Apache-2.0), whose notices the wheels do not carry yet;
- the PyPI upload of the sdist and the cibuildwheel wheels;
- the public push of the squashed commit.
