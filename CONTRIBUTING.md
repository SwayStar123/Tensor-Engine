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

## Experiment protocol

- Every primitive and optimizer transform has a numerical conformance test (`tests/test_conformance.py`).
- Every check not proved in the verified core registers a planted fault it fires on and a clean case it passes
  (`tests/plants/`, enforced by `tests/test_plants.py`, which exempts a check whose verdict is a reply of an op the
  core proves sound, `core.proved`); a bool verdict names its polarity (`tensor_engine.checks`).
- Every statistic is calibrated against its null at the operating point; detectors must be shown able to fire at
  different times.
- Constants are selected on held-out data; baselines are tuned per condition; three seeds before a result is
  claimed; validate the shipped code path, not a reimplementation.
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

`tools/bootstrap.sh [--lean]` sets up a fresh Linux VM and ends with `BOOTSTRAP OK`. The suite needs the verified core
(`python tools/build_core.py`): without it the session fails at start.
`tools/golden_diff.py` classifies a derivation-golden change.
`python -m tools.code_check --list` runs the source checker (this file's rules as AST invariants over resolved
names, plus pinned ruff); `tests/test_code_check.py` fails on a site beyond `tools/code_check_allow.py` (BENIGN / DEFECTS), on a
stale entry, and on an entry absent from the merge base's list (needs `origin/master` fetched). The only exemption is a
`# boundary: float — <reason>` comment on an exact-layer statement or `def` header.
A tolerance the theory does not derive is a named constant with a `# budget: <what it allows> (findings DATE)`
comment citing a dated finding that names it, which the maintainer records (a contributor proposes the budget and its
reason); the source checker accepts it as stated, not derived.

```bash
python -m pytest -n 4 --dist loadfile --basetemp=<dir> -m "not slow and not lean"   # fast tier: after every change
python -m pytest -n 4 --dist loadfile --basetemp=<dir> -m "not slow and not lean" --replicas reduced  # task-PR tier
python -m pytest -n 4 --dist loadfile --basetemp=<dir>                              # full suite: the merge gate
python -m pytest                                                                    # serial
python -m pytest -m "not lean"                                                      # without the Lean toolchain
python -m pytest -n 4 --dist loadfile --shard 2/3                                   # machine 2 of 3
python -m pytest -n 4 --dist loadfile --changed-since master                        # dev loop: test / tool edits
# refresh tests/file_times.json and tests/file_memory.json from a complete Linux run (or the fast tier's class)
python -m pytest -n 4 --dist loadfile --write-file-times \
    --expect-failure tests/test_behaviour_dump_execution.py::test_execution_behaviour_matches_golden \
    "Failed: execution.txt dump differs from its golden"
```

A train (integration train) is a batch of merged changes the maintainers verify together on one frozen head.
The seed-design freshness test (`test_seed_designs_block_is_current`) is slow-tier: trains run it, and each train runs
`python -m experiments.demos.seed_design rekey` once (about 35 min per generation, the generating side cached in
`results/`). Task PRs never touch `experiments/demos/seed_designs.json`.

An integration train runs the full suite once, on its frozen merged head, as K cloud machines (`tools/shard_run.py`).
A full-tier `collect --write-times` records that run (sha, invocation, each failure's class from `--base`, which
`rerun` upgrades to `passed on rerun` and `rerun --at` to its base class) in the full-tier record (the train commits
it). The record passes when every failure meets bar (a): same on base or passed on rerun. A train runs the full tier
at least every `FULL_EVERY` (30) first-parent commits: on a train ref a fast-tier `prompts` is refused and
`collect` fails unless the record passed and is that recent, and any fast-tier `--write-times` is refused; on other
refs (a task PR's fast tier) both only print the note:

```bash
python tools/shard_run.py prompts --shards 12 --tier full --ref <branch>   # an invocation id, one prompt per machine
python tools/shard_run.py run I/12 --tier full --invocation ID              # what each prompt runs: tests, upload
python tools/shard_run.py collect --sha SHA --ref <branch> --tier full --shards 12 --invocation ID --base MASTER_SHA MASTER_ID [--write-times]
python tools/shard_run.py rerun --sha SHA --tier full --shards 12 --invocation ID [--at origin/master]   # bar (b) / bar (a)
```

Bars: (a) every failure passes on rerun or fails identically on master (`rerun --at`: same phase, crash
`file:line: Type` and normalised message); (b) every failed id and the affected tests (every test in a failed id's file)
pass on rerun (`rerun`, which keeps pytest's exit code; an unrun or uncalled target fails, a skip passes only for a
listed id that did not fail; a failed id must pass, not xfail).

A shard expects only the failures in its own files. Each machine uploads its summary line, elapsed time, failures,
collected and ran ids and table rows (both tiers: the fast tier's `-m` selects one whole time class), and every train
commits `collect --write-times`' tables, so the shard weights follow the suite. `collect`
fails a shard where a collected id has no or more than one JUnit outcome, never ran its test function (an
`xfail(run=False)`: no `called` property) or skips an id not in `tests/expected_skips.txt`. It checks that the shards
together are the inventory (`--collect-only -q` without the ini `addopts`; `PYTEST_ADDOPTS` / `PYTEST_PLUGINS` are
refused), each test once. It classifies each failure against a complete
base run, and `--write-times` (refused unless the run is complete and every shard wrote tables; a file with an
unexcused failure on any shard keeps its old rows, so a file that keeps failing keeps stale ones) merges the rows.

A file above 300 s (`SPLIT_SECONDS`) is split into units for `--shard` and `--dist loadfile` (`split_units`): its
heaviest pieces (a `shares` group, a test function, each test of a function above 300 s) peel off until the rest is
below 300 s. A shard weighs each file by the classes its run executes (`run_classes`: the fast tier's `-m` its fast
class, release only under `--release`); `--write-file-times` rebuilds those classes' rows and keeps the others. A
machine still takes at least its longest unit and all readers of a shared build; memory-heavy files stay whole on one
worker. The machines must collect the same node ids and `shares` keys (`collect`'s partition check).

`--write-file-times` records such a file per test; machines' rows merge by the machine that collected the test, and a
split file's peak is the largest.

The suite is CPU-bound; the rulecheck attribute corpus is built once per run in a process pool (half the cores while
other files run, all of them otherwise) and shared by the workers through `tests/disk_cache.py`. A test that reads such
a shared build requests its fixture (`rulecheck_corpus`; `tests/prebuild.py`): the run builds it in the background from
the start, hands its light readers' files out last, and `--shard` keeps all its readers in one shard (a `per_machine`
build, which every machine reproduces bit-identically, lets them split). `--dist loadfile` keeps each file (or unit)
on one worker and schedules light ones by duration for the selected test classes (fast, slow and lean). `--write-file-times` records these durations in `tests/file_times.json` and Linux per-file peak RSS (GiB) in
`tests/file_memory.json`. Files above one worker's share of `--memory-budget GiB` run first on one worker, largest
first, and other workers start as their shares fit alongside the largest remaining file. The budget counts only test
workers, with the Linux default reserving 1.5 GiB of MemTotal for the prebuild pool and controller; elsewhere
`--dist loadfile` requires `--memory-budget`.
With a budget, the summary reports how many collected files have no recorded peak and are counted as light.
Each worker's intra-op threads default to its share of the cores (`OMP_NUM_THREADS`, `tests/conftest.py`). `--basetemp`
avoids a stale per-user temp directory. The markers only select tests; an unmarked run executes everything
(`tests/conftest.py` lists them): `lean` runs `lake`, `slow` takes more than about 10 s, `corpus` needs
`tests/requirements-corpus.txt` (aborts when missing). `--replicas full|reduced` (default `full`; the header prints it)
picks the frontier replicas the replica tests derive: task PRs run `reduced`
(every sublayer kind of a block once, `experiments.models.frontier.REDUCED`; the structural bug classes are listed in
`tests/frontier_replicas_shared.py`), integration trains `full`. `full_replica` tests assert the full replicas' exact
configuration and skip under `reduced`. `--changed-since REF` (`tools/test_select.py`) runs the test files whose static
import closure holds a file changed since REF, every file for a non-Python change: a dev-loop convenience, never a
substitute for the fast tier or suite (it cannot see state one test file leaves for another). It helps for edits to
tests, tools and experiments; an engine edit selects nearly every file (imports inside functions tie the engine's
modules together, and conftest reaches the corpus builder). `tools/test_select.py --train BASE` is a merge train's
preflight before committing an incoming squash (the working tree's changes): of the test files the incoming change
reaches, those it or the train since BASE touched (a doc or golden edit reaches every test, so then every touched one).

The dependency map (`tools/dep_map.py`, whose docstring has what it records, the selection rule and its assumptions):

```bash
PYTHONHASHSEED=0 TE_REQUIRE_LEAN=1 python tools/dep_map.py record --out MAP.json.gz -j N --workers 4   # lake on PATH
python tools/dep_map_store.py upload MAP.json.gz        # nightly, on master: the bucket's dep-maps/<commit>.json.gz
python tools/dep_map_store.py fetch --out MAP.json.gz   # the newest stored map at most 20 first-parent commits back
python tools/dep_map.py select MAP.json.gz --workers 4   # the files --select-from-map MAP.json.gz runs, with reasons
```

`--workers` is the train's `-n`; on K machines, `record --part I/K` each, then `merge PART... --out MAP`.
`--select-from-map MAP` is advisory (a dev loop, or a train comparing it with its full run), never a train's gate:
it is not yet shown sound and useful.
`tools/dep_map_mutation.py` checks the rule against injected faults.

The Lean proofs need Lean 4.34.1 and Mathlib v4.34.1. Build them with `cd formal && lake build`. The Lean tests run
when `lake` is on PATH and are skipped otherwise, and the summary prints `lean skips: N`. `TE_REQUIRE_LEAN=1` aborts
instead. A clean project build takes hours. The module cache on a private S3 bucket (Cloudflare R2; set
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
   (`python -m tools.formalization_map --check`; the map does not ship).
2. `python tools/release_tree.py <empty dir>`: fix every blocker it lists, commit, rerun until it writes the tree.
   It also refuses while a release model has a known conformance miss (`tests/known_misses.py`).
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
4. The maintainer checks the execution golden on its reference machine
   (`python -m pytest tests/test_behaviour_dump_execution.py`); contributors never regenerate it.
5. Squash: the exported tree becomes the public repository's single commit, `Tensor Engine <version>`.

Owner actions:
- the licence: the tree ships Apache-2.0 (`LICENSE`, `NOTICE`, `pyproject.toml`) as a placeholder until confirmed;
- the papers' borderline licence rows (CC BY-SA, NC-ND, none stated), if any transcription is to ship;
- the PyPI upload of the checked artifacts;
- the public push of the squashed commit.
