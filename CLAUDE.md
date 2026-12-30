# Tensor Engine — geometry-aware scaling engine for hyperparameter transfer

## Goal

μP-family papers (μP, Depth-μP, CompleteP, Complete(d)P, u-μP, μnit Scaling, GQA-μP, Complete-μE, HyperP, Scion, ...)
hand-derive per-parameter rules (init, multipliers, lr, Adam ε, weight decay, residual factors) for one architecture and
one optimizer. This engine **derives them automatically** for any network built from supported primitives and any
optimizer in its optimizer calculus, along width, depth, batch size, training duration (and heads / groups / experts).
It is geometry-aware: tensors carry norm types, parameters manifolds, optimizers step geometries, so unit scaling and
hypersphere training are native.

**Current focus (todo P0.10):** the engine as a library. A user traces their model, gets correct coefficients plus the
assumptions they rest on, tunes the O(1) base constants on a small model, and transfers. The engine's job ends at
coefficients; never add tuning helpers or constant estimation. Lean work serves coefficient correctness and
must be tied to the shipped engine.

## The derivation recipe

1. Every tensor gets a scale exponent per scaling axis.
2. Stability at init: activations and gradients Θ(1); input-independent weights contract like √fan_in (CLT).
3. Maximal update: each update moves its layer's output by Θ(1) (Θ(1/L) per residual block); updates correlated with
   inputs contract like fan_in (LLN). Alignment is a stated assumption, not a hard-coded truth.
4. Depth: residual multiplier L^-α (α ∈ [½, 1]) with matching lr / ε factors.
5. Optimizer calculus: how the update scales with the gradient (SGD linear; Adam / sign / Lion / Muon scale-invariant)
   sets the lr exponents, the abc-symmetry that applies, and where ε sits (ε tracks the quantity it is added to).
6. Weight decay keeps decay the size of the update; on a fixed-radius sphere the radius replaces it.
7. Batch / duration: SDE factors on top; beta1/beta2 clocks follow each group's declared slow/hybrid/fixed memory class, per parameter data exposure (MoE
   experts see B·a/N). Complete(d)P's ε ∝ √(D/B) is a recorded disagreement (`tests/references.py`).

Geometry is three independent choices (`geometry.py`): stream (pre-norm or nGPT's normalised stream), weight manifold /
optimizer (`Sphere(...)`, executed by `torch_optim.EngineOptimizer`), gauge (μP-style or unit scaling). Unit-scaling
constants come from theory (closed form or quadrature over the assumed input law), never from fits.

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
- **Calculus first.** New capability lands as a rule or an instance of a calculus proved once (primitive, axis,
  assumption, limit, moment, time; todo R10), never as a bespoke per-case procedure or proof. Per-case code and
  proofs migrate into the calculi and are deleted, with their tests, in the same change.
  A port's gate is sound and at least as tight on the goldens, not equal to the shipped value: a moved coefficient
  lands with its reason (shipped was wrong, or tighter) and a review; the port is net-negative in its area.
- **Assumptions are explicit** (`assumptions.py`, `Derivation.stated`), derived from structure where possible.
- **Formal work verifies the engine.** Each proof says what engine computation or assumption it verifies; a theorem
  about a separate model counts only as far as that model is tied to the shipped code.
- **Verified core, single source.** Soundness-critical decision procedures (bound kinds, read analysis, draw
  independence, hidden keys, and every new one) are written once in executable Lean (`formal/TensorEngine/Core/`) with
  soundness proofs, compiled into the native library the engine calls (`tensor_engine/core.py`, `tools/build_core.py`).
  No Python twin. Without the compiled core the engine takes a conservative path, sound by construction, and states
  that the core was unavailable. The Lean-model-vs-torch boundary stays covered by differential tests.
- **Proofs replace tests.** Logic compiled from the verified core is tested only at its boundaries: a few
  Lean-vs-torch differential spot checks per op, release-model conformance and a smoke test. A change that moves
  logic into the core deletes the tests it makes redundant, each with one line on what now guarantees it.
- **Certified derivations.** Coefficients are proved by checking each derivation's certificate (its LP, each row's
  rule instance, facts and stated premises, an exact dual), not by porting the Python that found them. The verified
  checker reports each coefficient certified or uncertified with its first rejected row; ported deciders are its fact
  checkers. Credit kinds follow from what is certified.
- **Lean, readable code.** No dead code, duplication, unneeded abstraction, or `;`-chained lines. One concept per module.
  Tests must test what they claim (no count-only asserts, no tolerance loosened just to pass, no silent opt-outs).
- **Short docs.** Docstrings do not restate signatures; comments are one line where possible; todo / done / findings /
  README entries are as short as their content allows. Overlong prose is bloat.
- **No backwards compatibility.** The project has no users. Never keep aliases, shims, deprecated paths or schema
  migrations, and never hold back a change because it breaks something: update the repo's callers in the same change.
- **Git, not manifests.** Generated results live outside the source tree (gitignored). One README, one status; no
  per-milestone reports or `docs/drafts` files.

## Agents

- **Only the orchestrator uses ccpool.** The main session (`docs/cloud_leads/CTO.md`) sends implementation, fixes,
  reviews and verification to the ccpool MCP (`pool_dispatch`, `pool_dispatch_many`) in place of the Agent tool; ccpool
  picks the account with the most headroom. Leads and every other pool agent never call ccpool: they use their native
  subagents (Agent tool), so each lead's work stays in one session.
  - Cloud mode: push first. A task ends in a pushed `cl-<name>` branch or PR holding its report. Leads: "do
    docs/cloud_leads/N.md" (`docs/cloud_leads/README.md` holds their rules).
  - Cloud VMs start bare (Python and numpy only). Cloud agents are allowed to install whatever they need without
    asking: the Python requirements, pytest, elan with the toolchain in `formal/lean-toolchain`, and the Mathlib cache.
  - **Nothing heavy runs on this PC.** It froze or crashed from memory on 2026-10-15, twice on 2026-11-09 and on
    2026-11-19. Tests, Lean builds, derivations and benchmarks run in a Boat sandbox ("Cloud sandboxes (Boat)" below)
    or in a cloud session. Local agents only read, write, think, use git and drive the sandbox.
    - Backstop: all local agents, their children and `ccpool run -- <cmd>` share one job capped at `local_memory_gb`
      (24 GB).
  - Keep one `ccpool watch` running under the Monitor tool while pool tasks exist (`py C:\Users\ASUS\ccpool\ccpool.py
    watch` from this checkout, longest timeout, re-arm on expiry). Each line is one task done, failed or asking a
    question: act on it. Never wait on or poll agents one by one.
  - `pool_send` for follow-ups and answers, `pool_stop` for a runaway, `pool_done` once a task is merged or abandoned.
  - A local pool agent never ends its turn while its own background job or subagent runs: a finished turn never wakes.
  - Prompts are self-contained, state the binding rules (this file), ask for the real pytest summary line, and forbid
    regenerating the execution golden (it is regenerated on the Windows reference machine). Never trust an agent's
    test claims: merge only on raw logs.
- **Codex is the workhorse** for tightly scoped work: implementation to a spec, fixes, intermediate reviews,
  verification runs, and research with a stated goal (e.g. prove this lemma). Never open-ended or taste work (what to
  build next, design choices): that stays with Claude. A lead runs it inside its Boat sandbox (`boat prompt`, below),
  many at once when the work splits; the main session also runs it locally for read-only reviews. It writes code and
  reviews; its tests and Lean builds run in the lead's sandbox.
  - Model: `gpt-6.3-astra` for everything (its limits match sol's): effort `high` for implementation, fixes and
    reviews, `xhigh` for formalisation and hard mathematics. Never run two agents on the same question: ask the one
    worker to critique and improve its answer instead (separate reviewers and referees are a different role and stay).
    Maths prompts are self-contained and live in `results/pro_prompts/`; answers are unverified until
    refereed, formalised and statement-reviewed.
    - gpt-6-pro (pasted by the user) only when the user offers it.
    - No `ultra`: it launches ~10 subagents per task and eats the plan's limits.
  - Codex on this PC runs no pytest, `lake` or `lean`; Codex in a sandbox runs them there.
  - Codex runs locally only. Without a Boat box, builds, tests and profiles run in a Claude cloud task (ccpool
    `mode="cloud"`, on the pushed branch); a lead that needs them is dispatched in cloud mode.
  - Local runs honour the model: `-m <model> -c model_reasoning_effort='"high"'` (the local config default is `low`).
  - Local: `ccpool run -- codex.cmd exec -m gpt-6.3-astra -s workspace-write|read-only -C <worktree> -o <file>
    - < <prompt-file>` (the prompt on stdin: codex.cmd truncates multi-line arguments)
    (without `< /dev/null` a background run waits on stdin forever).
  - Same prompt rules as pool agents, and the same review before merge. Every code prompt starts with
    `docs/cloud_leads/codex_preamble.md` (the generality rules and the reviewer's bar); Lean tasks with `astra_preamble.md`.
- **A separate agent reviews every change** (branch, PR) before it merges, without the author's reasoning, prompted to
  be ruthless about correctness, shortcuts and silent fallbacks, generality, code quality and bloat, including
  overlong docs. Must-fix items are fixed and the fixes re-reviewed once; a new finding then blocks only if it is a soundness bug, everything else goes to `docs/todo.md`. Never a third round. Review items whose only concern is breakage
  or compatibility are discarded. Merges and their conflict resolutions are verified by the merge train's full run, not
  re-reviewed; commits that change behaviour are reviewed. New Lean theorems also get the adversarial statement review
  (`docs/cloud_tasks.md`, "Statement quality bar").
  Verified-core code gets one statement review and one code review, never a review-and-fix loop: a hole found
  later becomes a failing test or a corrected statement.
  The lead that finishes a branch may spawn its reviewer as a native subagent from `docs/cloud_leads/review_prompt.md`
  (inputs: branch, base and head sha; it reads the diff, never the author's notes). The reviewer posts its verdict as a
  commit status on the branch's current head (`python tools/verdict.py post <sha> success|failure --task <id> --branch
  <branch>`: `te/review`, and `te/statement-review` when `formal/TensorEngine/{Proofs,Core}` change); a train squashes
  a branch only with a success at its head. The verdict holds for that head and merges of master or passed heads on it; the author cannot post,
  override or dismiss it, and disputed findings go to the orchestrator, which re-reviews one in five landed verdicts
  with another model.
- **Claude** leads, verifies (suites, goldens, probes, all in the cloud), adjudicates review findings, and runs the
  Windows execution golden here. Claude workers run on Sonnet when their output is checkable (tests, Lean build,
  differential check, measurement, a reviewer); Opus only for leads and unverifiable judgement calls. Every Agent call
  and pool dispatch names its model.
- **Git:** other sessions share this checkout. Do agent work in `git worktree`s, commit with explicit paths
  (`git commit -- <paths>`), land only with `python tools/train.py start N <branches...>` on a sandbox or cloud box
  (see its docstring); push branches freely (never force-push).
  `docs/done.md` and `docs/findings_log.md` are append-only and `merge=union` (`.gitattributes`); `todo.md` and
  `findings.md` are edited in place, never union-merged.

## Cloud sandboxes (Boat)

Builds, tests, Lean, derivations, benchmarks and long jobs run in a Boat sandbox, never on this computer.

- **Who runs where.** ccpool starts the Claude leads (local mode, on this PC) and balances the Claude accounts. Each
  lead drives one Boat sandbox and runs its Codex workers inside it. agy stays on this PC (its subscription cannot sign
  in on Boat): read-only reviews and scoped edits, with any heavy command sent to the lead's sandbox.
- **Credentials.** The Boat environment (`tensor_engine`) gives every sandbox the repo with GitHub write access, the
  Codex sign-in and the R2 cache keys; the credentials proxy is off (the owner's choice). This PC's `.env` holds the
  Boat API key. Never print any of them.
- **One sandbox per lead, shared with its workers.** The lead creates it, puts its id in every worker's prompt, and
  decides how many heavy jobs run at once on it.
- **Boat time is paid** (the $100 plan went in two days on 2026-12-06/07, 65% on a 17-box train fleet left up ~20 h).
  One box per lead, never a fleet; stop it the moment it idles. **The full suite (once per train and at the release)
  fits 1 h** (~$0.20); never sharded across boxes. Cost comes from idle boxes, not runs: never cut coverage to save
  minutes, remove re-runs of unchanged inputs instead. A user hook (`D:/tools/claude-hooks/boat-guard.js`) enforces it:
  each session owns one box, named `lead-<first 8 chars of its session id>` (the hook says the name); it refuses a
  second box, another session's box, fork/run/rename, more than 8 boxes up, a $30 rolling-24 h budget, extends past
  2 h and disabled auto-stop. Never route around it (scripts calling the CLI included).
- Docs: https://docs.boat.dev/llms.txt. Prices and limits: run `boat limits`; never quote prices from memory. The CLI is
  `C:\Users\ASUS\.ascii\bin\boat.exe`.
- Create: `id=$(boat new --type xlarge --json | jq -r 'select(.event=="ready") | .id')` (16 vCPU, 32 GB). It clones
  the repo at master; it auto-stops 1 h after create or resume. Extend by 2 h at most, and only while a job still
  runs.
- Codex worker: `boat prompt "$id" --provider codex --model gpt-6.3-astra --reasoning-effort high --new "<prompt>"`
  (streams until the turn ends; `--json` for events). Each `--new` is its own conversation, and several run in parallel
  on one box. `boat conversations "$id"` lists them, `boat events "$id"` follows one, `--resume <id>` continues one.
  Hard maths: `--reasoning-effort xhigh`. Always pass `--model`: Boat's default is an older
  model. Workers work in their own clone or git worktree on the box and push their branch; the lead reviews and merges.
- Sync local edits: `boat push "$id" .` (git-tracked files, to `/home/user/<dir>`), or push a branch and fetch it there.
- Run: `boat exec "$id" --cwd <dir> "<cmd>"` (30 s timeout; `--timeout 0` = no limit). Long jobs:
  `boat exec "$id" --detach "<cmd>"`, then `boat exec "$id" --status <pid>`.
- Setup once per sandbox: a venv with `pip install -e '.[torch,dev]'`, elan with the toolchain in
  `formal/lean-toolchain`, `python tools/build_core.py` (the verified core; the suite fails without it), then
  `python tools/lean_cache.py build <targets>` (fetches the shared module cache).
  Keep the sandbox stopped, not deleted, to reuse it (`boat resume "$id"` takes seconds).
- Always pass the sandbox id: `current` does not work in a non-interactive shell.
- When done: `boat stop "$id"` (keeps the disk for at least 14 days) or `boat delete "$id" --yes` (erases it).

## Tests and experiment protocol

- The pre-merge gate (`tools/premerge.py` via `python tools/train.py start N <branches...>`) must fit 15 min on one
  xlarge at `-n 14`: it runs the always-on behaviour gates plus the tests whose recorded coverage reaches the change,
  and falls back to the full suite when the change is unmapped. The full suite runs after each landed train on the new
  master (and at release) and records the times; in map mode instead (master `REFRESH` commits past its newest
  coverage map, or that map selects the whole suite), it records the map. A red master is fixed or reverted before
  the next train. Details:
  `premerge.py`'s and `train.py`'s docstrings. `tests/test_file_times.py` fails a scheduling unit above 1,200 s.
  Master's known failures live in `tests/known_reds.txt` (it only shrinks; an addition needs a reviewed PR).
- No change increases suite time: a branch that adds test cost removes at least as much elsewhere
  (`tests/suite_budget.json` ratchets down after each landed train; the train refuses a positive delta, except that a
  branch changing a shared test helper is not timed: the post-merge budget check judges it).
- Every test names the shipped behaviour it protects (coefficients, refusals, stated assumptions, public API, generated
  Lean/claims currency) and no cheaper test protects it already; otherwise it is deleted. Not tests: tests of test-only
  code no rule here relies on (the scheduler and caches the suite runs on keep theirs), audits of `experiments/` code,
  Monte Carlo of a Lean-proved claim no engine rule reads, one rule repeated over sizes, seeds or optimizers it does not
  read.
- Protect the last effective check, not every check: a test may be deleted, shrunk or relaxed only when a named
  surviving check (a test, a plant, the derivation golden, a Lean proof the engine reads) still catches every regression a
  user could observe. Numerical illustrations of proved theorems and pins of internal representation (generated-code
  numbering, prose, ordinals) go under the same condition, not as an exemption from it. Never weaken a proof's meaning,
  a check's statistical power at its calibrated operating point or certificate soundness. Each cut names its surviving
  check; no blanket tolerance increase.
- Experiments that validated a finding are not kept as tests; the finding stays in `docs/findings*`. The release
  replicas' rules are frozen by the derivation golden (`tests/golden/`); their width gate is an experiment
  (`experiments/release/replica_gate.py`).
- Every primitive and optimizer transform has a numerical conformance case (`tests/test_conformance.py`). A
  primitive's case retires once every claim it declares is Lean-credited and its torch op is primcheck-differentially
  checked. A case's power to see its rule is the conformance check's plant, not a per-case mutant.
- A shipped check, and a test-side audit that is a shipped rule's only check, has a planted fault and a clean case
  (`tests/plants/`); a bool verdict names its polarity (`tensor_engine.checks`). A check in the verified core has its
  soundness proof instead.
- A shipped check's statistic is calibrated against its null at the operating point; a closed-form null replaces the
  simulation. No fuzzers: a bug class worth hunting gets a decision procedure proved in the verified core.
- Constants are selected on held-out data; baselines are tuned per condition; three seeds before a claim enters
  findings; validate the shipped code path, not a reimplementation.
- A conformance or first-step miss beyond its calibrated band is a failing test or a listed known miss
  (`tests/known_misses.py`: the list only shrinks, and is empty for the release models at release), never a todo line.

## Published rules are references, not ground truth

Papers contain errors (Complete(d)P found CompleteP's embedding ε) and disagree. Never tune or special-case the engine to
match a table. `tests/references.py` records each paper's claim separately from the engine's derivation; a mismatch is a
finding to explain (engine bug, differing assumption, or paper error), resolved in theory first, then by experiment.
**Check every rule you attribute to a paper against `docs/papers/`** (source-anchored to the arXiv TeX); never state a
paper's rule from memory.

## Where things are

- `tensor_engine/`: `graph` / `exponents` (IR), `primitives/` (one rule per op), `calculus` (optimizer transforms),
  `solve` (exact-rational LP, desiderata, envelopes), `parameterization` (gauges, `Rule`), `sde` (batch / duration),
  `rulelang` (the rule language the ported primitives' rules are written in, generated into `Rules/Gen.lean`),
  `frontend` (fx trace with a graph-equals-model check) and `codegen` / `torch_bridge` (init, groups, multipliers),
  `rules_data` (JSON export), `validate` (conformance on `GraphModel` and on the user's module), `torch_optim`
  (`EngineOptimizer`), `tp/` (Tensor Programs limit calculator), `claims/` (single-source
  claims). Public API: `tensor_engine.__all__`.
- `formal/`: Lean 4 + Mathlib proofs. `tensor_engine/claims/` holds each claim; `python -m tensor_engine.claims --write`
  generates `formal/TensorEngine/{Generated,Axioms}/`. Proofs in `Proofs/`, executable ops in `Ops/` (bridged in
  `OpsReal/`), checked against `torch_ops.py` by the `primcheck*` exes and `tests/test_lean_differential*.py`.
  `tests/test_claims*.py` fail on stale generated files, a rule not computing from its claim, or any `sorryAx`.
  After moving Lean declarations, `python tools/lean_imports.py --write` checks and rewrites direct imports from
  declaration dependencies and axiom-print obligations
  (a test checks it; `tools/lean_import_graph.py --changed <module>` prints a change's rebuild size).
  Checklist: `docs/formalization.md`. Toolchain: `ELAN_HOME='D:\Lean\elan'`, PATH `/d/Lean/locked` then
  `/d/Lean/elan/bin`. Always go through `/d/Lean/locked/lake` (max 2 concurrent builds, `LEAN_NUM_THREADS=6`); never
  call `/d/Lean/elan/bin/lake` directly (parallel builds froze the PC on 2026-10-03).
- Generators (tests check staleness): `python -m tensor_engine.claims --write`,
  `python -m tensor_engine.claims.tp4_fixture --write`, `python -m tensor_engine.claims.coefficient_certificates
  --write`, `python -m tests.gen_rulecheck_claims`, `python -m tensor_engine.rulelang --write`,
  `python -m tools.formalization_map --credit` (the claims' Lean credit, `Rule.verification`); behaviour goldens:
  `python tools/behaviour_dump.py derivation --update [--only SHARD]` (one file per grid graph), `... execution
  --update` (Windows only). `docs/formalization_map.md` is train-only (`python -m tools.formalization_map --write
  docs/formalization_map.md` on a train's verified head); task PRs never edit it.
- Tests: `python -m pytest -n 14 --dist loadfile --basetemp=<dir>` (README); `--verdicts PATH --record-times`
  refreshes `tests/file_times.json` (a train does it).
  Lean builds: always `python tools/lean_cache.py build [targets]` (fetches the shared module cache, builds, uploads;
  uses the `R2_*` variables, without them it warns and builds locally), so a fresh VM rebuilds only what changed. `--no-cache` for release verification.
  On Windows set `PYTHONUTF8=1` for scripts that edit docs.
- Docs: `docs/todo.md` (prioritised, keep current), `docs/done.md`, `docs/findings.md` (current beliefs and open
  questions, with an index into `docs/findings_log.md`, newest first: add an entry when validation contradicts or
  refines the theory), `docs/formalization.md`, `docs/papers/` (paper references; they win over `docs/research/`
  notes), `docs/research/` (interpretive notes), `references/` (gitignored reference implementations and paper TeX).
