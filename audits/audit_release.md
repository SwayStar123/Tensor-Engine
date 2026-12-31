# Audit: the release replica gate and the release tree (2026-12-31)

Read-only, on origin/master b7a039b1a9. Nothing was built or run; every statement is from reading the code
(`git show origin/master:<path>`). Reproducers are for a sandbox. Scope: `experiments/release/replica_gate.py`,
`tests/coverage_replica.py`, `tests/known_misses.py`, `tools/release_tree.py`, `tools/release_files.txt`,
`tools/formalization_map.py::release_rules`, `experiments/release/{coord,arms,premises}.py` (skimmed: `gates.py`,
`train.py`, `sweep.py`), the replicas in `experiments/models/`. Not repeated: `audits/audit_replicas.md` (optimizer
mismatch, rank crossover, Balanced decay), `audits/audit_conformance.md` (depth range, zero-bias credit, seeds).

Count: soundness 4 (one SUSPECTED), wrong-coefficient 0, over-refusal 0, quality 6.

"Soundness" here means: a wrong release rule, or a release model not conformant, can pass the path that decides
"conformant" or "ships". No finding shows a wrong coefficient.

---

## 1. The export is blocked only by listed misses; a failing or never-run gate does not block (soundness)

CONFIRMED-BY-READING.

**What.** `tools/release_tree.py:206-214` adds `release_blockers()` to the blockers, and
`tests/known_misses.py:227` returns the `MISSES` entries with a `model`. Nothing else connects the gate to the
export or to the credit:

- `experiments/release/replica_gate.py` fails on lost coverage, on an unlisted miss, on a refused second sweep and on
  a planted fault that is not seen. None of these is a `Miss`, and the gate writes no artefact the export reads.
- Kimi K3 has no listed miss, yet its gate fails (todo R1: coverage lost on 53 of 60 parameters; R9 "until then it
  fails, not listed"). `release_blockers()` holds nothing for it.
- `tools/formalization_map.py:2859` renders `failed(rules, model_misses(model))`. For `kimi_k3` that is the rules
  unchanged, so its coefficients keep their full credit level in the formalization map while its gate fails.
- Once O21 closes the 8 DeepSeek rows, `release_blockers()` is empty and the export sees no conformance blocker,
  whatever either gate returns.

**Reproducer (box).**

```python
from tests import known_misses
from experiments.release import replica_gate
known_misses.MISSES = tuple(m for m in known_misses.MISSES if not m.model)   # O21 closed
assert known_misses.release_blockers() == []                                 # the export's only conformance input
print(known_misses.model_misses("kimi_k3"))                                  # [] on master today
print(replica_gate.main(["--model", "kimi_k3"]))                             # 1 (lost coverage), per todo R1 / R9
```

**Expected.** A release model whose gate fails, or was not run at this commit, blocks the export and fails its
coefficients (`Level.CONFORMANCE_FAILED`, or a level saying "not measured").
**Actual.** Blocked only while a hand-written `Miss(model=...)` exists.

**Fix.** The gate writes a record per model (commit, cells per status, problems). `release_blockers` and
`release_rules` read it: a missing record, a stale commit or a non-empty problem list is a blocker and a
`conformed(...)` charge. `verification.conformed` already takes `coverage` cells; `release_rules` should use it
instead of `failed(rules, model_misses(model))`.

## 2. The gate measures a different derivation and a different loss from the release rules (soundness)

CONFIRMED-BY-READING for the difference; that a rule or crossover differs between the two is SUSPECTED (not run).

**What.** Three objects are called the release model's rules:

| | trace | objective | rendering |
|---|---|---|---|
| gate (`tests/coverage_replica.py:30-33`) | `REDUCED[model]`, 2 x 64 ids of 256 | none | `parameterize(d, ADAM)` |
| credit (`tools/formalization_map.py:2850-2856`) | same | `CROSS_ENTROPY` | `MultiplierFree()`, `training=engine_training(d)` |
| trained (`experiments/release/arms.py:327-331`) | release sizes, `Dims`, vocab, 8 x 1024 | `CROSS_ENTROPY` | as the credit row |

- With no objective, `module_conformance` reads gradients and first steps against "a class-centred Gaussian
  cotangent ... a probe, not the user's loss" (`tensor_engine/validate.py:919-922`, `_cotangent` at 898-916). The
  release rules are derived and trained under cross-entropy, whose logit cotangent is p - onehot.
- `objectives.seed_attained` (`tensor_engine/objectives.py:49-62`) answers differently for an undeclared law and
  for cross-entropy, so the two derivations do not rest on the same premises.
- The sign reads' meetings rest on `INDEPENDENT_COTANGENTS`. The gate measures them on a Gaussian probe, which
  satisfies that premise by construction; the cross-entropy cotangent is rank-limited by the targets.
- The 8 listed misses are keyed by parameter name and applied to the cross-entropy rules, though measured on the
  other derivation.

**Reproducer (box).**

```python
import torch
from experiments.models.frontier import REDUCED
from experiments.release import arms
from tensor_engine import ADAM, MultiplierFree, derive_for, parameterize, trace
from tensor_engine.objectives import CROSS_ENTROPY
from tests.coverage_replica import derived
rep = REDUCED["deepseek_v41"]
torch.manual_seed(0)
t = trace(rep.build, lambda m: (torch.randint(0, 256, (2, rep.seq)),), None, {"idx": "BT"}, axes=rep.trace_axes,
          objective=CROSS_ENTROPY)
d = derive_for(t.graph, ADAM)
gate_t, gate_d, gate_rules = derived("deepseek_v41")
print(gate_t.graph.objectives[gate_t.graph.loss_inputs[0]].law)              # None: the Gaussian probe
print(set(map(str, d.stated)) ^ set(map(str, gate_d.stated)))                # premises that differ
print({k: v for k, v in d.crossovers.items() if gate_d.crossovers.get(k) != v})
released = parameterize(d, ADAM, MultiplierFree(), training=arms.engine_training(d))
print({n for n in released if (released[n].lr, released[n].eps) != (gate_rules[n].lr, gate_rules[n].eps)})
```

**Expected.** The gate measures the derivation whose rules are credited and trained: same objective, same
rendering.
**Actual.** `law is None`; the other three prints are to be read on the box.

**Fix.** One builder of a release model's (traced, derivation, rules), used by the gate, `release_rules`, the
derivation golden and the demos. `coverage_replica.derived` passes `objective=CROSS_ENTROPY` and the engine arm's
rendering.

## 3. A row too noisy to judge passes the gate; no floor on what was identified (soundness)

CONFIRMED-BY-READING.

**What.** `replica_gate.gate` (lines 78-99) raises a problem only for a FAILED cell, a listed cell that does not
fail, or `Cell.lost`. `lost` holds the five `validate.Unresolved` kinds only (`validate.py:264-271`). A cell that
is UNDERPOWERED, UNDETERMINED, UNCHECKED or CONSISTENT without one of those kinds returns no problem, and the gate
prints "every width cell is as listed". Its docstring says so ("or an underpowered row passes").

- `coverage._outcome` (`tensor_engine/coverage.py:64-76`) fails a row only beyond 0.25 + k se. With 8 seeds, fixed
  (no looks, no `seeds_needed` rerun), a row with a large spread cannot fail.
- `coord.py`'s gate 1a.1 treats the same condition as FAIL at its cap (`decide`, lines 1314-1344). The release-tier
  gate for the replicas is weaker than the coordinate gate on that point.
- `_planted` (lines 150-172) checks only that one hand-picked decided row fails when moved by 1.0 with its measured
  se. It never asks how many cells are PASSED, BOUNDED or ONSET.

**Reproducer (box).** The gate's own plant, with the spread a noisy row has:

```python
import dataclasses, math
from experiments.release import replica_gate as g
from tensor_engine.validate import Check
model = "deepseek_v41"
result = g.measure(model, 16.0)
c = next(c for c in result["width"] if isinstance(c, Check) and c.quantity == "update" and c.undetermined is None
         and math.isfinite(c.engine) and g.gate(model, c.name, g._cells(model, c.name, result), result) == [])
result["width"] = [dataclasses.replace(x, measured=x.engine + 1.0, se=1.0) if x is c else x for x in result["width"]]
print(g.gate(model, c.name, g._cells(model, c.name, result), result))        # predicted: []
from tensor_engine.coverage import counts
from tensor_engine.coverage import coverage
print(counts(coverage(g.declared(model), g.derived(model)[2], g.measure(model, 16.0), ("width",))))
```

**Expected.** A full exponent off the derivation is a problem or a stated "not judged", and the gate's pass states
how many cells it identified.
**Actual (predicted).** `[]`: the cell is UNDERPOWERED. The second print shows how many of the cells a pass would
rest on; if most are not PASSED / BOUNDED / ONSET, the pass says little.

**Fix.** An underpowered identifying row is a problem unless more seeds are run to `Check.seeds_needed` (the looks
`coord.py` already has). The gate reports cells per status and fails a parameter with no identified cell that is
not explained by the derivation (refused rule, open coefficient).

## 4. The gate reads open-lr rows past their meeting; a release run sits before it (soundness, SUSPECTED)

Reasoned from the code and the registered sizes; not measured.

**What.** `test_the_derived_p_eff_puts_the_width_sweep_across_each_open_lrs_crossover`
(`tests/test_conformance_coverage_replica.py:197-209`) requires each open lr's sign-coherence meeting to lie
inside widths 64-256 at the gate's 128 positions, and `_merged_rows` (`coverage.py:176-199`) then reads those rows
from the second sweep, past the meeting. That is the branch with fan-in above P_eff.

- The demo trains at widths 256-2048 with batches of 1024-token sequences. Unless P_eff there is below the
  fan-in, every width is before the meeting: the other branch of the same envelope.
- So the lr branch the demo executes is the one the gate reads over at most the first sweep's sub-meeting widths,
  which it discards as crossed.
- The measured widths (64-256, second sweep to 1024 at `--widest 16`) overlap the demo's range only in the second
  sweep.

**Reproducer (box).** For each `open_lrs(model)` name, print `finite_width.report(...)`'s side per width at the
gate's counts and at the demo's (`finite_width.counted` with the demo's batch and sequence, widths 256-2048).

**Expected.** The gate reads the branch the claim uses, over a range that reaches it.
**Fix.** Gate both sides of each located meeting: add a build whose positions put the sweep before the meeting
(more positions per step), and require a decided row on each branch.

## 5. `release_tree.main` writes the tree although files are refused; today that drops 7 engine modules (quality)

CONFIRMED-BY-READING.

**What.** `main` (lines 209-212) prints "refused by default" for files neither listed nor excluded, then exports
anyway unless another blocker exists. On origin/master the manifest does not list:

- `tensor_engine/steps.py` (imported by `defn/{diff,laws,lipschitz,regions,rules,run}.py`, `claims/__init__.py`)
- `tensor_engine/primitives/step.py` (imported by `primitives/__init__.py:52`)
- `tensor_engine/aten_lowering.py` (imported by `frontend.py:72`)
- `tensor_engine/step_transport.py`, `tensor_engine/defn/entry_map.py`, `tensor_engine/action.py`,
  `tensor_engine/stock_reading.py`
- `formal/TensorEngine/Proofs/Core/TimeProgramMean.lean`, `formal/TensorEngine/Proofs/TransposeStein.lean`
- 14 test files, `tools/premerge.py`

An exported tree would fail at `import tensor_engine`. `tests/test_release_tree.py:43`
(`unreviewed(head, EXCLUDE) == []`) must be failing on master; under the landing rule a node failing on master is
never blamed, so the gap persists across trains.

**Reproducer.** `git show origin/master:tools/release_files.txt | grep -c "tensor_engine/steps.py"` gives 0;
`python tools/release_tree.py <empty dir>` lists the 27 refused files and (with the other blockers cleared) writes.

**Fix.** `refused` joins `found` (a blocker). Add a check that every module a listed Python file imports is
listed, and every Lean import of a listed Lean file.

## 6. Dense Llama is "ready" with no gate of this kind (quality)

CONFIRMED-BY-READING for the exemption; that it would lose coverage is SUSPECTED.

`MODELS` (`tests/coverage_replica.py:19`) keeps only release models in `REDUCED`, so `"llama dense"` is never
measured by the gate. `test_every_release_replica_is_gated` compares `PARAMETERS` with `MODELS`, both without it.
`experiments/demos/PROTOCOL.md:30` says "ready" and cites no run; the source is the one-off measurement of findings
2026-10-30, before per-parameter coverage and lost-coverage existed (2026-12-09). `tests/test_finite_width.py`
(`test_the_release_dense_model_reads_the_collision_p_eff_only_where_its_premise_holds`) says every sign read after
a token-mixing op has an undetermined crossover on that model, which is the condition that loses coverage on K3.

**Fix.** Run the same gate on the dense proxy (CPU sizes of `experiments/release_models.py`) and state its cell
counts in the readiness table.

## 7. Listed replica misses pin nothing (quality)

CONFIRMED-BY-READING. The 8 `Miss` rows of `replica_group("deepseek_v41")` have `value=None`
(`tests/known_misses.py:183-195`); `gate` accepts any FAILED status for a listed cell. A listed lr cell measured at
-0.49 that moves to +2, or gains a second failing check (its `update` row beside its `delta` row), is still "as
listed". Other groups pin a `Mean` or a cap. **Fix.** Pin each listed cell's failing checks (quantity, name) and
its measured slope with a band, as `slope_null.Mean` does.

## 8. Shipped release files that cannot run or cite a test that does not exist (quality)

CONFIRMED-BY-READING.

- `experiments/mhc_gate_terms.py:35`, `experiments/mhc_mixing_gradient.py:35`,
  `experiments/router_change_terms.py:43`: `from tests.coverage_replica import _example` - the name is
  `_example_of(model)`. ImportError. These are the scripts behind the causes cited for the 8 listed misses
  (`_ALPHA_PRE`, `_ROUTER`), and all three are in `tools/release_files.txt`.
- `tools/core_differential.py:134` imports `tests.frontier_replicas_shared`, which does not exist.
- `experiments/release_models.py:7-8` says the CPU configs' rules "must equal the released ones
  (`tests/test_release_checks.py`)". No such file; only `tests/test_finite_width.py` uses `release(..., cpu=True)`
  and it does not compare rules. The equality is unenforced.
- `docs/todo.md` R1 / R9 and `experiments/demos/PROTOCOL.md:31-32` name
  `tests/test_conformance_coverage_replica.py` as the gate. That file "needs no replica measurement"; the measured
  gate is `python -m experiments.release.replica_gate`, run by no test or tool.
- `experiments/models/frontier.py:3-4`: the reduced forms' dropped parts are "covered by the full tier only".
  There is no tier; no test or gate measures `REPLICAS["kimi_k3"]` (3 KDA layers) along width.

## 9. Replica departures from the published models that are not recorded (quality)

From two reading passes against `docs/papers/` and, where the paper note is silent, `docs/research/frontier_*.md`
(interpretive; marked R). `tests/references.py` has no DeepSeek-V4.1 entry. Replica side CONFIRMED-BY-READING;
the published side for R items is SUSPECTED.

DeepSeek-V4.1-Flash (`experiments/models/deepseek.py`):
- Encoder layers each own their KV, gate, norm and indexer (338-339); the note's Reindex / Reuse modes share the
  source layer's KV and indexer K. The docstring mentions reuse for the decoder only.
- Every decoder layer has its own indexer key projection (173, 186); the note shares it.
- Output projection rank is d/4 at 2 groups (144-145), growing with width; R: fixed rank, more groups in the
  larger models. Query latent d/2 (206); R: sublinear in d. These set which matrices have a growing fan.
- No expert balancing: `balance` is a zero buffer nothing updates (118). `BALANCED_EXPOSURE` is stated, so this is
  a premise the run does not establish, not a silent one.
- R: no SWA-only first encoder layers; an extra learned collapse before the global KV (372, 385).

Kimi K3 (`experiments/models/kimi.py`):
- MLA query latent is d/2 (87-88) while the KV latent is fixed at 16 (40); the docstring lists the fixed sizes
  and does not say the query latent grows. R: published values at one size only.
- Block AttnRes block is `kda_layers + 1` layers (2 reduced, 4 full); the paper has blocks of 12.
- The decay gate stores e^A initialised to 1 (66, 77); the paper initialises A to 0. Under weight decay the
  stored value is pulled to 0, not to e^A = 1.

Matches worth recording: fixed head dim with heads growing, sigmoid top-k router renormalised, shared experts,
NoPE, untied embeddings, sparse MoE executor equal to the traced path (`arms.assert_fast_matches_reference`).

**Fix.** A `tests/references.py` entry per replica listing each departure and whether it moves a width exponent;
word the demo claim as "a replica of these mechanisms".

## 10. Baseline arms clip a gradient norm that includes the indexer's KL gradient (quality, SUSPECTED effect)

`experiments/release/train.py:669-670` clips the global norm over `model.parameters()`; `sweep.py:430` sets clip
1.0 for SP and muP and none for the engine arm. PROTOCOL "Models" says the indexer "receives only this signal and
the rest of the model only" the LM loss; under clipping the indexer's gradient scales every other parameter's
step in the baseline arms. Not an engine rule; it bears on the baseline's fairness. **Fix.** State it, or clip the
two losses' parameter sets separately.

---

## Checked and found consistent

- `coord.py` gate 1a.1 compares measured slopes with the arm's own derivation (`arms.predicted`), not the engine
  with itself; a refused evaluation, an undetermined row or a conformance error fails; both models are in
  `LOOKS_PENDING`, so `--gate` refuses until the selector pilot registers looks.
- `premises.py`: a failed read on any rank refuses on every rank; evidence is bound to code, seed, init digest
  and executed path; a checkpoint's evidence is reused only for the same draw.
- `arms.make_groups` refuses a rule AdamW does not execute, an ungrouped trainable parameter and a group missing
  a hyperparameter.
- `gate`'s list can only shrink: a listed cell that stops failing is a problem, and a listed name absent from the
  rules is a problem.
- The manifest lists no file absent from HEAD.
