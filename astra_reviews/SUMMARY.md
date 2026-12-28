# Test necessity and certification review

**Replace the blanket ban on weakening tests with a rule that protects the last effective check of each shipped behavior.** For each proposed cut, identify the regression a user could observe and the surviving check that would catch it. A proof can replace a numerical illustration of its theorem. It still takes evidence to show that the engine sent the right operands, used the proved side, stated the premises and executed the advertised rule. The norm-gain findings below show why those boundaries matter.

## Part A · Five test slices

The five manifests cover **250 distinct files and 3,985 named tests or parametrized families** at `origin/cl-bundle-fixes` (`5f9a01517c`). I matched the report tables against the source names, including imported and factory-created tests. Each family counts once. The three final reports supersede their drafts.

| Report | Files | Families | KEEP | DELETE | SHRINK | RELAX? |
|---|---:|---:|---:|---:|---:|---:|
| [N1](N1.md) | 44 | 602 | 388 | 124 | 65 | 25 |
| [N4](N4_final.md) | 50 | 708 | 505 | 86 | 94 | 23 |
| [N7](N7_final.md) | 51 | 861 | 574 | 123 | 139 | 25 |
| [N8](N8.md) | 53 | 959 | 710 | 107 | 99 | 43 |
| [N9](N9_final.md) | 52 | 855 | 604 | 114 | 110 | 27 |
| **Total** | **250** | **3,985** | **2,781** | **554** | **507** | **143** |

### What the timing data support

Recorded worker-seconds from [file_times.json](../tests/file_times.json), grouped by [scheduler unit](../tests/schedule.py). A unit gets a verdict only where its work can be assigned to that verdict. Only the conformance cases, plants, Lean generality audit and replica coverage have timings below file level. The 1,601 keys of one plant family, for example, contribute nine SHRINK units and 1,592 KEEP units.

| Slice | KEEP | DELETE | SHRINK | RELAX? | Mixed | Total |
|---|---:|---:|---:|---:|---:|---:|
| N1 | 1,679.2 | 0.0 | 138.7 | 0.0 | 8,892.1 | 10,710.0 |
| N4 | 3,974.4 | 1,226.1 | 1,342.2 | 0.0 | 4,168.4 | 10,711.1 |
| N7 | 44.0 | 176.9 | 248.6 | 0.0 | 10,242.2 | 10,711.7 |
| N8 | 437.4 | 25.4 | 3,527.3 | 89.8 | 6,631.2 | 10,711.1 |
| N9 | 242.9 | 880.9 | 2,697.7 | 0.0 | 6,888.9 | 10,710.4 |
| **Worker-seconds** | **6,377.9** | **2,309.3** | **7,954.5** | **89.8** | **36,822.8** | **53,554.3** |
| **Units** | **1,656** | **27** | **249** | **34** | **187** | **2,153** |

**DELETE** measures the historical cost of 19 whole files and eight individually timed cases. **SHRINK** measures work worth reducing, some of which must remain. Mixed units contain further opportunities with no defensible per-test price. These totals cannot predict wall time or net savings. Shared setup can move to surviving tests. The snapshot has `wall: null` and 12,730 historical items. For example, it gives `test_scale.py` one item for eight current functions. Seven units in these slices exceed the historical 1,200 s cap, including the 3,015.0 s bare conformance key, which cannot safely be charged to either current unparametrized test.

### Strongest deletions

1. **Remove four replica families worth 843.2 s** in [N9 §1](N9_final.md). The model list and parameter counts check the release experiment. Two more families repeat effective-position branch selection and crossover handling. Keep the narrow controls in [test_conformance_coverage.py](../tests/test_conformance_coverage.py#L785), the derivation golden and a real premise-refusal check. The golden alone cannot show that refuting one site blocks exactly its dependent rules.
2. **Retire 1,211.4 s of private predictor studies if their numerical accuracy is outside the supported contract.** [N4 §§3, 6](N4_final.md) covers `test_pool_shared_gram.py` (797.9 s) and `test_first_step_norm_statistic.py` (413.5 s). The cost of this choice is losing drift detection for those gain predictions. Keep public measurements, pool and norm premises, actual execution and listed misses. Keeping these studies leaves **1,097.9 s** in separately timed DELETE units.
3. **Remove demonstrations and experiment harness tests.** [N7](N7_final.md) identifies 114.9 s in sign-response counterexamples and two proof illustrations, plus 39.1 s in release coordination and telemetry. [N1](N1.md) identifies three large CLT simulations and 480 random fixed-point sweeps inside mixed files. Preserve the direct sign, exponent, execution and deterministic transition checks.
4. **Remove duplicate checks with a stronger surviving witness.** Seven clean cases in `test_copies.py` repeat the [watched fault and clean pairs](../tests/plants/copies.py#L116). The activation refusal in N9 repeats [the scale-class plant](../tests/plants/refusals_4.py#L698). N8's repeated uniqueness submissions are covered by N9's `test_core_accepts_the_certified_derivations`. Retain the graph-to-solver and report checks.

The two primcheck B/C wrappers account for 17.3 s that can shift to D, which reads all four groups. Preserve parallel replay and the aggregate witness check. Excluding both those wrappers and the two private studies leaves **1,080.6 s** in the remaining DELETE units. Preserve shared fixtures such as `test_demos_dryrun.tiny` used by `test_norm_eps_dominance.py:1492`. Move the off-trace decay and two beta-complement assertions from the release trainer to a small public group test before dropping that harness.

### What can be relaxed or made smaller

* **Relax representation pins first.** In N4, let FX ordinals vary while requiring the same rejected operation and feature counts. Allow different replay register numbering while checking linear work on a shared DAG and sensitivity to a changed leaf. In N1 and N7, compare descriptor and claim values while retaining mutation isolation, exact exponents, diagnostic scope and remedies.
* **Keep proof meaning exact.** In N8, the 89.8 s of separately timed RELAX? checks can accept equivalent Lean syntax if the admitted activations, exclusions, inequalities and claim links remain verified. In N9, allow revised prose while preserving centred versus radial hypotheses. Keep generated-file currency, exact duals and numerical enclosure sides. No blanket tolerance increase is justified.
* **Shrink repeated work first.** N8 identifies 2,209.7 s of witness and divisor sweeps. Preserve distinct live rewrites and refusal paths, with N7's complete returned-term scan. Retain a calibrated execution comparison for the 1,217.9 s RoPE correlation test. In N4, target 1,119.6 s across nine expensive plants by selecting discriminating sites directly.
* **Protect statistical power.** N7's 4,302.9 s spread-attention file is mixed. Batch the trials while keeping both nulls and the detection thresholds. A Student quantile alone does not calibrate the log of masked variance averages. In N1, share pre-update work only for identical executions. Keep optimizer-specific damping, rank and alignment decisions.

## Part B · Certification integration

### [G1 · Soundness](G1.md)

**Two MUST-FIX findings** in the review of `9c3e17ea51...b4b2cbbd16`. Both concern what a reported certificate establishes beyond the exact LP theorem.

1. **Fixed-count cancellation.** The new branch specialization exposes an existing omission. Two nearly opposite normalized rows can yield a gain gradient of order 1/N while the strict path reads exponent 0. Python's `sum term moments` excludes this case. The checker must require and report that condition even for a fixed count, or prove equivalent lower evidence. See `Core/Linear.lean:581–617` and `Generated/Readings.lean:774–779`.
2. **Shared gain updates.** A shared SGD gain can move at the predicted scale overall yet move one norm's output by a factor 1/N less. The new passthrough rows need per-use energy evidence and the applicable floor conditions. The example breaks an attainment witness. It does not establish a changed LP optimum. See `Generated/Readings.lean:757–758` and `Proofs/Core/NormEntries.lean:36–95`.

G1 also flags lower-condition propagation, coherent-sum orientation and the scope of sampled norm assumptions. Its hand-traced scenarios establish no incidence among the reported 162 certified exponents. A gradient verdict is counted separately.

### [G6 · Coverage](G6.md)

The supplied **162/355** leaves 193 entries. The three named first blockers sum to **191** (87 other, 78 update attained, 26 unstated premise). Two given inputs fit the model counts, but the aggregate alone does not identify them. The following reach estimates overlap later blockers. No new strict verdicts were measured.

1. **Start with scoped depth premises and channel filtering.** Apply checked untied-depth evidence only to the relevant residual claims. Check an attained contribution only if its terms or emissions reach the requested variable. Keep replay errors and ordinary requirements. Up to 113 stack exponents are candidates under the inferred mapping. An earlier probe moved 86 deep-transformer exponents on to an attention-divisor blocker.
2. **Trace the 78 update blockers to the failing edge.** Dense Llama is the likely cohort. Eliminate unused auxiliary variables only with a checked projection. For live backward paths, require the actual product evidence or a stated spectral premise. Shape alone is insufficient.
3. **Remove unread dependencies in step replay.** Prove independence from unused exact-minimum variables before omitting them. The transformer alone has 19 gradient and 19 epsilon candidates. These are separate from the exponent census.

Repair G1 first, then compare strict verdicts by model, solve, kind and variable. Record lost, gained and newly conditional results separately. This was a read-only source review apart from the requested reports. No tests, Python, derivations, builds, Lean or Lake ran.
