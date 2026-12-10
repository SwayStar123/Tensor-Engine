# Audit: coherence / copies / parity / invariance / lineage / dependence / capture hooks (2026-12-10, read-only)

Nothing was run. "(inf)" = inference. Master b544cda399.

**How measured.** Lines per hook per kind: awk over `tensor_engine/primitives/*.py` (minus `base.py`, `dependence.py`,
`gaussian_input.py`; 44 kind modules), counting non-blank lines (docstrings and comments included, `    # -----`
section banners excluded) from `    def <hook>(` to the next class-level `def`/decorator/assignment. Result: 270 overrides
in 43 kinds, **1,288 lines** (the census's ~1.4k; `grouped` has none, it inherits). 183 overrides are <=3 lines (403
lines, 31%); 30 are >=10 lines (535 lines, 42%): `linear.init_parity` 37, `mix.init_parity` 39, `contract.init_parity` 30,
`linear.lineage` 28, `mix.copy_backward` 31, `reshape.lineage` 23, `hyper_residual.copy_backward` 22, `norm.copy_backward` 20,
`norm.invariance` 20. Class split (a-e) is my reading of each override, ~+-5% per hook; a: index structure alone; b:
second-moment/Gram fact; c: parity / Hermite structure of a scalar function; d: optimizer / training state; e: op-specific.

## 1. Shared machinery the hooks feed (what a calculus would re-home, not delete)

- `provenance.py` (2,497 lines): a per-source **Z2 parity algebra** (`Parity`, odd/mixed/even bit masks, `:73-170`;
  `par_mul` product, `par_merge` sum, `par_generic` arbitrary nonlinearity, `par_even` derivative of an odd map). An
  odd product is an exactly-zero moment (`odd_product :164`). This is a restricted Gram table: entries are only
  "exactly 0" or "unknown", no exponents. `_sweep :658` calls `init_parity`, `law`, `lineage` per op;
  `Contraction :365` records "coherent (LLN) / CLT" per summed growing dim; `coherent_reads :1159` hands that to
  `Assumptions.init_coherent` (`rules.coherent_dims :148`).
- `provenance.product_coherence :266` decides "is a sum of products over a growing axis coherent", with `lineage`
  (coordinate-level "which source entries does a tensor read", 355 lines) deciding repeated / bounded / diluted
  reads. This is a fourth-moment question (E[a_i b_i a_j b_j]), beyond a pairwise Gram table (inf).
- `correlated_operands :981-1131` reads each kind's `Dependence` (`base.py:203-236`: pairs, along, layers, averaged,
  across, means, ...) against lineage; `copies.py` (617) is the copy-deviation pass fed by `copy_flow`,
  `copy_axes`, `copy_backward`; `capture.py` (453) the Muon input-capture law sweep (`Law` FRAME/MEAN/DIFFUSE/UNKNOWN,
  `capture.py:20-26`); `channel_law.py` (141) a chi^2-chain law for gates.
- Already present: the TP limit's `Tape` carries the same parity per value (`tp/tape.py:122-127,170-285`,
  `tp/gaussian.py:42`) and `tests/test_provenance.py:463-497` differentially compares init coherence with
  `limit_reference`. So parity is written twice (hook + tape op). Mehler already exists on the optimizer side
  (`step_correlation.py:1-20`: transform correlation maps as power series in rho) and as quadrature (`constants.py:290`),
  but not for primitive parity: `act` reads hand-declared registry flags (`activations.py:256-275`: `odd`, `monotone`,
  `one_signed`, `gaussian_mean_nonzero`), where a Hermite expansion of phi would give them (inf).
- Runtime probes exist for `odd_slots`, `copy_axes`, `copy_flow`, `exchangeable_inputs`, `noncancelling`, `fixed_sums`
  (`soundness.py:429,457,556,606,702,774`). None for `init_parity`, `lineage`, `law`, `dependence`, `own_gains`,
  `capture_law`, `copy_backward`, `change_coherence`; `invariance` has a graph-level executed gate
  (`tests/metamorphic.py:689-692`).

## 2. Per-hook table

Columns: contract | consumers | kinds overriding / lines | a b c d e | default (base.py) and direction.
Wrong = U (unsafe: engine claims more than true) or C (conservative: loses a derivation).

| hook (base.py) | contract and consumers | kinds / lines | a b c d e | default; if wrong |
|---|---|---|---|---|
| `init_parity :1335` | output's parity per source from the inputs'; zero moments + records coherent/CLT `Contraction`s; `provenance._sweep :682` | 42 / 244 | 0 109 135 0 0 | raises (forces a rule). Wrong "odd": U; wrong "mixed": C |
| `flip_parity :1327` | parity under a certified data flip; `measurable.py:191` | 3 / 9 | 0 0 9 0 0 | `summed`/`odd_in`; C |
| `odd_slots :1322` | slots in which op is odd; `measurable.py:221`, `effective_positions.py:180,187`, `base.py:2192-2267` | 8 / 16 | 0 0 16 0 0 | `linear_inputs`; wrong: U (probed `soundness.py:556`) |
| `sign_equivariant :508` | dims along which negation/permutation is equivariant; `measurable.py:225` | 1 / 7 (norm) | 0 0 7 0 0 | empty; C |
| `copy_backward :1278` | gradient and its centred part along copy axes; `rules.py:648`, `solve.py:9801`, `claims/attainment.py:611` | 14 / 210 | 13 156 0 0 41 | whole gradient bounds centred part (`COPY_DEVIATION`); C |
| `copy_flow :1217` | output axes whose slices are identical; `copies.py:63`, `onset.py:214` | 5 / 37 | 27 0 0 0 10 | keeps none unless `equivariant`; wrong U (probed `:457`) |
| `copy_axes :1001` | axes along which output is one repeated vector; `copies.py`, `provenance.py:2065`, `roles.py:640` | 1 / 4 (expand) | 4 0 0 0 0 | `()`: read as summing; C (probed) |
| `repeats :995` | output axes repeating an input axis; lineage `copied` | 1 / 3 (expand) | 3 0 0 0 0 | `()`; C |
| `dependence :1039` | which operand pairs / axes / averages init rules read as independent; `provenance.py:1002`, `rules.py:613`, `torch_model.py:288` | 42 / 132 | 0 101 0 0 31 | raises; but `Dependence()` (empty, 28 kinds) = "nothing independent recorded": U if the rule does read independence |
| `invariance :1235` | transformations of each operand the loss ignores given the output's; `onset.py:294`, `liveness.py:144`, `absorption.py:46` | 25 / 134 | 45 0 0 0 89 | `passes(out)`; wrong `ALL`: U (zero gradient) |
| `derived_invariance :1249`, `operand_invariances :1263`, `unpremised :1270` | base-class logic over `rescaling`; no override in any kind | 0 / 0 | - | fine |
| `lineage :1075` | which source entries each output coordinate reads; `provenance.py:688` | 10 / 108 | 72 36 0 0 0 | carried: `onto`, else `spread` (any entry meets any); C |
| `law :1062` | Gaussian / steady / None at init; `provenance.py:685` -> `zero_mean`, `scalar_maps` | 5 / 27 | 0 23 0 0 4 | None; scalar fn of Gaussians steady; C |
| `channel_law :718` | chi^2-chain law of a gate; `channel_law.py:141` | 6 / 29 | 0 15 0 0 14 | None; C |
| `capture_law :1291` | population `Law` for Muon input capture; `capture.py:213` | 33 / 105 | 33 50 13 0 9 | UNKNOWN; C |
| `capture_inputs :695` / `capture_write_inputs :699` / `capture_write_scale :687` / `capture_write_law :691` | which operands' laws and what write scale; `capture.py:216,232`, `roles.py:301`, `residual.py:275` | 14 / 32; 3 / 6; 3 / 12; 1 / 2 | 50 2 0 0 0 | all operands / output scale; C |
| `capture_stated :703` | premises the capture law used | 5 / 12 | 0 0 0 0 12 | `()`; U if a premise is omitted |
| `own_gains :1151` | how a source-row component passes the op; `solve.py:9127,9215`, `own_rows.py:135`, `roles.py:240` | 30 / 73 | 40 20 0 0 13 | None: underived, refused; C |
| `change_coherence :1360` | aligned vs independent reading of a contraction's change; `provenance.py:1313` | 4 / 33 | 0 0 0 33 0 | None: left off report |
| `coherence_sign :1206` | why op can flip a coherence coefficient's sign; `provenance.py:1609` | 4 / 20 | 0 8 12 0 0 | string "no sign rule"; C |
| `noncancelling :1199` | entries one-signed and nonvanishing; `latent.py:83`, `soundness.py:704` | 3 / 9 | 0 0 6 0 3 | False; C (probed) |
| `fixed_sums :1188` | axes whose sum is input-independent; `rulelang/vocabulary.py:161`, `soundness.py:776` | 1 / 4 (sinkhorn) | 0 0 0 0 4 | empty; C (probed) |
| `exchangeable_inputs :914` | operand slots any permutation of which is an automorphism; `graph.py:904` | 4 / 15 | 15 0 0 0 0 | empty; C (probed) |
| `equivariant_at :1213` | variant-level `equivariant` | 2 / 5 | 5 0 0 0 0 | class flag; U if wrong (probed via `copy_flow`) |
| **total** | | 270 / 1,288 | 307 520 198 33 230 | |

Shares of 1,288: a 24%, b 40%, c 15%, d 3%, e 18%.

## 3. Per-kind notes (lines = these hooks only; split a/b/c/d/e)

- **linear** (107; 14/53/20/8/12). `init_parity :410-446`: nn matrix = pure parity (`par_mul(without_own(x), src)`, Z-dot term
  `zdot_parity`; c); fixed-side matrix = a `Contraction` verdict from `odd_product(src, x)` (b), parity-only, no
  `product_coherence`. `lineage :346-374` is the densest b: which uses of a weight are independent (`distinct_uses`), the input's
  norm, the transposed use's fed vectors, and a per-axis `correlated(axis)` choice that decides copies-vs-distinct along an
  input axis. That choice is the recorded under-stated miss (`known_misses.py:352`, "E[T_c T_c'] > 0"). `law :376-386` (steady
  input over a growing side -> Gaussian), `change_coherence :448` (trained[x], d), `channel_law :560` (chi^2 factor).
- **norm** (95; 9/47/11/0/28). `init_parity :592` = `xs[0]` (c, 2 lines); `sign_equivariant :311` (c, gated on a proved claim);
  `invariance :319-345` (scale-free unless floored, centring, `couples_slots`: mostly e); `copy_backward :219-238` Jacobian
  centring plus a floor term (b, 4 lines e); `law :408`, `lineage :399` (fixed-size group `Coupling`, a/b); `own_gains :417`
  (e: concentration of the statistic); `channel_law :637` (e: conditions on gain/eps).
- **contract** (61; 7/35/6/8/5). `init_parity :237-266`: the reference product-coherence decision (`apart`, `product_coherence`, 4
  reason strings, b) then `return {}` (LLN limit deterministic); `dependence :211` (pair (0,1), `given_input`, fixed-axis
  `uncorrelated`: b); `exchangeable_inputs :178` (a); `change_coherence :268` (d); `invariance :221` (key-shift fact: e).
- **softmax** (21; 0/14/2/0/5). `init_parity :190` = `par_generic` (c); `copy_backward :132-143` template (b);
  `invariance :165` shift along keys, gated on `KEY_POSITION_NULL` (e); `dependence :159` empty with the comment "scores'
  rows read as independent: covered by its stated assumption".
- **attend** (17; 2/10/2/0/3). `init_parity :239` = `par_mul(p, v)` (c); `dependence :220-228` = pair (0,1), `averaged`,
  `across`, `logits`, `across_moment`, `means` (b/e: encodes a findings entry); `capture_law :153` `averaged(laws[1])`;
  `capture_inputs :156` (1,); `copy_backward :137` delegates to `copies.bilinear_centered`.
- **route** (25; 2/8/3/0/12). `invariance :623-634` (selection constant, `normalize`, `eps`: e, 10 lines); `init_parity :679`
  `par_mul(par_generic(scores), v)` (c); `dependence :637` (b); `capture_law :609`/`capture_stated :617` gated on
  `JointLaw` + `JOINT_CAPTURE_INDEPENDENCE` (b/e: an assumption flag).
- **mix** (97; 5/64/9/8/11). `init_parity :425-463` (39): `par_mul` + `product_coherence` + an extra branch
  `:441-450` (b); `copy_backward :360-403` (31: b, 7 e: "seen only up to a rescaling");
  `own_gains :409` (copies add coherently, b); `change_coherence :465` (d); `invariance :345` (fixed sums: e).
- **expand** (33; 25/4/2/0/2). Cleanest class (a): `repeats :44`, `copy_axes :167`, `copy_flow :158`, `lineage :108` (`lineage.copied`),
  `own_gains :143` (`own_first`), `init_parity :155` = `xs[0]`; `invariance :125` (2 e: single-entry inputs).
- **act** (58; 3/25/30/0/0). Class c is the point: `init_parity :466` (odd phi -> parity kept, else `par_generic`),
  `odd_slots :469`, `noncancelling :404`, `coherence_sign :416-427` (monotone / odd / one-signed), `capture_law :323-337` (odd ->
  DIFFUSE; `gaussian_mean_nonzero` -> MEAN). All read hand-declared registry flags. `copy_backward :290-304`: `power = 1/2`
  at a kink, else 1 (b).
- **delta_rule** (45; 2/21/5/9/8). `init_parity :737-755` (19): parity-only coherence of `q . k` (no `apart`, no
  `product_coherence`), then `par_mul(v, gates)`; `dependence :710-723` (9, e: claim-specific pairs, `across`, `means`);
  `change_coherence :757` (d); `capture_*`.

## 4. Candidate findings

1. **One decision, five procedures.** "Is a sum of products over a growing dim coherent at init" is decided in `contract.py:237-266`
   (`apart` + `product_coherence`), `mix.py:425-463` (`product_coherence` plus a norm-independence branch, `:443`, that can
   only turn coherent to CLT), `delta_rule.py:737-755` (plain `odd_product(pq, pk)`; coarser, therefore conservative),
   `linear.py:410-446` (plain parity), `feature_reduce.py:227-239` (`correlated`). Same structure, three strengths. The mix-only
   branch is the least conservative: contract on operands sharing only a norm keeps "coherent" (inf: possible U in mix, C
   in contract; needs a case).
2. **Return convention differs.** After the coherence record, `contract.py:266`, `linear.py:440`, `delta_rule.py:755` return an even
   parity / drop q, k ("an LLN limit is deterministic"), including when the verdict is CLT; `mix.py:428` returns
   `par_mul(w, v)` for the same sum over a growing dim. An even parity makes any later product with an odd tensor "odd",
   i.e. claims E = 0, which for a CLT fluctuation correlated with that tensor can be false (inf, U direction; check against
   `limit_reference`).
3. **UNDECIDED means independent in the averages.** `provenance.py:1082` records a coherent average only when `position_mean`
   is SHARED; its UNDECIDED (ids, position ids, fixed maps, `:215`) records nothing, while `position_reduce.py:178-182` reads the
   same UNDECIDED as coherent. Same fact, opposite reading (U for attend / pool / route / delta_rule `means=`), unless `across`
   covers the ids case (it does for ids, `provenance.py:1049-1075`; not for fixed maps) (inf).
4. **`Dependence()` is not the list of independence reads.** 28 kinds declare it empty, three of them while their own comments say
   the rule reads independence: `softmax.py:160`, `norm.py:393-397`, `gain.py:141-142` (also `linear.py:342-344`). Parameter-vs-input
   independence is never an entry (`pairs` indexes `op.inputs`). Coverage then rests on separately stated premises, a second
   hand-maintained source.
5. **Duplicated templates.** Softmax-weighted-average `Dependence`: `attend.py:220-228`, `pool.py:297-305`, `route.py:637-640`
   (plus delta_rule's `across`). First-order Jacobian centring loop in `copy_backward`: `norm.py:219-238`, `softmax.py:132-143`,
   `sink_softmax.py:118-132`, `act.py:290-304` (identical but for one term). `own_gains`: 25 of 30 overrides are 2-3 line
   `own_first` / `own_sum` calls.
6. **Recorded misses live here.** `linear.lineage` (under-stated copy-axis growth, `known_misses.py:352`); `product_coherence`'s
   read-once guard "takes an even factor for a joint flip: over-stated" (`known_misses.py:356`); tied W^T W h
   (`findings_log.md:167-168`) = `linear.init_parity`'s transposed branch (`:430-446`) giving mixed parity where the Z-dot part has a
   size (f/d), which a parity bit cannot carry. All three need exponents on correlations, which Z2 parity cannot hold.
7. **`copy_backward` is not a Gram fact.** 156 of its 210 lines are a differentiation template (centred cotangent through the
   Jacobian + deviation x product rule); a decomposition derives it by differentiating the DAG, not through a Gram table.
8. **Invariance is a third calculus** (additive shift, scale, permutation groups passing through ops; `invariance` 134 lines). Linear
   and affine passes follow from structure (a); `softmax(s + c)`, norm centring, route's selection constant need symbolic
   identities (e) that neither parity nor Gram supplies.

## 5. Where independence / CLT / smaller reading is the default when a fact is absent

Base-class defaults are all conservative (table above; `init_parity`, `dependence`, `carried` raise instead of defaulting). The unsafe
defaults sit in consumers and declarations:
- Absent op in `Assumptions.init_coherent` reads CLT: `rules.coherent_dims :148-151` returns `()`; `average_coherence :217-221` returns
  `otherwise`. After `derive`, `ic` = `coherent_reads`, so an op that records no `Contraction` (feature_softmax, grouped via linear, any
  new summing kind) is CLT, the smaller reading (`findings_log.md:47-53`; `feature_reduce`, `mix`, `position_reduce` "under no premise").
- 28 `Dependence()` declarations (finding 4); `provenance.py:1082` UNDECIDED (finding 3).
- `INDEPENDENT_DATA` (`provenance.py:1041,1099`): distinct data coordinates taken independent; stated, not derived.
- `Contraction` for `delta_rule`'s scores (`of_output=False`) and the fixed-side branch of `linear.init_parity :432-440` use
  parity-only verdicts: the weaker (finding 1).
- Conservative by construction (for contrast): `lineage` spreads any non-carried input, "entries of one source at different positions are
  never taken as independent" (`lineage.py:11`); `par_generic` for unknown nonlinearities (`softmax.py:190`, `scan.py:146`);
  `own_gains` None refuses; `capture_law` UNKNOWN.

## 6. Closing estimate

Of 1,288 lines: a 307 (24%) + b 520 (40%) + c 198 (15%) = **1,025 (80%) derivable in principle** from a decomposition with typed index
structure plus Gram / parity facts; d 33 (3%) is optimizer / training state (alignment of `trained[x]`), e 230 (18%) is op-specific.
Candidly, that 80% overstates a Gram table's reach:
- Gram / parity proper (`init_parity` 244, `flip_parity`, `odd_slots`, `sign_equivariant`, `dependence` b ~100, `law`, `coherence_sign`,
  `noncancelling`, `capture_law` b+c ~60): ~480 lines, **~37%**. Everything else here is index structure (a, 24%, from `axis_links` /
  `index_map`, which exist and are themselves hooks), or a differentiation pass (`copy_backward` b, 12%), or the 18% e.
- The 18% e is concentrated in kinds the previous round already found hard: route 12, norm 28, mix 11, delta_rule 8, plus `invariance`
  everywhere (89). The d part is optimizer alignment, as the previous round said it stays.
- Lines are not the payoff: 31% of lines are 183 trivial overrides (generated for free from any decomposition), while the 30 large ones
  (42%: coherence decisions in linear / mix / contract / delta_rule, lineage, copy_backward) carry all three recorded misses (finding 6)
  and the unsafe-default issue. A derived Gram decision would replace five procedures with one and be safe by construction; the shared
  machinery (provenance 2.5k, lineage 355, copies 617, capture 453) is re-homed, not deleted.
- Not covered by parity/Gram: Z-dot size (f/d), fourth-moment coherence (`product_coherence`), invariance groups, `capture_joint_law` flags.
