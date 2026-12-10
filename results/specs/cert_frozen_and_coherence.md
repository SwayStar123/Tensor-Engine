# Core fact checkers: frozen reads and init coherence (spec, R0)

Base: origin/master ccc268bcd3 plus open #672-#674. Strict 0/355; first blockers 62 frozen read, 56 init coherence
(findings 2026-12-09, #673). Floor bound and desideratum coverage belong to other leads; they are named here only as
next blockers. "Sound" means what `Proofs/Core/Cert.lean` means: a row is a replay of the rule model (`Rules/*`) on
fields the core fixes from the bound lines, and `certified` is lex-max over those rows. A fact checker adds (a) an
executable decision from the bound lines, (b) a lemma that every replay reads that decision (as `fieldsOf_selects`),
(c) a lemma that the decision implies the hypothesis the replayed claim needs. No Python twin: Python keeps its own
analysis; the core never reads Python's verdict, it only compares rows.

## 1. Frozen reads

### 1.1 Where Python decides it
- `solve._LPContext._known_reads` / `read_values`: a negative read of a `T` variable (`sound`, `hold=True`), or of an
  `F` or `T` variable with no exact form (`saturate`, `hold=False`), takes `self.known[owner]` (default `ONE`), the
  previous solve's scale; `used_known` makes `le` tag the row `solve.Frozen`. Also the unit-tensor fallback
  (`_build_rows`, refused anyway by `refusedOp`) and noise-channel rows (`ctx.frozen = ctx.used_known`, refused anyway).
- `certificate._whys`: a `Frozen` reason becomes `none "...(frozen_reads), not replayed"` before its source is looked at.
- `derive` iterates `known = _known(graph, d)` to a fixed point; `_check_previous_solve` states
  `previous_solve_fixed_point` unless `frozen_reads.greatest` (formal axes, `_monotone` sign table, Lean
  `Proofs/Solver/FixedPoint.lean` `fixedPointCheck_sound`, kernel-decided per model) certifies it. `greatest` requires
  every read at `ONE` (`formal_system`).

### 1.2 Decision procedure (over the bound lines)
1. Row with `why frozen <inner> <reads>`: `inner` is `rule v ks` or `require ks`; `reads` lists `(var, tensor)` pairs.
   Replay `inner` as today, then map every candidate term through `atKnown`: for each `(v, s)` in `reads`, the term's
   coefficient `q` on `$v` must be `< 0` and `v` of kind `F` or `T` owned by `s` (a `T` of `s ++ ":trained stream"`
   counts as `s`'s stream read); replace `q·$v` by `q·known[s]`. A read listed but absent, a positive coefficient, an
   unlisted negative `F`/`T` read, or a kind outside `F`/`T`: reject naming it. Match the row as today (`sameRow`).
2. `known[s]` must be `0` (the cap of every capped kind, `ONE` in Python). Else reject: "read at a previous solve's
   value other than the cap: no fixed-point argument" (Python's `formal_system` refuses the same).
3. Self-consistency at `x*`: for each `s` read, `exactAt c x* s = some 0` (1.3). Else reject the coefficient set of the
   certificate (report line `frozen <s> not self-consistent: <why>`), as `unmet` does.
4. Out of scope (v1): frozen rows built inside `saturate` (their replay already fails `Expr.linear`: "compares an
   unknown"), exact minima `M`, and noise channels. v2 moves `fixedPointCheck`'s executable part into the core for them.

### 1.3 Lean
```lean
-- Core/Cert.lean
| frozen (inner : Why) (reads : List (Nat × String))     -- new Why constructor
structure Cert where ... known : List (String × Exp)     -- `known <tensor> <mono>` bound lines (digested)
-- Core/Frozen.lean
def atKnown (c : Cert) (reads : List (Nat × String)) (t : Exp) : Except String Exp
def frozenRow (c : Cert) (rs : List Replay) (r : Row) (inner : Why) (reads : List (Nat × String)) : Except String Read
-- Core/Evaluate.lean: the rule model run concretely at x* (unknowns substituted, inputs at their evaluated scales),
-- forward and delta calls of the recipe (`recipeCall`), max of terms along the axis; `some` only where every term
-- attaining the max rests on two-sided claims (`Generated/BoundKinds.lean`) and no decided read is taken.
def exactAt (c : Cert) (x : Nat → Rat) (t : String) : Option Rat
def selfConsistent (c : Cert) : Option String
```
Soundness (`Proofs/Core/Frozen.lean`):
- `atKnown_eval`: `atKnown c reads t = .ok t'` → for all `x`, `eval (termRow t') x = eval (termRow t) (x[v ↦ known s])`
  for every `(v, s) ∈ reads` (substitution of a fixed value; reuse `Proofs/Core/Replay.lean`'s `Exp.subst_*`).
- `rowCheck_frozen`: `rowCheck c rs r (.frozen inner reads) = .ok _` → `∃ r₀, rowCheck c rs r₀ inner = .ok _ ∧
  r = r₀[v ↦ 0] ∧ ∀ (v, _) ∈ reads, coeff r₀ v < 0`.
- `frozen_greatest` (headline): if coefficient `k` is certified and `selfConsistent c = none`, then (i) `x*` meets every
  frozen row's `r₀` with each read at `exactAt c x* s` (its own rule-model scale), and (ii) for every `y` and read values
  `σ : String → ℝ` with `σ s ≤ 0` (the read tensors stable, the recipe's own cap) meeting every unfrozen row and every
  `r₀` at `σ`, `y` is not lex-greater than `x*` in `k`'s closure order. Proof of (ii): `q < 0`, `σ ≤ 0 = known` gives
  `r₀(y, 0) ≤ r₀(y, σ) ≤ 0`, so `y` meets the masked rows; `LexMax`. This is `frozen_reads.greatest` for rows without
  minima, proved once in general, not per model.

### 1.4 New bound fields
`known <tensor> <mono>` per `Build.known_read` (bound, digested); `why frozen ...` (untrusted; the core recomputes).
`solve.RowLog` must record each `Frozen` row's underlying source and its `known_reads` (today `_whys` discards both).
`Generated/BoundKinds.lean`: claim -> two-sided or upper, generated from `Claim.bounds` (single source, like Rests).

### 1.5 Trusted analyses added
None beyond the claim table. `known` values and the read list are checked (1.2), not trusted; `exactAt` replaces
`_known` / `frozen_reads.mismatched`. It reads the decided fields any replay does, so it lands after those checkers.

### 1.6 Coverage of the 62
Frozen rows exist only in models with norms or grown stream starts: prenorm_mlp_stack, transformer, gpt,
deep_transformer, attention_block, Llama (old split: Llama 30, gpt 28, rest 19 of 77). By source:
- `saturate` rows (norm change saturation, `F`/`T` at `known`): most, I expect. Next blocker: "compares an unknown"
  (norm's delta rule, the same gap #674 left), then the exact-minimum `M` kind refused by the rebuild.
- `sound` rows reading `T` (noise or copy flows, grown starts): next blockers are the rebuild refusing kind `T` (task
  F3 fixes it), then cert-wide refusals: unit tensors (norm outputs), desideratum coverage, floor bound (norm eps).
- noise-channel rows: next blocker "noise channel: assumptions not rebuilt".
Strict gain from this checker alone: 0. It is necessary for every coefficient of those six models. Exact split: task 0.

### 1.7 Codex tasks (1-2 lemmas each)
- F1 (Python): RowLog keeps `Frozen` rows' source and reads; emit `known` lines and `why frozen`; plant (a `known`
  value moved off 0 → rejected; clean → the replay error, not "frozen").
- F2 (Lean): `Why.frozen`, `atKnown`, `frozenRow`; lemmas `atKnown_eval`, `rowCheck_frozen`.
- F3 (Lean): rebuild kind `T` (`T ≤ 0`; `F_t - T ≤ 0`, `D<c>_t - T ≤ 0`; trained-stream `T` from its start's `F`/`D`);
  extend `Imposed`, re-prove `imposed`.
- F4a (Python generator): `Generated/BoundKinds.lean` + staleness test.
- F4b (Lean): `Evaluate.exactAt`, `selfConsistent`; lemma `exactAt_attained` (the value is a two-sided term's).
- F5 (Mathlib): `frozen_greatest`; report line per certificate; `#print axioms`.
- F6 (v2, after saturate replays, 2 tasks): `fixedPointCheck`'s `ℚ` defs into `Core/FixedPoint.lean`, data built in
  the core from frozen and minimum rows. F7: a core-vs-`frozen_reads.greatest` agreement report.

## 2. Init coherence

### 2.1 Where Python decides it
- `assumptions.init_coherent` is `None` until `derive` sets it from `provenance.coherent_reads` = `coherent_at_init`
  (`init_coherence`: parity algebra, lineages, `apart`, dilution, stream sweeps up to `SWEEP_BUDGET`) plus
  `coherent_averages` (`correlated_operands`). Emitted as `ic=` by `rulecheck_fields.assumption_fields`.
- Read by `Flag.initCoherent`, `Flag.coherentAverage`, `Var.coherentSize` (`Rules/Read.lean`), refused while
  `ic` is set (`Linear.coherenceDecided`). Every random-init linear forward reads it (`primitives/linear.FORWARD`), so it
  sits in nearly every coefficient's closure; contract, feature_reduce, mix, position_reduce, delta_rule, keymask,
  expand and averages read it too.
- #673 tried "absent from `ic` = recipe default": unsound (the CLT reading is the smaller one). The core must decide
  every op, never read `ic`.

### 2.2 Decision procedure: a positive CLT certificate, coherent otherwise
Port `measurable.Facts` (atoms, certified flips, slices), not `provenance` (lineage). Per op `g`, per summed coordinate
`s` (an axis link joining no output axis), CLT iff one witness holds:
- W-side: `g`'s parameter `W` is a certified flip (random sign-symmetric draw, a dim growing, not pretrained, not zero),
  `s` links a parameter axis of `W`, and no input's atoms contain `W`. (Terms `W_ij x_j`; `independent_of_weight`.)
- Operand-side: an input `a` has a slice `(F, axis, block b)` with `axis` the input axis `s` links, `F ∉ atoms` of every
  other input and `F ≠ W`. Negating `F`'s slice `e` negates `a`'s entries in a block of at most `b` indices containing
  `e` and nothing else the terms read; `b` is 1 for a linear output's rows, 2 after a rotation of fixed pairs (RoPE).
Everything else is read coherent along `s`: the Cauchy-Schwarz upper bound. The averaged count is read coherent (v1).
`entry g` = the coherent summed dims (name, size) plus `averaged` where `g` averages; `callFields` puts `ic` first as
the core's (like `selects`), and `coherenceDecided` is removed from `Linear`.
Atoms: graph inputs `data`; op output = union of inputs' atoms and its parameter; a stream start also carries its
block's output atoms with block-local, non-tied parameters renamed (`W@`, the other layers' draws); fuel-bounded sweep,
`none` (= may depend on all) if unsettled. Slices: `measurable._sliced` over the flip declarations of 2.4, plus blocks.

### 2.3 Lean
```lean
-- Core/Measurable.lean (shared with the floor-bound checker: one owner)
def atoms (c : Cert) : String → Option (List String)
def flips (c : Cert) : List String
structure Slice where flip : String; axis : Nat; block : Nat
def slices (c : Cert) : String → List Slice
-- Core/Coherence.lean
def clt (c : Cert) (g : GOp) (s : Summed) : Bool
def entry (c : Cert) (g : GOp) : List (String × Exp)
def icField (c : Cert) : String
```
Soundness (`Proofs/Core/Coherence.lean`, Mathlib-free part):
- `Depends c t a` inductive (edges, parameter, stream carry with renaming); `atoms_complete : atoms c t = some as →
  Depends c t a → a ∈ as`.
- `Sliced c t sl` inductive from the flip declarations; `slices_sound : sl ∈ slices c t → Sliced c t sl`.
- `clt_witness : clt c g s = true → CltWitness c g s` (the two witnesses of 2.2 as a Prop over `Depends`/`Sliced`).
- `fieldsOf_ic : fieldsOf c k call = .ok (g, f, own) → Protocol.str f "ic" = icField c` (every replay reads the core's).
Probabilistic tie (Mathlib, new claim `flip_block_clt` in `claims/sign_flip.py`): terms `t_e`, each with a
law-preserving involution negating `t_e` and fixing `t_f` for `f ∉ B(e)`, `|B(e)| ≤ b`, finite second moments:
`E (Σ t_e)^2 ≤ b Σ E t_e^2`. With `slice_flip_zero_cross_moment`, `norm_sign_equivariant`, `rope_pair_zero_cross_moment`
(existing) this is the CLT branch's content. Not proved: `Sliced` ⇒ such involutions on the executed graph (stated, like
the replay link), covered per primitive by 2.5's differential test.

### 2.4 New bound fields
`param <name> law=draw|const|mixed dims=<d~mono;...> pre=0|1 zero=0|1 tied=0|1`; `tensor <name> dims=<d~mono;...>
enc=<e|_>` (subsumes #673's `enc=`); op `links=` (`Primitive.axis_links`), `avg=<dim|->` (`Dependence.averaged`);
`stream <name> start=<t> out=<t>` (blocks then computed in Lean by reachability, not `roles.blocks`). Flip declarations
(`odd_slots`, `flip_sum`, `local_along`, `sign_equivariant`, rotate pairs) move into the rule language
(`rulelang`), generated into `Rules/Gen.lean`, and Python's `measurable` reads the same declaration.

### 2.5 Trusted analyses added, and how to avoid each
- `links=` (per-primitive axis links): cross-check in the core against the fields the rule reads (`fan_in`, sizes:
  the summed dims' sizes must add to them); differential test of declared links on executed ops.
- Flip declarations: single source in the rule language (trusted as `Gen.lean` is); a conformance test per primitive
  negates a random slice on the executed op and checks the declared output pattern (CLAUDE.md "Lean-model-vs-torch").
- `law`, `pre`, `zero`, `tied`, `dims`, streams: trace data (`Param.init`, `pretrained`, derive's `init`,
  `depth_tied`, `Graph.streams`), not analyses; bound like `in=`. `onset.zero_at_init` is not ported: a tensor exactly
  zero at init keeps its atoms (fewer certificates, sound).

### 2.6 Coverage of the 56
- #673: all 6 of lookup_mlp's coefficients read init coherence first; the mlp plant blocks `sigma[W_in]` on it.
  mlp, lookup_mlp: every sum is a fresh weight on data or `act(W x)` → W-side witness, entries match the engine's
  (`ic=-`). Next blockers: attained update (`solve.unattained_gradients`), union piece, cert-wide desideratum coverage.
- Transformer family (q·k of distinct projections; gpt, transformer, attention_block): operand-side witness (`b = 1`)
  matches; Llama's RoPE'd q·k needs `b = 2`; attention averages match where the engine reads them coherent.
- Mismatch, rejected (no gain): engine CLT verdicts resting on lineage only (dilution, `bounded_along` over positions,
  `apart`), feature_reduce / mix / position_reduce read CLT without a slice, averages read independent. A core
  "coherent" where the engine read CLT also gives a larger rebuilt row that `x*` may violate: cert-wide, so the report
  must name the op and dim.
- I expect most of the 56 to move; next floor bound (norm eps; other lead), frozen reads (1), cert-wide desideratum
  coverage. Strict gain alone: 0; with floor bound and coverage done, mlp and lookup_mlp (≤ 15) come first.

### 2.7 Codex tasks
- C1 (Python): `param`, `tensor`, `stream` lines and op `links=`/`avg=`; parse in `gop`/`line`; digest unchanged rules.
- C2 (Python + generator, 2 tasks): flip declarations in `rulelang`, `measurable` reading them, `Gen.lean` output.
- C3 (Lean, 2 tasks): `atoms` with stream carry; `Depends`, `atoms_complete`.
- C4 (Lean, 2 tasks): `slices` with blocks; `Sliced`, `slices_sound`.
- C5 (Lean, 2 tasks): `clt`, `entry`, `icField`, `callFields`; `clt_witness`, `fieldsOf_ic`; drop `coherenceDecided`.
- C6 (Mathlib, 1-2 tasks): claim `flip_block_clt` and its proof.
- C7 (tests, 2 tasks): per-primitive flip conformance; plants (a `law=const` weight → core reads coherent, row rejected;
  clean `law=draw` → no coherence blocker); a core-vs-engine `ic` disagreement report on the zoo (coverage, not a gate).

## 3. Order and shared work
- Task 0 (1 task, before both): per-family what-if (`Cert.whatIf : List String`, `cert-whatif <families>`), and
  `tools/derivation_certificate.py` printing each coefficient's next blocker with one family accepted. Replaces 1.6 and
  2.6's estimates with counts.
- `Core/Measurable.lean` (C3, C4) is also what the floor-bound checker needs (`measurable.Rows.fresh` reads
  `sliced_along` and `independent`): agree one owner with that lead before C3.
- Coherence before frozen: F4b's self-consistency replays forward rules, which read init coherence.

## 4. Risks
- F4b: two-sided chains to the read tensors need non-cancellation premises on residual sums; they must be stated in
  Rests, or step 3 refuses.
- Coherence: any engine CLT verdict outside 2.2's class blocks its whole certificate via the rebuild. Extend the
  witness class (new flip declarations), never fall back to the engine's `ic`.
- If saturate rows dominate frozen reads, F1-F5 move blockers, not coverage, until the (unassigned) saturate replay.
