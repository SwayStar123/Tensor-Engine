# Prototype 2: Gram calculus for distribution-free second moments

Status labels: PROVED = checked by the Lean build below; QUOTED = path:line; CONJECTURE = argued, not built.

## Result (PROVED)
- One soundness theorem (`Gram.expand`) plus a 7-lemma hypothesis vocabulary discharge **20 generated claims**, each instance
  stated with exactly the claim's Prop (the theorem's type is `<claim>_identity`, so the statement is the Generated text by construction).
- Build is clean (`sorry`-free; no `native_decide`; no `decide +kernel` needed). Every theorem uses only
  `[propext, Classical.choice, Quot.sound]` (`#print axioms` list below).
- Files: `results/research/moment_calculus/prototype2/{Gram,Instances,Axioms}.lean`, copied (untracked) to `formal/TensorEngine/GramProto/`.
  `wc -l`: Gram.lean 196, Instances.lean 250, Axioms.lean 33 (479 total; Instances' 20 theorems = 207 lines incl. headers).

Build command (real) and final lines:
```
cd /home/user/Tensor-Engine && PATH=$HOME/.elan/bin:$PATH LEAN_NUM_THREADS=4 flock /tmp/claude-0/s/880879163064/scratchpad/lean.lock \
  python tools/lean_cache.py build TensorEngine.GramProto.Axioms
...
⚠ [3201/3202] Built TensorEngine.GramProto.Instances (46s)
ℹ [3202/3202] Built TensorEngine.GramProto.Axioms (2.1s)
Build completed successfully (3202 jobs).
lean cache: uploaded 4 objects, 43012 bytes (384s)      <- side effect: lean_cache.py uploaded my 3 prototype modules to the shared cache
```
Log: `/tmp/claude-0/s/880879163064/scratchpad/gram_b6.log`. Only warnings (unused section variable `IsProbabilityMeasure` in two lemmas, one `<;>` lint).
Cost note: 6 build cycles (~6-10 min each, ~4 min of which is the cache fetch/upload overhead of `lean_cache.py`, not Lean); 5 failures were a mis-ordered `rw`, a missing import, a lemma name, one redundant tactic.

## The calculus (PROVED), excerpt from Gram.lean
```lean
def PairInt (Y : ι → Ω → ℝ) : Prop := ∀ i j, Integrable (fun ω => Y i ω * Y j ω)     -- only analytic side condition

/-- SOUNDNESS: E(Σ c_i Y_i)^2 = Σ_ij c_i c_j G_ij, G_ij = E Y_i Y_j. -/
theorem expand (Y : ι → Ω → ℝ) (c : ι → ℝ) (hY : PairInt Y) :
    ∫ ω, (∑ i, c i * Y i ω) ^ 2 = ∑ i, ∑ j, c i * c j * ∫ ω, Y i ω * Y j ω
theorem expand_affine   -- with constant a: a^2 + 2a Σ c_i E Y_i + Σ_ij c_i c_j G_ij
```
Hypothesis vocabulary = lemmas that rewrite one Gram entry G_ij (each used by several instances):
| entry rule | lemma |
|---|---|
| Orth (G_ij = 0, i≠j) | hypothesis itself; or `entry_orth_of_indep_centred` (indep + centred ⇒ orth) |
| Factorised (indep ⇒ E XY = EX EY) | `entry_indep` |
| RowIndep ((W_j)_j ⟂ (x_j)_j ⇒ E[W_jx_j W_j'x_j'] = E[W_jW_j'] E[x_jx_j']) | `entry_vec_indep`, `pairInt_vec_indep` |
| Boolean mask (m²=m, E m = q ⇒ m/q−1 is L², centred, variance (1−q)/q) | `mask_moments` |
| Normal forms | `expand_orth` (diagonal), `expand_affine_orth` (+constant, centred), `expand_mean_noise`/`mean_noise_moment` (Σ g(μ+ξ) with CS bound), `expand_rows` (rows vs independent vector), `expand_ge_diag` (nonneg cross terms ⇒ ≥ diagonal) |

Each instance = (reflection step: the executed Op unfolds by `simp`/`ring` to `Σ c_i Y_i` using the existing bridge lemmas
`sumFin_eq_sum`, `linear_apply`, `linearT_apply`, `attend_eq`, `residualStack_eq`, `gainVjpW_eq`, `contractBackA_apply`, ...) +
one Gram lemma + a `ring`/`simp` closing. Shape chosen: **one general theorem + a fixed short script per instance** (see design).

## Instances certified (PROVED; theorem `TensorEngine.GramInst.<name>`, in Instances.lean)
Mine = lines of my instance theorem (header included). Bespoke = `_identity_holds` span (`python` span script over Proofs/, grep `theorem <n>_identity_holds`).
| claim | Generated | bespoke proof | bespoke lines | mine |
|---|---|---|---|---|
| weighted_sum_orthogonal | Generated/StreamMix.lean:31 | Proofs/StreamMix.lean:73-82 | 10 | 5 |
| add_forward (both conjuncts) | Generated/Elementwise.lean:478 | Proofs/Elementwise.lean:1140-1160 | 21 | 15 |
| residual_forward | Generated/Elementwise.lean:623 | Proofs/Elementwise.lean:1310-1326 | 17 | 7 |
| sum_of_mean_plus_noise | Generated/Sums.lean:13 | Proofs/Sums.lean:44-50 | 7 | 8 |
| attend_mean_plus_noise | Generated/Attention.lean:27 | Proofs/Attention.lean:53-57 | 5 | 9 |
| grouped_member_sum | Generated/Linear.lean:185 | Proofs/Linear.lean:334-340 | 7 | 12 |
| linear_init_forward | Generated/Linear.lean:14 | Proofs/Linear.lean:52-54 | 3 (+ helpers) | 8 |
| linear_backward_random | Generated/Linear.lean:149 | Proofs/Linear.lean:247-258 | 12 | 8 |
| independent_update_action | Generated/Updates.lean:27 | Proofs/Updates.lean:44-84 | 41 | 9 |
| dropout_noise_sum | Generated/Dropout.lean:57 | Proofs/Dropout.lean:84-132 | 49 | 37 |
| attend_backward_values | Generated/Attention.lean:234 | Proofs/Attention.lean:223-229 | 7 | 8 |
| attend_backward_probs | Generated/Attention.lean:256 | Proofs/Attention.lean:236-240 | 5 | 7 |
| contract_backward_keys | Generated/Attention.lean:114 | Proofs/Attention.lean:106-119 | 14 | 14 |
| contract_backward_queries | Generated/Attention.lean:137 | Proofs/Attention.lean:126-139 | 14 | 14 |
| noncancel_sum | Generated/Positivity.lean:32 | Proofs/Positivity.lean:48-54 | 7 (+ helper `sum_lower` 13) | 5 |
| mul_forward | Generated/Elementwise.lean:417 | Proofs/Elementwise.lean:1072-1074 | 3 (+ helper) | 6 |
| delta_rule_readout_moment | Generated/Recurrence.lean:70 | Proofs/Recurrence.lean:123-127 | 5 (+ helper) | 7 |
| coefficient_gradient | Generated/StreamMix.lean:48 | Proofs/StreamMix.lean:91-98 | 8 | 13 |
| gain_param_gradient | Generated/Elementwise.lean:604 | Proofs/Elementwise.lean:1271-1279 | 9 | 8 |
| broadcast_backward_sum | Generated/Elementwise.lean:586 | Proofs/Elementwise.lean:1234-1241 | 8 | 7 |
Totals: bespoke roots 252 lines; my instances 207 lines; calculus core (Gram.lean) 196 lines (incl. docstrings and the mask lemma).

### What the line counts honestly say (PROVED by the grep counts)
The bespoke roots are already thin because the repo has grown **partial Gram helpers**: `integral_sq_sum` (SumsBasic:19, 10 lines, 10 uses),
`weighted_mean_plus_noise_uncorr` (SumsBasic:79, 31 lines; used by StreamMix:94, Sums:46, Attention:55/111/131/229/240, AttnCalc2/Grown:117,
Compression:216), `Elementwise.mean_plus_noise_weighted_orth` (+ `second_moment_weighted_orth`, ElementwiseBasic:484; Elementwise:1236/1273, Linear:336),
`second_moment_random_weights` (SumsBasic:41, 25 lines; Linear:46/250), `indepFun_pair_products` (Linear:25, 5), `linear_init_forward_pairwise`
(Linear:38, 13; also Steps:170, Composition3/ReuseRound3:107), `indep_sq_integral` (ElementwiseBasic:370, 9), `sum_lower` (Positivity/NonCancel:42, 13, sole user = noncancel_sum), `sum_sq_integral` (Recurrence/WriteErasure:17, 28; Compression:399, 21).
Command: `grep -rnw <helper> Proofs Generated Axioms`. So replacing the 20 roots is **not** a large line win (252 → 207 plus a 196-line core);
the win is: (a) these 6+ helper families (~150 lines) collapse into one theorem `expand` and its normal forms, deletable once their
remaining users (Compression, AttnCalc2/Grown, Steps, ReuseRound3, WriteErasure, mul_backward) are migrated, `sum_lower` is deletable now;
(b) the two big bespoke proofs (independent_update_action 41, dropout_noise_sum 49) become 9 and 37 lines; (c) cost for a NEW claim of this shape, below.
Not measured: how many of the ~60 census DISTFREE-SOS claims beyond these 20 fit (I did not attempt the 4th-moment ones: contract_self_diagonal, mlp_init_forward,
linear_init_coherent, keymask_hidden_diagonal need E[X²Y²]-type entries, see "Limits").

## Per-new-claim cost under the calculus (PROVED on these 20; average)
Instance theorem 5-15 lines for mean+noise / orthogonal sums / rows (median 8); 37 for dropout (new vocabulary: Boolean mask, written once in `mask_moments`, 27 lines, then reusable by every mask/Bernoulli claim).
No new analysis is written per claim: integrability (`PairInt`), expansion, off-diagonal vanishing are in the core. A claim whose Gram entries are all covered by the vocabulary costs the reflection step only.

## Design decision and justification (CONJECTURE for the core part; PROVED for the Lean part)
Options: (1) computable decider + `decide +kernel`, (2) reflective normaliser, (3) one general theorem + short script per instance.
I built (3) and recommend (3) in Lean + a *certificate-checking* wrapper for the engine, not (1)/(2):
- The identities live over ℝ with ∫, L², independence: no computable decision procedure exists for the analytic side; what is
  decidable is only the *algebraic shadow* (given the entries G_ij as polynomial atoms, is the quadratic form equal to the claimed closed form). A
  reflective normaliser would have to reproduce `simp`/`ring`'s work on `Fin n` sums with symbolic n, which `decide` cannot do (n is universally quantified: the compute_not_prove "U" axis).
  The per-instance reflection step (Op ↦ linear form) is exactly where per-primitive knowledge belongs (CLAUDE.md: knowledge lives only in per-primitive rules), and it is already
  one bridge lemma per Op.
- Fits "Proofs replace tests / Certified derivations": the soundness theorem is proved once; an instance is a certificate `(linear form, entry kinds)` checked by `expand` + closing algebra.
- CONJECTURE (not built): the compilable part is the *entry-kind table and quadratic-form normaliser*: `Entry := zero | diag σ_i | factor (a b) | unknown`, `normalForm : List (coeff, var) → (var→var→Entry) → Poly`,
  executable over ℚ-polynomials with soundness = `expand` composed with the entry lemmas. The engine's runtime role would be to derive and *certify* the closed forms behind the exponent readings
  (e.g. (Σp)²m² + Σp² s²) from the graph's linear structure + stated hypotheses (orth/indep/centred), reported "certified/uncertified" like coefficient certificates. This needs `Poly` over symbolic sums (Σ over an axis), i.e. the same
  symbolic-axis machinery as the exponent calculus; I did not build it. Lean-only: all ∫/L²/IndepFun lemmas (`entry_*`, `mask_moments`, `pairInt_*`) and the Op bridges.
- Generality check vs "no special cases": no architecture/role names anywhere; the 20 instances use 7 entry lemmas. Non-vacuity: hypotheses are the claims' own.

## Limits (honest)
- Covers claims whose Gram entries are E[Y_iY_j] with Y_i an L² (or pair-integrable) variable: orthogonality, centring, independence, row independence, Boolean masks. Claims needing
  4th-moment entries E[Y_i² Y_j²] / E[W⁴] (coherent contraction, linear_init_coherent, mlp_init_*) need a second-order vocabulary (squares as variables, Isserlis-type or "squares uncorrelated" hypotheses): CONJECTURE that it extends (expand on Y_i² families), not attempted.
- `dropout_noise_sum` takes 37 lines: most is gluing vector independence through `ν = m/q−1` and `u = w·x`; a combinator `Indep.comp_pi` would cut ~10.
- Bespoke-line savings are modest (above); value is unification and per-claim cost, not volume.

## `#print axioms` (PROVED, from the build log; all = [propext, Classical.choice, Quot.sound])
Gram.expand, expand_affine, expand_orth, expand_affine_orth, expand_mean_noise, expand_ge_diag, mean_noise_moment, expand_rows, entry_vec_indep, mask_moments;
GramInst.weighted_sum_orthogonal, add_forward, residual_forward, sum_of_mean_plus_noise, attend_mean_plus_noise, grouped_member_sum, linear_init_forward, linear_backward_random,
independent_update_action, dropout_noise_sum, attend_backward_values, attend_backward_probs, contract_backward_keys, contract_backward_queries, noncancel_sum, mul_forward,
delta_rule_readout_moment, coefficient_gradient, gain_param_gradient, broadcast_backward_sum: each printed `depends on axioms: [propext, Classical.choice, Quot.sound]` (gram_b6.log lines 4-33 of Axioms.lean).
