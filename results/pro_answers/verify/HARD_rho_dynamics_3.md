# Referee, round 3: HARD_rho_dynamics_3 (claude answer, branch `claude/sweet-hypatia-bju5ag` @ bce0aae; PR #392)

Refereed 2026-11-22 in a cloud VM (4 cores, 15 GB). Problem: `origin/pro-answers:results/pro_prompts/HARD_rho_dynamics_3.md`.
Earlier rounds: `cl-referee-rho`, `cl-referee-rho2`. Engine file:line is `origin/cl-train-v43` (10bb50f); Lean is the
PR head. The answer's own referees (`REFEREE_EPS.md`, `REFEREE3.md`, `lean/REVIEW_LEAN3.md`) were read after each
verdict was formed. Sections 1, 2 and 3 were each re-derived by an Opus worker with its own scripts; I re-checked every
counterexample and headline number of theirs that this report relies on. `references/` is absent: paper quotes are
checked against `docs/papers/` only.

## What I ran

| Check | Result |
|---|---|
| `derive_for(prenorm_mlp_stack(None), ADAM, Assumptions(depth_coherence=how))` + `parameterize` on clean v43 | INDEPENDENT: `res` L^-1/2; W_a, W_b init n^-1/2, lr n^-1, eps L^-1/2 n^-1. ALIGNED: `res` L^-1; eps L^-1 n^-1. `unresolved == []` at both |
| `rules[name].eps == d.grad[name]` for W_e, W_a, W_b, W_out, both ends | equal in all 8 cases: eps / (gradient entry) has exponent 0 in width and depth |
| Shipped path, one step: `param_groups` → `EngineOptimizer`, 4 betas × 3 base eps × 2 ends, one gradient entry exactly 0 | max \|W_1 − (W_0 − lr g / (\|g\| + eps))\| = 3.5e-18. Group eps = base_eps · L^-1/2 / n as derived |
| `LEAN_NUM_THREADS=3 python tools/lean_cache.py build` on the PR head | `Build completed successfully (6359 jobs).` All from the shared cache (`2829 modules fetched, 0 objects uploaded`) |
| `lake env lean` on the 6 new files, `Generated/`, `Proofs/` and `Axioms/TrainedDeep.lean`, from source | 9 × exit 0, 1-13 s each. 0 `sorry` warnings; `grep` finds no `sorry`, `native_decide`, `axiom` |
| `#print axioms` (from source) | `prenorm_independent_end_coherent_own_identity_holds` and `PNHDepth.toAdd`: `[propext, Classical.choice, Quot.sound]`; all 81 prints of the file are those three |
| `python tools/lean_cache.py build rulecheck`; `sweep_builtin name=prenorm_stack_ind_adam strict=0 cap=200` | answer equals the Python derivation's string byte for byte; it differs from `prenorm_stack_adam` and `prenorm_stack_half_adam` |
| Rulecheck differential suite + claim tests: `TE_REQUIRE_LEAN=1 python -m pytest -n 2 --dist loadfile tests/test_rulecheck.py tests/test_rulecheck_differential_*.py tests/test_claims_trained_deep.py tests/test_claims_rulecheck.py tests/test_disk_cache.py` | `8 failed, 181 passed in 3908.97s (1:05:08)`. **All 8 are one failure of clean v43**, section 4.4 |
| The author's six claim / import test files, `-n 2`, on the PR head; the two failing files on a built clean v43 | PR: `7 failed, 482 passed in 310.11s (0:05:10)`. v43: the same seven fail, plus the Delta budget (`8 failed, 82 passed`) |
| All 13 `_BUILTIN_SWEEPS` units through `_collect_units` + `_mismatches` against the built `rulecheck` | 13 queries, 0 mismatches; with the new unit's expected answer corrupted, 1 mismatch (the comparison can fire) |
| Rebuild budgets, clean v43 / PR head (`tools.lean_import_graph`) | Rules.Delta 33046 / 33105; Rules.Model 29748 / 29807; Rules.Forward 32329 / 32388; Ops.Norm 48209 / 48867; Generated.Norm 26096 / 26754 |
| The engine's ALIGNED reading at the INDEPENDENT end's derived scales (`solve._evaluated` on the derived graph) | `res` = [1, None, None, 1, **L^(1/2)**]; INDEPENDENT reading: [1, None, None, 1, 1] |
| Workers: constants and Lemma 4 by quadrature / Monte Carlo; own Monte Carlo of the eps-recursion; 900-cell floor scan; sbar at 4e7 samples; own integration of the eta1 = 0 system; power of the sd ratios | sections 1-3 |

Not run: `--no-cache`; the full pytest; any training simulation (section 2's raw outputs are not in the appendix).

## Verdict table

| # | Claim | Verdict |
|---|---|---|
| 1a | Adam's first step is exactly g / (\|g\| + eps), eps outside the root; eps / \|g\| width- and depth-free | **Correct**, on the shipped path |
| 1b | Network → recursion, eps > 0, fixed B (T1, T2), mod MT | **Correct.** Headline omits the zero-pivot caveat |
| 1c | Network → recursion, eps = 0, B ≥ 2 under (NA) (T3) | **Proof correct; the answer's statement of (NA) is false as written** |
| 1d | Theorem A_eps at B = 1, constants | **Correct.** Floor valid, 2.7-4 orders loose |
| 1e | √L growth at the ρ = 0 end persists under the shipped eps | **Correct** (T = 1, B = 1, width first; both bounds non-asymptotic) |
| 2a | Trained-map criteria 2.1 | (c), (d) correct. **(b)'s "iff strictly 2-Lipschitz" is false**; (a) needs locally finite jumps |
| 2b | Mechanism, B = 1 | Weights: proved for the step's increment only. "11 of 65 upward (no root)" **not supported by the code** |
| 2c | Region and width numerics | Counts match MAP.md. "No jump resolved at B = 128" **contradicts MAP.md:291**. "No width trend shown" is honest |
| 2d | Labels | Mostly honest now; four are still too strong (section 2) |
| 3a | Theorem Q, scope of the attention recursion | **Correct** as stated in the answer; the appendix's unequal-norm extension is false |
| 3b | sbar restatements | Correct. Two numbers wrong (ω* = .302, ρ_1 = .00093) |
| 3c | Mixed stacks under the shipped Q/K eps | Body fair. **Section 0's T3 summary is wrong** |
| 4 | Lean, PR #392 | Builds, standard axioms, no `sorry`, tie verified. **Not fit to merge as is** (section 4) |
| 5 | Final text after its last eleven fixes | All eleven are in the text; three only partly; the appendices were not updated (section 5) |

## 1. The exchange at the shipped optimizer

**1a. The shipped step. Correct.** `Elementwise.moments` (`calculus.py:1454-1470`): m / (1 − β1) = g and
sqrt(v / (1 − β2)) = |g| at step one, and eps is added after the root (`power == 1`). Executed through `param_groups`
and `EngineOptimizer`, not only through `Elementwise` as the answer did: exact to 3.5e-18 for every betas tried,
including an entry with g = 0 (step 0). `Elementwise.eps` returns the gradient entry's exponent; the derived rules
confirm eps = grad for all four parameters at both ends. So E = eps / |g| is width-free and depth-free, at both ends.
The answer's "~1e-11 at the repo default" is arithmetic from `DEFAULT_EPS = 1e-12` and n0 = 64; nothing ships a
default base eps (`param_groups` requires it where the rule scales eps).

**1b. eps > 0, fixed B. Correct.**
- Lemma OUT: a finite net on a ball plus a Markov tail; deterministic; uses no independence between rows and
  columns, only the column array's own averages (from MT on the ideal vectors). The diagonal j = i is covered by
  uniformity in u.
- The damped step is not rank one, but Ψ1_l, Ψ2_l are fixed, n-independent, bounded, 1/eps-Lipschitz coordinatewise
  maps of earlier G-vars. So the ideal program is a parameterless NETSOR⊤ program and round 2's architecture (ideal
  program + MT + Lemma C) applies. T(t) = t E[Z² / (1 + |t||Z|)], ω_l, μ_l, Var δ_(l+1) = R / q_(l+1) re-derived.
- eps > 0 is used only through fixed-eps Lipschitz constants. The one discontinuity is 1{z > 0} at time 0.
- Independent Monte Carlo of the recursion against the authors' `rec_eps.py` (L = 4): ρ_1 = .1421 / .0540 / .0039
  against .1406 / .0534 / .0037 at e = .01 / 1 / 10.
- **Caveat missing from the headline:** for repeated inputs (singular batch kernel) the limit-law identification is
  not written. The answer says so in 1.6 but section 0 and "no rank, sign or input condition" do not.
- **Scope note, not in the answer or its referee:** eps → 0 and n → ∞ commute at B = 1 (proved as iterated limits)
  but not at B = 2. Identical inputs with MSE labels ±y: eps > 0 gives no step and ρ_1 → 0; eps = 0 gives a full
  sign step and the B = 1 value. "Exact sign dropped" must not be read as "the eps = 0 recursion is the limit of
  the eps > 0 ones" for batches.

**1c. eps = 0, B ≥ 2. The proof is correct; the answer misstates its hypothesis.**
- OUT-SGN's four steps re-derived (|sgn t − q_κ(t)| = t_κ(t) 1{t ≠ 0}; Cauchy-Schwarz; Lemma OUT on the tent; κ → 0).
- **The limit of Σ_b A^b B^b always has an atom at 0** with ReLU: a row or column is dead for every b with
  probability P(all ζ^b ≤ 0) ≥ 1/4 at B = 2 with nonnegatively correlated inputs. EXCHANGE_EPS.md handles this
  correctly: its (NA1) / (NA2) are stated off the dead rows and columns, where sgn(0) = 0 matches exactly at finite n
  and in the limit. Its sufficient condition (kernel positive definite on the batch, every limit loss derivative
  nonzero) is proved, including at l = L where the δ row is rank one.
- **Must fix (answer 1.6):** "a no-atom condition (NA) on the limit of sum_b A^b B^b" is false as written. Write:
  "no mass at Σ_b χ_b A^b B^b = 0 off the dead rows and columns".
- "eps = 0" here is the sgn step with sgn(0) = 0. The shipped formula at eps = 0 is 0/0 on those entries.

**1d. Theorem A_eps at B = 1. Correct.**
- k0 = 0.0861214, P1 = 0.6826895, (√2/3) k0² P1² = 1.6295e-3, 2 k0 P1 / 3 = 0.0391961: all reproduce.
- Lemma 4 (the tanh identity) is exact: given |X|, |Y| the sign patterns have weights exp(±r x y / (1 − r²)).
  Monte Carlo at r = .2, .6, .95 with three odd pairs, one discontinuous: agrees to 4 digits.
- Pair sum Σ_(l ≠ l′) r_ll′ ≥ √2 L (L − 1) / 3: minimum ratio 1.414 over L = 2..3000.
- The floor is uniform in L on {a ≤ a_max}: L enters only through a and the pair sum.
- 900-cell scan: min ρ_1 / floor = 556 (the answer's 360 cells: 745). "The smallest recursion value is 745 times
  the floor" should read "the smallest ratio".
- 1.6's "coherence of the own part with r for one-signed loss derivatives: PROVED (limit)" is proved for eps > 0
  only (EXCHANGE_EPS.md 7.4(c), integration by parts with q′ > 0). Label it so.
- The batch non-floor (identical inputs, cancelling loss derivatives) is right, with the eps = 0 restriction as stated.

**1e. The ρ = 0 end under the shipped eps. Correct.**
- S_eps: E[Z^r D_l] ≤ 0 termwise; τ_l ≥ σ1 k0 P1 / ((1 + e_l) sqrt(p_(l+1))); Σ_l sqrt(l / L) ≥ 2L / 3 (minimum ratio
  1.0002 for L ≤ 3000). The bound holds for every L ≥ 1, every c > 0. D_eps's Gronwall step is right.
- Hence ‖c Σ D_l‖ = Θ(c L / (1 + E)) under η2 > 0, a ≤ a_max, E1 ~ E2. On the engine path E1 / E2 = σ1 / σ2 (one
  base eps, equal exponents: checked in 1a). The noise part is O(c √L) = O(1).
- With c ~ L^-1/2 and eps on the gradient's scale (what ships), E is depth-free and the step-one displacement is
  Θ(√L) for every base eps. It is bounded iff eps ≥ √L × the gradient entry, i.e. an eps exponent of depth^0 where
  the engine derives depth^-1/2; at that point the step is SGD-like with a per-entry size O(L^-1/2), which is the
  α = 1/2 rule's lr, not a different direction.
- Numbers match `growth.out`. At e = 1, drift² / L still falls (.041, .038, .029, .024 at L = 4..128): Θ(L) is the
  theorem, not the table. The answer's "network at n = 2000 agrees at L = 4, 16, 32" compares makeup² and ⟨r, ΣU⟩,
  not drift².
- Scope, as before: T = 1, B = 1, probe = train, frozen embedding and read, width first, mod MT.

**Hypotheses.** The answer's 1.7 list is accurate with three edits: "eps = 0 for B ≥ 2 under (NA)" with (NA) as in
1c; "every fixed B" needs "distinct inputs, or the unwritten zero-pivot identification"; add "the eps → 0 limit does
not commute with n → ∞ at B ≥ 2".

## 2. The trained map

**Criteria (2.1).**
- (a) root count 1 − U + D: holds when jumps are locally finite (MAP.md's definition). The answer's "regulated
  (one-sided limits exist)" allows jumps accumulating at a point, where U = D = ∞. "An upward jump leaves a window
  with no branch factor; a downward jump gives two" is the single-jump case.
- **(b) is false as stated.** "Single-valued and 2-cycle-free for every c_hat iff ln J is strictly 2-Lipschitz in
  ln c", labelled PROVED with the general case credited to REFEREE3.md. Counterexample (checked by hand): L = 64,
  J(c) = 1 if floor(ln c) is even, e⁴ if odd. With x = ln c, ln M = 2x + ln L + ln J maps the even intervals onto
  [4k, 4k + 2) and the odd ones onto [4k + 6, 4k + 8): a bijection, so one root for every c_hat. ln J − 2x maps them
  onto (−4k − 2, −4k] and (−4k, −4k + 2]: injective, so no 2-cycle. 1 ≤ J ≤ e⁴ < L, jumps locally finite, and ln J
  jumps by 4. REFEREE3's argument assumes a first jump; here there is none (they accumulate at c → 0). The forward
  direction and the two chord criteria are correct. Label: PROVED for continuous J, or J with a first jump.
- (c) multipliers and (d) are correct. J ≤ L is Cauchy-Schwarz on ‖Σ g_l‖² ≤ L D, at every step; the answer never
  says so. inf J > 0 is rightly marked an assumption.

**Mechanism (2.2).**
- "Locally constant off Z" and "a weight jump needs Θ(n²) flips": correct.
- B = 1: only the increment of the step t with f_(t−1)(c) = y is rank one. The trained weights at T jump by up to
  2(T − t) + 1 rank-one terms (rank one only at T = 2), and only if nothing else changes at that c (REFEREE3's
  "and nothing else does" was dropped).
- "The jump sits at f_1(c) = y to ≤ 5e-6" is true by construction: `p1.py` bisects on that pattern.
- "Two self-consistent ρ: 0.159 and 0.020": these are the two sides of the jump; each is self-consistent at one
  edge of the c_hat window, never both for one c_hat.
- **"11 of 65 upward (no root)" is not supported.** `p1.py:94-95` stops the bisection at a third sign pattern and
  keeps the coarse bracket; a coarse cell adds up to 0.054 of ordinary growth to ln M, more than every reported
  upward jump (0.012-0.017). `b1an.py` does not check whether a downward jump elsewhere covers the gap. So "existence
  fails in narrow windows" (2.5) is unverified.
- B ≥ 2: numbers match MAP.md. "Steepness comes from near-cancellation of the last step's gradient" was not
  measured (no ‖g‖), and sequence 3 flips 75 % of its step-5 signs.

**Region and width (2.3).**
- All counts, grids and the two-sequence follow-up match MAP.md. "No width trend is shown in either direction" is
  the honest reading.
- "2 of 3 at n = 2048 (one chosen for its feature)" should not sit beside the unbiased rates: unbiased it is 1 of
  2, and that one has an ln M drop of 0.027. The grids differ by 5× across widths and no common-grid table is given.
- **"No jump resolved at B = 128" omits MAP.md:291**: E, n = 256, sequence 1 is "jump-like at this resolution".
  That is the realisation the answer calls "clearly unstable (F′ = −4.4)"; if it is a jump, F′ is a grid artefact
  and that c_hat may have no root. Round 2 measured −3.3 for the same case.
- The (η, T) rule "with at least one step to follow" is post hoc: `scan.py` records whether any step reversed.

**eps and memory (2.4).** The two PROVED statements hold (Adam's entrywise constant is about 0.33 √t / |g_1| with
bias correction). "Entries with zero history … remain sign steps" is true at eps = 0 only; REFEREE3's qualifier was
moved out of the clause. The numerical conclusions are proportionate.

**Depth-constant ρ (2.5).** "Neither supported nor refuted" is right. "The exponent is unaffected needs J = Θ(L) on
both roots" is sufficient, not necessary (J(c_a) / J(c_b) = O(1) is enough).

**Are the labels honest now?** Yes, with four exceptions: 2.1(b)'s PROVED "iff"; 2.2's "11 of 65 … (no root)"; "no
jump resolved at B = 128"; "two self-consistent ρ". And one disclosure is missing: every number in 2.2-2.5 is
unverifiable, because `map/out` is not shipped; the queue scripts (`q1.sh`, `q1b.sh`) schedule Adam at n = 1024 and
other seeds and windows than MAP.md reports, and whether those ran cannot be checked.

## 3. The attention restatements

- **Theorem Q: correct as the answer states it.** Each position is normalised before mixing, so every position reads
  the same mixed input at every block; n ∂L/∂W_O = c (Σ_i Δ_(l+1,i)) ζ_lᵀ and n ∂L/∂W_V = c W_Oᵀ (Σ_i Δ) x̄_lᵀ are rank
  one at every n, whatever the norms. The four pre-sign variables have positive variance iff ρ̄_0 > 0 and mean χ ≠ 0.
  e_V + e_O > 0 and L ≥ 2 belong to the two-sided bound, not to Theorem Q.
- **ATTN3.md:97-98 (unequal token norms, not repeated in the answer) is false.** The limit of d̄_(L+1) is
  (S⁻¹ Σ_i χ_i / sqrt(q_(L+1,i))) Z^r. With S = 2, q0 = (1, 4), Q the common write energy and
  χ = (1, −sqrt((4 + Q) / (1 + Q))), mean χ ≠ 0 and d̄ ≡ 0. The hypothesis there must be Σ_i χ_i / sqrt(q_i) ≠ 0.
- Two-sided bound and the y = x² / L repair: correct; "8e3 against 2.2" matches `a1.out`.
- sbar: −.0002 / .134 / −.156 reproduce (4e7 samples: +.00028, .1339, −.15655). "Only if" for MLP-only units and
  the one-signed converse hold for the ODE system. **Label:** for S ≥ 2 MLP units there is no proved recursion
  either (ATTN3.md:14-16 says "HEURISTIC twice"); the answer's legend says only the continuum step is heuristic.
- η1 = 0 trap criterion: correct, for MLP-only units (the bullet does not say so). **Numbers:** ω* = .3022, not
  .305; ρ_1 = .00093 at c0 = 1024 (own integration, and the answer's `ode.py` at 2e5 samples), not .00084. Still
  below N / (I + N) = .00101, tending to .00050, so the claim stands. "At η1 > 0 the formula holds on both
  examples" has no support in the appendix past c0 = 256, where ρ_1 is 2.2× the formula; a rerun at c0 = 1024 gives
  .00106.
- "Codimension-one cone": not an iff, unlabelled, and the argument (oddness plus continuity) gives a separating
  set, not codimension one.
- Vector reads, C1′ and its S = 3 counterexample (kernel [[1, 1, −.8], [1, 1, −.8], [−.8, −.8, 1]], column sums
  (1.2, 1.2, −.6)): correct.
- Shipped Q/K eps: `tests/golden/derivation/transformer.txt:513-516` gives W_q0, W_k0 init n^-1/2, lr n^-1, eps
  n^-3/2. Step one moves Q/K. Correct.
- **3.3's numerics.** With 8-12 seeds the sd has relative error 21-27 %. At L = 4 six of eight ratios reject n^-1/2
  decay; the L = 16 cells do not discriminate. The modes share seeds: about two independent tests. "Not seen to
  fall; not shown" is fair. Missing: the mean shift is still moving at the top width (REFEREE3 M8); the
  attention-only exchangeable control (`c1_a_exch.out`) falls only like n^-1/2, not "~3x per 4x"; the hidden-eps sds
  are printed to one digit.
- **Section 0, T3 is wrong:** "the seed spread of ρ_1 is not seen to fall with width". It falls (`c1_am.out`, L = 4,
  S = 4: .0190, .0144, .0057). What does not fall is the sd of the paired Q/K-induced difference, for a
  non-exchangeable kernel, about 5 % of the spread at n = 4096.
- 3.4 (release models inherit nothing; nothing proposed for the engine): agreed.

## 4. Lean in PR #392: `prenorm_independent_end_coherent_own`

**4.1 Build, axioms, sorry.** Full build passes (6359 jobs, all cached). The nine new or changed files elaborate
from source. Axioms: propext, Classical.choice, Quot.sound. `sorry`: 0. No `native_decide`, no `axiom`.

**4.2 Statement review (`docs/cloud_tasks.md:44-56`).**

| Statement | Bounds what | Hypotheses that can fail | Witness | Prose |
|---|---|---|---|---|
| `half_unstable` | the model `PNNet` along sizes | `hgrow` (k² X_own unbounded) is the content; `PNHDepthAdd` | `cohNet` only, prop = 0 | honest |
| `evaluates_ind`, `valsInd[7]` | the Lean rule model's evaluation | none | n/a | honest |
| `cohNet_base0` | the witness's data against upper-bound scales | none | see below | honest |
| `cohNet_not_changeR` | the model's stream entry against entry 7, on events of probability ≥ 3/4 from N = 12800 | none | model only | honest |
| `PNHDepth.toAdd` | the model | `Gs`, k² L = O(1) | no instance, no user | dead code |

**Is the witness genuinely nondegenerate?** By the letter of the bar, yes: random (Z_a and the readout signs),
width ⌈N⌉ + 1 → ∞, a nonzero draw-dependent step, and a tail bound below 1/4 from N ≈ 300. It is the "cheap route"
round 2 asked for. In substance it is thin in three ways, all disclosed:
- The forward pass is deterministic. Input and embedding are the constant 1 and W_b's init is 0 (not the engine's
  n^-1/2; `PNBase0` holds as upper bounds), so the stream is the vector 1 at every depth and every block reads the
  same u0. The Gaussian matrices enter only through one scalar per block, its mean relu, which concentrates.
- The coherence is put in by hand: ΔW_b,l = −(1/m) σ τ_lᵀ with one σ for all blocks. The theorem then says that L
  parallel vectors of size L^-1/2 add to L^1/2. `AdamStep` takes "ANY sequence" as its gradient in v43 already, so
  this is the family's convention, not a new weakness.
- It is about the model. The model drops ΔW times the relu's change through the moved stream; with σ = 1 that term
  is the whole dynamics and the executed network stays bounded. With σ = the readout signs the executed network
  grows too, numerically only.

The ray is width = depth, so width^-1 and depth^-1 cannot be told apart on it; it does separate the witness's step
(N^-1) from the α = 1/2 rule's (N^-3/2).

**A stronger statement is reachable, and it is the engine tie the claim lacks.** At the INDEPENDENT end's derived
scales the engine's own coherent reading gives the final stream's change L^(1/2) (`res` = [1, None, None, 1, L^(1/2)],
run above). That is the witness's rate: ms(s_L) = k² (Σ_l amp_l)² with E amp_l² ≤ n / (2N), so O(L) follows from
Cauchy-Schwarz and the claim already has Ω(L). So: add the builtin for the ALIGNED reading at these scales and state
that `cohNet`'s stream entry is Θ of that evaluation's entry 7 and not bounded by the INDEPENDENT one. Then the
claim verifies a number the engine computes, instead of "no rule reads it". The bar says to prove the stronger
statement when it is reachable.

**4.3 The rulecheck tie.** Correct.
- Python side: `_final_evaluation(prenorm_mlp_stack(None), ADAM, Assumptions(depth_coherence=INDEPENDENT))` runs
  `derive_for`, so the branch multiplier and the lr are the derived ones. Lean side: `opsInd` hard-codes depth^-1/2
  and width^-1 and sets `depthCoherence := "independent"`; `evaluates_ind` proves its evaluation is `valsInd` by
  `decide +kernel`. The exe's answer equals the Python string exactly, and `valsInd` equals `final_values`.
- The tie discriminates: the answer differs from both sibling builtins, and from the ALIGNED reading of the same
  scales (L^(1/2) in entry 7).
- `valsInd` is an `abbrev` of `valsAligned` (the α = 1 stack read coherently). True, and confusing next to the
  point above; give it its own name or a comment.
- `tests/test_claims_trained_deep.py::test_independent_end_scales_are_the_derived_rules` checks the same scales in
  Python without Lean. Good.

**4.4 The differential suite. It cannot pass on v43; the new unit passes in isolation.**
- `8 failed, 181 passed in 3908.97s (1:05:08)`. All eight (`test_lean_rule_model_equals_rules_py` and seven corpus
  readers) fail at one line: `DerivationError: init_coherent read_attn0: ['#averaged'] name no dim of its operands or
  output`, raised in `_coherent_average_queries` while the corpus is built.
- The same call raises the same error on a clean `cl-train-v43` worktree. The PR does not touch that unit. **The
  train's differential suite is red at v43**, so the reviewer's one merge condition ("run the suite once") cannot be
  met by this PR.
- In its place: all 13 builtin units through the suite's own `_collect_units` and `_mismatches` against the built
  `rulecheck`: 0 mismatches; a corrupted expected answer for the new unit is caught.

**4.5 The budget hunk.** Clean v43 measures Rules.Delta = 33046 against 33000:
`tests/test_lean_import_graph.py::test_edit_rebuilds_only_its_users[TensorEngine.Rules.Delta]` fails there
(`assert 33046 <= 33000`, run). The PR adds 59 lines to that rebuild set (ModelInd 18, Generated +30,
Proofs/TrainedDeep +7, Axioms +2, Protocol +2) and one module (`ModelInd`). So the overflow is the train's, the
PR's own growth is 0.18 %, and 34000 follows the file's rule (next thousand). Justified in size, but it is not this
PR's hunk to carry: the train should fix its baseline, and this PR should then not touch `BUDGETS`. The hunk also
deletes the measurement history comment; keep it. Margins after the PR: Ops.Norm 133 lines, Rules.Model 193,
Generated.Norm 246.

**4.6 The import StreamGram → TrainedAttention.Det.** For `TrainedAttn.ms_sub` (three uses). v43 already has the same
import in `Proofs/TrainedDeep/InitHolderGauss.lean:4`, and `Det.lean` imports only Mathlib and `OpsReal`, so there is
no cycle and no new pattern. A nit: move `ms_sub` to a shared basic module in a train cleanup; not a merge blocker.

**4.7 Other findings.**
- `PNHDepth.toAdd` has no user and no instance: dead code under CLAUDE.md. Remove it (and its `EXTRA_THEOREMS`
  line) until the HDEPTH derivation for depth-free forcings exists.
- `docs/formalization.md` is edited in a task PR (`docs/cloud_tasks.md`: don't). Leave it to the train.
- The claim text is 2243 characters, mid-range for the area (590 to 8489); its numerics sentence could go.
- `test_independent_end_witness_stream_grows_with_depth` simulates a numpy copy of the witness. It matches the Lean
  definitions line by line (checked). Acceptable for a witness; it is not a test of shipped code.
- Round 2's seven before-merge items: 1-7 are met as the answer says, 4 by the "no rule reads it" branch.

**4.8 Fit to merge?** No, not as is. What must change:
1. The train first: fix v43's `_coherent_average_queries` failure and the Rules.Delta baseline. Then rebase, drop
   the `BUDGETS` hunk, and run the differential suite to a green `test_lean_rule_model_equals_rules_py`.
2. Remove `PNHDepth.toAdd`.
3. Drop the `docs/formalization.md` hunk.
4. Squash, and leave `results/` out of the merge (the PR says so).

Should change (the bar's "stronger reachable" rule): the two-sided statement against the engine's ALIGNED reading
(4.2). With it the claim earns its 1374 lines; without it, it is a correct, honest, weak research claim whose only
engine content is the evaluation tie.

## 5. The final answer text

The last revision applied all eleven of REFEREE3's must-fixes to the text (M1-M11 checked line by line). Residue:
- Partly applied: M3 (the eps = 0 qualifier), M8 (the mean-shift caveat dropped; section 0 T3 adds a new
  misstatement), M11 ("and nothing else does" dropped). Section 5's first bullet drops "finite-n".
- Should-fix 8 was attached to the wrong object (the class, not the two-sided bound).
- **The appendices were not updated.** MAP.md:17-18, 28, 30, 166-167, 262, 270 and ATTN3.md:39-41, 131, 392, 544,
  B.2(e), B.2(f) still carry the claims the answer withdrew ("not deterministic", "continuous with no eps", "not
  shrinking with n", the (1, −.3) artefact numbers). A reader of the appendix gets the old claims.
- REFEREE3's own numbers .305 and .00084 were copied into the answer and are off (section 3).
- New in this round, not found by the answer's referees: the (NA) misstatement (1c); the eps > 0 restriction on
  7.4(c); the 2-Lipschitz counterexample; the "11 of 65" code path; the unequal-norm counterexample; the L^(1/2)
  engine reading (4.2).
- Section 4 of the answer is accurate against the tree: 15 files, +1374; the build line and axioms reproduce;
  round 2's `prenorm_half_unstable_coherent_own`, `zlNet`, `stream_proj_ge` are gone. Its test line reproduces (`7 failed,
  482 passed in 310.11s (0:05:10)`, `lean skips: 0`), and the same seven tests fail on a built clean v43 (run: six in
  `test_formalization_map.py`, `test_project_imports_are_what_modules_use`), which also fails the Delta budget.

## Must fix in the answer

1. 1.6: (NA) stated off the dead rows and columns. Section 0 and 1.6: the zero-pivot caveat beside "every fixed B".
2. 1.6: own-part coherence for B ≥ 2 is proved for eps > 0 only.
3. 2.1(b): the 2-Lipschitz "iff" holds for continuous J or a first jump; (a) needs locally finite jumps.
4. 2.2: "11 of 65 upward (no root)" and 2.5's "fails in narrow windows": unverified until the bisection is fixed.
   "Two self-consistent ρ": the two sides of one jump.
5. 2.3: "no jump resolved at B = 128" against MAP.md:291.
6. Section 0 T3: the paired Q/K difference, not the seed spread of ρ_1.
7. 3.2: ω* = .302, ρ_1 = .00093; drop "holds on both examples" or run it.
8. Update MAP.md and ATTN3.md, or mark them superseded by the answer. Ship `map/out` or say the numbers cannot be
   checked.

## Engine consequence for the ρ = 0 option

- **No coefficient moves.** eps stays on the gradient entry's exponent at both ends ("eps tracks the quantity it is
  added to"). A depth-free eps would bound the step-one displacement only by turning the step into SGD with the
  α = 1/2 rule's size; that is a different parameterization, which the engine already derives, not a repair of this one.
- **The ρ = 0 (INDEPENDENT) end stays a user assertion, and that assertion is now known false at step one on the
  engine's own path in the width limit:** with eps as shipped, B = 1, frozen embedding and read, the stream moves by
  Θ(√L) for every base eps (1e, mod MT). Round 2 had this for the exact sign; the eps gap between that theorem and
  the path PR #383 measures is closed. The engine's coherent reading of the same scales already says L^(1/2) (4.2):
  theory, the engine's ALIGNED evaluation and #383's measurement agree.
- So round 2's work item 2 is what remains, and it can now cite a theorem at the shipped eps: one `Stated`, emitted
  from `depth_factors` when the asserted ρ_0 is 0 and the hidden lr has no depth factor, saying the independent
  reading is contradicted after one step (T = 1, B = 1, width first) and that the coherent reading of these scales is
  L^(1/2). Read from the law's exponents, never from names; with the negative controls round 2 listed.
- Nothing from sections 2 and 3 enters the engine: no ρ from constants (the trained map is not single-valued past
  one step), no sbar condition, no attention recursion.
- Not settled: B ≥ 2 (no floor is proved; identical inputs with cancelling losses take no step), T ≥ 2, trained
  embedding or read. The default (ALIGNED, `res` L^-1) is untouched by all of this.

## Report

- **Verdict: accept section 1.** The exchange at the shipped optimizer is proved mod MT for eps > 0 at every fixed
  batch with distinct inputs, and for the exact sign at B ≥ 2 under the appendix's (NA); Theorem A holds at B = 1
  with correct, loose constants; the √L growth at the ρ = 0 end persists under the shipped eps. One false statement
  of a hypothesis in the answer text, no wrong proof step.
- **Sections 2 and 3: accept as restatements and numerics, with the eight must-fixes.** One PROVED "iff" is false,
  one numerical count rests on an unsound code path, one summary sentence is wrong.
- **PR #392: not fit to merge as is.** The Lean is sound (builds, standard axioms, no `sorry`, tie verified by
  hand), the witness passes the bar's letter, and the blockers are mostly the train's (v43's differential suite and
  Delta budget are red). The PR must drop dead code, the docs and budget hunks, and should take the two-sided
  statement against the engine's coherent reading.
