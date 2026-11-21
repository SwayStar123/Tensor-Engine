# Referee, round 2: HARD_rho_dynamics_2 (claude answer, branch `claude/sweet-hypatia-bju5ag` @ ffb271b)

Refereed 2026-11-21 in a cloud VM (4 cores, 15 GB). Independent of the answer's own referees (`REFEREE2.md`,
`exchange/REFEREE_EXCHANGE.md`), which I read only after forming each verdict. Problem:
`origin/pro-answers:results/pro_prompts/HARD_rho_dynamics_2.md`. Round 1: `cl-referee-rho`.
File:line for engine code is `origin/cl-train-v43` (1d72aaf) unless marked; Lean is the answer branch (master-based).

**Not available:** `references/` (paper TeX) is absent, so paper quotes are checked against `docs/papers/*.md` only.

## What I ran

| Check | Result |
|---|---|
| `LEAN_NUM_THREADS=3 python tools/lean_cache.py build TensorEngine.Axioms.TrainedDeep` | `Build completed successfully (3490 jobs).` Axiom prints in section 6 |
| `lake env lean TensorEngine/Proofs/TrainedDeep/HalfUnstable.lean` (from source) | exit 0, 8.6 s, no warnings; 0 `sorry` |
| `git apply --check item5_drafts.patch` on v43 | applies; conflicts with PR #383 (section 7) |
| T = 1 recursion scan, extended: 189 cells, 5 (σ1, σ2, q0), e up to (10, 10), c in [1e-3, 1e3], L up to 512 | min d ln M / d ln c = 1.436; min d ln J / d ln c = −0.56; J in [1.0004, 0.996 L]. No counterexample |
| Fixed-point case A (T = 5, L = 16) rerun, n = 256 seed 2 and n = 1024; 12 new seeds at n = 256, 2 at n = 1024 | section 2 |
| `q3.run` rerun: base, random-label Adam, η = 3, η = 0.03 (extended to L = 128), n = 512, 3 seeds | reproduces `TABLES3_FULL.md`; section 3 |
| One sign step, n = 1500, L = 8, 16, 32, 2 seeds, base plus 5 adversarial corners (36 runs) | the step-one bound holds in all 36 |
| Attention bound grid, extended to 8640 points; recursion vs network at 3 new points; sbar Monte Carlo | section 5 |
| Hand re-derivation | EXCHANGE.md 2.1b, 2.3, 3.2, Lemma C, Cor. 2(c); HORIZON.md I.1-I.3, II.1; Lemma W, Theorem H |

Not run: pytest, the full `lake build`, `--no-cache`, the answer's 276 loops, `exchange/check.py`. Numerics were
rerun by a Sonnet worker and the attention section refereed by an Opus worker; I checked their counterexamples.
Every T ≥ 2 number below is from the answer's torch reimplementation, not the shipped path.

## Verdict table

| # | Claim | Verdict | Basis |
|---|---|---|---|
| 1 | Limit exchange: Theorem A for networks at T = 1, B = 1, exact sign and ReLU, mod MT | **Correct.** Label fair | section 1 |
| 1b | "MT is already in the repo's Lean" | **True of the Master Theorem only.** The encoding, the `limLaw` identification and the coupling lemma are on paper | section 1 |
| 2a | Law-E fixed point exists (T = 1 recursion) | **Correct** | continuity + J in [1 + c1(L−1), L] + IVT |
| 2b | Uniqueness iff M(c) = c² L J_L(c) strictly increasing | **Correct, exact** | M continuous, 0 → ∞ |
| 2c | Criterion "holds on every scanned configuration"; d ln M / d ln c ≥ 1.59, \|F′\| ≤ 0.21 | **Holds; the two constants do not** beyond L ≤ 64 | 1.436 and 0.28 at L = 512 |
| 2d | Period-2 cycle and two-root seed are solver artefacts, gone at n ≥ 1024 | **Not supported as worded** | section 2 |
| 3a | ρ = 0 end: stream moves by ≥ c0 √L η2 σ1 / (3π) after step one (Theorem A's class) | **Correct** | re-derived; 36 of 36 runs |
| 3b | Growth "in 13 of 14 regimes at T = 2, 5, 20", the 14th being η = 0.03 | **Miscounted** | 13 / 12 / 13, and the exception changes |
| 3c | Agreement with the shipped path | **Consistent with PR #383**; the answer's own shipped-path slope is not | section 3 |
| 4 | Lemma W, Theorem H | **Correct, trivial**; measurable only where J already is | section 4 |
| 5a | Attention-only: no uniform floor | **Correct for a recursion no trainable-Q/K network follows** | section 5 |
| 5b | Sign-balance condition, "only if" | **Overstated; condition misnamed** | two counterexamples |
| 5c | Vector reads remove the degenerate case | **False** | rank-2 counterexample |
| 5d | Q/K: shipped ε = n^-3/2, step 1 moves | **Correct** | golden lines |
| 6 | `HalfUnstable.lean`, `prenorm_half_unstable_coherent_own` | **Builds; weak; verifies no engine computation; not fit to merge** | section 6 |
| 7 | Drafted patch for items 2-6 | **Incomplete (no item 6), partly superseded, one stale sentence, one bug** | section 7 |
| T1 of the prompt | P+ at fixed T and under the SDE clock | **Not answered**: withdrawn, neither proved nor refuted | answer lines 9-10 |
| T2 of the prompt | ρ as a function of tuned constants | Declined. **Agreed** (round 1 rejected it) | |
| T5 of the prompt | Bridge the 27 Gram theorems to `Flow.lean` / #372 | **Not done** | answer lines 12-14 |

## 1. The limit exchange

**Verdict: correct. "PROVED (network, mod MT)" is the right label, and the MT it needs is in the repo's Lean.**

Re-derived, every step:
- **Ideal program** (EXCHANGE.md 3.1): same weights, exact sgn and step, every data-dependent scalar frozen at its
  limit. It has only MatMul lines and fixed coordinatewise maps of earlier G-vars. So it is a parameterless NETSOR⊤
  program; the false parameter-controlled ⁺ theorems (`tp3.md` 9a#16, G5b) are not used.
- **Its limit** (3.2): all time-0 G-vars are fresh independent Gaussians (each Stein coefficient is an expectation of
  a product of independent centred factors). At time 1 each matrix has one earlier same-side use and one transposed
  use, both with nonzero pivots, which gives LIMIT.md 2.1 (i)-(iv). I recomputed the five cases against
  `Measurable/Limit.lean:42-71` (`retained`, `cStar`, `resStar`, `qStar`, `dStar`, `stepRow`): they match 2.1b.
- **Coupling lemma** (Lemma C): deterministic given the operator-norm event and the ideal program's averages. The
  only non-Lipschitz step is (R4), and Lemma SGN is right: F(a_i) ≠ F(ã_i) forces |ã_i| ≤ ε or |a_i − ã_i| ≥ ε.
  It needs only "no atom at 0" for the four pre-sign limits, which are centred Gaussians of variance σ1², σ2² p_(l+1),
  q_l, p_(l+1). All four are time-0 quantities: no sign argument depends on another sign vector.
- **Random loss sign** (Cor. 2(c)): (r, s) → (−r, −s) is an exact finite-n symmetry. Correct.

The cited theorem and its Lean form:
- `tp3.md:121` (`thm:NetsorTMasterTheorem` [N:186-200]): polynomially bounded φ and ψ, no continuity, either
  orientation. sgn and 1{z > 0} qualify. None of the repo's recorded errata (9a#1-16) touches it.
- `netsor_measurable_master_rate_identity` (`Generated/ProgramsMeasurable.lean:10`, proved in
  `Proofs/ProgramsMeasurable.lean`, on master): Borel φ_k and ψ with |·| ≤ A(1 + ‖u‖)^p, any reuse and orientation,
  no nondegeneracy, a.s. under every coupling. **It covers both discontinuities used** (sgn on u_l, h_l, δ_(l+1); the
  step on z_l), and the tent and ramp tests of Lemma C.
- Three things stand between that Lean theorem and Theorem 1, all on paper only:
  1. the encoding of h_1, r as A_1·1, A_2·1 (the Lean program has no initial vectors);
  2. the identification of `limLaw` with the recursion (2.1b; hand-checked here and by the answer's referee, never
     run in Lean; the repo itself lists this identification as "on paper" for Borel φ, `formalization.md` G5a);
  3. Lemma C and Lemma OP.
  So "the repo already has it in Lean" is true of the Master Theorem and of nothing else in the proof.

Hypotheses, each checked for use:
| Hypothesis | Used where | Can it go? |
|---|---|---|
| Gaussian h_1 (frozen Gaussian embedding of one input) | initial vector of the program; no-atom of sgn(h_l) | not by this proof |
| Gaussian read r | initial vector; no-atom of sgn(δ_(l+1)); `<r, v>` → 0 | not by this proof |
| c > 0 | sign of the gradient; c = 0 has no step | c < 0 by symmetry, not written |
| frozen embedding and read | the update touches W1_l, W2_l only | embedding step plausible (sgn(δ_1) has no atom), not written |
| probe = training example | H_1 = h_1 | open |
| B = 1 | rank-one step | open (entrywise sgn of a sum) |
| eps = 0 in Adam and in the norm | exact sign; RMS norm without ε | a norm ε is harmless; Adam ε > 0 is open |
| L fixed, width first | every constant grows with L | no uniformity in L |

What the label must not be read as:
- It is not a statement about the shipped path: the engine ships Adam ε > 0 and a norm ε. PR #383 measures that path.
- "lim_n ρ_1^(n) ≥ c1 for every L" holds with n ≥ n_0(L), n_0 unknown. No rate (the coupling gap is ~ n^-1/4).
- Corollary 2(b) also rests on the recursion inequality ρ_1 ≥ c1, hand-refereed in round 1, not formalised.

## 2. The fixed point

**Existence: correct.** HORIZON.md I.1 (continuity of c → ρ_1(L; c): the discontinuous factors 1{x > 0}, sgn(u)
never contain a parameter; dominated convergence; denominators bounded below) and I.2 (G(c_hat / L) ≥ 0 because
J ≤ L; G at the upper end ≤ 0 because J ≥ 1 + c1 (L − 1); intermediate value theorem) hold. It uses Theorem A for
the lower bound on J, so it is for η2 > 0.

**Uniqueness criterion: exact as stated.** c is a fixed point iff M(c) = c_hat². M is continuous, M(0+) = 0,
M → ∞, so there is one root for every c_hat iff M is strictly increasing. d ln J / d ln c > −2 suffices. The
iteration multiplier −(1/2) d ln J / d ln c and the two-root ratio bound are right. One loose line: I.3 says a
2-cycle needs d ln J / d ln c > 2 "at a fixed point"; what follows is only "\|F′\| ≥ 1 somewhere". The text
refers to a section I.5 that does not exist.

**Checked as claimed? The criterion yes, the constants no.**
- The shipped scans reproduce for L ≤ 64 (`limscan.out`: 60 cells, min d ln M / d ln c = 1.589; `s1.out`: 40 cells,
  d ln J / d ln c in [−0.395, +0.056]).
- Extended scan (189 cells): min d ln M / d ln c = **1.436** at e = (5, .05), L = 512; min d ln J / d ln c = −0.56;
  \|F′\| up to 0.28. So "≥ 1.59" and "≤ 0.21" are L ≤ 64 statements. M is increasing in every cell; the margin
  to −2 is still a factor 3.5.
- All of it is finite differences on grids with Δ ln c ≈ 0.3. Analytic monotonicity is open, as the answer says.

**"Solver artefact": not supported as a blanket explanation.**
- Counts from `F_TABLES.txt`: 7 of 16 flagged at n = 256, 0 of 7 at n ≥ 1024. Correct as counted. The seven are
  3 + 1 + 2 + 1 seeds over four case-widths.
- Period-2 case (T = 5, L = 16, n = 256, seed 2), rerun: the root at 0.0530 with slope −2.2 is the **64-example
  probe's** root. The 512-example probe has its root at 0.0696 with slope −0.28, the training batch at 0.083. But
  the steep falling stretch (F from 0.065 to 0.044 over ρ_in = 0.050..0.058) is on all three probes, local slope
  −2 to −3 on the 512 probe. So: the steep feature is a property of the n = 256 trained map; where the 64-probe
  root lands in it is probe noise; that plain iteration cycles is the solver. Three causes, not one.
- Two-root case (T = 20, L = 32, n = 256, seed 1): "one crossing on a 512-example probe" is true. That single
  root has F′ = −3.3 (training batch: −3.7). It is an unstable fixed point of the finite-n map on the better
  probe. "Probe noise, plus a start accepted while creeping" leaves that out.
- Width: the n ≥ 1024 grids have steps 0.005, 0.008, 0.020; the steep features at n = 256 are 0.005-0.01 wide. The
  T = 20 case at n = 1024 cannot resolve them. New seeds for the T = 5, L = 16 case: 2 of 12 flagged at n = 256
  (5 of 18 with the answer's), 0 of 2 at n = 1024, one of those two with a local slope near 6 away from the root.
  This is too little to call a width trend. The answer says "a trend, not a proof"; I would say "not shown".
- What stands: at T = 1 the limit object has a unique fixed point on every scanned cell, so none of this is a
  bifurcation of the T = 1 limit. Past one step the exact-sign map c → J is discontinuous where a loss derivative
  changes sign (the answer's T = 2 instance), which gives genuine multiplicity that survives width. That is the
  answer's own conclusion and the right one: ρ from constants is not single-valued past one step. All roots stay in
  the bracket of I.2, so no exponent moves.

## 3. The ρ = 0 end

**Step one: correct.** For s = +1: `<r, U_l> / c = ν_l R / s_(L+1) − η2 κ_l sqrt(2R/π) sqrt(q_(l+1) / q_(L+1))`.
Both terms are ≤ 0 (ν_l ≤ 0, round 1). κ_l ≥ σ1 / (2 sqrt(2π)), q_(l+1) / q_(L+1) ≥ l / L, Σ_l sqrt(l / L) ≥ 2L / 3
give `|<r, Σ U>| ≥ c L η2 σ1 sqrt(R) / (3π)` and, by Cauchy–Schwarz, a stream displacement ≥ c L η2 σ1 / (3π). At
c = c0 L^-1/2 that is c0 √L η2 σ1 / (3π). The matching upper bound O(√L) is the triangle inequality with a
depth-free write norm, so the order is √L.
- Scope is Theorem A's class and the width limit at fixed L. Not the shipped ε > 0, not trained embedding or read.
- Rerun, n = 1500, c0 = 1, η = (.5, .7): `|<r, ΣU>|` = 1.17, 1.55, 1.93 at L = 8, 16, 32 against .25, .36, .50.
  makeup² = 3.2-3.3, 4.5-4.9, 6.4-6.6: the answer's 3.2, 4.6, 6.4. Its "bound .06, .13, .25" is the **squared**
  bound; the text does not say so.
- Five adversarial corners (y = −1; e = (5, .05); c = 3 fixed; both; e = (.05, .05) with y = .1): the bound holds
  in all 36 runs. Tightest relative margin about 5×.
- The local exponent is not 1/2 at these depths: makeup² grows like L^0.5 over L = 8..32 here.

**"13 of 14 regimes at T = 2, 5, 20": miscounted.** From `TABLES3_FULL.md` (slope of ln makeup on ln L over
L = 8..64, mean ± sd over 3 seeds; init null −0.01 ± 0.00), regimes more than 2 sd above zero:

| T | Count | Not growing by that test |
|---|---|---|
| 2 | 13 of 14 | η = 0.03 (−0.01 ± 0.00) |
| 5 | 12 of 14 | η = 0.03 (−0.02 ± 0.01); sign, two-layer teacher, B = 1 (+0.22 ± 0.12) |
| 20 | 13 of 14 | η = 3 (+0.33 ± 0.32) |

- At T = 20, η = 0.03 **does** grow: +0.07 ± 0.02, and extended to L = 128 the slope over 16..128 is +0.069 ± 0.023
  (makeup 0.95, 0.98, 1.06, 1.10, 1.14). The answer quotes that number and calls it "none ... undecided".
  So at T = 20 all 14 slopes are positive, and the one that fails the test is η = 3, through seed scatter.
- The quoted slope ranges (.12-.24, .22-.39, .17-.64) reproduce. Three regimes rerun to the digit.
- Three seeds, four depths, one width, a reimplementation. Not findings-grade, as the answer says.

**Against PR #383** (shipped `GraphModel` + `EngineOptimizer`, INDEPENDENT-end Adam coefficients, ε > 0, B = 1,
probe = train, frozen embedding and read, width 512, 10 seeds, head 13849a3; I read it, did not rerun it):
- makeup ratio against L0 = 4: ×1.29 / 1.81 at L = 16 / 64 after one step, ×1.27 / 1.88 at T = 5, ×1.42 / 2.32 at
  T = 20. Slope over 16..64: 0.24, 0.28, 0.35. The answer's reimplementation base regime gives 0.21, 0.26, 0.27
  over 8..64. **Consistent.**
- ρ_1 on the shipped path matches the recursion at width 1024 (40 seeds, no mean gap; RMS gap falls 0.49-0.55×
  from 256 to 1024). This supersedes the answer's "3 standard errors high at L = 16, unresolved" (n = 768,
  10 seeds). It also says the shipped ε does not visibly leave the sign regime at step one, which the exchange
  does not cover.
- **Not consistent:** the answer's own shipped-path partial run reports slope .60 ± .04 over L = 16..64 at T = 20.
  PR #383 has 0.35 for the makeup and 0.70 for makeup². The answer does not say which it fitted. Disregard it.
- ρ_1 at this end falls with depth (0.11, 0.10, 0.065 at L = 4, 16, 64) and D / ‖h_0‖² falls too; the growth is
  the factor 1 + (L − 1) ρ. So the measured exponent is 0.2-0.35, below Theorem A's asymptotic 1/2.

**Against the Codex review of #383** (comment 7065502732, at 7933b1c):
- Its item 2 ("the referee leaves the exact ReLU / sign exchange open") is now out of date for ε = 0: the answer
  closes it mod MT. For the shipped ε > 0 it stays open. #383's findings entry should say "open for ε > 0".
- Its item 4 (L* = (1 − ρ) / ρ is not a validity cutoff; makeup grows at the first doubling) applies to the
  answer's section 2.4 too. The prompt asked for "the depth L* past which the rule mis-transfers". There is no such
  depth: #383 has ×1.11 already at L = 8 from L0 = 4. The honest object is the answer's factor
  sqrt(J(L1) / J(L0)), which is continuous. The L*_1 table is an oracle for a T = 1 recursion quantity and should
  not be reported by the engine. The answer says the same.
- Its item 4 also corrects round 1 of this referee: `DepthFactor.bounds[0]` is not the independent end (the bounds
  are sorted). My round-1 report was wrong there.
- Its item 5 (overflow in `RunCoherence.at` under a negative drift) is a bug in the answer's drafted patch.

## 4. The finite-width replacement for P+ (Lemma W, Theorem H)

**Verdict: correct and trivial. It replaces P+ as a measurement, not as a premise the engine could state.**

- Lemma W: `f S − f_abl s_1 = <r, Σ_l U_l>` is an identity, and Q ≥ <r, ΣU>² / ‖r‖² is Cauchy–Schwarz. J ≥ L e_out²
  and e_out ≤ 1 follow. Checked.
- Theorem H: (M1) with section 2.2 gives c ≤ K s_1 / (k1 L); (M2) gives Q_T ≥ φ² s_1²; D_T ≤ L c² d_max². Algebra
  checked. Its first half is a width-limit statement (n ≥ n_0(L)), its second half finite n; the answer says so.
- Measurability: e_out needs f, S, the read vector, one ablated forward, and D. D needs every block's write. But
  Q = ‖h_(L+1) − h_1‖² needs no hooks at all, so whoever can measure e_out has J = Q / D already. The answer says this
  ("NOT cheaper to measure than J itself"). Agreed.
- Scalar read only. For a vector read the projection is onto the read rows; not written.
- It is sufficient, not necessary (target 0.1: e_out = .07-.10 while J is Θ(L), the answer's own run).
- Theorem H's constant is 5e-6 against a true 0.4. As a number it certifies nothing.
- Not run on the pooled B = 128 protocol. The nearby quantity that was run there does not track J (median 0.04).

Consequence: nothing here is a premise "implied by the dynamics". The engine is theory-only and reads no run, so
neither statement can become an engine `Stated` or a refusal condition. `TRAINED_DEPTH_COHERENCE` stays an
assumption. The answer reaches the same conclusion (3.6). The original target 1 (prove or refute P+ at fixed T and
under the SDE clock) is **not met**: withdrawn, not refuted.

## 5. Attention

**Verdict: the algebra is right, the labels are too strong, and none of section 4 is a theorem about a trained
network. Two stated claims are false.** (Refereed by a separate agent; I spot-checked its counterexamples.)

"No uniform floor" (4.2, ATTN2.md A2.1):
- The two-sided bound φ_- ≤ ρ_1 ≤ φ_+ and the rates k_-/(1 + b x) ≤ ρ_1 ≤ k_+/x were re-derived line by line:
  correct. Grid extended from 1188 to 8640 points (L = 2..300, c from 1e-3 to 30, e up to (10, 10)): 0 violations,
  tightest ratios 1.51 (lower) and 1.12 (upper).
- Hypotheses the main text omits: mean χ ≠ 0, e_V + e_O > 0, ρbar_0 > 0, equal per-position norms, one head,
  non-causal attention that is **uniform at both times**.
- The recursion itself (A.1) is not derived in ATTN2.md, only written down, under round 1's label PROVED*. Section
  1.1 of the same answer says that route fails (data-dependent norm scalars) and repairs it for the MLP only.
  As a network limit the attention recursion is **HEURISTIC + NUMERICAL**.
- "For a smoothed step" misdescribes it. The recursion uses exact-sign constants: it is lim_(ε→0) lim_n of a
  network whose ε sits on the hidden-gradient scale for every matrix. At any fixed ε the n-limit differs
  (`t4c.out`: .155 at ε = c/n against .237).
- The one network it matches numerically: exact sign, mean χ ≠ 0, **no Q/K at all** (fixed uniform mixing).
  Three new points, n = 1500, 3 seeds: .1727 vs .166 / .181 / .174; .1727 vs .171 / .178 / .186; .2125 vs
  .228 / .208 / .206.
- A2.2(b) (c_hat ≤ cL ≤ X(c_hat) uniformly in L): correct after one fix. ATTN2.md:289-290 takes the infimum over
  L ≥ 2 with x free, which fails at L = 2; it needs y = x²/L. The floor it gives is 4e-6 against a true .007.
  At c_hat = 10, cL runs 16 → 112 over L = 4..1024: over any real depth range the law sits near c ~ L^-1/2.

Sign balance (4.1):
- C1 (one-signed χ) and C2 (sbar = 0 ⇒ ρ_1 ≤ K / c0) are correct **as statements about the ODE**. The ODE is
  heuristic twice: the depth continuum, and S positions treated as a batch. The second is the entrywise sign of a
  sum of S outer products for W1, the B ≥ 2 case section 1.1 says the exchange does not cover.
- **"Uniform in c0 only if sbar ≠ 0 (PROVED, ODE)" is overstated.** For a unit with an attention sub-block,
  sbar = 0 does not give mean χ = 0, and C2 needs both. Counterexample (S = 3, exchangeable kernel, correlation
  .3): χ = (1, −.2992, −.2992) has sbar = 0 (my Monte Carlo: −.001) and mean χ = +.134. Proved only for MLP-only
  units, or with mean χ = 0.
- **"Sign-balanced" is not the condition; sbar = 0 is.** χ = (2, −1, −1) has mean 0 and sbar ≠ 0 (my Monte Carlo,
  iid positions: −.156). sbar = 0 holds when a kernel-preserving permutation maps χ to −χ (balanced ±1 labels,
  exchangeable tokens: positive probability, not measure zero), plus accidental zeros like the one above.
- Generic real χ has |sbar| of order one (iid Gaussian χ at S = 8, 64, 512: medians .31, .29, .37). The floor
  scales like sbar², so it fades continuously near balance. The if-and-only-if framing hides that.
- The order of limits is "L first, then c0", and the answer's own network runs show it: at L = 16 the network
  saturates at .041 for χ = (1, −1) where the ODE gives .00035.
- **False:** ATTN2.md C.6, "E g(d)² is nonzero for rank ≥ 2, so the degenerate case looks specific to scalar
  reads". With d in span{(1, −1, 0, 0), (0, 0, 1, −1)} and an exchangeable kernel, g(d) = 0 identically (swap
  1↔2 and 3↔4). The main text labels this heuristic; it should be withdrawn.
- **Overstated:** ATTN2.md:184, a floor on every bounded-makeup trajectory "always". Lines 177-178 of the same
  file call the sbar = 0 MLP case heuristic.

Q/K (4.3):
- **The correction is right.** `tests/golden/derivation/transformer.txt`, "transformer / adam / default"
  (master 3e44c25 lines 504-510, v43 lines 513-519): `W_q0` and `W_k0` have init n^-1/2, lr n^-1, **eps n^-3/2**;
  `W_v0`, `W_o0` have eps n^-1. Round 1's "the engine's eps freezes Q/K at step 1" was false.
- "Moving regime" follows from the engine's own exponents: the Q/K entry gradient is n^-1/2 below V/O, so
  |g| / ε is width-free and the step is Θ(lr) per entry. The logits then move by Θ(1) in a direction that does not
  self-average.
- **What the answer does not draw from it:** this removes the shipped model from 4.2. With probe = train the
  second forward pass uses the moved Q/K, so attention is not uniform at time 1 and ρ_1 need not even be
  deterministic in the limit. "Effect on ρ_1: none resolved" rests on L = 2, one configuration. It cannot support
  "no effect" on a depth law.

For the engine: nothing. sbar, mean χ and the token kernel's symmetry are properties of the data, not of the
graph. Refusal conditions built on them would be data-dependent special cases. 4.5's own verdict ("nothing here is
established for the release models") is correct; "HEURISTIC" is generous.

## 6. Lean statement review

**Verdict: it builds, it is not vacuous, it is weak, and it is not fit to merge as a claim.**

Build (this VM, Lean 4.34.1, shared cache):
```
LEAN_NUM_THREADS=3 python tools/lean_cache.py build TensorEngine.Axioms.TrainedDeep
Build completed successfully (3490 jobs).
'TensorEngine.prenorm_half_unstable_coherent_own_identity_holds' depends on axioms: [propext, Classical.choice, Quot.sound]
'TensorEngine.Rules.TrainedDeep.scaled_own_ge' depends on axioms: [propext, Classical.choice, Quot.sound]
'TensorEngine.Rules.TrainedDeep.poolReg_of_bound' depends on axioms: [propext, Classical.choice, Quot.sound]
'TensorEngine.Rules.TrainedDeep.stream_proj_ge' depends on axioms: [propext, Classical.choice, Quot.sound]
'TensorEngine.Rules.TrainedDeep.zl_unstable' depends on axioms: [propext, Classical.choice, Quot.sound]
```
- The cache served the modules (the answer's VM uploaded them), and no cache kernel-rechecks. So I also elaborated the
  new file from source: `lake env lean TensorEngine/Proofs/TrainedDeep/HalfUnstable.lean`, exit 0, 8.6 s, no output.
- `grep -c sorry HalfUnstable.lean` = 0. The build's warnings are all unused variables in `Proofs/TrainedDeep.lean`
  lines 20-70, which exist on master.
- Not run: `--no-cache`, the full `lake build`, `tools/lean_imports.py --write`, pytest. The answer did not run the
  last two on a full build either.

Statement review (`docs/cloud_tasks.md:44-56`), the three conjuncts of `prenorm_half_unstable_coherent_own`:

| Conjunct | Bounds what | Hypotheses that can fail | Witness | Prose overstates? |
|---|---|---|---|---|
| (1) `stream_change_ge` | the model `PNNet`'s stream change, pooled on an event, one size | HDEPTH's inequality; `F ≤ X_own` is free (F is a variable) | none needed: an unconditional inequality | no |
| (2) `half_unstable` | the same, along sizes | `hdepth`; `hP` (k² κ D_prop ≤ P); `hgrow` (k² X_own unbounded) | only through (3) | "necessary condition" is fair. `hgrow` is one parallelogram step from the conclusion |
| (3) `zero_last_half_unstable` | the same, on the class W0_B = 0, G_B = 0, ΔW_B = −η σ τ_lᵀ | the rank-one step is data, not derived; the amplitude band must hold at **every** ω in E for **every** block | `zlNet`: width 1, every entry constant in ω | docstring is honest about it |

- **Is the only witness degenerate?** Yes. `zlNet` has d0 = n = m = d3 = 1 and constant entries: one point in law,
  and at width 1 any two same-sign vectors are parallel, so it witnesses nothing about coherence.
- **Vacuous or weak?** Weak. (1) is an inequality with no premise to satisfy. (3) quantifies over every `PNNet`
  and its class plainly has Gaussian members in mind (random W_a, τ_l the block's active set), so its hypotheses
  are not contradictory. But no such member is built, and "band at every ω in E, every l < L" with
  E[1_E ms σ] ≥ s0 needs an event whose probability survives a union over L blocks: a width condition of the
  kind `PNHop` carries (L (9e^-8)^(n+m) → 0). That is the part a real witness has to prove.
- **Against the bar:** it fails "not a one-point space, not a constant history". The bar's rule then applies: the
  answer's own referee (REFEREE2.md M10) says a Gaussian width-n witness is reachable, so it should be proved, or
  the statement should not be a registered claim.
- What carries the content is small: `pool_parallel` (parallel vectors with amplitudes in a band have
  X ≥ (κmin/κmax)² (L − 1) D) and `own_of_zero_last` (W0 = 0 kills the prop channel). `half_unstable` itself is the
  Gram identity plus `ms(x − y) ≤ 2 ms x + 2 ms y` twice.
- HDEPTH with κ > 0 is never exercised: the only instance has prop = 0.
- `hP` is assumed, not derived. Under a pre-norm it should follow from the operator-norm event and k² L = O(1)
  (each prop change reads a normed vector). The claim takes only the lower bound k0² ≤ k² L.

**Does it verify anything `depth_coherence` computes?** No. `rules.depth_coherence` (`rules.py:273`, master) returns
a reading per channel. The claim has `terms=()`, no `bounds`, and `used_by` says "formal statement only". It is
consistent with the readings and checks none of them. What it is about is the asserted independent end
(`Coherence.INDEPENDENT` with a depth-free own change), which `prenorm_trained_half` does not cover either: that
theorem's rule (`valsHalf`) has own changes at depth^-1/2, where k² X_own is bounded and this claim is silent. So
"a necessary condition for `prenorm_trained_half`'s stream bound" is true and beside the point; the useful reading
is "the INDEPENDENT reading of an own channel is unsafe when the own changes are parallel and depth-free".

**What bridging to `Flow.lean` and PR #372 needs, exactly:**
1. **Rebase on #372.** It conflicts in `tensor_engine/claims/trained_deep.py` (`LEAN_IMPORTS` Witness6 → Witness7,
   `EXTRA_THEOREMS`, `CLAIMS`), both generated files and the `Rules.Delta` budget (#372: 33018 of 34000; this
   adds about 60 lines; on master it sits at 32993 of 33000).
2. **Restate against #372's HDEPTH.** #372 replaces the body of `PNHalf0.hdepth` by `PNHDepth`
   (`ThmHalf.lean:56`, pr372): k² Q_prop ≤ κ k² D_prop + R(N), R = O(1). "The literal body of `PNHalf0.hdepth`" in
   this file is then no longer literal. With `PNHDepth` the two hypotheses `hdepth` and `hP` become one object, and
   with `PNHDepthAdd` (κ = 0) `hP` disappears.
3. **`hdepth_of_flow` does not apply to the regime this claim is about.** It needs the α = 1/2 gains
   (`hLU : L (sA + tA + sB + tB) = O(1)`, `Flow.lean:419`, pr372): own forcings O(1/L) in mean square. There
   k² X_own = O(1) and `hgrow` is false. In the regime where `hgrow` can hold (depth-free step) the forcing is
   L times larger and the sewing estimate gives nothing. So a bridge needs a new HDEPTH derivation for depth-free
   forcings under a pre-norm, or HDEPTH stays a hypothesis. The answer's numpy check (prop Q/D ≈ 1.2 at L = 8..64)
   says the statement is plausible; nobody has proved it.
4. **Discharge `hgrow` at a Gaussian init.** Two routes:
   - cheap: a Gaussian member of the zero-last class (iid Gaussian W_a from #372's `InitLaw`, σ and τ_l as data,
     an event bounding mean relu from below with the L-fold union bound). Coherence is exact there.
   - full: Theorem A in Lean. Needs the ideal program as a `Programs.GenX` program, `limLaw` = the recursion
     (five 1 × 1 regressions), Lemma C, and the recursion inequality ρ_1 ≥ c1. EXCHANGE.md section 10 lists the
     pieces; none is started.
5. **Derive the step.** ΔW_B = −η σ τᵀ is free data of `PNNet`. Tying it to a sign step needs the backward pass
   on the model. Nothing in master or #372 has it (`InitStep.lean` there is init moments, not a gradient).
6. **Give the claim an engine computation.** A `terms` / `bounds` entry the engine computes: the residual
   multiplier's depth exponent at `Coherence.INDEPENDENT` (−1/2) with the hidden lr's (0), stated as "these
   exponents with a coherent own channel give an unbounded stream". Without it the claim is research, like
   `netsor_measurable_master_rate`, and should say so in the same words.

## 7. The drafted patch (`engine_rule/item5_drafts.patch`)

**Verdict: applies, tests the right thing for item 4, but it is neither complete nor current. Do not apply it.**

`git apply --check` on v43 (1d72aaf): applies. Paper citations checked against `docs/papers/` on v43: `tp6.md:101`
(the (α, γ) rule and the Adam footnote), `:102` ("scaling only the blocks" = (1/2, 0)), `:105` (α + γ < 1 unstable),
`:111` (no ε rule), `:147` (Claim 7.2), `complete_d_p.md:67, 122` (hidden lr m_L^(α−1)). All correct.

| Item | Draft | Verdict |
|---|---|---|
| 2 (say what ρ = 0 contradicts) | prose added to `ASSERTED_DEPTH_COHERENCE` and `RUN_DEPTH_COHERENCE` | **Not what was asked.** The text is unconditional prose about a condition ("where every hidden lr keeps its depth exponent"). Item 2 asked for a statement emitted from the law's own exponents, a test that "prenorm adam" at `RunCoherence(0, 0)` carries it, and negative controls ("prenorm sgd", `deep_alpha_half`). None is drafted |
| 2, wording | "its exchange with exact sign and ReLU is open" (twice) | **Stale against the answer's own section 1.1**, which closes it mod MT. Also two sentences added to a `Stated` that the "short docs" rule wants to stay one |
| 3 (`tests/references.py`) | dict `INDEPENDENT_END_UNDER_ADAM` + a `KNOWN_DISAGREEMENTS` entry | **Dead data.** No test reads the dict (the draft says so). CLAUDE.md wants references compared with the derivation. It needs a test that derives the INDEPENDENT end and checks residual −1/2 and hidden lr 0 against the record. The `stable_during_training: False` entry is a paper claim with no engine counterpart to compare |
| 3 (`test_desiderata` docstring) | one clause | correct |
| 4 (`RunCoherence` admits g < 0) | guard removed, two tests | **Superseded by PR #383**, and it has the bug Codex found there: `RunCoherence(0, -2048).at(8, 4)` overflows before the multiply. #383 works in logs and evaluates the target ρ once. The draft's asymptotic-exponent text also lacks "ρ_0 > 0" |
| 5 (`RUN_DEPTH_COHERENCE` names the base constants) | one clause | superseded by PR #383 (same clause) |
| 6 (`DEPTH_COHERENCE`: real training is not a sign-flip symmetric history) | **absent** | the answer says "items 2-6 are drafted"; ENGINE_RULE.md:283 says item 6 is not |

- The draft and PR #383 edit the same lines of `depth_law.py` and `tests/test_depth_law.py`; they conflict.
- "26 passed, 24 deselected" is the answer's line; I did not rerun it (the hunks it tests are superseded).
- Goldens: the two `Stated` phrases occur only in `depth_law.py` and `assumptions.py` (grep on v43). Derivation
  goldens were not regenerated or diffed by anyone.
- Minimal: no. Item 2 adds about 110 words to two `Stated` texts where round 1 asked for one clause each.

## Engine work items

1. **Merge PR #383 first** (after its Codex re-review). It carries round 1's items 1, 4, 5 on the shipped path.
   Change its findings entry: the sign step's exchange is closed mod the Master Theorem at ε = 0, B = 1; open at
   the shipped ε.
2. **Item 2, done properly** (`depth_law.py`, after #383). Emit one `Stated` from `depth_factors` when the asserted
   ρ_0 is 0 and every hidden `lr` has e_ind = e_coh (read from the law's exponents, never from names): "TP VI's
   (1/2, 0), unstable by its Claim 7.2 (`tp6.md:102, 147`); false after one step on the shipped path
   (`tests/test_depth_write_gram.py`)".
   - Test: `tests/test_depth_law.py`, "prenorm adam" with `RunCoherence(0, 0)` carries it.
   - Negative controls: "prenorm sgd" and `deep_alpha_half` do not; `RunCoherence(1/10, 0)` does not.
   - Do not paste the draft's prose into `ASSERTED_DEPTH_COHERENCE`.
3. **Item 3 with a reader.** Keep the draft's `tests/references.py` record of the independent end as (1/2, 0), add
   the test that derives `Coherence.INDEPENDENT` under Adam and compares residual −1/2, hidden lr 0. Drop the
   `stable_during_training` key or tie it to #383's test. Take the `test_desiderata` docstring clause as drafted.
4. **Item 6 is still owed** (`assumptions.py:906-921`, `DEPTH_COHERENCE`): one clause, real training is not a
   sign-flip symmetric history (`Sym.lean:14-17`). Check it against PR #372, which rewrites that text.
5. **Nothing from sections 3-5 of the answer enters the engine.** No `Stated`, no refusal condition, no L*
   output, no ρ from constants.
6. **Keep as test oracles only:** the T = 1 MLP recursion (#383 already ships it as `tests/relu_sign_recursion.py`).
   The attention recursion is an oracle for a Q/K-free network only; not worth shipping.
7. **Open, worth a prompt:** the exchange at the shipped ε > 0 (entrywise g / (\|g\| + ε) of a rank-one gradient
   with ε on the gradient's scale). #383's width-1024 agreement says the answer should be yes.

## Lean items (before merge)

Must change before any merge:
1. Rebase on PR #372 (or on a train that holds it); regenerate `Generated/` and `Axioms/`; re-measure the
   `Rules.Delta` budget; run `python tools/lean_imports.py --write` and the claims tests on a full build.
2. Restate `stream_change_ge` and `half_unstable` against `PNHDepth` / `PNHDepthAdd`. Drop "the literal body of
   `PNHalf0.hdepth`". Derive the bound on k² D_prop or use the additive form; do not assume `hP`.
3. Replace `zlNet` by a Gaussian width-n member of the zero-last class, or remove conjunct (3) from the claim.
4. Either give the claim an engine computation in `terms` / `bounds` (section 6, item 6) or say in the claim text
   that no rule reads it, in the words the research claims use.
5. Change the headline wording: "a necessary condition for `prenorm_trained_half`'s stream bound" → what it is
   about, the independent reading of a depth-free own channel.
6. Remove `stream_proj_ge` from `EXTRA_THEOREMS` unless something uses it. It is not Lemma W and nothing reads it.
7. Hygiene on the branch: `results/.../attention/__pycache__/mlp.cpython-313.pyc` is committed.

Should follow, in order of value:
- HDEPTH for depth-free forcings under a pre-norm (section 6, item 3). Without it conjunct (2) has no Gaussian
  instance with prop ≠ 0.
- Theorem A in Lean (section 6, item 4, full route). Large. Only after the two above.

Round 1's bridge items 1 and 3 (a `depth_law` claim; HDEPTH as Q ≤ κ D on the prop channel) are still not done.

## Rejected claims

- "The period-2 cycle and the two-root seed are solver artefacts / probe noise" as the whole explanation: the steep
  stretch and the unstable single root are properties of the n = 256 trained map.
- "0 of 7 at n ≥ 1024" as a width trend: grids too coarse, one to three seeds.
- "d ln M / d ln c ≥ 1.59", "\|F′\| ≤ 0.21" as statements beyond L ≤ 64.
- "13 of 14 regimes at T = 2, 5, 20, none at η = 0.03": the count is 13 / 12 / 13 and η = 0.03 grows at T = 20.
- The shipped-path slope ".60 ± .04" (2.3): unlabelled and at odds with PR #383.
- L* as "the depth past which the ρ = 0 rule mis-transfers": no such depth exists; mis-transfer starts at once.
- "Uniform in c0 only if sbar ≠ 0 (PROVED, ODE)" for units with attention.
- "Sign-balanced" as the name of the condition.
- "The degenerate case looks specific to scalar reads" (C.6): false.
- "A floor on every bounded-makeup trajectory always" (ATTN2.md:184).
- "PROVED (recursion)" read as a statement about attention with trainable Q/K, under the exact sign or the
  shipped ε. "For a smoothed step" as the description of that recursion.
- "Effect on ρ_1: none resolved" as evidence that the Q/K correction is harmless.
- "Items 2-6 are drafted": item 6 is not; items 4 and 5 are superseded; item 2 is not the item.
- The patch's sentence "its exchange with exact sign and ReLU is open".
- `prenorm_half_unstable_coherent_own` as a claim that meets the statement quality bar.
- Lemma W / Theorem H as an answer to target 1. They are a measurement identity; P+ is neither proved nor refuted,
  and nothing was done under the SDE clock.
- Not checked, so neither accepted nor rejected: A2.2(f) uniqueness for attention; the large-makeup limit
  N / (I + N); section 3.3-3.5's numerics; the T = 2 jump instance (`s2.out`); the recursion inequality ρ_1 ≥ c1
  (taken from round 1).

## Report

- **Overall: accept the T = 1 core, now for networks.** The limit exchange is correct, and with it Theorem A and
  the √L growth at the ρ = 0 end hold for the exact-sign, exact-ReLU network at T = 1, B = 1, width first, modulo a
  Master Theorem the repo has proved in Lean. That is the one real advance of the round, and it is sound.
- **Reject everything that reaches past step one as more than numerics**, and reject section 4 as statements
  about trained attention. The horizon premise (target 1) is unanswered; the answer says so.
- **Engine:** no coefficient moves and no premise is refuted. The status of the asserted ρ = 0 end under Adam is
  settled by PR #383 on the shipped path, not by this answer. The drafted patch should not be applied; work items
  2, 3 and 6 remain.
- **Lean: not fit to merge.** It builds with standard axioms and no `sorry`, and it is not vacuous. But its only
  witness is one point in law, its HDEPTH hypothesis is never exercised and will be stale after PR #372, it
  verifies nothing `depth_coherence` computes, and the bridge to `Flow.lean` cannot use `hdepth_of_flow` in the
  regime the claim is about.
- **Most valuable next step:** the exchange at the shipped ε > 0. It is the gap between the theorem this round
  proves and the path PR #383 measures.
