# PR #372 final statement review (origin/cl-initholder-verify 8127e30b8, base origin/cl-hdepth-gauss)

Scope: statements and definitions only; proofs assumed to compile. Read with `git show`/`git diff` only.

## Verdict: HOLDS WITH FIXES

The headline Lean statement `prenorm_trained_half_gauss_natural` (HorthGauss.lean:319) is sound as stated, satisfiable, and
nondegenerate. Its premises do not conflict, and they are the engine's setting. HORTH is derived correctly (the flip
argument reads nothing sign-sensitive in block l's last matrix), and the generated identity matches the theorem binder for
binder. `conditional_on=()` is honest by the convention `prenorm_adam_trained_alpha_one` uses. There are two fixes. The claim
prose promises a stronger HDEPTH conclusion (kappa = 0) than the Lean statement exports. The shared hypothesis prose gives a
wrong learning-rate scale.

## Attacks

**(1) PNJointInitLaw vs PNIsGauss / PNBase0 / the engine's init.** No conflict.
- `initZ` is readout ⊕ embedding ⊕ blocks (only l < L(N)), and PNIsGauss constrains exactly those (W0 = sd·Z, blocks only
  for l < L(N)).
- PNBase0's only law-type constraints sit on the readout: `hWo2`, `horthO`, `hsdO = sd²`, `hindO` (rows of W_out independent
  of f(L)), Hyp.lean:102-105. All of them follow from Zo ~ N(0,1) iid with Zo independent of (X0, Ze, blocks), because f(L)
  is a function of those. sd = 0 (zero readout init) is allowed.
- `hX` (pointwise-bounded input) is compatible with any input law.
- Witness7 proves all the premises at once for the same net and the same Z's (`drawNet_base0`, `drawNet_isGauss`,
  `drawNet_measM`, `measurable_initZ_w`, `drawNet_jointLaw`).
- The scales match the engine's α = ½ Adam rules: `Upper q e` means q ≤ C N^(2 val e), so sd² ≤ C/fan_in, k² ≤ C/L, and
  η_max ≤ C L^-1/2 n^-1 for the blocks, 1/n for the readout, 1 for the embedding. The witness's lr is c N^-3/2 at L, n = Θ(N).
  The init is `normal_` (codegen.py:82), so a Gaussian law is the shipped one.
- These are upper bounds on scales, so they cover the μP gauge (readout variance 1/n or 1/n², or 0). Unit scaling is not
  covered (sd² = 1 breaks `sA`), as the claim says.

**(2) horth_of_flipLaw.**
- The flip negates only the coordinates `inBSlice t` (block t's second matrix).
- `coordX t` reads only blocks < t (`flow_reads` with `past`; all A coordinates are unchanged anyway).
- `coordB t` is linear in B_t, so it is negated.
- `coordEvent` reads B_t only through `opGood`, a sum of squares (`coordEvent_flip` via `neg_sq`). Every other matrix's test
  is untouched, and X0 is fixed.
- HORTH is a base-point quantity, so the history, which may depend on B_t, never enters.
- gaussPi ⊗ law(X0) is invariant under the flip (`gaussianReal_map_neg`).
- Non-integrable G would make the identity trivial, but G is bounded on E (bounded input, op-bounded matrices), so it is not
  a loophole.

**(3) Vacuity.**
- E is not free: it is `PNEvent`, and the conclusion itself bounds P(Eᶜ) by the union bound (9e^-8 ≈ 3.0e-3 per tail).
- The ChangeR / UB constants are uniform in N on N ≥ 1. They depend on eps, t, b1, b2, Cx and the scale constants.
- No premise implies False (shown by the witness).
- The witness is nondegenerate: Ω_N is a Gaussian product space, and the history depends on ω through gDraw = Σ_l Zb_l[0][0].
  Every ΔW is nonzero when gDraw ≠ 0 (almost surely), and for c ≠ 0 there is ¬BSym for every l < L, every N > 0 and every E.
  The lr sits exactly at the engine's scales.
- Caveat (not a defect): the history is a frozen scalar at every entry (rank-one, not a loss gradient), so it is labelled
  DRAW_DEPENDENT rather than GRADIENT.
- Caveat: on rays with r_width = 0 the union bound grows like L, so P(E) → 0 at fixed width as depth grows. The truncated
  bounds then lose content. This is irrelevant at practical widths: (3e-3)^(n+m) is below 10^-300 at n = m = 64.

**(4) Generated statement and conditional_on.** `prenorm_adam_trained_alpha_half_gauss_identity` (Generated/TrainedDeep.lean:229)
is the theorem's statement verbatim, plus `EvaluatesTo 1 opsHalf valsHalf` (`identity_holds` adds `evaluates_half`). The
remaining premises:

| premise | verdict |
|---|---|
| hr (rates ≥ 0) | the ray; modelling |
| PNBase0.pos, SizeTheta (d0, d3 Θ(1); n, m Θ(width); L Θ(depth)) | modelling |
| blkA/blkB (all blocks share kf, sd) | the engine's one rule per role |
| kE..sO, kres | the engine's init and multiplier scales (upper bounds, μP gauge) |
| heps (eps > 0 constant) | the graph's RMSNorm; the constant is e^O(1/eps) |
| hX: ms(X0) ≤ Cx for every ω | data premise (one-hot / normalised inputs yes, Gaussian inputs no); named in DEPTH_COHERENCE's text, not a separate Stated. Honest; should-fix S3 |
| PNAdam: per-entry Adam of arbitrary gradient sequences, one fixed t, deterministic lr ≤ engine scales | honest. t is fixed along the ray and the constants grow with t (G entries ≤ t·η_max·B). Prose S2 |
| hWo2, horthO, hsdO, hindO, hfm | true at init. Redundant given PNIsGauss + PNJointInitLaw: derivable. Should-fix S1 |
| PNIsGauss, PNJointInitLaw | the engine's init (independent normal_ draws, independent of the input) |
| PNMeas, Measurable initZ | technical |

None is an unrecorded assumption that fails in the engine's setting, so `conditional_on=()` is honest. The scope limits
(E-truncation, the model's channel decomposition rather than executed activations, the stream's prop entries met trivially)
are stated in the prose, as for alpha_one.

**(5)** See the paragraph at the end.

## Must-fix

M1. **The claim prose overstates the HDEPTH conclusion.** At tensor_engine/claims/trained_deep.py:558 the prose says
"(2) HDEPTH itself in additive form (`PNHDepth`, kappa = 0): k^2 E[1_E ms(sum db_P)] <= R(N)". The Lean conclusion
(HorthGauss.lean:326, the generated identity, and `hdepth_of_flow`'s type at Flow.lean:420) is
`PNHDepth M Lb E = ∃ κ ≥ 0, ∃ R ≥ 0, UB R 0 ∧ …≤ κ·(k² Σ_l E ms db_l,P) + R`, which is weaker. The proof already produces
κ = 0, so the stronger statement is within reach. Export it:
```lean
-- conclusion (2) of prenorm_trained_half_gauss_natural and of the generated identity:
∃ R : ℝ → ℝ, (∀ N, 0 ≤ R N) ∧ UB R 0 ∧ ∀ N : ℝ, 1 ≤ N → ∀ j ≤ Lb N,
  M.kres N ^ 2 * ∫ ω, (PNEvent Lb Ze Za Zb Zo N).indicator
    (fun ω => ms (n N) (fun i => ∑ l ∈ range j, M.db N ω l 2 i)) ω ≤ R N
```
(for example as `PNHDepthAdd`, with `PNHDepthAdd.toHDepth` for the existing callers). The alternative is to drop "kappa = 0"
from the prose. The κ = 0 form is what certifies the incoherent stream-prop reading directly, without combining with q 6.

M2. **Wrong learning-rate scale in the claim statement text.** The shared `_HYPS`, used in the new claim, is at
tensor_engine/claims/trained_deep.py:115. It reads "eta_max^2 of the engine's scales: … blocks … depth^-1 width^-1
(alpha = 1/2)". Lean has `Upper (ηm²) muHalf` with muHalf = depth^-1/2 width^-1, so η_max² ≤ C L^-1 n^-2. The prose is wrong
in both of its unit conventions. The same sentence (line 110) also mixes units: it writes "W_a / W_b width^-1/2" in rms
units next to "branch multiplier^2 of scale depth^-1" in squared units. Corrected: "eta_max of the engine's scales
(eta_max^2 ≤ C N^(2e)): embedding 1, blocks width^-1 (alpha = 1) or depth^-1/2 width^-1 (alpha = 1/2), readout width^-1;
init sd: W_e 1, W_a / W_b width^-1/2, W_out width^-1; branch multiplier depth^-1 (alpha = 1) or depth^-1/2 (alpha = 1/2)".
Pre-existing, but it is now in the new claim's text.

## Should-fix

S1. Drop `hWo2`, `horthO`, `hsdO`, `hindO` and `hfm` from the natural theorem's premises (derive them from PNIsGauss +
PNJointInitLaw + PNMeas; `hindO` because f(L) is a measurable function of (X0, Ze, blocks)). The claim's "only PNBase0
premises remain" then means sizes, scales, the bounded input and Adam.

S2. In the claim prose, write "any fixed number t ≥ 1 of steps (t does not grow along the ray; the constants grow with t)" in
place of "any number t ≥ 1 of steps". Say the same of eps: the constants are e^O(1/eps), so at eps = 1e-6 nothing
quantitative remains.

S3. In DEPTH_COHERENCE.special_cases' text (assumptions.py:853), or as a short Stated, record the three data/regime premises
the Gaussian special case still needs: the input bounded for every draw, a fixed step count, and P(E) → 1 only when
L·(9e^-8)^(n+m) → 0.

S4. Constant honesty at the engine level. The R in HDEPTH and every ChangeR constant inherit
E(1+K)^12 ≤ (1+300C)^12 ≈ e^(5.6e5) at the witness. The coherent bound without HDEPTH is exp(c·L), so for every depth below
about 5.6e5/c the proven bound is numerically weaker than the trivial one. The prose already says "the constant has no
quantitative content". DEPTH_COHERENCE's citation should carry the same words ("exponents only").

S5. Nit at Generated/TrainedDeep.lean:43 (alpha_half's "Not covered: HDEPTH and HORTH outside jointly iid Gaussian init
(there …)"): "there" refers to the Gaussian case. Reword it to "at jointly iid Gaussian init `…_gauss` derives both".

## Proven, under which assumptions

Take the gain-free pre-norm ReLU MLP stack: embedding W_e, L untied blocks x ← x + k·B_l relu(A_l rmsnorm_eps(x)), final
rmsnorm, readout W_out, with eps > 0 fixed. Grow it along a ray N → ∞ with n, m = Θ(N^r_w), L = Θ(N^r_d), d0, d3 = Θ(1).
Assume:
- all 2L + 2 init matrices are sd·Z, with the Z's jointly iid N(0,1) and independent of the input;
- the input is bounded for every draw;
- sd² and kf² are at most the engine's μP-gauge scales, and the residual multiplier satisfies k² ≤ C/L;
- every layer takes a fixed number t of Adam steps (shared b1, b2, ε ≥ 0) on arbitrary gradient sequences that may depend
  on the draw in any way, with per-group learning rates at most the engine's α = ½ scales (embedding 1, blocks L^-1/2 n^-1,
  readout n^-1).

Then, on the operator-norm event E of all 2L + 2 matrices:
- every tensor and channel change of the Lean model's first-order channel decomposition at the hybrid base point (not the
  executed activations) has truncated expected mean square E[1_E ms] ≤ C·N^(2e). Here e is the engine's α = ½ evaluation
  `valsHalf`: the blocks' own changes are depth^-1/2, and the propagated and stream changes are depth^0. These are upper
  bounds only, with C independent of N and of no quantitative size;
- HDEPTH holds: the blocks' prop changes add incoherently over depth up to a constant. That is the engine's
  DEPTH_COHERENCE reading for untied prop at α = ½, for this graph.

HORTH holds exactly at init. P(Eᶜ) ≤ (9e^-8)^(d0+n) + 2L(9e^-8)^(n+m) + (9e^-8)^(n+d3).

Not covered:
- the unconditional E[ms], lower bounds, and second-order terms;
- the stream's prop entries in q 2/3/7/8, which are met trivially;
- t, or 1/eps, growing along the ray;
- unit-scaling gauges, tied blocks, and non-Gaussian or correlated init;
- Muon, attention, norm gains, and α ∈ (½, 1).
