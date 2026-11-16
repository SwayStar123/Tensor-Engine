P80 (sign-descent r⁰ atoms) referee report. Inputs: `pro_prompts/P80_sign_descent_r0_atoms.md` and `pro_answers/p80.txt` at
origin/pro-answers. Context: `pro_answers/p77.txt` §8.3 and `pro_answers/verify/p77.md` E1. Engine:
`LimitModel._sign_check` (origin/cl-kappa-exact-a `tensor_engine/tp/program.py:937`), `docs/research/cross_arch_conversion.md:86-92`.
Scripts: `referee/p80/atoms_mc.py` on `cl-referee-p80`.

The answer's readout results are correct, and they are its core: the exact-zero criteria (§3), Theorem 6.1, the arcsine
formula and the damped-Adam theorems (§9-11). Every finite-width Monte Carlo check passes at m up to 4096. The checks
cover five readout settings: the known example, K = 3 / B = 3, a rank-2 atom environment, ReLU per-column atoms and a
no-atom control. They also cover a hidden matrix group and the Adam and partial-damping regimes.

The answer's conclusions about hidden groups are off-target. §5 and §10.3 compare a Gaussian readout with an exactly
zero readout, where hidden groups have no gradient at all. That comparison is not the engine's. The engine's leading
model for a hidden group is the r⁰ Gaussian-readout backward with sign(0) = 0. Under that comparison the prompt's rule
held exactly in the hidden-group check: E a unchanged, E b_true = E b_lead + E[WᵀH₀W]. Its first-order finite-width
gain term was predicted and measured.

The decidable condition (§12) is sound but incomplete for the engine. It misses three cases:
- data-dependent kink zeros: K = 2, B = 3 with ReLU has no balanced batch, yet ΔB = 0.0067 is predicted and 0.0069
  measured;
- exact linear relations between non-identical rows;
- the difference between exact ties and ties that hold only in the limit.

No pure arithmetic or proof step is wrong. The single WRONG verdict is §1's conclusion that the correction "is false
for arbitrary hidden groups", drawn from the off-target counterexamples.

| Claim | Label | Verdict | Evidence |
|---|---|---|---|
| §2 L2.1: finite-width atoms are not leading atoms; u = 0 ⇔ g = 0 for sign and damped Adam | proved | **CORRECT** | Both maps vanish only at 0. |
| §3.1 T3.1: Gaussian readout, Pr(g_kj = 0) = Pr(feature column ≡ 0) | proved | **CORRECT** | ∂g_kj/∂R_kj = N⁻¹Σp(1−p)X² > 0. R_kj is conditionally Gaussian and independent of X (untied). This is the mechanism: at Gaussian init, sign never reads 0 on a nonzero column. |
| §3.2 L3.2: analytic zero-set dichotomy | proved | **CORRECT** | Standard (Mityagin). Only absolute continuity is needed. |
| §3.3 T3.3: leading readout atom ⇔ C_d r_k = 0 (analytic, connected Gaussian support) | proved | **CORRECT** | rᵀCr = E(rᵀV)² and PSD. Per-column atom detection reproduces ΔB in 5 settings (below). |
| §3.4 C3.4, (3.9), (3.10): repeated rows ⇔ n_{s,k} = n_s/K in every class; atom probabilities | proved | **CORRECT**, hypothesis not derived | Needs E[ΨΨᵀ] ≻ 0 over distinct classes and analytic features. Neither is derived from the architecture (GAP-1). K = 3, B = 3: per-k atoms (n_k = 1) drive ΔB = 0.0172; measured 0.0173 ± 0.0003. |
| §3.4 counterexamples 3.5 (one balanced pair is not enough) and 3.6 (rows (X, −X)) | proved | **CORRECT** | Re-derived. 3.6 cannot occur with iid token embeddings, but its pattern does occur through r⁰ linear relations (uniform attention, GAP-2). |
| §3.5 T3.7, L3.8, C3.9: hidden atom ⇔ C_e r_k = 0 for **every** k; surrogate bound 3K²λ⁴/(4N²m⁴s²)E‖X‖²‖J‖² | proved | **CORRECT** | Re-derived (‖H‖ ≤ ½, E‖Y‖⁴ ≤ 3(tr Σ)²). Hidden MC: atoms only at full balance (Pr 0.18). B_lead 0.0349 ± 0.0001 vs 0.0350. |
| §3.6 P3.10: structural zeros (R = 0, unused embeddings, masks, single-key attention, zero branch, dead ReLU) | proved | **CORRECT**, engine GAP | A zero that holds exactly at every width gives the same update in the finite model and the limit, so it needs no refusal. §13 does not say so (GAP-3). |
| §4 L4.1: first nonzero coefficient sets the sign; e^{−m²} example | proved | **CORRECT** | |
| §4 T4.2, C4.3: B_G − B_0 = 2E[T₀ᵀH₀W] + E[WᵀH₀W] + E[r₀ᵀD] | proved | **CORRECT** | Algebra. |
| §5 T5.1: one hidden group, A_G = ηλ_R(2q−1)²/√π, B_G = η²λ_R²/π vs A_0 = B_0 = 0 | proved | **CORRECT**, off-target | Re-derived. B_0 here is the exactly-zero readout, where hidden gradients vanish identically. The engine's leading model is the r⁰ Gaussian backward with sign(0) = 0. |
| §5 T5.2: joint hidden + readout step, B_G − B_0 < −207/(100π) | proved | **CORRECT**, off-target | S = −19.669, Q = 132.83, increment −1.348 < −0.659, re-computed from the α/β table. Same baseline as T5.1. |
| §1, §5, §13: "the correction is false for arbitrary hidden groups; A changes; curvature can decrease" | proved (as conclusion) | **WRONG** for the intended comparison | Against the engine's leading model, a hidden matrix group (K = 3, B = 3) obeys the rule. A unchanged: E[a_true − a_lead] tracks the derived a₁/√m, 0.0021 / 0.0007 / 0.0004 / −0.0005 ± 0.0004 vs 0.0022 / 0.0011 / 0.0006 / 0.0003. B_true = B_lead + E[WᵀH₀W]: 0.0426 ± <0.0001 vs 0.0427 (alternative 0.0350 excluded). |
| §6 T6.1: readout-only, iid columns, A_G = A_0, B_G = B_0 + E[WᵀH₀W], W by (6.4) | proved | **CORRECT** | Proof re-read; symmetry and SLLN steps sound. MC at m = 4096 (B_zero / B_Gauss measured vs predicted): known 0.3671 ± 0.0022 / 0.6367 ± 0.0001 vs 0.3692 / 0.6366 (closed form). K = 3, B = 3: 0.1373 / 0.1548 vs 0.1377 / 0.1548. Rank-2 (A,A,B,B): 0.1418 / 0.1616 vs 0.1421 / 0.1620. ReLU: 0.1056 / 0.1123 vs 0.1057 / 0.1124. A agrees everywhere. Control (no atoms): B_zero = B_Gauss = 0.6366 vs 0.6363. |
| §6 "proved extension: conditional iid features" | proved | **GAP** | Conditioning on earlier layers makes the column law ν_m depend on m. The proof needs ν_m → ν with the three strata preserved (the answer's own (Z, (1+m^{-1/4})Z) caveat). Not shown. It holds for exact-identity ties (GAP-2). |
| §6.2 C6.2: readout environment dimension rank(C)(K−1) | proved | **CORRECT** | Covariance λ²C⊗P/K². |
| §6.3: the known example | quoted | **CORRECT** | ΔB = 2q(1−q)λ²μ² = 0.2674; paired MC 0.2696 ± 0.0022 at m = 4096. |
| §7.1 T7.1: arcsine formula (7.2) | proved | **CORRECT** | Equals direct F-sampling of (6.4): 0.2663 / 0.2676, 0.0172 / 0.0176, 0.0200 / 0.0201, 0.0067 / 0.0072. Both match the paired MC increments. |
| §7.2 P7.2: Gaussian-feature W (7.4) | proved | **CORRECT** | Gaussian regression. |
| §7.3 T7.3: certified quadrature bound | proved | **CORRECT** | Re-derived. The cost is (2L/δ)^d cells, so it is usable only for small d. |
| §8 P8.1: shared scalar gates (lr η√m) need p + 1 Gaussian modes against rank(C)(K−1) = 1 | proved | **CORRECT** | E[ḋ²] = η²(2p + p(p−1)·4/π) = 6.547; MC 6.555 ± 0.048 at m = 4096. The group has a fixed number of coordinates. For width-indexed groups the per-coordinate readout Gaussians average out (LLN): the hidden check's W = −κPζ/‖Pζ‖ is a function of F alone. |
| §9 L9.1, C9.2, T9.3, (9.6)-(9.9) | proved | **CORRECT** | Re-derived: Lip 1/e, remainder h²/e², ∂_e ≤ 1/(4e), endpoint bounds. |
| §9.3 C9.4: readout, fixed ε* > 0, Gaussian = zero readout | proved | **CORRECT** | Paired difference m·Δb ≈ 0.11-0.17 and m·Δa ≈ 0.08-0.44 (noisy), both shrinking like 1/m. |
| §10 T10.1: A(e) = λF(2e)(2q−1)², B(e) = P_qλ²F(2e)² | proved | **CORRECT** | e = 0.5: A 0.0662 ± 0.0022 vs 0.0660. B_{0,m} (10.12) 0.0983 ± 0.0006 vs 0.0988. |
| §10 P10.2, P10.3: endpoint bounds, midpoint quadrature | proved | **CORRECT** | Re-derived. Quadrature error 2e-4 against bound 0.13. |
| §10.1 T10.4: \|A_G,m − A_0,m\| and \|B_G,m − B_0,m\| = O(1/m) with explicit constants | proved | **CORRECT** (numerical; Hölder constants spot-checked) | Every measured difference lies inside the bound (m·bound: 4.7 for a, 24 for b). |
| §10.2 C10.5: ε_A/s_m → ε* with no rate gives no rate | proved | **CORRECT**, vacuous | The engine sets ε_A = ε*·s_m exactly, so T10.4 is the relevant result. |
| §10.3 P10.6: damped hidden group vs R = 0 | proved | **CORRECT**, off-target | Same baseline issue as T5.1. |
| §11 T11.1: ε/(s t_m^j) → κ trichotomy | proved | **CORRECT** | ε = 0.1/√m: B → 0.4915, between the sign value 0.6366 and the ε* > 0 value 0.3692. MC 0.4710 / 0.4817 / 0.4845 / 0.4874 ± 0.0014. |
| §12 T12.1: row-signature certificate | proved (sound) | **CORRECT** as a certificate, **GAP** as the engine condition | Misses: (i) positive-probability kink-zero strata. ReLU, K = 2, B = 3: no batch balances, yet atoms exist; ΔB 0.0067 predicted, 0.0069 ± 0.0002 measured. (ii) Exact linear relations between non-identical rows. (iii) It does not separate exact ties from limit-only ties. |
| §12 T12.2: polynomial/rational graphs decidable; P12.3: halting reduction | proved | **CORRECT**, of little engine use | Engine data laws are finite and rational, and its graphs are not polynomial. |
| §13: derive-or-refuse rule | proved | **GAP** | Omits: zero-init readout needs nothing; zeros exact at every width are harmless; what to do with hidden groups (GAP-3). |
| Target 1: necessary and sufficient in terms of data law, K, B and architecture | — | **GAP-1** | Exact only conditional on (a) nondegeneracy of the atomic features and (b) analyticity. Neither is derived from the architecture. |
| Target 2 for hidden groups (the intended comparison) | — | **GAP** (not addressed) | The referee's derivation and MC support it (R-H below). |

### Failing steps and corrected statements

**W1 (§1, §5, §13: "false for arbitrary hidden groups").**
- *Failing step.* The baseline B_zero is taken to be the exactly-zero readout. For hidden groups that model has no
  gradient, so T5.1, T5.2 and P10.6 compare two different leading models. They say nothing about atoms.
- *Corrected statement (R-H, proved below in outline, MC-confirmed in one case, proof requested in Q1).* Take a
  random BP-like readout: untied, used only at the output, law invariant under R ↦ −R. Every hidden coordinate's
  leading gradient Σ_i r₀ᵢᵀR Jᵢ is odd in R. On an exact-identity atom, the next-order term Σ_i (H₀fᵢ)ᵀR Jᵢ is even.
  Since ∂f_held/∂θ = R J_held is odd:
  - the leading tangent T_lead is even and the atom tangent W is odd;
  - so E[W | data, forward] = 0, which gives A_true = A_lead and removes the cross term 2E[T_leadᵀH₀W];
  - the residual-acceleration difference R·D²X[u_lead, u_atom] is odd in each unit's own readout column z_a, so it
    vanishes under the per-unit LLN.

  Hence B_true = B_lead + E[WᵀH₀W] ≥ B_lead.
- *Hidden-check closed form.* One token, x = tanh(W e + ½), sign step η/m on W:
  - κ = ημ²λ_R E φ'(h);
  - B_lead = κ²(1 − K!∏q)/K = 0.0350 and B_true = κ²/K = 0.0427;
  - W = −κPζ/‖Pζ‖, where ζ is the normalised training-logit fluctuation.

**GAP-1 (Target 1).**
- *Corrected statement.* Write each row's r⁰ feature as a formal rational combination of *atomic* features (outputs
  of nonlinear primitives on structurally distinct arguments). Under (A1) the atomic features are linearly
  independent a.s., and (A2) primitives are analytic. Then the readout class-k leading atom on batch d holds iff the
  rational vector Σᵢ r₀ᵢₖ sigᵢ is 0, and the hidden atom iff it is 0 for every k.
- *Kinked primitives.* Repeat the test on each positive-probability stratum of exact zeros. Within a stratum, the atom
  needs the active rows to cancel while not all of them are zero.
- *What (A1) needs.* It is the NNGP-type positive definiteness for non-polynomial activations on pairwise non-parallel
  arguments. It is not proved here (Q2).

**GAP-2 (exact vs limit ties).**
- *Failing step.* T6.1 and R-H need the leading cancellation to be exact at every width, as for identical token
  computations. Relations that hold only at r⁰ are limit ties. Examples: uniform attention makes "AB" and "BA" equal at
  pos 1, and gives x_AB = (x_A + x_B)/2. At finite width such a tie is broken by O(m^{-1/2}) feature fluctuations, the
  same order as the readout fluctuation. W then involves both and need not be odd, so A may move.
- *Corrected statement.* T6.1 and R-H apply to exact ties only; limit-only ties are unresolved (Q3).

**GAP-3 (§13).**
- *Corrected statement.* Under λ_R = 0 the finite-width readout gradient equals its leading term exactly, and hidden
  gradients vanish. Coordinates whose active rows are all exactly zero have g ≡ 0 at every width. Neither case needs
  a correction or a refusal.
- *Consequence for the engine.* `_sign_check`'s "behind an `Activation.plateau`" refusal is sound but over-broad. A
  dead-ReLU zero matters only when the *active* rows can cancel.
- *Missing detection.* `_sign_check`'s docstring covers only per-factor coordinate zeros. A balanced batch has nonzero
  per-row factors and cancels only in the row sum. By that spec the known example would not be refused, which is
  consistent with E1 being open. Not run; regression test below.

**GAP (§6 conditional extension).** As stated: ν_m → ν with strata preserved must be proved. It is automatic for
exact ties, because the strata are then data-defined.

### Engine rule

**Scope.**
- First step, frozen direction, held-out batch.
- Group h with an undamped sign step: `undamped_sign`, i.e. ε_A/s_m ≪ m^{-1/2}.
- Random BP-like readout, λ_R > 0.

**Detect.** For each training batch d of positive probability under the declared finite data law (enumerate it, or
work by counts):
1. Row signatures: rational combinations of atomic features. Use exact identities only (value numbering of the token
   computation). For the readout, take its input rows. For a hidden coordinate class, take the Jacobian rows
   (backward kernel ⊗ forward feature).
2. Kinks: enumerate the exact-zero strata of kinked primitives that have positive probability. Conservative default:
   every stratum is possible.
3. A readout atom for class k holds when Σ_{i active} r₀ᵢₖ sigᵢ = 0 and some active sigᵢ ≠ 0. A hidden atom needs
   this for all k.

Report Pr(atom) under the data law, with (3.9)/(3.10) for repeated rows.

**Derive or refuse.**
- No atom, λ_R = 0, or only all-width zeros: derive as now (sign(0) = 0 is exact).
- Readout group with exact ties: derive B ← B + E[WᵀH₀W] by (7.2). Evaluate the ν⊗ν expectation with the kernel's
  column law; A is unchanged. Optionally report a₁ = E[−(H₀F_held)ᵀW] as the O(m^{-1/2}) gain term.
- Hidden group with exact ties: refuse ("sign atom on a hidden group: correction proved for readouts only") until Q1.
  After that, derive B_lead + E[WᵀH₀W].
- Limit-only ties, i.e. r⁰ linear relations that are not exact at finite width: refuse (Q3).
- Damped Adam with ε_A = ε*·s_m, ε* > 0: derive with φ_ε*(G), φ(0) = 0. No correction and no refusal (C9.4 / T10.4,
  O(1/m)).
- ε_A/s_m ≍ m^{-1/2}: refuse. T11.1 has the readout formula, but the engine's ε rule never lands here.

**Stated assumptions.**
- `BP_LIKE_READOUT`: untied, centred, sign-symmetric, output-only.
- `EXACT_TIES`: atoms come from computations identical at every width.
- `ATOMIC_INDEPENDENCE` (A1).
- Analytic primitives, or kink strata enumerated.
- Iid readout-input columns, conditionally on the data.
- Pure sign: ε_A/s_m ≪ m^{-1/2}.
- First step only.

**Regression tests.** `referee/p80/atoms_mc.py` cases as goldens for the limit values:
- known: B_zero 0.3692 → refuse, or derive 0.6366 once implemented;
- `k3b3`, `rank2`, `relu`, `control`;
- the hidden case must refuse.

### Lean candidates tied to the engine

1. `balanced_signature_gradient_zero`: if rows are partitioned by signature and Σ_{i∈s} r₀ᵢₖ = 0 for every class,
   then Σᵢ r₀ᵢₖ x_{sig i} = 0. Soundness of the detector (T12.1 / C3.4 ⇐), finite rational algebra.
2. `psd_null_iff`: for PSD C, rᵀCr = 0 ⇔ Cr = 0, and E(rᵀV)² = rᵀ(EVVᵀ)r. The detector's decision step (T3.3, T3.7).
3. `odd_atom_increment`: if F ↦ −F preserves the law, W(−F) = −W(F) and T is F-independent, then
   E[rᵀ(T+W)] = E[rᵀT] and E[(T+W)ᵀH(T+W)] = E[TᵀHT] + E[WᵀHW]. This is the derivation the engine applies (T6.1 step 6;
   R-H).
4. `sign_product_arcsine`: E[sign X sign Y] = (2/π) arcsin ρ for a standard bivariate normal. The (7.2) evaluator.
5. `atom_probability_multinomial`: (3.9) and (3.10), which the engine reports.
6. `damped_sign_bounds`: L9.1 (Lip 1/e, Taylor h²/e², ∂_e ≤ 1/(4e)), behind "ε* > 0: no correction".
7. `gaussian_readout_no_exact_zero` (T3.1): strict monotonicity in R_kj gives a null zero set. This is why zero-init
   needs nothing and Gaussian init does.

### Follow-up prompts for gpt-6-pro (each for a NEW chat; order: Q1 → Q2 → Q3 → Q4)

Shared preamble for every prompt (paste it at the top). Give complete results with full proofs. Label every claim
**proved**, **heuristic** or **numerical**, with explicit hypotheses and constants. If a target is false, give the
counterexample and the strongest true replacement. Write everything in the reply; no attached files.

**Q1. Hidden-group sign atoms at a symmetric Gaussian readout.**

Setting:
- Width m → ∞. Batch size B (N loss rows), K classes, depth and sequence length fixed.
- μP initialisation: hidden weights i.i.d. N(0, σ²/fan_in). Readout R = (λ_R/m)Z, Z i.i.d. N(0, 1), untied, read
  only at the output: logits f_i = R x_i(θ), with x_i the final features.
- One first step on a hidden parameter group h (all coordinates indexed by the width axis, e.g. an m × m matrix),
  sign descent: θ ← θ − c·η_h·sign(g).
- a = −dL_held/dc and b = d²L_held/dc² at c = 0, on an independent held-out batch:
  - a = −E[rᵀḟ] and b = E[ḟᵀHḟ] + E[rᵀf̈], with r = p − e_y and H = diag p − ppᵀ;
  - at the m → ∞ limit p = 1/K, r₀ = 1/K − e_y and H₀ = (I − 11ᵀ/K)/K.
- The "leading model" uses the leading gradient G = Σᵢ r₀ᵢᵀ R Jᵢ, where Jᵢ = ∂xᵢ/∂θ_e, with sign(0) = 0.
- An *exact-tie atom* is a data event of positive probability on which Σᵢ r₀ᵢᵀ R Jᵢ = 0 identically at every finite
  width. Example: N identical token sequences with label counts balanced, n_k = N/K for every k.

Conjecture:
- E a_true = E a_lead + o(1);
- E b_true = E b_lead + E[WᵀH₀W] + o(1);
- W, the limit of the held logit tangent's atom part, is odd under R ↦ −R and is a function of the training-logit
  fluctuation F = lim √m·f_train only. Then its Gaussian environment has dimension ≤ rank(C_train)(K−1).

Sketch to make rigorous or refute:
- the leading gradient is odd in R and the next-order atom term Σᵢ(H₀fᵢ)ᵀR Jᵢ is even;
- ∂f_held/∂θ is odd, so T_lead is even and W is odd;
- the cross acceleration R·D²x[u_lead, u_atom] is odd in each unit's own readout column, so it vanishes by the
  per-unit law of large numbers.

Also determine:
1. Exactly which groups keep the dimension bound. A counterexample is known: p shared scalar gates
   h_j = h₀ⱼ + Σθ_ℓ a_ℓⱼ with step η√m give W = −η·sign(A)·Σ|B_ℓ| with p + 1 Gaussian modes.
2. The O(m^{-1/2}) gain term E[a_true − a_lead] ≈ a₁/√m with a₁ = E[−(H₀F_held)ᵀW].

Numerical target to reproduce:
- one token, K = 3, B = 3, labels q = (0.5, 0.3, 0.2);
- x = tanh(h + ½) with h = W_eff·e, W_eff ~ N(0, 1/m), e ~ N(0, I_m) frozen; λ_R = 1; sign step η/m on W_eff, η = 1;
- predictions:
  - κ = ημ²λ_R·E tanh'(Z + ½), μ = √(2/π);
  - E b_lead = κ²(1 − 6q₁q₂q₃)/K = 0.0350 and E b_true = κ²/K = 0.0427;
  - W = −κPζ/‖Pζ‖ (ζ standard normal, P = I − 11ᵀ/K);
  - a₁ = 0.0178;
- Monte Carlo at m = 4096: 0.0349 ± 0.0001 and 0.0426 ± 0.0001.

**Q2. A decidable exact condition for leading-gradient atoms.**

Setting: as in Q1. Inputs are token sequences from a finite vocabulary with a finite, rational data law. Token
embeddings are i.i.d. N(0, 1) per coordinate. Primitives: linear maps, residual sums, RMSNorm/LayerNorm, GELU / SiLU /
tanh, ReLU, softmax attention (uniform at the m → ∞ limit at initialisation), and masks.

Write each loss row's limiting final feature (and, for a hidden coordinate, its Jacobian row) as a formal rational
combination of *atomic* features: outputs of a nonlinear primitive on structurally distinct arguments.

Prove or refute:
1. *Atomic independence (A1).* For analytic non-polynomial activations, atomic features at pairwise non-parallel
   arguments are linearly independent almost surely, i.e. their limiting kernel is positive definite. This should hold
   through depth, residual streams, norms and uniform attention averages. State exactly when parallel arguments occur:
   norms make scale-only differences identical.
2. *Exact characterisation.* Under A1 and analytic primitives:
   - the readout class-k leading gradient is 0 with positive probability iff some positive-probability batch has
     Σᵢ r₀ᵢₖ sigᵢ = 0 as a rational vector;
   - a hidden coordinate needs this for every k.

   Extend it to ReLU-type kinks via positive-probability exact-zero strata, with an atom only when the active rows
   cancel and are not all zero. Known numerical fact: ReLU features, K = 2, B = 3, two tokens. No batch is
   label-balanced, yet per-column atoms change E b by 0.0067.
3. *Exact versus limit ties.* Classify which relations Σᵢ r₀ᵢₖ sigᵢ = 0 hold identically at every finite width
   (identical computations) and which hold only in the limit. Example of the second kind: uniform attention, which at
   finite width has logits q·k/d ≠ 0. Give the graph-level decision procedure and its complexity in B, T and the
   vocabulary size.

**Q3. Sign atoms from limit-only ties.**

Setting: as in Q1, but the leading cancellation holds only in the m → ∞ limit. At finite width the relevant feature
combination is m^{-1/2}·Y + o(m^{-1/2}), where Y is the features' CLT fluctuation (even under R ↦ −R). The readout
fluctuation is m^{-1/2}·F (odd). Example: causal uniform attention without positional encoding, where rows "AB" and
"BA" at position 1 tie in the limit.

Give:
1. The limiting sign on the tie event, which is the sign of a sum of an even and an odd Gaussian part.
2. The corrected W, and whether E a changes (W is no longer odd).
3. The increment to E b and the dimension of the Gaussian environment, with the joint law of (Y, F) expressed through
   Tensor-Programs second-order (fluctuation) quantities.
4. A worked example: one causal attention layer, uniform in the limit, then a linear readout; K = 2; batch {AB, BA}
   with labels (1, 2) at position 1.

**Q4. Rates for the readout correction under pure sign descent.**

Setting:
- readout-only first step, sign descent;
- features with i.i.d. columns (V_j, H_j) ~ ν;
- R = (λ_R/m)Z, step factor λ/m;
- exact-tie atoms;
- the limit result is E a = A₀ and E b = B₀ + E[WᵀH₀W], with W_k(F) = −λ·E_ν[H·1{G_k(V) = 0}·sign(Vᵀ(FH₀)_{:k})]
  and F = λ_R C^{1/2} Z.

Give:
1. Explicit finite-m error bounds for E a_m and E b_m, under a declared small-ball condition on the law of |a_kᵀV|/‖V‖
   near 0. Expected order m^{-1/2}.
2. The first-order term a₁/√m with a₁ = E[−(H₀F_held)ᵀW], and the analogous first-order term for b.

Monte Carlo reference values (known example: one token, K = 2, B = 2, q = 0.7, λ = λ_R = 1):

| m | 64 | 256 | 1024 | 4096 |
|---|---|---|---|---|
| E[a_G − a_lead] | 0.0210 | 0.0139 | 0.0086 | 0.0031 |
| ± | 0.0026 | 0.0026 | 0.0026 | 0.0026 |
| a₁/√m, a₁ = 0.189 | 0.0236 | 0.0118 | 0.0059 | 0.0030 |
