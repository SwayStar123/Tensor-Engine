# P448 referee report (T1a, T1b, T2, T3)

Verdict scale: **SOUND**, **SOUND WITH FIXABLE GAP** (fix stated), **HYPOTHESES UNDERSTATED** (missing hypothesis
stated), **WRONG** (failing step / counterexample), **HEURISTIC** (labelled PROVED but not a proof).
Engine facts were checked in `tensor_engine/onset.py` (read only). One new numerical check was run
(`referee_chk/tied_mlp.py`, `referee_chk/fit.py`; 8 seeds, n = 64 to 4096); it is reported under T1b-L1.

---

## T1a (linear, entrywise, norms, means)

**§2.1 existence, SGD ± momentum (TP4).** SOUND with the stated hypotheses. Two remarks. (H-scale) is the T3 upper
bound itself: TP limits of the engine's rescaled program exist only if no true order exceeds the engine's (if the engine
over-reads, the rescaled limits are just 0). State this, so the circularity with T3 is visible. ReLU is correctly
excluded.

**§2.2 Muon reduction.** SOUND given (H-Mu). The algebra checks: X = AQBᵀ/n maps to AQ′Bᵀ/n with Q′ as written, and
‖ACBᵀ/n‖_F² = tr(CᵀG_ACG_B). It needs TP's Master Theorem with scalar-parametrised nonlinearities, continuous at the
limit scalars, which the positive limit Frobenius norm supplies. Fixed batch and fixed K are essential, as stated.

**§2.3 Adam / sign, ε → 0.** Correctly labelled OPEN. Ex. 2.4 ((NA) cannot be dropped) is SOUND: a CLT-size gradient
under sign gives a ±η step, so the limit is random.

**Thm 3.1 (polynomial dichotomy).** SOUND WITH FIXABLE GAP.
- The Isserlis / formal-derivative induction is right. Isserlis holds for degenerate Gaussians. The Ż coefficient is
  the expectation of a formal derivative, hence polynomial. MSE and polynomial φ are pseudo-Lipschitz.
- Gap: the constants are not free in ℝ^{dim c}. The data Gram entries ξ_a·ξ_b lie in the PSD cone, and when the batch
  exceeds the input dimension d they lie on a proper algebraic subvariety of rank ≤ d. On that subvariety N can vanish
  identically even though N ≢ 0 on ℝ^{dim c}. Fix: parametrise by the input coordinates ξ_a ∈ ℝ^d, not by Gram
  entries (everything stays polynomial). Also restrict σ² ≥ 0 and β ∈ [0,1). A polynomial vanishing on a set with
  nonempty interior vanishes identically, so the dichotomy survives.

**Cor 3.2.** SOUND after the fix above. The countable union of null sets is fine.

**Thm 3.3 (Muon analytic).** SOUND WITH FIXABLE GAP. The dichotomy holds per connected component of 𝒰. The certificate
"nonzero coefficient at η = 0" only covers the component whose closure contains η = 0 at the given other constants.
That set can be disconnected in the remaining constants (e.g. χ₀ = 0 separates y > 0 from y < 0). State the dichotomy
per component.

**Thm 3.5 (small-η reduction, "same for every k ≥ j₀+1").** HYPOTHESES UNDERSTATED.
- The limits ΔW_{k−1}/t → −(k−1)·(init gradient) and sign(G₀) need every parameter whose trained part enters S to have
  a **live init gradient** (limit nonzero, and for sign / Adam no atom at 0).
- Counterexample to "ρ̄_* independent of k": any parameter behind a zero-init parameter, or one whose step-1 gradient
  is a backward·forward width mean that is 0 in the limit by parity (T1b-L1: the attention W_Q / W_K, depth logits,
  scalar gates, routers). Its trained part is O(t²) or higher at small η. The leading coefficient is a combination of
  terms with different polynomial dependence on k (e.g. (k−1) and C(k−1,2)), so its direction, and hence ρ̄_*, can
  depend on k.
- Required fix: add "every trained part entering S has a live init-limit gradient". Otherwise define ρ̄_* per k from
  the leading η-order term and drop "independent of k".
- With that hypothesis the proof (continuity of a polynomial, or analytic, ratio with nonzero denominator at t = 0) is
  SOUND for polynomial φ / SGD and Muon. For sign / Adam / tanh it stays OPEN, as labelled.

**Ex. 3.6 (η* = 4/3).** SOUND. Rechecked: χ₂ = 0.5η − 1, numerator 0.3η − 0.4, ‖Z^w‖² = 13/9.

**Ex. 3.7.** SOUND. The zero is independence plus E φ(N(0,1)) = 0, not a symmetry. The Gaussian-transform remark
holds via the Laplace transform.

**Lemma 3.8.** SOUND. Thm 4.2's consequence "B > 0 for every data law" is overstated for ReLU: by (iii) the derivative
kernel can vanish at c = −st. E[1{X>0}1{−X>0}] = 0, so for antipodal ξ = −λξ_u the layer-1 factor of B is 0. Fix:
require φ′ > 0 a.e. (tanh, softplus), or exclude antipodal inputs. Same off-by-one in Thm 4.1: "monotone φ ≥ 0: always
for ℓ ≥ 2" needs ℓ ≥ 3, or ℓ = 2 with ξ ≠ −λξ_u (K¹ = 0 at antipodal inputs).

**Lemma 3.9.** SOUND.

**Thm 3.11(a) (odd networks).** SOUND. The equivariance of each optimizer and the T-invariance of the loss check out:
gains are fixed, biases and readout are flipped, and LayerNorm / RMSNorm are odd.

**Thm 3.11(b) (orthogonal inputs).** HYPOTHESES UNDERSTATED.
- "biases zero-init and untouched by test data" is not enough. A zero-init bias trained on the training inputs becomes
  nonzero and is fixed by R, so φ(U_kξ + b) does not flip.
- Fix: "no biases, or biases that stay exactly 0".
- The rest (SGD / Muon row-space identity, the Adam signed-permutation condition, numerics N2) is SOUND.

**Lemma 3.10 (readout parity at θ₁).** SOUND WITH FIXABLE GAP.
- The proof is right for **preactivations**: outputs of zero-mean init linears, plus zero-init biases, plus residual
  sums of these. Every limit term is either a centred Ẑ or a deterministic scalar times a mean-zero backward variable.
  For Muon, Q is even and A is odd in v₀. For sign, the row function is odd in the jointly symmetric backward family.
- §0, the table ("every width mean of a hidden tensor") and §4.8 overstate it. Post-activation means E φ(h) ≠ 0 at
  init for non-odd φ, and a LayerNorm applied to φ(h) is centred-aligned at init. Fix: restrict to LN / means whose
  input is a preactivation.
- For sign / Adam, the lemma requires (NA). Ex. 2.4 shows that a width-shared scalar parameter (gate / shift) whose
  step-1 gradient has zero limit takes a random ±η step. That gives the preactivation a random nonzero mean at θ₁.
- "Nonzero at j₀+2" remains numerics only (OPEN, as labelled).

**Thm 4.1 / 4.2 / 4.4 / 4.8.**
- Formulas: 4.1 and 4.2 are SOUND (G1 width form). 4.4 is a first-order Ż sketch: plausible, not independently
  verified. 4.8 is supported by N1 (≤ 2.5%).
- 4.4 / 4.8 are statements about **derivatives at η = 0**. For tanh (used in N1) they rest on the differentiability of
  the TP limit in η, which T1a itself lists as OPEN 3.4. Relabel them "PROVED for polynomial φ; formal derivative
  otherwise".
- The table's "(s)" entries for sums with ρ̄_* = 0 and c₁ ≠ 0 (RMSNorm projection, scalar gate, vector-output gain) do
  not follow from Thm 3.5. They follow from analyticity (polynomial φ) or from OPEN 3.4.

**Ex. 4.6 (ReLU |η|³).** SOUND (E[Δx²] = p(0)E[(cηg)₊³]/3 + O(η⁴)).

**Prop. 4.7 (sign / Muon one-step escape).** SOUND, conditional on ε lying below the actual (small) saddle gradient.

**Ex. 6.1, Ex. 6.2 (η* = χ₀(1+β₁)/m₁).** SOUND (rechecked).

**§7 (layer-0 attention n^{−½} explained by token orthogonality, "CLT at every k").** WRONG as a claim. T1b-P1 with
C = I (distinct tokens, causal) gives a nonzero step-2 score gradient. T1b-L1/C1 shows the step-1 deficit occurs in
**every** layer, whatever the token overlap. The cause is readout parity plus W_Q ⊥ W_K, not orthogonality. Withdraw
or relabel as superseded. (It was labelled HEURISTIC, but it is used in the §0 summary.)

---

## T1b (attention, lookups, top-k, scans, depth softmax)

**L1 (readout-sign parity).** The proof is SOUND under H_sym. F is linear in R, the limit is deterministic, and R and
−R have the same law. The "each hypothesis is needed" bullet on **tied embeddings is WRONG as stated**:
- verify.md 5c: in the one-layer tied model (logits linear in h), the step-1 dP limit is still 0, by a W_O ↦ −W_O
  parity.
- My check (`referee_chk/tied_mlp.py`, `fit.py`), step-1 normalised dA·V alignment ρ:

  | model | ρ slope | fitted a² (rho² = a² + b²/n) |
  |---|---|---|
  | untied, linear | −0.50 | — |
  | untied, + GELU MLP | −0.50 | — |
  | untied, + final RMSNorm | −0.50 | ≈ 1e−4 |
  | tied, linear | −0.50 | — |
  | tied, + GELU MLP | −0.51 | — |
  | tied, + final RMSNorm | **−0.34**, ρ plateaus at 0.080 | **5.9e−3** (limit ≈ 0.077) |

- Mechanism: tied or not, every **branch** backward at init passes through an independent sign-symmetric output matrix
  (W_O, the MLP's W₂). So E[∂Z^{dh}/∂Ẑ^{W_O A}] = 0 unless the **residual-path** Jacobian depends on h and correlates
  with the readout direction.
- A final norm does exactly that when R = E: E[ĥ·g] ∝ ℓ′_{id} ≠ 0.
- Corrected statement: H_sym is sufficient, not necessary. Parity also holds with tied embeddings when the residual
  path from the attention output to the logits is linear (no final norm / stream nonlinearity). Tied embeddings plus a
  final norm (or any h-dependent residual Jacobian) break it, and step 1 is then aligned with a small constant.
- The "zero-init readout ⇒ aligned at j₀" bullet is a plausible sketch, not verified (verify 5b inconclusive).

**L2 (score built only by score gradients).** SOUND. W_Qᵀ is applied only to dq. Z^{dq} = Σ dS̄ Z^k is linear in dS̄.
E[Ẑ^{W_Q·}Ẑ^{W_K·}] = 0 by H_ind. Every other term carries a dS̄ factor. The proof needs SGD (linear updates), as
stated.

**C1.** SOUND for "s̄₁ = 0 in every layer". The claimed "Θ(n^{−½})" is only o(1) from the Master Theorem. The CLT lower
bound needs a fluctuation argument; it is supported numerically. Fix: state o(1), with Θ(n^{−½}) measured.

**C2 (TP reference's layer-1 r⁰ refuted under H_sym ∧ H_ind ∧ H_unif).** SOUND as a conditional refutation.

**P1 (dP̄⁽²⁾ = −3ηc₁ₚ(CPᵀc₀)_q).** SOUND. Rechecked: −ηCPᵀc₀ comes from the W_V update; −2ηΣc₀ₚ′(PC)_{p′q} from the
v and W_O updates; ΔW_OᵀΔv/√n → 0. The C = I case reproduces the repo's dP₁.

**P2 (analytic in η for polynomial φ with softmax / CE / normalisers).** SOUND WITH FIXABLE GAP. All softmax and
normaliser arguments are limit scalars, so the induction goes through. The claim "≡ 0 iff every Taylor coefficient at
0 vanishes" holds only on the **connected component of the domain containing η = 0**; fix the wording. The "smooth φ:
C^∞ in η" claim is asserted without proof (T1a lists it as OPEN): HEURISTIC.

**CE1 (mean-blind attention).** SOUND. The induction invariant holds. The value family is a centred Gaussian
independent of the rest. E[V_q | V̄, rest] = V̄ when C1 = c1. No W_Vᵀ / W_Qᵀ / W_Kᵀ backpropagation occurs (frozen
inputs), so there are no Ż terms. It is consistent with P1 (h = c̄·C1 is constant). It is a genuine limit-law
(not finite-n) T1 failure on a live path, confirmed by verify 6.

**A1 (Adam / sign / Muon step-1 score change Θ(1), random limit).** SOUND WITH FIXABLE GAP.
- The descent identity checks: Σ_{t,s′}ξ_{ts′}(Γa)_tκ_{s′} = aᵀΓa with a = ξκ, so ⟨ξ,Φ^Q⟩ = −η√(2/π)E‖ξκ‖_Γ < 0.
  The cross terms vanish (independent families; odd × odd of independent rows).
- The Muon quintic positivity (discriminant −5.19 < 0 ⇒ p(x) > 0 on x > 0 ⇒ ⟨G, NS_K(G)⟩ > 0) is right.
- Gap: "conditional on (ξ̃, K) the average over j is an LLN over iid columns" is not literally true. K = W_K x/√n and
  ξ̃ = √n dS depend on every column x_{·j}. Fix: a leave-one-column-out decoupling (each column moves a_i by
  O(n^{−1/2}), so the total sign-flip correction is O(n^{−½})), or a TP-style argument.
- Hypotheses (layer 0, Gaussian-init inputs, H_ε, step 1) are stated.

**E(a) "PROVED (structure)".** HEURISTIC. P1 gives an O(η) coefficient in a frozen-token one-layer model. The leap to
the engine's transformer and to "crossover ∝ η^{−2}" is a finite-width heuristic backed by measurement. The point
about the engine's check is a useful observation: fresh labels independent of inputs make the population gradient
vanish, so the coefficient is carried only by batch overlaps and may be **zero**, not just small, when batches share no
tokens.

**D1 (depth softmax structural zero).** SOUND (trivial algebra, confirmed by verify 8). The distributional paragraph has
the same window as the score change. The logit change read at step 2 is built by Δw₁, whose gradient has zero limit
(L1), so it is CLT. "From step 2 P2 applies" holds for the gradient dl, not for the logit change. The logit change is
aligned from step 3.

**K1 (lookups / exposure).** SOUND (elementary). π_k is correct.

**R1 (top-k).** The positive-margin case is SOUND. **WRONG:** "after step 1 the router change is Θ(1) and aligned …
not subject to L1 since dr is a scalar per expert".
- dr_e(u) = gate′·(1/n)⟨dout_u, v_e(x_u)⟩ is a backward·forward width mean, so dr̄ = 0 at step 1 under H_sym (L1).
- So the router change after step 1 is o(1), and the selection at θ₁ is still decided by fluctuations.
- Fix: deterministic (conditional on the pattern) from θ₂ (step 3), unless an auxiliary balancing loss gives the
  router a direct Θ(1) gradient.
- The analytic tie-set argument also needs analyticity piecewise between selection changes. Minor.

**S1 (scans).** "PROVED (same proofs)" with no proof written: HEURISTIC, though plausible. Cumsum / cumprod is fine.

**§12 third-recurrence rules.**
- "a_k = 1 **iff** some earlier score-gradient a_j = 1" overstates L2. L2 proves only "all dS̄ = 0 ⇒ s̄ = 0". The "if"
  direction (some dS̄ ≠ 0 ⇒ s̄_k ≠ 0) is generic, not proved. For a lower bound you need that "if" direction, so state
  it as generic (certified by a nonzero η-coefficient).
- "a_{j₀} = 0 under H_sym" holds only for sums live at **step 1**. For j₀ ≥ 2 the readout has moved, H_sym no longer
  holds at θ_{j₀−1}, and no parity zero follows. T1b's own zero-init-readout bullet says this.
- Index conventions (j₀ = first live backward step) differ from T2's j₀(S). See the consistency section.

---

## T2 (attainment step)

**Thm 1 (third recurrence sound).** SOUND as a bookkeeping theorem. All content is in (RE), (RE-up) and (LA). (IA) is
used in the proof but missing from the hypothesis list: add it, or drop the γ_I branch.
- (LA) demands a deterministic ρ̄ ≠ 0. A1 gives only a random limit with no atom.
- Fix: weaken (LA) to "|ρ_k(S)| is bounded away from 0 in probability" (tightness of 1/ρ). That is all a lower bound
  needs, and it covers Adam / Muon.

**Thm 2 (no window ⇒ τ_k = U_k, no monotonicity).** SOUND as order logic, near-tautological, and of narrower scope
than claimed:
1. "U = the engine's own aligned recurrence" is false for momentum / damped Adam per-step update readings.
   `_step_order` (`onset.py`) sizes and damps at the **current** gradient, while the true heavy-ball / Adam update
   follows the history max (T3 §6; T2's own rule table uses max_{j≤k}). Fix: Thm 2 holds for U with history-max update
   readings, or for accumulated changes and everything built from them.
2. (RE-exact) at a normaliser silently contains a lower bound and a no-cancellation premise (tangential share, NC at
   ties). Model D (T3) violates exactly this. The remark "negative slopes matter only with a window" needs "+ (NC)".
3. Windows are common, so Thm 2 rarely applies to real graphs:
   - the SGD attention score change read at step 2 (T1b C1: k_S = 3, j₀ = 2);
   - the depth-logit change (same);
   - LN centring / width means of preactivations with zero-mean readout init (T1a L3.10: k_S = 3);
   - the router (R1 as corrected).

   T2 §6's "no window" for W_q / W_k is wrong for the score-change sum. It is right for the gradient G₂(W_q). Softmax
   slopes are nonnegative (T3 R7), so this window is a monotone one and Thm 4 still applies with K = 3.
4. "k*_U ≤ ℓ+2 under (I), (H7)" is SOUND. Prop 5 applies on D₀ with constant drives from outside, and (ST) gives
   nonpositive cycles. H7 tacitly excludes Adam's min(0, ·) kink inside D₀; say so.

**Lemma 3 (catch-up).** SOUND (checked step by step; Lean statement matches).

**Cor 7.0 (least post-fixed point; "iff").** SOUND WITH FIXABLE GAP. Without monotone Φ^T, x̄ need not be the least
post-fixed point. The direction used in Thm 9 (x̄ ≠ x^s ⇒ x̄ is a stall) needs no monotonicity. The converse ("a stall
⇒ no k*") needs x̄ ≤ y, i.e. monotone Φ^T (H7 or (M)). Remove "Hypotheses of Thm 2" from the "iff".

**Thm 4.** SOUND WITH FIXABLE GAPS:
- Lemma 3 needs Ψ_k = Φ^T **as maps** for k ≥ K. The lower map substitutes the upper bracket's normaliser inputs, so
  it equals Φ^T only under N-inert, where the substitutes are constant. Fix: state (M) as N-inert, or as "Φ^T monotone
  and the lower recurrence's negative-slope substitutes coincide with Φ^T's from step K on".
- "K ≤ h+2 (j₀(S) ≤ h+1, δ_S ≤ 1)" is WRONG as stated.
  - A change sum (Δq·k, ΔW·x) has j₀(S) ≥ 2 even with h = 0, and the SGD score change has k_S = 3.
  - δ_S ≤ 1 is itself a T1 output, not proved. T1b's trainable-embedding bidirectional heuristic suggests a first
    coefficient at step 3, i.e. δ = 2.
  - Fix: K := max_S k_S, taken from T1. K ≤ h + 3 only under the extra hypothesis δ_S ≤ 1.

**Prop 5.** SOUND.

**Thm 6 (window + non-inert normaliser).** The order-level counterexample is SOUND (table rechecked). As a refutation
about networks it is incomplete: no network realisation is given (stated as OPEN). Label it "REFUTED at the order level".

**Thm 7.** SOUND. The converse needs x^s to be post-fixed globally: Φ^T(x^s) ≤ x^s also outside D₀, where (ST) gives
equality only on D₀. Add this to (ST).

**Thm 8.** SOUND.
- The Collatz–Wielandt step should be applied to a final class F of the active graph on D, which has ρ(A_F) ≥ 1.
- "Irreducible nonnegative integer matrix with ρ = 1 ⇒ cyclic permutation" is true: bounded powers force out-degree 1
  with unit weights.
- The min-max (Adam) extension yields only a cycle, not the θ dichotomy, because averaged slopes are not integers.

**Thm 9.** SOUND given H1–H7. The added obstruction list (θ > 1, non-monotone windows, T1 failures, time-uniform
reading) is correct. One more belongs on it: (ST) failure (transient over-step, "endpoint ≠ transient").

**5a (product saddle).** SOUND (s, t modes exact). Needs s₀ = Θ(n^{−d}) (no cancellation between √b u₀ and √a v₀) and
√(ab)(1 − uv) ≤ 2. Confirmed to 1 to 2% (verify 9).

**5b (gain-1 ratio).** Thm 5b (finite-dimensional cone argument) is SOUND.
- r = 1 + max(0, −λ_min) is the growth of the dominant mode only when λ_min < 0. Otherwise ρ(M) = max|1 − λ_i| ≤ 1.
- The zero-trace argument (zero diagonal ⇒ λ_min < 0) is right.
- "Zero diagonal unless the self-loop is critical" is HEURISTIC.
- For non-gradient m-cycles with G < 0 the dominant eigenvalue is a complex pair, so Thm 5b's "simple dominant
  eigenvalue" needs a 2-D invariant-subspace version.
- The heavy-ball and Adam-EMA characteristic equations are right.
- The network form needs (UL), correctly labelled.

**5b′ (m-factor saddle, n^{d(m−2)}).** SOUND for symmetric init. The MVT lower bound (m−2)η2^{−m} needs ηz^{m−2} ≤ 1
(z′ ≤ 2z). It holds once z is small; state it. Confirmed (verify 10).

**5c (fractional slopes, Θ(log log n)).** The order level is SOUND. "PROVED (scalar model)" is the algebra of (UC), which
is essentially the conclusion assumed. Relabel "conditional on (UC)". No network instance of a contracting fractional
slope is exhibited.

**§6.** HEURISTIC, labelled as such. "A slope below −3/2 cannot come from two positive terms" is correct.

**§7 necessity table.**
- (S1) via G1's finite configurations is not a width-limit failure of S1. Weak.
- (LA) persistence via ηλ = 2 is correct.
- The window example is order-level only.
- The others are plausible.

---

## T3 (upper bound)

**Model B (R(1) under-reads).** SOUND WITH FIXABLE GAP.
- Orders: x₂ = Θ(n^{−1}) by L2, ΔM₁u₂ is truly CLT, G_M(2) = 0 against R(1)'s −½.
- But "dy is independent of x₂" is **false**. x₂ contains −n^{−3/2}dx₁(u₁·u₂) with dx₁ ∝ −(w − y₁⟨y₁,w⟩/n), a Θ(1)
  relative w-component.
- Fix: the fresh component g = M₀P^⊥u₂ is independent of w and has Θ(1) relative size. So cos∠(y₂, w) is bounded
  away from 1 in probability, the projection removes a fraction < 1 of dy, and rms dx₂ = Θ_P(1) still holds.
- Numerics confirmed (verify 1).
- Note: this is a **permanent T1 failure** (fresh width-n inputs: k_S = ∞), not a transient window.

**Model C (truth above both brackets).** SOUND. Rechecked: ΔV₁ᵀdz = −n^{−½}y₁(‖w‖²/n), cos(x₁,x₂) = O_P(n^{−½}),
dx₁ ⊥ x₁ exactly, G_M(2) = +½. Verify measured +0.458. **The lower-bracket reading matches §2 and the engine.** §2
gives the backward sum through W "I: ½". In the engine, `primitives/base.py::backward_coherence` returns INDEPENDENT
under `GradientScale.INIT`, and `_recurrence(aligned=False)` reads INIT at every step. The "shared input" clause of §2
is the step-1 rule and does not apply to ΔVᵀdz. The over-step claim against `peak_gradients` is accurate: it raises P
only on an `Overstep` from either bracket.

**Model D (critical-lr cancellation).** SOUND (x₁ = (1−ηα)x₀ − ηn·dmain₁ with dmain₁ ⊥ x₀ exactly). It violates
(NC) / RE-exact, not (LA).

**Lemma 0, Theorem 1 (interval soundness).** The meta-theorem is SOUND (finite union bound). Per-primitive majorants:
- R2′ (operator-norm cap of W₀) is valid for **any** vector, including vectors built from W₀ᵀ, because the bound is
  deterministic on the event ‖W₀‖_op ≤ σ(√m + √K) + t. Correct.
- The change ΔW applied to correlated vectors is covered by R2 (Cauchy–Schwarz, γ = 1 cap), also valid for any vector.
  So the concern raised in the brief does not bite. The trained part can reach γ = 1 and R2 allows it.
- Consequence (correct): the engine's transient propagation share < 0 on W₀·Δx_built is **not** certified as an upper
  bound. Only share 0 (R2′ on the whole Δx) is.
- Gaps:
  - **R3 (ReLU backward change, slope ½)** needs (i) a density bound for x_i **conditional on** Δx_i (the empirical
    joint law), since flips need |x_i| ≤ |Δx_i| and Markov alone gives (rms/scale)^{2/3}; and (ii) sup-norm(dy) is
    n^{o(1)}·rms (log factors break O_P(n^u)), or dy independent of the flip set, else slope ¼ via (Reg).
  - **R12 (top-k)** has the same gaps.
  - **(H1) at step 1 is not a rms majorant.** The γ = ½ reading of independent-use sums needs a conditional CLT, an
    extra hypothesis on independence structure, as stated.
  - Everything else (R1, R2, R4 with (Reg), R5, R6, R7 first branch, R8, R10, R11, R13) is SOUND. Lemma N and the
    RMSNorm VJP eigenvalue bound were rechecked.

**L1–L6 (lower-bound sources).** SOUND. L2's AM-GM step was checked. L4 (Euler orthogonality) was checked. L6 holds for
small η only, as labelled.

**Theorem 2 (interval fixed point).** SOUND for lattice data; OPEN parts correctly labelled.

**§3.5 (box vertices refuted).** The toy f(γ) is correct (interior max 1.25 at γ = ¾). "As in a normalised bilinear
score" is not realised in a graph: plausibility only.

**Theorem 3 (R(1) is the upper bound under (M)).** SOUND WITH FIXABLE GAP. (S1) ("every R(1) rule is the majorant of a
sound rule") fails for R(1)'s **per-step** update readings under heavy-ball / β1 > 0 / damped Adam. T3's own §6 shows
`_step_order` reads the current g only. Fix: state Theorem 3 for accumulated changes and everything built from them,
or for R(1) with history-max update readings. Corollaries 3a, 3b (N1–N3) and 3c (under E) are SOUND. 3a needs init
attainment at those arguments, as stated.

**§6 update bounds.** SOUND.
- Adam: Cauchy–Schwarz gives A² = Σa_l²/b_l, uniform in t iff β1² < β2.
- Damped bound: correct.
- Muon: a + bs + cs² ≥ 0.6386 on s ≤ 1.4641; max φ = 1.20237 < 1.21, so [0, 1.21] is invariant and
  φ^K ≤ min(1.2024, a^K σ). Verify 4 confirms.
- Entry rms ≤ ‖U‖_op/√max(m,n): correct.

**Theorem 4 (SGD peak, post-fixed ceiling).** SOUND (trivial given Theorem 1). The engine diagnosis (F₂ = max over the
two brackets is unsound, Model C) is accurate per `peak_gradients`.

---

## Consistency across reports

**(a) T1a small-η vs readout-parity zeros.** No contradiction. Every parity-killed sum has ρ̄_* = 0:
- T1b-L1: the step-1 backward·forward sums.
- T1a-L3.10: preactivation means at θ₁, zero for all η.
- P1: dP at step 2 is O(η).
- T1a Thm 4.8: the norm projection is O(η).

Thm 3.5 says nothing about such sums. Two real defects:
1. Thm 3.5's "independent of k" fails for sums fed by parameters whose init-limit gradient is 0, and these are
   exactly the parity-killed gradients (W_Q / W_K, depth logits, gates, routers).
2. T1a's "(s)" table labels for O(η)-coefficient sums rest on analyticity (polynomial φ) or OPEN 3.4, not on Thm 3.5.

T1a's jet certificate (§11.1) is consistent with both reports: order-0 jets vanish at every k for parity sums, and
higher jets become nonzero at the step where T1b / T1a find alignment.

**(b) T2 "no window ⇒ true = aligned" vs T3's failures.** Consistent: none of T3's models satisfies T2's hypotheses.
- Models B and C have a permanent T1 failure, an infinite window (fresh width-n inputs: ΔM·u_t truly ½ forever).
- Model D violates (NC) / RE-exact at a critical lr (cancellation at the max rule).

T2's "no monotonicity needed" is correct because exact equality τ = U makes every normaliser input exactly R(1), which
is T3's (M) with ℓ = R(1). So T2-Thm 2 is the special case of T3-Thm 3 with (M) supplied by exactness. But windows are
generic in real graphs: the SGD score / depth-logit change at step 2 (T1b C1), preactivation means at step 2 (T1a
L3.10), and the router. So T2-Thm 4 with (M) / N-inert, not Thm 2, is the operative theorem. Both T2 and T3 must also
replace the engine's per-step momentum reading by the history max.

**(c) §5(a) explanations.** T1b, T2 §6 and T1a §7 agree on the main point: a small O(η) constant, not Θ(log n), with
crossover width ∝ η^{−2}. T2 adds a (k−1) accumulation factor and the observation that a slope below −3/2 needs a
negative subleading term. T1b adds that the engine's check uses fresh labels independent of inputs, so the coefficient
may vanish (carried only by batch overlaps).

On §5(b), T1b's L1 + L2 + C1 is a proof under H_sym ∧ H_ind ∧ H_unif, with 2-layer numerics. It **contradicts** the
heuristics of T1a §7 and T2 §6 (layer-0 token orthogonality vs layer-1 common component), which should be withdrawn.
Both layers are n^{−½} at step 1.

**(d) The third-recurrence rules.** They are compatible once indices are harmonised (step k reads θ_{k−1}; T2's j₀(S)
= first step at which both factors of S are nonzero). T2 supplies the shell, γ^L_k(S) = 1 iff k ≥ k_S. T1a / T1b
supply k_S. The single combined rule:

> k_S = max(2, j₀(S), 1 + j_src(S)), and k_S = ∞ under a law symmetry or an exposure deficit, where
> - j_src(S) is the first step at which some gradient building S's trained factor is aligned in the limit (deterministic
>   ρ̄ ≠ 0 for SGD; nonzero in law for scale-invariant optimizers under H_ε, A1);
> - for a **mean-type sum** (LN centring, width / position means of preactivations), "aligned" requires a nonzero-mean
>   source: j_src = first step at which a nonzero-mean update is built (the readout's step-1 update under zero-mean
>   readout init gives k_S = 3);
> - the law symmetries are odd networks (T1a 3.11a), orthogonal inputs with odd φ (3.11b), mean-blind bidirectional
>   attention (T1b CE1) and single-source / single-key softmax supports (D1, exact).
>
> Under H_sym, every backward·forward width sum at θ₀ has zero limit (L1). So under SGD:
> - sums built from step-1 updates whose gradients are such sums (attention scores, depth logits, router logits, scalar
>   gates) have k_S = 3;
> - ordinary ΔW·x / trained-gain sums built from Θ(1)-live weight gradients have k_S = 2, given a nonzero leading
>   η-coefficient (generic for polynomial φ: T1a Cor 3.2, T1b P2).
>
> Under Adam / sign / Muon (H_ε): score / logit changes have k_S = 2 in law (A1), and mean-type sums still have 3.

With this rule, T2's K = max k_S, and Thm 4 gives k* ≤ K + ℓ (H7) whenever (M) holds. T1b's "iff" and its
"a_{j₀} = 0 for every j₀" must be weakened as stated above. T2's table entry "attention scores: δ = 0" must become
δ = 1 under SGD with H_sym.

---

## "Cannot be dropped" examples (plausibility)

- **Valid:**
  - T1a: Ex. 2.4 (NA), Thm 3.11(a)/(b), L3.10, Ex. 3.6 (genericity), N2 (signed permutation).
  - T1b: shared-QK (H_ind), n^{−½} score scale (H_unif), CE1 controls (H_mb), H_ε via the TP reference.
  - T2: product saddle, three-factor saddle (H7), ηλ = 2 oscillation, lr schedule η/k, decay / positive curvature
    (r ≤ 1).
  - T3: Models B, C, D; equal-token difference rows (init attainment); common-mode LN input; spike vectors (Reg).
- **Weak or circular:**
  - T1a (H-scale): "this is T1 itself".
  - T1a monotone φ: gelu gives no explicit zero, only a failed positivity argument.
  - T1a polynomial φ: ReLU shows non-analyticity, not a failure of the dichotomy.
  - T2 (S1): G1's finite configurations are not width-limit failures.
  - T2 window / (M) and T3 §3.5: order-level or toy only, not realised in a network.
  - T3 density hypothesis for ReLU / top-k: no explicit example.
- **Wrong:** T1b's tied-embedding example (see L1 above). It breaks parity only with a final norm (or another
  h-dependent residual Jacobian).

## Passages labelled PROVED that are heuristic or sketches

- T1a Thm 4.4 (one-line Ż sketch).
- T1a 4.4 / 4.8 as η-derivatives for tanh (rest on OPEN 3.4).
- T1a table "(s)" entries for ρ̄_* = 0 sums.
- T1b E(a) "PROVED (structure)".
- T1b P2's C^∞ claim for smooth φ.
- T1b S1 "same proofs".
- T1b R1 tie / router paragraph (partly wrong).
- T1b C1's "Θ(n^{−½})" (only o(1) proved).
- T2 5c "PROVED" (assumes (UC)).
- T2 5b's "zero diagonal" and network J = −Ĥ_C.
- T2 Thm 6 as a statement about networks.
- T3 Model B's "dy independent of x₂" step.
- T3 R3 ReLU slope ½ and R12 as stated.

---

## MUST-FIX

1. **T1a Thm 3.5:** add "every trained part entering S has a live init-limit gradient (no atom for sign)", or drop
   "ρ̄_* independent of k".
2. **T1a Thm 3.1 / Cor 3.2:** parametrise data by input coordinates, not Gram entries (rank-deficient batches). Thm 3.3:
   dichotomy per connected component.
3. **T1a L3.10:** restrict to preactivation means, and to (NA) for sign / Adam. Thm 3.11(b): "no biases, or biases that
   stay 0".
4. **T1a §7** and **T2 §6** layer-0 vs layer-1 explanations: withdraw in favour of T1b C1 / C2. T1a's "CLT at every k"
   for layer 0 contradicts P1.
5. **T1b L1:** correct the tied-embedding claim. Parity survives with a linear residual path or MLP branches (verify 5c
   and this check) and breaks with a final norm (limit ρ ≈ 0.077, measured here).
6. **T1b R1:** the router gradient is a backward·forward width mean, zero at step 1 under H_sym. Deterministic
   selection from step 3, not step 2.
7. **T1b A1:** supply the leave-one-column-out decoupling for the conditional LLN.
8. **T1b §12** and **T2 table:** "iff" → generic "if". The parity zero only at step 1. The SGD score / depth-logit
   change has δ = 1 (window at step 2). Adopt the combined k_S rule above.
9. **T2 Thm 2 / T3 Thm 3:** the engine's per-step update readings (`_step_order`, current g) are not exact / not upper
   bounds under momentum or damped Adam. State both theorems for history-max readings or for accumulated changes only.
10. **T2 Thm 4:** "K ≤ h+2" is wrong (change sums have j₀ ≥ 2, and δ_S ≤ 1 is not proved). Use K = max k_S. Make (M)
    precise (N-inert, or equal substitutes). Weaken (LA) to "bounded away from 0 in probability", to admit A1's random
    limits.
11. **T2 Cor 7.0:** the "iff" needs monotone Φ^T. Thm 7's converse needs Φ^T(x^s) ≤ x^s globally.
12. **T3 Model B:** replace "dy independent of x₂" by the angle argument via the fresh component.
13. **T3 R3 / R12:** add a conditional density hypothesis and sup-norm or independence control of dy.
14. **Relabels:** T2 5c → conditional on (UC). T2 Thm 6 → order-level. T1b S1, E(a), P2-smooth → heuristic. T1b C1 →
    o(1).

## Accepted as established (with the hypotheses as stated or as corrected above)

- **T1a:**
  - existence for SGD ± momentum (TP4) and for Muon under (H-Mu); Ex. 2.4;
  - Thm 3.1 / Cor 3.2 polynomial dichotomy (after the coordinate fix); Thm 3.3 per component;
  - Ex. 3.6, Ex. 3.7, Ex. 6.1, Ex. 6.2; Lemmas 3.8 and 3.9; Thm 3.11(a); 3.11(b) without biases;
  - L3.10 for preactivations; Thm 4.1 / 4.2 formulas; Ex. 4.6; Prop. 4.7.
- **T1b:** L1 (sufficient condition), L2, C1 (o(1) form), C2 conditional refutation, P1, P2 (polynomial φ, component
  of 0), CE1, A1 (after the decoupling fix) including the Muon positivity, D1, K1, R1 margin case.
- **T2:**
  - Thm 1 (with weakened (LA) and (IA) listed); Thm 2 (with history-max readings, as a special case);
  - Lemma 3, Prop 5, Thm 7, Thm 8, Thm 9 (with the noted (ST) addition); Thm 4 (with K = max k_S and N-inert);
  - 5a exact saddle count; Thm 5b finite-dimensional escape; 5b′ symmetric m-factor n^{d(m−2)};
  - the order-level part of 5c; the order-level counterexample of Thm 6.
- **T3:**
  - Models B (with the fix), C (lower bracket matches §2 and the engine) and D: R(1) is not an upper bound, and
    neither is max(R(1), R(½));
  - Lemma 0; Theorem 1 with R1, R2, R2′, R4–R8, R10, R11, R13; L1–L6; Theorem 2 (lattice part);
  - Theorem 3 (accumulated-change form) and Cor. 3a–3c; the Adam, sign, Lion and Muon update bounds (Muon ≤ 1.2024 η,
    any K); Theorem 4 (SGD peak, post-fixed ceiling);
  - the diagnosis that the engine's two-bracket peak and its per-step momentum readings are unsound.
