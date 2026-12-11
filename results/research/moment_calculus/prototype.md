# moment_calculus prototype: Gaussian moments of piecewise polynomials, decided by computation

Status: PROVED (builds, no sorry, no native_decide). Files (source of truth, copied to the untracked
formal/TensorEngine/MomentProto/ to build): `prototype/Core/Moment.lean` (113 lines, Lean core only),
`prototype/Proofs/Moment.lean` (415), `prototype/Proofs/MomentInstances.lean` (186), `prototype/Proofs/MomentAxioms.lean` (18).
Line counts: `wc -l prototype/Core/Moment.lean prototype/Proofs/*.lean`.

## Build (real output)
`cd /home/user/Tensor-Engine; PATH=$HOME/.elan/bin:$PATH LEAN_NUM_THREADS=4 flock .../lean.lock python tools/lean_cache.py build TensorEngine.MomentProto.Proofs.MomentInstances`
final lines: `✔ [3215/3215] Built TensorEngine.MomentProto.Proofs.MomentInstances (3.6s)` / `Build completed successfully (3215 jobs).`
Axiom build (`...Proofs.MomentAxioms`): `Build completed successfully (3216 jobs).` Each of `sound, integral_denote, hmono_moment, sem_eq,
act_relu_forward_gaussian, act_abs_forward_gaussian, act_leaky_relu_forward_gaussian, shift_gaussian_moments, act_backward_lower_relu,
gaussian_abs, step_atoms_abs, step_atoms_sq, step_atoms_sign, gaussian_max_zero` prints `depends on axioms: [propext, Classical.choice, Quot.sound]`.
Note: `lean_cache.py build` finishes the Lean build, then lingers in its upload phase (I killed my own lingering processes by pid).

## The decider (Core/Moment.lean, executable, Lean core only)
Family `Term`: var, const q, relu, abs, leaky s (s : ℚ), reluD (1{z>0}), sign, add, mul, neg, pow n. `Term.norm : Term → PW` with
`PW = {pos, minus : List ℚ, at0 : ℚ}` (p₊, p₋, value at 0); polynomial ops `Poly.add/scale/mul/flip/trim` on rational lists.
```lean
def dd : Nat → Nat | 0 => 1 | 1 => 1 | k + 2 => (k + 1) * dd k          -- (k-1)!!
def momList (j : Nat) : Poly → Poly
  | [] => [] | a :: q => (a * dd j * (if j % 2 = 0 then 1 / 2 else 1)) :: momList (j + 1) q
def PW.moments (w : PW) : List Rat := momList 0 (Poly.trim (w.pos.add w.minus.flip))   -- q(z) = p₊(z) + p₋(−z)
def PW.mid (w : PW) : Bool := w.at0 * 2 == w.pos.headD 0 + w.minus.headD 0
def moments (t : Term) : List Rat := t.norm.moments
```
Normal form: E f(Z) = Σ_k m_k τ^k κ_k, τ = √v, κ_k = 1 (k even), 1/√(2π) (k odd), i.e. A(τ) + B(τ)/√(2π) with A = even-k part, B = odd-k part.
Derivation: E[Z^k 1{Z>0}] = τ^k (k−1)!! · (1/2 | 1/√(2π)), and the negative half-line reflects to z>0 by symmetry (p₋(−z)).

## Soundness theorem (Proofs/Moment.lean, PROVED)
```lean
theorem sound (t : Term) (v : NNReal) (h : v ≠ 0 ∨ t.norm.mid = true) :
    ∫ z, sem t z ∂(gaussianReal 0 v) = momVal (Real.sqrt v) 0 (moments t)
```
`sem` is the real meaning (relu = max z 0, abs = |z|, leaky s = if 0<z then z else z*s, reluD = if 0<z then 1 else 0, sign = Real.sign, ...).
Pieces, all PROVED: `sem_eq` (reflection: sem t z = denote t.norm z at every z incl. 0), `hmono_moment` (E[Z^k 1{Z>0}] = √v^k·(k−1)!!·(1/2 | (√(2π))⁻¹),
from Mathlib `integral_rpow_mul_exp_neg_mul_rpow` + `Real.Gamma_add_one`, `Real.Gamma_one_half_eq`, base cases k=0,1, two-step recursion),
`half` (integrable + integral of z^k·p(z)·1{z>0}), `integral_denote`, `integrable_sem`. At v = 0 (Dirac) the hypothesis `mid` (value at 0 = limit value) is needed and checked by `decide +kernel`.
Limits, honest: one variable, centred Gaussian, coefficients in ℚ; v is any NNReal but a real parameter inside a term (e.g. leaky slope s : ℝ) is not a coefficient: such claims need linearity in the parameter (done by hand below, two decided terms).

## Instances certified (each statement is the exact Lean text of the claim's conjunct; `example (h : claim) : text := h.…` / `⟨…⟩` checks in MomentInstances.lean show it is that conjunct)
| claim | conjunct | Generated path:line | instance theorem | decided normal form |
|---|---|---|---|---|
| act_relu_forward | ∫ relu² = v/2 | Generated/Elementwise.lean:34 | act_relu_forward_gaussian | [0,0,1/2] |
| act_abs_forward | ∫ absAct² = v·1 | Elementwise.lean:104 | act_abs_forward_gaussian | [0,0,1] |
| act_leaky_relu_forward | ∫ leakyRelu s ² = v(1/2+s²/2), every real s | Elementwise.lean:117-118 | act_leaky_relu_forward_gaussian | two terms relu², (relu−z)², each [0,0,1/2]; leaky² = relu² + s²(relu z − z)² by hand |
| shift_gaussian_moments (whole claim) | ∫u² = τ², ∫\|u\|³ = 2√(2/π)τ³ | Generated/ShiftExp.lean:24-28 | shift_gaussian_moments : shift_gaussian_moments_identity | [0,0,1], [0,0,0,4] |
| act_backward_lower | ∫ (reluVjp 1 z)² = 1/2, v≠0 | Generated/ActLower.lean:57 | act_backward_lower_relu | [1/2] |
| act_homogeneous_mean | ∫\|z\| = 2√(v/(2π)) | ActLower.lean:215 | gaussian_abs | [0,2] |
| step_gaussian_atoms | ∫\|z\| = √(2/π)√v (v≠0); ∫z² = v; ∫ z·sign z = √(2/π)√v (v≠0) | Generated/StepConstants.lean:15,16,17 | step_atoms_abs / _sq / _sign | [0,2], [0,0,1], [0,2] |
| (spot check, not a claim conjunct) | ∫ max v 0 ∂N(0,1) = 1/√(2π) | TP4bDich.lean:203 uses the constant | gaussian_max_zero | [0,1] |
Not certified (outside the family): relu6/clipped (ActLower.lean:148,154, Coefficients.lean:79: three pieces), tanh/silu/sigmoid/gelu, anything with exp/erf (the family has no exponentials; extending needs a different term algebra);
`sign z ^2 = 1` a.e. (step_gaussian_atoms 4th conjunct) is not an integral; Blocks/CLT/Universality integrals are of free functions `act`.
Pattern of each proof: `hr : ∀ z, op z = sem t z` (simp), `rw [sound _ v (Or.inr (by decide +kernel))]`, `moments t = [..] := by decide +kernel`, `simp [momVal, κ]`.

## Bespoke proofs these would replace (formal/TensorEngine; counts by `grep -rnw <name> --include=*.lean .` excluding MomentProto)
Only the claim-proof conjunct is cleanly replaceable; most helper lemmas have other users and stay (CONJECTURE that rewiring those users through `sound` is possible; not done).
- act_relu_forward: conjunct `gaussian_relu_sq` use at Proofs/ElementwiseClaims.lean:53; `gaussian_relu_sq` (Proofs/ElementwiseBasic.lean:267-289) has 20 occurrences (AbsInt, TP4, DepthRay, …) so it stays; `relu_sq_add` (248-252) used 6x, stays.
- act_abs_forward: Proofs/ElementwiseClaims.lean:57-59 (`integral_sq_gaussianReal_zero`, ElementwiseBasic.lean:239, 56 uses: stays).
- act_leaky_relu_forward: moment half of Proofs/ElementwiseClaims.lean:61-109 (roughly lines 77-109: hpair, integrability, symmetry, linarith; the homogeneity and the s²z² ≤ φ² ≤ z² conjuncts stay).
- shift_gaussian_moments: Proofs/ShiftExp.lean:12-15 (4 lines). Helpers `ShiftExp.integral_abs_cube_gaussianReal` (Proofs/ShiftExp/Gaussian.lean:9-61, 3 occurrences) and `integral_sq_gaussianReal_scale` (63-68, 3 occurrences) are also used at ShiftExp/Expectation.lean:99, so they become unused only if that site is rewired.
- act_backward_lower relu conjunct: Proofs/ActLower.lean:73 via `ActLower.gauss_reluVjp_sq` (Proofs/ActLower/Gaussian.lean:406-426); that theorem has 8 occurrences (Activation.lean:162, Training/Limit.lean:257, MlpInit.lean:59, Brackets.lean:157, ActLower.lean:73,91), so it stays unless those are rewired.
- act_homogeneous_mean conjunct 3: Proofs/ActLower.lean:226 uses `ActLower.integral_abs_gauss` (Proofs/ActLower/HomMean.lean:88-103), which has exactly 1 use (grep count 1 outside its definition): removable, ~16 lines. (`Updates.integral_abs_gaussianReal`, UpdatesBasic.lean:54, has 11 uses: stays.)
- step_gaussian_atoms: Proofs/StepConstants.lean:23-28 (first three conjuncts; the 4th, lines 29-33, stays); `Updates.mul_real_sign` has other users (Gain.lean:28,139), stays.
Net PROVED line effect today: replaces ~10 claim-proof lines + removes ~16 (integral_abs_gauss); the rest is a rewiring task. Code cost: 113 + 415 lines once, then each instance is ~8 lines (see MomentInstances.lean).

## Findings / caveats
- QUOTED: Mathlib `integral_rpow_mul_exp_neg_mul_rpow` (Mathlib/MeasureTheory/Integral/Gamma.lean:25-ff) gives ∫₀^∞ x^q e^{-b x^p}; the recursion/double factorial is proved here, not assumed.
- PROVED: no `Lean.ofReduceBool`; `decide +kernel` on `List ℚ` equalities works (Rat arithmetic reduces in the kernel).
- The verified-core style (compiling Core/Moment.lean into the native library, the Lean-vs-torch differential spot checks) was not done; this prototype is the Lean-side decider + soundness only.
- CONJECTURE: extending Term with a parameter ring ℚ[s] (so the leaky claim needs no hand step) and with exp·polynomial pieces (silu/gelu-type brackets need erf, not covered) is straightforward only for the first.
