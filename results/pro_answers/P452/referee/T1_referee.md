# Referee report — P452 T1 (Euler p = 1 for vocabulary cross-entropy)

Answer: `results/pro_answers/P452/T1.md`. Referee scripts: `results/pro_answers/P452/scripts/ref_t1/` (`*.py`, outputs
`*.out`, seeds fixed). I reran the author's `zero_init.py` and `euler_seq.py`: both outputs are byte-identical to the
shipped `.out` files. Every other number the answer quotes was checked against the shipped outputs, and the load-bearing
ones were recomputed by independent code (below).

Overall: the core of T1 is correct. The exact identity, the sequential expansion with its exact Gaussian init term,
the per-position counterexample with its second-order constants, the sign rule of Prop 3.1, the sin overshoot and the
label-smoothing crossing all check out, analytically and numerically. One stated constant is wrong (relu features in
Thm 1.2(c)). Four statements claim more than their proofs give (Thm 3.2(b)'s label, Thm 4.1(c), Prop 4.4(b),
SGD-with-momentum in Thm 1.1), and a few small fixes are listed.

## MUST-FIX

**M1. Thm 1.2(c), relu features: the constant is wrong, and the case is outside the theorem's own hypothesis.**
- (a)'s finite-n formula is ρ₂ = −mean|y₀|/rms(sign y₀). Relu features y = RMSNorm(relu g) have an atom of mass ½ at 0
  (excluded by the hypothesis "Z^{y₀} without atom at 0"). There, rms(sign y₀) → P(Z ≠ 0)^{½} = 1/√2, so
  ρ̄₂ = −(1/√π)/(1/√2) = −√(2/π) = −0.7979, not −1/√π = −0.5642.
- This is the same omitted factor P(Z ≠ 0)^{½} that T1c §2.4 corrected in Thm 4.1.
- `ref_zero_init_relu.py`: n = 10⁶, relu features ρ₂ = −0.7976 (Gaussian features −0.7978).
- Fix: in (a)/(b) write ρ̄ = −E|Z^{y₀}|/(P(Z^{y₀} ≠ 0)^{½}‖Z^{y₀}‖) and state that (b) assumes no atom (at k ≥ 3,
  rows revived from the atom are not handled). Then either drop the relu example from (c) or give −√(2/π) as the k = 2
  value only.

## SHOULD-FIX

**S1. Thm 3.2(b) is labelled PROVED but is conditional.**
- The heading reads "PROVED in two classes", while (b) rests on T1c Thm 3.3's GNA formulation, which P450 §8 lists as
  not re-refereed.
- (b) also needs the CE head inside PA: softmax/log are analytic scalar maps of Moments, and T1c's PA list does not
  name them. The extension is plausible (Thm 3.3's "scalar reads" step only removes zero sets of analytic scalars), but
  the answer asserts it rather than checking it.
- Fix: verdict **CONDITIONAL** for (b), in the table and in the heading.

**S2. Thm 4.1(c) is missing the hypothesis z̄₀ = 0.**
- (c) assumes only ζ̄₀ = 0, but the proof uses χ_{k−1} → ∇ℓ(0) and ⟨∇ℓ(0), T_z⟩ = −D, which need z̄₀ = 0.
- Counter-case: an affine head with a nonzero frozen init bias β₀ has ζ̄₀ = 0 but z̄₀ = β₀. There ∇ℓ(β₀) replaces
  ∇ℓ(0), as Prop 4.4(a)'s own remark states.
- Fix: add z̄₀ = 0 to (c), or write c₁ = ⟨∇ℓ(z̄₀), T_ζ⟩ with D computed at χ(z̄₀).

**S3. Prop 4.4(b) (readout at 1/√n) overclaims "an a.s. nonzero in-law coefficient at every k and t".**
- What is proved:
  - S₀ =_d φ(N(0, I_V)), which is atomless.
  - ρ_k = O_P(n^{−½}), hence (LA) fails at every k and t.
- What is not proved: at k ≥ 2 and fixed t > 0, neither the existence of a limit law for S_{k−1}, nor that this law has
  no atom at 0, is shown.
- What can be shown cheaply: as t → 0, S_{k−1} ⇒ φ(N(0, I)) (from Δz = O_P(t)), so P(|S_{k−1}| ≤ δ) is small at small t.
- Fix: state "CLT-size (not smaller)" only at k = 1 and in the t → 0 sense, and OPEN at fixed (k, t). The engine
  consequence "never read as a zero" then holds at small t only.

**S4. Thm 1.1's statement uses (k−1)D for every optimizer in (H), but SGD with heavy-ball momentum gives C_{k−1}D.**
- C_{k−1} = Σ_{m<k}(1 − β^m)/(1 − β), as the proof of Lemma 1.3′ itself says.
- Fix: put C_{k−1} into the statements of Lemma 1.3′ and Thm 1.1(a)–(c) and Thm 2.1, or exclude momentum SGD there.
- The same applies to Adam without bias correction (T1c §2.3), which the answer does not use.

**S5. Vector loss factors.**
- The given descent identity and NA₀(ii) are stated with scalar loss factors χ_u = ℓ′(f(ξ_u), y_u). With a V-way head,
  χ_u ∈ ℝ^V and the backward rows are Σ_v χ_{u,v}R_v.
- The extension is immediate (each logit is a forward scalar; G stays a finite sum of outer products). It should still
  be said once, with NA₀(ii) restated for the V-way case: at B·T = 1, r = Σ_vχ̊_vR_v is a nondegenerate Gaussian
  because χ̊ ≠ 0.

**S6. Lemma 1.3′ for SGD is the author's extension of a given, not a given.**
- I checked it: the SGD kernel is a Nonlin of the rows with Moment coefficients (Tier 1); it is continuous at t = 0
  with limit G₀; and the finite-n pairing −Σ_pη̂_p‖G^p‖² converges by the Master Theorem at init. The argument is
  complete at the level of the given's own proof.
- Fix: say "extension, proved here" rather than folding it into the given.
- For Muon, the quotient step is the given T1c §2.3 remark (refereed; not in P450 §8's unrefereed list), and the pairing
  computation is correct.
- Positivity can be made uniform:
  - Fact: for (3.4445, −4.7750, 2.0315), q(u) = a + bu + cu² ≥ 0.6386 for every real u (discriminant −5.189). So
    p(s)/s ≥ 0.6386 on all of ℝ∖{0}, not only on (0, 1]. Hence p^{(K)}(s)/s ≥ 0.6386^K, and since Σŝ_i² = 1,
    Σ_iŝ_ip^{(K)}(ŝ_i) ≥ 0.6386^K.
  - This gives D_Muon > 0 in the limit directly. The answer's "p^{(K)} > 0 by induction" only gives finite-n positivity.
  - Recomputed: min_{(0,1]} p^{(K)}(s)/s = 0.7010, 0.8923, 0.7118, 0.8314, 0.6964 for K = 1…5 (`ref_identities.out`).

**S7. Thm 3.2(a): analyticity on all of (0, ∞) needs q_{1,u}(t) = E[φ(h′_u)²] > 0 for every t.**
- The proof says "where q₁ > 0" and then concludes analyticity on (0, ∞).
- The fix is easy: given Y with g ≠ 0, h′ is conditionally Gaussian with variance t²|g|², so it has full support, and
  φ ≢ 0 on an open set gives q₁ > 0. Or state q₁ > 0 as a hypothesis.
- The reliance on R2-D Thm D1 is legitimate:
  - D1 is PROVED and refereed in round 2. It is not in P450 §8's unrefereed list; only Prop D2.2 and others were added
    after the referee.
  - The instance fits class 𝒟: V fresh Gaussians V_v, each with slope λ_v = t and a c-free direction g_v(Y).
  - The readout update is a polynomial prefactor in t.
  - KinksOK holds as in D_analytic §1.3: h′ is atomless given g ≠ 0 or σ_b > 0.

**S8. Thm 1.1 uses T1c Lemmas 1.2–1.4 (steps inside a given's proof) for tightness of Δz/t_n.**
- This is acceptable, since they are refereed P450 material. It also has an alternative: Lemma A, which however covers
  only class 𝓛 (no attention).
- Fix: say which argument covers which class.

**S9. Minor.**
- (a) §4: "S_u(θ₂) at n = 10⁶, t = 0.2: −0.0136 ± 0.0006 (sign)". The three shipped values (−0.01358, −0.01344,
  −0.01464) average to −0.0139 ± 0.0005. The SGD line is right.
- (b) §10's "plain CE never flips loss-factor signs ⇒ P450's sign-χ regime mechanisms cannot occur at any t".
  - True per position.
  - At B·T > 1, sign-type updates read sign(Σ_uχ_{u,v}r_u), whose sign can change with t, so the mechanism is not
    excluded there.
  - Fix: restrict the claim to B·T = 1 or per-position factors.
- (c) Engine note on one-hot data. With a Gaussian readout and a batch whose only positions share a single context with
  a uniform label histogram, the readout gradient Σ_wχ_{0,w} ⊗ y_A is O_P(n^{−½}). That case violates NA₀(ii) and is an
  in-law cell (T1c's NA₀(ii) example). The answer's zero-init realisation avoids it; the (A, A, B) batch with a Gaussian
  readout is fine because y_B dominates.
- (d) Thm 1.2(a): "2 ∈ K_S for every t > 0" includes Adam with ε > 0 without H_ε. This is true (each row term keeps
  its sign, and the limit stays nonzero for any ε̃), but should say so.

## OK (checked)

**E1 and the other exact identities.**
- E1: ⟨softmax(z) − e_ℓ, z⟩ = E_pz − z_ℓ. Also −log p_ℓ + Σp log p = (LSE − z_ℓ) + (E_pz − LSE) = E_pz − z_ℓ.
- So S = CE − H = (CE − log V) + KL(p‖U).
- sympy gives an exact zero difference at V = 4. A random test over 2·10⁴ draws (V ≤ 40) gives max error 1.8e−14.
- Consequence worth adding: S ≥ L − log V always.
  - The converse sign rule needs Prop 3.1's symmetry: z = (0.259, 0.489, −1.935), ℓ = 0 gives S = +0.0193 while
    L − log V = −0.2354 (`ref_identities.out`).
- E2, E3, E6: correct.
- E4 and E5 constants are valid. Worst observed ratio to the stated bound: 0.41 (E4), 0.25 (E5).

**Thm 1.1(a), the sequential expansion. Correct, and sequential in the proper sense.**
- Step 1: S_{k−1} − S₀ = [L_{k−1} − L₀] + E with |E| ≤ |z₀||Δz| + 1.5|Δz|² (E4).
  - L_{k−1} − L₀ = −(k−1)t_nD + o_P(t_n) for every t_n ↓ 0, by the given descent identity.
  - Δz/t_n is tight along every sequence.
  - |z₀| = O_P(n^{−½}) does not depend on t.
  - So E = O_P(t_nn^{−½} + t_n²) = o_P(t_n) along every sequence, with no condition on √n t_n.
- Step 2: S₀ = ⟨χ̊, z₀⟩ + O_P(n⁻¹) by E5.
- Step 3, the exact init law: given y₀, with ‖y₀‖² = n exactly (gainless RMSNorm, ε_norm = 0), z₀ ~ N(0, σ²I_V/n).
  So √n⟨χ̊, z₀⟩ ~ N(0, σ²(V−1)/V) exactly, with ‖χ̊‖² = (V−1)/V and ‖χ̊‖₁ = 2(V−1)/V.
- "Uniformity in t_n ↓ 0": none is claimed and none is needed. The statement is "for every sequence", which is exactly
  what the descent identity and the quotient lemmas supply. The two regimes (√n t_n → ∞, √n t_n → c) and the "iff"
  follow by Slutsky.
- (b) follows by Lemma 1.5(ii) applied to (S_{k−1} − S₀)/t.
- Independent check `ref_seq.py`:
  - Model: input layer, tanh, RMSNorm, Gaussian V = 5 readout, sign, t_n = c/√n.
  - Prediction: √nS₁ has mean −cD_n and std 0.8944.
  - n = 16000, 300 seeds: mean −2.565 vs −2.600 at c = 1, and −7.648 vs −7.799 at c = 3, with std 0.92 and 0.90.
  - n = 4000: the mean offset halves from n = 4000 to 16000, consistent with the O(√n t²) = O(c²/√n) remainder.

**Prop 3.1, sign s̄ = sign(L̄ − log V). Correct.**
- Permutations P of the rows v ≠ ℓ preserve the readout law and commute with every optimizer, NS_K included:
  NS_K(PM) = P NS_K(M) for orthogonal P.
- So a deterministic z̄ has the form αe_ℓ + β**1**.
- E6 then gives s̄ = −(1 − p̄_ℓ)m̄ and L̄ − log V = log((1 + (V−1)e^{−m̄})/V). Both are negative iff m̄ > 0.
- 5000 random symmetric z gave 0 mismatches.

**Prop 2.2, the per-position counterexample. Every constant recomputed independently.**
- Setup: V = 2, labels (1, 2, 2), K_{uu′} = K_{uu″} = ½, K_{u′u″} = ¼. Then a = (−½, ½, ½), Ka = (0, 3/8, 3/8), and
  aᵀKa = 3/8. The condition (Ka)_u = 0 ⟺ K_{uu′} + K_{uu″} = 1 holds.
- Step-1 first-order coefficients: c = (0, −½√(3/π), −½√(3/π)) = (0, −0.48860, −0.48860) for sign, and
  (0, −3/8, −3/8) for SGD. Both are matched by numerical differentiation of the limit recursion.
- The Gaussian identity E[Y sign W] = √(2/π)Cov(Y, W)/sd W was checked by Monte Carlo with 4·10⁶ samples
  (0.4886 vs 0.4886). It also follows from regression and needs no citation.
- z̄_{u,1} ≡ 0 for every t, for all five optimizers:
  - sign, Adam and Lion coincide with sign at step 1;
  - Muon's G is rank one because the V = 2 rows are negatives;
  - SGD is linear in χ̊.
- Second order:
  - Sign: margin 2bt with b = √(3/(4π)); δ = ½tanh(bt); (Ka^{(1)})_u = −δ; Δz̄_{u,1} = t²/π + O(t³). So
    s̄_{u,3} = −t²/π + O(t³). The sign is negative: position u's label logit rises at step 2.
  - SGD: margin 3t/4, δ = 3t/16, s̄_{u,3} = −3t²/16.
  - Richardson extrapolation of the limit recursion gives −0.318314 (target −1/π = −0.318310) and −0.187502 (target
    −0.1875).
- One-hot realisation (zero-init readout, contexts (A, A, B), tanh hidden layer):
  - √nS_u(θ₁) stays O(1) for n = 10³ to 1.6·10⁴, and ρ_u → 0 (|ρ_u| ≤ 0.015 at n = 1.6·10⁴);
  - ρ_{u″} ≈ −0.885 (`ref_per_position.out`).
- Thm 2.1, Prop 2.3 and Cor 2.4: correct. c_u(I) < 0 and analyticity on the connected open 𝒦 hold. The zero-set-null
  fact is standard; it is flagged as quoted from memory (Mityagin), which is fine.

**Thm 1.2(a), (b) for atomless features.**
- k = 2: by E2, R₁ᵀχ₁ = −tη̂ sign(y₀)‖χ₁‖₁ exactly. SGD and Muon give dy ∝ −y₀, so ρ₂ = −1 at every n.
- k ≥ 3: the good-row / bad-row argument is complete. Adam's ratio bound q ∈ [r⁻², r²] is right, and hidden-tensor
  ε damping is irrelevant because |Q| ≤ C_Q bounds the hidden moves.
- The author's `zero_init.out` was rerun and reproduces exactly.

**Ex 3.3, sin overshoot. Exact.**
- sin(h − tη̂s) = sin h cos tη̂ − s cos h sin tη̂ for s = ±1, and the cross term in r̄² vanishes.
- E|cos Z| = 0.69402999884 by mpmath.
- Independent Monte Carlo of the limit (4·10⁶ samples): S₂ = −0.31472, −0.47419, −0.49672, −0.10254, 0.00056, 0.58106,
  0.21738 at t = 0.5, 1, 2, 3, π, 4, 6. These agree with the answer's −0.314439, −0.474110, −0.496741, −0.103053, 0,
  0.580860, 0.217928 to Monte Carlo error.
- x₁ = (−1)^jx₀ holds at t = jπ to 1e−15.

**Thm 4.1(a), (b), (d) and the instances.**
- (a): S = ⟨χ, D_yZ·y⟩ by the chain rule.
- (AH₁) for the tanh soft-cap: e = c(u sech²u − tanh u) = −(2/3)cu³ + O(u⁵), so ω(r) ≤ Cr².
- (d): e = −β, ⟨∇ℓ(0), T_β⟩ = −η̂_βd_β, so c₁ = −D + η̂_βd_β. The bias-only necessity example is correct: S → 0 at
  every t, so K_S = ∅ although D > 0.
- Label smoothing: ∇ℓ_q(0) = (1 − ε)χ̊, giving D scaled by (1 − ε) for sign-type and (1 − ε)² for SGD.
  - The crossing is c* = ½log((V−1)q_ℓ/(1 − q_ℓ)): 1.914321 at V = 5, ε = 0.1, with p_ℓ − q_ℓ = −3e−16 there.
- z-loss: ∇ℓ(0) = χ̊ + (2λ log V/V)**1**.
- RMSNorm gain: ⟨x̂, ∇_{x̂}ℓ⟩ = ⟨y, ∇_yℓ⟩.
- Prop 4.4(a): ∇φ = χ + (diag p − ppᵀ)z, so the level-1 term is ⟨χ(z̄₀), T_z⟩ + Cov_p(z̄₀, T_z).
- Tied embeddings: a_τ = σ_E; φ(ae_τ) = ap_τ > 0 if τ ≠ ℓ, and −a(1 − p_ℓ) < 0 if τ = ℓ.

**Item 5.**
- |⟨χ, z⟩| ≤ ‖χ‖₁‖z‖_∞ ≤ 2‖z‖_∞.
- The init law N(0, σ²(1 − 1/V)/n) is exact.
- In the zero-init proof, every constant is V-free: ‖χ‖₁ ≤ 2, the ratio bound is uniform in v, and Lemma A's backward
  bound uses ‖χ‖₁. Adam needs H_ε^V, which the answer states.
- ρ_V = −2√(V−1)/V (sign) vs −1 (SGD): correct.
- The Gaussian-readout case with trained hidden layers is honestly OPEN.

**Lemma A.** The norm induction is correct: the RMSNorm bound 2rms(a − b)/rms(a), and ‖ΔW‖_op ≤ ‖ΔW‖_F ≤ tη̂C_Q with
C_Q = Σa_l/√b_l as in T1c Lemma 1.1. Bai–Yin / Davidson–Szarek is flagged as quoted from memory; the 2σ edge is the
correct value.

**Use of givens and the P450 provenance.**
- T1c Lemmas 1.2–1.5 and the Muon remark are refereed.
- R2-D Thm D1 is refereed and PROVED.
- Lemma 3.9 (C2) and CE-3a are cited correctly.
- The Euler p = 1 argument of R2-C §3.1 (unrefereed per P450 §8) is not used; the answer replaces it, correctly.

**Literature quoted from memory.** Bai–Yin / Davidson–Szarek and Mityagin 2015 are flagged. The Mathlib Gaussian API
name is flagged "not checked". There are no Lean declaration names to verify. No unflagged literature claims were found.

## Corrected verdicts

| # | Item | Corrected verdict |
|---|---|---|
| 1 | B·T = 1 | **PROVED** as stated: exact identity, sequential expansion with the exact N(0, σ²(V−1)/V) init term, fixed-t level-1 coefficient. Fixes: C_{k−1} for momentum SGD (S4); state the vector-χ extension (S5). Zero-init Thm 1.2 **PROVED** for atomless Z^{y₀}; the relu constant is wrong (M1): it is −√(2/π) at k = 2, not −1/√π. |
| 2 | Per position | **PROVED** (Thm 2.1); **REFUTED** "always nonzero" (Prop 2.2, constants −1/π and −3/16 confirmed); generic nonvanishing **PROVED** in the readout-only Gaussian class. |
| 3 | Fixed t | Prop 3.1 **PROVED**. Thm 3.2(a) **PROVED** (add q₁ > 0, S7). Thm 3.2(b) **CONDITIONAL** on T1c Thm 3.3's GNA and on CE ∈ PA (S1). Ex 3.3 **PROVED**. B·T = 1 ≡ 0 component **OPEN**. |
| 4 | Head maps | Thm 4.1(a), (b), (d) and the instances **PROVED**. (c) **PROVED** once z̄₀ = 0 is added (S2). Prop 4.4(a) **PROVED**. Prop 4.4(b): ρ = O_P(n^{−½}) **PROVED**. The atomless in-law coefficient is **PROVED** only at init and as t → 0, and is **OPEN** at fixed (k ≥ 2, t) (S3). |
| 5 | V = n^c | (a)–(d) **PROVED**; Gaussian readout with trained hidden layers **OPEN**. |
