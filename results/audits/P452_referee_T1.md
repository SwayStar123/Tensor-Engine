# Independent referee: P452 T1 (Euler p = 1 for vocabulary cross-entropy)

Read: `P452/T1.md`, `T1_v1.md`, `referee/T1_referee.md`, `P452.md` (T1 rows, §5), prompt §3.1 / §4 T1, spec
`results/specs/p450_followups.md` (task 5, §A4). Nothing was run. All checks below are by hand. Givens (T1c Thm 1,
Lemmas 1.2–1.5, the descent identity, R2-D Thm D1) were taken as refereed and not re-proved.

## Verdicts per sub-item

| Item | Verdict |
|---|---|
| Lemma E (E1–E7) | CONFIRMED. E4: the difference is ⟨χ(z′)−χ(z), z⟩ + ⟨χ(z′)−χ(z), Δ⟩ − R, with χ 1-Lipschitz. E5 holds (|z|² already suffices). E7 point: I get S = +0.0189, ℓ − log 3 = −0.2357. |
| Vector Euler S_u = ⟨χ_u, z_u⟩ = φ(z_u) | CONFIRMED. Needs y_u to feed only ℓ_u (true for the final norm of a causal LM). |
| Lemma 1.3′ (descent, all optimizers) | CONFIRMED for sign / Adam / Lion (given) and Muon. q(u) = 3.4445 − 4.775u + 2.0315u² has discriminant −5.189 and minimum 0.6386, so p^{(K)}(s)/s ≥ 0.6386^K on ℝ∖0. **GAP (minor):** C_{k−1} = Σ_{m<k}(1−β^m)/(1−β) is heavy-ball only. PyTorch dampening (c₁ = 1, c_m = βc_{m−1} + 1 − d) and Nesterov (c_m = 1 + β(1−β^m)/(1−β)) differ. Fix: C_{k−1} = Σ_{m<k}c_m, where c_m is the transform's step-m multiplier on a constant history. |
| Vector-χ extension of the givens (§1) | **GAP (moderate, unchecked):** "the proofs carry over verbatim" is asserted, not checked against T1c's NA₀ / (L) formulation. It is plausible (each logit is a forward scalar). It needs one check against T1c's text before the engine cites it as proved. |
| Thm 1.1(a) sequential | CONFIRMED. E = O_P(t_n n^{−½} + t_n²) is o_P(t_n) along every sequence. The "iff √n t_n → ∞" is right: along a subsequence with √n t_n → c < ∞, ρ/t_n is non-degenerate (c > 0) or diverges (c = 0). Exact law: z₀ given y₀ is N(0, σ²‖y₀‖²/n² · I), so the law is exact only if ‖y₀‖² = n, i.e. ε_norm = 0 **and** init gain ≡ 1 (or no gain). Otherwise it is a variance mixture, Gaussian only asymptotically. |
| Thm 1.1(b), (c) fixed t | CONFIRMED. Lemma 1.5(ii) applies to (S_{k−1} − S₀)/t, whose sequential limit needs no √n t condition. t₀(k) is not uniform in k. |
| Lemma A | CONFIRMED. The normaliser bound 2 rms(a−b)/rms(a) and ‖ΔW‖_op ≤ ‖ΔW‖_F ≤ tη̂C_Q are correct. Class 𝓛 excludes attention. |
| Thm 1.2(a) zero-init, k = 2 | CONFIRMED, exact at every n and t. Checked: R₁ᵀχ₁ = −tη̂ sign(y₀)‖χ₁‖₁ and ⟨χ̊, χ₁⟩ = 1 − p_ℓ > 0. Relu: m₁ = 1/√π, π₀ = ½, so ρ̄₂ = −√(2/π). Hidden premise: y₁ = y₀ needs no weight decay and no non-readout loss term (stated nowhere). |
| Thm 1.2(b) k ≥ 3 | CONFIRMED, with hypotheses B·T = 1, upstream in 𝓛 (**no attention**), atomless Z^{y₀}. The Adam ratio [r⁻²(1 − ε/g_min), r²] checks. |
| Thm 2.1 per position | CONFIRMED (fixed batch, Gaussian readout, (H)). Init covariance σ²⟨χ̊_u, χ̊_{u′}⟩⟨y_u, y_{u′}⟩/n checked. Σ_u c_u = −D. |
| Prop 2.2 counterexample | CONFIRMED by hand. Ka = (0, 3/8, 3/8), aᵀKa = 3/8. c_{u′} = −√(2/π)√(3/8) = −0.48860 (sign), −3/8 (SGD). Step-2 (Ka^{(1)})_u = −δ with δ = ½ tanh(bt). Δz̄_{u,1} = t²/π (sign), 3t²/16 (SGD). So s̄_{u,3} = −t²/π, −3t²/16. |
| One-hot realisation | CONFIRMED. A's gradients cancel exactly. The E_A ↦ −E_A symmetry with odd bias-free F gives limit 0. The denominator is |⟨sign χ̊_{u″}, χ̊_u⟩| = 1 > 0. |
| Prop 2.3, Cor 2.4 | CONFIRMED in their class: readout-only training, frozen features, a Gram law with a density. The sign-coherence argument checks. |
| Prop 3.1 sign rule | CONFIRMED (row-permutation equivariance and E6). |
| Thm 3.2(a) | CONFIRMED given R2-D D1. q₁ > 0 is argued correctly. Thm 3.2(b): CONDITIONAL; I agree. |
| Ex 3.3 sin overshoot | CONFIRMED by hand. sin(h − as) = sin h cos a − sign(G)\|cos h\| sin a. E[R_v sign G] = √(2/π)χ̊_v/‖χ̊‖. The cross term vanishes, and r̄ > 0. Zero iff sin(tη̂) = 0. |
| Thm 4.1(a)–(d), instances | CONFIRMED. Soft-cap e = −(2/3)cu³. Label smoothing gives ∇ℓ_q(0) = (1−ε)χ̊. Crossing c* = ½ ln 46 = 1.9143 (V = 5, ε = 0.1). z-loss gradient (2λ log V/V)1. Gain: ⟨x̂, g⊙dy⟩ = ⟨y, dy⟩. (d): T_e = −T_β. |
| "(AH₁) necessary / the formula c₁ = −D needs it" (T1 §6.1, P452 table) | **GAP (mark overclaims).** The bias example shows only that (AH₁) cannot simply be dropped. Not necessary: take z = Ry/n + A₀y′/n with A₀, y′ frozen. Then e = −A₀y′/n violates (AH₁) (it does not shrink with z), yet T_e = 0, so c₁ = −D by (c). Not necessary for K_S either: (d) with any other live tensor keeps c₁ ≠ 0. Relabel as "sufficient; not removable in general". |
| Prop 4.4(a), (b); §6.4 tied | CONFIRMED as revised. φ is analytic and nonconstant, so φ(N(0, I)) is atomless. ρ = S/(√n rms(Rᵀχ)) = O_P(n^{−½}). The fixed-(k ≥ 2, t) law is OPEN; I agree. |
| Prop 5.1 (V = n^c) | CONFIRMED. ρ_V = −‖χ̊‖₁/(√V‖χ̊‖₂) = −2√(V−1)/V. (c) inherits Thm 1.2's hypotheses (B·T = 1, 𝓛, atomless for k ≥ 3). |
| P452.md table: "c_u ≠ 0 per position \| necessary" | **WRONG (counterexample below).** T1.md itself is correct (§8: "c_u = 0 ⇒ undetermined, never ∅"). Only the synthesis mark is wrong. |
| "(E7) exchangeability necessary" mark | **GAP (minor).** The witness is an arbitrary logit vector, not a trained limit. It shows only that the argument needs symmetry. |

## Counterexample to "c_u ≠ 0 is necessary for 2 ∈ K_{S_u}"

Setup:
- V = 3, four positions u, u′, u″, u‴ with labels 1, 2, 2, 3.
- Frozen features with limit Gram K: K_{u,w} = 2/3 for w ≠ u, and K = ½ among u′, u″, u‴. K is PD: Schur complement 1 − (4/9)(3/2) = 1/3.
- Gaussian readout, readout-only SGD with η̂_R = 1.

Computation:
- ⟨χ̊_u, χ̊_w⟩ = −1/3 for different labels, so c_u ∝ −(2/3 − 3·(2/9)) = 0.
- The step-1 logit change is exact and linear in t: z̄_{u,1}(t) = t w, with w = −Σ_w χ̊_w K_{uw} = (0, 1/3, −1/3) ≠ 0.
- Hence s̄_{u,2}(t) = φ(tw) = (2t/3) sinh(t/3)/(1 + 2cosh(t/3)) = 2t²/27 + O(t⁴) > 0 for **every** t > 0.
- The denominator stays positive (σ|χ_u| > 0).

So 2 ∈ K_{S_u} with c_u = 0. General mechanism: φ(z) = ⟨χ̊, z⟩ + Var_U(z) + O(|z|³). When V ≥ 3 and c_u = 0, the second-order term is positive unless the change z̄_{u,1} lies in ℝ1. For V = 2, w ⊥ 1 forces w = 0, which is why Prop 2.2 is dead.

Related, unflagged in T1: in the readout-only k = 2 class at B·T > 1, put g(t) = E_{p(tw)}w − w_ℓ. Its derivative is Var_{p(tw)}(w) ≥ 0, so g is increasing.
- If ⟨χ̊_u, w⟩ < 0 and w_ℓ < max_v w_v, then s̄_{u,2}(t) = t·g(t) changes sign at a finite t*. That is a fixed-t zero per position, with plain CE.
- At B·T = 1 this cannot happen: w_ℓ is the maximum (consistent with Prop 3.1).

## Corrected statements the engine may rely on (fixed batch throughout)

**C1 (exact).** If z_u = A·y_u is linear in y_u (gain and tied embeddings allowed) and y_u feeds only ℓ_u, then RMSNorm's sum satisfies S_u = ⟨y_u, dy_u⟩ = φ(z_u) = CE_u − H(p_u), at every n and θ. For a general differentiable head, S_u = ⟨∇ℓ(z_u), D_yZ·y_u⟩. Degrees compose from y to the **vector** z, never to the scalar loss.

**C2 (B·T = 1).**
- Hypotheses:
  - optimizer: sign, Adam (bias-corrected, H_ε, β₂ > 0 unless β₁ = 0), Lion, Muon (NS+), or SGD with momentum; **no weight decay**;
  - Tier 1, NA₀, (L), NA_t;
  - iid readout with mean 0 and variance σ², independent of y₀ (untied), V fixed;
  - the vector-χ extension (pending its check).
- Conclusion: for each finite k ≥ 2 there is t₀(k) > 0 with k ∈ K_S on (0, t₀(k)), and ρ̄_k(t) = −C_{k−1}Dt/(σ‖χ̊‖) + o(t), with C_{k−1} = Σ_{m<k}c_m.
- Statement mode: n → ∞ first. Sequential only if √n t_n → ∞.
- Exact init term N(0, σ²(V−1)/(Vn)): only for a Gaussian readout with ε_norm = 0 and gain ≡ 1 at init.

**C3 (B·T > 1, per position).**
- Hypotheses: as C2, with a Gaussian readout.
- If c_u ≠ 0, then k ∈ K_{S_u} on (0, t₀(k, u)). Here c_u = −Σ_p η̂_p E[G₀^{p,u}Φ_p(G₀^p)] is summed over **every** trained tensor, from init-limit laws.
- If c_u = 0: undetermined.
- K_{S_u} = ∅ only from a structural certificate: zero-init readout, odd bias-free F, and a repeated context with a uniform label histogram. Any other symmetry needs its own proof.
- No t₀ uniform in k or in B·T.

**C4 (zero-init readout, B·T = 1, no weight decay).**
- k = 2 ∈ K_S at every t > 0, for any upstream architecture. Exact: ρ₂ = −mean|y₀|/rms(sign y₀) (sign-type), −1 (SGD, Muon); needs P(Z^{y₀} ≠ 0) > 0.
- k ≥ 3: at small t only, upstream in 𝓛 (no attention), Z^{y₀} atomless.
- Uniform in V = n^c (Adam under H_ε^V).

**C5 (heads).**
- (AH₁) heads (tanh soft-cap): C2 / C3 verbatim.
- Trained logit bias with β₀ = 0: c₁ = −Σ_{p≠β}η̂_pd_p. If the bias is the only live tensor: K_S = ∅ at every t (certified).
- Frozen nonzero logit bias: χ(β₀) replaces χ̊.
- Label smoothing and z-loss: C2 with ∇ℓ(0), at small t only.
- Readout at 1/√n: (LA) fails at every k and t.
- Tied embeddings with a single-token context: level 0, sign set by τ = ℓ.

## What the engine must NOT rely on

1. **Spec rule 4 ("p = 1 gives K_S ⊇ {2, …}; B > 1 via Σχ_u f_u") per position.** Only the batch total Σ_u S_u descends. RMSNorm reads S_u, which can be dead (Prop 2.2). Per position use C3.
2. **c_u = 0 ⇒ k ∉ K_{S_u}** (counterexample above), and the synthesis mark "c_u ≠ 0 necessary".
3. **The Gaussian-column formula of T1 §8 / P452 §5 as c_u.** It is the readout tensor's term only, and it needs jointly Gaussian limit features. Upstream terms are products of backward and forward rows with no sign guarantee. Certifying c_u ≠ 0 from the readout term alone is unsound.
4. **Prop 2.3 genericity on one-hot LM data.** The Gram is atomic, and zeros occur with positive probability.
5. **Thm 1.2 per position at B·T > 1, or at k ≥ 3 with attention or atomic features.** P452 §5's "zero-init readout ρ̄" line must be scoped to B·T = 1. At B·T > 1 with zero-init readout, neither Thm 1.2 nor Thm 2.1 (Gaussian readout) applies.
6. **AdamW / any weight decay.** It is outside (H). The decay displacement −tη̂λθ₀ adds ⟨∇L, θ₀⟩ terms. These plausibly vanish at init under R ↦ −R symmetry, but this is not proved. It also breaks Thm 1.2(a)'s y₁ = y₀. State it as an assumption on the release models.
7. **C_{k−1} = k − 1 for SGD variants other than plain or heavy-ball, or for Adam without bias correction.**
8. **Fixed-t membership.** Zeros exist: Ex 3.3, the label-smoothing crossing, and the per-position k = 2 crossing above. Thm 3.2(b) is conditional. There is no uniformity in k or B·T.
9. **Fresh batches** (T1 is fixed-batch; use T3), **Gaussian readout with V = n^c**, and the 1/√n readout's fixed-t law.
10. **The exact Gaussian init law with ε_norm > 0 or a non-unit init gain.** Use the CLT version instead.
11. **"(AH₁) / exchangeability necessary"** as a reason to report ∅ or undetermined. Both are sufficient conditions only.
