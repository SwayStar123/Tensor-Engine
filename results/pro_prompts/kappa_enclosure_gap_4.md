# kappa enclosure gap 4: the limit recursion at general base init constants

**Blocks release.** The limit-direct numbers are for master's init law (`tok.weight` N(0, 1), every hidden matrix
N(0, 1/fan_in), gains 1); the trained proxy's law differs (hidden variance 1/(3 fan_in)), and a tuned base std changes
kappa. Which law the engine's kappa limit uses is an engine fix (one source for the init law); this lemma is what
the enclosure needs once it is fixed.

Please give complete proofs or explicit counterexamples. Label each part PROVED, REFUTED (with the counterexample), or
OPEN (with what you could show). State every extra hypothesis you need. Keep each statement finite-dimensional and
explicit so that it can be formalised in Lean 4 / Mathlib.

## Setting (self-contained)

Dense Llama of width n (pre-norm blocks, 4 layers; GQA attention with head dim 64, 4 query heads per KV head, QK
RMSNorm over the 64 channels without gain, RoPE, causal softmax with scale 1/8; SwiGLU W_2(silu(W_1 x) ⊙ W_3 x) with
hidden width 11n/4; RMSNorm with gains before each block and at the end; eps of every norm dropped). Two rows of 32
positions (T = 64), id pattern ι, K_0 = [ι_a = ι_b]. Init: `tok.weight` entries N(0, s_e²); a hidden matrix W_x
(x in q, k, v, o, 1, 2, 3) has entries N(0, s_x²/fan_in); norm gains γ_att, γ_mlp, γ_fin (constants). For s = 1,
γ = 1 the width limit of the stream Gram is (limit_direct.md §0, `kappa_enclosure_gap_1.md`)

    K_(2l+1) = K_(2l) + Att(N(K_(2l))),   K_(2l+2) = K_(2l+1) + G(N(K_(2l+1))),   K~ = N(K_8),
    N(K)_ab = K_ab/√(K_aa K_bb),  Att(C) = E_C (1/4) Σ_h A_h C A_hᵀ,  G(C)_ab = Σ_k a_k² C_ab^(k+1),

a_k the normalised Hermite coefficients of silu. Its proof (forward_dense Theorem L, a sketch): v is independent of
(q, k) given the normalised stream, W_o's independent columns kill cross-channel terms, the QK norm makes A depend only
on directions, and SwiGLU's two branches are independent Gaussians with covariance the normalised Gram.

## Claim

**Lemma G4.** (a) For general (s, γ) the width limit is

    K_0 = s_e² [ι_a = ι_b],   K_(2l+1) = K_(2l) + s_v² s_o² γ_att² Att(N(K_(2l))),
    K_(2l+2) = K_(2l+1) + s_2² s_3² γ_mlp² G_σ(N(K_(2l+1))),   G_σ(C)_ab = C_ab κ_σ(C_ab),
    κ_σ(c) = E[silu(σX) silu(σY)], (X, Y) standard bivariate normal with correlation c, σ = s_1 γ_mlp,

and K~ = N(K_8) does not depend on s_q, s_k, γ_fin (the final functionals scale by γ_fin, γ_fin²).
(b) G_σ(c) = Σ_k a_k(σ)² c^(k+1) with a_k(σ) the normalised Hermite coefficients of x ↦ silu(σx); give verified enclosures of a_k(σ)², t_M(σ), T′_M(σ) as in gap 3's G3a
(silu(σ·) is analytic in |Im z| < π/(2σ)), at σ² = 1/3 and as functions of σ on [0.1, 3]. (c) Lemmas A0–A3, gap 1
and Theorem 1 (`results/pro_answers/kappa_enclosure_theorem1.md`) hold with Att replaced by λ Att (λ = s_v² s_o²
γ_att²): z, r, W scale by λ; state the changed constants (A0(a) still needs g_σ ≥ 0 on [0, 1]; the diagonal lower
bound becomes s_e² + m s_2² s_3² γ_mlp² E silu(σZ)²).

## What is known

(a) is the default derivation with scalars inserted (not written down). Under the proxy's law (hidden variance
1/(3 fan_in), i.e. s_x² = 1/3 for every hidden matrix) the attention branch is scaled by 1/9 and SwiGLU by
(1/9) G_{1/√3}: different κ, different numbers, same theorems.

## Why it blocks release

Every certified number must be at the law the engine's kappa is defined at; with the wrong law the enclosure is
correct but of the wrong quantity.
