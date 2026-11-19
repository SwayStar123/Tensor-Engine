# Referee: `nondeg-fable.txt` (P0.3 nondegeneracy)

I re-derived every proved step by hand. I wrote new numpy checks (the `nd_check.py` and `readout_check.py` that the
answer cites do not exist) in the session scratchpad `ref_nondeg/`: `thm_akg.py` (an exact forward and a hand-written
backward, checked against finite differences to 3e-10), `thm_r.py` and `prop_b.py`. I ran no engine, pytest or Lean.

## Model check
The shipped `deep_transformer()` is `qk_norm=True, scale_heads=True`: heads ∝ width, head_dim fixed, per-head RMS
q/k-norm whose gain is shared over heads, and a score scale that is free in width. The certificate's `alpha[scores]` has
no f or d factor, so f = f₀/√d is consistent with it, and τ² = f₀²γq²γk² ≤ 16 on the box. Two hypotheses are not the
shipped model:
- **H1 (orthonormal inputs at the K keys) holds only at the first block.** With L > 1 (box `blocks` ∈ [1, 1024]), the
  attention outputs average the values over positions. So deeper blocks have a key Gram (1−ρ)I + ρ11ᵀ with ρ > 0, which
  the certificate already admits (`attended_input_correlation`). Steps 3–4 (the reflection about e, and the tilt) need
  isotropic keys around e, so A, K and G are proved for the first block only. The certificate needs H1 as a named
  assumption, or the ρ-version (open, answer §10).
- H3 (u independent of q, k, v) is the existing `gradient_independence` reading. It is not "dischargeable":
  conditioning W_o leaves g dependent on W_o through the forward pass.

## Verdicts
| Claim | Verdict |
|---|---|
| A (E‖δ^q‖² ≥ … e^{−3τ²}) | **Correct** under H1–H4. Steps 0–5 check: the weighted-variance identity, the joint convexity of (α+x)⁻²(β+y)⁻¹, the reflection, the Chebyshev association (s ↓ and cosh ↑ in \|c\|), and E e^{Bc} = Σ(B²/4)^m/(m!(d/2)_m) ≤ e^{B²/2d}, so m₁²m₂ ≤ e^{3τ²}. The ε_N > 0 extension checks (J ⪰ (γ/ρ)P, MGF monotone in \|B\|). MC: E‖δ^q‖²/bound is 1.4–36 at τ ≤ 1, ≥ 1 everywhere, 4e20 at γ = 2. The headline "uniform in K" is wrong: the bound is ∝ (K−1)/K², and T/bound grows with K. |
| A.1 exact T | **Correct.** Formula and direct MC agree to MC noise over d ∈ {2,3,8,64}, K ∈ {2,3,16,200}, τ ∈ {¼,1,2}. The tightness ratios match the stated ones: 1.14–1.28 at τ = ¼, 12–46 at τ = 1, 6e4–1.5e6 at τ = 2. |
| A.2, A.3, A.5(ii) | Correct (X ≤ max p · Var_p(w) ≤ 1; Gaussian E\|δ_c\| = √(2/π)ς_c; E\|q\|⁻⁴ = 1/(v²(d−2)(d−4))). |
| K | **Correct.** The identity Σ_j s_j p_j²[(1−p_j)² + Σ_{l≠j} p_l²] = A.1's integrand holds; MC lhs/rhs = 1.000 ± 0.003. Lemma P (the Hölder lemma ‖x‖₁ ≥ ‖x‖₂³/‖x‖₄², Minkowski ‖Av‖₄ ≤ √K\|v\|max‖a_j‖₄) is correct. |
| G | **Math correct** (E\|Dw\|² = s(1−Σe_c⁴)/(d−1), E Σe_c⁴ = 3/(d+2); MC ratio 1.5–33). **It certifies Adam only.** The init gradient Σ_h y_{hc}q̃_{hc} has mean 0 and is a CLT sum over H ∝ n heads, so it is L⁻¹n^{−1/2}. The engine's SGD lr for `q_norm` is L (`deep.txt`, sgd, sized at the coherent mean, stated `broadcast gradient mean at q_norm`). The SGD step-1 ms(Δγ) is therefore Θ(n⁻¹), and "C_SGD = η²k⁴H·bound" hides that exponent: it would fail `coef.x == 0`. So `mu[q_norm]` and `mu[k_norm]` of DeepTransformerSgd have onset at step 2 (the training-built mean, findings 2026-11-07), outside a step-1 certificate. Under Adam the engine's ε (L⁻¹n^{−1/2}) matches the CLT gradient, so G plus the fourth-moment bound gives Θ(1). |
| S (ln_attn / embed additivity) | **Correct** as Gaussian conditioning: W̃_x is fresh and independent of the δ's and of g̃_{l+1} given the forward pass, so the cross terms vanish. The "E p_j² ≥ 1/K²" step needs exchangeable keys (H1, first block). Use the deterministic Σ_j p_j² ≥ 1/K for the position-summed gain/embedding gradients instead. The ln_attn cross-position uncorrelation is a width-limit (TP) argument, not "proved". |
| D (`alpha[res_*]`) | A route, as the answer says. The first-order descent sum and Lemma D (martingale in the fresh-weight model) are correct. The finite-width coherent piece and the remainder are open. It certifies nothing. |
| R (GELU/SiLU, Adam, all lr) | **Correct.** u-symmetry gives ½E\|u\| sgn(f)D_r. H = F − x/2 is even and nondecreasing in \|x\|, so D_r(±s) = r ± Δ. Then r₋ ≤ r₊ (f ≥ ½ on [0,∞)), and the two pairing cases give Π ≥ ½r₊ and Π ≥ r₊ − r₋ > 0. x_lo: GELU′(−x) ≥ 0 up to 0.7518, SiLU′(−x) ≥ 0 up to 1.2785. Checks: fine-grid quadrature over sd ∈ [0.05, 20], a ∈ [1e-3, 1e4], ρ ∈ {0, …, 1e3}, min A/bound = 3.99 (GELU), 3.92 (SiLU); 10⁶ random pointwise cases, no violation. It matches the certificate's integrand (a = kη, ρ = ε/k). The tanh-approximate GELU satisfies the same three facts. |
| B (growing head_dim, no qk-norm) | **Correct at leading order.** `prop_b.py` (n = d = 64…4096, μP, own W_q and W_k updates): SGD rms Δz slope −0.60; with a u aligned to the values, −0.04; Adam at ε = 0, −0.02; dP slope −0.54. |
| `qk_independence` reconciliation | Correct but **already done**: `contract_init_forward` is conditional on the input (formalization.md:1679, `Proofs/AttnCond/`). The "to be reconciled" at formalization.md:855 is stale. |
| Lean route | Sound. `cosine_mgf_le` route (a)/(b) is right; the needed `geluD_*`/`siluD_*` facts exist in `ShiftBracket.lean`. |

## Item 10 against the engine
In the golden `transformer / sgd / init_grads`, the init gradients read `grad probs0: 1` and `grad W_q0: n^-1`. The
truth at init is n^{−1/2} and n^{−3/2}: dP = ⟨u, v⟩ contracts two independent operands. The golden also reads
`delta scores0: 1`. So the engine over-claims Θ(1) at step 1 for layer 0. This is the known finding (2026-11-06,
findings.md:307: an aligned upper reading, pinned by an onset ≥ TP test), and B now explains it.
- It is an onset error (step 2, not step 1), not a rule error. TP agrees from step 2, and the over-read init gradient
  makes the init-sized lr smaller, which is the safe direction.
- No rule change is warranted from B. Reading attend's init backward as CLT would mis-read layer 1, which is aligned in
  TP at step 1 and still unexplained.
- Do record B's mechanism in the findings entry, and check that the onset report labels this row an upper bound.

## Item 4: the η ≤ ¼ override on `MlpGeluAdam`
Removing it is **justified**, but only once Theorem R is a Lean claim (`smooth_adam_readout_lower`) and
`_readout_coefficient`'s SiLU/GELU-Adam branch uses (kη/8)(2Φ(x_lo/√v)−1)k(E|u|)²/(kE|u|+2ε). That one change drops both
`sigma[W_out]` side rows. They are the only side rows in that certificate, so with them gone the override serves no row.

## Lean priority (by coefficients certified per unit of work)
1. **S** (v-branch plus the existing `fresh_weight_conditioning_sum`; Σp² ≥ 1/K, no p-law) and the `_combine_uses`
   change: `mu[ln_attn]` and `mu[embed]` in both transformers. **4.**
2. **R**: small, every pointwise fact already in Lean; the full lr box for GELU/SiLU-Adam.
3. **A + K** (lemmas 1–7, `cosine_mgf_le` the only new infrastructure, plus Lemma P for Adam W_k) with H1 named: `mu[W_q]`
   and `mu[W_k]`, both transformers. **4.** The box needs keys ≥ 2 and head_dim ≥ 2 (3 for Adam). The lower ends, about
   e^{−48}·K⁻¹, go on the < 1e-20 list.
4. **G**: DeepTransformerAdam `mu[q_norm]`, `mu[k_norm]`. **2.**

That makes 10 of 16. The remaining 6 are open:
- DeepTransformerSgd `mu[q_norm]` and `mu[k_norm]` start at step 2, so they need the training limit.
- The 4 `alpha[res_*]` rows are a route only.

## Engine / doc changes
- Certificate: name H1 (or state the first-block scope) on the A/K/G/S rows. Reclassify the SGD q/k-norm targets as
  step ≥ 2. Check that the engine's onset does not read them as step 1; if it does, that is a second onset over-read of
  the same kind as B (a broadcast gain's init gradient has mean 0).
- formalization.md:855: drop the stale "to be reconciled".
- Findings: add B's mechanism to the 2026-11-06 entry; layer 1 stays open.
