# O4b: trained CLT / rate when a MatMul input moves only through damped zero-limit sources

Worker O4b. Nothing executed. Sources: referee `results/audits/P452_referee_T4.md` (wins), P452 `T4a.md` §3.1 (A1, A2,
(RS) failure paragraph), `T4b.md` §2 Thm B + Remark (iii), P450 `round2/B_CLT.md` §1 (Lemma R, (RS), Remark 1.1),
spec `p450_followups_v2.md` §0 D0, O4; engine `tensor_engine/assumptions.py` ~715-735, `experiments/models/llama.py`.
Status labels: PROVED / CONDITIONAL / OPEN / REFUTED. Hypotheses are tagged H*, premises P*.

## 0. Summary

1. The right dividing line is not (RS). Let r_n = (CLT-scale step-1 gradient) / ε_n = n^{-e1}, e1 = ½ + ord_n(ε_n/s_n)
   (ε_n/s_n = n^{-γ} gives e1 = ½ − γ; s_n = training-scale gradient). A zero-limit scalar with first-order sensitivity
   D̊ ≠ 0 to a damped source fluctuates at **min(½, e1)**: Gaussian n^{-½} for e1 ≥ ½, Gaussian n^{-e1} for 0 < e1 < ½,
   and for e1 ≤ 0 (ε sized at or below the CLT-scale gradient: the engine's regime (b)) the limit is a **random
   variable Ψ(ζ), no LLN, no CLT** (§3, §6 CE-A, hand-checked).
2. (RS) is **not necessary** for the n^{-½} rate (Thm 1, CE-B). It is replaced by (RS_Λ): (RS) for the base program in
   which the damped coefficients are set to zero (limit-singular pairs become exact repeats).
3. Regime (b) is not a degraded CLT but a different object; "state `TRAINED_CLT`" is a false premise there (§3, §8).
4. In the shipped Llama (head_dim = 64 fixed, heads ∝ width) my count says W_Q/W_K are NOT damped (§5); the engine's
   H_unif label for them is not reproduced from `llama.py` and is flagged for a check by §7's procedure.
5. Engine decision procedure CERT with a soundness theorem (§7); the core lemma (private-coordinate independence) is
   PROVED and Lean-sized.

| # | Claim | Status |
|---|-------|--------|
| V1 | Adam kernel: \|Q_ε(x) − x/ε\| ≤ x²/ε², \|Q\| ≤ min(1, \|x\|/ε), \|Q″\| ≤ 2/ε² (L1) | PROVED |
| V2 | Thm A/B apply verbatim to a damped step at fixed ε̃ whenever (RS) holds on the actual limit Grams (Cor 0); no rewrite, C^{1,1} suffices | PROVED (consequence of T4a/T4b) |
| V3 | Thm 1 rate: damped sources with r_n ≲ n^{-½}: every scalar O_P(n^{-½}) without (RS) for the actual program, class K | PROVED (class K), CONDITIONAL on (WS) for SwiGLU/attention |
| V4 | Thm 1 CLT: Gaussian, centred at Θ̊, IF = IF⁽⁰⁾ + D̊·IF_ζ | CONDITIONAL on (TL), (WS) |
| V5 | (RS) necessary for n^{-½}? NO (CE-B; Thm 1). Necessary: r_n ≲ n^{-½} when D̊ ≠ 0 (CE-A) | PROVED by examples |
| V6 | 0 < e1 < ½: Gaussian at rate n^{-e1} | CONDITIONAL on (ST) ; PROVED for the toy |
| V7 | e1 ≤ 0: Θ_n ⇒ Θ̊(ζ) random, non-Gaussian in general; LLN fails | CONDITIONAL (Thm 2, premise (H♯)); PROVED for the toy |
| V8 | Vector rms rate after a sign-like kernel: n^{-¼} iff the row-amplitude locus has codim 1, n^{-½}√log at codim 2, n^{-½} at ≥ 3 | CONDITIONAL (density premise), from referee §2 |
| V9 | Mixed histories / several loss factors: no special case (Cor 0 and Thm 1 treat them) | PROVED / CONDITIONAL as V2 / V3 |
| V10 | CERT soundness: never licenses a CLT read where base-(RS) fails | PROVED given primitive-predicate soundness |
| V11 | Release Llama W_Q/W_K damped? | OPEN (engine reading), my count says no |

## 1. Setting

Program 𝒜 in the T4a/T4b class: Gaussian matrices, n-independent constants, fixed K steps and batch. By Lemma R⁺ every
vector is X(ω_i; P_n). A *damped coefficient* is a Moment ϑ_l with ϑ̊_l = 0 and ζ_l := √n ϑ_l = O_P(1) (a CLT-scale
init-gradient coefficient: SGD loss factor χ̊ = 0, odd-flip `dP₀ → 0`, W_Q under score order → 0). Let Λ be the set of
all such coefficients that multiply a gradient pattern G = Σ_l ϑ_l r_l s_lᵀ (r_l, s_l program vectors) of a tensor.
A tensor *step* is **fully damped** if every gradient entering its Adam numerator has this form (no undamped
component). Steps with an undamped component are ordinary (kernel argument has nonzero limit; ϑ_l are just scalars
with zero limit; Q_ε̃ ∘ polynomial is PC^{1,1} jointly in them, Lemma Q).

**Deformation.** 𝒜(λ): every occurrence of a coefficient ϑ_l ∈ Λ *in a fully damped gradient pattern* is replaced by
λϑ_l (its own value as a Moment of 𝒜(λ)'s vectors). 𝒜(1) = 𝒜 identically; 𝒜(0) is the **base program**.
x' = x + (damped movement) in 𝒜 becomes x' = x exactly in 𝒜(0) when no undamped update reaches x'.

**(RS_Λ).** (RS) holds for 𝒜(0): at every MatMul and orientation each input is either limit-Gram-nonsingular with the
earlier retained ones or an *exact* scalar-coefficient linear combination of them in 𝒜(0). The limit Grams of 𝒜 and
𝒜(0) coincide (ϑ̊_l = 0), so (RS_Λ) says: every limit-singular retained set of 𝒜 is exactly singular after Λ → 0.
The pure failure of (RS) the T4 documents describe is a limit-singular pair that is **not** exact in 𝒜; (RS_Λ)
repairs exactly that.

**Size.** Damped step: kernel argument κ = n^{-½} s_n κ̂ with κ̂ = O(1), ε_n = n^{-γ} s_n. r_n := n^{-½} s_n/ε_n
= n^{-(½−γ)} = n^{-e1}. Training-scale entries s_n and ε̃ = ε_n/s_n as in the engine (spec §0 ε rule).

## 2. Lemmas

**L1 (Adam kernel; PROVED).** Q_ε(x) = x/(|x|+ε). x/ε − Q_ε(x) = x|x|/(ε(|x|+ε)), so |Q_ε(x) − x/ε| ≤ x²/ε²;
|Q| ≤ min(1, |x|/ε); Q′ = ε/(|x|+ε)² ≤ 1/ε; Q″ = −2ε sgn(x)/(|x|+ε)³, |Q″| ≤ 2/ε² with a jump ∓2/ε² at 0 (agrees
with the referee's `lemma_q.out` figure ∓8 at ε = ½). Q is C^{1,1} and not C²; the expansion Q(κ) = κ/ε + O(κ²/ε²)
needs only C^{1,1}.

**Class K (rms-locally-Lipschitz programs).** With ‖x‖ := (n⁻¹Σx_i²)^{½}: MatMul by W (‖W‖_op ≤ 3σ on an event of
probability → 1, also for trained W = W₀ + ΔW since ‖ΔW‖_op ≤ ‖ΔW‖_F ≤ η̄ when |Q| ≤ 1 and the lr is the
engine's), elementwise φ with |φ′| ≤ L (tanh, SiLU, GELU, sigmoid), RMSNorm on {energy ≥ δ}, Moments of such,
locally Lipschitz Scalar maps, and Adam/AdamW Outer kernels at fixed ε̃ on rank-structured patterns (the entry-rms of
r⊗s − r′⊗s′ is ≤ ‖r−r′‖‖s‖ + ‖r′‖‖s−s′‖; |Q| ≤ 1; Cauchy-Schwarz over b). Excluded: elementwise products of two
vectors (SwiGLU), softmax attention (products p·v), relu, sign, top-k.

**L2 (rms stability; PROVED for class K).** For M > 0 there is L = L(M, shape, ε̃) with: if 𝒜, 𝒜′ run on the same
Gaussians, all vectors of 𝒜 have ‖·‖ ≤ M and the two differ only by weight updates whose images ΔW z (z program
vectors) have ‖·‖ ≤ δ, then on that event every scalar differs by ≤ Lδ. *Proof.* Induction over the finitely many
instructions: each is Lipschitz in ‖·‖ on M-balls with a constant independent of n; compose; the perturbed norms stay in
the (M+1)-ball once Lδ < 1. For an update of the Adam kernel, ‖ΔW z‖ ≤ ‖ΔW‖_op‖z‖ ≤ (η/n)‖Q(κ)‖_F‖z‖ ≤
(η/ε_n)(rms entry of κ)‖z‖ by L1. ∎

**L3 (private-coordinate independence; PROVED).** Let e₁..e_m be independent N(0,1), independent of a σ-field 𝒢.
Let x_j ∈ L² be measurable for ℋ_j := 𝒢 ∨ σ(e_1..e_j) and put b_j := E[x_j e_j | ℋ_{j−1}]. If P(b_j ≠ 0) > 0 for all j,
then x_1..x_m are linearly independent in L². *Proof.* Let Σa_jx_j = 0 with m* the largest index with a_{m*} ≠ 0.
Condition on ℋ_{m*−1}; multiply by e_{m*}: x_j (j < m*) are ℋ_{m*−1}-measurable and E[e_{m*} | ℋ_{m*−1}] = 0, so
0 = a_{m*} b_{m*}. Since P(b_{m*} ≠ 0) > 0 this forces a_{m*} = 0, contradiction. ∎
Instance: a MatMul output g = Yc + Ud + s(e − Uβ) with s̊ > 0 contributes the coordinate e; x = φ(g) has
b = s E[φ′(g) | ℋ] by Stein. b ≠ 0 with positive probability holds for strictly monotone φ (E φ′ > 0), and for any
non-constant real-analytic φ unless the conditional mean sits a.s. in the discrete zero set of μ ↦ E φ′(μ + s e)
(Gaussian convolution is injective, so that function is analytic and not identically 0). Hence SiLU/GELU need the
extra premise (AN) "conditional mean not a.s. in a discrete set".

## 3. Theorem 1: damped sources with r_n ≲ n^{-½}

**Hypotheses.**
- (H1) Gaussian init, n-independent constants, fixed K, batch; kernels in the T4b Thm B class (pseudo-Lipschitz)
  with all Outer kernels Q_ε̃ at **fixed** ε̃ (more generally ε_n ≥ ε̃ s_n: larger ε only lowers Lipschitz constants,
  so e1 ≥ ½ is included).
- (H2) the damped steps are fully damped steps in the sense of §1, ζ_{l,n} = 𝔾_n IF_{ζ_l} + o_P(1) (T4a Thm A on
  𝒜(0)); several damped sources, several loss factors of which only some vanish, and mixed histories are all allowed
  (partially damped steps are ordinary).
- (H3) (RS_Λ) and the other T4b Thm B hypotheses for 𝒜(0).
- (H4) class K, or for the full pseudo-Lipschitz class (SwiGLU, attention) the weighted stability premise **(WS)**:
  L2's conclusion with envelope weights E(ω_i)^m, i.e. a version of T4b's induction 𝓗(a),(c) that compares 𝒜(1) with
  𝒜(0) *without* Lemma R on 𝒜(1). (WS) is not proved: ‖W Δx‖ in weighted L² is not controlled by ‖W‖_op, which is
  exactly why Thm B uses Lemma R rows.
- (H5) for the CLT only: **(TL)** the tangent program (forward-mode derivative of 𝒜(λ) at λ = 0, MatMul answers on
  tangent vectors included) has a TP limit D̊_l, D_{l,n} → D̊_l in probability; automatic from the Master Theorem
  when (RS) holds for it (Gram of retained inputs together with the tangent vectors, "(RS^τ)"), and also whenever the
  tangent MatMul inputs are exact combinations of retained ones.

**Conclusions.**
- (i) [rate] every scalar Θ_n of 𝒜 satisfies Θ_n − Θ̊ = O_P(n^{-½}), Θ̊ the TP limit of 𝒜(0). PROVED under H1–H3 and
  class K; CONDITIONAL on (WS) otherwise. Vectors: ‖x_n − x̊‖ = O_P(n^{-½}) (class K).
- (ii) [law] √n(Θ_n − Θ̊) = 𝔾_n IF_Θ + o_P(1) ⇒ N(0, Var IF_Θ), centred at Θ̊, with
  IF_Θ = IF_Θ⁽⁰⁾ + Σ_l D̊_l IF_{ζ_l}, IF⁽⁰⁾ the T4a §3.2 recursion of 𝒜(0), IF_{ζ_l} the IF of the zero-limit Moment ζ_l
  in 𝒜(0), D̊_l = ∂_{z_l}Θ̊^{lin}(z)|₀ where 𝒜^{lin}(z) is 𝒜(0) with the damped update replaced by its linear part (SGD
  with slope Q′(0) = 1/ε̃ on the pattern z_l r_l s_lᵀ). CONDITIONAL on (TL), (PB) below.

*Proof of (i) (class K).* The damped update has image rms δ_n ≤ (η/ε_n)·(rms κ)·O_P(1) = O_P(r_n) by L1 (this uses only
‖r‖, ‖s‖ = O_P(1)). By L2, |Θ_n(𝒜) − Θ_n(𝒜(0))| ≤ L δ_n = O_P(n^{-½}). 𝒜(0) is in the T4b Thm B class with (RS) by
(H3): Θ_n(𝒜(0)) − Θ̊ = O_P(n^{-½}). Add. ∎

*Proof sketch of (ii) (CONDITIONAL).* Θ_n(λ) is C^{1,1} in λ with second derivative O_P(r_n²) (L1 for the damped
kernel, PC^{1,1} of everything downstream), premise **(PB)**: P_n|x|^p = O_P(1) for every vector and tangent vector
of 𝒜(λ), λ ∈ [0,1] (needed for the second-order Taylor remainder; it holds under (RS^τ) by T4b's 𝓗(b) applied to the
tangent-basis program, and I do not prove it otherwise). So Θ_n(1) = Θ_n(0) + n^{-½}Σ_lζ_{l,n}D_{l,n} + O_P(n^{-1}).
ζ_{l,n} and √n(Θ_n(0) − Θ̊) are jointly Gaussian by T4a Thm A on 𝒜(0); D_{l,n} → D̊_l by (TL). Slutsky.
The first-order effect of the *fresh* coordinates of the new queries W ū_l averages out (P_n[∂_e f · e] has size
n^{-½}·r_n), so only the deterministic Onsager/transposed part enters D̊_l; this is the same term Lemma R's
Yc + Ud part carries. ∎

**What carries which scale (answer to the "which quantities" question).**
- scalars with nonzero limit, and zero-limit scalars with D̊ = 0: unchanged, relative/absolute n^{-½} (as T4a/T4b).
- zero-limit scalars with D̊ ≠ 0: absolute n^{-½}·|D̊ ζ| added to the CLT, still Gaussian (linear in ζ).
- the *differences* x' − x of near-collinear inputs and sums built from them (Gram entries of x' − x): size r_n
  resp. r_n², **quadratic forms in the random Gaussian ζ**, so their relative fluctuation is Θ(1), not n^{-½}
  (a χ²-type, non-Gaussian, law). The engine must not read these at "relative CLT size".
- the fresh-coordinate innovation s of the near-repeated query has relative size r_n and enters Θ only at order r_n²
  (zero mean first order).

**Cor 0 (PROVED, consequence of T4a/T4b).** A damped step at fixed ε̃ (even Adam with zero-limit kernel argument) needs
no rewrite when (RS) holds at every MatMul on the *actual* limit Grams: Q_ε̃ ∘ polynomial is PC^{1,1} jointly in the
zero-limit scalars, so (A1) holds; T4a §3.1's "not covered" and Remark 1.1's C² requirement concern only the rewritten
query D(χ) = ∫₀¹∇Q(sχM)ds·M, which is not needed. Mixed histories and several loss factors fall here as soon as some
undamped mover separates the Grams.

**Why C^{1,1} is enough and the rewrite is unnecessary.** The rewrite's kink: D(τ) = M/(|τM| + ε) has a corner at
τ = 0 (∂_τ D = −sgn(τ)M|M|/(|τM|+ε)²), so no C¹ rewrite exists. Thm 1 never differentiates D: it expands the whole
network in λ to second order (C^{1,1} remainder), and the corner sits in the O(τ²) remainder, which is below the
CLT scale by r_n.

## 4. Is (RS) necessary? (V5)

No. **CE-B** (hand-checked; (RS) fails, CLT holds with explicit variance). W₁, W₂ independent Gaussian n×n with
variances σ₁²/n, σ₂²/n; a, c iid N(0,1) independent; θ₀ = n⁻¹⟨a,c⟩; SGD on a with loss θ₀²/2 and lr μn gives
a′ = a − μθ₀c exactly. h = W₁a, g = W₁c, h′ = W₁a′ = h − μθ₀g (exact). x = tanh h, x′ = tanh h′, v = tanh′(h)⊙g.
Θ_n := n⁻¹⟨W₂(x′−x), W₂v⟩. Queries to W₂: x, x′, v. The limit Gram of (x, x′) is singular (θ₀ → 0) and
x′ ∉ span{x, v} exactly (x′ − x = −μθ₀v + r, r_i = O(θ₀²g_i²), |tanh″| ≤ 0.77): **(RS) fails**.
Conditionally on (a,c) the rows (h_i, g_i) are iid N(0, σ₁²[[‖a‖²/n, θ₀],[θ₀, ‖c‖²/n]]) → independent N(0,σ₁²); so
m := lim ‖v‖²/n = σ₁²E[sech⁴(σ₁Z)]. Then Θ_n = −μθ₀ n⁻¹‖W₂v‖² + n⁻¹⟨W₂r, W₂v⟩. W₂ is independent of v:
n⁻¹‖W₂v‖² = σ₂²‖v‖²(1 + O_P(n^{-½})); the second term is ≤ ‖W₂‖_op²‖r‖‖v‖ = O_P(n⁻¹). Hence
Θ_n = −μσ₂² m θ₀ + O_P(n⁻¹) and, since √nθ₀ = n^{-½}Σa_ic_i ⇒ N(0,1),
**√nΘ_n ⇒ N(0, μ²σ₂⁴m²)**: rate n^{-½}, Gaussian, centred at Θ̊ = 0, with a first-order damped effect (D̊ ≠ 0).
The same instance is covered by Thm 1 (class K) with Λ = {θ₀}.

What *is* necessary is r_n ≲ n^{-½} (CE-A, §6): the n^{-½} rate fails when the damped step is larger than that and
the sensitivity is nonzero, with (RS) holding or not.

## 5. W_Q / W_K in the Llama block (what the code says)

`llama.py:22-50`: q = W_Q z viewed (heads, head_dim), RMS-normed per head (qk_norm), RoPE, SDPA with the default scale
1/√head_dim, GQA; `head_dim = 64` fixed (default, `LlamaBlock.__init__` requires width % head_dim = 0), heads =
width/64 grow. Engine side: a μP logit scale of 1/d_head (`docs/papers/multihead_limits.md` item 5) is a constant at
fixed head_dim, so the scores are Θ(1) per head, not vanishing.

Count (μP, readout 1/n; z entries Θ(1); g_y entries Θ(1/n)): g_o = W_Oᵀg_y has entries Θ(1/n);
∂L/∂s_{ij,h} = p_{ij,h}·g_{o,i,h}·(v_{j,h} − v̄_{i,h}) is a contraction over the **fixed** 64 coordinates of one
head; ∂L/∂q_{i,h} and every entry of ∇W_Q are Θ(1/n), the same as ∇W_V. The ratio incoherent : coherent is
√64/64, a constant, not n^{-½}: the n^{-½} damping needs a contraction over a *growing* axis (head_dim ∝ n at fixed
head count, or a Moment such as a scalar gate). In the TP limit the heads are the iid rows (ω_h ∈ ℝ^{64}-valued) and W_Q
moves every head by Θ(1) from step 1 along a **deterministic** row-law: no zero-limit coefficient, no random
environment, (RS) holds on the Grams of (z, z′) because embeddings/V move. So **under this count O4 does not bind
on Llama W_Q/W_K**. The engine's statement (findings 2026-10-31, spec v2 §0/D0 "W_Q/W_K under H_unif") is that the
score op's init order vanishes and ∇W_Q is at the init scale; that holds for a graph with growing head_dim / vanishing
score order, and may hold for the engine's reading of the shipped graph, which I did not run. Action: CERT (§7) step S1
decides it from the TP calculator (is the W_Q gradient coefficient certified zero-limit?), not from the name.
If the engine does certify zero-limit coefficients for W_Q, the regime is the one the engine sizes: ε at the CLT-scale
step-1 gradient, e1 = 0, §6.

## 6. Regimes in ε_n/s_n = n^{-γ} (the question (b))

**Toy (exactly solvable; all PROVED).** Parameter b ∈ ℝⁿ, b_i iid N(0,1), data c iid N(0,1) independent, f = θ =
n⁻¹Σb_ic_i, loss θ²/2, g_i = θc_i/n = n^{-3/2}ζc_i with ζ = √nθ ⇒ N(0,1) (variance 1). One bias-corrected Adam step
(at t = 1, m̂ = g, v̂ = g²: update Q_ε(g)), ε_n = ε̃ n^{-1-γ} (so ε̃ is relative to the scale n⁻¹ a training-scale
gradient entry would have). Then
Q(g_i) = ζc_i/(|ζc_i| + ε̃ n^{½−γ}) and θ′ = θ − η n⁻¹Σ_i c_i Q(g_i).

| γ | e1 | θ′ | law |
|---|----|----|-----|
| 0 | ½ | θ(1 − η/ε̃) + O_P(n⁻¹) | N(0,(1−η/ε̃)²)·n^{-½}: CLT, rate n^{-½} |
| (0,½) | ½−γ | −(η/ε̃) n^{γ}θ(1+o(1)) | Gaussian at rate n^{-(½−γ)} |
| ½ | 0 | −η h_ε̃(ζ), h_ε̃(t) = E[t c²/(t\|c\|+ε̃)] | **random, non-Gaussian, non-concentrated** |
| >½ (incl. ε = 0) | <0 | −η sgn(ζ) E\|c\| = ±0.7979η | **two-point, P = ½ each** |

Hand checks. (γ ≤ ½, linear regime) Q(g_i) = g_i/ε_n − R_i with |R_i| ≤ g_i²/ε_n² (L1): g_i/ε_n =
ζc_i n^{-(½−γ)}/ε̃, and n⁻¹Σc_i² → 1, so θ′ = θ − (η/ε̃)n^{-(½−γ)}ζ(1+o_P(1)) + O(n^{-(1−2γ)}); with θ = n^{-½}ζ this
gives the first two rows (the O(n^{-(1−2γ)}) term is below the leading one iff γ < ½).
(γ = ½) Fix ζ; (1/n)Σ_i c_i ζc_i/(|ζc_i|+ε̃) → h(ζ) by the LLN, uniformly on compact ζ (Lipschitz in ζ). h(t) is
strictly increasing in t with h(t) ≤ t/ε̃ (use |ζc|/(|ζc|+ε̃) ≤ |ζc|/ε̃, E c² = 1) and, taking t = 100ε̃,
h ≥ (10/11)·E[|c|1_{|c|≥0.1}] ≥ (10/11)(0.7979 − 0.1·0.0797) ≥ 0.718. So h(0.1ε̃) ≤ 0.1 < 0.718 ≤ h(100ε̃) and
P(|ζ| ≤ 0.1ε̃), P(|ζ| ≥ 100ε̃) > 0: θ′ has no deterministic limit; θ′ ⇒ −ηh(ζ) with ζ ~ N(0,1).
(γ > ½, ε = 0) θ′ = θ − η sgn(θ)A_n, A_n = n⁻¹Σ|c_i| → √(2/π); for |θ| < ηA_n (probability → 1), sgn θ′ = −sgn θ,
and P(θ > 0) = ½ by symmetry for every n. So P(θ′ > 0) → ½ and θ′ → −η√(2/π) sgn(ζ).
**CE-A (non-Gaussian / non-n^{-½}):** the rows γ ≥ ½ refute any "CLT around a deterministic TP limit" for θ′.
In the engine's own terms the step-1 W_Q update is Θ(1) with a direction drawn from the init CLT fluctuation ζ.

**Thm 2 (random environment, e1 ≤ 0; CONDITIONAL).** Let 𝒜♯(z) be 𝒜 with the damped coefficients replaced by exogenous
constants z (the ε-matched blown-up program: kernel arguments ζ̂ r s/ε̂ of order 1). Premise **(H♯)**: for every
compact set of z, 𝒜♯(z) satisfies the LLN of the T4b Thm B / T4a Thm A kind with Lipschitz-in-z constants, and its
Moments are continuous in z. Then Θ_n = Θ^♯_n(ζ_n) with Θ^♯_n(z) → Θ̊(z) uniformly on compacts in probability
(pointwise convergence plus an O_P(1) Lipschitz constant in z, Arzelà-Ascoli) and so **Θ_n ⇒ Θ̊(ζ), ζ ~ N(0, Σ_ζ)**,
Σ_ζ computed by Lemma Z / T4a §3.2 on the init program; Θ̊(·) is the TP limit of 𝒜♯. Degenerate iff Θ̊ is constant on
the support of ζ. (For γ > ½ the same with ε̂ → 0 and Θ̊ depending on ζ through its direction ζ/|ζ|.)
For later training-scale steps on the same tensor Q_{ε_n} with ε_n/s_n → 0 is sign-like (H_ε): (H♯) then rests on
T4b Thm C (scalars, k = 2) and is OPEN for k ≥ 3 (T4a Conj G); this is why Thm 2 is CONDITIONAL.

**Scalar vs vector rates at later sign-like steps (V8).** For an entrywise kernel with ε ≲ Δ applied to a gradient whose
row-amplitude vector ρ̊ ∈ ℝ^d has a bounded density at 0, and a perturbation of relative size Δ, the rms (vector)
response² ≍ E min(1, Δ²/|ρ̊|²) = Δ (d = 1), Δ² log(1/Δ) (d = 2), Δ² (d ≥ 3); the scalar-sum response is O(Δ)
(T4b Thm C, referee §2). With Δ = n^{-½}: n^{-¼} iff d = 1 (CE1: B = 1 factorised pattern). For W_Q the row of
∇W_Q = Σ_i δq_{i,(h,a)}z_{i,·}ᵀ has d = T·B (positions × batch), so n^{-½}(√log at d = 2) unless T = B = 1; premise
(BD_d): the vector (δq_{i,(h,a)})_i has a bounded density near 0 in ℝ^d. For a damped perturbation of size Δ = r_n = n^{-(½−γ)} the downstream kernel (window ε_n/s_n = n^{-γ}) is sign-like at
that scale iff r_n ≫ ε_n/s_n, i.e. γ > ¼; for γ < ¼ the crude Lipschitz bound gives rms response r_n n^{γ}, and the
density-refined bound above is the sharper candidate (not proved).

**Combined exponent (CONDITIONAL on (ST)).** For a zero-limit scalar with D̊ ≠ 0 and 0 < γ < ½: fluctuation
n^{-e1} = n^{-(½−γ)} > n^{-½}, Gaussian, coefficient D̊/ε̃ (toy row 2). **(ST)**: the rms/L¹ stability constant of
the downstream kernels at perturbation size r_n is O(1) for the quantity read (true for scalars through T4b Thm C
mechanisms, false in the crude Lipschitz bound which gives r_n·n^{kγ}). For vectors the exponent is
min(e1, ½·a(d)) with a(1) = ½, a(≥2) = 1 as in V8.

## 7. Engine decision procedure CERT (question (c))

**Inputs.** Unrolled K-step traced graph (forward, backward, optimizer descriptors); the TP calculator's per-(tensor,
step) kernel-argument limit with a *certificate* that it is nonzero or exactly zero; the engine's exponents of the
init-scale (CLT) gradient e_g and ε exponent e_ε per tensor (spec ε rule); per-primitive rule metadata (below).

**S1 (damped set).** For each tensor and step, UNDAMPED if the kernel-argument limit is certified ≠ 0 (engine coefficient
certificate; the calculator's `χ̊`, odd-flip parity); FULLY-DAMPED if it is certified 0 *and* every gradient in the
numerator is certified zero-limit; else UNKNOWN (treated as UNDAMPED for reachability, and as a refusal for
CLT reads that need it). Λ = zero-limit coefficients of FULLY-DAMPED steps. e1 := e_ε − e_g (r_n = n^{-e1}; ε
exponent e_ε counted relative to the n^{-½} s_n scale).

**S2 (base program and cone).** 𝒜(0) = Λ → 0. For each forward node X_t compute U(X_t) := tensors with UNDAMPED
update at a step < t in the ancestor cone of X_t (forward reachability, data and embeddings included).

**S3 (per-MatMul certificate).** For each matrix W, each orientation, in program order, each input x_t gets one of
- EX: x_t is *syntactically identical* (same node, same data) to an earlier retained input and U(x_t) = U(earlier) = ∅;
  or an exact scalar linear combination of earlier inputs (residual add with scalar coefficients). Then x_t is an
  exact repeat in 𝒜(0).
- FR (L3): a coordinate e created after all earlier retained inputs of this matrix (a fresh MatMul/backward Gaussian
  with certified s̊ > 0 from an earlier FR/EX-certified MatMul, or an initial iid row coordinate) such that x_t depends
  on e through a primitive composition whose declared rule is MONOTONE (strict) or ANALYTIC with (AN) stated, and no
  earlier retained input of W depends on e.
- UN: neither (state `TRAINED_CLT`, refuse the read).
S3 is a *recursion on program order*: FR at a MatMul needs s̊ > 0 at its producer, i.e. (RS)-type certificates upstream.

**S4 (verdict per sum S).** CLT read licensed iff (i) no MatMul is UN, (ii) the other D0 conditions (C1)-(C3), (C5) of
the referee §4 hold, (iii) for each Λ-source reachable to S in the graph: e1 ≥ ½: nothing more (Thm 1, size n^{-½});
0 < e1 < ½: size n^{-e1} and state (ST) (new premise, name suggestion `DAMPED_SOURCE_SIZE`); e1 ≤ 0: **refuse**, state
`RANDOM_LIMIT_ENVIRONMENT` with the size Θ(1) for sums with reachable support, and do not assume `TRAINED_CLT`.
Unreachable sources have D̊ = 0 exactly (the node is not in their forward cone), a sound conservative test; reachable
means "assume D̊ ≠ 0".

**Thm S (soundness; PROVED given the primitive predicates).** If CERT returns "licensed", then (RS_Λ) holds for the
traced program. Proof. Induction over the program order on the retained inputs of each matrix. EX inputs are exact in
𝒜(0): same node, same arguments, no undamped parameter on the cone, hence literally equal (structural induction on the
unrolled graph; Lean: reachability lemma). FR inputs: the coordinate e is independent of everything earlier; the
earlier retained inputs are measurable w.r.t. the σ-field of coordinates created before e; b ≠ 0 with positive
probability is the primitive's declared fact; L3 gives linear independence in L²; hence the limit Gram is nonsingular
(and since this is the Gram of the TP limit rows, equals (RS)'s limit condition). The *limit rows* are X̊(ω), so the
Gram of 𝒜(0) and of 𝒜 agree. ∎ Contrapositive: base-(RS) failing forces CERT to return UN somewhere. Incomplete by
design: UN does not imply (RS) fails.

**Needs from the engine.** (1) the per-primitive monotone/analytic metadata (activations already declare derivative
facts); (2) per-(tensor, step) certified zero/nonzero kernel-argument limit, which the coefficient certificates
(CLAUDE.md "Certified derivations") are the right place for: certified zero-limit is a certified row, not a Python
verdict; (3) FR for **update-created** directions (input moved only by an Adam update whose own fresh coordinate
enters through Q(κ)): needs b ≠ 0 for the odd kernel, OPEN in general (§9); CERT returns UN there, which keeps the
procedure sound but makes "x_t moves because W_V moves" uncertified for entrywise-Adam-moved inputs until proved.

## 8. Engine premises discharged or narrowed

- `TRAINED_CLT` (planned, `trainedCltClass`): add S3/S4 to (C4); replace "damped-only moves fail (RS)" by (RS_Λ); damped
  sources at e1 ≥ ½ are licensed (CONDITIONAL on (WS) for attention/SwiGLU, PROVED class K); 0 < e1 < ½ carries a
  stated size; e1 ≤ 0 must **not** assume `TRAINED_CLT` (it is false there, §6).
- `TRAINED_RANDOM_BACKWARD_INDEPENDENCE` (`assumptions.py` ~726): the exponent-level discharge of the referee's §4 stays;
  O4b adds that after a damped source with e1 ≤ 0 the TP limit is random, so even the exponent reading of
  ‖W₀ᵀg‖²/n is conditional on ζ; it narrows nothing there and should stay stated for e1 ≤ 0.
- `RANDOM_BACKWARD_INDEPENDENCE` (init): unchanged.
- spec D0 (ii) item "(C2) ε_n/s_n constant on every tensor": relaxed to e1 ≥ ½ for tensors that are *fully damped*
  at step 1 and whose later steps are undamped at fixed ε̃; the engine's current ε rule (ε at the leading history entry
  = CLT scale for such a tensor) lands at e1 = 0: refused.
- Release models: dense Llama W_Q/W_K: no change if §5's count is the engine's; if the engine certifies zero-limit, the
  CLT read on sums reaching W_Q is refused. DeepSeek/Kimi: unchanged (top-k, O5).

## 9. Lean-formalisable statements

1. `adam_kernel_taylor`: ∀ ε > 0, x, |x/(|x|+ε) − x/ε| ≤ x²/ε² ∧ |Q| ≤ 1 ∧ |Q″| ≤ 2/ε² (real inequalities).
2. `private_coordinate_independence` (L3) via `ProbabilityTheory.condExp`/`iIndepFun`; plus
   `monotone_hermite1_pos`: strictly monotone φ ⇒ E φ′(μ + s e) > 0 (Stein) for s > 0.
3. `stability_compose`: finite composition of maps L_i-Lipschitz on balls with ball-preservation is Lipschitz with the
   product constant (generic); `class_K_closed`: the instruction list of class K preserves it.
4. `sign_step_nonconcentration`: θ symmetric a.s. nonzero, 0 < A, |θ| < ηA ⇒ P(θ − η sgn θ·A > 0) = ½. (Toy row 4.)
5. `damped_coordinate_cone`: in the unrolled graph, a node whose ancestor cone has no undamped update equals its
   earlier copy when Λ = 0 (structural induction). Needed by Thm S.
6. Thm S as a theorem about the abstract CERT output (EX/FR/UN) with the primitive predicates as hypotheses.
Items 1, 2, 4, 5 are short; 3 and 6 are bookkeeping.

## 10. Open problems (crisp)

- **O4.1 (WS).** A weighted rms-stability lemma comparing 𝒜(1) with 𝒜(0) for the pseudo-Lipschitz class (products,
  softmax attention) without Lemma R on 𝒜(1); equivalently a tangent-basis program with remainder handled in T4b's
  𝓗 (the ρ = O(τ²) remainder must itself be queried or bounded in weighted L²). Needed for Llama/SwiGLU.
- **O4.2 (PB/TL).** Moment bounds P_n|x|^p = O_P(1) uniform in λ ∈ [0,1] and the LLN of the tangent program when
  (RS^τ) fails (second-order tangents); otherwise Thm 1(ii) stays conditional.
- **O4.3 (ST).** n^{-e1} scalar fluctuation for 0 < γ < ½ with downstream sign-like kernels on the same tensor:
  show the L¹-stability constant is O(1) (E|Q′| = O(1) for bounded density), i.e. an ε-uniform version of T4b Thm C.
- **O4.4 (H♯).** Uniform-in-z LLN of the ε-matched blown-up program with sign-like later steps; the law of Θ̊(ζ) and
  its non-degeneracy test (when is Θ̊ constant on supp ζ).
- **O4.5.** Whether the engine's *exponents* (onset orders, alignment) survive a random environment ζ (e1 ≤ 0): which
  derived exponents are a.s.-in-ζ constants and which are not.
- **O4.6.** FR certificate for update-created directions: Hermite-1 positivity of x_t = Σ_bQ(κ_ab)z_b/n in the fresh
  backward coordinate (needs correlation of s_b z_b); and the exact-limit decision for a *nonzero but cancelling*
  UNDAMPED mover.
- **O4.7.** Fresh-batch lift (O6) of Thm 1 (centring Θ̊(D) per draw), duration transfer (growing K).
- **O4.8.** Engine check: which of W_Q/W_K gradient coefficients does the TP calculator certify zero-limit for the shipped
  Llama (head_dim = 64)? §5 predicts none.
- **O4.9.** Necessity of (RS_Λ): a limit-singular pair whose singularity is not removed by Λ → 0 (singular from an
  approximate coincidence at order n^{-½} outside Λ) with a first-order effect; I have neither a proof nor a
  counterexample.
