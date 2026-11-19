# Referee: `deltakernel-fable.txt` (delta-rule kernel, RoPE, backward operator, arm (d)), 2026-11-20

My own scripts and logs (none of the answer's `hard3_*.py` reused):
`C:/Users/ASUS/AppData/Local/Temp/claude/8d05aa09974320c0/56dd7697-9930-4e1f-8230-679211af0724/scratchpad/ref_delta/`
(`t1_structure.py`, `t2_thmL.py`, `t3_rope.py`, `t4_psi.py`, `t5_row0law.py`, `*.log`).

## Verdicts

| Claim | Verdict |
|---|---|
| Th. 1: C = R(I+BL)⁻¹B | **Correct.** Re-derived (S_t = D_tS_{t−1} + k_t x_tᵀ). Against a port of `torch_ops.delta_rule`, at T = 32, d = 8: 2.5e-16 (scalar decay) and 3.9e-16 (channel decay). A numpy port of `chunked_delta_rule` (tile 16) agrees to 4e-16. It is `_scan`'s (Γ∘Q)T for a scalar decay, and `writes`/`system` within a tile for a channel decay. |
| Th. 2b: dimension | **Count correct.** The Jacobian rank of the unit-vector Gram map matches the formula in 4 (m, d) cases; 561 and 2142 reproduce. Minor errors: q_t·q_t′ is never read (−1); a source has 2^{t−s} chains, not 2^{t−s−1}. |
| Th. 2c: "equivalent to all two-chain moments" | **Overstated.** The product of two chain polynomials pools chain pairs that share a monomial, so the gate family gives sums of pair moments, not each one. |
| Refusal text `:1048` "right for the shipped head" | **Wrong.** Th. 2b's statistic is functional: for scalar decay, any head law (silu, conv) still enters only through (Q, K). The shipped law lacks a tractable density; it does not have a larger statistic. "dimension ≥ 2d_kP" is a lower bound for neither head. |
| Th. 3: zero-radius 1/d_k series | **Proof correct, conclusion irrelevant.** ψ(z)ψ(z+½) = z/(z+½) holds to 1e-15. But truncating the divergent series of log ψ at d = 64 is accurate to 9e-11 (4 terms) and 2e-26 (16 terms). Zero radius rules out a convergent series, not a truncated 1/d_k expansion with a remainder bound. Drop it from the obstructions. |
| Th. 4: position-0 sign kernel, ε'^{-1/2} | **Correct.** Reproduced: E g′² = 1174.9 by quadrature (1175.0 asymptotic), sd/mean 7.41, Var(c)·E g′² = 18.4, arcsine law 0.190 ± 0.002 vs 0.193. The sphere density at 0 is f_c(0) = 3.154, not 3.17. **Not new** (row "ε^{-1/2} finding" below). |
| Exact cases (§2.4) | Position 0 and D4 are fine. The Markov key-chain step (I−βP)(ãI+b̃P)(I−βP) = ãI + ((1−β)²(ã+b̃) − ã)P checks. The recursion itself is not checked numerically, by the answer or by me. |
| Target 2 false: 2^M | **Correct.** Reproduced exactly: 1.9995, 3.997, 7.98, …, 234.4. The factor 2 per block equals Theorem L's exact-diagonal form 1 + Λ/σ, so the form is sharp. |
| Theorem L + Lemma N | **Correct** (Lemma N re-derived). Numerics are in §1. "No compounding iff 2γ ≤ 1" holds only as "if", and no demo block meets it (§1). |
| T6: 28 → 5.6 | **Correct.** The identity Σ_{ij}Δ_{ij}∂²_{ij}p_s = 2p_s(pᵀΔp − (Δp)_s) re-derives, and Grüss gives \|Cov_p\| ≤ δ. It covers unit-diagonal perturbations only, which is what Theorem L needs. m ≈ 1.6 is still the givens' heuristic. |
| RoPE in Theorem D | **Correct** (§2). |
| Theorem B | **Structure correct; its accuracy is overstated** (§2). |
| GQA leaves 𝒯 unchanged | **Correct.** Re-derived for both the JVP and the VJP: the W_o blocks per query head are independent, and under GIA so are the heads' backward fields, so the cross-head terms vanish. What changes is the wk/wv gradients' own statistics. This refines the givens rather than contradicting them. Not checked numerically (pure independence). |
| ε^{-1/2} position-0 "new finding" | **Already known and handled** (§3). Reject `OUTPUT_NORM_EPS_SINGULAR`. |
| Engine spec | **Overbuilt for what it unblocks** (§4). |

## 1. Theorem L on a small pre-norm stack (`t2_thmL.py`)

**Setup.**
- 12 rows (2 sequences × 6 positions), Σ^{l+1} = Σ^l + m²𝒴_l(N(Σ^l)).
- The blocks alternate: a causal-mean mixer through fresh W_v, W_o (Λ = 1, y = 0) and a ReLU MLP (Λ = κ′(1) = ½ = y).
- The recursion matches a width-4000 executed network to 1.8%.
- I computed the exact (linearised) max→max operator norm of a layer-l error into N(Σ^M).

| M, branch variance | actual (layer 0) | Theorem L bound | bound / actual |
|---|---|---|---|
| 8, m = 1 (demo-like) | 0.62 | 19.3 | 31 (layer 7: 2.3) |
| 64, m = 1 | 0.50 | 3.4e4 | 7e4 |
| 4 / 8 / 64, variance 1/M | 0.89 / 0.93 / 0.97 | 2.25 / 2.70 / 3.24 | ≤ 3.4 |
| 4 / 64, variance 1/M² | 1.00 / 1.05 | 1.65 / 1.47 | ≤ 1.7 |

**What holds.**
- The bound holds at every layer.
- "Depth-uniform" is right for α ≥ ½ (branch variance ≤ 1/L). §0 says "1/L branch scaling" and §3.1 says "1/M branch variance": the labels disagree, but both statements are true.
- With worst-case constants at the demos' fixed depth (8 sub-blocks, multiplier 1) it is vacuous, as the answer says. Here the true errors *shrink* with depth while the bound grows.

**γ is never below ½ for the demo's blocks.** For a block with diagonal-constant output and 𝒴(0) = 0, Λ ≥ κ′(1) ≥ κ(1) − κ(0) = y, so γ ≥ 1. This covers SwiGLU and any zero-mean branch. So the content that applies is the power law (σ_M/σ_l)^{2γ} with 2γ ≥ 2.

**Interaction with PR #350 (finite-depth factor S(L)^{-1/2}).**
- **Arm (d): none.** Each pair is at equal depth, so the factor is 1.
- **In general they are disjoint.** Theorem L is an init statement. Its σ_l is the stream variance summed independently (#350's ρ = 0 end). #350's ρ is a trained horizon coherence, which no init bound sees, and neither result informs the other.
- **Depth-uniformity across #350's range.** Theorem L needs per-block branch init variance O(1/L). #350's factor L^{e_ind}(1+(L−1)ρ)^{e_coh−e_ind} lies between the α = ½ and α = 1 ends. So uniformity holds for every ρ, *if* the derivation puts e_ind = −½ and e_coh = −1 on the branch output's init. I did not run that derivation.

## 2. RoPE in Theorem D and Theorem B (`t3_rope.py`)

**Derivation re-done.** The torus commutant gives rotation-scalings, so tr(MᵀM′) = 2Re(m̄m′). The Stein forms of t^p, x^p, w^p (Hermitian) follow, and the slot weights come from differentiating the forward Y⁽³⁾.

**Setup.** One softmax head, d = 6, ω = (1, .5, .2), T = 3, rows at the last position of two sequences. The kernel is C = [[1, c], [c, 1]] ⊗ A, so ρ* = c exactly. Coefficients come from independent single-row draws (8e6), and the direct MC uses 1.6e7 draws.

| c | forward: residual (Y − Y1) | bound ρ*⁵E_r | 𝒯(X): residual (𝒯 − 𝒯1) | planes pooled: residual |
|---|---|---|---|---|
| 0.2 | −8.5e-6 ± 1.1e-5 (1.3e-3) | 5e-6 | 1.2e-4 ± 5e-5 (4.8e-3) | 5.9e-4 |
| 0.4 | 9.0e-5 (1.0e-2) | 1.7e-4 | 8.4e-4 (1.9e-2) | 4.9e-3 |
| 0.7 | 3.1e-3 (7.4e-2) | 3.7e-3 | 3.4e-3 (3.9e-2) | 3.5e-2 |
| 0.9 | 1.2e-2 (1.6e-1) | 1.3e-2 | 1.1e-2 (6.9e-2) | 8.0e-2 |

**Forward.**
- D-RoPE is right. It captures the chaos-3 term to within MC error at c = 0.2 and stays inside the bound wherever the bound resolves.
- Pooling the planes fails by 10–60× the residual, so the plane structure is needed.
- Copy-like kernels (ρ* ≈ 0.9) still leave 7% of Y − Y1, the same story as the givens' referee.

**Backward (Theorem B).**
- "Same arrays, no new moment" is right.
- Slot by slot at c = 0.4 (3 seeds), the formula misses the direct value by 0.2–1.5% (value slot), 2.5–6% (query) and 2–5% (key, where it does not cancel).
- The residual falls about c^{3.5–4} per halving of c, which is the predicted order-4 term.
- The backward truncation is therefore ≈ (5/3)/ρ* times worse than the forward at the same ρ*: 4% at c = 0.4, 16% at 0.9.
- The answer's 0.7% example is a favourable case.

## 3. The ε^{-1/2} position-0 block is not new

- **The same object, with the same constant, is already in the repo:**
  - P79 (2.18)–(2.22): coincident SGD ~ ε^{-½}.
  - P85 (8.7) and (10.2): Q^sign = (3πc/8)ε^{-½}E[…], refereed in `verify/p85.md`.
  - todo R2: "E‖Jᵀg‖² ~ ε^-½ at order 1".
  - #289 (`cl-kappa-row0`): `tp/row0.py` integrates K(s) = ε/(ε+Us²)^{3/2} at the actual ε, and refuses the transverse groups (q, k and upstream), with an executed control showing a ∝ ε^{-½}.
- **Hybrid tok.weight is already refused** on master by this rule. "Keep refused" is the status quo.
- **The answer frames it through Π⁰ (SGD's a).** Under the demos' Adam the first step is sign-like: a is finite (P79), and the ε^{-½} enters through the curvature b (P85 (10.2)).
- **New side finding (outside the answer) for #289's wiring:**
  - `row0.Angle` assumes q, k uniform on the sphere, and `ROW0_REGULAR_JOINT` assumes an even score law.
  - The shipped head is normalize(silu(conv(·))) with quenched taps N(0, ¼). Its position-0 score has E sign(c) = 0.06 / 0.16 / 0.46 at pre-activation std 0.58 / 1 / 2, and f(0) = 3.44–3.77 against the sphere's 3.15 (`t5_row0law.py`).
  - So the ε^{-½} coefficient is 9–20% off.
  - "Gate gain exactly 0 off coincidence" fails, because an odd integrand against a non-even law does not vanish.
  - Fix this before #289's quadrature feeds the estimator.

## 4. Engine spec: what it would unblock, and what to build instead

**What blocks today.** The K/N = 6.14 refusal (PROTOCOL's generated block, both pairs) is the **readout's** particle bias. A readout Gram read as a particle average carries bias affine in K. It is not caused by the mixers.

**Build the remedy already in todo R2 instead of a new kernel engine.** That remedy integrates the readout analytically in `tp.kappa` (P86 (10)–(11): conditioned on the logits, G = (zzᵀ + W)/V with W Wishart).

- It removes K/N inside the existing particle program.
- That program already samples fixed-d_k attention and delta heads and executes their backward.
- With it, out.weight and norm.weight on both sides, and tok.weight on the dense side, would come out with the existing 1/V particle bound (`KAPPA_PARTICLE_BIAS`).
- They would carry no Theorem D/B truncation error (up to 7% forward and 16% backward at copy-like ρ*, uncertified).
- They would need no second sampled head law (≈ 7e14 flops, with a nested 1/V_h bias).

**Don't build the answer's engine.** Its three-backend head-particle law estimates the same Ĉ^L a second time, with an uncertified truncation added.

**What to keep from the answer.**
- Theorem D-RoPE as an optional control variate for cross-sequence blocks. It is unbiased when per-sequence coefficients come from independent draws.
- Th. 1 as the delta mixer's exact read.

**What stays refused.**
- Hybrid tok.weight: row 0 per #289, with the law fix in §3, and positions 1–3, which have no theory.
- A pair then fires with tok.weight in U (unconverted), i.e. 2 of 3 matched groups. Check that arm (d)'s verdict accepts a partial conversion before relying on it.

**Formalise first: Th. 1 in channel-decay WY form, equal to `DELTA_RULE_UNROLL`.**
- It is finite algebra on top of the existing claim.
- It ties to `chunked_delta_rule` (the demos' training path) and to `_scan`. The claim text currently asserts, unproved, that "the chunked kernels compute the same S_t".
- Then Theorem L with Lemma N, once a per-layer kernel certificate exists to consume it. It is correct and small, and can likely reuse `Proofs/Lipschitz.lean`'s product recursion.
- Th. 3 is not worth formalising.
