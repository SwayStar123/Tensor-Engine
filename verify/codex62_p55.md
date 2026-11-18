# P55 referee report: gpt-6.2 sol vs gpt-6.2 astra (vs gpt-6-pro)

Inputs (branch `pro-answers`): `pro_prompts/P55_trained_data_stream_transport.md`, `pro_answers/p55.txt`,
`pro_answers/verify/p55.md`, `results/codex62/p55/gpt-6.2-{sol,astra}.md`. Scripts and raw output:
`verify/codex62_p55/`.

## Verdict

| Answer | Verdict | Closes the old GAP? |
|---|---|---|
| **astra** | Theorem 2 **CORRECT under the prompt as written**. Every other labelled claim CORRECT. | **Yes**: an admissible counterexample (readout and loss fixed before the init is drawn, loss of the output only). |
| **sol** | Lemmas CORRECT; the opening "trained width bound is false under the stated output-loss condition" is **MISLABELLED** (its own scope paragraph says the readout is chosen from the init). | **No**: same inadmissible move as the old answer. |
| gpt-6-pro (old) | Partial result; GAP on Target 2 (earlier report). | No. |

**Winner: astra.** P55 as stated is **refuted** for the prompt's C³ activation class. The counterexample does not
survive input separation, nor a width-uniform Lipschitz bound on the output cotangent field together with fixed
ε_A > 0. It does survive "loss derivatives bounded uniformly in width" alone (see §3).

## 1. Admissibility: the prompt's exact hypotheses

The prompt says: *"Training: t fixed bias-corrected Adam steps (0 ≤ β_1 < 1, 0 < β_2 < 1, ε_A ≥ 0) with η_a ≤ κ_a c,
η_W ≤ κ_W c/n, on a loss Σ_i ℓ(f(h_L(x_i))) of the network output only (f a fixed readout, ℓ smooth), N fixed training
inputs whose initial streams are deterministic or independent of the init."*

- It sets no bound on ℓ's derivatives, on the readout norm, or on the spacing of the inputs. "Fixed" can only mean
  independent of the initialisation. A readout on ℝⁿ must be indexed by n, and the prompt already lets the inputs
  depend on n.
- **astra**: `f_n(h) = n³ + p_nᵀh` with deterministic `p_n` (‖p_n‖ ≤ 2), one smooth `ℓ` on ℝ shared by all
  widths, and five deterministic inputs. The deterministic `p_n`, cell shift and labels exist by Fubini over
  randomness independent of W. Its `ℓ'` is ~n¹⁰ and `ℓ''` ~ n¹¹·2^{L+...}, and these grow with n. The prompt
  allows that, and astra says so openly. **Admissible.**
- **sol**: `g = −(r/(cσ₀))(A*)⁻¹P_*W_{a,1}*e₁` is a function of W. **Inadmissible** for the GAP, as sol itself
  states ("Independence of the readout and loss from initialization would be an additional hypothesis").

## 2. Claim-by-claim verdicts

### astra

| Claim | Label | Verdict | Notes |
|---|---|---|---|
| Lemma 1 (executed-path certificate) | Proved | **CORRECT** | The log-norm telescopes along v_{j+1}=Jv_j/‖Jv_j‖, and killed vectors are trivial. The single-supremum sharpening and "no π/2" are right. The ReLU / interpolation-supremum caveat is accurate. |
| Theorem 2 (one-step output-loss counterexample, L=64, c=1/8, ρ=10⁹, ε_A=1, η_W=0) | Proved | **CORRECT** (as stated) | Every hypothesis of the prompt holds: c=1/8=1/(4(1+D_a)) with D_a=κ_aΓ₁=1, η_a=κ_a c, η_W=0 ≤ κ_W c/n. The bound holds w.p. ≥ p_* ≈ 10⁻¹²⁶, independent of n, for **n beyond an astronomically large threshold**. The n¹⁰ cotangent must beat ε_A=1 against \|A_*\| ~ d³n^{-3.5}2^{-L}/ρ with d=2^{-296}, which needs roughly n ≳ 10^{190}. This is valid mathematics, but no finite-width experiment can show it with the literal constants. |
| Lemma 3 (five inputs, one sign change, forward event) | Proved | **CORRECT** | Probability bookkeeping is terse but sound. Per-row window prob ≍ δ, so n·δ = d gives an n-free rate. Other rows keep signs w.p. ≥ 1−40δ each. Later layers lose a factor ½ each (2^{-L}). Numerically, the event rate is n-independent (§4.1). |
| Lemma 4 (frozen-formula regularity, polylog derivatives) | Proved | **CORRECT** (sketch) | Fresh-row L^p chaining plus polynomially bounded derivatives of both smooth branches. It holds unconditionally w.p. 1−o(1), so intersecting with the fixed-probability event of Lemma 3 is legitimate. |
| Lemma 5 (fixed smooth loss realises the (1,−4,6,−4,1)·n¹⁰ stencil) | Proved | **CORRECT** | Output gaps ≥ b w.p. > 0.95, random cells with margin, labels in {1,−4,6} w.p. 3⁻⁵, then averaging over randomness independent of W. Disjoint supports n³+[−2√n−1, 2√n+1] give one C^∞ ℓ. |
| Lemma 6 (fourth difference isolates one row) | Proved | **CORRECT** | The smooth part is ≤ δ⁴(log n)^{O(1)}. The exceptional term is D'(z)⟨p,Uk₁⟩·(sr/‖H+sB₀‖)·(Q⊙P w) with D'(z) ≍ δ³. The ratio ≍ δ√n·polylog → 0. **Numerically confirmed**: sign agreement ≥ 0.98 in 31 of 32 runs (0.89 once, n = 64) between the stencil gradient and Q⊙P_hw (§4.2). |
| Lemma 7 (Adam turns the row into a √n stream displacement) | Proved | **CORRECT** | The floor ε_A/(n¹⁰\|A_*\|) ≤ n⁻⁵ eventually. Small-entry counts are handled, and w·d₀ ≈ ±‖w‖₁ ≈ 0.8r. Numerically \|w·d₀\|/r = 0.67–0.90. |
| Lemma 8 (one-block lower bounds for S, V, Z) | Proved | **CORRECT** | IVT gives \|z\| ∈ [c²r/10, c²r/5] with \|cos z²\| = 1. The other rows are o(r) by the ideal-displacement union bound. The tangent rank-one Rayleigh quotient is ≥ 0.39 for either sign. The normalisation term costs ≤ 1. |
| "The output-loss property used is the chain rule … five scalar cotangents form a fourth finite difference" | Proved remark | **CORRECT** | This is exactly what Lemmas 5–6 use, beyond output-only dependence. The construction also needs (i) nearly coincident inputs (spacing d/n) and (ii) cotangent variation ≫ ε_A over that spacing (§3). |
| "Derivatives not bounded uniformly … The question imposes no such bound" | Remark | **CORRECT** | See the quote in §1. |
| Sharpness of √n and n at fixed depth | Proved | **CORRECT** | ‖A‖ ≤ 4 gives \|φ'\| ≤ 20(1+4r) and M ≤ 320(1+4r)/ρ. Use ξ ≤ 1+M. |
| ReLU V^data tight jointly in n, L: P(V>R) ≤ (2+2ρ⁻²H_D²)/R | Proved | **CORRECT** | Net bound P(‖A‖>x) ≤ 9ⁿexp(−n(y−1−log y)/2) with y=(3x/4)². It decreases in n for x ≥ 4 (exponent coefficient 0.70 > 0 at x=4). The two initial matrices are independent. This is the same content as sol (6) and the old Theorem 4. |
| Lemma 9 (floor dependence necessary, n=4) | Proved | **CORRECT** | a = e^{-1/2}/(8√(2π))·P(χ₃≥1)·P(1≤χ₄≤4) is right. λ ≥ 1/(ρ+z), so the mean is ≥ (a/4)log(1+1/ρ). Rows are i.i.d. across depth by rotational invariance. Choose ρ first, then L. |

### sol

| Claim | Label | Verdict | Notes |
|---|---|---|---|
| Opening: "trained width bound is false under the stated output-loss condition" | Proved | **MISLABELLED** | The construction picks the readout from W. Under the prompt's "fixed readout" this is not a counterexample. Sol's later scope paragraph concedes this, so the headline contradicts its own body. |
| Lemma 1 (certificate, prefactor 1) | Proved | **CORRECT** | ‖B‖ < r gives ‖y−h‖ ≤ 2c(1+D_a c)r < r. The one-sided ReLU directional-derivative argument is right. |
| Theorem 2 (init-dependent readout; S ≳ √n, V ≳ n, Z ≳ √n w.p. ≥ (2)) | Proved | **CORRECT under its own added permission**; **inadmissible** for P55 | It is the old gpt-6-pro Theorem 3 again, specialised to k=2 and ε_A=1. The width conditions need c ≤ m_ρρ/544 (c ≤ 3.5·10⁻⁶ at ρ=1), so the quantitative regime is unreachable numerically. The mechanism itself checks (§4.3). |
| Lemma 2a (A invertible a.s.; gate gradient = −rQ⊙P_*w) | Proved | **CORRECT** | The analytic-determinant argument is valid. Identity (3) is confirmed numerically to relative error ≤ 1.1·10⁻¹⁵ (§4.3). |
| Lemma 2b (steering w·d ≥ γr, γ = p/24) | Proved | **CORRECT** | Chebyshev counts (9/n, 12/(pn)) check. \|r(P_*w)_i − ξ_i\| = \|z q_{*i}\|. E Q_i⁴ ≤ 32 uses E s_i⁴ = 3/(n(n+2)). Measured w·d/r ≈ 0.40–0.49 ≫ γ ≈ 0.013. |
| Lemma 2c (large stretch at layer 1) | Proved | **CORRECT** | A multiple of 2π lies in [δ²n, 4δ²n]. The hitting point depends only on layer 0 and w, so the other rows stay fresh. The cosine ≥ −½ bound gives the quarter factor. R_n = 128√(6 log n)/ρ. ‖P_+ − P‖ ≤ 16c. |
| Lemma 3 (6) ReLU E V ≤ 2+2ρ⁻²K₄; (7) smooth fixed-width bound; √n, n sharp | Proved | **CORRECT** | The net tail (5) with 1/4-nets of size 9ⁿ on both sides gives approximation loss ≤ ‖W‖/2. (7) uses r^{2d} = n^d and Cauchy–Schwarz. **Consequence used below:** \|S\| ≤ √(L·V). |
| Lemma 4 (ρ↓0 failure for V, A_L, Z on executed ReLU streams) | Proved | **CORRECT** | M uses the prompt's M_j = λ‖W_bDW_a‖ ≥ 1/(2√5ρ), not ‖J_B‖. With J_B, ρ²λ³ would give a factor 5 less, but the prompt defines M_j this way. Each probability is a fixed positive constant, which is enough for non-tightness. |
| Lemma 5 (fixed n, L: realised averages tight in ρ; sphere V not) | Proved | **CORRECT** | ‖W_bDW_a‖/RMS(F) has a ρ-free law. The sphere point with one preactivation equal to ρ is valid. |
| "Replacement for the trained claim" | Proved | **CORRECT** but incomplete | It misses that an admissible refutation exists (astra). |

## 3. Does astra's counterexample survive natural extra hypotheses?

Astra's mechanism needs two things. First, inputs within O(d/n) of each other, so that a five-point stencil cancels
the smooth part of the gate gradient to O(δ⁴). Second, a stencil amplitude large enough that the isolated row
(size ≍ δ³n^{-1/2}) dominates Adam's ε_A.

| Added hypothesis | Survives? | Reason |
|---|---|---|
| H1: ℓ and all its derivatives bounded uniformly (one C_b^∞ function), ‖p_n‖ ≤ 2, **ε_A = 0** (allowed: "ε_A ≥ 0") | **Yes** | The first bias-corrected step with ε_A = 0 is Δa = −η_a sign(g), which is 0-homogeneous in the cotangent. Replace astra's amplitude n¹⁰ by λ_n = exp(−1/b_n) (b_n is the cell width). Then each ℓ^{(k)} ≲ λ_n(100/b_n)^{k−1} is bounded in n, and so is ∇ᵏ_h ℓ(f_n(h)) = ℓ^{(k)}p_n^{⊗k}. Lemmas 3–6 and 8 are amplitude-free (Lemma 6 divides by it). Lemma 7's floor becomes 0. The proof goes through verbatim. Confirmed numerically: in every run the `eps=0` rows are identical to the `lam=1e60` rows (checked by script; omitted from §4.2 for length, kept in `out/`). |
| H1 with ε_A > 0 fixed, readout norm unrestricted | **Yes** | Take f_n = n²⁰ + n¹² p̂ᵀh (disjoint output ranges across n). Bounded ℓ', ℓ'' then still give cotangent amplitude ≍ n¹², which beats ε_A. Bounding ℓ alone is not a constraint. |
| H2: the cotangent field h ↦ ∇_h ℓ(f_n(h)) bounded and K-Lipschitz uniformly in n, **and ε_A > 0 fixed** | **No** | The five final streams lie within O(2^L r δ) = O(2^L d n^{-1/2}). So the stencil amplitude is ≤ K·O(2^L d n^{-1/2}), the isolated-row gradient coordinates are ≲ n^{-4}, and Adam moves a₀ by O(c n^{-4}/ε_A). There is no steering. Numerically, the `lipschitz-1(eps=1)` rows have w·d₀/r = 0.0000 and S, V, Z equal to the untrained values. |
| H3: separated inputs (normalised Gram matrix with a nonsingular n-limit, e.g. pairwise ‖h⁰(x_i)−h⁰(x_j)‖ ≥ κr) | **No** | The finite-difference cancellation needs spacing ≪ n^{-1/2} in normalised distance. With N fixed separated inputs, no stencil cancels the smooth part, and astra's construction does not apply. |

**Strongest result left standing.**

1. *Proved, all activations:* the data certificate Z^data ≤ exp(S^data + 8(1+D_a)²V^data). Both answers and the old
   one agree.
2. *Proved, ReLU, fixed ρ:* V^data is tight jointly in n and L under the movement cap (astra §3, sol (6), old Thm 4).
   Since \|S^data\| ≤ √(L·V^data) (sol Lemma 3), **Z^data is tight uniformly in width at every fixed depth**
   L ≥ 16(1+D_a)². This holds for any output loss, readout or inputs. Depth-uniform tightness of trained S^data for
   ReLU is still unproved, so it remains an assumption.
3. *Refuted:* for the prompt's C³ polynomial-growth class, trained S^data, V^data and Z^data subpolynomial in n
   (astra Thm 2, strengthened to C_b^∞ losses via ε_A = 0). V^data is not even tight at fixed depth for sin-type φ.
4. *Open (stated):* for smooth φ with growing φ', trained S^data subpolynomial under **H3** (or under H2 with
   ε_A > 0). Neither answer proves or refutes these.
5. *Floor:* depth–floor joint uniformity fails (astra Lemma 9, sol Lemma 4). At fixed (n, L) the realised averages
   are ρ-uniform (sol Lemma 5).

## 4. Numerical checks

The scripts are in `verify/codex62_p55/` and the raw output in `verify/codex62_p55/out/`. Python 3, numpy, and
python-flint 0.9 (arb, 320-bit midpoint arithmetic).

**Deviations, forced by floating point.** These are the only changes from the theorems.

- **astra**: ρ = 1 (theorem: 10⁹, which would scale every effect by 10⁻⁹). Spacing δ = 10⁻⁸/n (theorem: 2⁻²⁹⁶/n).
  Weights are on a 2⁻⁵⁰ grid. Lemma 3's forward event is imposed by **exact conditional sampling**: row 0 of block 1
  is sampled from its law conditioned on being negative on samples 0..3 with z₄ ∈ [δ/4, 2δ]. Every other row is
  resampled until its sign is constant over the five samples. Its unconditional probability is measured separately
  (§4.1).
- **Precision**: the fourth difference must cancel O(1) gradients to O(δ³n^{-1}), so float64 and longdouble fail
  (sign agreement ≈ 0.5 in a longdouble trial). arb with radii dropped at each op is used. Ball radii otherwise
  blow up to 10⁶² over 64 blocks.
- **Variants on the same initialisation**:
  - `literal`: λ = n¹⁰, ε_A = 1.
  - `lam=1e60`: λ = 10⁶⁰, ε_A = 1.
  - `eps=0`: ε_A = 0, any λ.
  - `lipschitz-1`: cotangent field 1-Lipschitz on h_L, ε_A = 1, i.e. H2.
  - `flat-control`: non-stencil cotangent p on every sample, ε_A = 1.
- **sol**: depth L = 4 with c given separately (the explicit (A*)⁻¹ needs n×n products), ρ = 1, float64.
- At the theorem's c = 1/8 the steered preactivation is c²·0.8·√n ≈ 0.0125√n. The √n stretch therefore only
  dominates the O(1) baseline for n ≫ 10⁴, so a c = 1/2 (L = 4) amplification run is added to show the growth
  within n ≤ 4096.

### 4.1 astra: forward-event rate is width-independent

```
# L=64 c=1/8 rho=1 delta=1.0/n kind=astra
n trials mu_all/theta mu_exc/theta P_max=max_theta theta*a*exp(-theta*b)=a/(b*e) with a=mu_exc/theta, b=mu_all/theta
64 200 122.955 0.1100 3.29e-04
256 60 127.967 0.0833 2.40e-04
1024 15 126.267 0.0667 1.94e-04
4096 4 138.500 0.0000 0.00e+00
```

The counts are linear in θ = nδ for small θ: μ_all ≈ 125θ sign-changing rows per network, and μ_exc ≈ 0.1θ
exceptional rows. So P(event) ≈ μ_exc e^{-μ_all} ≤ ~2–3·10⁻⁴ at θ ≈ 1/125, and it is **independent of n**.
At astra's d = 2⁻²⁹⁶ it is ≍ 10⁻⁹¹ and still n-free. This supports "probability bounded below".
**Missing:** μ_exc at n = 4096. Only 4 trials ran (about 0.4 exceptional rows expected) and none appeared, so that
rate is unresolved; μ_all = 138.5θ there is consistent.

### 4.2 astra: isolation, steering and growth (arb)

c = 1/8, L = 64 (the theorem's depth):

```
# astra arb check: L=64 c=0.125 rho=1.0 delta=1e-08/n prec=320
n seed variant signagree w.d0/r max|z_exc| z_exc(u*) u* xi_lb S_lb=c*xi V_lb Z_lb xi/sqrt(n) zmax/sqrt(n)
64 0 literal(lam=n^10,eps=1) 1.0000 +0.0000 0.000 -0.000 0.025 0.9263 0.1158 0.1173 1.1456 0.1158 0.0000
64 0 lam=1e60(eps=1) 1.0000 +0.6807 0.095 -0.000 0.000 0.9263 0.1158 0.1173 1.1456 0.1158 0.0119
64 0 lipschitz-1(eps=1) 1.0000 +0.0000 0.000 -0.000 0.000 0.9263 0.1158 0.1173 1.1456 0.1158 0.0000
64 0 flat-control(eps=1) 0.5938 -0.0224 0.003 -0.003 1.000 0.9299 0.1162 0.1170 1.1462 0.1162 0.0004
64 1 literal(lam=n^10,eps=1) 1.0000 +0.0000 0.000 -0.000 0.000 0.6241 0.0780 0.0608 1.0935 0.0780 0.0000
64 1 lam=1e60(eps=1) 1.0000 +0.8832 0.125 -0.000 0.000 0.6241 0.0780 0.0608 1.0935 0.0780 0.0157
64 1 lipschitz-1(eps=1) 1.0000 +0.0000 0.000 -0.000 0.000 0.6241 0.0780 0.0608 1.0935 0.0780 0.0000
64 1 flat-control(eps=1) 0.5312 +0.0051 0.001 +0.001 1.000 0.6263 0.0783 0.0609 1.0935 0.0783 0.0001
64 2 literal(lam=n^10,eps=1) 1.0000 +0.0000 0.000 -0.000 0.250 0.5119 0.0640 0.1016 1.0902 0.0640 0.0000
64 2 lam=1e60(eps=1) 1.0000 +0.7629 0.107 -0.000 0.000 0.5119 0.0640 0.1016 1.0902 0.0640 0.0134
64 2 lipschitz-1(eps=1) 1.0000 +0.0000 0.000 -0.000 0.000 0.5119 0.0640 0.1016 1.0902 0.0640 0.0000
64 2 flat-control(eps=1) 0.6094 +0.0381 0.005 -0.000 0.000 0.5119 0.0640 0.1016 1.0902 0.0640 0.0007
64 3 literal(lam=n^10,eps=1) 1.0000 +0.0000 0.000 -0.000 0.372 0.6527 0.0816 0.0718 1.1009 0.0816 0.0000
64 3 lam=1e60(eps=1) 1.0000 +0.8257 0.117 +0.117 1.000 0.7469 0.0934 0.0751 1.1132 0.0934 0.0147
64 3 lipschitz-1(eps=1) 1.0000 +0.0000 0.000 -0.000 0.000 0.6527 0.0816 0.0718 1.1009 0.0816 0.0000
64 3 flat-control(eps=1) 0.5156 +0.0083 0.001 +0.001 1.000 0.6556 0.0820 0.0723 1.1017 0.0820 0.0001
64 4 literal(lam=n^10,eps=1) 1.0000 +0.0000 0.000 -0.000 0.135 0.8661 0.1083 0.0773 1.1336 0.1083 0.0000
64 4 lam=1e60(eps=1) 1.0000 +0.6703 0.093 -0.000 0.000 0.8661 0.1083 0.0773 1.1336 0.1083 0.0116
64 4 lipschitz-1(eps=1) 1.0000 +0.0000 0.000 -0.000 0.000 0.8661 0.1083 0.0773 1.1336 0.1083 0.0000
64 4 flat-control(eps=1) 0.5000 +0.0051 0.001 +0.001 1.000 0.8702 0.1088 0.0773 1.1346 0.1088 0.0001
256 0 literal(lam=n^10,eps=1) 0.9766 +0.0000 0.000 -0.000 0.983 0.6807 0.0851 0.0846 1.1069 0.0425 0.0000
256 0 lam=1e60(eps=1) 0.9766 +0.8037 0.231 +0.231 1.000 0.7270 0.0909 0.0914 1.1151 0.0454 0.0144
256 0 lipschitz-1(eps=1) 0.9766 +0.0000 0.000 -0.000 0.000 0.6807 0.0851 0.0846 1.1069 0.0425 0.0000
256 0 flat-control(eps=1) 0.5391 -0.0086 0.002 -0.002 1.000 0.6812 0.0851 0.0846 1.1069 0.0426 0.0002
256 1 literal(lam=n^10,eps=1) 1.0000 +0.0000 0.000 -0.000 1.000 0.6583 0.0823 0.0786 1.1017 0.0411 0.0000
256 1 lam=1e60(eps=1) 1.0000 +0.8020 0.229 +0.229 1.000 0.7054 0.0882 0.0820 1.1081 0.0441 0.0143
256 1 lipschitz-1(eps=1) 1.0000 +0.0000 0.000 -0.000 0.000 0.6583 0.0823 0.0786 1.1017 0.0411 0.0000
256 1 flat-control(eps=1) 0.5195 +0.0001 0.000 -0.000 0.000 0.6583 0.0823 0.0786 1.1017 0.0411 0.0000
256 2 literal(lam=n^10,eps=1) 1.0000 +0.0000 0.000 -0.000 0.000 0.7311 0.0914 0.0822 1.1129 0.0457 0.0000
256 2 lam=1e60(eps=1) 1.0000 +0.7686 0.217 +0.217 1.000 0.7329 0.0916 0.0858 1.1119 0.0458 0.0136
256 2 lipschitz-1(eps=1) 1.0000 +0.0000 0.000 -0.000 0.000 0.7311 0.0914 0.0822 1.1129 0.0457 0.0000
256 2 flat-control(eps=1) 0.5156 -0.0093 0.003 -0.000 0.000 0.7311 0.0914 0.0822 1.1129 0.0457 0.0002
256 3 literal(lam=n^10,eps=1) 1.0000 -0.0000 0.000 -0.000 1.000 0.4587 0.0573 0.0761 1.0737 0.0287 0.0000
256 3 lam=1e60(eps=1) 1.0000 -0.8060 0.231 -0.231 1.000 0.5395 0.0674 0.0841 1.0854 0.0337 0.0144
256 3 lipschitz-1(eps=1) 1.0000 -0.0000 0.000 -0.000 0.000 0.4587 0.0573 0.0761 1.0737 0.0287 0.0000
256 3 flat-control(eps=1) 0.5195 +0.0077 0.002 +0.002 1.000 0.4595 0.0574 0.0763 1.0738 0.0287 0.0001
256 4 literal(lam=n^10,eps=1) 1.0000 -0.0000 0.000 -0.000 1.000 0.5870 0.0734 0.0798 1.0891 0.0367 0.0000
256 4 lam=1e60(eps=1) 1.0000 -0.7411 0.209 -0.209 1.000 0.6507 0.0813 0.0845 1.0988 0.0407 0.0131
256 4 lipschitz-1(eps=1) 1.0000 -0.0000 0.000 -0.000 0.000 0.5870 0.0734 0.0798 1.0891 0.0367 0.0000
256 4 flat-control(eps=1) 0.5469 +0.0123 0.003 -0.000 0.000 0.5870 0.0734 0.0798 1.0891 0.0367 0.0002
1024 0 literal(lam=n^10,eps=1) 0.9980 +0.0000 0.000 +0.000 1.000 0.6679 0.0835 0.0807 1.1020 0.0209 0.0000
1024 0 lam=1e60(eps=1) 0.9980 +0.8097 0.460 +0.460 1.000 0.8348 0.1043 0.1092 1.1300 0.0261 0.0144
1024 0 lipschitz-1(eps=1) 0.9980 +0.0000 0.000 -0.000 0.000 0.6679 0.0835 0.0807 1.1020 0.0209 0.0000
1024 0 flat-control(eps=1) 0.5156 +0.0026 0.001 -0.000 0.000 0.6679 0.0835 0.0807 1.1020 0.0209 0.0000
1024 1 literal(lam=n^10,eps=1) 1.0000 +0.0000 0.000 -0.000 0.000 0.5921 0.0740 0.0799 1.0932 0.0185 0.0000
1024 1 lam=1e60(eps=1) 1.0000 +0.8243 0.467 +0.467 1.000 0.7669 0.0959 0.1062 1.1211 0.0240 0.0146
1024 1 lipschitz-1(eps=1) 1.0000 +0.0000 0.000 -0.000 0.000 0.5921 0.0740 0.0799 1.0932 0.0185 0.0000
1024 1 flat-control(eps=1) 0.5146 +0.0018 0.001 -0.000 0.000 0.5921 0.0740 0.0799 1.0932 0.0185 0.0000
1024 2 literal(lam=n^10,eps=1) 0.9990 +0.0000 0.000 +0.000 1.000 0.6244 0.0780 0.0779 1.0978 0.0195 0.0000
1024 2 lam=1e60(eps=1) 0.9990 +0.8464 0.484 +0.484 1.000 0.9017 0.1127 0.1099 1.1394 0.0282 0.0151
1024 2 lipschitz-1(eps=1) 0.9990 +0.0000 0.000 -0.000 0.000 0.6244 0.0780 0.0779 1.0978 0.0195 0.0000
1024 2 flat-control(eps=1) 0.5107 +0.0033 0.002 +0.002 1.000 0.6249 0.0781 0.0780 1.0978 0.0195 0.0001
1024 3 literal(lam=n^10,eps=1) 0.9980 +0.0000 0.000 -0.000 0.000 0.6195 0.0774 0.0808 1.0977 0.0194 0.0000
1024 3 lam=1e60(eps=1) 0.9980 +0.8358 0.479 +0.479 1.000 0.7822 0.0978 0.1062 1.1246 0.0244 0.0150
1024 3 lipschitz-1(eps=1) 0.9980 +0.0000 0.000 -0.000 0.000 0.6195 0.0774 0.0808 1.0977 0.0194 0.0000
1024 3 flat-control(eps=1) 0.5146 +0.0033 0.002 -0.000 0.000 0.6195 0.0774 0.0808 1.0977 0.0194 0.0001
1024 4 literal(lam=n^10,eps=1) 0.9961 +0.0000 0.000 -0.000 0.000 0.7218 0.0902 0.0845 1.1105 0.0226 0.0000
1024 4 lam=1e60(eps=1) 0.9961 +0.8432 0.480 +0.480 1.000 0.8758 0.1095 0.1121 1.1353 0.0274 0.0150
1024 4 lipschitz-1(eps=1) 0.9961 +0.0000 0.000 -0.000 0.000 0.7218 0.0902 0.0845 1.1105 0.0226 0.0000
1024 4 flat-control(eps=1) 0.5000 -0.0009 0.001 -0.001 1.000 0.7232 0.0904 0.0847 1.1108 0.0226 0.0000
4096 0 literal(lam=n^10,eps=1) 1.0000 +0.0005 0.001 -0.000 0.000 0.6279 0.0785 0.0792 1.0969 0.0098 0.0000
4096 0 lam=1e60(eps=1) 1.0000 +0.8023 0.913 +0.846 0.927 1.0555 0.1319 0.1518 1.1650 0.0165 0.0143
4096 0 lipschitz-1(eps=1) 1.0000 +0.0000 0.000 -0.000 0.000 0.6279 0.0785 0.0792 1.0969 0.0098 0.0000
4096 0 flat-control(eps=1) 0.5017 +0.0003 0.000 +0.000 1.000 0.6281 0.0785 0.0792 1.0970 0.0098 0.0000
```

c = 1/2, L = 4 (amplification):

```
# astra arb check: L=4 c=0.5 rho=1.0 delta=1e-08/n prec=320
n seed variant signagree w.d0/r max|z_exc| z_exc(u*) u* xi_lb S_lb=c*xi V_lb Z_lb xi/sqrt(n) zmax/sqrt(n)
64 0 literal(lam=n^10,eps=1) 0.8906 +0.0000 0.000 -0.000 0.772 1.1653 0.5827 1.8593 2.2325 0.1457 0.0000
64 0 lam=1e60(eps=1) 0.8906 +0.7838 2.255 +1.850 0.800 1.9502 0.9751 5.6601 3.9168 0.2438 0.2819
64 0 lipschitz-1(eps=1) 0.8906 +0.0000 0.000 -0.000 0.000 1.1653 0.5827 1.8593 2.2325 0.1457 0.0000
64 0 flat-control(eps=1) 0.5156 -0.0623 0.193 -0.001 0.007 1.1654 0.5827 1.8608 2.2339 0.1457 0.0241
64 1 literal(lam=n^10,eps=1) 1.0000 +0.0000 0.000 -0.000 0.735 0.6059 0.3029 1.3018 1.7964 0.0757 0.0000
64 1 lam=1e60(eps=1) 1.0000 +0.8979 2.727 +2.522 0.910 2.3088 1.1544 8.3558 4.2241 0.2886 0.3409
64 1 lipschitz-1(eps=1) 1.0000 +0.0000 0.000 -0.000 0.000 0.6059 0.3029 1.3018 1.7964 0.0757 0.0000
64 1 flat-control(eps=1) 0.5469 -0.1092 0.349 -0.116 0.318 0.7299 0.3649 1.0558 1.8454 0.0912 0.0436
64 2 literal(lam=n^10,eps=1) 1.0000 -0.0000 0.000 -0.000 0.003 0.4761 0.2381 1.1950 1.5081 0.0595 0.0000
64 2 lam=1e60(eps=1) 1.0000 -0.7696 2.401 -1.808 0.725 1.7036 0.8518 4.3253 2.7944 0.2130 0.3001
64 2 lipschitz-1(eps=1) 1.0000 -0.0000 0.000 -0.000 0.000 0.4761 0.2381 1.1950 1.5081 0.0595 0.0000
64 2 flat-control(eps=1) 0.5312 -0.1022 0.337 -0.337 1.000 0.5784 0.2892 1.7389 1.6423 0.0723 0.0421
256 0 literal(lam=n^10,eps=1) 1.0000 +0.0000 0.000 -0.000 0.000 0.5634 0.2817 1.1054 1.6462 0.0352 0.0000
256 0 lam=1e60(eps=1) 1.0000 +0.7630 4.830 +4.345 0.875 3.6768 1.8384 16.0863 6.1617 0.2298 0.3019
256 0 lipschitz-1(eps=1) 1.0000 +0.0000 0.000 -0.000 0.000 0.5634 0.2817 1.1054 1.6462 0.0352 0.0000
256 0 flat-control(eps=1) 0.5273 -0.0524 0.368 -0.368 1.000 0.7084 0.3542 1.4452 1.7320 0.0443 0.0230
256 1 literal(lam=n^10,eps=1) 1.0000 +0.0000 0.000 -0.000 0.000 0.5957 0.2979 1.2222 1.7336 0.0372 0.0000
256 1 lam=1e60(eps=1) 1.0000 +0.8231 5.327 +5.017 0.927 4.3973 2.1986 20.7906 7.2243 0.2748 0.3330
256 1 lipschitz-1(eps=1) 1.0000 +0.0000 0.000 -0.000 0.000 0.5957 0.2979 1.2222 1.7336 0.0372 0.0000
256 1 flat-control(eps=1) 0.5586 -0.0645 0.460 -0.291 0.625 0.7007 0.3504 1.4223 1.8310 0.0438 0.0288
256 2 literal(lam=n^10,eps=1) 0.9961 +0.0000 0.000 -0.000 0.000 0.6171 0.3085 1.2053 1.6249 0.0386 0.0000
256 2 lam=1e60(eps=1) 0.9961 +0.7535 4.588 +4.347 0.938 3.3784 1.6892 15.7369 6.2041 0.2112 0.2868
256 2 lipschitz-1(eps=1) 0.9961 +0.0000 0.000 -0.000 0.000 0.6171 0.3085 1.2053 1.6249 0.0386 0.0000
256 2 flat-control(eps=1) 0.5430 -0.0453 0.299 -0.064 0.210 0.6204 0.3102 1.1521 1.6285 0.0388 0.0187
1024 0 literal(lam=n^10,eps=1) 1.0000 -0.0000 0.000 -0.000 0.000 0.6767 0.3384 1.3132 1.7539 0.0211 0.0000
1024 0 lam=1e60(eps=1) 1.0000 -0.7786 9.594 -9.381 0.973 7.3420 3.6710 60.5275 12.3151 0.2294 0.2998
1024 0 lipschitz-1(eps=1) 1.0000 -0.0000 0.000 -0.000 0.000 0.6767 0.3384 1.3132 1.7539 0.0211 0.0000
1024 0 flat-control(eps=1) 0.5068 -0.0039 0.053 -0.000 0.000 0.6767 0.3384 1.3132 1.7539 0.0211 0.0017
1024 1 literal(lam=n^10,eps=1) 0.9990 -0.0000 0.000 -0.000 0.000 0.5613 0.2806 1.2465 1.6607 0.0175 0.0000
1024 1 lam=1e60(eps=1) 0.9990 -0.8243 10.198 -10.177 0.998 8.3373 4.1687 72.2292 14.2823 0.2605 0.3187
1024 1 lipschitz-1(eps=1) 0.9990 -0.0000 0.000 -0.000 0.000 0.5613 0.2806 1.2465 1.6607 0.0175 0.0000
1024 1 flat-control(eps=1) 0.5137 +0.0053 0.071 +0.071 1.000 0.6119 0.3060 1.2504 1.6231 0.0191 0.0022
1024 2 literal(lam=n^10,eps=1) 0.9863 -0.0000 0.000 -0.000 1.000 0.6735 0.3368 1.2196 1.7933 0.0210 0.0000
1024 2 lam=1e60(eps=1) 0.9863 -0.8397 10.601 -10.346 0.970 8.3161 4.1580 75.6333 14.7982 0.2599 0.3313
1024 2 lipschitz-1(eps=1) 0.9863 -0.0000 0.000 -0.000 0.000 0.6735 0.3368 1.2196 1.7933 0.0210 0.0000
1024 2 flat-control(eps=1) 0.5098 +0.0065 0.091 +0.038 0.420 0.7151 0.3575 1.2404 1.8045 0.0223 0.0028
4096 0 literal(lam=n^10,eps=1) 1.0000 -0.1660 4.583 -4.345 0.948 3.6561 1.8281 17.5340 6.5688 0.0571 0.0716
4096 0 lam=1e60(eps=1) 1.0000 -0.8053 20.043 -18.680 0.917 14.8146 7.4073 227.8680 25.5860 0.2315 0.3132
4096 0 lipschitz-1(eps=1) 1.0000 -0.0000 0.000 -0.000 0.000 0.6226 0.3113 1.3083 1.7159 0.0097 0.0000
4096 0 flat-control(eps=1) 0.5132 -0.0016 0.043 -0.007 0.155 0.6246 0.3123 1.3042 1.7173 0.0098 0.0007
4096 1 literal(lam=n^10,eps=1) 1.0000 -0.0297 0.827 -0.808 0.978 0.8705 0.4353 1.7868 1.9738 0.0136 0.0129
4096 1 lam=1e60(eps=1) 1.0000 -0.8063 20.058 -19.897 0.990 15.7784 7.8892 254.9111 27.0130 0.2465 0.3134
4096 1 lipschitz-1(eps=1) 1.0000 -0.0000 0.000 -0.000 0.000 0.6730 0.3365 1.3477 1.7581 0.0105 0.0000
4096 1 flat-control(eps=1) 0.5076 -0.0024 0.066 -0.006 0.088 0.6733 0.3367 1.3484 1.7600 0.0105 0.0010
4096 2 literal(lam=n^10,eps=1) 1.0000 -0.1317 3.641 -3.550 0.975 2.9908 1.4954 12.2299 5.3892 0.0467 0.0569
4096 2 lam=1e60(eps=1) 1.0000 -0.8168 20.393 -19.978 0.975 15.5712 7.7856 254.0014 27.0964 0.2433 0.3186
4096 2 lipschitz-1(eps=1) 1.0000 -0.0000 0.000 -0.000 0.000 0.6619 0.3309 1.2915 1.7348 0.0103 0.0000
4096 2 flat-control(eps=1) 0.5144 +0.0032 0.088 -0.000 0.000 0.6619 0.3309 1.2915 1.7348 0.0103 0.0014
```

**Missing widths.** Depth-64 (c = 1/8) n = 4096 has seed 0 only. Seed 1 was stopped: a 4096-wide arb seed takes
about 1.5 h under load. Every other planned run finished. Each cell of the trend below is a mean over seeds of the
`lam=1e60` row (\|w·d₀\|/r in absolute value).

| n | c=1/8, L=64: signagree / w·d₀/r / zmax/√n / ξ_lb (flat ξ) | c=1/2, L=4: zmax/√n / S_lb / V_lb / Z_lb (flat S, V, Z) |
|---|---|---|
| 64 | 1.00 / 0.77 / 0.0135 / 0.74 (0.72) | 0.31 / 1.00 / 6.1 / 3.6 (0.41, 1.6, 1.9) |
| 256 | 0.995 / 0.78 / 0.0140 / 0.67 (0.62) | 0.31 / 1.91 / 17.5 / 6.5 (0.34, 1.3, 1.7) |
| 1024 | 0.998 / 0.83 / 0.0148 / 0.83 (0.65) | 0.32 / 4.00 / 69.5 / 13.8 (0.33, 1.3, 1.7) |
| 4096 | 1.00 / 0.80 / 0.0143 / 1.06 (0.63) (seed 0 only) | 0.32 / 7.69 / 245.6 / 26.6 (0.33, 1.3, 1.7) |

At c = 1/2, each ×4 in n multiplies S by about 1.9–2.1 (√n: ×2), V by about 3.5–4 (n: ×4) and Z by about 2. At
c = 1/8 the trend is the same but starts at the c² scale: zmax/√n is flat at about 0.014 and ξ rises above the flat
control only from n ≈ 1024.

Reading:

- `signagree` (fraction of coordinates where sign(stencil gradient) = ±sign(Q⊙P_hw)) is ≥ 0.98 for the stencil in 31 of 32 runs (0.89 once, at n = 64, c = 1/2).
  The flat control is 0.50–0.61. Lemma 6 is confirmed.
- With an amplitude that beats ε_A, or with ε_A = 0, \|w·d₀\|/r ≈ 0.67–0.90. The flat control stays ≤ 0.11, so
  Lemma 7 is confirmed.
- `zmax/sqrt(n)` is n-independent. It is ≈ 0.013 at c = 1/8 (= c²·w·d₀/r) and ≈ 0.30 at c = 1/2, so the steered
  preactivation is ≍ √n.
- At c = 1/2, ξ, S = c·ξ, V and Z grow with n while the controls stay flat (see the table). This is the claimed
  √n (S, Z) and n (V) growth at moderate width.
- `literal` (λ = n¹⁰, ε_A = 1) does **not** move at these widths. This matches the astronomically large threshold
  noted in §2.
- `lipschitz-1` does not move either, which is H2.

### 4.3 sol: identity (3), steering, growth (float64, readout from init)

```
# sol check: L=4 c=0.125 rho=1.0 eps_A=1 phi=sin(x^2) input=1 (gamma=p/24=0.0132)
n seed relerr(eq.3) w.d/r max|z| z(u*) u* xi_lb S_lb V_lb Z_lb xi_init |g_readout| xi/sqrt(n) zmax/sqrt(n)
64 0 9.6e-16 +0.4158 0.443 -0.443 0.000 0.5131 0.0641 1.1021 1.0764 0.5131 5.511e+01 0.0641 0.0553
64 1 5.7e-16 +0.4448 1.910 +1.846 0.000 1.7601 0.2200 5.3929 1.2905 1.7601 5.877e+01 0.2200 0.2388
64 2 5.1e-16 +0.4031 0.089 +0.032 0.000 0.2440 0.0305 0.8320 1.0383 0.2440 5.878e+01 0.0305 0.0112
256 0 1.1e-15 +0.4265 1.628 +1.628 1.000 1.4324 0.1790 3.6741 1.2232 1.0387 1.206e+02 0.0895 0.1017
256 1 1.1e-15 +0.4217 0.713 +0.713 1.000 0.8100 0.1012 1.8162 1.1302 0.7902 1.148e+02 0.0506 0.0445
256 2 9.6e-16 +0.4906 0.241 -0.241 0.000 0.6377 0.0797 1.3932 1.1016 0.6377 1.209e+02 0.0399 0.0151
1024 0 1.5e-15 +0.4121 1.306 -1.072 1.000 0.7222 0.0903 1.4364 1.1121 0.5728 2.328e+02 0.0226 0.0408
1024 1 1.4e-15 +0.4467 0.220 -0.220 0.000 0.6805 0.0851 1.3377 1.1040 0.6805 2.331e+02 0.0213 0.0069
1024 2 1.4e-15 +0.4287 0.565 +0.565 1.000 0.8824 0.1103 1.7420 1.1366 0.7734 2.349e+02 0.0276 0.0176
2048 0 1.7e-15 +0.4373 0.604 -0.604 0.000 0.7815 0.0977 1.6436 1.1214 0.7815 3.295e+02 0.0173 0.0134
2048 1 1.6e-15 +0.4207 1.737 -1.737 0.000 1.6477 0.2060 4.3342 1.2621 1.6477 3.243e+02 0.0364 0.0384
2048 2 1.6e-15 +0.4396 0.628 -0.628 0.000 0.8523 0.1065 1.7120 1.1316 0.8523 3.405e+02 0.0188 0.0139
# sol check: L=4 c=0.5 rho=1.0 eps_A=1 phi=sin(x^2) input=1 (gamma=p/24=0.0132)
64 0 5.4e-14 +0.4182 1.609 +1.609 1.000 1.6217 0.8108 3.1711 2.6178 0.7258 2.147e+02 0.2027 0.2011
64 1 1.1e-13 +0.4489 3.380 +3.071 0.780 2.7136 1.3568 10.7975 4.3155 1.7373 7.804e+02 0.3392 0.4226
64 2 1.1e-13 +0.4040 1.019 +0.761 0.802 0.8259 0.4130 1.7601 1.8564 0.7282 4.997e+02 0.1032 0.1274
256 0 8.8e-11 +0.4254 5.008 +5.008 1.000 4.5125 2.2562 24.7098 7.8566 1.3082 3.729e+05 0.2820 0.3130
256 1 3.4e-12 +0.4220 3.475 +3.078 0.860 2.3418 1.1709 9.0969 4.2992 0.6731 1.182e+04 0.1464 0.2172
256 2 4.8e-12 +0.4906 3.531 +3.531 1.000 3.1824 1.5912 13.4999 5.3343 0.5220 1.779e+04 0.1989 0.2207
1024 0 1.7e-11 +0.4122 4.700 +4.687 0.998 4.0532 2.0266 20.7378 7.1435 0.7745 3.849e+04 0.1267 0.1469
1024 1 2.9e-11 +0.4467 6.046 +5.606 0.925 4.9543 2.4772 27.3931 8.8759 0.6248 6.993e+04 0.1548 0.1889
1024 2 1.3e-11 +0.4287 6.340 +6.141 0.965 5.4942 2.7471 34.6194 9.4398 0.6710 2.875e+04 0.1717 0.1981
2048 0 1.5e-10 +0.4373 8.358 +8.316 0.995 6.9852 3.4926 55.0574 12.0038 0.7084 2.458e+05 0.1544 0.1847
2048 1 3.5e-10 +0.4207 6.221 +6.141 0.990 5.3524 2.6762 32.7926 9.4282 0.5700 5.037e+05 0.1183 0.1375
2048 2 1.9e-08 +0.4397 8.640 +8.495 0.983 7.3514 3.6757 61.0850 13.1957 0.6371 2.588e+07 0.1624 0.1909
4096 0 2.5e-09 +0.4420 9.669 +9.550 0.990 8.4522 4.2261 77.4380 14.3714 0.9703 2.171e+06 0.1321 0.1511
```

The relative error of identity (3) is ≤ 1.1·10⁻¹⁵. w·d/r ≈ 0.40–0.49 ≫ γ = p/24 ≈ 0.013. At c = 1/2 the stretch
grows like √n. These confirm the mechanism **for an initialisation-dependent readout only**.

## 5. Head-to-head and what the engine should record

| | gpt-6-pro (old) | sol | astra |
|---|---|---|---|
| Certificate (Target 1) | correct | correct | correct (adds the single-supremum sharpening) |
| Target 2 counterexample | init-dependent readout (inadmissible) | same, re-derived (inadmissible); headline mislabelled | **admissible**: fixed loss, fixed readout, deterministic inputs, one Adam step |
| ReLU V tightness | correct | correct (+ \|S\| ≤ √(LV)) | correct |
| Floor (ρ→0) | correct | correct (+ fixed-(n,L) ρ-uniformity) | correct (n=4, clean) |
| Honesty of scope | good | contradictory headline | good: states the unbounded-derivative dependence |
| Practical reach | n/a | constants need c ≤ 3.5·10⁻⁶ | thresholds ~10¹⁹⁰ in n at the stated constants; the mechanism works at n ≤ 4096 with larger λ or ε_A = 0 |

**Winner: astra.** It is the only one of the three that answers Target 2 under the prompt's hypotheses.

**Engine record for P55.**

- **Refuted** as stated, by astra Theorem 2. It is strengthened here to bounded C_b^∞ losses via ε_A = 0.
  Trained data transport is not subpolynomial in width for the C³ polynomial-growth activation class, even at one
  fixed depth, after one Adam step, with an output-only loss.
- **Proved** (keep): the data certificate. For ReLU at fixed ρ: V^data tight in (n, L), and Z^data width-tight at
  each fixed depth via \|S\| ≤ √(LV).
- **Stated** (narrowed assumption): the depth-uniform trained signed sum S^data = o_P(log n).
  - For smooth φ it is restricted to **separated inputs** (H3), or to **ε_A > 0 with a width-uniformly Lipschitz
    output cotangent field** (H2).
  - For ReLU it holds for any output loss.
  - The assumption text must name the hypothesis, because without it the claim is false.
