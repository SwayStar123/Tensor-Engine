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
| Lemma 6 (fourth difference isolates one row) | Proved | **CORRECT** | The smooth part is ≤ δ⁴(log n)^{O(1)}. The exceptional term is D'(z)⟨p,Uk₁⟩·(sr/‖H+sB₀‖)·(Q⊙P w) with D'(z) ≍ δ³. The ratio ≍ δ√n·polylog → 0. **Numerically confirmed**: sign agreement 0.98–1.00 between the stencil gradient and Q⊙P_hw (§4.2). |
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
| H1: ℓ and all its derivatives bounded uniformly (one C_b^∞ function), ‖p_n‖ ≤ 2, **ε_A = 0** (allowed: "ε_A ≥ 0") | **Yes** | The first bias-corrected step with ε_A = 0 is Δa = −η_a sign(g), which is 0-homogeneous in the cotangent. Replace astra's amplitude n¹⁰ by λ_n = exp(−1/b_n) (b_n is the cell width). Then each ℓ^{(k)} ≲ λ_n(100/b_n)^{k−1} is bounded in n, and so is ∇ᵏ_h ℓ(f_n(h)) = ℓ^{(k)}p_n^{⊗k}. Lemmas 3–6 and 8 are amplitude-free (Lemma 6 divides by it). Lemma 7's floor becomes 0. The proof goes through verbatim. Confirmed numerically: the `eps=0(any lam)` rows equal the `lam=1e60` rows (§4.2). |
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

RAW_EVENT

The counts are linear in θ = nδ for small θ: μ_all ≈ 125θ sign-changing rows per network, and μ_exc ≈ 0.1θ
exceptional rows. So P(event) ≈ μ_exc e^{-μ_all} ≤ ~2–3·10⁻⁴ at θ ≈ 1/125, and it is **independent of n**.
At astra's d = 2⁻²⁹⁶ it is ≍ 10⁻⁹¹ and still n-free. This supports "probability bounded below".

### 4.2 astra: isolation, steering and growth (arb)

c = 1/8, L = 64 (the theorem's depth):

RAW_C8

c = 1/2, L = 4 (amplification):

RAW_C2

Reading:

- `signagree` (fraction of coordinates where sign(stencil gradient) = ±sign(Q⊙P_hw)) is 0.98–1.00 for the stencil.
  The flat control is ≈ 0.5. Lemma 6 is confirmed.
- With an amplitude that beats ε_A, or with ε_A = 0, \|w·d₀\|/r ≈ 0.67–0.90. The flat control is ≈ 0.01, so
  Lemma 7 is confirmed.
- `zmax/sqrt(n)` is n-independent. It is ≈ 0.013 at c = 1/8 (= c²·w·d₀/r) and ≈ 0.30 at c = 1/2, so the steered
  preactivation is ≍ √n.
- At c = 1/2, ξ, S = c·ξ, V and Z grow with n while the controls stay flat (see the table). This is the claimed
  √n (S, Z) and n (V) growth at moderate width.
- `literal` (λ = n¹⁰, ε_A = 1) does **not** move at these widths. This matches the astronomically large threshold
  noted in §2.
- `lipschitz-1` does not move either, which is H2.

### 4.3 sol: identity (3), steering, growth (float64, readout from init)

RAW_SOL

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
