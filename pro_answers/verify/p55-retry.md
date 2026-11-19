# P55 retry referee report (gpt-6-pro, `p55-retry.txt`)

Inputs: `pro_prompts/P55_trained_data_stream_transport.md`, `pro_answers/p55-retry.txt`. Context: `p55.txt`,
`verify/p55.md` (GAP: readout chosen from the init) and `verify/codex62_p55.md` (astra's admissible counterexample).
Scripts and raw output: `C:/Users/ASUS/AppData/Local/Temp/claude/.../scratchpad/ref_p55r/` (`hp_check.py`,
`thresholds.py`, `out/`). These are not in the repo.

## Verdict

**The retry closes Target 2 with an admissible counterexample.** It is valid as stated. It is cleaner than astra's,
and it is strictly stronger in one regime only. It does not survive separated inputs, and it does not survive
ε_A > 0 with a cotangent bounded uniformly in width. Its rigorous width threshold is about 10^(10^4268), far worse
than astra's. At moderate width the mechanism is confirmed numerically with large margins.

## 1. Claim-by-claim verdicts

| Claim | Label | Verdict | Notes |
|---|---|---|---|
| Headline: certificate holds; trained theorem false for the C³ class with a deterministic readout and an init-independent loss | Proved | **CORRECT** | See Theorem 15. |
| Scope paragraph (needs the C³ non-C⁴ kink and shrinking separations; no claim for analytic φ, nondegenerate Gram, or ReLU) | Proved | **CORRECT** | This is an accurate account of what the construction uses. |
| "All assertions proved; no numerical or heuristic evidence" | — | **MISLABELLED (minor)** | Appendices A–B assert their constants (Hölder brackets, "fewer than 3125 Faà di Bruno terms", the 945 coefficients) rather than derive them. See the GAP row below. |
| Lemma 1 (denominators ≥ r/2) | Proved | **CORRECT** | ‖B‖ < r, and ‖a‖∞ ≤ 1 + D_a c ≤ 1 + D_a. |
| J_B = λQ_F W_bDW_a, ‖Q_F‖ ≤ 1 | Proved | **CORRECT** | |
| Theorem 2 (data certificate, no π/2) | Proved | **CORRECT** | Telescoping log-norm along the normalised path. The same as astra's and the old answer's. |
| ReLU derivative convention | Proved | **CORRECT** | |
| Exponentiation requirement (1.2): S + K_aV = o_P(log n) is needed, not n^{o(1)} | Proved | **CORRECT** | |
| Def. 3: φ = σ(sin x^k + x\|x\|³e^{−x²}), k ≥ 7 odd: odd, C³, \|φ\| ≤ 2σ, φ⁗ jump 48σ | Proved | **CORRECT** | φ' − 4σ\|x\|³ ∈ C⁴, because the remaining terms are O(\|x\|⁵). Max x⁴e^{−x²} = 4e^{−2}. |
| (2.4): the 16-input loss is exactly the fourth difference | Proved | **CORRECT** | Every block is odd for every (a, W), so h_L(−x) = −h_L(x). The code evaluates the negated inputs directly, not through symmetry, and the prediction matches to 10⁻²³ (§4). |
| Def. 4 constants | Proved | **CORRECT** | Evaluated (k=7, ρ=1, κ_a=1, L=4096): κ₀ = 8.10e−6, ω = 3.02e−14, ε_c = 2.38e−22, σ_max = 9.17e−19, K_sig = 3.50e−24, θ₀ = 6.33e−49. |
| Lemma 5 (small-amplitude tangent perturbation, (2.8)) | Proved | **CORRECT** | Row-wise independence of (W_ah)_j and (W_az)_j for h ⊥ z. The iteration is along a predictable path. |
| Lemma 6 (curve control) | Proved | **CORRECT modulo Appendix A** | The slope part follows from Lemma 5 and (2.6). Measured ν = ‖h₁'‖/√n = 1.0000 in every run at σ = 1e−6. |
| Lemma 7 (qualified-row probability ≥ κ₀δ; any zero ≤ 8δ) | Proved | **CORRECT** | Z ⊥ Z' because h ⊥ h'. The density bounds check: e^{−8}/(2√(2π)) · φ_G(1)δ = 2κ₀δ. 16/π + o(1) < 8. |
| Lemma 8 (\|u·Qp₂\| ≥ 1/(8√n) with probability ≥ 1/8) | Proved | **CORRECT** | φ(0) = 0 removes u from F₁, h₂ and the suffix at the root. Rotations fixing E = span(𝟙, v) preserve the event. The fresh-suffix bound holds uniformly over the entering point, so nothing is divided by the rare probability. Measured √n\|u·Qp₂\| ∈ [0.19, 1.05] in all 14 runs. |
| Lemma 9 (sole-zero event ≥ κ₀ω/32) | Proved | **CORRECT** | Bonferroni: E J − E C(J,2) − (pair costs) − P(Gᶜ). The coefficient condition is dropped when bounding pairs, which is legitimate. |
| Lemma 10 ((2.17)–(2.22): exact cusp decomposition, Δ⁴g = 4σ\|a*\|³K(θ)δ³A(τ*) + O(δ⁴)) | Proved | **CORRECT** | (2.17) is the chain rule. K(θ) = 2[θ³ − 4(θ−1)³] on [1,2], so 2 ≤ K ≤ 8. The remainder constants 16384 and 24576 recompute exactly. φ(z) also has a fourth-derivative jump, which enters only at δ⁴; this is tracked in 𝒥. **Numerically confirmed**: relative error 4e−28 to 8e−23, and it scales ∝ δ (§4). |
| (2.23) \|A_n\| ≥ K_sig δ³/√n | Proved | **CORRECT** | |
| Lemma 11 (sign stability, (2.26)) | Proved | **CORRECT** | Exponential-moment bound: 2(e−1) < 4. The union is over all rows before selection, and r_n ≤ η₀/2 pays for it. |
| Lemma 12 (\|w·d\| ≥ √n/4) | Proved | **CORRECT** | Chernoff gives E e^{−\|G\|/4} = 0.828 ≤ 27/32. **Measured** \|w·d\|/√n = 0.76–0.85 at L=4 and 0.66–0.81 at L=64. |
| (2.28) executed stream h₁ᵘ = N_r(x + ubc²d) at the training input 𝟙 | Proved | **CORRECT** | |
| Lemma 13 (geometry estimates) | Proved | **CORRECT** | The constant 8Δ_n is loose but valid. The estimates hold simultaneously over candidates before the target is chosen. |
| Lemma 14 (one-block lower bounds (2.36)–(2.38)) | Proved | **CORRECT** | The sweep crosses s* with s*^k = ±2πm, so φ'(s*) ≥ θ₀n^e. Rank-one Rayleigh: (⟨a,b⟩ + ‖a‖‖b‖)/2 ≥ 1/36. R_n ≍ n^{(k−1)/3}polylog = o(n^e). |
| Theorem 15 (P[S ≳ n^e, V ≳ n^{2e}, Z ≳ n^e] ≥ κ₀ω/64) | Proved | **CORRECT** | The probability is ≈ 3.8e−21, independent of width. The thresholds are explicit but astronomical (§2.4). |
| (2.41) polylog-to-power conversion | Proved | **CORRECT** | max_t t^{j/2}e^{−εt} = (j/(2eε))^{j/2}. |
| Positive-ε_A extension (loss × n²/δ³) | Proved | **CORRECT, minor slip** | The second term of D_n^{(ε)} is missing a factor Q_n, from \|d_i\| ≤ Q_n. This is polylog and harmless. It needs a width-dependent loss scale n⁵/ω³, and n ≥ 1.4e38 from that term alone. |
| (2.42) output-only ⇒ gate gradients are transported adjoints; feature list | Proved | **CORRECT** | |
| Theorem 16 (bounded φ': sup E V ≤ [1 + K_φ(8+d_W)²/ρ]², including ReLU) | Proved | **CORRECT** | The net tail gives P(‖W‖ > 6+s) ≤ 2e^{−s²/2} for n ≥ 4, so ‖‖W‖‖_{L²} ≤ 8. Only the initial matrices are used as independent. |
| Theorem 17 (polynomial-growth V) | Proved | **CORRECT** | H_q = 6 + [2^{1+q/2}Γ(1+q/2)]^{1/q} checks. |
| Corollary 18 (S ≤ √(LV); fixed-depth width powers sharp) | Proved | **CORRECT** | ξ_j ≤ 1 + M_j. The powers are attained by Theorem 15 (p = k−1). |
| Theorem 19 (no joint (L, ρ) tightness of V or of the Λ-average) | Proved | **CORRECT** | Densities, Paley–Zygmund constants (4/15, 3/8) and Chebyshev all check. Layers are i.i.d. by fresh rotational invariance. |
| (4.2) fixed-(n,L,N) tightness uniform in ρ | Proved | **CORRECT** | M_ρ ≤ R₀ = √n‖W_bDW_a‖/‖F‖, and F = 0 ⇒ D = 0 a.s. |
| (4.3) actual squared J_B obstruction ∝ ρ^{−1/d} | Proved | **CORRECT** | Window z^d ∈ [√nρ/2, √nρ], constant A_d checks. |
| Appendices A, B (explicit jet and derivative constants) | Proved | **GAP (minor)** | The recursions are stated and their structure is right: past-only freshness and stopped union bounds. The numeric constants are asserted, not derived. No conclusion is in doubt: at fixed L these are polylog-in-n bounds with high probability, and the measured O(δ⁴) remainder confirms it. A Lean formalisation would have to derive them. |
| Consequences and limits (§2.8 list, final section) | Proved | **CORRECT** | It honestly says it does not refute analytic φ, nondegenerate Gram, ReLU trained S, or fixed ε_A > 0 with separated inputs. |

## 2. Admissibility under the prompt's exact hypotheses

The prompt's training clause: *"t fixed bias-corrected Adam steps (0 ≤ β_1 < 1, 0 < β_2 < 1, ε_A ≥ 0) with
η_a ≤ κ_a c, η_W ≤ κ_W c/n, on a loss Σ_i ℓ(f(h_L(x_i))) of the network output only (f a fixed readout, ℓ smooth), N
fixed training inputs whose initial streams are deterministic or independent of the init."*

Each hypothesis checks:

- t = 1.
- ε_A = 0 is allowed ("ε_A ≥ 0"). The first bias-corrected step is then exactly sign descent, with 0/0 := 0.
- η_a = bc ≤ κ_a c, and η_W = 0 ≤ κ_W c/n.
- c = L^{−1/2} ≤ min(1/64, 1/(4(1+κ_a))). Here D_a = κ_aΓ₁ = κ_a, which meets the certificate's condition. This forces L ≥ 4096.
- φ is fixed once L and ρ are fixed, C³, with polynomial-growth derivatives.
- f(h) = pᵀh with p = (e₁−e₂)/√2, and ℓ(y) = y. Both are deterministic, so neither depends on the init. **The loss is admissible.**

### 2.1 Are the inputs separated?

**No.** The 16 streams are

- h₀(0),
- 4 copies of −h₀(δ),
- 6 copies of h₀(2δ),
- 4 copies of −h₀(3δ),
- h₀(4δ),

with h₀(τ) = 𝟙cos τ + v sin τ and δ = ω/n, ω = κ₀/(2¹⁶L) ≈ 3.0e−14.

- Consecutive stencil points are about 1/n apart, in angle and in normalised (÷r) distance: |i−j|ω/n.
- There are exact duplicates, at distance 0.
- There are antipodes.
- The normalised Gram matrix tends to the rank-one ±𝟙𝟙ᵀ.

The spacing is the same order as astra's (d/n), and astra's constant (d = 2⁻²⁹⁶) is even smaller. The cancellation
needs δ√n·polylog ≪ 1, so the construction cannot be moved to separated inputs.

### 2.2 Does the loss have width-uniform derivatives?

**Yes, for the ε_A = 0 construction.**

- ℓ' = 1 and ℓ^{(m≥2)} = 0. ‖p‖ = 1.
- The output cotangent ∇_h(ℓ∘f) = p is constant: bounded by 1 and 0-Lipschitz, uniformly in width.
- The stencil coefficients come from multiplicities and odd symmetry, not from the loss.

**No, for the ε_A > 0 extension.** There the loss is scaled by S_n = n²/δ³ = n⁵/ω³ (≈ 3.6e40·n⁵). The cotangent is
then constant but of size ~n⁵.

### 2.3 What ε_A does it need?

**ε_A = 0**, or effectively ε_A ≲ K_sig·n^{2/3} relative to the gradient scale. With a unit loss the stencil gradient
has coordinates ≍ K_sig δ³/n ~ n⁻⁴·10⁻⁶⁴. A width-independent ε_A > 0 with a bounded cotangent therefore leaves a₀
essentially fixed.

Measured with ε_A = 1e−8 and the unit loss, max|Δa₀|/(bc) = 1e−124 to 1e−131. With ε_A = 1 and the n²/δ³ scale at
σ = 1e−6 the regime is not reached (|S_n g| ≪ ε_A at every n ≤ 4096). The extension's threshold, n ≥ 1.4e38 at the
theorem's σ, lies beyond any testable width.

### 2.4 What is its width threshold?

**Astronomical.** The simple checks alone (thresholds.py at k=7, ρ=1, κ_a=1, L=4096) require:

- n ≥ 7.3e9 from (2.33a);
- n ≥ 2.3e10 from (2.33b);
- n ≥ 3.1e17 from n^e ≥ 288/(cλθ₀);
- n ≥ 9.2e6 from r_n ≤ η₀/2.

The binding condition is D_n ≤ √n/24. It contains E_n ≥ ωC_E H_n¹²/K_sig, and H_n includes the p₂ bound
∏_{j=2}^{L} Π_j, with Π_j = 1 + 9𝓑_j². Recursion (B.1) gives 𝓑_{j+1} ≳ 𝓑_j¹¹, so log₁₀log₁₀𝓑_L ≥ 4265.8 at
L = 4096. The proof therefore holds for n ≳ 10^(10^4268).

These are proof constants, not the true onset. Numerically the effect appears at n ≈ 1024 once c, σ and δ are relaxed (§4).

Astra's threshold, at about 10¹⁹⁰ per codex62, is far smaller as stated. The retry's probability bound is far larger:
3.8e−21 against about 1e−126.

## 3. Comparison with astra's construction

| Added hypothesis | astra | retry |
|---|---|---|
| Readout and loss explicit (no Fubini existence step) | no (p_n, cells, labels chosen by averaging) | **yes** (p = (e₁−e₂)/√2, ℓ(y) = y) |
| ε_A = 0, cotangent bounded and Lipschitz uniformly in n | survives, via codex62's λ_n = exp(−1/b_n) rescaling of a multi-cell ℓ | **survives with a linear loss** (constant cotangent) |
| ε_A > 0 fixed, cotangent Lipschitz uniformly but magnitude unbounded | **fails**: its stencil comes from cotangent variation over distance ~1/n | **survives**: constant cotangent of size n⁵/ω³ |
| ε_A > 0 fixed, cotangent magnitude unbounded (any Lipschitz) | survives (f_n = n²⁰ + n¹²p̂ᵀh) | survives |
| ε_A > 0 fixed, cotangent bounded and Lipschitz uniformly (codex62 H2) | fails | **fails** (Δa₀ ~ n⁻⁴/ε_A; measured 1e−124 to 1e−131) |
| Separated inputs, nondegenerate normalised Gram (H3) | fails | **fails** (needs δ ≪ n^{−1/2}; it also uses duplicates) |
| Distinct inputs (no duplicates) | ok | **fails as written** (multiplicities 4, 6) |
| Depth | L = 64 | L ≥ 4096 |
| Proof width threshold | ~10¹⁹⁰ | ~10^(10^4268) |

The retry is therefore **strictly stronger only in the regime "ε_A > 0 with a width-uniformly Lipschitz (even
constant) but growing cotangent"**. It is cleaner (explicit, linear loss) at ε_A = 0. It is **not** stronger against
the two hypotheses that kill astra's construction in the realistic form: separated inputs, and fixed ε_A > 0 with a
bounded, uniformly Lipschitz cotangent. Every known counterexample needs nearly coincident inputs and either ε_A = 0
or a width-growing cotangent.

## 4. Numerical checks

`hp_check.py` computes the literal 16-input gradient exactly. It uses 850-bit fixed point. Matrix–vector products are
made exact by splitting into 20-bit limbs under float64 BLAS. Elementwise functions use mpmath at 900 bits. The
negated inputs are evaluated directly. The check then compares the gradient with the predicted isolated term
4σ|a*|³K(θ)δ³c²α₀α₁λ₁(u·Qp₂)(q₀⊙P₁w), applies the ε_A = 0 sign step, and evaluates block 1 at the executed stream
of input 𝟙.

**Deviations from the theorem, each forced by tractability:**

- L = 4 with c = 1/2 (amplification), and L = 64 with c = 1/8. The theorem needs c ≤ 1/64; there the steered
  preactivation bc²√n/4 reaches O(1) only at n ~ 10⁹.
- σ = 1e−6. The theorem needs σ ≤ 9e−19.
- δ = 10⁻⁴⁰/n. The theorem has ω ≈ 3e−14; a smaller δ only helps isolation.
- Weights are on a 2⁻¹⁷/√n grid.
- The qualified event of Lemma 7 is imposed by **exact conditional sampling** of the selected row: Z' is truncated
  normal on [1,2], θ ~ U[1.5, 2.5], and the orthogonal part is fresh Gaussian. No other row was conditioned. Every run
  had 0 extra sign changes, which is the sole-zero event.
- S, V and Z are one-block (block 1) lower bounds: S = cξ_max, V = c²(1+M)², Z = ‖J_G|_T‖. Each is the maximum over
  u ∈ {u*, 0.5, 1}, where u* is the crossing of s*^7 = ±2πm.

### Lemma 10: exact versus predicted (all runs)

```
n=64   L=4  seed0 relerr=1.22e-25 (delta=1e-40/n)   relerr=1.22e-15 (delta=1e-30/n)   <- ratio 1e10 = delta ratio: remainder is O(delta^4)
n=64   L=4  seeds1,2  relerr=4.4e-28, 6.72e-28    n=256 L=4 seeds0,1,2 relerr=1.7e-23, 6.61e-27, 2.6e-25
n=1024 L=4  seeds0,1,2 relerr=1.25e-23, 1.47e-24, 2.75e-26    n=4096 L=4 seeds0,1 relerr=1.74e-24, 3.26e-24
n=64,256,1024 L=64 seed0 relerr=1.89e-23, 7.52e-23, 7.95e-23
signagree(sign G_total vs sign of predicted q0*P1w term) = 1.0000 in all 14 runs; separated stencil (delta=0.5): 0.36-0.53
```

### Steering and growth (raw lines)

```
# n=64 L=4 c=0.5 seed=1 sigma=1e-06 k=7
  init (u=0)             S_lb=0.000166 V_lb=0.2503 Z_lb=1 max|z|=2.224
  stencil, eps_A=0       w.d/sqrt(n)=-0.8134 zsel(1)/sqrt(n)=-0.3684 S_lb=0.0009413 V_lb=0.2522 Z_lb=1.4 max|z|=2.947
  flat (1 input)         w.d/sqrt(n)=+0.0122 S_lb=0.0001776 V_lb=0.2504 Z_lb=1.13 max|z|=2.288
# n=256 L=4 c=0.5 seed=1
  init (u=0)             S_lb=0.001284 V_lb=0.2525 Z_lb=1 max|z|=3.392
  stencil, eps_A=0       w.d/sqrt(n)=+0.7615 zsel(1)/sqrt(n)=+0.3354 S_lb=0.03527 V_lb=0.3345 Z_lb=1.364 max|z|=5.366
  flat (1 input)         w.d/sqrt(n)=+0.0316 S_lb=0.008131 V_lb=0.2669 Z_lb=1.179 max|z|=4.274
# n=1024 L=4 c=0.5 seed=0
  init (u=0)             S_lb=0.001948 V_lb=0.2539 Z_lb=1 max|z|=3.890
  stencil, eps_A=0       w.d/sqrt(n)=-0.7892 zsel(1)/sqrt(n)=-0.3569 S_lb=3.333 V_lb=64.11 Z_lb=13.98 max|z|=11.420
  flat (1 input)         w.d/sqrt(n)=+0.0108 S_lb=0.001954 V_lb=0.254 Z_lb=1.115 max|z|=3.819
  separated (delta=0.5)  w.d/sqrt(n)=-0.0459 S_lb=0.01453 V_lb=0.2806 Z_lb=1.171 max|z|=5.733
# n=4096 L=4 c=0.5 seed=0
  init (u=0)             S_lb=0.003068 V_lb=0.2563 Z_lb=1 max|z|=3.499
  stencil, eps_A=0       w.d/sqrt(n)=-0.7958 zsel(1)/sqrt(n)=-0.3562 S_lb=232.7 V_lb=2.464e+05 Z_lb=925.7 max|z|=22.799
  flat (1 input)         rows of W_a1: max|w_i.d|/sqrt(n)=0.2505 (row 3005, init |z|=3.499)
  flat (1 input)         w.d/sqrt(n)=+0.0008 S_lb=1.414 V_lb=11.65 Z_lb=4.895 max|z|=10.260
  separated (delta=0.5)  w.d/sqrt(n)=-0.0040 S_lb=0.03639 V_lb=0.329 Z_lb=1.154 max|z|=6.556
# n=4096 L=4 c=0.5 seed=1
  init (u=0)             S_lb=0.002302 V_lb=0.2547 Z_lb=1 max|z|=3.744
  stencil, eps_A=0       w.d/sqrt(n)=-0.7910 zsel(1)/sqrt(n)=-0.3567 S_lb=222.4 V_lb=2.327e+05 Z_lb=909.3 max|z|=22.829
  flat (1 input)         w.d/sqrt(n)=-0.0087 S_lb=0.03201 V_lb=0.3205 Z_lb=1.117 max|z|=5.729
# n=1024 L=64 c=0.125 seed=0
  stencil, eps_A=0       rows of W_a1: max|w_i.d|/sqrt(n)=0.8122 (row 0), median=0.0216
  stencil, eps_A=0       w.d/sqrt(n)=-0.8122 zsel(1)/sqrt(n)=-0.0145 S_lb=0.00158 V_lb=0.01645 Z_lb=1.018
  flat (1 input)         rows of W_a1: max|w_i.d|/sqrt(n)=0.1120 (row 587), median=0.0220
eps_A=1e-8 unscaled, all runs: max|Delta a0|/(bc) = 1e-124 .. 1e-131
```

| n (L=4, c=1/2) | \|w·d\|/√n | zsel(1)/√n | S_lb | V_lb | Z_lb | init S / V / Z |
|---|---|---|---|---|---|---|
| 64 | 0.80–0.85 | 0.36–0.37 | ≤ 0.0016 | 0.25 | 1.2–1.4 | 0.0002–0.001 / 0.25 / 1 |
| 256 | 0.76–0.82 | 0.34–0.36 | 0.035–0.054 | 0.33–0.39 | 1.30–1.40 | ~0.001 / 0.25 / 1 |
| 1024 | 0.79–0.80 | 0.36 | 3.3–3.6 | 63–72 | 14–15 | ~0.002 / 0.25 / 1 |
| 4096 | 0.79–0.80 | 0.36 | 222–233 | 2.3–2.5e5 | 909–926 | ~0.003 / 0.26 / 1 |

What the runs show:

- **Width scaling.** Between n = 1024 and 4096, S grows ×68, Z ×64 (≈ n³ = n^{(k−1)/2}) and V ×3700 (≈ n⁶ = n^{k−1}).
  These are Theorem 15's exponents. The steered preactivation is a fixed fraction of √n (0.36√n), as (2.27)–(2.28)
  predict (c²·0.8·r/‖y‖).
- **Probability bounded below.** Event rates come from exact conditional sampling, not measurement. Every quantity the
  probability bound depends on is width-independent: ν = 1.0000 at every n, √n|u·Qp₂| ∈ [0.19, 1.05], and there were
  no extra zeros. The analytic expected number of qualified rows per network is ≈ 0.075·nδ = 0.075ω for every n.
- **Controls.** With one input, or with a separated stencil, the steering stays at the max-of-n noise level √(2 log n)/√n.
  Seed 0 at n = 4096 is the exception: there one-input sign Adam steers the row with the largest initial |z|
  (row 3005, w·d = 0.25√n, max|z| = 10.3). This is a heavy-tail effect of φ' ~ z⁶ and is absent in seed 1.
  It is heuristic: the dominant row's share of the gradient should decay like polylog(n)/√n. It is noted here because
  it is a mechanism that needs no nearby inputs.

## 5. What `NORMALIZED_STREAM_TRANSPORT` should say

PR #323's "refuted as stated by astra's construction; P55b open" is correct but should cite the retry as the cleaner
refutation and state the surviving hypotheses precisely. Suggested Risks clause:

> Trained it is refuted as stated (P55; astra Theorem 2 and p55-retry Theorem 15, referee verify/p55-retry.md). One
> sign-Adam step (ε_A = 0), the fixed odd C³ activation σ(sin x⁷ + x|x|³e^{−x²}), the unit linear readout
> (e₁−e₂)/√2 with ℓ(y) = y, and 16 deterministic inputs ±h₀(jδ) with multiplicities 1, 4, 6, 4, 1 and δ ∝ 1/n give
> S ≳ n^{(k−1)/2}, V ≳ n^{k−1}, Z ≳ n^{(k−1)/2} with probability bounded below, at one fixed depth. The proof's width
> threshold is astronomical; numerically the growth appears at n ≈ 1024. Every known construction needs inputs within
> O(1/n), with a degenerate Gram limit, plus ε_A = 0 or an output cotangent growing in width. The assumption is
> therefore stated only for inputs with a nondegenerate normalised Gram limit, or for fixed ε_A > 0 with an output
> cotangent bounded and Lipschitz uniformly in width. Whether either suffices is open (P55b). Proved: the data
> certificate Z ≤ exp(S + 8(1+D_a)²V); for bounded φ' (ReLU) at a fixed floor, V is tight in (n, L), and Z is
> width-tight at each fixed depth via S ≤ √(LV). The engine enforces none of these restrictions.
