# Referee: gpt-6.2-sol vs gpt-6.2-astra on the adjoint cross-row bracket

Inputs: `results/codex62/adjoint/{adjoint_bracket,gpt-6.2-sol,gpt-6.2-astra}.md` (branch `pro-answers`, not edited).
Scripts and raw logs: `verify/codex62_adjoint/` (`out_*.txt`).

## Bottom line

- Both answers are **mathematically sound**. I found no wrong proof in either. Every bracket I implemented contains the truth in all 36 test cases.
- Both "uniform guarantees" (sol < 6.1e-4, astra < 2.6e-4) are **true but exploit the vertex-only cost model**. A grid cubature over the score law satisfies the "≤ 8 vertices" rule, but its node count is exponential in the score rank:
  - at (7, 6) with a full-rank K: 5.3e24 nodes (sol) and 4.4e19 nodes (astra);
  - at T = 256: about 10^1665 (sol) and 10^909 (astra) nodes per pair.
  Neither is a solution the engine can run. Both answers say so themselves.
- The real within-budget content is the 15-moment bracket.
  - **astra's** bracket (λ-mixture scalarisation Y = λz + (1−λ)w, then Gauss / Radau) meets 1e-3 in **18/18** cases at |q|² = 8, with widths 1.5e-4 to 5.0e-4. At |q|² = 26 it meets it in **0/18** (1.9e-2 to 1.3e-1).
  - **sol's** bivariate Taylor bracket meets 1e-3 in 3/18 cases at |q|² = 8 and 0/18 at |q|² = 26 (0.33 to 10).
- **Winner: astra.** It has the same rigour, a 4–6× tighter cheap bracket, a cubature about 10⁵× cheaper at r = 11, and more honest caveats on its counterexample.

## Test instances

- Fixed: (t, s) = (7, 6), T = 8, d = 8, θ = 1, |q_t|² = |q_s|² ∈ {8, 26}, q_t·q_s = ρ|q|² with ρ ∈ {1/2, −1/4, 1/100}. All values are exact rationals.
- K:
  - `tok2`: token-identity Gram, tokens 0,1,0,0,1,1,0,1, joint score rank 2;
  - `tok3`: tokens 0,1,0,2,1,0,2,1, rank 4;
  - `rand`: random integer AAᵀ rescaled to mean diagonal 1, rank 11.
- Entries: N = x_t7 x_t7 x_s6 x_s6 (idx (6,6,5,5)) and x_t1 x_t2 x_s3 x_s4 (idx (0,1,2,3)).
- Moments m_ab (a + b ≤ 4) are exact finite sums, outward-rounded in `mpmath.iv` at 160 bits. The dual polynomials are exact `Fraction`s, so the 15-moment brackets are rigorous enclosures.
- Truth:
  - rank 2: tensor Gauss–Hermite, 120 vs 160 nodes per dimension;
  - rank 4: Gauss–Hermite, 40 vs 50 nodes per dimension; difference < 1e-18;
  - rank 11: randomised QMC (Sobol, 16 × 2²⁰ = 1.7e7 points, relative SE ≤ 3e-5), cross-checked by plain MC with 1e7 samples.

Plain MC cross-check (`out_mc.txt`):
```
MC 1e7 rand |q|2=26 rho=1/2 (6, 6, 5, 5) I=1.01906241e-03 +- 7.8e-07   [RQMC: 1.0190708359e-03 +- 2.7e-08]
MC 1e7 rand |q|2=26 rho=1/2 (0, 1, 2, 3) I=3.91452718e-04 +- 1.1e-07   [RQMC: 3.9130577092e-04 +- 1.3e-09]
```

## Numerical comparison (`out_brackets.txt`, 36 cases, all brackets contain the truth)

Relative width, (hi − lo)/lo, over the 18 cases at each query norm:

| bracket (≤ 8 vertices) | \|q\|² = 8 | \|q\|² = 26 | cases ≤ 1e-3 |
|---|---|---|---|
| sol eq. (3), floor ∩ mean-anchored, rational λ, η | 6.6e-4 to 2.7e-3 | 0.33 to 10.4 | 3 / 36 |
| astra §1, one λ-piece | 1.5e-4 to 5.0e-4 | 1.9e-2 to 1.3e-1 | 18 / 36 |
| astra §1, 8 λ-pieces | 1.5e-4 to 4.8e-4 | 1.8e-2 to 1.2e-1 | 18 / 36 |
| sol eq. (9), optimistic (exact row values): e^{2b} − 1 | 2.0e-2 to 4.8 | 6.7e-2 to 295 | 0 / 36 |

Representative raw lines:
```
tok2 |q|2=8 rho=-1/4  idx=(6, 6, 5, 5) r=2 I=6.4184555828e-04 +-5.4e-19(GH) | sol[6.410815e-04,6.427945e-04] in w=2.67e-03 | astra1[6.415823e-04,6.419002e-04] in w=4.95e-04 | astra8 in w=4.75e-04 | astraTaylorTest=5.08e-03 | sol(9) b=0.25 e^2b-1=6.49e-01
rand |q|2=8 rho=1/2   idx=(0, 1, 2, 3) r=11 I=4.9975669794e-04 +-1.6e-10(RQMC) | sol[4.994868e-04,5.002235e-04] in w=1.47e-03 | astra1[4.996356e-04,4.997856e-04] in w=3.00e-04 | astra8 in w=2.96e-04 | astraTaylorTest=5.50e-03 | sol(9) b=0.875 e^2b-1=4.76e+00
tok3 |q|2=26 rho=1/2   idx=(6, 6, 5, 5) r=4 I=6.7926708159e-04 +-5.4e-19(GH) | sol[6.163165e-04,1.523489e-03] in w=1.47e+00 | astra1[6.611452e-04,6.930947e-04] in w=4.83e-02 | astra8 in w=4.38e-02 | astraTaylorTest=2.84e+00 | sol(9) b=1.62 e^2b-1=2.48e+01
rand |q|2=26 rho=-1/4  idx=(6, 6, 5, 5) r=11 I=1.2325364414e-03 +-2.8e-08(RQMC) | sol[1.013212e-03,1.155230e-02] in w=1.04e+01 | astra1[1.167427e-03,1.315894e-03] in w=1.27e-01 | astra8 in w=1.18e-01 | astraTaylorTest=2.40e+01 | sol(9) b=1.42 e^2b-1=1.62e+01
```

Exploration beyond the answers (`out_explore_degree.txt`, mpmath at 50 digits, not outward-rounded): astra's scalar-Y Gauss / Radau with more mixed moments. The degree-4 column reproduces the rigorous run above.

```
tok3 |q|2=8  rho=1/2 idx=(0, 1, 2, 3): deg4(8v) w=1.92e-04  deg6(10v) w=5.30e-06  deg8(12v) w=2.36e-07
tok3 |q|2=26 rho=1/2 idx=(6, 6, 5, 5): deg4(8v) w=4.83e-02  deg6(10v) w=1.61e-02  deg8(12v) w=7.45e-03
rand |q|2=26 rho=1/2 idx=(6, 6, 5, 5): deg4(8v) w=1.03e-01  deg6(10v) w=4.18e-02  deg8(12v) w=2.41e-02
rand |q|2=26 rho=1/2 idx=(0, 1, 2, 3): deg4(8v) w=4.10e-02  deg6(10v) w=1.29e-02  deg8(12v) w=6.27e-03
```

At |q|² = 26, moment brackets of this type stay above 1e-3 even at 12 vertices on these instances. The tail of the N-weighted (Z_t, Z_s) law is the bottleneck, not the method.

### Cubatures (`out_cubature.txt`; float64 grid sums, not outward-rounded)

At ranks 2 and 4, each answer's own parameter rules were used and the cubatures were run. At rank 11 the node counts were only computed.

| instance | sol nodes | sol time | sol width | astra nodes | astra time | astra width |
|---|---|---|---|---|---|---|
| tok2, r = 2 | 5 929 | < 0.1 s | 3.66e-4 | 3 721 | < 0.1 s | 6.0e-7 |
| tok3, r = 4, \|q\|² = 8 | 4.3e7 | 21 s | 3.66e-4 | 1.39e7 | 6.4 s | 1.2e-6 |
| tok3, r = 4, \|q\|² = 26 | 2.1e8 | 105–139 s | 3.66e-4 | 1.39e7 | 7–9 s | 1.2e-6 |
| rand, r = 11 | 5.3e24 (J = 88, h = 1/11) | about 10¹¹ yr | — | 4.4e19 (61¹¹) | about 10⁶ yr | — |

- Both brackets contain the truth.
- Both raw grid sums match it to about 1e-15. The certified parameters over-resolve enormously; the certificate pays for its worst-case strip bounds, not the integrand.
- The time estimates for r = 11 use the measured cost of about 6e-7 s per node at r = 4.

```
tok3 |q|2=26 rho=1/2 idx=(6, 6, 5, 5) r=4 sol: nodes=2.144e+08 secs=138.6 [6.7918417337e-04,6.7943295878e-04] truth=6.7926708159e-04 in relwidth=3.66e-04
tok3 |q|2=26 rho=1/2 idx=(6, 6, 5, 5) r=4 astra: nodes=1.385e+07 secs=9.3 [6.7926680989e-04,6.7926762501e-04] truth=6.7926708159e-04 in relwidth=1.20e-06
```

Extrapolation to T = 256 for the worst pair, t = 256 and s = 255 (`out_extrapolate.txt`). Rank and node counts are the same at |q|² = 8 and 26:

| K | rank r | sol nodes per pair | astra nodes per pair |
|---|---|---|---|
| random PSD | 509 | 10^1665 (κ = 23, J = 932) | 10^909 |
| identity | 509 | 10^1665 | 10^909 |
| token Gram, 64-token vocabulary | 124 | 10^362 | 10^221 |

Per-node work grows by about (t + s)·r, roughly 5·10³ × the r = 4 cost. Over 3·10⁴ pairs, neither cubature is runnable by hundreds of orders of magnitude. Even an uncertified trapezoid rule with about 3 nodes per dimension would need 3^509 nodes. **(3) is a loophole in the vertex-only cost model, not a solution.**

## Verdicts: gpt-6.2-sol

| claim | verdict | note |
|---|---|---|
| (1) 0 ≤ f − T₃ ≤ Σ(a+1)(b+1)\|x\|^a\|y\|^b on [1,∞)² | CORRECT | Laplace representation and Taylor integral remainder checked; brackets contain truth 36/36 |
| (2) Q_{λ,η} upper polynomial | CORRECT | AM–GM on the odd terms |
| (3) bracket L_m, U_m (with Jensen) | CORRECT | Width 6.6e-4 to 2.7e-3 at \|q\|² = 8 and 0.33 to 10 at 26. It is within the 8-vertex budget but does not reach 1e-3; the answer does not claim it does |
| (4) width formula, M₂₂ decomposition, tilted Cov formula | CORRECT | standard Gaussian tilt algebra |
| (5) small-score width bound 560σ⁸e^{50σ²}√(15!!+(4σ)¹⁶) | CORRECT, vacuous | The proof steps check out. Its value is 1.8e3 at σ² = 0.08 and 1.1e14 at σ² = 0.43 (`out_misc.txt`) |
| §2 lower bound ℓ ≤ I via Jensen on log | CORRECT | |
| §2 strip bound (8): ≤ e^{rτ²/2}(8/7)⁴ ≤ 4 | CORRECT | constant 2.81 |
| §2 Poisson error ≤ δI and truncation ≤ δI; certificate (7); width ≤ 5δ < 6.1e-4 | CORRECT | Run at r = 2 and 4 with width 3.66e-4 and the truth inside. The guarantee is real but exponential (see above) |
| §2 rational / outward-rounded verification sketch | GAP (minor) | Plausible and standard, but not implemented here or by the answer |
| §3 (9) e^{−b}L₀ ≤ I ≤ e^bU₀ by Gaussian interpolation | CORRECT, loose | \|log(I/I₀)\| ≤ b in 24/24 checks (`out_eq9.txt`), but b overestimates by 5–20×. It reaches 1e-3 only for nearly orthogonal queries (b ≤ 5e-4) |
| §4 lattice laws share every E[e^{nU}] = e^{4n²} with N(0,8) | CORRECT | relative deviation ≤ 2e-61 for \|n\| ≤ 3 (`out_counterexamples.txt`) |
| §4 targets differ by > 20/17 | CORRECT | 0.98871 vs 0.68056, ratio 1.4528. Z_t ≥ 1 holds on all atoms |
| §4 "Gaussian model instance at (7,6)" | CORRECT but MISLABELLED as relevant to the regime | It needs K₇₇ = 3136 (\|q\|² = 8) and Var X_t7 = 288, far outside the θ = 1, O(1)-K regime. It proves indeterminacy of the positive-measure moment problem, not failure in the regime |
| §4 Γ identified by two-vertex means | CORRECT | |
| §5 cost table; K = I illustration (κ = 5, h = 4/55, 249¹¹ nodes) | CORRECT | 249¹¹ = 2.3e26. In the illustration ℓ = β̄/8 lies outside the answer's own stated window, but it is still a valid lower bound (needs M_tM_s ≤ √8, which holds) |
| Headline "bracket ≤ 5/8192 for every entry with ≤ 8 vertices" | CORRECT, loophole | The answer itself concedes it is impractical |

## Verdicts: gpt-6.2-astra

| claim | verdict | note |
|---|---|---|
| z⁻²w⁻² = ∫6λ(1−λ)Y⁻⁴dλ, M_j formula | CORRECT | The derivation checks; the brackets built on it contain truth 36/36 |
| P₃ ≤ f ≤ P₄ (Hermite at a, b; Radau 1, c, d); bracket ℓ, u | CORRECT | Implemented with exact rational nodes. Width 1.5e-4 to 5.0e-4 at \|q\|² = 8 (meets 1e-3 in 18/18) and 1.9e-2 to 1.3e-1 at 26 |
| "node accuracy affects width only" | CORRECT | |
| Taylor sufficient test W ≤ 35·…(M₁/M₀)⁴ | CORRECT, loose | 2e-3 to 24, always ≥ the actual width |
| λ-partition refinement uses only the same 15 moments, is monotone, exact | CORRECT, small gain | 1–15 % narrower with 8 pieces |
| No uniform 1e-3 from these moments over positive measures | CORRECT | follows from §2 |
| §2 E/O binomial laws: agree through degree 9; I₊/I₋ > 289/32 | CORRECT | Exact check: the first mismatch is at degree 10, at (5,5); ratio 23.38. Correctly caveated as not addressing the Gaussian regime |
| §2 arbitrary-degree version (k > D/2, spacing H) | CORRECT | |
| §3 Γ identification | CORRECT | |
| §3 one-coordinate strip bound ≤ e^{b²/2}cos(½)⁻⁴ ≤ 4 | CORRECT | constant 2.78 |
| §3 mesh error 8/(e^{6π}−1) < 1e-7; tail 2e^{−18} < 1e-7; coordinate-by-coordinate product (1+η)^r, (1−η)^{2r} | CORRECT | The argument holds for every real setting of the other coordinates, so iterating is valid. Run at r = 2 and 4 with widths 6e-7 and 1.2e-6 and the truth inside |
| width < 2.6e-4 for r ≤ 509 | CORRECT | 2.527e-4 |
| §3 binomial-series square-root enclosure | CORRECT (not run) | |
| §4 D_tj bound by key-difference variances | CORRECT | |
| §4 costs: 18 128 628 and 10 277 at (7,6); B(V) = 2⌈12V²⌉ + 2⌈18V⌉ + 1, 61¹¹ | CORRECT | |
| Headline uniform guarantee within 4 position indices | CORRECT, loophole | The answer itself concedes it is impractical |

## Head-to-head

**Correctness.** It is a tie on proofs: neither has a wrong theorem. sol has one mislabel: its Gaussian-instance counterexample is presented as an admissible model, but it lives at a score variance of 288. It also has a vacuous width theorem (5). astra flags the limits of its counterexample explicitly. Edge: astra.

**Usefulness.**
- astra's cheap bracket is the only within-budget construction that reaches 1e-3 anywhere in the regime: all cases at |q|² = 8. It is a 1-D Gauss–Radau on 5 scalar moments, trivially rational, and needs no λ, η tuning.
- sol's cheap bracket is 4–6× wider at |q|² = 8 and useless at 26.
- astra's cubature uses per-coordinate strip widths, so its grid has 61 nodes per dimension where sol's has 2J + 1 ≈ 177 to 1865. That makes it about 10⁵× cheaper at r = 11 and 10⁷⁵⁶× cheaper at T = 256. That comparison is meaningless in practice, because both are astronomical.

**Can the engine run either at T = 256 for about 3·10⁴ pairs?** Neither cubature can be run. The 15-moment brackets are within the stated vertex budget. astra's certifies ≤ 1e-3 at |q|² = 8 but not at |q|² = 26, and on these instances even 12-vertex moments under the same scalarisation leave 0.2 to 2.4 %.

**Most promising leads.**
1. astra's λ-mixture scalarisation as the cheap first pass. It already reproduces product-Radau-quality widths at 8 vertices for small |q|².
2. sol's Gaussian-interpolation identity behind (9). The measured cross-row effect, |log(I/I₀)|, is 5–20× smaller than its bound b. A first-order-in-B correction with a certified second-order remainder could combine the certified 1e-5 same-row brackets with a small cross term, and that is what is missing at |q|² = 26.
3. Both answers' observation that Γ is given. This shows the moment-indeterminacy obstruction is irrelevant to the actual problem. Low-rank structure (token repeats) makes exact cubature cheap: rank 4 took 7 s for astra. A rank-adaptive engine path is feasible only when the per-pair score rank is small.
