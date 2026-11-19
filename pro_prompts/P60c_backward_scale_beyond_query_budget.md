Work only in this reply: no files or tools needed. Give complete proofs; label every claim **proved**, **heuristic** or **numerical**; give explicit constants informative at width 10³–10⁴. If a target is false, give the counterexample and the strongest true replacement.

# Trained backward products of a Gaussian init matrix: beyond the query budget

## Setting
A deep network trains with SGD, Adam or sign steps (or any measurable update rule) for t ≤ T steps. A Gaussian init matrix W₀ ∈ ℝ^{k×d} has i.i.d. N(0, σ²/d) entries and ρ = k/d. It is accessed only through causal products: the trained matrix is W_t = c_t W₀ + Δ_t, and every use is a matrix–vector product W_t x or W_tᵀ g, whose inputs are functions of the transcript so far. Q is the number of vector queries per orientation (uses × batch × positions × (T+1)). A scaling engine reads the backward product W₀ᵀ g, with g a trained gradient, at its CLT size σ²(k/d)‖g‖²_k (normalised norms).

## Proved (take as given; refereed, checked numerically)
- **(Bounded adaptive access.)** If d* = min(k, d) ≥ 4Q − 2, then with probability ≥ 1 − 2L(Q+2)e^{−d*/32}, simultaneously over layers, positions and snapshots, every executed transpose input g satisfies
  c_Q σ² (k/d)‖g‖²_k ≤ ‖W₀ᵀ g‖²_d ≤ K*² σ² (k/d)‖g‖²_k,
  with c_Q = 4^{−Q} K*^{−2(Q−1)} and K* = 2√(2((1+ρ*)log 9 + 1)).
  The proof: each new transpose query exposes a fresh χ² innovation outside the span of the forward inputs and the previous transpose outputs. A lower bound on that volume and an upper bound on the operator norm then give a bound for every vector in the accumulated transpose-input span. It needs only measurability, so it covers Adam, sign steps and a trained stream.
- **(Coefficient ≠ CLT.)** In an internal-block SGD example the squared-norm gain is strictly above the independent CLT coefficient (τ = 1: predicted 1.0586, measured 1.0577 ± 0.003). The scale holds; the coefficient is not 1.
- **Numerics** (residual net, L = 4, P = 4, T = 5, SGD / Adam / sign, tanh / ReLU, widths 64–2048):
  - at internal blocks ‖W₀ᵀg‖²/CLT lies in 0.6–1.7 at n = 64, narrowing to 0.9–1.15 at n ≥ 1024;
  - the least singular value over the whole transpose span matches a random subspace, (1 − √(Q/d))² ≈ 0.8;
  - at T = 40 (Q > d/4) the ratios stay in 0.79–1.10;
  - adversarial reuse decays polynomially (≈ 0.7/t), and a Golub–Kahan adversary drives the span minimum to ≈ (π/(2q+1))².
- **Trivial case.** Tall sources (ρ = k/d > 1 in the transpose orientation) satisfy the bound for every g, since W₀ᵀ is injective with σ_min bounded below.

## Targets
1. **Real training has Q ≫ d** (batch × sequence × steps exceeds the width), and there the theorem above is vacuous. Give a per-use two-sided scale bound for W₀ᵀg at internal blocks in the regime Q ≥ d. For square or wide W₀ the bound cannot hold for every g in ℝ^k, since σ_min(W₀ᵀ) → 0. So find the structural property of trained gradients that keeps them away from W₀ᵀ's small singular directions, prove it, and give it as a premise an engine could check on a user's graph. Candidates:
   - delocalisation of g against W₀'s singular basis;
   - the number of *effective* adaptive directions, e.g. the rank of the transcript's span, not the raw query count;
   - a free-probability argument.

   If no uniform bound holds, give the counterexample: a measurable training rule whose g aligns with W₀ᵀ's bottom singular vectors at Q ≈ d, at what rate, and whether gradient-descent training can realise it.
2. **Constants.** Improve c_Q from 4^{−Q} to poly(1/Q) or better in the Q < d/4 regime, matching the observed random-subspace value (1 − √(Q/d))².
3. **Forward products.** State and prove the analogous two-sided scale for W₀ x at trained inputs x, by the symmetric argument.
4. **The coefficient.** For SGD at a fixed horizon, give the exact limiting coefficient of ‖W₀ᵀg‖²/CLT, or a two-sided bound tighter than [c_Q, K*²], in the infinite-width limit with Q fixed.

Be ambitious and go beyond these targets where the mathematics leads.
