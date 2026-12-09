# P448 / T1a — Nonvanishing width limit for Linear, entrywise, products, residuals, normalisations, means

Scope: target T1 for Linear (backward `Wᵀdy`, weight gradient, `ΔW·x`, `W₀·Δx_built`), entrywise φ (smooth, ReLU),
products / gates, residual adds, RMSNorm / LayerNorm, width / position / batch means. Givens G1–G7 are used as stated.
Every claim is labelled **PROVED** (hypotheses stated), **REFUTED** (counterexample + replacement), **OPEN**, or
**HEURISTIC**. "Sketch" means that a proof outline is given which I have not written out completely; such items are
labelled OPEN as theorems.

---

## 0. Verdicts in one page

| Claim | Verdict |
|---|---|
| ρ_k(S) → deterministic ρ̄_k(S) at fixed k, fixed batch, SGD ± momentum, φ′ pseudo-Lipschitz, engine scales = a stable TP scaling | **PROVED** (TP4 Master Theorem, §2.1) |
| same for Muon (fixed K Newton–Schulz, fixed batch) | **PROVED** by exact reduction to NETSOR⊤ with parametrised scalars, given ‖M‖_F's limit > 0 (§2.2) |
| same for Adam with ε comparable to the gradient (ε̃ > 0 after scaling) | **PROVED** (TP4b, Q pseudo-Lipschitz) |
| same for sign / Lion / Adam with ε below the gradient (ε̃ → 0) / ReLU′ | **OPEN** as a published theorem; true under a no-atom hypothesis (NA) by an approximation argument (sketch, §2.3); **(NA) cannot be dropped**: a scalar whose limit gradient is 0 takes a random ±η sign step and the limit is random (Ex. 2.4, numerics N5) |
| growing batch / positions P = n^c (means over uses, weight-gradient coherence over P) | **OPEN** (outside every TP theorem) |
| "ρ̄_k(S) ≠ 0 for all Θ(1) constants once the path is live" | **REFUTED** for every primitive class in scope (isolated-η zero, Ex. 3.6 / N4; accidental-variance zero, Ex. 3.7; Adam momentum cancellation at an explicit η*, Ex. 6.2) |
| Generic form: for SGD ± momentum (± weight decay), polynomial φ, polynomial loss: every limit numerator is a **polynomial** in all constants; so either ≡ 0 or nonzero off a proper algebraic (closed, null) set; on every ray in η, finitely many zeros | **PROVED** (Thm 3.1, Cor 3.2) |
| Muon, polynomial φ: real-analytic in the constants on the connected set where every momentum's Frobenius limit is > 0 ⇒ same dichotomy | **PROVED** (Thm 3.3) |
| Smooth non-polynomial φ (tanh, gelu): generic-η dichotomy | **OPEN** (analyticity of TP limits in η not known to me); small-η version under a continuity lemma (sketch) |
| **Small-lr reduction (all optimizers):** at fixed batch, ρ̄_k(S) → ρ̄_*(S) as η → 0⁺, an explicit init-limit functional, the same for every k ≥ j₀+1; so ρ̄_* ≠ 0 ⇒ aligned at every step from j₀+1 for 0 < η < η*(k) | **PROVED** for polynomial-φ SGD and Muon; for sign / Adam ε→0 conditional on §2.3 + continuity (OPEN-sketch) |
| Leading coefficients: ΔW·x, trained backward gain, W₀Δx_built (Ż), readout sum v₀·Δx, RMSNorm projection, scalar-gate sum | **PROVED** formulas (§4), positivity under monotone φ by Gaussian interpolation (Lemma 3.8); RMSNorm coefficient checked numerically (N1, 3 widths, 3 correlations, agreement to ≤ 2.5%) |
| Exact symmetry obstructions: (a) odd network ⇒ LayerNorm centring / width means never aligned, all optimizers; (b) test input ⊥ training inputs + odd φ ⇒ ΔW·x(test) never aligned (SGD, Muon: any ⊥; Adam/sign: only if a signed coordinate permutation realises the reflection) | **PROVED** (finite-n law invariance, §3.4); numerics N2, N3 |
| Readout-parity delay: with zero-mean independent readout init, every width mean of a hidden tensor is **exactly 0 in the limit at step j₀+1** for every φ and every optimizer in scope; it becomes nonzero at j₀+2 generically | 0 at j₀+1: **PROVED** (Lemma 3.10); nonzero at j₀+2: numerics (N3b), **OPEN** as a theorem |
| ReLU: the linearised change rule can be 0 while the true change is Θ(1) with rms ∝ η^{3/2} (non-analytic) | **PROVED** (Ex. 4.6) |
| Product saddle (two small factors): SGD Θ(log n) (§5 of the problem); sign / Adam (ε below the saddle gradient) / Muon escape in one step | **PROVED** for the one-step escape (Prop 4.7) |

The one-line summary: **at fixed width-limit, nonvanishing is a property of an explicit init-limit functional (the
"η → 0⁺ leading coefficient"), which is generically nonzero but is killed exactly by symmetries of the init and data
laws (odd φ, orthogonal inputs, zero-mean readout) — not by any structural zero the engine can see.** The engine's TP
limit already computes Taylor jets in η, so it can certify alignment per sum by finding one nonzero jet coefficient
(Thm 3.1 + Cor 3.2 for polynomial φ; small-η only otherwise).

---

## 1. Setting and definitions

**1.1 Programs.** Fix a graph of in-scope primitives, an optimizer, a fixed finite batch (or a fixed finite sequence of
batches) of inputs ξ_u ∈ ℝ^d (d fixed), a fixed number k of steps, and all Θ(1) constants
c = (lr multipliers η_p, init multipliers σ_p, momentum β, β1, β2, ε̃, weight decay, data Gram entries ξ_a·ξ_b, targets).
Width n → ∞; every width-sized axis is a fixed multiple of n (one axis). Let the engine's derived scales assign every
tensor X an order x. Write X = n^{x}·X̃.

**(H-scale)** The rescaled training computation (all X̃, and the trained matrices written as W₀ + Σ outer products as in
TP4) is a tensor program (NETSOR⊤ for SGD / momentum / Muon; NE⊗OR⊤ for Adam / sign / Lion) whose scalars converge, i.e.
the engine's scales define a *stable* abc(d)-parametrisation in the sense of TP4 / TP4b. In μP-type scalings of MLPs and
residual MLPs with the in-scope primitives this holds (TP4b, Thm 2.9.25/2.9.30, "representable architectures").

**1.2 Limits.** Under (H-scale) and the Master Theorem, every vector X̃ has a limit random variable Z^X (TP notation
|X⟩), every scalar has a deterministic limit, and (1/n)Σ_i ψ(X̃¹_i,…,X̃^m_i) → E ψ(Z^{X¹},…,Z^{X^m}) a.s. for
pseudo-Lipschitz ψ.

**1.3 Normalised alignment.** For a contraction at step k (the step that reads θ_{k−1}):
- scalar sum S = Σ_{i≤K} a_i b_i (K = n): ρ_k(S) := S / (K·rms(a)·rms(b));
- matrix–vector sum S_j = Σ_i A_{ji} b_i: ρ_k(S) := rms_j(S_j) / (K·rms(A)·rms(b)) (rms(A) over entries).

Scale factors n^{x} cancel, so ρ_k(S) is computed from X̃'s.

**Definition (limit alignment).** ρ̄_k(S) := lim_n ρ_k(S) when the limit exists in probability and is deterministic.
For the cases that occur:
- scalar: ρ̄_k = E[Z^aZ^b] / (‖Z^a‖‖Z^b‖), ‖·‖ the L² norm;
- A = ΔW of SGD / momentum / Muon type, A = n^{-1}Σ_{l≤r} c_l d_lᵀ·α_l (finite r): S = Σ_l α_l c_l (d_l·b/n), so
  ρ̄_k = ‖Σ_l α_l Z^{c_l} E[Z^{d_l}Z^b]‖ / ( (αᵀ(K^c ∘ K^d)α)^{1/2} ‖Z^b‖ ), K^c_{ll'} = E[Z^{c_l}Z^{c_{l'}}],
  K^d likewise (∘ = Schur product; this is the width-limit form of G1);
- A = ΔW of Adam / sign type (OuterNonlin, A_{ij} = n^{-1}ψ(r_i, s_j) with row variables r and column variables s):
  ρ̄_k = ‖ E_s[ψ(r, s) Z^b(s)] ‖_{L²(r)} / ( ‖ψ‖_{L²(r⊗s)} ‖Z^b‖ ), r and s independent copies;
- A = W₀ (Gaussian init): ρ̄ = 0 always (Ẑ and Ż parts are both Θ(1) after rescaling, i.e. both at the CLT gain when
  fan-in and fan-out have the same exponent; the engine's propagation rule `max(fi/2, fi − fo/2 + share)` agrees). The
  W₀Δx_built question has content only for fan-out ≪ fan-in, inside TP: fan-out O(1) (readouts), where it becomes a
  scalar sum v₀·Δx (§4.4).

**Liveness.** A vector X is *live at step k* if ‖Z^X‖ > 0 (rms(X) = Θ(n^{x}), not o). A sum's *path is live* if both
factors are live. The engine's structural step j₀ (first nonzero at finite n) is necessary, not sufficient, for
liveness. Note: liveness of the vector A·b downstream *is* the alignment of the sum S, so liveness and alignment are one
recursive question.

**Aligned at step k** ⟺ ρ̄_k(S) ≠ 0. If ρ̄_k = 0 the Master Theorem gives only S = o(K·rms·rms); it does not by itself
give the CLT order (that needs a fluctuation theorem). All "not aligned" statements below are of this o(·) form unless
an exact symmetry gives more.

---

## 2. Existence of ρ̄_k

**2.1 SGD ± heavy-ball momentum ± weight decay. PROVED.** Hypotheses: (H-scale); φ, φ′ and the loss derivative
pseudo-Lipschitz (G7; TP4b Assumption 2.3.2 / 2.9.17); Gaussian init; fixed batch and k. Then TP4's NETSOR⊤ Master
Theorem gives ρ_k(S) → ρ̄_k(S) a.s. for every scalar and every rank-r matrix–vector sum (the vectors and scalars are in
the program; ρ is a continuous function of finitely many limit scalars, with nonzero denominators exactly when the path
is live). ReLU is *not* covered (φ′ is a step; TP4b says so explicitly, tex:688–691) — see 2.3.

**2.2 Muon (momentum + K fixed quintic Newton–Schulz steps, fixed batch). PROVED by reduction.** For a width×width
matrix with P uses per step, the momentum after t steps is M = A C Bᵀ/n, A = [dh_{l,u}] ∈ ℝ^{n×r}, B = [x_{l,u}],
r ≤ tP, C a diagonal of β-weighted loss factors. One NS step X ↦ aX + b XXᵀX + c (XXᵀ)²X maps X = A Q Bᵀ/n to
A Q′ Bᵀ/n with

  Q′ = aQ + b Q G_B Qᵀ G_A Q + c (Q G_B Qᵀ G_A)² Q,  G_A = AᵀA/n, G_B = BᵀB/n,

and the Frobenius normalisation is ‖ACBᵀ/n‖_F = tr(Cᵀ G_A C G_B)^{1/2}. So Muon's update is A·Q_K(C, G_A, G_B)·Bᵀ/n
with Q_K a polynomial in (C, G_A, G_B) divided by a power of tr(CᵀG_ACG_B)^{1/2}: an SGD-type rank-r update whose
coefficients are continuous functions of finitely many program scalars. NETSOR⊤ with parametrised nonlinearities
(scalar arguments continuous at their limits) covers it, provided **(H-Mu)** the limit of tr(CᵀG_ACG_B) is > 0 at every
step (the momentum is live). Fixed K and fixed batch are essential (rank must stay finite); this does not cover P = n^c.
Row space: NS_K(M) = Σ_i s_i p_K(s_i²) u_i w_iᵀ, so NS_K(M)ξ = 0 whenever Mξ = 0 (used in §3.4).

**2.3 Adam / sign / Lion. Partly PROVED, partly OPEN.**
- ε comparable to the gradient (after the TP4b rescaling, Q = m/√(v + ε̃²) with ε̃ > 0): Q is pseudo-Lipschitz
  (TP4b audit item 29); the NE⊗OR⊤ Master Theorem applies. **PROVED** (TP4b).
- ε below the gradient (the engine's e = 0 regime): the limit map is Q₀ = m/√v (sign for β1 = β2 = 0, Lion's
  sign(β1 m + (1−β1) g)), bounded (|Q₀| ≤ Σ_l a_l/√b_l by Cauchy–Schwarz) and continuous off D = {all g_l = 0} (Adam) or
  off the hyperplane β1 m + (1−β1) g = 0 (Lion). Not pseudo-Lipschitz; TP4b Remark 2.8.4 expects but does not prove it.
  **OPEN** as a theorem. Minimal hypotheses under which I can outline a proof:

  **(NA)** every discontinuous map ψ in the program, written as a function of the atomless program variables it is
  composed with (e.g. sign(Σ_u dh_u·relu(h_u)) as a function of (dh, h)), is continuous outside a closed set whose
  limit-law measure is 0; at finite n the exact zeros of the argument are the same structural zeros (so that ψ(0) is
  read identically, e.g. Adam's 0/(0+ε) = 0).

  **(ND)** for every matrix W, the covariance of the limit Gaussians Ẑ^{Wᵀy} that a discontinuous map depends on is
  nonsingular, so the Ż coefficients E[∂Z^x/∂Ẑ^{Wᵀy}] can be read by Gaussian integration by parts without derivatives
  of ψ.

  *Sketch.* Replace each discontinuous ψ by a Lipschitz ψ_δ agreeing off the δ-neighbourhood D_δ. The δ-program has a
  limit. Induct over program lines with the invariant: limsup_{δ→0} limsup_n P(‖X^δ − X‖²/n > τ) = 0 for every τ > 0,
  and Z^{X,δ} → Z^X in L². Matrix lines are Lipschitz in normalised ℓ² (‖W₀‖_op ≤ 3 a.s. eventually; trained parts are
  finite-rank with bounded coefficients); a discontinuous line obeys, with a the argument and e the error,
  ‖ψ(a+e) − ψ(a)‖²/n ≤ 4‖ψ‖²_∞( #{α: |e_α| > t}/n + #{α: dist(a_α, D) < t}/n ) + (Lip off D_t)²‖e‖²/n,
  the first count ≤ ‖e‖²/(n t²), the second → Λ(D_{2t}) by the Master Theorem of the δ-program plus the invariant, and
  Λ(D_{2t}) → Λ(D) = 0 by (NA). Taking t = τ^{1/3} closes the induction; Ż terms pass to the limit by (ND). Lipschitz
  constants for the error propagation through entrywise products need ℓ⁴ (delocalisation) control, which I have not
  written out — hence OPEN.

**Example 2.4 ((NA) cannot be dropped). PROVED + numerics N5.** One hidden layer, μP, readout v₀ ~ N(0,1) iid,
x² = tanh(h + s𝟙) with a zero-init scalar shift s trained by sign descent. Its gradient is χ·(1/n)Σ_i dh_i with
dh = v₀ ⊙ φ′(h): E[Z^{dh}] = E[Z_{v₀}]E[φ′] = 0, so the gradient is O(n^{-1/2}) and its sign is a fair coin in the limit
(its law is symmetric under v₀ ↦ −v₀ up to the O(n^{-1/2}) term f₀ in χ). Then s₁ = ∓η with probability ½ each, and every
later width average (e.g. mean(tanh(h+s₁))) converges in law to a two-point mixture, not to a constant. Under SGD
s₁ = O(n^{-1/2}) → 0. N5 (n = 500, 2000, 8000; 12 seeds): sign gives s₁ = ±0.50 in every seed with sd of mean(φ) ≈ 0.26–0.35
at all widths; SGD gives |s₁| ≤ 0.04 and sd 0.030 → 0.007. This is the "scalar gate / q-k-norm gain common part" situation
in `docs/findings.md`: under Adam with ε below the CLT-size gradient the trajectory has no deterministic limit at all.

**2.5 Growing batch / positions (P = n^c).** No TP theorem covers a number of vectors growing with n. **OPEN.** The
statements about batch / position means in §4.9 are at fixed P (finite sums, no exponent) or at the population level
(P → ∞ after n → ∞), labelled accordingly.

---

## 3. General structure theorems

### 3.1 Polynomial dichotomy (SGD)

**Theorem 3.1 (PROVED).** Assume §2.1, φ a polynomial, the loss derivative a polynomial in (f, y) (MSE), heavy-ball
momentum and weight decay allowed. Then every limit scalar of the program — in particular E[Z^aZ^b] for any two vectors
and ‖Z^X‖² for any vector, hence every ρ̄_k numerator and denominator² — is a polynomial with rational coefficients in
c = (η_p, β, wd, σ_p², ξ_a·ξ_b, y_a).

*Proof.* Induction over program lines with the invariant: (i) each Z^X is a polynomial in a finite family 𝒢 of centred
jointly Gaussian variables (the Ẑ's) with coefficients polynomial in c; (ii) every covariance entry of 𝒢 and every
limit scalar is a polynomial in c.
- Initial vectors: input-layer outputs Z^{Uξ_a} Gaussian with Cov = σ_U² ξ_a·ξ_b; readout Z_v ~ N(0, σ_v²); data and
  targets are entries of c. ✓
- Nonlin / entrywise (φ, φ′, products, linear combinations with scalar coefficients such as −η_p χ, momentum, weight
  decay): Z^{ψ(X¹,…;θ)} = ψ(Z^{X¹},…; θ̊), a composition of polynomials. ✓
- Moment (θ = n^{-1}Σ ψ(X)): θ̊ = E ψ(Z) = E[polynomial in 𝒢] = (Isserlis/Wick) a polynomial in the covariance entries
  of 𝒢, hence in c. Isserlis holds for degenerate Gaussian vectors, so no nondegeneracy is needed. The output
  f = n^{-1}v·x and χ = ℓ′(f, y) are of this form. ✓
- MatMul by an init matrix W: Z^{WX} = Ẑ^{WX} + Ż^{WX}. Ẑ^{WX} joins 𝒢 with Cov(Ẑ^{WX}, Ẑ^{WY}) = σ_W² E[Z^XZ^Y]
  (polynomial by the previous item) and zero covariance with the Ẑ's of other matrices. Ż^{WX} = Σ_Y Z^Y
  E[∂Z^X/∂Ẑ^{WᵀY}]; the formal derivative of a polynomial is a polynomial, its expectation a polynomial in c. ✓
- Trained matrices W_k = W₀ − Σ η_p n^{-1}(·)(·)ᵀ act through MatMul by W₀ plus Moment scalars. ✓ ∎

**Corollary 3.2 (dichotomy; PROVED).** For a sum S at step k let N(c) be its numerator (E[Z^aZ^b], or ‖Z^S‖² for a
matrix–vector sum) and 𝒟 = {c: both factors live}, open. Either N ≡ 0 on ℝ^{dim c} (then ρ̄_k(S) ≡ 0 on 𝒟), or
{c ∈ 𝒟: ρ̄_k(S) = 0} is contained in the zero set of a nonzero polynomial: closed, nowhere dense, Lebesgue-null; on every
line c₀ + tν in which N is not identically 0 it has at most deg N points. The union over all k and all sums of the
exceptional sets is still null, so **for almost every constant vector, every sum with N ≢ 0 is aligned at every step**.
N ≢ 0 is certified by one nonzero Taylor coefficient at any point, e.g. at η = 0 (§3.2).
*Proof:* zero sets of nonzero real polynomials are null (induction on the number of variables plus Fubini) and a
nonzero univariate polynomial has ≤ deg roots. ∎

The engine's TP limit computes exact Taylor jets in η (`docs/findings.md`, through degree 12); for polynomial φ the jet
is the polynomial itself (if deg ≤ 12) or certifies N ≢ 0 by any nonzero coefficient.

**Theorem 3.3 (Muon; PROVED).** Under §2.2 with polynomial φ and MSE, every limit scalar is a real-analytic function of
c on the open set 𝒰 where every momentum's Frobenius limit tr(CᵀG_ACG_B) is > 0 (compositions of polynomials,
Isserlis polynomials, and Q_K, which is polynomial in its arguments times a negative power of a positive real-analytic
function). On each connected component of 𝒰 the dichotomy of Cor 3.2 holds with "algebraic" replaced by "analytic": a
real-analytic function on a connected open set that is not identically 0 has a null, closed, nowhere dense zero set,
and finitely many zeros on each compact segment of a line where it is not ≡ 0. The component containing
{η small, σ > 0} is the relevant one (at η = 0 every momentum equals the init gradient's multiple, live by hypothesis).

**OPEN 3.4 (smooth non-polynomial φ).** Real-analyticity in η of TP limits for tanh / gelu is not known to me. The
obstruction: a complex η moves arguments of φ off ℝ by an amount growing with the Gaussian variables, hitting tanh's
poles. What survives (sketch, OPEN): continuity of the limit in η at η = 0 (via an isonormal-process coupling of the Ẑ
families: Z^X(η) → Z^X(0) in L² ⇒ Ẑ^{WX(η)} → Ẑ^{WX(0)} in L², then dominated convergence), which yields the small-η
statement of Thm 3.5 whenever the order-0 coefficient ρ̄_* ≠ 0; and C^m-dependence with derivatives given by formal
differentiation if φ^{(j)} is pseudo-Lipschitz for j ≤ m+1, which yields "c_m ≠ 0 ⇒ ρ̄_k ≠ 0 for 0 < η < η*".

### 3.2 Small-learning-rate reduction (all optimizers)

Fix the direction of the lr vector, η = t·η̂, t → 0⁺. At fixed batch, every θ_l → θ₀ and every gradient history
→ (G₀, …, G₀) with G₀ the init gradient. Normalised trained parts converge:
- SGD: ΔW_{k−1}/t → −(k−1)·Σ_u χ_u η̂ n^{-1} dh_u x_uᵀ (momentum: multiply by the constant Σ_j β^j-weights);
- Muon: ΔW_{k−1}/t → −(k−1)η̂·A Q_K(C, K^{dh}, K^x) Bᵀ/n;
- Adam (bias-corrected, fixed β's, ε → 0 regime): ψ(G₀,…,G₀) = (Σ_l a_l)G₀/((Σ_l b_l)^{1/2}|G₀|) = sign(G₀), so
  ΔW_{k−1}/t → −(k−1)η̂ n^{-1} sign(G₀). **Momentum cancellation is impossible at small η with a fixed batch**: all past
  gradients coincide in the limit. (Lion likewise → sign(G₀).)

**Theorem 3.5 (small-lr reduction).** Let ρ̄_*(S) be ρ̄ of §1.3 computed with every factor at its init limit and every
trained part replaced by the normalised limit above (formulas in §4). Then ρ̄_k(S)(tη̂) → ρ̄_*(S) as t → 0⁺, for every
k ≥ j₀+1, and ρ̄_* does not depend on k (full batch). Hence ρ̄_* ≠ 0 ⇒ S is aligned at every step j₀+1 ≤ j ≤ k for
0 < t < t*(k, c).
**Status:** PROVED for polynomial-φ SGD / momentum (Thm 3.1: continuity of polynomials) and Muon (Thm 3.3). For smooth
φ: OPEN (needs the continuity sketch of 3.4). For sign / Adam-ε→0 / Lion: OPEN (needs §2.3 and the same continuity,
plus (NA) at η = 0: the init gradient entries Σ_u χ_u dh_{u,i} x_{u,j} have no atom at 0 off the structural-zero region).
*Caveat:* t*(k) is not uniform in k; the theorem says nothing about k → ∞.

### 3.3 Generic vs small-η, and why "for all constants" fails

**Example 3.6 (isolated-η zero with both factors live; PROVED + numerics N4).** Frozen features x(ξ) = Uξ
(U ∈ ℝ^{n×3} iid N(0,1), unit inputs with Gram ξ₁·ξ₂ = 0.5, ξ₁·ξ = −0.2, ξ₂·ξ = 0.6), hidden W (μP, N(0,1/n)), frozen
readout v ~ N(0,1), f = v·Wx/n, MSE with targets y₁ = y₂ = 1, one SGD step on ξ₁ then one on ξ₂, both at lr η. In the
limit dh = v always, so ΔW₂ = −η v wᵀ/n with w = χ₁x₁ + χ₂x₂, χ₁ = −1, χ₂ = f₁(ξ₂) − 1 = 0.5η − 1 (f₀ → 0,
f₁(ξ₂) = −ηχ₁E[Z_v²]K₁₂). For the sum ΔW₂·x(ξ):
  ρ̄₃ = |χ₁K_{1ξ} + χ₂K_{2ξ}| / (‖Z^w‖‖Z^x‖) = |0.3η − 0.4| / (1 + χ₂² − χ₂)^{1/2},
zero exactly at η* = 4/3, where ‖Z^w‖² = 1 + χ₂² − χ₂ = 13/9 > 0 (χ₂ = −1/3) and ‖Z^x‖ = 1: both factors live. N4 (8 seeds): η = 4/3 gives
ρ = 0.035, 0.017, 0.0115 at n = 500, 2000, 8000 (∝ n^{-1/2}); η = 1 gives 0.077 (prediction 0.0756); η = 2 gives 0.194–0.212
(prediction 0.200). No symmetry is involved.

**Example 3.7 (zero for all η at one init multiplier, no symmetry; PROVED).** Two layers, SGD, test ξ ⊥ every training
input, φ(z) = z² − 1 (even, not odd), input-layer variance σ_U²‖ξ‖² = 1. By Thm 3.11(b) below, Z^{U_kξ} = Z^{U₀ξ} is a
standard Gaussian independent of every training-built variable, so for the layer-2 sum ΔW·x¹(ξ):
E[Z^{x¹_l(ξ_u)} Z^{x¹(ξ)}] = E[Z^{x¹_l(ξ_u)}]·E[φ(N(0,1))] = 0 for every l, k, η. Changing σ_U breaks it
(Eφ(N(0,σ²)) = σ² − 1). So "for all Θ(1) constants" is false without any symmetry, while genericity in the joint
constants survives. (For this sum: Eφ(N(0,σ²)) = 0 for all σ in an interval forces the even part of φ to vanish, by
injectivity of the Gaussian (Weierstrass) transform; then the zero *is* the parity symmetry of Thm 3.11(b).)

Further isolated-constant zeros: dead gradient (Ex. 6.1), Adam momentum cancellation (Ex. 6.2).

### 3.4 Exact symmetry obstructions

**Lemma 3.9 (symmetric law ⇒ zero limit; PROVED).** If a real statistic T_n has a law symmetric about 0 for every n and
T_n → τ in probability with τ deterministic, then τ = 0. If no deterministic limit exists, T_n still cannot converge
to a nonzero constant. ∎

**Theorem 3.11 (PROVED; finite-n law invariance).**
(a) *Odd networks.* Let a linear involution T of parameter space (a ± sign per parameter tensor) satisfy: the init law
is T-invariant (zero-mean Gaussian or zero init), the loss is T-invariant, and T negates every hidden tensor h (in a
fixed set ℋ) at every θ. Then for SGD, momentum, weight decay, Adam / sign / Lion (entrywise odd maps commute with a
diagonal ±1 map; v is T-invariant) and Muon (NS_K(−M) = −NS_K(M), Frobenius norm even), the trajectory satisfies
(θ_k)_k =_d (Tθ_k)_k. Hence for h ∈ ℋ and any T-invariant vector a (constant 𝟙, data), the statistic
Σ_i a_i h_i/(n·rms a·rms h) is symmetric and **its limit is 0 for every k and every constant** (Lemma 3.9).
Instance: MLP / residual MLP with odd φ (tanh, any odd φ), RMSNorm / LayerNorm (odd maps; gains not flipped; LN biases
and all biases flipped, zero init), no multiplicative gates (a product of two negated branches is even), readout
flipped: T = (U, b¹, W^ℓ, b^ℓ, v) ↦ (−U, −b¹, W^ℓ, −b^ℓ, −v). Then **every LayerNorm centring sum Σ_i h_i and every
width mean of a hidden tensor is never aligned** — and with all biases included.
*Proof.* Equivariance of each optimizer step under T (the gradient transforms by T since T is orthogonal and L∘T = L) +
T-invariance of the init law ⇒ equality in law of trajectories by induction over steps; T negates h and fixes a. ∎
(b) *Orthogonal inputs.* Let ξ ⊥ every training input, R = I − 2ξξᵀ/‖ξ‖² acting on the input-layer weight U ↦ UR.
Init law invariant (iid Gaussian rows), training loss invariant (URξ_u = Uξ_u), and R commutes with SGD / momentum /
weight decay (orthogonal) and Muon (NS_K(GR) = NS_K(G)R). For Adam / sign / Lion R commutes iff it is a signed
permutation of coordinates, or more generally whenever *some* signed coordinate permutation P fixes every ξ_u and maps
ξ ↦ −ξ (use P instead of R). Then the test features at every step satisfy x¹_k(ξ) = φ(U_kξ) ↦ φ(−U_kξ) = −x¹_k(ξ) for odd
φ, and inductively every hidden test-input tensor flips (no biases or biases zero-init and untouched by test data), while
every training-built vector is fixed. So **ΔW^ℓ·x^{ℓ−1}(ξ), and every sum pairing a training-built vector with a
test-input hidden vector, is never aligned**, for every constant. Moreover under SGD and Muon, U_kξ = U₀ξ exactly (updates
lie in span{ξ_u}ᵀ; for Muon by the row-space identity of §2.2), and under Adam U_kξ = U₀ξ exactly when ξ = e_m and every
ξ_u has zero m-th coordinate (column m of every moment is 0, update 0/(0+ε) = 0). ∎
*Numerics N2* (3 SGD / sign steps, η = 0.5, 10 seeds, √n·ρ ≈ const means CLT): SGD coordinate ⊥: √n·ρ = 0.97, 0.62, 1.32;
SGD rotated ⊥ ((2,1),(1,−2)): 1.23, 0.70, 0.84; sign coordinate ⊥: 0.82, 0.91, 1.21; sign with ξ_u = (1,1)/√2,
ξ = (1,−1)/√2 (swap is a signed permutation fixing ξ_u and negating ξ): 1.17, 0.93, 1.02; **sign with ξ_u = (2,1)/√5,
ξ = (1,−2)/√5 (no signed permutation does it): ρ = 0.22, 0.29, 0.31 — aligned**. Non-odd φ (tanh+0.5, ReLU) with
coordinate ⊥ inputs: ρ ≈ 0.39 and 0.30 at all widths (aligned). So the hypothesis in (b) is sharp across optimizer
classes: Adam's lack of rotation equivariance *creates* alignment that SGD and Muon cannot.
*Numerics N3* (LN mean |mean h²|/rms h² at θ₃, odd tanh): √n·value = 1.19, 0.64, 1.36 (SGD), 1.02, 0.62, 1.49 (sign):
CLT, as (a) predicts.

**Lemma 3.10 (readout parity at the first trained step; PROVED).** μP-type MLP / residual MLP (in-scope primitives),
readout init v₀ iid zero-mean independent of everything else, biases zero-init, fixed batch. In the limit at θ₁
(step j₀+1 for the hidden matrices, j₀ = 1), **every width mean E[Z^h] of a hidden preactivation is 0, for every φ, every η, and every optimizer in scope** (SGD, momentum, Muon,
sign / Adam / Lion under §2.3).
*Proof.* At init the backward vectors have mean zero: dh^L = Z_{v₀}φ′(h^L) and E[Z_{v₀}φ′(h^L)] = 0 by independence;
dh^ℓ = φ′(h^ℓ)⊙Ẑ^{W^{ℓ+1,T}dh^{ℓ+1}} (the init Ż vanishes because every term carries an odd power of the backward
family, whose law is symmetric and independent of the forward family), mean 0. At θ₁ write h^ℓ_1 = W₀^ℓ x^{ℓ−1}_1 + ΔW^ℓ
x^{ℓ−1}_1. In the limit: Ẑ^{W₀x_1} has mean 0; Ż^{W₀x_1} = Σ_y Z^y E[∂Z^{x_1}/∂Ẑ^{W₀ᵀy}] where y ranges over the vectors
W₀ᵀ was applied to before θ₁, i.e. the step-1 backward vectors dh^ℓ_u — deterministic multiples of mean-zero variables;
ΔW^ℓx^{ℓ−1}_1 = −η Σ_u χ_u Z^{dh^ℓ_u} E[Z^{x_u}Z^{x_1}] (SGD; Muon: A Q Bᵀ form, still Σ_u (scalar)·Z^{dh_u}; sign:
OuterNonlin E_s[sign(χ r s_u)Z^{x_1}(s)] = sign(χ r)·(scalar) with r = Z^{dh_u} symmetric, mean 0). Biases:
Δb = −η Σ_u χ_u dh_u, mean 0. Input layer: ΔUξ = −ηΣ_u χ_u (ξ_u·ξ) dh¹_u, mean 0. ∎
*Consequence.* With Gaussian readout init the LayerNorm centring sum is **not aligned at j₀+1 for any φ**, although the
engine's upper recurrence reads it aligned from step 2. *Numerics N3b* (10 seeds, √n·value): at θ₁ (step 2) ReLU 1.03,
0.78, 1.09 (SGD), 1.10, 0.67, 1.18 (sign); tanh+0.5 1.08, 0.82, 1.10 — CLT; at θ₂ (step 3) ReLU 1.47, 2.57, 5.10 (SGD),
1.71, 2.74, 5.79 (sign); tanh+0.5 1.24, 1.74, 2.85 / 1.95, 3.47, 6.63 — aligned (∝ √n). Mechanism at θ₂: the readout
acquires a mean −ηχ₀E[φ(h^L_u)] at step 1, which the step-2 W-update carries into h. That E[Z^{h₂}] ≠ 0 generically is
**OPEN** as a theorem (numerics only; for polynomial φ it is a polynomial certificate computable by the engine).
With **zero readout init** (μP practice) W's j₀ is 2 and the same mechanism gives the mean at θ₂ = step j₀+1.
*Lesson for T2:* mean-type sums need a nonzero-mean *source*, which training builds one step after the path's first
update when the init is zero-mean; the third recurrence must start such sums at j₀+2 (or at the step the source turns
on), not j₀+1.

### 3.5 Gaussian positivity

**Lemma 3.8 (PROVED).** Let (X, Y) be centred jointly Gaussian, Var X = s², Var Y = t², Cov = c, |c| < st.
(i) (Plackett/interpolation) For f, g absolutely continuous with polynomially bounded f, g, f′, g′:
∂_c E[f(X)g(Y)] = E[f′(X)g′(Y)]. (Proof: ∂_c p_c = ∂_x∂_y p_c for the bivariate density; integrate by parts twice.
Extends by mollification to monotone f, g with f′, g′ nonnegative measures.)
(ii) If f, g are nondecreasing and non-constant, E[f′(X)g′(Y)] > 0 (the density is positive everywhere), so
c ↦ E[f(X)g(Y)] is strictly increasing on (−st, st) and Cov(f(X), g(Y)) has the sign of c, strictly.
(iii) Consequences for φ nondecreasing non-constant: odd φ ⇒ sign E[φ(X)φ(Y)] = sign c, zero iff c = 0; φ ≥ 0
(ReLU, softplus, sigmoid) ⇒ E[φ(X)φ(Y)] > 0 for every c > −st; derivative kernels E[φ′(X)φ′(Y)] > 0 for |c| < st, and
for c = st; for ReLU, E[1{X>0}1{Y>0}] = ¼ + arcsin(c/st)/(2π) > 0 iff c > −st.
(iv) For non-monotone φ (gelu: φ′ < 0 below ≈ −0.75; the TP4b audit records the same failure of its Assumption 2.8.2)
none of (ii)–(iii) holds in general; equal-variance Mehler expansions give E[φ(X)φ(Y)] = Σ_m a_m² m! (c/s²)^m ≥ 0 for
c ≥ 0 when s = t, but unequal variances allow either sign.

**MLP init kernels** (μP, unit multipliers for brevity): h¹ = Uξ, x^ℓ = φ(h^ℓ), h^{ℓ+1} = W^{ℓ+1}x^ℓ, f = v·x^L/n.
K^0(a,b) = ξ_a·ξ_b; Σ^1 = K^0; K^ℓ(a,b) = E[φ(h^ℓ_a)φ(h^ℓ_b)], Σ^{ℓ+1} = K^ℓ; backward (no loss factor)
B^L(a,b) = E[φ′(h^L_a)φ′(h^L_b)], B^ℓ = B^{ℓ+1}·E[φ′(h^ℓ_a)φ′(h^ℓ_b)] — exact in the TP limit at init (init Ż = 0, as in
Lemma 3.10's proof). By Lemma 3.8, for monotone odd φ: sign K^ℓ(u, ξ) = sign(ξ_u·ξ), zero iff ξ_u ⊥ ξ, and
B^ℓ(u, ξ) > 0 always; for monotone φ ≥ 0: K^ℓ(u, ξ) > 0 for ℓ ≥ 2 always and for ℓ = 1 unless ξ = −λξ_u.

---

## 4. Per-primitive results

Throughout: SGD unless stated; P = 1 training input ξ_u (or the batch as stated); test / next input ξ (ξ = ξ_u for
full-batch training on one input); χ_u = ℓ′(f₀(ξ_u), y_u) (→ −y_u in μP since f₀ → 0).

### 4.1 Linear, ΔW·x

**Theorem 4.1 (PROVED).** ρ̄_*(ΔW^ℓ·x^{ℓ−1}) = √(aᵀK^{dh}a) / ( (χᵀ(K^{dh} ∘ K^x)χ)^{1/2} K^x(ξ,ξ)^{1/2} ), with
a_u = χ_u K^x(u, ξ), K^x = K^{ℓ−1}, K^{dh} = B^ℓ. Nonzero ⟺ a ∉ ker K^{dh}. P = 1: ρ̄_* = |K^x(u,ξ)|/√(K^x(u,u)K^x(ξ,ξ)).
(Directly from §1.3 and §3.2.) For MLPs: **aligned at j₀+1 for small η and for generic constants (polynomial φ)** iff
K^{ℓ−1}(u, ξ) ≠ 0, i.e. (monotone odd φ) ξ_u·ξ ≠ 0; (monotone φ ≥ 0) always for ℓ ≥ 2. When K^x(u,ξ) = 0 by
accident (not symmetry) the next coefficient is c₁ = E[Z^{x_u} φ′(h^{ℓ−1}(ξ)) Z^{δh(ξ)}], δh = ∂_ηh₁ at 0.
Hypothesis necessity: Thm 3.11(b) (orthogonal + odd ⇒ zero ∀ k); Ex. 3.6 (isolated η); Ex. 3.7 (accidental variance).
**Adam / sign (ε → 0), P = 1:** ρ̄_* = |E[sign(Z^{x_u})Z^{x(ξ)}]| / ‖Z^{x(ξ)}‖ (rms of sign = 1 off structural zeros;
with ReLU features divide by P(x_u ≠ 0)^{1/2}); jointly Gaussian factors give √(2/π)|Cov|/(sd_u sd_ξ). ReLU features:
E[1{h_u>0}relu(h)] > 0 always. General P, Gaussian column law with Gram C: the row function is
F(r) = √(2/π)⟨χ∘r, C_{·ξ}⟩/((χ∘r)ᵀC(χ∘r))^{1/2}, nonzero in L²(r) iff C_{·ξ} ≠ 0 (given the row law of r has full
support). OPEN only through §2.3. **Muon:** P = 1 identical to SGD (NS of a rank-one matrix is a positive multiple of
it); general P: replace a by Q_K K^x(·, ξ).

### 4.2 Linear backward, trained gain (ΔWᵀdy)

**Theorem 4.2 (PROVED).** Swap the roles: ρ̄_*(ΔW^{ℓ,T}·dh^ℓ(ξ)) = √(bᵀK^xb)/((χᵀ(K^{dh}∘K^x)χ)^{1/2}K^{dh}(ξ,ξ)^{1/2}),
b_u = χ_u K^{dh}(u, ξ). P = 1: |B^ℓ(u,ξ)|/√(B^ℓ(u,u)B^ℓ(ξ,ξ)). **For monotone φ and a scalar output this is > 0 for
every data law** (B > 0 by Lemma 3.8): aligned at j₀+1 (small η; generic for polynomial φ) with no data hypothesis.
*Hypothesis that cannot be dropped — loss-gradient correlation.* With vector outputs dh_u = Σ_c χ_{u,c} v_c⊙φ′(h_u),
so K^{dh}(u,ξ) = ⟨χ_u, χ(ξ)⟩·B. MSE with orthogonal targets (y_u = e₁, y = e₂, f₀ → 0): ⟨χ_u, χ(ξ)⟩ = 0, so ρ̄_* = 0.
Then the O(η) coefficient takes over: training on ξ_u gives f₁(ξ) = −ηΘ(u,ξ)χ_u, so ⟨χ_u, χ₁(ξ)⟩ = −ηΘ(u,ξ) ≠ 0 when the
NTK-type kernel Θ(u, ξ) ≠ 0: aligned for generic η with constant ∝ η (the small-constant mechanism of §7).
Sign / Muon analogues as in 4.1.

### 4.3 Linear weight gradient G_W = Σ_u dy_u x_uᵀ

At fixed P the "sum over uses" is a finite sum: no width exponent is at stake; its size is the G1 trace
‖G‖²_F·n² → χᵀ(K^{dh}∘K^x)χ (Frobenius form of G1), > 0 iff χ ∉ ker(K^{dh}∘K^x) (Schur product theorem: PSD). Exact
cancellation needs a data coincidence (G1's u = v = 1, x = ±1; or two copies of one input with opposite loss factors).
Generic: **PROVED** (polynomial in c, nonzero at η = 0 for P = 1). Coherence over P = n^c uses: **OPEN** (§2.5).
Sign: the entry-share and damped-share bounds are G1 / G2 (given).

### 4.4 W₀·Δx_built

Inside TP the question has content for fan-out O(1) (readout v ∈ ℝ^{m×n}) and as the Ż coefficient for square W.
**Theorem 4.4 (PROVED, first order, SGD, MLP).** (a) Ż coefficient: Ż^{W^{j+1}Δx^j(ξ)} = s_{j+1} Z^{dh^{j+1}_u} + O(η²)
with s₁ = 0 and s_{j+1} = E[φ′(h^j(ξ))φ′(h^j_u)]·(s_j − η_jχ_uK^{j−1}(u, ξ)).
*Proof:* first order, Δh^j(ξ) = −η_jχ_uK^{j−1}(u,ξ)dh^j_u + Ẑ^{W^jΔx^{j−1}} + s_jZ^{dh^j_u}, Δx^j = φ′(h^j)Δh^j, and
dh^j_u = φ′(h^j_u)Ẑ^{W^{j+1,T}dh^{j+1}_u}; apply the Ż rule. ∎
(b) Readout scalar sum: n^{-1}v₀·Δx^L(ξ) → −χ_u Σ_{ℓ=1}^{L} η_ℓ K^{ℓ−1}(u,ξ)B^ℓ(u,ξ) + O(η²) (the μP NTK of the
feature-changing layers).
Under monotone φ every term has the sign of ξ_u·ξ (odd φ) or is positive for ℓ ≥ 2 (φ ≥ 0), so the leading coefficient is
nonzero iff ξ_u·ξ ≠ 0 (odd) / always except ℓ=1 cancellations at specific η-ratios (φ ≥ 0 with ξ_u·ξ < 0: generic).
Fan-out n^c with 0 < c < 1: outside TP, **OPEN**.

### 4.5 Entrywise φ

No width sum; the T1 content is liveness of Δφ(x) = φ(x+Δx) − φ(x): ‖Z^{Δφ}‖ > 0 iff
P(φ(Z^x + Z^{Δx}) ≠ φ(Z^x)) > 0. Strictly monotone φ: iff Δx is live (**PROVED**, trivial). Smooth: the linearised
rule φ′(x)Δx is the first-order term of the polynomial / jet.
**Example 4.6 (ReLU, PROVED).** One-layer ReLU features, no bias, one SGD step on ξ_u, test ξ = −ξ_u. Then
h(ξ) = −h_u, Δh(ξ) = ΔUξ = ηχ_u‖ξ_u‖² 1{h_u>0} g with g = Ẑ^{W₀ᵀdh²_u} an independent Gaussian. The linearised change
1{h(ξ)>0}Δh(ξ) = 1{h_u<0}1{h_u>0}(…) ≡ 0, but Δx(ξ) = relu(−h_u + cηg)1{h_u>0} (c = χ_u‖ξ_u‖²) has
E[Δx²] = ∫_0^∞ E[(cηg − t)_+²]p(t)dt = p(0)E[(cηg)_+³]/3 + O(η⁴) ∝ |η|³: live for every η ≠ 0, rms ∝ |η|^{3/2}, not
analytic at η = 0. So for ReLU (i) liveness is not given by the linearised rule, (ii) "leading Taylor coefficient"
must be replaced by one-sided fractional asymptotics, (iii) alignment at a fixed Θ(1) η is unaffected (exponent-level).
Substitute for analyticity (**OPEN**, conjecture): for ReLU under SGD the limit scalars are real-analytic in η on (0, ∞)
off a discrete set (Gaussian integrals of piecewise polynomials over regions with analytically moving boundaries).

### 4.6 Products / gates

Δ(a⊙b) = Δa⊙b + a⊙Δb + Δa⊙Δb: liveness can fail only by an a.s. cancellation in the limit. Generic: polynomial class
(**PROVED** via Thm 3.1 when the cancellation polynomial is ≢ 0, certified at η → 0 by
E[(Z^{Δa}Z^b + Z^aZ^{Δb})²] at first order). A scalar gate g·x has gradient n^{-1}Σ_i x_i dz_i — a width sum; it is 0
at init (dz mean-zero, independent), O(η) after one step (even·even + odd·odd parity terms), so aligned generically
from j₀+1 with constant ∝ η; and *never* aligned under Thm 3.11(a)-type symmetry if the gate input and dz have opposite
parity. Gates break Thm 3.11(a) (product of two odd branches is even).
**Proposition 4.7 (product saddle; PROVED).** z = a⊙b with a, b ∈ ℝ^n both initialised at relative size n^{-d}
(rescaled Z^a, Z^b live, i.e. the factors are small but nonzero with an atomless law), gradient ∂L/∂a = dz⊙b. SGD: the
update of a is O(n^{-d}) and the deficit closes in ≈ d·log n/log(1+√(η_aη_b c²)) steps (problem §5). sign / Adam with ε
below n^{-d}× the gradient scale: Δa = −η sign(dz⊙b) is Θ(η) after one step (sign is 0-homogeneous; (NA) holds because
Z^b is atomless), so b's gradient dz⊙a₁ is Θ(1) at the next step: escape in one step. Muon: NS_K(M/‖M‖_F) is
scale-free, same one-step escape (given (H-Mu) at the normalised scale). Adam with ε above the saddle gradient: damped,
degree 1, SGD-like Θ(log n). ∎

### 4.7 Residual adds

Δ(x + f(x)) = Δx + Δf: liveness fails only by an a.s. cancellation Z^{Δf} = −Z^{Δx}; polynomial dichotomy applies
(**PROVED** generic, with the first-order certificate E[(Z^{Δx} + Z^{Δf})²] at η → 0). No sum, no other T1 content at
fixed depth.

### 4.8 Normalisations

- rms sum Σx_i²: ρ = 1 identically (positive terms). **PROVED.**
- Change of rms², n^{-1}Σ x_iΔx_i: at θ₁ for a preactivation, the O(η) part of Δx is readout-odd (Lemma 3.10's
  parity), so the alignment is O(η²): generic, small constant.
- **RMSNorm backward projection** n^{-1}⟨y, dy⟩ (dx = (dy − y⟨y,dy⟩/n)/rms x). At init: 0 (dy mean-zero independent
  part; init Ż = 0). **Theorem 4.8 (PROVED).** Model: y = RMSNorm(input) frozen with Gram K = E[Z^{y_u}Z^{y}],
  h = Wy, x = φ(h), f = v·x/n, one SGD step on y_u (W and v trained, μP). Then
  E[Z^yZ^{dy₁}] = −ηχ_u ( 2KΦ₁₁ + K²Φ₂₂ + Φ₀₂ + KΦ₁₃ ) + O(η²),  Φ_ab = E[φ^{(a)}(h_u)φ^{(b)}(h)], corr(h_u,h) = K.
  *Proof:* dy₁ = W₀ᵀdh₁ + ΔW₁ᵀdh₁ with dh₁ = v₁⊙φ′(h₁), v₁ = v₀ − ηχφ(h_u), h₁ = Ẑ^{W₀y} − ηχK Z_{v₀}φ′(h_u). The ΔW
  term gives −ηχK E[Z^{dh_u}Z^{dh}] = −ηχKΦ₁₁. Ż^{W₀ᵀdh₁} = Z^{y_u}E[∂_{Ẑ^{W₀y_u}}Z^{dh₁}] + Z^yE[∂_{Ẑ^{W₀y}}Z^{dh₁}] with
  E[∂_{Ẑ^{W₀y_u}}Z^{dh₁}] = −ηχ(Φ₁₁ + KΦ₂₂) + O(η²) and E[∂_{Ẑ^{W₀y}}Z^{dh₁}] = −ηχ(Φ₀₂ + KΦ₁₃) + O(η²); Ẑ^{W₀ᵀ·} is
  independent of y. Sum. ∎ At K = 1 (same input), by Stein: coefficient = Eφ′² + E[hφφ′] + E[hφ′φ″].
  *Numerics N1* (tanh, η = ±0.02 antithetic, 6 seeds): K = 1: 0.462, 0.470, 0.465 vs prediction 0.464, 0.470, 0.465
  (n = 1000, 2000, 4000); K = 0.5: 0.163, 0.158, 0.157 vs 0.159, 0.161, 0.160; K = 0: 0.004, −0.001, −0.001 vs 0
  (tanh odd: Φ₀₂(0) = Eφ·Eφ″ = 0 — the orthogonal-input symmetry). Scanning η ∈ [0.25, 8] at K = ±0.5, ±0.3, 1 found no
  sign change (no isolated zero in this family).
- **LayerNorm centring** n^{-1}Σ_i h_i: never aligned for odd networks (Thm 3.11(a), all optimizers, all k); not
  aligned at j₀+1 for any φ with zero-mean independent readout init (Lemma 3.10); aligned at j₀+2 generically
  (numerics; OPEN as a theorem). The engine's T reading from step 2 is wrong at step j₀+1 here.

### 4.9 Position / batch means

At fixed P: Σ_u dy_u is a finite sum; nonvanishing iff the χ-weighted combination of the live vectors Z^{dy_u} is ≠ 0
(generic, polynomial class). Coherence over P = n^c: **OPEN** (no TP theorem). Population-level obstruction
(**PROVED** at P = ∞, the batch law replaced by the data law; the growing-P order statement is **HEURISTIC**): if the data
law is symmetric under (ξ, y) ↦ (−ξ, −y) and the network is odd in ξ (odd φ, no biases), then χ(−ξ)dh(−ξ) = −χ(ξ)dh(ξ),
so E_ξ[χ dh] = 0 for every θ in the odd class: a bias gradient's population mean is zero. If the bias is trained, a
symmetrised batch (exact ± pairs) keeps it exactly 0 (exact, data-level zero the engine cannot see); an iid batch from the
symmetric law gives an O(P^{-1/2}) mean that stays O(P^{-1/2}) at fixed k.

---

## 5. Hypotheses used, and why each is needed

| Hypothesis | Used for | Example showing it cannot be dropped |
|---|---|---|
| (H-scale) engine scales = stable TP scaling | existence | if a sum the engine reads aligned is not, the downstream vector's rescaled limit is 0 (not live): this is T1 itself |
| pseudo-Lipschitz φ′, Q (or (NA)+(ND)) | existence | Ex. 2.4: sign on a CLT-zero gradient ⇒ random limit (N5) |
| fixed batch, fixed K (Muon) | existence, finite rank | none needed; P = n^c is simply outside TP (OPEN) |
| input correlation K^{ℓ−1}(u,ξ) ≠ 0 (or φ ≥ 0) | ΔW·x, Ż, readout sum at η → 0 | Thm 3.11(b) orthogonal + odd ⇒ zero ∀ k, all constants (N2) |
| non-odd network or nonzero-mean source | width means, LN centring | Thm 3.11(a) odd network ⇒ zero ∀ k (N3) |
| nonzero-mean source *already built* | means at j₀+1 | Lemma 3.10: zero at j₀+1 for every φ (N3b) |
| loss-gradient correlation ⟨χ_u, χ⟩ ≠ 0 | trained gain at η → 0 | orthogonal vector targets (§4.2): order-0 coefficient 0, O(η) takes over |
| genericity of constants | every class | Ex. 3.6 isolated η* = 4/3 (N4); Ex. 3.7 accidental variance; Ex. 6.1, 6.2 |
| polynomial φ (analytic) | generic-η dichotomy | ReLU Ex. 4.6: non-analytic (|η|³); tanh: OPEN |
| small η (when only continuity is available) | sign/Adam, smooth φ | t*(k) not uniform in k; Adam cancellation Ex. 6.2 occurs at Θ(1) η only |
| signed-permutation condition for Adam's symmetry | Thm 3.11(b) under Adam | rotated ⊥ pair (2,1)/(1,−2): aligned under sign (N2) |
| monotone φ | positivity of leading coefficients | gelu: φ′ < 0 regions, Lemma 3.8(iv); positivity arguments fail (the TP4b audit records the same) |

---

## 6. Optimizer classes

**SGD ± momentum ± weight decay.** Existence: TP4 (φ′ pseudo-Lipschitz). Polynomial φ: full polynomial dichotomy in all
constants, small-η reduction, leading coefficients of §4. No extra hypothesis beyond the data-level ones of §5.
**Example 6.1 (dead gradient at an isolated η; PROVED).** Frozen features x, trained μP readout, MSE: χ₁ = χ₀(1 − ηq),
q = ‖Z^x‖². At η = 1/q every step-≥2 gradient has limit 0 (path dead at step 2, live for every other η). Generic only.

**Adam / sign / Lion, ε below the gradient (e = 0).** Existence: OPEN (§2.3, needs (NA), (ND)); Ex. 2.4 shows (NA) is
necessary. Small-η: momentum cancellation cannot occur at a fixed batch (§3.2); ρ̄_* given by sign-functionals (4.1).
**Example 6.2 (momentum cancellation at an explicit η; PROVED).** Frozen features x (m₁ = E|Z^x|), readout trained by
bias-corrected Adam, ε → 0, MSE, χ₀ > 0. Step 1: Δv = −η sign(χ₀x), so χ₁ = χ₀ − ηm₁. Step 2 numerator
a₁G₁ + a₂G₂ = (a₁χ₀ + a₂χ₁)x with a₁/a₂ = β₁ (bias-corrected weights a₁ = β₁/(1+β₁), a₂ = 1/(1+β₁)). It vanishes iff
η = η* = χ₀(1 + β₁)/m₁: the entire step-2 update is 0 in the limit (G3's (2Z, −Z) history at β₁ = ½). Generic-η
nonvanishing survives; "for all constants" fails. Generic-η for Adam: **OPEN** (Q₀ is 0-homogeneous and piecewise
analytic; Q_ε with ε̃ > 0 is C¹ but not C² at 0 since √(g²) = |g|).
ε damping (ε above the gradient): the limit map is linear g/ε̃ ⇒ SGD class (polynomial dichotomy for polynomial φ). ε
comparable: TP4b existence, generic-η OPEN.
Symmetry: Adam keeps Thm 3.11(a) (odd networks) but breaks Thm 3.11(b) unless a signed permutation realises the
reflection — it can *create* alignment that SGD cannot (N2).

**Muon.** Existence by reduction (H-Mu); analytic dichotomy for polynomial φ (Thm 3.3); P = 1 behaves exactly as SGD in
direction; rotation equivariance keeps both symmetries of Thm 3.11. Fixed K, fixed batch essential; the problem's
spectral-spread caveat (§5, executed) concerns P → ∞ / rank growth, outside this scope.

---

## 7. Measured deficits (HEURISTIC, partly out of scope)

*Small-constant mechanism.* If ρ̄_* = 0 but c_m ≠ 0, then ρ̄_k ≈ c_m η^m: aligned in the limit but with a constant ∝ η^m.
At finite width the CLT part is ≈ n^{-1/2}, so the measured slope is unaligned until n ≳ (c_mη^m)^{-2} — about 400 to
10⁴ for η = 0.05, m = 1, |c₁| ∈ [0.1, 1]. Under sign / Adam ρ̄_* is an η-independent sign-functional (§4.1), so the
constant is O(1) from j₀+1: consistent with "SGD at lr 0.05 unaligned at steps 2–4; Adam at μ from step 1". *Layer-0
attention n^{-1/2}:* layer-0 inputs are lookups (independent Gaussian embeddings per token), so cross-token feature
kernels vanish at init exactly as in Thm 3.11(b)/Ex. 3.7: a sum pairing an update built from some tokens with another
token's embedding is a CLT sum at every k (independence + zero mean, any optimizer); at layer 1 attention mixes tokens
and the kernels become nonzero. Verifying this needs the attention rules (other agent).

---

## 8. Table: primitive × optimizer (fixed batch, fixed k, in the TP limit)

Legend: **j₀+1 (s)** aligned from step j₀+1 for 0 < η < η*(k); **j₀+1 (g)** aligned from j₀+1 off a null closed set of
constants (polynomial φ); **never** = 0 for every k and constant; **Θ(log n)**; **open**.

| Primitive | SGD ± mom | Adam/sign/Lion (ε below grad) | Adam ε damped | Muon |
|---|---|---|---|---|
| ΔW·x | j₀+1 (s,g) iff K^{ℓ−1}(u,ξ)≠0 [monotone φ ≥ 0: always]; never under 3.11(b) | j₀+1 (s) iff E[sign(Z^{x_u})Z^x]≠0, needs §2.3; never under 3.11(b) only with signed-permutation symmetry; generic open | as SGD | as SGD (Q_K); j₀+1 (s, g-analytic) |
| backward trained gain | j₀+1 (s,g), scalar output & monotone φ: no data hypothesis; vector outputs need ⟨χ_u,χ⟩≠0 at init, else O(η) constant | j₀+1 (s), needs §2.3 | as SGD | as SGD |
| weight gradient (fixed P) | live iff χ ∉ ker(K^{dh}∘K^x) (g) | G1/G2 entry shares (given) | as SGD | live iff momentum live (H-Mu) |
| weight gradient (P = n^c) | open | open | open | open (rank grows; spectral spread) |
| W₀Δx_built (readout / Ż) | j₀+1 (s,g) iff ξ_u·ξ ≠ 0 (odd monotone φ); Ż recursion s_j | j₀+1 (s), needs §2.3 | as SGD | as SGD |
| entrywise smooth monotone | live iff Δx live | same | same | same |
| entrywise ReLU | live for every η>0 in Ex. 4.6; non-analytic; generic open | needs (NA) (composite form) | as SGD | as SGD |
| products / gates | generic (g); product saddle Θ(log n) | one-step escape (Prop 4.7) if ε below saddle gradient | Θ(log n) | one-step escape |
| scalar gate sum | j₀+1 (g), constant ∝ η | existence fails if limit gradient is 0 (Ex. 2.4); else j₀+1 (s) | as SGD | as SGD |
| residual add | generic (g) | generic open | (g) | (g) |
| rms sum | always (ρ = 1) | always | always | always |
| RMSNorm projection ⟨y,dy⟩ | j₀+1 (s,g) with c₁ of Thm 4.8 (≠0 for tanh at K ≠ 0); never at K=0, odd φ | j₀+1 (s) open-sketch | as SGD | as SGD |
| LN centring / width means | **not at j₀+1** (Lemma 3.10, any φ); j₀+2 numerically; never for odd networks | same (Lemma 3.10 and 3.11(a) hold) | same | same |
| position/batch mean (fixed P) | generic | generic open | generic | generic |
| position/batch mean (P = n^c) | open; never at population level for symmetric data + odd net (heuristic in P) | same | same | same |

---

## 9. Numerical checks run (python3 + numpy, CPU, each < 5 min)

Scripts in num/:
- `n1_rmsnorm_proj.py` (N1): Thm 4.8 coefficient vs finite width (n = 1000–4000, antithetic ±η, 6 seeds): agreement
  within ≤ 2.5% and within 1–2 standard errors; `n1b_scan.py`, `n1c.py`: η-scans, no sign change.
- `n2n3_mlp.py`, `n2b.py` (N2, N3): 2-hidden-layer μP MLP (d = 8, n = 256, 1024, 4096), SGD and sign descent, η = 0.5,
  3 steps; ΔW·x(test ⊥) alignment and LN mean; 10 seeds.
- `n3b.py` (N3b): LN mean at θ₁ vs θ₂ (readout parity).
- `n4_isolated_eta.py` (N4): Ex. 3.6, η ∈ {1, 4/3, 2}, n = 500–8000, 8 seeds.
- `n5_sign_scalar.py` (N5): Ex. 2.4, random ±η sign step.
These are finite-width regression checks of theorems stated above, not inputs to them.

---

## 10. Lean 4 + Mathlib formalisability

Clean as stated:
1. Thm 3.11 (a), (b) at finite n: an orthogonal / signed-permutation linear map commuting with the step map and
   preserving the init law gives equality in law of trajectories; plus Lemma 3.9 (symmetric law + deterministic limit
   ⇒ 0). Needs only pushforward-measure invariance and induction; optimizer equivariances are algebraic (sign odd and
   permutation-equivariant; NS_K(GR) = NS_K(G)R and NS_K(−G) = −NS_K(G); SGD linear).
2. Row-space facts: SGD / Muon updates annihilate ξ ⊥ span{ξ_u}; sign(abᵀ) = sign(a)sign(b)ᵀ; Adam column-zero.
3. Cor 3.2's algebra: a nonzero univariate polynomial has finitely many roots (`Polynomial.card_roots'`); the
   multivariate null-set statement needs a short Fubini induction (not in Mathlib as such, I believe).
4. The G1-type formulas of §1.3 / Thm 4.1 / 4.2 (Schur product PSD, "a ∉ ker K ⟺ aᵀKa > 0").
5. Ex. 6.1, 6.2, 3.6: closed-form arithmetic (η* = 1/q, η* = χ₀(1+β₁)/m₁, η* = 4/3).
6. Lemma 3.8 needs bivariate Gaussian densities and Plackett's identity: feasible but substantial.
Not cleanly formalisable now: anything resting on the TP Master Theorem (Thm 3.1, 3.3, 3.5, 4.4, 4.8, Lemma 3.10),
unless the Master Theorem is taken as a stated premise (then Thm 3.1's induction is formalisable given Isserlis, which
Mathlib lacks); §2.3 is not proved at all.

## 11. Most valuable next results

1. **Engine certificate (directly usable):** per sum, evaluate the TP-limit Taylor jet in η at η = 0 (the engine already
   computes jets); a nonzero coefficient certifies alignment at that step (generic for polynomial φ by Cor 3.2, small η
   otherwise). Zero jets flag exactly the symmetry-killed sums of Thm 3.11 / Lemma 3.10, which the engine should then
   state as "not aligned" rather than "undetermined".
2. Prove the extended Master Theorem of §2.3 under (NA), (ND) (sign / Adam ε→0 / ReLU).
3. "Symmetry or generic" conjecture (OPEN): if N ≡ 0 in all constants (including the init multipliers and data Gram),
   then a law-preserving involution forces it (Ex. 3.7's transform argument proves it for that sum).
4. Prove E[Z^{h}] ≠ 0 at j₀+2 generically (Lemma 3.10's sequel) and feed the "+1 per mean source" rule into T2's third
   recurrence.
