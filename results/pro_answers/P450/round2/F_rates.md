# P450 round 2 / F — quantitative Master Theorem and what it unlocks

> **Status note.** Some verdicts here are superseded by later P450 parts; `../../P450.md` (§1 verdicts, §9 cross-check) is authoritative.

Scripts (every number below): `P450/scripts/round2/f/` (`repo_rate_growth.py`, `onset_sim.py`, `onset_deep2.py`,
`aec_patterns.py`). Notation: |a|_n := (n⁻¹Σ_i a_i²)^½, |a|_{L^q_n} := (n⁻¹Σ_i|a_i|^q)^{1/q}, ‖·‖ operator norm.

## Verdicts

| Item | Verdict | Statement |
|---|---|---|
| 1. Master Theorem with error C^k n^{−½} | **OPEN** for programs with n×n Gaussian matrices. **PROVED** for mean-field particle programs (two-layer nets, no n×n matrix): error ≤ C^k n^{−½} in L², C explicit, uniform in the batch (Thm 1.1, Cor 1.2). Thm 1.1 is classical propagation of chaos with the constants written out. Best explicit general bound in the repo: tail constant ln A_K ≥ 2K² ln 4 − O(K) for all parameters (log₁₀A_K ≈ 13K² at the computed parameters, K ≤ 12), window K = O((log n)^½) for Lipschitz φ; it needs reused pivots ≥ λ > 0, which fails at every stationary point (Prop 1.3). | §1 |
| 2. Θ(log n) onset in networks | **PROVED** for deep linear μP nets of any depth (all layers trained) and two-layer nonlinear μP / mean-field nets (a and v trained): one datum, GD, MSE with the target at the init limit, EoS multiplier −r: τ_n(ε) = ½ ln n/ln r + O_P(1) for every ε ∈ (0, ε₁] (Thms 2.2, 2.3). Item 1 is neither used nor sufficient: a C^k n^{−½} bound gives only the lower bound τ ≥ ½ ln n/ln C. Deep nonlinear nets: **OPEN**; the missing piece is one path-regularity bound (H) (§2.4). | §2 |
| 3. AEC, multi-layer polynomial continuations | **PROVED** for single-pass continuations of sign-type linear reads (each matrix applied at most once to u-dependent vectors after the read; rowwise maps polynomially growing PL; averages), which makes T1b Thm 2.3 AEC-free there, under T1b's black box and (ND) (Thm 3.1, Cor 3.5). Multi-step training after the read is outside the scope. **OPEN** with matrix reuse after the read, or with reads whose u-dependence is continuous (Adam/Muon germs, B ≥ 2): obstruction in §3.4. | §3 |
| 4. T3.3 trained, P = n^c | **PROVED** for two-layer mean-field nets trained by full-batch GD on P examples, any c > 0, bounded data: error to the population limit ≤ C^k(n^{−½} + P^{−½}), with no P/n term; γ = 1 iff the population coherent part M_k ≠ 0, else γ ≤ max(½, 1 − 1/(2c)) in probability (Thm 4.1, Cor 4.2). Deep nets: **OPEN**. An exact example shows a √(P/n) relative error from n-dimensional positions (Ex 4.3). | §4 |

What the repository already proves (used, not re-derived):
- `RatesGen.netsor_master_rate` (`Proofs/RatesGeneral/Master.lean`) is the only general master theorem with explicit
  constants. It covers every `GenX` program with `PhiReg` maps under `PivotOK lam` and gives
  P(|avg − limit| ≥ x) ≤ A/(n x²) + B/n, with (A, B) = `rTest` from the recursions `qSt`, `rPar`, `rChol`, `rLLN`
  (`Defs.lean`). `netsor_mlp_t_steps_rate` (`Train.lean`) is its T-step MLP instance.
- `netsor_measurable_master_rate` (`Proofs/Programs/Measurable/Master.lean`) and the `Rate/` ideals (`CvI`,
  `netsorGenM_master_I`) are pivot-free but qualitative: the bad-event probability lies in a rate ideal (O(n⁻²)), with
  no constants. `OuterRate/` (`encoded_scalar_rate`, `encoded_vector_rate`) is root-rate per fixed program;
  `VardimRate/` is forward-only. None states a dependence on the number of instructions.
- Tools cited below: `Poincare.integral_centered_pow_le_of_lipschitzWith` (Gaussian Lipschitz moment bound,
  `Proofs/Poincare/StdGaussian.lean`), `opNorm_bad_le_subG` / `opNorm_I` (operator norm ≤ 8 off an exponentially small
  event), and `resampleGen_law` (the exact conditioning law, `Programs/General/LawG.lean`).

---

## 1. Item 1

### Thm 1.1 (mean-field particle programs: C^k n^{−½}) — PROVED (classical)
This is the classical synchronous-coupling propagation-of-chaos bound, written with explicit constants. The
attribution (Sznitman; the e^{CT}/√n mean-field bounds of Mei–Montanari–Nguyen) is from memory and unchecked. Only the
explicit k-dependence and the uniformity in P are used below.
**Setting.** Particles z_{i,0} ∈ ℝ^m iid ~ μ₀, i ≤ n. Data ξ_1..ξ_P are fixed, with labels y_b. At each step t:
f_{t,b} := n⁻¹Σ_i g(z_{i,t}, ξ_b), χ_{t,b} := ℓ′(f_{t,b}, y_b), z_{i,t+1} := z_{i,t} + P⁻¹Σ_b F(z_{i,t}, ξ_b, χ_{t,b}).
The limit system uses the same initial particles, z̄_{i,0} = z_{i,0}, with deterministic
f̄_{t,b} := E g(z̄_t, ξ_b), χ̄_{t,b} := ℓ′(f̄_{t,b}, y_b), z̄_{i,t+1} := z̄_{i,t} + P⁻¹Σ_bF(z̄_{i,t}, ξ_b, χ̄_{t,b}).
Hence z̄_{i,t} = Φ̄_t(z_{i,0}), and the z̄_{i,t} are iid.

**Hypotheses** (all *for convenience*, the method's; none shown necessary): (A1) |F(z,ξ,χ) − F(z′,ξ,χ′)| ≤ L_F(|z−z′| +
|χ−χ′|) for |χ|, |χ′| ≤ X; (A2) |g(z,ξ) − g(z′,ξ)| ≤ L_g|z − z′|; (A3) |ℓ′| ≤ X, and ℓ′ is L_ℓ-Lipschitz in f;
(A4) M_t² := max_b Var g(z̄_t, ξ_b) < ∞.

**Conclusion.** Let e_t := (E n⁻¹Σ_i|z_{i,t} − z̄_{i,t}|²)^½ and d_t := (E P⁻¹Σ_b|f_{t,b} − f̄_{t,b}|²)^½. With
C := 1 + L_F(1 + L_ℓL_g),
e_k ≤ n^{−½} L_FL_ℓ max_{t<k}M_t (C^k − 1)/(C − 1), and d_k ≤ L_g e_k + M_k n^{−½}.
For every Lipschitz ψ, E|n⁻¹Σ_iψ(z_{i,k}) − Eψ(z̄_k)| ≤ L_ψe_k + sd ψ(z̄_k)·n^{−½}. Nothing depends on P. So for
k ≤ c ln n with c < 1/(2 ln C), every average converges at rate C^k n^{−½} → 0, in L² and hence in probability.

*Proof.* Write Δ_i := z_{i,t} − z̄_{i,t}. Split δf_b := f_{t,b} − f̄_{t,b} as
n⁻¹Σ_i[g(z_i,ξ_b) − g(z̄_i,ξ_b)] + [n⁻¹Σ_ig(z̄_i,ξ_b) − Eg(z̄_t,ξ_b)]. The first term is at most
L_g n⁻¹Σ_i|Δ_i| ≤ L_g(n⁻¹Σ|Δ_i|²)^½. The second is a centred iid average with variance ≤ M_t²/n. Minkowski in
L²(Ω × uniform b) gives d_t ≤ L_ge_t + M_tn^{−½}. By (A1),
|Δ_i′| ≤ |Δ_i| + P⁻¹Σ_bL_F(|Δ_i| + |δχ_b|) ≤ (1 + L_F)|Δ_i| + L_F(P⁻¹Σ_bδχ_b²)^½, with |δχ_b| ≤ L_ℓ|δf_b|.
Hence e_{t+1} ≤ (1 + L_F)e_t + L_FL_ℓd_t ≤ Ce_t + L_FL_ℓM_tn^{−½}. Since e₀ = 0, summing the geometric recursion gives
the bound. The ψ statement follows by the same split. ∎

**Cor 1.2 (committee machine) — PROVED.** f(ξ) = n⁻¹Σ_iv_iφ(u_i·ξ), with fixed marks v_i = ±1 and u_i ∈ ℝ^d. φ = tanh,
or any φ with ‖φ‖_∞, ‖φ′‖_∞, ‖φ″‖_∞ ≤ 1. Data |ξ_b| ≤ R, labels |y_b| ≤ Y, full-batch μP GD
u_i ← u_i − (η/P)Σ_bχ_bv_iφ′(u_i·ξ_b)ξ_b, MSE. Then |f| ≤ 1, so X = 1 + Y, L_ℓ = 1, L_g = R, M_t ≤ 1 and
L_F = η max(XR², R). Thm 1.1 gives d_k ≤ (R/(1+R))(C^k − 1)n^{−½} + n^{−½} ≤ C^k n^{−½} with C = 1 + L_F(1 + R).
*Remark (trained readout).* If v is trained, the global a-priori bound is |v_{i,t}| ≤ (1 + η_v)^t, so L_F grows
geometrically in t and the proof as written gives Π_tC_t = exp(O(k²)). This is a property of the method. With bounded
v₀ and localisation on {|χ_s − χ̄_s| ≤ 1 for s < t}, the step-t constant becomes 1 + c|χ̄_t|(1 + Σ_{s<t}|χ̄_s|), which
depends only on the limit's loss factors. That gives C^k when Σ_s|χ̄_s| < ∞ (converging training) and exp(O(k ln k))
when the χ̄_s are only bounded. (Referee's suggestion; the localisation step is a sketch here, not claimed.) For
Gaussian v₀ the per-particle constant (1 + c|v_{i,0}|)^k suggests moments of order k^{k/2}, a window
k ≲ ln n/ln ln n; this is a heuristic, not proved. C^k for trained readouts with unsummable χ̄ stays OPEN. It is not
needed for item 2 (§2).

### Prop 1.3 (what the repository's explicit theorem gives) — PROVED (definitions) + computed
(a) *Growth: ln A_K ≥ 2K² ln 4 − O(K) for every admissible parameter set* (σL_φ ≠ 0; the parameters enter only the
O(K) term). From `Defs.lean`:
- `rPar` contains `rChol (rLLN (k+1) (qGram k) R)`, and `rSqrt`, `rLLN` are linear in R.A with factor ≥ 4L². So
  A_{k+1} ≥ (16/λ²)·L(qGram k)²·A_k.
- `qGram`, `qInp`, `qCompQ`: L(qGram k) ≥ 2(|σ|L_φ·2L(qSt k))².
- The qSum term of `qNewD`: L(qSt (k+1)) ≥ 4(Θ+1)²min(k, cm)·L(qSt k) ≥ 4L(qSt k) for k ≥ 1, whatever σ is.
- A₁ > 0 comes from the `gm` term.

Hence A_{k+1} ≥ c(σ, L_φ, λ, Θ)·4^{4k}A_k, i.e. ln A_K ≥ 2K² ln 4 − O(K). The window is K = O((log n)^½) for every
parameter set. The constant in front of K² depends on the parameters.

Computed with the recursion ported verbatim (the referee checked every definition), at σ = 1, Lipschitz φ
`QC(1,0,1)`, Θ = 1, λ = ½. These parameters are admissible only if every limit pivot is ≥ 1, since Θ must bound the
inverse pivots. log₁₀ A_K:

| K | 1 | 2 | 4 | 8 | 12 | log₁₀A_K/K² at K = 12 |
|---|---|---|---|---|---|---|
| cm = 2 | 16.8 | 57.4 | 215.8 | 842.8 | 1878.2 | 13.04 |
| cm = K (SGD: every matrix reused each step) | 16.8 | 57.4 | 236.6 | 1052.1 | 2546.5 | 17.68 (still rising) |

At these parameters the bound is nontrivial only for n ≳ 10^{13K²} (K ≤ 12). log₁₀A_K/K² is not a constant: it falls
slowly, to 12.77 at K = 40 (referee), and other parameters give 8.5–15.4 (referee). The proved statement is the
2K² ln 4 lower bound above. For Lipschitz φ the window is (log n)^½, far from C^k. For polynomial φ the degree
recursion (`qCompQ`: g ← g·c.g) makes the `gm` factorials double-exponential, which reproduces T3's log log n window.
(b) *Pivots.* `PivotOK lam p (usedLater …)` demands p ≥ λ > 0 for every reused use. At a stationary point of the limit
dynamics (T3.4's setting), the vectors a matrix multiplies at steps 0..k coincide in the limit. Their limit Gram has
rank 1, every later pivot is 0, and the theorem does not apply for any constants. Near convergence the pivots should decay
geometrically, and the constants with them (`rInv`: λ⁻⁴); that is a heuristic.

### 1.4 Obstruction for programs with n×n matrices (precise)
- **(O1) Pivot-based conditioning.** Quantitative Gaussian conditioning inverts the Gram of all vectors W has met.
  Its smallest limit pivot λ_k → 0 along SGD trajectories, and = 0 at stationary points (Prop 1.3(b)). Any C^k proof
  must be pivot-free. The repo's pivot-free proofs (`netsor_measurable_master_rate`, rank-free `Rate/`) carry no
  constants.
- **(O2) Entrywise delocalization.** The pivot-free route is Lipschitz dependence on the Gaussian entries, through
  Gaussian concentration (`integral_centered_pow_le_of_lipschitzWith`). It needs the k-step map Lipschitz in |·|_n and
  ‖·‖. The backward pass contains Hadamard products (φ″(h) ⊙ dx) ⊙ δh. In |·|_n these cost ‖dx‖_∞ ≍ √(2 ln n) per
  step, since a worst-case δh may concentrate where dx is large. Counting these factors (a heuristic count, not a
  theorem), the method gives (C√ln n)^k n^{−½}, a window k ≲ ln n/ln ln n. (Rush–Venkataramanan's AMP bounds have the same window. That is my recollection, unchecked, and
  is used nowhere.) Removing the √ln n factor needs L^q_n control (q > 2) of W applied to data-dependent
  perturbations, uniformly over C ln n steps. The same gap stops items 2 (deep nonlinear) and 3 (matrix reuse).
- **Where C^k holds:** every program without n×n matrices (Thm 1.1). For φ″ ≡ 0 (deep linear) the Hadamard cost is
  absent, so C^k is plausible for the fluctuation part; not proved here. The general statement stays OPEN.

---

## 2. Item 2 — Θ(log n) onset

### Lemma E (escape with a drifting multiplier) — PROVED
Let r > 1, ρ := (1+r)/2, b, δ₀ > 0, 0 ≤ a ≤ (r−1)/4, and ε₁ := min(δ₀, (r−1)/(4b))·(ρ−1)/ρ. Let x_t ∈ ℝ satisfy, for
every t with Σ_{s≤t}|x_s| ≤ δ₀: x_{t+1} = m_tx_t with ||m_t| − r| ≤ a + bΣ_{s≤t}|x_s|. If 0 < |x₀| < ε ≤ ε₁, then
τ := min{t: |x_t| ≥ ε} < ∞ and
|τ − ln(ε/|x₀|)/ln r| ≤ 1 + (τa + bρ²ε/(ρ−1)²)/(ρ ln r).
*Proof.* Induction on t < τ: if |x_{s+1}| ≥ ρ|x_s| for all s < t, then Σ_{s≤t}|x_s| ≤ |x_t|ρ/(ρ−1) < ερ/(ρ−1) ≤
min(δ₀, (r−1)/(4b)). So the hypothesis applies, |m_t| ≥ r − (r−1)/4 − (r−1)/4 = ρ, and |x_{t+1}| ≥ ρ|x_t|. Hence
|x_t| ≥ ρ^t|x₀| and τ < ∞. For t ≤ τ, |ln|m_s| − ln r| ≤ ||m_s| − r|/ρ (both are ≥ ρ). Summing and using
Σ_{s<t}|x_s| ≤ ερ/(ρ−1) gives |ln|x_t| − ln|x₀| − t ln r| ≤ Δ_t := (ta + bρ²ε/(ρ−1)²)/ρ. Apply this at t = τ − 1
(|x_{τ−1}| < ε) and at t = τ (|x_τ| ≥ ε). ∎

### Thm 2.1 (reduction for loss-factor-driven GD) — PROVED
GD on one datum with loss ½f² (target 0 at the init limit f̄ = 0), so every update is proportional to χ_t = f_t and
f ≡ 0 is a fixed point. Let κ_n(θ) be the finite-width NTK scalar (the first-order coefficient: f(θ − f·D(θ)) =
f(θ) − fκ_n(θ) + O(f²)). Assume, on events E_n with P(E_n) → 1:
- (S) √n f₀ ⇒ ζ with P(ζ = 0) = 0 (this already gives P(f₀ = 0) → 0, by the portmanteau theorem on {|x| ≤ δ});
- (K) |κ_n(θ₀) − κ*| ≤ a_n with a_n ln n → 0 in probability, and κ* > 2;
- (H) deterministic b, δ₀ > 0: whenever Σ_{s≤t}|f_s| ≤ δ₀, |f_{t+1} − (1 − κ_n(θ_t))f_t| ≤ b f_t² and
  |κ_n(θ_t) − κ_n(θ₀)| ≤ bΣ_{s<t}|f_s|.

Then for r := κ* − 1 and every ε ∈ (0, ε₁(r, b, δ₀)]: **τ_n(ε) = ½ ln n/ln r + O_P(1)**.
*Proof.* m_t := f_{t+1}/f_t satisfies ||m_t| − r| ≤ |m_t − (1 − κ*)| ≤ |κ_n(θ_t) − κ*| + b|f_t| ≤ a_n +
2bΣ_{s≤t}|f_s|. Lemma E (with 2b) gives τ ≤ 1 + ln(ε/|f₀|)/ln ρ = O_P(ln n), so τa_n → 0, and
τ = ln(ε√n/|√nf₀|)/ln r + O(1) + o_P(1). By (S), ln|√n f₀| = O_P(1). ∎

**Hypothesis status.** κ* > 2 is *necessary*: for κ* < 2, f_t → 0 geometrically and there is no onset (κ* = 2 is the
marginal case, excluded). *Some* small-ε restriction is necessary: ε₁ itself is a proof constant, but in the deep
linear net with ε = 0.3, 26 of 30 runs (n = 512) never reach ε, because sharpness self-stabilises (catapult). At
ε = 0.1 it is 5 of 30, at ε = 0.05 0 of 30. The referee's independent rerun gives 25 / 5 / 0. The rate
a_n ln n → 0 in (K) is *for convenience*: without it, the conclusion holds with r replaced by r_n := κ_n(θ₀) − 1. (S)
is *necessary* for d = ½: with an exactly vanishing seed nothing moves.

### Thm 2.2 (deep linear μP nets) — PROVED
f = n⁻¹vᵀW_L⋯W_1h₀, where h₀ = Uξ, U ∈ ℝ^{n×d} and v have N(0,1) entries and W_l has N(0, 1/n) entries, L ≥ 1. μP
GD on all layers: h₀ ← h₀ − η_U|ξ|²χg₀, W_l ← W_l − η_Wχg_lh_{l−1}ᵀ/n, v ← v − η_vχh_L, with
g_L = v, g_{l−1} = W_lᵀg_l, h_l = W_lh_{l−1}. If κ* := |ξ|²(η_U + Lη_W + η_v) > 2, then
τ_n(ε) = ½ ln n/ln(κ* − 1) + O_P(1) for ε ≤ ε₁.
*Proof.* Check (S), (K), (H).
- (S) v is independent of h_L, so √n f₀ = |h_L|_n Z exactly, with Z ~ N(0,1) independent of h_L, and
  |h_L|_n → |ξ| (below).
- (K) κ_n(θ) = η_U|ξ|²|g₀|_n² + η_WΣ_l|g_l|_n²|h_{l−1}|_n² + η_v|h_L|_n². Each factor's law is a product of
  independent χ²_n/n variables: h_l = W_lh_{l−1} with W_l independent of h_{l−1}, and g_{l−1} = W_lᵀg_l with W_l
  independent of g_l. So κ_n(θ₀) = κ* + O_P(n^{−½}).
- (H) f is multilinear in the L + 2 factors (h₀, W_1, …, W_L, v), with |n⁻¹aᵀM_L⋯M_1b| ≤ |a|_n|b|_nΠ‖M_l‖. On
  B_R := {|h₀|_n, |v|_n, ‖W_l‖ ≤ R}, the directions D (the bracketed updates per unit χ) have |·|_n or operator norm
  ≤ η̄R^{L+1}, with η̄ := max(η's)·max(1, |ξ|²). The exact expansion f(θ − χD) = f − χκ_n(θ) + Σ_{|S|≥2}(−χ)^{|S|}f(θ;
  S←D) gives remainder ≤ b₁χ² for |χ| ≤ 1, with b₁ = 2^{L+2}R^{L+2}max(1, η̄R^L)^{L+2}. κ_n is a polynomial in the
  factors, b₂-Lipschitz on B_R. Each step moves θ by ≤ (L+2)η̄R^{L+1}|f_t|. Take R = 16 max(1, |ξ|) and
  E_n = {θ₀ ∈ B_{R/2}}. P(E_n) → 1, because `opNorm_bad_le_subG` gives ‖W_l‖ ≤ 8 ≤ R/2, and the LLN gives
  |h₀|_n → |ξ| and |v|_n → 1. Then θ_t ∈ B_R and |χ| ≤ 1 while
  Σ_{s<t}|f_s| ≤ δ₀ := min(1, R/(2(L+2)η̄R^{L+1})).
No Master Theorem beyond init is used. ∎

### Thm 2.3 (two-layer nonlinear μP / mean-field nets) — PROVED
f = n⁻¹Σ_iv_iφ(a_i), with a_i = u_i·ξ, u_i ~ N(0, I_d), v_i iid, E v = 0, E v² = 1, E v⁴ < ∞, independent of u.
φ ∈ C² with ‖φ‖_∞, ‖φ′‖_∞, ‖φ″‖_∞ < ∞ (tanh; boundedness is *for convenience*), and E φ(a)² > 0. μP GD:
a_i ← a_i − c_uχv_iφ′(a_i), v_i ← v_i − c_vχφ(a_i), with c_u = η_u|ξ|². If κ* := c_uEφ′(a)² + c_vEφ(a)² > 2, then
τ_n(ε) = ½ ln n/ln(κ* − 1) + O_P(1) for every ε ∈ (0, ε₁].
*Proof.*
- (S) By the CLT, √n f₀ ⇒ N(0, Eφ(a)²).
- (K) κ_n = c_un⁻¹Σv_i²φ′(a_i)² + c_vn⁻¹Σφ(a_i)² = κ* + O_P(n^{−½}).
- (H) Taylor expansion of φ(a − δ_i), δ_i = c_uχv_iφ′(a_i), gives f′ = f − χκ_n + χ²Rem with
  |Rem| ≤ c_uc_v‖φ‖‖φ′‖²n⁻¹Σ|v_i| + ½‖φ″‖c_u²‖φ′‖²n⁻¹Σ(|v_i| + c_v‖φ‖)v_i². While S_t := Σ_{s<t}|f_s| ≤ δ₀ = min(1, 1/(c_v‖φ‖)):
  |v_{i,t} − v_{i,0}| ≤ 1 and |a_{i,t} − a_{i,0}| ≤ c_u‖φ′‖S_t(|v_{i,0}| + 1). So
  |κ_n(θ_t) − κ_n(θ₀)| ≤ C S_t n⁻¹Σ(1 + |v_{i,0}|)³ and |Rem| ≤ C n⁻¹Σ(1 + |v_{i,0}|)³. On
  E_n = {n⁻¹Σ(1+|v_{i,0}|)³ ≤ E(1+|v|)³ + 1}, b is deterministic. ∎
The empirical measure of (a, v) obeys the same deterministic mean-field map at every n. That is why no growing vector
space appears (T3 obstruction (3)).

**Numerics.** τ − ln(ε/|f₀|)/ln r should be O(1) and stable in n; the ceiling alone gives ≈ ½.

| model (ε) | n | runs (never escaped) | τ − ln(ε/\|f₀\|)/ln r: mean (sd) | τ − ½ ln n/ln r: mean (sd) |
|---|---|---|---|---|
| two-layer tanh, r = 1.6 (0.05) | 10⁴ / 10⁵ / 10⁶ | 2000 / 1000 / 300 (0) | +0.547 (0.349) / +0.554 (0.303) / +0.524 (0.298) | −3.53 (2.45) / −3.43 (2.36) / −3.38 (2.39) |
| deep linear L = 2, r = 1.5 (0.05), implicit rank-one updates (`onset_deep2.py`) | 1024 / 4096 / 8192 | 200 (1) / 60 (0) / 24 (0) | +0.738 (1.026) / +0.593 (0.701) / +0.606 (0.540) | — |

E sech⁴ = 0.464403 and E tanh² = 0.394294 (Z ~ N(0,1)). The deep-linear row is in the regime n^{−½} ≪ ε; the mean τ is
3.28 / 5.28 / 6.25. The referee's independent L = 1 run gives +0.65 / +0.72 / +0.30 at n = 1024 / 4096 / 16384.

**Remark 2.4 (what item 1 would give).** Here the limit is f̄ ≡ 0. An error bound |f_k − f̄_k| ≤ C^k n^{−½}·O_P(1)
gives only τ ≥ (½ ln n + ln ε − O_P(1))/ln C. It cannot give the matching upper bound, because it does not see the
instability; for C ≥ r its error exceeds the signal r^k n^{−½}. The onset is a finite-n statement near the fixed point,
which is what (H) supplies.

### 2.4 Deep nonlinear nets — OPEN, precise obstruction
(S) and (K) hold: √n f₀ = |x_L|_n Z exactly, and κ_n(θ₀) is a fixed init program, so `netsor_master_rate` gives
O_P(n^{−½}) when the init pivots are positive. Only (H) is missing. The second-order term is
n⁻¹Σ_i dx_iφ″(h_i)(δh_i)², with δh the forward tangent of a rank-one update. Bounding it by b|δh|_n² needs
|dx|_{L^∞} or L⁴_n control of δh along the path. Here δh_t contains W₀ applied to W₀-dependent perturbations of
ℓ²-size O(ε), whose L⁴_n norm is not controlled by ℓ² (the operator ℓ²_n → L⁴_n norm of W₀ is ≍ n^{1/4}). That is
(O2). A path delocalization bound sup_{t ≤ C ln n} ‖dx_{l,t}‖_∞ ≤ B√ln n would give (H) with b = O(√ln n). Lemma E
then gives onset to level ε_n ≍ 1/√ln n at τ = ½ ln n/ln r − ln ln n/(2 ln r) + O_P(1) (conditional). Batch
B ≥ 2 needs the matrix form of Lemma E (simple top NTK eigenvalue, spectral gap). That is routine but not written,
so not claimed.

---

## 3. Item 3 — AEC for multi-layer polynomial continuations

**Class 𝒞 (single-pass sign continuations).** Pre-read rows x_i ∈ ℝ^m (all pre-read vectors), with 𝓕 the σ-field of
the pre-read computation. The degenerate read is linear: y_i(u) = sign(u·b(x_i))·c(x_i), u ∈ ℝ^p, with b, c
continuous of polynomial growth. This is the blow-up ψ_n(x; u) = Q(Σ_k u_kM_k(x)) of T1b §1 for Q = sign and å = 0. This
covers the *reads* of B = 1 loss-factor degeneracies, H_sym scalar gates, Ex 2.4 and Lean A2/A3. Their natural
continuations (further training steps) reuse W after the read, so they are outside single-pass. What is covered: a
degenerate read at the last update followed by one forward pass (or any chain of distinct matrices) to the
statistic. The parameter u enters the continuation *only* through the read: it is never fed in as a scalar or
anywhere else. The continuation is a finite list
of:
- rowwise PL maps of polynomial degree D jointly in (rows, scalars): |φ(w) − φ(w′)| ≤ C(1 + |w|^D + |w′|^D)|w − w′|;
- Avg instructions (scalars);
- MatMul by W or Wᵀ.

*Single-pass:* each Gaussian matrix W is applied to at most one u-dependent vector after the read, in one
orientation.
Hypotheses:
- (P) The pre-read program satisfies (BB) with moments: μ_n ⇒ μ in probability and n⁻¹Σ|x_i|^q → ∫|x|^q dμ for every q.
  This is T1a's Tier 1, or (MB) for polynomial φ: the black box T1b already assumes.
- (ND) The pre-read Grams of each W's uses have nonsingular limits (*for convenience*: it bounds the conditional-mean
  coefficients).
- (NA_K) μ(u·b(x) = 0, c(x) ≠ 0) = 0 for all u ∈ K, together with (BB) at each fixed u ∈ K.

### Thm 3.1 — PROVED
In class 𝒞 under (P), (ND) and (NA_K), AEC holds on every compact K. Consequently sup_{u∈K}|Θ_n(u) − F(u)| → 0 in
probability (T1b Thm 2.3, step 2).

**Lemma 3.2 (rows near the switching set).** For q ≥ 1, ε > 0 there is ρ > 0 with
limsup_n P(sup_{u∈K} n⁻¹Σ_i1[|u·b_i| ≤ ρ|b_i|]|c_i|^q > ε) ≤ ε.
*Proof.* Split |c|^q ≤ (|c|^q ∧ M) + |c|^{2q}/M; the second average is O_P(1/M) by (P). Let s := |u·b(x)| − ρ|b(x)|
and h := clamp(1 − s/ρ², 0, 1). Then h is continuous and bounded in (x, u), and h ≥ 1[s ≤ 0]. Fix a compact B ⊂ ℝ^m
with μ_n(Bᶜ) small (tightness), and a finite δ-net of K on which h is uniformly continuous on B × K. Weak convergence
at the net points gives sup_{u∈K}|∫h(|c|^q∧M)dμ_n − ∫h(|c|^q∧M)dμ| → 0 in probability. Now
∫h(|c|^q∧M)dμ ≤ H_ρ(u) := ∫1[|u·b| ≤ ρ|b| + ρ²](|c|^q∧M)dμ. H_ρ is u.s.c. in u (closed condition, reverse Fatou) and
decreases as ρ ↓ 0 to ∫1[u·b = 0](|c|^q∧M)dμ, which is 0 by (NA_K). The sets {H_ρ < ε} are open, increase as ρ ↓ 0,
and cover K, so one ρ serves all of K (Dini). ∎

**Lemma 3.3 (pattern count).** u ↦ σ(u) := (sign(u·b_i))_{i≤n} takes at most (n+1)^{2p} values.
*Proof.* σ(u) is fixed by the flat V = ∩_{i: u·b_i=0}b_i^⊥ (an intersection of ≤ p of the hyperplanes, so at most
Σ_{j≤p}C(n,j) ≤ (n+1)^p flats) and by the region of {b_i^⊥ ∩ V} in V containing u (at most Σ_{j≤p}C(n,j) regions,
by the standard deletion–restriction bound r(n,q) ≤ r(n−1,q) + r(n−1,q−1)). ∎
Every u-dependent quantity of a 𝒞-continuation depends on u only through σ(u), by induction over instructions. This
uses that u enters only through the read.

**Lemma 3.4 (fresh Gaussian on a finite family).** Let W̃ have iid N(0,1/n) entries and be independent of a random
family 𝓔 ⊂ ℝⁿ with |𝓔| ≤ N. Then P(∃e ∈ 𝓔: |W̃e|_{L^q_n} > (m_q + 1)|e|_n) ≤ N·2^{−2⌊n^{1/q}/2⌋}, where
m_q := (E|Z|^q)^{1/q}.
*Proof.* Given 𝓔, W̃e = |e|_n g with g ~ N(0, I_n). The map G(g) := n^{−1/q}‖g‖_q is n^{−1/q}-Lipschitz, because
‖·‖_q ≤ ‖·‖₂ for q ≥ 2, and EG ≤ m_q. `integral_centered_pow_le_of_lipschitzWith` gives E|G − EG|^{2k} ≤
(kn^{−1/q})^{2k}. Markov at level 1 with k = ⌊n^{1/q}/2⌋ gives probability ≤ 2^{−2k}. Finish with a union bound. ∎

*Proof of Thm 3.1.* By induction over the continuation, prove for every u-dependent vector w and every q:
- (U_q) sup_{u∈ℝ^p}|w(u)|_{L^q_n} = O_P(1);
- (D_q) for every ε there is ρ with limsup P(sup_{u,u′∈K, |u−u′|≤ρ}|w(u) − w(u′)|_{L^q_n} > ε) ≤ ε.

- *Read.* (U_q) holds since |y(u)|_{L^q} ≤ |c|_{L^q}. For (D_q): if signs differ at i for |u − u′| ≤ ρ, then
  |u·b_i| ≤ ρ|b_i|. Hence |y(u) − y(u′)|^q_{L^q} ≤ 2^qn⁻¹Σ_i1[|u·b_i| ≤ ρ|b_i|]|c_i|^q, which Lemma 3.2 makes small.
- *Rowwise map.* (U_q) holds since |φ(w)| ≤ C(1 + |w|^{D+1}). For (D_q), Hölder gives
  |φ(w) − φ(w′)|_{L^q} ≤ C(1 + |w|^D_{L^{2qD}} + |w′|^D_{L^{2qD}})|w − w′|_{L^{2q}}. Avg scalars obey the same bounds
  with q = 1, 2.
- *MatMul* by W, applied to d(u). Condition on 𝓕* (all pre-read quantities and the fresh parts of the other
  matrices). Single-pass makes d(u) 𝓕*-measurable. By `resampleGen_law`, W =_d E_W + Π⊥_YW̃Π⊥_X with W̃ independent of
  𝓕*. E_Wd is a combination of finitely many pre-read vectors whose coefficients are n-normalised inner products with
  d times inverse limit-nonsingular Grams (ND). So |E_Wd|_{L^q} ≤ C_n|d|_n·max_j|pre-read_j|_{L^q}, with C_n = O_P(1)
  independent of u, and the same for differences (E_W is linear). The same bound handles Π_Y. Apply Lemma 3.4 to
  𝓔 := {Π⊥_Xd(u)} ∪ {Π⊥_X(d(u) − d(u′))}, which has |𝓔| ≤ 2(n+1)^{4p} (Lemma 3.3). Then (U_q), (D_q) pass through
  W̃ with factor m_q + 1, since |·|_n ≤ |·|_{L^q}.
- The output Avg gives AEC by the Avg bound. ∎

**Cor 3.5.** In class 𝒞, assume (P), (ND), NA_u for every u ∈ G (so (NA_K) on every compact K ⊂ G), and (BB) at each
fixed u ∈ G. Then T1b Thm 2.3 holds without its AEC hypothesis: under (C1) and (C2),
(Θ_n(ξ_n), ξ_n) ⇒ (F(ξ), ξ). The pointwise limits Θ_n(u) → F(u) come from (BB).
- This removes AEC. It does not remove T1b's black box.
- Polynomially growing PL maps (GLU, polynomial φ) are allowed *after* the read.
- For polynomial φ *before* the read, (P) is (MB), which is OPEN (P450.md §6, L11). R2-A reports that (MB) can be
  replaced by rank-stability-type (SR) conditions; that report is still under referee, so this is pending.
- (ND) is a genuine extra hypothesis: it fails when the pre-read uses of a matrix have a singular limit Gram (e.g. at
  stationary points, Prop 1.3(b)).

**Hypothesis status.**
- (NA_K) is *necessary*: take p = 1, b ≡ 1, c ≡ 1. Then Θ_n(u) = avg y(u) = sign(u), and AEC fails on every K ∋ 0.
- *The pattern restriction is necessary for the method.* A single unrestricted sign vector breaks (U_4): for
  d = sign(W_{1,·}), n⁻¹Σ(Wd)_i⁴ ≥ (W d)₁⁴/n ≈ (4/π²)n. Computed: 223.8, 830.3, 3258.1 at n = 500, 2000, 8000, against
  (4/π²)n = 202.6, 810.6, 3242.3. Over the 2n realised patterns of sign(u·x_i), u ∈ S¹, the computed
  sup_u|n⁻¹Σ(Wy(u))_i⁴ − 3| = 1.425, 0.406, 0.208 at the same n: uniform, as the theorem says.
- Single-pass and (ND) are *for convenience* (method).

### 3.4 Open part — obstruction
- **Matrix reuse after the read** (multi-step training continuations). The second use of W acts on vectors that
  depend on W̃d(u) for all ≤ (n+1)^{2p} patterns. Gaussian conditioning on that family is impossible: it spans ℝⁿ.
  What is needed is |W̃ᵀd′(u)|_{L^q_n} ≤ C|d′(u)|_n uniformly over patterns, with d′ W̃-dependent. That is (O2)
  again: L^q delocalization for reused matrices, equivalently a master theorem uniform over polynomially many
  programs with e^{−n^c} tails. For q = 2, i.e. Lipschitz maps, ‖W‖ suffices: that is T1b's proved case.
- **Continuous u-dependence** (Adam with B ≥ 2 history, Muon, magnitudes d±). The family is no longer finite. A net
  argument needs Lipschitz-in-u bounds, which blow up at rows near 𝒵_Q. The likely route is that the multiplicity of
  near-zero slabs is O(1) w.h.p. under anti-concentration, but this is not proved.

---

## 4. Item 4 — growing batch P = n^c

### Thm 4.1 (two-layer, population limit) — PROVED
Thm 1.1's setting (full-batch GD), with data ξ_b iid ~ ν, labels y(ξ), and (A1)–(A4) holding *uniformly over
supp ν* (*for convenience*; for the committee machine this means bounded data, |ξ| ≤ R a.s.), and z^∞ the population mean-field system (χ^∞_t(ξ) :=
ℓ′(Eg(z^∞_t, ξ), y(ξ)), drift E_ξF(z, ξ, χ^∞_t(ξ)), same initial particles). Then
(E n⁻¹Σ_i|z_{i,k} − z^∞_{i,k}|²)^½ ≤ C^k(n^{−½} + P^{−½})·K₀, with C from Thm 1.1 and K₀ = max(L_FL_ℓ max_t M_t, max_t N_t)/(C−1),
where N_t² := E|F(z^∞_t, ξ, χ^∞_t(ξ))|². This holds for every P, with no P/n term.
*Proof.* Conditional on the data, Thm 1.1 bounds finite-n against the n = ∞ system z̄ driven by the empirical data
(constants free of data and P). For z̄ against z^∞:
z̄′ − z^{∞′} = Δ + P⁻¹Σ_b[F(z̄,ξ_b,χ̄_b) − F(z^∞,ξ_b,χ^∞(ξ_b))] + [P⁻¹Σ_bF(z^∞,ξ_b,χ^∞(ξ_b)) − E_ξF(z^∞,ξ,χ^∞(ξ))].
Here z^∞_t is a data-free function of z₀, so the last bracket is a centred iid average over b, with conditional
second moment ≤ N_t²/P. Also |χ̄_b − χ^∞(ξ_b)| ≤ L_ℓL_gE_z|Δ|. So e′_{t+1} ≤ Ce′_t + N_tP^{−½}. ∎

**Cor 4.2 (coherence exponents) — PROVED.** Take S = Σ_{u≤P}a_u with (a_u)_i = A(z_{i,k}, ξ_u, χ_{k,u}), A bounded
and Lipschitz (e.g. per-example hidden-weight gradients, or their action on a test input). Let
c_i := E_ξA(z^∞_{i,k}, ξ, χ^∞_k(ξ)), M_k := ‖c‖_{L²(μ^∞_k)}, and s∞² := E A(z^∞_k, ξ, χ^∞_k)² > 0. Then
E|S/P − c|_n ≤ C^k(n^{−½} + P^{−½})K₁ (Thm 4.1 plus an iid average over u at the data-free z^∞), and
|c|_n → M_k, s̄ → s∞. Hence, for every c > 0:
- **γ = 1 iff M_k > 0**;
- if M_k = 0, then **γ ≤ max(½, 1 − 1/(2c)) in probability**. This proves T3's crossover upper bound for trained
  two-layer programs.

The lower bound γ ≥ ½ under an exact zero needs a trained CLT (OPEN, as in T3.3).

**Ex 4.3 (n-dimensional positions: the √(P/n) term is real) — PROVED (exact).** Let x_u ∈ ℝⁿ be iid N(0, I) (tokens as
initial vectors) and χ_u = ±1 fixed. One readout-gradient step W₁ = W₀ − (η/(nP))Σ_uχ_u v x_uᵀ gives
(W₁ − W₀)x_w = −ηv(χ_w|x_w|²_n/P + Q_w) with Q_w := P⁻¹Σ_{u≠w}χ_u⟨x_u,x_w⟩/n. Since E[⟨x_u,x_w⟩⟨x_{u′},x_w⟩] = 0 for
u ≠ u′, E Q_w = 0 and Var Q_w = (P−1)/(P²n). The fixed-P TP limit (Gram = I) keeps only χ_w/P. Its relative error is
√((P−1)/n), negligible iff c < 1. This is the c = 1 crossover; it comes from the n×n structure, which two-layer
nets lack.

**Deep nets — OPEN.** Conditioning on P = n^c vectors per matrix leaves a fresh part on an (n − P)-dimensional
complement. T3's O(P/n) is the squared (variance) form of the √(P/n) relative error of Ex 4.3. A
proof needs (O1) and (O2) uniformly in a growing number of vectors. Nothing proved here.

---

## Changes after referee
All referee items are accepted; there is no disagreement. Details:
- **M2.** Prop 1.3(a) now states the proved bound ln A_K ≥ 2K² ln 4 − O(K) for all parameters, via `qNewD`'s qSum term.
  The γ > 1 condition is dropped. 10^{13K²} is reported only as a computed value at one admissible parameter set
  (K ≤ 12), with the parameter range noted. The T3 comparison is now for Lipschitz φ; for polynomial φ the repo's
  degree recursion reproduces T3's log log n.
- **M1.** Cor 3.5 now lists (P), (ND), NA on G and (BB) at fixed u. It removes AEC, not T1b's black box. (P) is (MB)
  for polynomial φ before the read; R2-A's (SR) replacement is cited as pending referee. Verdict row 3 and summary
  line 7 now say "AEC-free", not "unconditional".
- **S1.** R = 16 max(1, |ξ|) in Thm 2.2.
- **S2.** "f₀ ≠ 0 a.s." is dropped from (S); P(f₀ = 0) → 0 follows from (S). Thm 2.3 now states ε ∈ (0, ε₁].
- **S3.** "ε ≤ ε₁ necessary" now reads "some small-ε restriction is necessary", with the referee's rerun.
- **S4.** The deep-linear row is replaced by a new in-regime run (`onset_deep2.py`, L = 2, n = 1024–8192, ε = 0.05).
  `onset_deep.py` (uninformative) is deleted.
- **S5.** Thm 1.1 is credited as classical propagation of chaos (attribution from memory, unchecked). Cor 1.2 and
  Thm 4.1 say full-batch GD. Thm 4.1 assumes uniform constants over supp ν (bounded data for the committee machine).
- **S6.** The (NA_K) necessity example is now Θ_n(u) = sign(u).
- **S7.** It is now stated that u enters only through the read.
- **S8.** Class 𝒞's scope is stated: the reads are covered, multi-step training continuations are not.
- **S9.** The trained-readout remark gives the localisation mechanism (C^k for summable χ̄, exp(O(k ln k)) when
  bounded; sketch, not claimed) and marks the k^{k/2} moment heuristic as unproved.
- **Also.** The "decay geometrically" and "C^k for deep linear" remarks in §1.3–1.4 are labelled heuristic.

## Summary (10 lines)
1. Item 1: OPEN for n×n-matrix programs; C^k n^{−½}, uniform in batch, for mean-field particle programs (Thm 1.1, classical).
2. Repo `netsor_master_rate`: ln A_K ≥ 2K² ln 4 − O(K) for all parameters (≈10^{13K²} computed at one set); needs reused pivots ≥ λ, false at stationary points.
3. Obstructions: pivot-based conditioning (O1) and L^q delocalization through Hadamard products and matrix reuse (O2).
4. Item 2: PROVED τ = ½ ln n/ln r + O_P(1) for deep linear and two-layer nonlinear nets (Thms 2.2, 2.3) via Lemma E.
5. The onset needs no C^k Master Theorem: init CLT, init NTK at rate o(1/ln n), and path regularity (H) suffice.
6. Deep nonlinear onset: OPEN; the only missing hypothesis is (H), blocked by (O2). B ≥ 2: routine, not written.
7. Item 3: AEC PROVED for single-pass sign continuations (Thm 3.1); T1b Thm 2.3 AEC-free there under (BB), (P)=(MB) for poly φ, (ND).
8. Item 3 open part: matrix reuse after the read and continuous-u germs (Adam/Muon); the same (O2) obstruction.
9. Item 4: PROVED for two-layer full-batch GD, bounded data, any c: error C^k(n^{−½}+P^{−½}); γ = 1 iff M_k > 0, else ≤ max(½, 1−1/(2c)).
10. Item 4 deep: OPEN; exact Ex 4.3 shows the √(P/n) crossover term is genuine for n-dimensional positions.
