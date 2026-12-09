# T1(b) — Limits in law when NA fails

> **Status note.** Some verdicts here are superseded by later P450 parts; `../P450.md` (§1 verdicts, §9 cross-check) is authoritative.

## Verdicts

| Item | Verdict |
|---|---|
| 1. Minimal extra data | **PROVED** (Def 1.1, Prop 1.2–1.4), *in scope*: degeneracies through finitely many scalar coefficients (T1a Thm 6.1 classes (i)/(ii)), each exactly at √n scale, with nonsingular joint covariance. Extra data beyond the deterministic limit program: the *regime law*. That is the law of the direction germ of every degenerate argument, which is the law of ξ pushed through the germs. For one scalar entering a positively 0-homogeneous (sign-type) map, only p₊ = lim P(blown-up scalar > 0) is needed; an odd continuous map of a vanishing scalar needs nothing. Germ, the √n-centring of ξ, and the *joint* (not marginal) law each matter (three examples). For fixed constants the centring is a property of the finite-n program (0 at init for Gaussian-linear reads; the trained-CLT mean at θ_k), not a free input. Vector-level failures (T1a classes iii/iv) need an infinite-rank fluctuation field; no finite regime variable exists there: outside this item. |
| 2. In-law theorem | **As phrased (stable joint √n-limit + no atom on the discontinuity set ⇒ F(ξ), for programs): OPEN.** Obstruction: (BB) is pointwise in the inserted parameter u and gives no uniformity in u. Prop 2.4(b) (an abstract, non-program family) shows that stability cannot replace that uniformity *as a proof device*; whether a program in T1(a)'s class can realise it is OPEN, so the statement is neither proved nor refuted. Stability is not *necessary* (Thms 2.1, 2.3). Replacements, PROVED: **Thm 2.1** (finite regimes; only the regime law; sharp: convergence in law ⇔ convergence of the regime law); **Thm 2.2** (Gaussian split, the exact conditional-Gaussian structure actually used; K nonsingular is necessary for it); **Thm 2.3** (continuum regimes: marginal joint ξ plus asymptotic equicontinuity AEC). AEC is PROVED only for continuations whose u-dependent averages enter outer kernels Lipschitz-ly (Lemma UP); OPEN in general. |
| 3. Fluctuations at init; must-fix 7 | **PROVED** for every step-1 read linear in a Gaussian init tensor (vector, or matrix used any number of times including Wᵀ) with a coefficient computed without that tensor (Prop 3.1; covers every H_sym / L1 degeneracy, Ex 2.4, the Lean ε = 0 example, A1's √n·dS). The exact split gives mixing-stable convergence. General non-linear init fluctuations: only the joint CLT of §3.1(f) (layered programs), which is enough with Thm 2.1. **Must-fix 7 closed** (Thm 3.4, including the small-ball bound for rows with ξ̃κ_i ≈ 0 in the executed-ε step). Only *marginal* ξ̃_n ⇒ ξ is used. Lemma UP (uniform portmanteau) needs an L¹-convergent continuous envelope. Lemma GC (VC halfspaces, iid columns) needs only E\|f(c)\| < ∞, and E f² < ∞ for an O_P(n^{-½}) rate. Monte Carlo agrees. |
| 4. Later steps | **PROVED:** (a) scalar-read Gaussian factor: in-law limits at **every** step (Thm 4.2; the joint law of the ξ^{(j)} may be degenerate); (b) symmetry gives p = ½ for inherited degeneracies (Prop 4.3); (c) under real-analyticity (RA), a degeneracy *whose condition is an analytic equation g(c) = 0 with g ≢ 0* occurs on a closed null set of constants (Prop 4.4). Not shown: that g ≡ 0 at a trained step is structural (that is T2's conjecture); there (N1) is needed unless Thm 2.1 + Prop 4.3 apply. Vector-level degeneracies (T1a classes iii/iv) are not of the form g(c) = 0. **OPEN:** the general trained-step case needs the trained-program CLT *including its √n-centring* (§3.1(f)), plus AEC or a split. RA for scale-invariant optimizers is T1(c). |
| 5(i) every layer | **PROVED** for the layer's own update (Thm 5.1) under (HN) (relu-type inputs: a sketch only, not in the PROVED claim). The iid N(0,Γ) columns are replaced by the TP limit law of the layer input. The descent identity holds for any input law. The input-change part converges in law (Thm 2.2), but whether the **total** is nonzero is **OPEN**. |
| 5(ii) Adam β₁ ∈ (0,1) | **PROVED** (Prop 5.2), with the standard bias correction 1 − β^{t+1} at step index t (torch; the literal §2.2 formula gives a₁ = b₁ = 1 and constant 1). A CLT-scale g₀ next to a training-scale g₁ is forgotten: Q₀ → (√(1+β₂)/(1+β₁))·sign(γ₁) off {γ₁ = 0}, with an explicit bound. Both at CLT scale: joint germ, via Thm 4.2, under the stated no-atom hypothesis. Mixed (γ₁ vanishing on a non-null row set): needs the trained CLT, OPEN. |
| 5(iii) Lion | **PROVED** (same two scalings): step 1 is sign descent; at step 2, sign(γ₁), or, if both are degenerate, sign(β₁(1−β₂)γ₀(ξ⁰) + (1−β₁)γ₁(ξ¹)) *under the hypothesis* that this combined germ vanishes on a non-null row set with probability 0 (the joint law of (ξ⁰, ξ¹) can be degenerate, e.g. ξ¹ a function of ξ⁰). Ex 6.2-type cancellation at a trained step: OPEN (trained CLT). |
| 5(iv) Muon, τ* = 0 | **PROVED** (Thm 5.3) for a degenerate *core* (loss factors or √n·dS → 0): the exact low-rank reduction and the step-1 attention score limit (continuous mapping, no LLN). Descent comes from Σσᵢp_K(σᵢ) > 0 for every σ > 0 and K. Later scalars: only under the hypotheses of Thm 2.1 (r = 1), Thm 2.2 or Thm 2.3; for r ≥ 2 and a non-Gaussian-linear Ξ_n this is the OPEN part of AEC. τ* = 0 from a *dead vector* (vector-level fluctuation field): OPEN. |

Numbers I computed (python, seeds fixed) are quoted where they are used. Everything rests on **(BB)**, the T1(a) black box: for a program in T1(a)'s kernel class whose scalar parameters (program moments and deterministic sequences) converge in probability to c̊, with NA at c̊, every PL test and moment converges in probability to its limit F(c̊). Thms 2.1, 2.2, 3.4, 4.2, 5.1 and 5.3 use (BB) only in this standard form. Only Thm 2.3 needs a uniform strengthening (AEC).

**Scope inherited from T1(a) (applies to every PROVED verdict below: Thms 2.1, 2.2, 2.3, 3.4, 4.2, 5.1, 5.3).** T1(a)'s Thm C proves (BB) in Tier 1 only: vector kernels of linear growth and moment kernels of quadratic growth (G1). Polynomial growth needs (MB), which is OPEN (T1a §3.3; gates / GLU, polynomial φ of degree ≥ 2). Each PROVED result here holds for programs in that scope, or wherever (BB) is otherwise available.

**Conventions.** Q is *positively* 0-homogeneous (Q(tg) = Q(g) for t > 0), bounded on the unit sphere, and continuous off a closed cone 𝒵_Q ∋ 0 (Adam Q₀ with 0/0 := 0, sign, Lion, Muon's normalised NS). A *read* is an instruction applying Q to L(x; a), where x are program rows and a ∈ ℝ^p are scalars with a_n → å in probability. It is *degenerate* if μ(L(Z; å) ∈ 𝒵_Q) > 0 is not a structural zero read identically, μ being the limit row law. ξ_n := √n(a_n − å).

---

## 1. Minimal extra data

**Def 1.1 (germs).** For a read L(x; a) at å:
- *Direction germ*: Λ(x; u) := lim_{t↓0} L(x; å+tu)/|L(x; å+tu)|, when the limit exists and is locally uniform in u.
- *Homogeneous germ of degree γ > 0*: L^♭(x; u) := lim_{t↓0} t^{-γ}L(x; å+tu), locally uniform in u (and in x on compacts off a null closed set). L^♭ is then continuous in u and γ-homogeneous.
- *Loss-factor germ*: χ = ℓ′(f) with ℓ′(f̊) = 0. If ℓ′ has one-sided derivatives d₊ = lim_{h↓0} ℓ′(f̊+h)/h and d₋ = lim_{h↓0} −ℓ′(f̊−h)/h, the germ is g(ζ) = d₊ζ for ζ ≥ 0 and g(ζ) = d₋ζ for ζ < 0.
- *Sign germ* (s₊, s₋) := the constant sign of ℓ′ on (f̊, f̊+δ) and on (f̊−δ, f̊), when constant.

**Prop 1.2 (rescaling is free).** Suppose a_n = å + n^{-½}ξ_n, ξ_n → u, and L has a homogeneous germ with L^♭(x; u) ∉ 𝒵_Q. Then Q(L(x; a_n)) = Q(n^{γ/2}L(x; å + n^{-½}ξ_n)) → Q(L^♭(x; u)).
*Proof.* The equality is positive 0-homogeneity with factor n^{γ/2} > 0. Local uniformity gives n^{γ/2}L(x; å+n^{-½}ξ_n) = L^♭(x; ξ_n) + o(1) → L^♭(x; u). Q is continuous off 𝒵_Q. ∎

This is a kernel in T1(a)'s class: ψ_n(x; u) := Q(n^{γ/2}L(x; å+n^{-½}u)) → ψ^♭(x; u) := Q(L^♭(x; u)) locally uniformly off D^♭ := {L^♭ ∈ 𝒵_Q}, a closed set.

*Loss factor.* For ζ_n = √n(f_n − f̊) → ζ ≠ 0: √n ℓ′(f_n) = ζ_n·ℓ′(f̊ + ζ_n/√n)/(ζ_n/√n) → g(ζ). So Q(ℓ′(f_n)M(x)) → Q(g(ζ)M(x)) when g(ζ) ≠ 0. For B = 1 only sign g(ζ) matters, i.e. only the sign germ. For B ≥ 2 (direction of (χ_u)_u) the magnitudes d± matter. If the orders differ across u, only the lowest-order factors survive in the limit direction.

*ε-regimes (H_ε made precise for degenerate reads).* For the executed Q_{ε_n}, positive homogeneity gives Q_{ε_n}(n^{-½}uM) = Q_{√n ε_n}(uM). There are three cases:
- √n ε_n → 0 (H_ε at CLT scale): germ Q₀(uM), and NA is needed in the blow-up.
- √n ε_n → ε̃ ∈ (0, ∞): continuous kernel Q_ε̃(uM). The limit is in law and random, and no NA is needed.
- √n ε_n → ∞: damped, contribution 0. This is the "limit 0 at every fixed relative ε > 0" of the Lean example.

**Prop 1.3 (the |·| example explained).** In the Lean setting (A2/A3: T = 1, frozen U and v, act = id, any K), the executed output is f₁ = f₀ − λs_K·sign(ℓ′(f₀))·√(VH) exactly (`muon_eps0_one_step`), with V, H → 1. Here f₀ = (1/n)⟨v, h₂⟩, ζ_n = √n f₀ ⇒ N(0, E[(Z^{h₂})²]) (only its sign enters), and P(f₀ = 0) = 0 at every n (`netLawD_out0_null`). The sign germs are id: (+,−); |·|: (+,+); −|·|: (−,−). By Thm 2.1, f₁ converges in law to −λs_K·S, where S = sign g(ζ) is respectively ±1 with probability ½ each, +1, and −1. This matches A2/A3: no limit in probability, −λs_K, +λs_K.

**Prop 1.4 (each piece of data is needed; same deterministic limit program throughout).**
(a) *Germ.* The three loss derivatives above give one limit program (A3 (1)) and three different limits.
(b) *Law of ξ.* Take the Lean example with ℓ′ = id and target y_n = n^{-½}y₀. The limit program is the target-0 program. χ = n^{-½}(ζ_n − y₀), so p₊ = P(N(0,1) > y₀) = Φ̄(y₀), and f₁ ⇒ −λs_K w.p. Φ̄(y₀) and +λs_K otherwise. So the √n-*centring* of the fluctuation is part of the data, and the TP limit does not contain it. Scope: this shows it only among programs whose constants depend on n. For *fixed* constants the centring is determined by the finite-n program (0 at init for Gaussian-linear reads, Prop 3.1; the mean of the trained CLT at θ_k, §4.1): it is not a free input, but it is not computable from the TP limit either.
(c) *Joint, not marginal.* B = 2, rows (x₁, x₂)_i iid N(0, C) with C = [[1, ρ], [ρ, 1]], readout R iid N(0, 1), ℓ′ = id, target 0. A vector w (init 0, entering f_u through (1/n)Σ_i w_i x_{u,i}) is trained by sign descent: Δw_i = −η sign(Σ_u ζ_u x_{u,i}), with ζ_u = n^{-½}⟨R, x_u⟩ ⇒ ζ ~ N(0, C). Each ζ_u is N(0, 1) for every ρ. Thm 2.2 gives
T_n := (1/n)Σ_i Δw_i x_{1,i} ⇒ T = −η√(2/π)(Cζ)₁/√(ζᵀCζ).
Computed with η = 1 (400k draws of ζ): E T² = 0.3181 (ρ = 0; exact 1/π = 0.3183), 0.3980 (ρ = 0.5), 0.5761 (ρ = 0.9), 0.6366 (ρ = 1; exact 2/π). P(|T| < 0.5) = 0.432, 0.242, 0.029, 0.000. Same marginals, different limits.
Finite-width check at ρ = 0.9 (1500 reps, `t1b/check2.py`, seed 1): mean|T_n − F(ζ_n)| = 0.0161, 0.0082, 0.0040 and mean(T_n − F(ζ_n)) = 7e-5, −3e-4, −6e-5 at n = 1000, 4000, 16000 (no bias; rate n^{-½}). The two-sample Kolmogorov–Smirnov p-values of T_n against the limit law F(ζ) are 0.000, 0.000, 0.234. The early rejections come from the edge of the law: |F| ≤ √(2/π), and 17% of the limit mass lies within 0.01 of that edge (a density spike). The O(n^{-½}) noise of T_n smooths the spike and spills past the edge: the fraction of |T_n| > √(2/π) is 0.163, 0.076, 0.033. (The previous version compared F(ζ_n) with F(ζ), which tests nothing: ζ_n is exactly N(0, XᵀX/n) given X.)

**Statement (what suffices).** Under Thm 2.1, 2.2 or 2.3, the in-law limit is determined by (i) the deterministic limit program with every degenerate read replaced by its germ kernel ψ^♭(·; u) (so a family F(u) of deterministic TP limits), and (ii) the law of the regime variable u, i.e. the joint law of all degenerate fluctuations ξ, or only its image under u ↦ (directions of L^♭(·; u)). By (a)–(c), neither (i) nor (ii) can be dropped or replaced by marginals. *Scope:* degeneracies through finitely many scalar coefficients (T1a Thm 6.1 classes (i)/(ii)), each degenerate scalar exactly at √n scale with nonsingular joint covariance (Thm 2.2 (S2)). Vector-level failures (T1a Ex 6.4/6.5, classes iii/iv) need an infinite-rank Gaussian-process fluctuation; no finite regime variable exists there.

---

## 2. In-law theorems

Write Θ_n(u) for the program run on the same data with every degenerate read replaced by ψ_n(·; u). The executed program is exactly Θ_n(ξ_n). Let G := {u : the blown-up program at u satisfies (BB)'s hypotheses, NA included}. For u ∈ G, (BB) gives Θ_n(u) → F(u).

### Thm 2.1 (finite regimes) — PROVED

**Hypotheses.**
- (R1) *Finitely many regimes.* Each degenerate read depends on its scalars only through a finite regime variable E_n ∈ ℰ (|ℰ| < ∞) that is constant on events, with Q(L(x; a_n)) = Q(L^e(x)) for all rows on {E_n = e}. Example: L = a·M(x) or ℓ′(a)M(x) with a scalar, E_n = sign of the scalar. Reads at later steps are allowed, defined inductively on earlier regimes.
- (R2) Each regime program Θ^e_n (every read replaced by Q(L^e)) satisfies (BB), with limit F(e).

**Conclusion.** Θ_n − F(E_n) → 0 in probability. Hence Θ_n converges in law iff F(E_n) does. When the F(e) are distinct, this holds iff P(E_n = e) → p_e for every e, and then the limit is Σ_e p_e δ_{F(e)}.

*Proof.* On {E_n = e}, positive homogeneity makes the executed program coincide pathwise with Θ^e_n (|a|·eM = aM). For a read at step k, the event is intersected with the earlier regime events, on which the earlier reads are already replaced. So
P(|Θ_n − F(E_n)| > ε) ≤ Σ_e P(|Θ^e_n − F(e)| > ε) → 0, a finite sum. ∎

**Hypothesis status.**
- (R1) is *necessary* for this proof: with a continuum of regimes the sum over e is infinite (Prop 2.4(b) shows what can go wrong).
- (R2) is *necessary*. If a regime program has a further degenerate read, Θ^e_n itself has no limit in probability (the Lean example inside a regime).
- A regime "a_n = 0" is allowed: add e = 0 with Q(0). Requiring P(a_n = 0) → 0 is *for convenience*.
- Instances: Lean A2/A3, Ex 2.4 (p = ½), and every B = 1 loss-factor degeneracy with one vanishing coefficient per read.
- *Not an instance: the Lean two-step counterexample.* Its step-1 Adam read has two vanishing coefficients at different rates (χ₀ ~ n^{−1} with eventually deterministic sign, χ₁ ~ n^{−½}·Gaussian; T1a §6 and Prop 6.2), so (R1) fails: there are no exact finite regimes. What covers it: T1a Prop 6.2's renormalisation, Q₀(χ₀M₀, χ₁M₁) = Q₀((χ₀/|χ₁|)M₀, eM₁) on {sign χ₁ = e}, with c_n := χ₀/|χ₁| → 0 in probability. Step 0 alone is harmless (deterministic sign of χ₀, Prop 6.2). Then the same finite-sum proof over e = ±1 (p = ½, from the Lean proof) works *if* (BB) admits the ratio parameter c_n. That ratio is a Scalar map discontinuous at χ₁ = 0, so this is a hypothesis, not proved here.
- *Lean*: `muOut1_limit` is exactly this decomposition in the constant-regime case. The general statement is a finite case split over `CvP.congr_ae`: easy.

### Thm 2.2 (Gaussian split) — PROVED

**Hypotheses.**
- (S1) There is a Gaussian init tensor R (iid N(0, σ²) entries; a vector, or a matrix used once) and program vectors/matrices Y = (y₁..y_p), computed **without reading R**, such that the degenerate scalars are exactly a_n = (1/n)YᵀR (after vectorising for matrices). Hence å = 0 and ξ_n = n^{-½}YᵀR.
- (S2) YᵀY/n → K nonsingular (K exists by (BB)). Dropping *exactly* dependent y's (identical sums, read identically) is for convenience. Asymptotic singularity (YᵀY/n nonsingular, K singular) is outside the theorem: the scalar c_n is a Scalar instruction discontinuous at a singular limit, which (BB) does not cover. Nonsingularity is *necessary* for this proof (example below).
- (S3) For γ-a.e. z ∈ ℝ^p, u(z) := σK^{½}z ∈ G. NA must hold at a.e. z for **all** later reads.

**Conclusion.** (Θ_n, ξ_n) ⇒ (F(ξ), ξ) with ξ = σK^{½}N, N ~ N(0, I_p). R may be read anywhere else in the program (entrywise, trained, etc.).

*Proof.* Let D be all init randomness except R, and let R″ ~ R and N ~ N(0, I_p) be independent of D and of each other. Set
R̂ := R″ − Y(YᵀY)^{-1}YᵀR″ + σY(YᵀY)^{-½}N.
Given D, R̂ is Gaussian with covariance σ²(I − Π_Y) + σ²Π_Y = σ²I, so (D, R̂) =_d (D, R), and the executed program has the law of the program run on (D, R̂). Now:
- R̂ = R″ + Σ_k c_{n,k}y_k with c_n = −(YᵀY/n)^{-1}(YᵀR″/n) + σn^{-½}(YᵀY/n)^{-½}N. These are scalars (program moments of the data (D, R″) and the constant N) and c_n → 0 in probability.
- (1/n)YᵀR̂ = n^{-½}σ(YᵀY/n)^{½}N exactly, so ξ_n = σ(YᵀY/n)^{½}N.
So given N = z, the executed program is a program on standard init data (D, R″) with scalar parameters c_n → 0 and u_n = σ(YᵀY/n)^{½}z → u(z), and its degenerate reads are the kernels ψ_n(·; u_n). By (S3) and (BB), Θ_n → F(u(z)) in probability under the law of (D, R″), for a.e. z. For bounded continuous h, Fubini and dominated convergence give
E h(Θ_n, ξ_n) = ∫ E[h(Θ_n, ξ_n) | N = z] γ(dz) → ∫ h(F(u(z)), u(z)) γ(dz). ∎

**Hypothesis status.**
- (S1): the exactness and the R-freeness of Y are what allow the change of variables. Without them, Thm 2.3 applies instead.
- (S2)–(S3), example: y₂ = y₁ + n^{-1/4}w with w R-free and live, and the program reads sign(a_n − a′_n)·M(x). Then a_n − a′_n = −n^{-1/4}(1/n)⟨R, w⟩ ≠ 0 a.s., so the executed read is ±M with probability ½ each. But K is singular, ξ₁ − ξ₂ = 0 a.s., and the blown-up read at u(z) is sign(0) = 0 (u(z) is outside G): the conclusion fails. (An *exact* duplicate y₂ = y₁ is not a counterexample: a_n − a′_n = 0 is a structural zero read identically, and after deduplication the conclusion holds.) So nonsingular K is necessary for the theorem as proved; whether singular K together with (S3) suffices is not settled here.
- (S3) is what makes F(u(z)) defined by (BB). It is the precise form of "no atom of ξ on the discontinuity set". It also forbids a *new* degeneracy at a later step for a non-null set of z; those cases are §4.

**Remark (this is the right "stability").** Given D, the law of ξ_n is N(0, σ²YᵀY/n) → N(0, σ²K) in probability. So ξ_n → ξ *mixing-stably with respect to σ(D)*, the σ-field of everything except the Gaussian factor carrying the fluctuation. Embedding the init as an infinite array (W_n = W_∞[:n,:n]/√n, R_n = R_∞[:n]), ξ_n is even mixing-stable with respect to the whole σ-field of the array: stable convergence tests against *fixed* bounded measurable Y, and any fixed event depends asymptotically on a negligible part of R, so Rényi's theorem applies although each ξ_n is measurable. But stability with respect to a fixed σ-field says nothing about the *n-dependent* later scalars Θ_n, which is what the theorem is about. What is used is more specific: the conditional law is an exact Gaussian with a D-measurable scale, which turns the dependent random parameter into an independent one at the price of a scalar parameter c_n → 0 that (BB) absorbs. Skorokhod on (ξ_n, data) is not available either (the data dimension grows; there is no Polish limit to represent on). The split is the substitute.

### Thm 2.3 (continuum regimes, general dependence) — PROVED under AEC

**Hypotheses.**
- (C1) ξ_n ⇒ ξ (joint over **all** degenerate scalars; marginal convergence of ξ_n in that sense, no stability).
- (C2) G is open and P(ξ ∈ G) = 1 (openness is *for convenience*).
- (AEC) For every compact K ⊂ G and ε > 0 there is ρ > 0 with limsup_n P*(sup_{u,u′∈K, |u−u′|≤ρ} |Θ_n(u) − Θ_n(u′)| > ε) ≤ ε.

**Conclusion.** F is continuous on G, sup_{u∈K}|Θ_n(u) − F(u)| → 0 in outer probability for each compact K ⊂ G, and (Θ_n(ξ_n), ξ_n) ⇒ (F(ξ), ξ).

*Proof.*
1. Continuity of F. For u, u′ ∈ K with |u − u′| ≤ ρ, (AEC) and the pointwise limits Θ_n(u) → F(u), Θ_n(u′) → F(u′) give |F(u) − F(u′)| ≤ ε.
2. Uniform convergence. With a finite ρ-net {u_k} of K,
sup_K|Θ_n − F| ≤ max_k|Θ_n(u_k) − F(u_k)| + sup_{|u−u′|≤ρ}|Θ_n(u) − Θ_n(u′)| + sup_{|u−u′|≤ρ}|F(u) − F(u′)|.
3. Limit. Given ε, take a compact K ⊂ G with P(ξ ∈ K) > 1 − ε and δ < dist(K, Gᶜ). Then liminf P(ξ_n ∈ int K^δ) ≥ 1 − ε, and on that event |Θ_n(ξ_n) − F(ξ_n)| ≤ sup_{K^δ}|Θ_n − F| → 0. Extend F measurably off G. Its discontinuities lie in Gᶜ, a ξ-null set, so the continuous mapping theorem gives (F(ξ_n), ξ_n) ⇒ (F(ξ), ξ). ∎

**AEC, proved part.** AEC (in fact uniform convergence) holds by Lemma UP (§3) for the following class: each u-dependent quantity is an average, over rows computed before the read (or pairs of them, μ_n⊗μ_n → μ⊗μ), of a kernel of (pre-read rows, u) jointly continuous off a closed set with null u-sections, with an envelope whose empirical average converges; and such inner averages enter any outer kernel *Lipschitz-ly* (e.g. linearly, as κ·H_n in Thm 3.4). This covers ΔW·x on pre-update vectors, ⟨Δq, k⟩, step-1 score changes. It does **not** cover an outer kernel discontinuous in an inner average (e.g. sign(H_n(Bκ_i)_t)): there sup|H_n − H| → 0 does not control the rows near the discontinuity, which is the open part (i) below.

**AEC, open part.** For multi-layer continuations (u-dependent rows fed back through W), the natural induction controls rms(x(u) − x(u′)) through ‖W‖_op = O(1). It needs (i) the fraction of rows within r of the discontinuity set to be small uniformly over a net, which follows from Lemma UP plus Dini on the u.s.c. map c ↦ μ_c(D^{3r}_c); and (ii) uniform-in-u control of higher empirical moments over small row sets. Step (ii) closes when every map after the read is globally Lipschitz or a bounded Q times Lipschitz (second moments suffice). It fails for polynomially growing PL maps: rms-closeness does not control (1/n)Σ_{i∈S}|d_i|^{2p}. I only sketch this, so AEC for general continuations is **OPEN**. That is why Thm 2.2 matters: it needs no AEC.

### Prop 2.4 (stability: not necessary; not sufficient as a proof device; in-class sufficiency OPEN)

(a) *Not necessary.* Thms 2.1 and 2.3 use only joint convergence in law of the degenerate scalars (2.1 only the regime law).
(b) *Not sufficient as a proof device (abstract family, not a program).* Let x_i be iid N(0, 1) rows, ξ_n = n^{-½}Σx_i (mixing-stable with respect to every finite set of rows), and Θ_n(u) := 1[|u − ξ_n| < 1/n]. For every random u_n → u in probability, P(Θ_n(u_n) = 1) ≤ P(|ξ_n − u| < δ) + P(|u_n − u| > δ − 1/n) → P(|ξ − u| ≤ δ), which is small, so F ≡ 0 and pointwise (BB)-type convergence holds. Yet Θ_n(ξ_n) = 1. So the proof scheme "pointwise (BB)-type convergence in u plus a stable ξ_n ⇒ F(ξ)" is invalid: some uniformity in u (AEC) or an exact split is needed. This does **not** refute the target statement for programs: Θ_n here is not a program. In-class the pattern is excluded for the Lemma-UP class of §2.3. Whether a program in T1(a)'s class can realise it (in a multi-layer continuation) is OPEN, and so is item 2 as phrased.
(c) *What is needed.*
- The **joint** law of all degenerate fluctuations (Prop 1.4(c)).
- AEC, or an exact split.
- "Jointly with the empirical row measures" is automatic (they converge to constants; Slutsky) and carries no information.
- Genuinely stable (conditional) information is needed for a *second-generation* degeneracy: a degenerate scalar b_n = B_n(ξ_n) whose limit vanishes for a non-null set of ξ. Its fluctuation √n(B_n(u) − b̊(u)) must be known as a process in u jointly with ξ_n. Thm 4.2 does this under the split structure.

---

## 3. Fluctuations at init; must-fix 7

### Prop 3.1 (init CLT, Gaussian-linear degeneracies) — PROVED

**Statement.** Under H_sym, every step-1 read at θ₀ of the form (1/n)⟨dz, a⟩ (backward·forward width sum) is exactly (1/n)⟨R, y⟩ with y R-free. So (S1) holds, ξ_n = n^{-½}YᵀR → σK^{½}N mixing-stably with respect to σ(D), and Thm 2.2 applies.

*Proof.* The backward pass is linear in R: dz = J R with J a product of D-measurable diagonal factors and Wᵀ's. The forward pass does not read R. So (1/n)⟨dz, a⟩ = (1/n)⟨R, Jᵀa⟩, and y = Jᵀa is a forward-mode chain (W's applied to program vectors, entrywise products): a program vector computed without R. A loss factor ℓ′(f₀) with f₀ = (1/n)⟨R, x_L⟩ has the same form (y = x_L). ∎

**Same argument for a Gaussian matrix.** Take W used any number of times (W and Wᵀ, forward and backward), with E = a bᵀ for a, b computed without W. In the rewritten program W″ is a fresh Gaussian matrix, and every use of W becomes a use of W″ plus the rank-one correction. Then ⟨W, E⟩ splits off as one Gaussian scalar. The correction is a rank-one matrix with scalar coefficients O(n^{-½}), which is program-expressible. This covers width means (1/n)⟨1, Wx⟩ of first-use preactivations at init.

**Instances.** L1 (all H_sym backward·forward sums), Ex 2.4 (χ·(1/n)Σdh_i), the Lean A2/A3 example (f₀ = (1/n)⟨v, h₂⟩), and A1's √n·dS (dS_{ts} = P_{ts}(⟨dO_t, V_s⟩ − Σ_r P_{tr}⟨dO_t, V_r⟩) with dO linear in R).

**Not covered.** Degeneracies non-linear in every Gaussian, e.g. Ex 3.7's (1/n)Σ(h_i² − 1) at the tuned variance: √n·mean = conditional CLT N(√n(σ²‖x‖²/n − 1), 2), whose mean is itself a Gram fluctuation of x. There only the joint init CLT of §3.1(f) (layered programs, Gram and test statistics) is available. That suffices with Thm 2.1, or with Thm 2.3 when AEC holds. A general init CLT under reuse and transposes is §3.1(f)'s open scope: **OPEN** here.

### Lemma UP (uniform portmanteau) — PROVED

**Statement.** Assume:
- Λ is compact metric, f: Λ×ℝ^m → ℝ is Borel, |f| ≤ e with e continuous;
- f is continuous at every point off a closed D ⊂ Λ×ℝ^m, and μ(D_λ) = 0 for all λ;
- μ_n → μ weakly and ∫e dμ_n → ∫e dμ < ∞.

Then λ ↦ ∫f_λ dμ is continuous and sup_λ|∫f_λ dμ_n − ∫f_λ dμ| → 0. If μ_n converges in probability (a program's empirical row measure, with e a PL test), the sup converges in probability.

*Proof.*
1. Envelopes. Let f*, f_* be the u.s.c. and l.s.c. envelopes. They are bounded by ±e and equal f on Dᶜ, which is open. For λ₀ and r > 0 set u_r(x) = max_{λ∈B̄(λ₀,r)} f*(λ, x) (u.s.c.: a sup over a compact set of a jointly u.s.c. function) and l_r(x) = min_{λ∈B̄} f_*(λ, x) (l.s.c.). Then l_r ≤ f_λ ≤ u_r on B̄(λ₀, r).
2. Shrinking. For x ∉ D_{λ₀}, f is continuous near (λ₀, x), so u_r − l_r → 0 as r → 0. Dominated convergence (bound 2e, μ(D_{λ₀}) = 0) gives ∫(u_r − l_r)dμ → 0.
3. Semicontinuous portmanteau. e − u_r is l.s.c. and ≥ 0, so liminf∫(e − u_r)dμ_n ≥ ∫(e − u_r)dμ. With ∫e dμ_n → ∫e dμ this gives limsup∫u_r dμ_n ≤ ∫u_r dμ, and symmetrically for l_r.
4. Local bound. sup_{λ∈B̄}(∫f_λ dμ_n − ∫f_λ dμ) ≤ ∫u_r dμ_n − ∫l_r dμ, whose limsup is ≤ ∫(u_r − l_r)dμ. The lower bound is symmetric.
5. A finite cover of Λ gives the uniform bound, and step 4 gives continuity. For random μ_n, apply this along a.s.-convergent subsequences. ∎

### Lemma GC (iid columns, measurable f) — PROVED

**Statement.** Let c_j be iid ~ ν on ℝ^P and E|f(c)| < ∞ (f Borel; no continuity needed). Then
sup_{v∈S^{P−1}} |(1/n)Σ_j f(c_j) sign⟨v, c_j⟩ − E f(c) sign⟨v, c⟩| → 0 a.s.
If E f² < ∞ the rate is O_P(n^{-½}).

*Proof.* Write sign = 1[⟨v,·⟩ > 0] − 1[⟨v,·⟩ < 0]. Approximate f in L¹(ν) by a simple function s = Σ_k α_k 1_{A_k} with E|f − s| < ε. For a fixed Borel A, the class {A ∩ H : H an open halfspace through 0} has VC dimension ≤ P (its traces are traces of halfspaces on A ∩ S), and it is permissible, so the Vapnik–Chervonenkis theorem gives uniform a.s. convergence for each A_k. The remainder is ≤ P_n|f − s| + P|f − s| → 2E|f − s| < 2ε by the SLLN. The rate follows from the uniform-entropy bound for the VC-type class {f·g_v} with envelope |f| (van der Vaart–Wellner 2.14.1). ∎

**Moments needed.** For a polynomial envelope of degree p: GC needs E|c|^p < ∞; the √n rate needs E|c|^{2p} < ∞; Lemma UP needs ∫|x|^p dμ_n → ∫|x|^p dμ. Gaussian columns satisfy all of these. **The dependence of v on all columns is absorbed by the sup.** This is exactly the plug-in A1 needed.

### Thm 3.4 (A1 with no decoupling; must-fix 7 closed) — PROVED

**Hypotheses.** A1's setting (columns x_j iid N(0, Γ); key and query rows κ_i, q_i, given x, iid N(0, Γ_K^{(n)}), N(0, Γ_Q^{(n)}) with the covariances converging; H_ind, H_unif, H_ε; first step of sign / Adam / Lion), and:
- ξ̃_n := √n dS ⇒ ξ in law (marginal), with P(Γ^{½}ξΓ_K^{½} = 0) = P(Γ^{½}ξᵀΓ_Q^{½} = 0) = 0. Under H_sym, the convergence holds by Prop 3.1.
- Γ, Γ_K, Γ_Q nonsingular (*for convenience*; otherwise work in their ranges with the stated non-vanishing).

**Conclusion.** ΔS ⇒ Φ(ξ) = Φ^Q(ξ) + Φ^K(ξ), jointly with ξ̃_n. The Q–K cross term → 0.

*Proof.*
1. Inner average. Let μ^x_n = (1/n)Σ_j δ_{x_j} → N(0, Γ) a.s. with first moments. Lemma UP on Λ = S^{P−1}, with f(v, x) = sign⟨v,x⟩x (D = {⟨v,x⟩ = 0}, null sections, envelope |x|), gives sup_v|H_n(v) − H(v)| → 0, where H_n(v) = (1/n)Σ_j sign⟨v, x_j⟩x_j, H(v) = √(2/π)Γv/‖v‖_Γ, both 0-homogeneous and both 0 at v = 0.
2. Executed ε. Entry (i, j) of the gradient is c_n⟨a_i, x_j⟩ with a_i = ξ̃_nκ_i, so its relative ε is ε_n/(c_n|a_i||⟨v_i, x_j⟩|), v_i = a_i/|a_i|, and |Q_ε(g) − sign g| ≤ min(1, ε/|g|).
   - Rows with |a_i| ≥ τ: put δ_n = ε_n/(c_nτ) → 0 (H_ε). Lemma UP on (v, δ) ∈ S×[0, 1] with f = min(1, δ/|⟨v,x⟩|)|x| gives sup_v (1/n)Σ_j min(1, δ_n/|⟨v,x_j⟩|)|x_j| → 0 (its limit is continuous in δ and 0 at δ = 0, uniformly in v by compactness).
   - Rows with |a_i| < τ (small-ball bound). Both the executed and the sign version of row i contribute at most |κ_i|·(1/n)Σ_j|x_j|, so it suffices that (1/n)Σ_i|κ_i|1[|ξ̃_nκ_i| < τ] is small. Write ξ̃_n = ‖ξ̃_n‖B_n with B_n on the unit sphere S′. Since P(ξ = 0) = 0, for any ε there is m > 0 with liminf P(‖ξ̃_n‖ ≥ m) ≥ 1 − ε; on that event the sum is ≤ sup_{B∈S′}(1/n)Σ_i|κ_i|1[|Bκ_i| ≤ τ/m]. The map (B, κ) ↦ |κ|1[|Bκ| ≤ τ′] is jointly u.s.c. with envelope |κ|, so the upper half of Lemma UP (u_r ↓ f_{B₀} by u.s.c., monotone convergence, finite cover) gives limsup_n sup_B (1/n)Σ_i(…) ≤ sup_B E[|κ|1[|Bκ| ≤ τ′]]. Every B ∈ S′ has a row b with |b| ≥ P^{-½}, so |Bκ| ≥ |⟨b, κ⟩| and P(|Bκ| ≤ τ′) ≤ τ′√(2P/(πλ_min(Γ_K))); by Cauchy–Schwarz sup_B E[|κ|1[|Bκ| ≤ τ′]] ≤ (E|κ|²)^{½}(τ′√(2P/(πλ_min(Γ_K))))^{½} → 0 as τ → 0.
   So the executed Q_{ε_n} may be replaced by sign at cost o_P(1).
3. Query part. ΔS^Q_{ts′} = −η(1/n)Σ_i κ_{s′i}H_n(ξ̃_nκ_i)_t. Replacing H_n by H costs ≤ η sup|H_n − H|·(1/n)Σ|κ_i| → 0, whatever ξ̃_n depends on.
4. Outer average. Lemma UP on the unit sphere of P×P matrices, with f(B, κ) = κ_{s′}H(Bκ)_t (D = {Bκ = 0}, sections ker B, null for B ≠ 0), gives (1/n)Σ_i κ_{s′i}H(Bκ_i)_t → E[κ_{s′}H(Bκ)_t] uniformly in B, and the limit is continuous. Evaluate at B = ξ̃_n/‖ξ̃_n‖ on {ξ̃_n ≠ 0}. Then ΔS^Q = Φ^Q(ξ̃_n) + o_P(1), with Φ^Q 0-homogeneous and continuous off {Γ^{½}ξΓ_K^{½} = 0}. The continuous mapping theorem gives the claim.
5. The key part is the same with (q, ξ̃ᵀ).
6. Cross term. (1/n)⟨Δq_t, Δk_s⟩ → η²E[H(Bκ)_t]E[H(Bᵀq)_s] uniformly in B, by Lemma UP on the joint law of (κ, q) (independent by H_ind). The limit is 0 because H is odd and κ is symmetric. ∎

**Check (computed).** P = 2, Γ = Γ_K = I, with a data-dependent ξ̃ = (row-centred) n^{-½}[(KᵀK − nI) + (XᵀX − nI) + (Σ_i x_{i1}κ_{i2})·11ᵀ], which depends on every row and column. Over 20 reps, max_{t,s′}|ΔS^Q − Φ^Q(ξ̃_n)| has mean 0.044, 0.031, 0.022, 0.015 at n = 500, 1000, 2000, 4000 (≈ n^{-½}; Φ by 4·10⁵-sample quadrature).

**Lean.** Lemma UP needs the portmanteau for semicontinuous integrands, which is close to Mathlib's `tendsto_of_forall_isOpen_le_liminf` family. That is preferable to Lemma GC (Mathlib has no VC theory).

---

## 4. Later steps

### 4.1 What is needed (precise)

At a degenerate read at trained step k there are two requirements:
- (N1) The joint law of the step-k fluctuations ξ^{(k)}_n = √n(b_n − b̊), jointly with the earlier random parameters, **including the √n-centring**. Prop 1.4(b) shows the centring changes p₊, and the TP limit does not contain it. This is the open trained-program CLT of §3.1(f).
- (N2) AEC (Thm 2.3) or a split (Thm 2.2) for the continuation. A finite-regime degeneracy needs only the regime law (Thm 2.1).

### Thm 4.2 (scalar-read Gaussian factor: all steps) — PROVED

**Hypotheses.**
- R is a Gaussian init vector read, at every step, only through finitely many contractions (1/n)⟨R, y⟩ (y computed without R, given earlier scalars) and through updates of R itself that are R-free given those scalars. Example: sign descent on R gives ΔR = −η sign(χ)sign(x_L).
- For a.e. (z₁..z_k), the blown-up program at u(z) satisfies NA.

The first hypothesis holds for: attention-only training under H_sym (G^Q_{ij} = Σ dS_{ts}K_{si}x_{tj} sees R only through dS) with a frozen or sign-trained readout; the Lean A2/A3 example; and Ex 2.4.

**Conclusion.** For every fixed k, every scalar ⇒ F(ξ^{(1)}, …, ξ^{(k)}) with the ξ^{(j)} built sequentially:
ξ^{(j)} = m_j(ξ^{(<j)}) + Σ_j(ξ^{(<j)})^{½}N_j, with N_j iid N(0, I),
m_j = lim (Y_jᵀY_{<j}/n)(Y_{<j}ᵀY_{<j}/n)^{-1}ξ^{(<j)}, Σ_j = σ²·lim Y_jᵀ(I − Π_{Y_{<j}})Y_j/n.
Inverses are pseudo-inverses after dropping *exactly* dependent y's (identical sums); as in (S2), the retained Gram limits must be nonsingular. Σ_j may vanish (Y_j ⊂ span Y_{<j}): in the attention-only example with frozen W_V, W_O and readout, the contraction vectors are the same at every step and ξ^{(2)} is a deterministic function of ξ^{(1)}. So the joint law of (ξ^{(1)}, …, ξ^{(k)}) is in general a degenerate Gaussian mixture, and no-atom conditions on it (NA at a.e. z) must be checked as hypotheses, not inferred from nondegeneracy.

*Proof.* Induct on j using the split of Thm 2.2. Given (D, N_{<j}), the step-j coefficients Y_j are R″_{j−1}-free, because R enters only through scalars already parametrised. R″_{j−1} is Gaussian with covariance σ²(I − Π_{Y_{<j}}) and is independent of the earlier ξ's. So √n·(1/n)Y_jᵀR is exactly the stated conditional Gaussian, with mean and covariance given by program moments that converge by (BB). Split again with N_j. ∎

**Failure mode.** The hypothesis fails once a matrix adjacent to the readout is trained entrywise by a discontinuous map (sign(r_i) with r = R ⊙ φ′ reads R entrywise). Thm 2.2 still covers step 1 there, but Y₂ then depends on R″ entrywise.

### Prop 4.3 (symmetric inherited degeneracy) — PROVED

**Statement.** Let T be a law-preserving involution commuting with training (Thm 3.11(a)) that negates the step-k degenerate scalar b_n and fixes the earlier regime variables E^{<k}. Then P(b_n > 0, E^{<k} = e) = P(b_n < 0, E^{<k} = e) at every n. So with Thm 2.1, p_{(e,+)} = p_{(e,−)} = p_e/2 whenever P(b_n = 0) → 0. Example: odd networks, where the width mean of a hidden preactivation feeds a sign-trained shift.

*Proof.* Law equality of the trajectories under T. ∎

**Caveat.** If T negates the earlier signs too, only p_{(e,s)} = p_{(−e,−s)} follows. The correlation of successive signs is then genuine (N1) data.

### Prop 4.4 (generic constants) — PROVED conditional on (RA)

**Hypotheses.** On a connected open set 𝒞 of constants (lrs, init multipliers, β's, inputs, targets), every limit scalar up to step k is real-analytic (RA), the program is in the deterministic (NA) regime up to step k − 1, and the step-k degeneracy condition is an analytic equation g(c) = 0. Examples: a loss factor ℓ′(f̊_k(c)) = 0 with ℓ′ analytic, a dead vector ‖Z^v_k(c)‖² = 0, or Lion's ‖Z^{β₁m+(1−β₁)g}‖² = 0.

**Conclusion.** Either g ≡ 0 on 𝒞, or {g = 0} is a closed Lebesgue-null subset of 𝒞. (That g ≡ 0 is structural, e.g. by H_sym / L1 at init or Thm 3.11, is T2's symmetry-or-generic conjecture, not a consequence.)

*Proof.* The zero set of a real-analytic function on a connected open set that is not identically zero is closed and null (it is contained in a countable union of analytic subvarieties of positive codimension). ∎

**Consistency.** The two-step counterexample (tuned quartic: ℓ′(f̊₁) = 0) and Ex 6.2 / Lion (η*) sit on such null sets.

**Status of RA.** RA holds for SGD with polynomial φ (Thm 3.1) and for Muon on τ > 0 components (Thm 3.3). For sign / Adam / Lion it is T1(c)'s open question. So, conditional on RA: a degeneracy with g ≢ 0 on 𝒞 needs (N1) only on a closed null set of constants. For g ≡ 0 at a trained step, (N1) is needed on the whole component unless Thm 2.1 + Prop 4.3 apply (finite regimes with a symmetry). Example: the width mean of W·x with x zero-initialised is an exact structural zero at θ₀, live at θ₁ with limit 0 there (L3.10 / Thm 3.11); when two or more such scalars are read jointly, Prop 4.3 gives only sign-flip invariance and the joint trained CLT is still needed. Vector-level degeneracies (T1a classes iii/iv) are not of the form g(c) = 0 and are not covered.

---

## 5. A1 extensions

### Thm 5.1 (every attention layer, step 1) — PROVED for the own update; total OPEN

**Hypotheses.** Layer ℓ input x with P positions, and column law μ_x := law of Z^x = (Z^{x_t})_t, the TP limit law of the layer input. It replaces N(0, Γ). Fresh W_Q, W_K at init (H_ind), so κ, q are Gaussian N(0, σ²_{K,Q}Γ_x) with Γ_x = E[Z^xZ^xᵀ]. ξ̃^{(ℓ)}_n ⇒ ξ^{(ℓ)} (Prop 3.1 under H_sym, jointly over layers). In addition:
- (HN) μ_x(⟨v, x⟩ = 0, x ≠ 0) = 0 for every v ≠ 0. Sufficient conditions:
  - Z^x has a density;
  - pre-norm stream: Z^x = Z^h/c with Z^h a nonsingular Gaussian.
- Relu-type inputs violate (HN) on coordinate hyperplanes. Then require the closed set of bad directions to be null under the law of ξκ/|ξκ|. Bad rows are then a vanishing fraction, since H_n is bounded by (1/n)Σ|x_j|. This variant is a sketch only and is **not** part of the PROVED claim.

**Conclusion.** The own-update part (ΔW_Q, ΔW_K applied to θ₀ inputs) ⇒ Φ^{(ℓ)}(ξ^{(ℓ)}), with
Φ^Q_{ts′} = −ηE[κ_{s′}H(ξκ)_t], H(v) := E[sign⟨v, Z^x⟩Z^x].
This is the proof of Thm 3.4 with μ^x_n → μ_x (the TP Master Theorem, envelope |x|). The cross term → 0 as before.

**Descent identity, any input law.** ⟨ξ, Φ(ξ)⟩ = −η(E|⟨ξκ, Z^x⟩| + E|⟨ξᵀq, Z^x⟩|), with κ, q independent of Z^x. It is < 0 iff Γ_x^{½}ξΓ_K^{½} ≠ 0 or Γ_x^{½}ξᵀΓ_Q^{½} ≠ 0.
*Proof.* Σ_{ts′}ξ_{ts′}κ_{s′}H_t(ξκ) = ⟨ξκ, H(ξκ)⟩ = E_x|⟨ξκ, x⟩|, and E|⟨a, Z^x⟩| = 0 iff aᵀΓ_x a = 0. ∎

**Open.** In a deep stack the full step-1 score change also contains the input change Δx^{(ℓ)} from earlier layers. By Thm 2.2 (step 1 under H_sym, NA of the blow-up at a.e. z) the total converges in law to Φ^{(ℓ)}(ξ) + Ψ^{(ℓ)}(ξ), with Ψ the TP-limit contribution of the input change. The descent identity says nothing about Ψ, so P(Φ + Ψ = 0) = 0 is **OPEN** (exact cancellation would need Ψ = −Φ on a set of ξ of positive probability).

### Prop 5.2 (Adam β₁ ∈ (0,1), step 2) — PROVED

**Convention.** Read literally, §2.2's a_l = (1−β₁)β₁^{t−l}/(1−β₁^t) gives a₁ = b₁ = 1 at t = 1 (weights not summing to 1; the constant below would be 1). I use the standard correction 1 − β^{t+1} at step index t (t + 1 gradients; torch at its second step): a₀ = β₁/(1+β₁), a₁ = 1/(1+β₁), b₀ = β₂/(1+β₂), b₁ = 1/(1+β₂).

**Bound.** With these a_l, b_l, for z ≠ 0:
|Q₀(εy, z) − Q₀(0, z)| ≤ (a₀/√b₁ + a₁√b₀/b₁)·ε|y|/|z|,
Q₀(0, z) = (a₁/√b₁) sign z = (√(1+β₂)/(1+β₁)) sign z.
Checked numerically: 0.74414 at (0.9, 0.999), 0.81650 at (½, ½).
*Proof.* Let N = √(b₀ε²y² + b₁z²) ≥ √b₁|z|. The a₀-term is ≤ a₀ε|y|/(√b₁|z|). For the a₁-term, |N − √b₁|z|| ≤ √b₀ε|y| gives a bound ≤ a₁√b₀ε|y|/(b₁|z|). ∎

**Case (a): g₁ at training scale.** Here g₀ = n^{-½}γ₀ and g₁ = γ₁. This happens when the readout is trained, so R₁ = R₀ + ΔR has an R₀-free Θ(1) part. The step-2 kernel ψ_n = Q₀(n^{-½}γ₀, γ₁) → (√(1+β₂)/(1+β₁))sign γ₁ locally uniformly off {γ₁ = 0}, so it is in T1(a)'s class. **The CLT-scale history is forgotten.** The step-2 update is random only through θ₁(ξ) (Thm 2.2), given NA for γ₁ at step 2 (a T1(a) check). The same holds at any t: Q₀(0, …, 0, g_m, …, g_t).

**Case (b): both at CLT scale** (frozen readout, Thm 4.2). The kernel is Q₀(γ₀(ξ⁰), γ₁(ξ¹)), a 0-homogeneous map of the joint germ, continuous off {both zero}. The limit in law follows from Thm 4.2 under NA at a.e. z, i.e. under the hypothesis that (γ₀(ξ⁰), γ₁(ξ¹)) vanishes jointly on a non-null row set with probability 0; this must be checked, since ξ¹ may be a function of ξ⁰ (Thm 4.2).

**Mixed case: OPEN.** If γ₁ vanishes on a non-null set of rows while being training-scale elsewhere, those rows read Q₀(γ₀, δ₁) with δ₁ the step-2 CLT fluctuation. That is (N1), the trained CLT, unless a split applies.

### Lion — PROVED (same structure)

- Step 1 (m₀ = 0): sign(g₀). Thm 3.4 and 5.1 apply verbatim.
- Step 2: sign(β₁(1−β₂)g₀ + (1−β₁)g₁).
  - Case (a): → sign γ₁ off {γ₁ = 0}, with constant 1 rather than Adam's √(1+β₂)/(1+β₁).
  - Case (b): sign(β₁(1−β₂)γ₀(ξ⁰) + (1−β₁)γ₁(ξ¹)), *under the hypothesis* P(the combined germ vanishes on a non-null row set) = 0. For rank-one γ₀ ∝ γ₁ this is the event {β₁(1−β₂)ξ⁰ + (1−β₁)ξ¹ = 0}. It is null when (ξ⁰, ξ¹) has a nondegenerate joint Gaussian law, but Thm 4.2's own leading example has ξ¹ = ξ¹(ξ⁰) (Σ₂ = 0), and then the event is {β₁(1−β₂)ξ⁰ + (1−β₁)ξ¹(ξ⁰) = 0}, which must be checked directly.
- *Open:* an Ex 6.2-type cancellation of the *limit* combined argument at a trained step (it lies on Lion's discontinuity set) needs (N1). By Prop 4.4 it occurs only on a null set of η (under RA).

### Thm 5.3 (Muon with τ* = 0 from a degenerate core) — PROVED

**Hypotheses.**
- M = A C_n Bᵀ/n with A, B program n×r matrices whose Gram limits G_A, G_B are ≻ 0.
- C_n = n^{-½}Ξ_n with Ξ_n ⇒ Ξ, P(Ξ = 0) = 0. Examples: loss factors or √n·dS → 0, so τ* = 0.

**Conclusion.** By P448's exact reduction, the update is −λA Q′_K(Ξ_n; G_A^{(n)}, G_B^{(n)})Bᵀ/n. Here Q′_K is the K-step core recursion applied to Ξ/√tr(ΞᵀG_AΞG_B), which is 0-homogeneous in Ξ and continuous on {Ξ ≠ 0}. All reads are program-expressible with the finite-dimensional random parameter Ξ_n. **For later scalars** this gives limits in law only under the hypotheses of Thm 2.1 (r = 1: only sign Ξ; this is Lean A2/A3), Thm 2.2 ((S1)–(S3): Ξ_n Gaussian-linear) or Thm 2.3 (AEC). For r ≥ 2 and Ξ_n not Gaussian-linear, AEC for the continuation is the OPEN part of §2.3.

**Attention.** G^Q = (1/n)K_mat ξ̃ᵀX_matᵀ·n^{-½}. Then ΔS^Q = −λ(G_K Q′_K(ξ̃_nᵀ) G_X)ᵀ exactly, a continuous finite-dimensional function of (ξ̃_n, G_K, G_X). The continuous mapping theorem alone gives ΔS^Q ⇒ −λ(Γ_K Q′_K(ξᵀ) Γ)ᵀ. No LLN is needed, so must-fix 7 does not arise for Muon.

**Descent.** ⟨G, ΔW⟩_F = Σ_{ts}dS_{ts}ΔS^Q_{ts}, and ΔW = −λ NS_K(G/‖G‖_F), so
⟨ξ, Φ^Q_Muon(ξ)⟩ = −λ·lim√n‖G‖_F·Σ_iσ_i p_K(σ_i) < 0.
The σ_i are the singular values of the normalised Γ_K^{½}ξᵀΓ^{½}, assumed ≠ 0. p(x)/x = a + bx² + cx⁴ > 0 on ℝ, since b² − 4ac = −5.189 < 0 and a > 0 (p(x)/x ≥ a − b²/4c = 0.6386 for every x). So p maps (0, ∞) into (0, ∞), and Σσ_ip_K(σ_i) > 0 for every K and every σ ≠ 0, not only for σ ∈ (0, 1].

**Open.** τ* = 0 because a whole column of A is dead (a vector-level degeneracy). The blow-up √n·A_{·u} is a fluctuation *field*, not a program vector, and needs a vector CLT beyond scalar germs.

---

## 6. For the engine; Lean; next

**Engine reading (T1(b) part).** A degenerate read is detected when a 0-homogeneous map's limit argument lies in 𝒵 on a non-null set. The engine then reports one of:
1. B = 1 / scalar regime: in-law, two-point (or finite) mixture. p is ½ by a symmetry (Prop 4.3, H_sym parity) or by the sign germ (deterministic, e.g. |·|). p can be shifted by the √n-centring of the fluctuation (Prop 1.4(b)), which the TP limit does not give; it is 0 at init for Gaussian-linear reads.
2. Gaussian-linear degeneracy (H_sym at init; scalar-read readout at all steps): in-law limit F(σK^{½}N), computable by the TP recursion with Gaussian parameters (Thm 2.2, 4.2).
3. Otherwise: "in-law limit needs the trained CLT (with centring) and AEC" (stated assumption), or an exceptional null set of constants under RA.

For (LA) under scale-invariant optimizers the in-law result feeds through the descent identities: Φ(ξ) ≠ 0 a.s. (Thm 3.4, 5.1, 5.3) gives "no atom at 0".

**Lean.**
- Thm 2.1: easy, a finite case split on `CvP`.
- Thm 5.3: easy, the continuous mapping theorem on a finite-dimensional map plus Gram convergence.
- Lemma UP: medium; needs the semicontinuous portmanteau.
- Thm 2.2: medium; needs the Gaussian projection split, i.e. independence of orthogonal Gaussian projections, which is partly in Mathlib.
- Thm 3.4: medium, on top of UP.
- Lemma GC: hard; no VC theory in Mathlib, so prefer UP.

**Most valuable next results.**
1. AEC for multi-layer continuations with PL (polynomial-growth) maps. This would make Thm 2.3 unconditional for all degeneracies with a known joint CLT.
2. The trained-program CLT with centring for the degenerate scalars at θ₁, at least for scalar-read structures beyond Thm 4.2.
3. Nonvanishing of the total deep-stack score change Φ + Ψ.

---

## Changes after referee

- **M1 (accepted).** Item 2 as phrased is now **OPEN**. The obstruction: (BB) is pointwise in the inserted parameter and gives no uniformity in it. Prop 2.4(b) is relabelled: it invalidates the proof scheme "pointwise convergence + stable ξ_n", using a family that is not a program. It does not refute the statement. Thms 2.1, 2.2 and 2.3 (under AEC) stand as the PROVED replacements.
- **S1 (accepted, with one nuance).**
  - The exact-duplicate diagonal example was wrong (structural zero, read identically) and is replaced by y₂ = y₁ + n^{-1/4}w. Nonsingular K is now marked *necessary* for Thm 2.2 as proved.
  - Nuance: that example violates both (S2) and (S3), since u(z) lands on the diagonal outside G. So it shows the conclusion fails without nonsingular K. It does not show that singular K together with (S3) must fail; I leave that unsettled.
- **S2 (accepted).** The Rényi remark is corrected. ξ_n is mixing-stable even with respect to the full infinite-array σ-field. The real point is that stability with respect to a fixed σ-field says nothing about the n-dependent later scalars, and the split's exact conditional-Gaussian structure is what is used.
- **S3 (accepted).** Every PROVED verdict now states that it inherits T1(a)'s Tier-1 / (MB) scope.
- **S4 (accepted).** Thm 3.4 step 2 now has the uniform small-ball bound. It uses a row b of B with |b| ≥ P^{-½}, λ_min(Γ_K) > 0, the upper half of Lemma UP for the u.s.c. envelope, and ‖ξ̃_n‖ bounded below in probability.
- **S5 (accepted).** AEC is now PROVED only when inner averages enter outer kernels Lipschitz-ly.
- **S6 (accepted).** Prop 4.4 no longer calls g ≡ 0 structural (that is T2), and states that (N1) is needed for g ≡ 0 at a trained step unless Thm 2.1 + Prop 4.3 apply. The "analytic equation g(c) = 0" restriction is restored in the verdict.
- **S7 (accepted).** Thm 5.3's PROVED part is limited to the reduction and the step-1 score limit. Later scalars hold only under Thm 2.1, 2.2 or 2.3; r ≥ 2 with a non-Gaussian-linear Ξ is OPEN.
- **S8 (accepted).**
  - Lion case (b) and Adam case (b) now state the no-atom condition as a hypothesis, since ξ¹ may be a function of ξ⁰.
  - Thm 4.2 uses pseudo-inverses after exact deduplication, with nonsingular retained Gram limits.
  - The "isonormal" sentence is dropped.
- **S9, S10 (accepted).**
  - Prop 1.4(b) now notes that n-dependent constants are needed for the centring to act as a free input. For fixed constants the centring is a property of the finite-n program.
  - Item 1's scope is now stated: scalar-coefficient, √n-scale, nonsingular covariance. "Odd or 0-homogeneous" becomes "positively 0-homogeneous (sign-type)".
  - §6 notes that the centring can shift p.
- **S11 (accepted).** The bias-correction convention is stated (1 − β^{t+1}). Under the literal §2.2 formula the constant would be 1.
- **S12 (accepted).** The trivial KS comparison (F(ζ_n) against F(ζ)) is replaced by T_n against F(ζ): p-values 0.000 / 0.000 / 0.234 at n = 1000 / 4000 / 16000. The early rejections are explained by the edge spike: 17% of the limit mass lies within 0.01 of √(2/π), and the fraction of |T_n| beyond it is 0.163 / 0.076 / 0.033. The bias is nil, and mean|T_n − F(ζ_n)| = 0.0161 / 0.0082 / 0.0040. `t1b/check2.py` is rewritten and runs.
- **S13 (accepted).**
  - The variance in Prop 1.3 is corrected.
  - The Gaussian-matrix split now allows any number of uses of W, including Wᵀ.
  - The relu variant of Thm 5.1 is excluded from the PROVED claim.
- **No disagreements of substance.**
- **Post-synthesis, not re-refereed.** Thm 2.1's instance list no longer contains the Lean two-step counterexample. Its two coefficients vanish at different rates (n^{−1} and n^{−½}), so (R1) fails. It is covered instead by T1a Prop 6.2's renormalisation plus the Thm 2.1 finite-sum argument, conditional on (BB) admitting the ratio χ₀/|χ₁|.
