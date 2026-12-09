# P450 round 2, C: second-order small-η jet for sign-type optimizers, with flip-surface terms

Givens used: T1a Thm C (Tier 1), T1b Thm 2.1 / 2.2, T1c Thm 1, Lemma 1.1, Lemma 1.5, Prop 3.2 (descent identity),
Prop 3.3, Lemma G, T3 Thm 2.3 (SGD comparison only). Scripts: `scripts/round2/c/` (§6). Every number below was
computed by those scripts, except those marked "referee", computed by `scripts/round2/ref_c/`. Revised after the
referee report (`referee/C_jet2_referee.md`); see §7.

## 0. Verdicts

| # | Claim | Verdict |
|---|---|---|
| 1 | Second-order expansion of limits E[Ψ(N, t; 1[X_j + tH_j > 0]_j)] with moving kink surfaces | **PROVED** (Thm A, Lemma C, Thm J2) for **one moving indicator per init kink argument**, with pairwise joint densities: t-jet to order 2 with explicit flip-surface coefficients (one-sided densities, normal derivatives ∂ₓ(pJH²), corner densities). Exponents are **integers** (t, t²) under these hypotheses. Several step indicators of one unit (multi-step cells) are outside J2; Prop M3 covers them in MM only. |
| 1′ | Exponents beyond that | **PROVED**: Adam (q′(1) = (β₂−β₁)/((1+β₁)(1+β₂)) ≠ 0) produces **t log(1/t)** at the first step that reads a non-constant history, whenever a gradient factor crosses 0 with a perturbation that does not change sign with it (Prop L); a self-driven perturbation gives a principal value and no log (Lemma L2). Sign / Lion: **no logs through order t² under J2's hypotheses** (B = 1 rank-one kernels factorise at first order). Not "never": Lion's step-2 kernel on a product kink argument has a t² log(1/t) flip mass (referee, `ref_c/lion_product_log.py`), and a kink argument with a log-singular density (X = Z₁Z₂) gives logs for every optimizer (§1.6). t^{3/2} arises only in **norms** of flip-supported vectors, never in means. |
| 1″ | T1c's measured local exponents 1.77 / 1.54 (sign, mean_3) | **Explained**: neither t^{3/2} nor t² log t. The exact limit is a closed form with a regular t² leading term; its local exponents over t ∈ [0.25, 1] are 1.822 / 1.564, and its values 0.1200 / 0.1060 / 0.0784 match the measured 0.124 / 0.107 / 0.077 (the referee's 24-seed rerun of T1c's own sim4: 1.811 / 1.561; T1c's 1.77 is 3-seed noise). For Adam (0.9, 0.999) the leading term is t² log(1/t), but its coefficient (0.0027) is 25× below the t² coefficient (0.065) in that configuration. |
| 2 | Mean-type sums, minimal model (T3.2 setting), sign / Lion / Adam, relu / SiLU / GELU | **PROVED**: m₁ ≡ 0 for every t; m₂ = L t² log(1/t) + M t² + o(t²) with explicit L, M (Thm M2); exact closed forms for sign descent (Thm M1); m_k = C(k,2)M t² + O(t³) for sign at every k (Prop M3). Hence **k_S = 3** (2 ∉ K_S, 3 ∈ K_S on (0, t₀)) for: sign (every η̂_W > 0, readout trained or not; relu: at every t off the roots of χ₁); Adam with a trained readout and β₁ ≠ β₂ (order t² log(1/t)); Lion with a trained readout. The β₁ = β₂ Adam entries are nonzero by computation, not proof (§2.6). **Lion + relu + frozen readout (PROVED, Prop M4):** an exact finite-n structural zero, odd under the readout reflection v ↦ −v (T2's class 𝒯): k_S = ∞ for this cell wherever χ₀, …, χ_{k−1} < 0, in particular on (0, t₀). |
| 3 | ⟨y, dy⟩ (RMSNorm projection) with kinks in the backward path | **PROVED**: (i) Euler identity: if the network after y is positively p-homogeneous in y, ⟨y_u, dy_u⟩ = pχ_u f_u exactly at finite n, kinks irrelevant; p = 1 gives k_S = 2 via the descent identity (two-line argument in §3.1, independent of T1c's not-re-refereed level-1 proof), p = 0 an exact structural zero (k_S = ∞). (ii) Thm K1 closes T1c C7's OPEN kinked case for FGR₁ cells (Def 4.0): c₁ = kink-free term + flip-surface terms. Example K shows that C7's kink-free formula does not extend to kinks, as T1c anticipated (factor 1.9 at β = −1, α = 0.1; the ratio is unbounded). (iii) A relu right after the norm makes the dead rows' step-1 update a CLT-scale nonzero (projection term): this refutes T1c Lemma 1.3(β)'s "exact zeros" and C1's "NA₀(ii) automatic at B = 1"; the level-1 slope is a two-point law, both branches derived for every β and checked. |
| 4 | Level-2 certificate | **PROVED sound** for FGR₂ cells (Def 4.1) under sign / Lion. Under Adam the certificate is **PROVED for MM only** (its mean-type cell, every ψ, b, c, s, β₁, β₂ of §2). The minimal model is FGR₂ for sign and Lion. Beyond (multi-layer trained programs; Adam cells other than MM): **OPEN**, obstruction and missing hypotheses in §4.3. |

## 1. Goal 1: the expansion

### 1.1 Notation

X ∈ ℝ a kink argument at t = 0, Y the other variables. A moving indicator is s_t = 1[X + tH(X, Y, t) > 0], with
H = H_+ on {X > 0} and H_− on {X < 0} (H may jump across its own surface, e.g. T_h = c·sign V·sign ψ′(h)).
Δ_t := s_t − s_0 ∈ {−1, 0, 1}. p(x|y) is the conditional density of X. One-sided limits at x = 0 are written 0±.
The **flip-surface integral** E[p(0|Y)F(0, Y)] equals ∫_{κ=0} F p_N dσ/|∇κ| by the coarea formula when X = κ(N).

### 1.2 Theorem A (one moving surface) — PROVED

Let J(x, y, t) be bounded by C₀ and Λ(t) := E[J(X, Y, t)Δ_t]. Assume |H_±| ≤ K(Y) and X has a conditional density
on (−δ, δ).

**(a) First order.** If for a.e. y the maps p(·|y), J(·, y, ·), H_±(·, y, ·) have limits as (x, t) → (0±, 0), p ≤ K(y)
near 0 and E[K(Y)²] < ∞, then Λ(t) = tΛ₁ + o(t) with

  Λ₁ = E[(pJ)(0−, Y)·H_−(0−, Y)⁺ − (pJ)(0+, Y)·H_+(0+, Y)⁻].

**(b) Second order.** Assume moreover, for a.e. y, on [−δ, 0] and [0, δ] (one-sided at 0): g_± := pJ has ∂ₓg, ∂_tg
Lipschitz in (x, t); H_± ∈ C² in (x, t); all these norms ≤ K(y) with E[K(Y)⁶] < ∞; and (transversal crossing)
P(H_±(0±, Y, 0) = 0) = 0. Then Λ(t) = tΛ₁ + t²Λ₂ + o(t²) with

  Λ₂ = E[ 1[H_−(0−) > 0]·(∂_t(g_−H_−) − ½∂ₓ(g_−H_−²))(0−) + 1[H_+(0+) < 0]·(∂_t(g_+H_+) − ½∂ₓ(g_+H_+²))(0+) ],

all functions evaluated at (0±, Y, 0).

*Proof.* (a) Fix y with tK(y) < δ. Δ_t ≠ 0 only if |X| < tK(y). Substitute x = tu:
Λ(t)/t = E_Y[∫J(tu, y, t)(1[u + H(tu, y, t) > 0] − 1[u > 0])p(tu|y)du]. The integrand vanishes for |u| > K(y) and is
bounded by C₀K(y). For u < 0 it tends to J(0−)p(0−)1[−u < H_−(0−)], for u > 0 to −J(0+)p(0+)1[u < −H_+(0+)],
except at one point. Dominated convergence in u, then in y (bound C₀K(Y)², integrable), gives Λ₁. The event
{tK(Y) ≥ δ} contributes at most C₀P(tK(Y) ≥ δ)/t ≤ C₀tE[K²]/δ² → 0 to Λ(t)/t.

(b) Fix y with tK(y) ≤ δ/4. On [−δ, 0], φ_t(x) := x + tH_−(x, y, t) has φ_t′ ≥ ¾ and φ_t(−δ) < 0, so
{x < 0 : φ_t(x) > 0} = (x_t, 0) if H_−(0, y, t) > 0 and is empty otherwise. From x_t = −tH_−(x_t, t), |x_t| ≤ tK and
H ∈ C²: x_t = −tH + t²(H∂ₓH − ∂_tH) + O(K³t³) (functions at (0−, y, 0)). Then
∫_{x_t}^0 g_−(x, t)dx = −x_tg(0, t) − ½x_t²∂ₓg(0, t) + O(K|x_t|³)
 = tHg + t²[(∂_tH − H∂ₓH)g + H∂_tg − ½H²∂ₓg] + O(K^c t³) = tHg + t²[∂_t(gH) − ½∂ₓ(gH²)] + O(K^c t³).
The + side is the same computation with the flip set (0, x_t) when H_+(0, y, t) < 0, entering with the sign −, which
gives the same expression with H_+. The sign condition at time t differs from the one at time 0 only if
|H_±(0±, y, 0)| ≤ K(y)t; there both the exact term and the formula are O(K^c t²), and P(|H_±(0±, Y, 0)| ≤ K(Y)t) → 0
by transversality, so this costs o(t²). Rows with tK(y) > δ/4 cost C₀P(tK > δ/4) = O(t⁶). ∎

*Hypotheses.* Bounded densities, moments of K: for the proof. Transversality: for convenience; without it add
t²E[g_−(∂_tH_−)⁺; H_−(0−) = 0] on the − side and t²E[g_+·min(∂_tH_+, 0); H_+(0+) = 0] on the + side (the + flip set
needs H_+(0, t) < 0). A density at the surface is *necessary* for an O(t) flip term: at an atom
(NA₀(i) violated) the flip term is O(1).

### 1.3 Lemma C (corner of two surfaces) — PROVED

Let (X₁, X₂) have a conditional density p₁₂(·|y), bounded by K(y) near 0 with a limit p₁₂,Q(0|y) at the origin from
each open quadrant Q ∈ {±}²; H_j → H_{j,Q}(y) and e → e_Q(y) as (x, t) → (0, 0) inside Q; |H_j| ≤ K(Y), |e| ≤ C₀,
E[K(Y)³] < ∞. Then

  E[e Δ₁Δ₂] = t² Σ_Q E[p₁₂,Q(0|Y)·e_Q·w_{1,Q}w_{2,Q}] + o(t²),  w_{j,Q} := H_{j,Q}⁺ if Q_j = −, −H_{j,Q}⁻ if Q_j = +.

*Proof.* As Thm A(a) with x = tu in both coordinates: Δ₁Δ₂ is supported in |u| ≤ K(y), and inside Q it converges
pointwise to the indicator of the rectangle of sides |w_{1,Q}|, |w_{2,Q}| times sign(w_{1,Q}w_{2,Q}). ∎

### 1.4 Theorem J2 (several surfaces) — PROVED

Let s_t = (1[X_j + tH_j > 0])_{j≤m}, I(t) := E[Ψ(N, t; s_t)], Ψ bounded and C² in t for each s with derivatives
≤ K(Y). For each j let J_j := Ψ(·; s₀ with s_j = 1) − Ψ(·; s₀ with s_j = 0) (the jump across surface j), and for
i < j let e_ij be the mixed second difference of Ψ in (s_i, s_j). Assume Thm A(b) for each (X_j, J_j), Lemma C for
each pair (X_i, X_j), and P(three flips) = o(t²) (for example a bounded joint density of every triple). Then

  I(t) = I(0) + t[∂_tE Ψ(·; s₀) + Σ_jΛ₁^{(j)}] + t²[½∂_t²E Ψ(·; s₀) + Σ_jΛ₂^{(j)} + Σ_{i<j}C_ij] + o(t²),

with Λ^{(j)} from Thm A for J_j and C_ij the corner term of Lemma C for e_ij.

*Scope.* One indicator per init kink argument: the X_j are distinct init variables with pairwise joint densities, and
each H_j is C² in t for fixed y. Step indicators of one unit (1[h_l > 0], l = 1, 2, …) share X = h₀ and have no joint
density (their "corner" term is first order), and H_j that depends on another moving indicator is not C² in t. So J2
does not cover multi-step cells; Prop M3 handles them in MM only. Generalising Thm A to one X with several thresholds
−tH_l is open.

*Proof.* With at most two flips, Ψ(s_t) − Ψ(s₀) = Σ_j J_jΔ_j + Σ_{i<j} e_ijΔ_iΔ_j exactly (check the four cases of a
pair). With three or more the error is bounded by C₀·1[≥ 3 flips], which is o(t²). Take expectations: the J_jΔ_j
terms are Thm A, the e_ij terms Lemma C, and E Ψ(N, t; s₀) is Taylor-expanded in t. The t-dependence of J_j enters
Λ₂ through ∂_t(gH): that is the cross term "regular first order × flip". ∎

**Corollary A2 (the form E[Φ(Z, t·sign(G₀ + tH))]).** If Φ(z, ·) is C² with bounded derivatives and (G₀, H)
satisfy Thm A(a):

  E Φ(Z, t sign(G₀ + tH)) = EΦ(Z, 0) + tE[sign G₀·∂₂Φ(Z, 0)] + t²{½E[∂₂²Φ(Z, 0)] + 2E[p_{G₀}(0|·)·H·∂₂Φ(Z, 0)]_{G₀=0}} + o(t²).

*Proof.* Φ(Z, tσ) = Φ(Z, 0) + tσ∂₂Φ(Z, 0) + ½t²∂₂²Φ(Z, ζ) with σ² = 1, and sign(G₀ + tH) − sign G₀ = 2Δ_t; apply
Thm A(a) with J = 2∂₂Φ(Z, 0). ∎ Here the flip term is genuinely second order: a flip changes the argument by 2t
on a layer of mass O(t).

### 1.5 Prop L (Adam ratio: t log(1/t)) — PROVED

Step 2 of bias-corrected Adam on a row with history (A, B) is Q(A, B) = sign(A)·q(B/A), with
q(λ) = (a₁ + a₂λ)/√(b₁ + b₂λ²), a₁ = β₁/(1+β₁), a₂ = 1/(1+β₁), b₁ = β₂/(1+β₂), b₂ = 1/(1+β₂). Then q(1) = 1 and

  d := q′(1) = a₂ − b₂ = (β₂ − β₁)/((1+β₁)(1+β₂)).

Sign descent is q = sign (d = 0); Lion is q(λ) = sign(λ + κ_L), κ_L = β₁(1−β₂)/(1−β₁) (d = 0); dead histories
Q(0, B) = q_∞ sign B. q is bounded, Lipschitz and log-Lipschitz (sup|λq′(λ)| < ∞) for Adam.

**Prop L.** Let X have conditional density p(x|y) with p ≤ K(y), |p(x|y) − p(0|y)| ≤ K(y)|x| on |x| < δ; H(Y) with
|H| ≤ K(Y); Ψ(Y) bounded; E[K(Y)⁴] < ∞; q bounded, Lipschitz, C² on [½, 3/2], q(1) = 1, q′(1) = d. Then

  E[Ψ sign(X)(q(1 + tH/X) − 1)] = 2d·t log(1/t)·E[ΨHp(0|Y)] + t·E[Ψ(dH·FP_Y − 2dHp(0|Y)log|H| + |H|p(0|Y)C_{sign H})] + o(t),

FP_y := lim_{ε→0}(∫_{|x|>ε}p(x|y)/|x|dx + 2p(0|y)log ε) (Hadamard finite part; φ(0)(log 2 − γ) for N(0,1)),
C₊ := lim_{M→∞}(∫_{−M}^{M} sign(u)(q(1 + 1/u) − 1)du − 2d log M), C₋ = −C₊.

*Proof.* Fix y, h = |H|, σ = sign H, ε ∈ (0, δ). The limit C₊ exists: for |u| ≥ 2, sign(u)(q(1+1/u) − 1) =
d/|u| + O(u⁻²), and the integrand is bounded. The substitution u ↦ σu shows that the same integral with σ/u equals
σ(2d log M + C₊ + o(1)).
- |x| ≥ ε, th/ε ≤ ½: q(1 + tH/x) − 1 = dtH/x + O(t²h²/x²), contributing dtH∫_{|x|≥ε}p/|x| + O(t²h²/ε²).
- |x| < ε, frozen density: p(0)∫_{|x|<ε}sign(x)(q(1 + tH/x) − 1)dx = p(0)th[2dσ log(ε/(th)) + C_σ + O(th/ε)].
- |x| < ε, density error: ≤ ∫_{|x|<ε}min(2‖q‖_∞, Lip·th/|x|)K|x|dx ≤ 2K·Lip·thε.
Sum and divide by t: 2dHp(0)log(1/t) + [dH(∫_{|x|≥ε}p/|x| + 2p(0)log ε) − 2dHp(0)log h + hp(0)C_σ] + O(Khε) + O(th²/ε²).
Let t → 0, then ε → 0. The bracket tends to its finite-part value. With K ≥ 1 WLOG, p ≤ K and
h|log h| ≤ C(1 + K log K) for h ≤ K, the bound is dominated by C(K² + K² log K), integrable since E[K⁴] < ∞. ∎

**Lemma L2 (self-driven crossing: principal value, no log) — PROVED.** Let ψ ∈ C³ near a simple zero g* of ψ′
(ψ″(g*) ≠ 0), and |ψ^{(j)}/ψ′| ≤ C_ε(1 + |g|)^m off (g* − ε, g* + ε) for j = 2, 3. Let G have a C¹ density, τ ∈ ℝ,
and let q be as in Prop L. Then

  E[sign ψ′(G)·(q(ψ′(G + tτ sign ψ′(G))/ψ′(G)) − 1)] = dtτ·PV E[ψ″(G)/ψ′(G)] + o(t),

with PV E[ψ″/ψ′] = E[G log|ψ′(G)|]/s² when G ~ N(0, s²).

*Proof.* Off (g* − ε, g* + ε): λ − 1 = tτ sign(ψ′)ψ″/ψ′ + O(t²(1+|G|)^{2m}), and sign(ψ′)·d(λ − 1) = dtτψ″/ψ′.
Inside, write X = G − g* and u = |X|. By the mean value theorem λ = 1 + (tτs″/u)(1 + O(u + t)), s″ = sign ψ″(g*), on
both sides: the perturbation has the same sign on both sides, while sign ψ′ = s″ sign X is odd. So
sign ψ′·(q(λ) − 1) = sign(X)φ₀(u) + E(X), with φ₀(u) = s″(q(1 + tτs″/u) − 1), and
|E| ≤ Lip·(t/u)·O(u + t) ∧ 2‖q‖_∞, whose integral over u < ε is O(tε + t² log(1/t)). The odd part integrates against
p(g* + x) − p(g* − x) = O(u), giving at most ∫₀^ε min(1, t/u)u du = O(tε). Let t → 0, then ε → 0; the outer part
tends to the principal value. Integration by parts gives PV E[ψ″/ψ′] = −∫log|ψ′|p′ = E[G log|ψ′(G)|]/s². ∎

The contrast is the mechanism: the readout perturbation v₁ = v₀ + tb·sign ψ(h₀) does not change sign with v₀, so
sign(v₀)(λ_V − 1) ∝ 1/|v₀| is even and integrates to a log. The kink perturbation T_h = c·sign v₀·sign ψ′(h₀) flips
with ψ′, so sign(ψ′)(λ_σ − 1) ∝ ψ″/ψ′ is odd and integrates to a principal value.

### 1.6 Exponent catalogue (answer to Goal 1)

- **Sign, Lion, cells satisfying J2 (one indicator per init kink argument; Def 4.1):** C² jets, t and t² only. Every
  coefficient is an init-law expectation or a flip-surface integral. Multi-step cells: MM only (Prop M3).
- **Adam, k ≥ 3:** t log(1/t) appears in every quantity that reads the step-2 update, with coefficient
  2d·E[ΨHp(0|·)] (Prop L). In a level-0 or level-1 cell it is an o(t) correction. In a level-2 cell (mean-type) it
  is the **leading** term (t² log(1/t), Thm M2).
- **t^{3/2}:** the rms of a vector supported on a flip layer (Ex 4.6: relu(h₀ + tT) − relu(h₀) with 1[h₀ > 0]T = 0 has
  E[(·)²] ~ t³). It enters ρ only through a normaliser that vanishes at first order.
- **Densities singular at the surface** give t log t even for sign. For example X = Z₁Z₂ (independent N(0, 1)) has
  P(0 < X < t) = (t/π)log(1/t)(1 + o(1)). At B = 1 a rank-one sign-descent kernel factorises, sign(χ)sign(r)sign(s),
  so the product never is a kink argument there.
- **Lion on a product kink argument** (a trained gain at B = 1, g = Z₁Z₂): the step-2 argument
  (1+κ′)Z₁′Z₂′ + O(t²) does not factorise, and sign flips on a hyperbola layer of mass ~ t² log(1/t)
  (κ′ = β₁(1−β₂)/(1−β₁)). Referee (`ref_c/lion_product_log.py`): P(mismatch)/t² = 0.125, 0.164, 0.201 at t = 0.1,
  0.03, 0.01, slope ≈ 0.031 per unit log(1/t) against (2/π)²κ′/(1+κ′)². This is a t³ log t term in a level-2
  numerator: beyond the order J2 certifies, so Thm C2 is unaffected.

## 2. Goal 2: mean-type sums in the minimal model

### 2.1 Setting (MM) and existence

T3.2's model at B = 1, test = train. x ∈ ℝⁿ frozen with mean|x| → α > 0 and ‖x‖²/n → q > 0; W₀ iid N(0, s²/(nq));
v₀ iid N(0, 1); f = n⁻¹vᵀψ(h), h = Wx; loss ½(f − y)², y ≠ 0 (WLOG y > 0: (y, v) ↦ (−y, −v) leaves every m_j
unchanged). W is updated by −(tη̂_W/n)Q and v by −tη̂_v Q, with Q one of: sign; Lion (β₁, β₂ ∈ (0, 1)); bias-corrected
Adam (β₂ > 0 unless β₁ = 0), all at ε = 0. ψ is relu or in 𝒮: C³ with polynomially bounded derivatives,
sign ψ(g) = sign g, and ψ′ with exactly one zero g* < 0, simple. SiLU (g* = −1.278465) and GELU (g* = −0.751792) are
in 𝒮, and both satisfy Lemma L2's growth condition.

b := η̂_v, c := η̂_Wα, G ~ N(0, s²) with density p, V ~ N(0, 1), φ the N(0, 1) density, m_j := lim (1/n)Σ_i h_i(θ_j).
The mean-type cell S = Σ_ih_i at step k has ρ̄_k = m_{k−1}/‖Z^{h_{k−1}}‖.

**Row reduction (exact at finite n).** Given x, (h₀,ᵢ, v₀,ᵢ) are iid. The W-gradient is χ(v⊙ψ′(h))xᵀ/n, so by
0-homogeneity every update is (row scalar)·sign(x_j). Hence h_{m,i} = h₀,ᵢ − tc_nΣ_{l≤m}Q_l(row i), c_n = η̂_W·mean|x|,
and each row's trajectory is a function of (h₀,ᵢ, v₀,ᵢ) and the scalars (c_n, χ₀, χ₁, …).

**Lemma S.** Let F(ζ, c) be bounded by an integrable K(ζ) and continuous in c at c̊ for a.e. ζ, with ζ_i iid and
c_n → c̊ in probability. Then (1/n)ΣF(ζ_i, c_n) → EF(ζ, c̊). *Proof:* bound by (1/n)Σω_δ(ζ_i) with
ω_δ = sup_{|c−c̊|<δ}|F(·, c) − F(·, c̊)|, which is measurable since F is piecewise continuous in c with finitely many
pieces. Apply the SLLN, then let δ → 0 by dominated convergence. ∎

By induction over steps (χ_l are row means), every m_j and χ_j converges to the row-law recursion, at every t with
χ₀(t), …, χ_{j−1}(t) ≠ 0. The discontinuities in c are at kink arguments h_l − g*, h_l, v_l, which are atomless
(finite translates of G, V), and at dead relu rows A = B = 0, which are exact zeros read identically. This is also
T1a Thm C in Tier 1. Step 1 is sign for every kernel (T1c Lemma 1.1). With χ₀ → −y < 0:
h₁ = G + tc·sign V·sign ψ′(G), v₁ = V + tb·sign ψ(G), A = χ₀Vψ′(G), B = χ₁v₁ψ′(h₁), m₂ = −tcE[Q(A, B)].

### 2.2 Theorem M1 (exact formulas, sign descent) — PROVED

For every t > 0, **m₁ = 0** (E[sign V] = 0, V ⊥ G). Let t_χ := inf{t : χ₁(t) = 0} > 0 and Φ̄ = 1 − Φ.
- relu: m₂(t) = −sign(χ₁(t))·tc·[¼ + Φ̄(tc/s)(2Φ(tb) − 3/2)], and the bracket is > 0 for every t > 0 when b + c > 0.
- ψ ∈ 𝒮, 0 < tc ≤ |g*|: m₂(t) = −sign(χ₁)·tc·[(2Φ(tb) − 1)·2Φ(g*/s) + Φ((g*+tc)/s) + Φ((g*−tc)/s) − 2Φ(g*/s)].
  Both terms are ≥ 0, the first > 0 iff b > 0, the second > 0 iff c > 0 (Φ is strictly convex on (−∞, 0) and
  g* ± tc ≤ 0).

*Proof.* m₂ = −tcE[sign χ₁ sign v₁ sign ψ′(h₁)].
- relu. Rows with G < 0 never move. Rows with G > 0, V > 0 give +1. Rows with V < 0 stay alive iff G > tc, and
  sign v₁ = + iff V > −tb. So E = ¼ + P(G > tc)[P(−tb < V < 0) − P(V < −tb)]. Positivity: the bracket is
  ¼ + Φ̄(u)(2Φ(w) − 3/2) with Φ̄(u) ≤ ½ and 2Φ(w) − 3/2 ∈ [−½, ½), and one of the two inequalities is strict.
- 𝒮. Write sign v₁ = sign V + Δ₁ and sign ψ′(h₁) = σ_G + Δ₂. Then E[Δ₁ | G] = sign G·(2Φ(tb) − 1), and
  E[sign G·σ_G] = 2Φ(g*/s). Δ₂ ≠ 0 only for V < 0 near g* (attracting side), where the two-sided crossings give
  E[sign V Δ₂] = Φ((g*+tc)/s) + Φ((g*−tc)/s) − 2Φ(g*/s). Δ₁Δ₂ ≠ 0 needs V ∈ (−tb, 0), hence G > 0, and G within tc of
  g*, which is impossible when tc ≤ |g*|. ∎

So for sign descent, m₂(t) ≠ 0 on (0, t_χ) ∩ (0, |g*|/c] for every c > 0, b ≥ 0 (relu: on all of (0, ∞) minus
{χ₁ = 0}). The 𝒮 formula with b = 0 gives m₂ = c·c²p′(g*)t³ + O(t⁵) with p′(g*) = −g*p(g*)/s² > 0: **third order**.

### 2.3 Theorem M2 (small-t expansion, all three optimizers) — PROVED

On (0, t_χ), with Π := E[sign ψ′(G)·sign ψ(G)] (relu: ½; 𝒮: 2Φ(g*/s)), p(0) = 1/(s√(2π)), γ Euler's constant,
q(0) the kernel at a dying row (sign 0, Lion 1, Adam a₁/√b₁), d = q′(1), C₊ from Prop L:

  **m₂ = L t² log(1/t) + M t² + o(t²)**,
  L = 2d·b·c·φ(0)·Π,
  M = c·Π·φ(0)·[b(C₊ + d(log 2 − γ)) − 2d·b log b] + D,
  D = (1 − q(0))·c²p(0)/2 (relu),  D = d·c²·E[G log|ψ′(G)|]/s² (ψ ∈ 𝒮).

| kernel | d | C₊ | q(0) |
|---|---|---|---|
| sign | 0 | 2 | 0 |
| Lion (β₁, β₂) | 0 | 2/(1+κ_L) | 1 |
| Adam (β₁, β₂) | (β₂−β₁)/((1+β₁)(1+β₂)) | quadrature: 1.07277 (0.9, 0.999); 2.36728 (0, 0.9); 1.33333 (0.5, 0.5) | β₁/(1+β₁)·√((1+β₂)/β₂) |

*Proof.* E[sign A] = 0 exactly and relu dead rows have A = B = 0, so E[Q] = E[sign A·(q(λ) − 1)] with
λ = r_χλ_Vλ_σ: r_χ = χ₁/χ₀ = 1 + O(t), λ_V = v₁/V = 1 + tb·sign ψ(G)/V (exact), λ_σ = ψ′(h₁)/ψ′(G), and
sign A = −sign V·sign ψ′(G). Split q(λ) − 1 = [q(λ_V) − 1] + [q(λ_σ) − 1] + R.
- **V-part.** By V ↦ −V, E_V[sign V(q(1 + tH/V) − 1)] = sign(H)k(t, |H|). So the V-part equals −Π·k(t, b), and Prop L
  (Ψ = 1, p = φ, FP = φ(0)(log 2 − γ)) gives k(t, b) = 2dbφ(0)t log(1/t) + tbφ(0)(C₊ + d(log 2 − γ) − 2d log b) + o(t).
  For sign and Lion, k is exactly 2·P(flip): the readout flip layer has width tb, or tb/(1+κ_L) for Lion.
- **σ-part.**
  - relu: λ_σ = 0 exactly on the dying layer {V < 0, 0 < G ≤ tc} (where sign A = +1) and 1 elsewhere, giving
    (q(0) − 1)tcp(0)/2 + O(t³).
  - 𝒮, Adam: Lemma L2 with τ = ±c, averaged over sign V, gives −dtc·PV E[ψ″/ψ′] + o(t).
  - 𝒮, sign and Lion: λ_σ crosses the threshold on layers of equal width on both sides of g* (Lion: the kink argument
    ψ′(h₁) + κ_Lψ′(G) moves with H = T/(1+κ_L)), and sign A has opposite signs there. So Thm A(a) gives Λ₁ = 0, and
    the part is O(t²).
- **R = o(t).**
  - The r_χ factor: |q(r_χλ) − q(λ)| ≤ C|r_χ − 1| (log-Lipschitz). Its first-order part is
    (r_χ − 1)E[sign A·(λq′(λ) − d)], and E|λ − 1| ∧ 1 = O(t log(1/t)), so it is O(t² log(1/t)). For sign it is exactly
    0; for Lion it moves the threshold by O(t) on a mass-O(t) layer.
  - The cross term q(λ_Vλ_σ) − q(λ_V) − q(λ_σ) + 1:
    - Adam: bounded by C|λ_V − 1||λ_σ − 1| where both are ≤ ½, and by C min(1, |λ_σ − 1|) (or C) where λ_V is far
      from 1. Since V ⊥ G, E|·| = O(t² log²(1/t)).
    - Sign and Lion: nonzero only on two crossing layers, or on one layer within O(t/|X|) of the other threshold:
      O(t² log(1/t)).
    - relu: on dying rows the overlap with the V-layer is O(t² log(1/t)).
- **Assembly.** m₂ = −tcE[Q] = tcΠk(t, b) − tc·(σ-part) + o(t²). ∎

**Check of the special cases.**
- sign, relu: M = c(bφ(0) + cp(0)/2), the t²-coefficient of Thm M1's closed form.
- sign, 𝒮: M = 4bcφ(0)Φ(g*/s).
- Lion, relu: M = cbφ(0)/(1+κ_L).
- Adam, relu: L = d·b·c·φ(0).

### 2.4 Prop M3 (sign descent, every k) — PROVED

For relu (b ≥ 0), and for 𝒮 with b > 0: m_k = C(k,2)·M_sign·t² + O(t³) for every k ≥ 2 with χ₀, …, χ_{k−1} < 0.
This is the same combinatorial factor as SGD (T3 Thm 2.3), but M_sign does not depend on |y| (scale invariance).

*Proof.* m_k = tcΣ_{l=1}^{k−1}E_l with E_l := E[sign v_l·sign ψ′(h_l)], and it suffices to show E_l = l·E₁ + O(t²).
- relu. Rows with V > 0 contribute +1 at every step. A row with V < 0 deviates from −1 at step l only if
  (i) |V| < ltb and it is still alive (v turned positive): +2, mass ½ltbφ(0) + O(t²); or
  (ii) G ≤ ltc with |V| ≥ ltb (died): +1, mass ½ltcp(0) + O(t²).
  Rows in both layers have mass O(t²).
- 𝒮. The readout layers give 2ltbφ(0)Π + O(t²) as in Thm M1. Near g*, rows with V < 0 oscillate: a row at distance
  u ∈ ((j−1)tc, jtc) from g* crosses at step j and alternates afterwards, on either side. The flipped sets at step l
  are therefore mirror images {±u : ⌈u/tc⌉ ∈ J_l}, with opposite contributions. The net is
  2∫_{S}(p(g*+u) − p(g*−u))du = O(t²). Interactions with v-flips have mass O(t²). ∎

### 2.5 Prop M4 (Lion, relu, frozen readout: exact structural zero) — PROVED

Let b = 0, ψ = relu, Q = Lion with β₁, β₂ ∈ (0, 1). At every finite n, on the event {χ₀, …, χ_{j−1} < 0},

  (1/n)Σ_i(h_{j,i} − h₀,ᵢ) = jtc_n·(1/n)Σ_i sign(v_i)·1[h₀,ᵢ > 0]  exactly.

The right side is a centred CLT-scale variable, so m_j = 0 for every t with χ₀(t), …, χ_{j−1}(t) < 0, an open set
containing (0, t₀): k_S = ∞ for this cell there, not only at small t.

*Proof.*
- Rows with h₀ ≤ 0 have zero gradient and zero momentum at every step, so they never move (sign 0 = 0).
- For a row with h₀ > 0, every gradient is g_l = χ_lv·1[h_l > 0]·x/n, a nonnegative multiple of −sign(v)·x on the
  event, and g₁ ≠ 0 a.s.
- The momentum is a nonnegative combination of them with weight (1−β₂)β₂^{l−1} > 0 on g₁, so it never vanishes, and
  the Lion argument β₁m + (1−β₁)g_l has sign −sign(v)sign(x_j) at every step, alive or dead.
- Hence h_{j,i} − h₀,ᵢ = jtc_n·sign(v_i)·1[h₀,ᵢ > 0]. ∎

*Symmetry.* The readout reflection τ: v ↦ −v is a law-preserving sign flip of an init tensor (T2's class 𝒯) that keeps
every sign χ_l = −1 on an event of probability → 1. On that event the cell is exactly odd, m_j∘τ = −m_j (F-exact), which
forces the zero by T2 Q4. So the zero is symmetry-explained and is not a counterexample to T2. Checked by the referee on
the full n × n torch-style Lion network (`ref_c/lion_ref.py`, n = 2000, t = 0.1 and 0.5, j ≤ 4): the identity holds to
1.8·10⁻¹⁶; sign descent violates it by up to 0.18.

Sign descent and Adam break this symmetry: a dying row stops (q(0) = 0) or shrinks (q(0) = a₁/√b₁). For Lion with
ψ ∈ 𝒮 and b = 0 the order is ≥ 3. Computed (c = s = 1, Lion (0.9, 0.99)): m₂/t³ = 0.1694, 0.1710, 0.1725, 0.1717 at
t = 0.1, 0.03, 0.01, 0.003. Nonvanishing of this t³ coefficient is not proved.

### 2.6 Consequences for k_S (mean-type cell, MM)

- (LA) fails at k = 2 for every t (m₁ ≡ 0).
- (LA) holds at k = 3 for t ∈ (0, t₀), deterministically, whenever the leading coefficient below is ≠ 0:

| ψ | sign | Lion | Adam |
|---|---|---|---|
| relu, b > 0 | t²: c(bφ(0) + cp(0)/2) > 0 (every t ∉ {χ₁ = 0}) | t²: cbφ(0)/(1+κ_L) > 0 | β₁ ≠ β₂: t² log(1/t), L = dbcφ(0); β₁ = β₂ = β: t², M = cbφ(0)C₊/2 + (1 − √(β/(1+β)))c²p(0)/2, > 0 computed (C₊ = 2/(1+β) numerically, referee), not proved |
| relu, b = 0 | t²: c²p(0)/2 > 0 | m_j ≡ 0, exact structural zero (Prop M4) | t²: (1 − q(0))c²p(0)/2, ≠ 0 iff a₁ ≠ √b₁ |
| 𝒮, b > 0 | t²: 4bcφ(0)Φ(g*/s) > 0 | t²: 2bcφ(0)Π/(1+κ_L) > 0 | β₁ ≠ β₂: t² log(1/t), L = 4dbcφ(0)Φ(g*/s) |
| 𝒮, b = 0 | t³: c³p′(g*) > 0 | t³ (computed ≠ 0, not proved) | β₁ ≠ β₂: t², dc²E[G log|ψ′(G)|]/s²; β₁ = β₂: coefficient 0, order unresolved |

E[G log|ψ′(G)|]/s² (computed): SiLU 1.0356, 1.1982, 1.0012, 0.7024, 0.4759 and GELU 1.8404, 1.7991, 1.0183, 0.8525,
1.0314 at s = 0.25, 0.5, 1, 1.5, 2.5. It is real-analytic in s > 0 (Lemma G; the log singularity is integrable,
which is all the domination needs), so it vanishes only on a discrete set of s.

**Verdict on T1c's "k_S = 3 OPEN" (C8):** PROVED in MM for sign at every η̂_W > 0, and for Adam and Lion under the
table's conditions. The frozen-readout Lion relu cell has k_S = ∞ wherever χ₀, …, χ_{k−1} < 0: an exact finite-n
identity, odd under the readout reflection v ↦ −v ∈ 𝒯 (Prop M4).

### 2.7 Numerics

**Expansion vs exact limit** (`asym.py`: exact limit by nested quadrature over (G, V), `limit.py`; c = s = y = 1).
Columns: predicted M; then m₂/t² − L log(1/t) at t = 0.1 / 0.03 / 0.01 / 0.003.

| case | L | M | 0.1 | 0.03 | 0.01 | 0.003 |
|---|---|---|---|---|---|---|
| relu sign b=1 | 0 | 0.598413 | 0.565692 | 0.588777 | 0.595220 | 0.597458 |
| relu sign b=0 | 0 | 0.199471 | 0.199139 | 0.199441 | 0.199468 | 0.199471 |
| SiLU sign b=1 | 0 | 0.160443 | 0.182676 | 0.167176 | 0.162693 | 0.161119 |
| GELU sign b=1 | 0 | 0.360785 | 0.382747 | 0.367512 | 0.363039 | 0.361462 |
| relu Lion b=1 | 0 | 0.366002 | 0.334014 | 0.357197 | 0.363077 | 0.365126 |
| relu Lion b=0 | 0 | 0 | 0 | 0 | 0 | 0 |
| SiLU Lion b=1 | 0 | 0.147196 | 0.158136 | 0.150435 | 0.148642 | 0.147637 |
| relu Adam(0,0.9) b=1 | 0.188973 | 0.682629 | 0.626377 | 0.666399 | 0.677403 | 0.681112 |
| relu Adam(0,0.9) b=0 | 0 | 0.199471 | 0.195335 | 0.198307 | 0.199090 | 0.199358 |
| SiLU Adam(0,0.9) b=1 | 0.075999 | 0.668561 | 0.632807 | 0.657915 | 0.665097 | 0.667589 |
| SiLU Adam(0,0.9) b=0 | 0 | 0.474248 | 0.473083 | 0.474417 | 0.474356 | 0.474286 |
| GELU Adam(0,0.9) b=1 | 0.170898 | 0.919303 | 0.868657 | 0.905590 | 0.915189 | 0.918272 |
| GELU Adam(0,0.9) b=0 | 0 | 0.482358 | 0.459797 | 0.475797 | 0.480195 | 0.481712 |
| relu Adam(0.9,0.999) b=1 | 0.010399 | 0.280403 | 0.271420 | 0.280575 | 0.281314 | 0.280953 |
| relu Adam(0.9,0.999) b=0 | 0 | 0.065814 | 0.065458 | 0.065738 | 0.065792 | 0.065807 |
| SiLU Adam(0.9,0.999) b=1 | 0.004182 | 0.112398 | 0.129140 | 0.119314 | 0.115148 | 0.113312 |
| SiLU Adam(0.9,0.999) b=0 | 0 | 0.026097 | 0.043219 | 0.031588 | 0.027961 | 0.026660 |
| relu Adam(0.5,0.5) b=1 | 0 | 0.350268 | 0.338565 | 0.349476 | 0.350801 | 0.350686 |

- Without the L log(1/t) subtraction, raw m₂/t² for relu Adam(0, 0.9) is 1.0615 / 1.3290 / 1.5477 / 1.7789:
  unbounded, as Prop L predicts.
- Third order for 𝒮 with b = 0 under sign: m₂/t³ = 0.2250 / 0.2252 / 0.2253 / 0.2253 (SiLU) against c³p′(g*) = 0.225257,
  and 0.2256 / 0.2260 / 0.2261 / 0.2260 (GELU) against 0.226088.

**Finite n** (`sim.py`: n × n matrix, shipped update formulas, n = 4000, t = 0.3, 6 seeds, mean ± se against the limit):

| case | finite n | limit |
|---|---|---|
| relu sign | 0.0305 ± 0.0022 | 0.0342 |
| SiLU sign | 0.0096 ± 0.0042 | 0.0144 |
| GELU sign | 0.0262 ± 0.0025 | 0.0286 |
| relu Lion | 0.0167 ± 0.0021 | 0.0206 |
| relu Adam(0.9, 0.999) | 0.0135 ± 0.0022 | 0.0172 |
| GELU Adam(0, 0.9) | 0.0616 ± 0.0022 | 0.0640 |
| SiLU Adam(0.9, 0.999) | 0.0048 ± 0.0039 | 0.0090 |

All 7 means are below the limit and the seeds are shared across rows (correlated errors), so this table is a sanity
check, not the evidence. The evidence is the row form (`rowsim.py`, exact in law), which converges to the limit: relu sign, t = 0.3 gives 0.03376 ± 0.00023 (n = 4·10³, 400 seeds), 0.03412 ± 0.00011
(4·10⁴), 0.03436 ± 0.00006 (4·10⁵) and 0.03424 ± 0.00005 (4·10⁶), against the limit 0.03421.

**Prop M3** (`ksteps.py`, n = 4·10⁶, 12 seeds, centred control variate), m_k/t² for k = 2, 3, 4:
- relu, prediction 0.4453 / 1.3359 / 2.6718:
  - t = 0.05: 0.4347 / 1.2882 / 2.5438 (± ≤ 0.002)
  - t = 0.02: 0.4414 / 1.3168 / 2.6207
- SiLU, prediction 0.1280 / 0.3840 / 0.7681:
  - t = 0.05: 0.1332 / 0.4054 / 0.8220
  - t = 0.02: 0.1300 / 0.3928 / 0.7888

The relative error shrinks linearly in t (relu k = 4: −4.8 % then −1.9 %; SiLU: +7.0 % then +2.7 %). Referee's exact
lattice integration (`ref_c/m3_exact.py`, relu, t = 0.001): 0.44509 / 1.33498 / 2.66935 against 0.44530 / 1.33589 /
2.67178.

**Prop M4** (`lion0.py`, relu, b = 0, t = 0.1, n = 4·10⁶, 8 seeds):
- Lion: m₂, m₃, m₄, m₆ = (1.8, 2.7, 3.6, 5.4)·10⁻⁵ with se (2.1, 3.2, 4.3, 6.4)·10⁻⁵, i.e. zero.
- Sign: 0.001285, 0.003821, 0.007601, 0.018787 against C(k,2)·c²p(0)t²/2 = 0.001270, 0.003810, 0.007619, 0.019048.

**T1c sim4** (`sim4cmp.py`: relu, s² = ½, dynamics c = E x_u = 0.3989, readout c₀ = E[1[x_u > 0]x(ξ)] = 0.2593, so
Thm M2 holds with the outer c replaced by c₀). m₂/t² at t = 0.25 / 0.5 / 1:
- Sign: exact limit 0.11999 / 0.10604 / 0.07839; T1c measured 0.124 / 0.107 / 0.077; M = 0.13263. At t = 0.01 and
  0.001 the limit is 0.13217 and 0.13259. The exact series is c₀[t²(b + c/(2s))φ(0) − 2t³(bc/s)φ(0)² + O(t⁴)]; the
  negative t³ term describes the shape only (on [0.25, 1] the higher terms matter: the t³ truncation gives 0.121 /
  0.109 / 0.086, referee). The local exponents 1.822 / 1.564 come from the exact closed form.
- Adam (0.9, 0.999): exact limit 0.06289 / 0.05179 / 0.03333; measured 0.069 / 0.054 / 0.034. L = 0.00270 and
  M = 0.06527. At t = 0.01 and 0.001 the limit is 0.07782 and 0.08394, against the expansion's 0.07769 and 0.08390.

## 3. Goal 3: ⟨y, dy⟩ with kinks in the backward path

### 3.1 Euler identity — PROVED (finite n, any program)

Let f_u(θ; y) be the output for example u as a function of the norm output y_u, all else fixed. If it is positively
homogeneous of degree p in y_u (f(sy) = s^p f(y), s > 0) and locally Lipschitz, then at every differentiability point
⟨y_u, dy_u⟩ = χ_u⟨y_u, ∇_y f_u⟩ = pχ_u f_u. *Proof:* differentiate s ↦ f(sy) at s = 1. Kink arguments are atomless
at finite n, so differentiability holds a.s. ∎
- **p = 1**: everything downstream of y is bias-free relu / leaky relu / abs / linear / residual sums within the
  y-branch, up to a linear readout. Then **k_S = 2 whatever the kinks** (B = 1; at B > 1 the same with Σ_uχ_uf_u and
  the loss). *Argument* (it does not use T1c's level-1 proof via the quotient scalar, which is not re-refereed):
  ⟨y, dy⟩/n = χf exactly at every n, so at θ_{k−1} the numerator is χ_{k−1}f_{k−1}. Apply Lemma 1.5(ii) to
  X_n(t) := (f_{k−1} − f₀)/t: it converges sequentially to −(k−1)sign(χ̊)Σ_pη̂_pE|∇_pf| (descent identity, T1c
  Prop 3.2), and to f̄_{k−1}(t)/t at fixed t (f̄₀ = 0). With χ̄_{k−1}(t) → χ̊ ≠ 0 the limit numerator is
  −(k−1)|χ̊|Σ_pη̂_pE|∇_pf|·t + o(t) ≠ 0, wherever ρ̄_k(t) exists (NA_t). This contains T1c C7's final-norm case.
- **p = 0**: every path from y meets a scale-invariant map (RMSNorm / LayerNorm) before anything else is added. Then
  ⟨y, dy⟩ ≡ 0 at every n: an exact structural zero, k_S = ∞, certified by the identity.
- **Pre-norm residual** (y read only by a 1-homogeneous branch g whose output joins the stream x_{l+1}):
  ⟨y, dy⟩ = ⟨g(y), dx_{l+1}⟩ exactly, the gradient of a virtual branch multiplier at 1. Under H_sym its init limit is 0
  (L1), and its c₁ must be computed with Thm K1. There is no sign guarantee.

### 3.2 Theorem K1 (level 1 with flip terms) — PROVED for FGR₁ cells

If the cell is FGR₁ (Def 4.0) with N_k(0) = 0, then N_k(t) = t c₁ + o(t) with

  c₁ = ∂_t E[Ψ(N, 0; s₀)] + Σ_j E[(pJ_j)(0−)H_{j,−}⁺ − (pJ_j)(0+)H_{j,+}⁻].

The first term is T1c C7's kink-free formula (E[T_yZ^{dy₀}] + E[Z^{y₀}T_{dy}] with T_{dy} the tangent at fixed
indicators). The second is the flip-surface term: T_{dy} read distributionally (∂_t1[κ + tT > 0] = δ(κ)T). Hence
ρ̄_k(t) = t c₁/D_* + o(t) wherever ρ̄_k(t) exists, with D_* the init norms. The statement is about ρ̄_k(t) (n → ∞
first), as in T1c Thm 4 level 1. *Proof:* Ψ(s_t) − Ψ(s₀) = Σ_jJ_jΔ_j + O(1[≥ 2 flips]); apply Thm A(a) to each term and
Taylor-expand EΨ(N, t; s₀) to first order. ∎

This closes T1c C7's OPEN case "kinks in the backward path" for FGR₁ cells. C7 itself states the kink-free formula only
for kink-free paths, so Example K below is no counterexample to C7: it shows that the formula does not extend to kinks,
as T1c anticipated.

### 3.3 Example K (worked, checked)

**Model.** y = RMSNorm(Wx) with W sign-trained (lr t/n) and x frozen iid N(0, 1); u = leaky_α(y + β) with β fixed;
f = n⁻¹Rᵀu, R ~ N(0, 1) sign-trained with lr tb, target 1. Statistic: ρ₂ = ⟨y, dy⟩/(n rms y rms dy).

**Rows.** They are iid (Y = h₀/s, R₀). For α > 0, sign(dh_i) = sign(χ₀)sign(R_i) a.s. in the limit (the projection
term y_i⟨y, dy⟩/n is O(n^{−½})). So h₁ = h₀ + tc·sign R₀ and R₁ = R₀ + tb·sign(Y + β). The kink of dy sits at
y = −β, where yRλ jumps by (1−α)(−β)R₀.

**Level-1 slope (Thm K1), c = η̂_W·E|x|:**

  ρ̄₂(t)/t → −[b(1+α)φ(β) + (c/s)√(2/π)(Φ(β) + αΦ(−β) − (1−α)βφ(β))]/√(Φ(β) + α²Φ(−β)).

The last term inside the parentheses is the flip-surface term (two-sided, density φ(β) at the surface).

**Relu (α = 0).** Dead coordinates have dy_i = 0 exactly, so dh_i = −y_i⟨y, dy⟩/(n rms): a CLT-scale scalar times
y_i, not an exact zero. Sign descent moves dead row i by tc·σ·sign(Y_i), with one global sign σ = sign⟨y₀, dy₀⟩ = ±1
w.p. ½ (T1b Thm 2.2 Gaussian split; conditional on σ the rows are iid, by the joint convergence there). Then
E[Y·shift] = tcσ·e(β) with e(β) := E[|Y|; Y < −β] (= φ(β) for β ≥ 0, = √(2/π) − φ(β) for β < 0), so
rms(h₁)/s = 1 + tcσe(β)/s + O(t²) moves the kink at first order: H_+ = (c/s)(sign R₀ + a) on the alive side, with
a := σβe(β). The dead side's H does not depend on R₀, so its flips contribute 0. Thm K1, per branch:

  ρ̄₂(t)/t → −[bφ(β) + (c/s)(√(2/π)Φ(β) − βφ(β)·k(a)/√(2π))]/√Φ(β),  k(a) := (1 − a)⁺ − (−1 − a)⁺.

So k(a) = 1 − a for |a| < 1 (always when β ≥ 0, since βφ(β) ≤ 0.242), 0 for a ≥ 1 and 2 for a ≤ −1 (both possible
for β ≲ −1.5). Both branches are nonzero for every β: for β < 0 every term is ≥ 0 and √(2/π)Φ(β) > 0; for β ≥ 0,
k ≤ 2 gives √(2/π)(Φ(β) − βφ(β)) > 0. So (LA) holds at k = 2 in law with no atom at 0.

**Consequence for T1c (NA₀).** In the limit decomposition G₀ = χ̊R·1[Y + β > 0]·x/s these rows have A = ∅, on which
NA₀(ii) as written imposes nothing. What fails is T1c Lemma 1.3(β) ("at finite n these entries are exact zeros"), hence
C1's "NA₀(ii): for B = 1 it is automatic once χ̊ ≠ 0" and the §6 table's B = 1 "automatic". T1c Thm 1's level-0
formulas then fail for any W feeding a norm followed by a kink (LayerNorm → relu): e.g. rms(ΔW) gains the dead rows.
Amendment: an A = ∅ row passes NA₀(ii) only if it is an exact finite-n zero (read identically); otherwise it counts as
a violation.

**Checks** (`kink.py`, ρ₂/t: Thm K1 slope; exact limit by quadrature with the σ·sign(Y) dead shift, at t = 0.002 and
t = 0.2; row form at n = 10⁶, t = 0.2, 24 seeds split by the realised σ, with the σ-correlated CLT term
χ₁⟨y₀, R₀λ(y₀ + β)⟩/n² subtracted):

| (β, α, b) | σ | Thm K1 | kink-free | exact, t = 0.002 | exact, t = 0.2 | n = 10⁶, t = 0.2 (seeds) |
|---|---|---|---|---|---|---|
| (−1, 0.1, 0) | | −0.71733 | −0.37815 | −0.71733 | −0.70551 | −0.70515 ± 0.00043 (24) |
| (−1, 0.1, 1) | | −1.36853 | −1.02934 | −1.36767 | −1.24072 | −1.24050 ± 0.00045 (24) |
| (1, 0.1, 1) | | −0.73329 | −0.88430 | −0.73367 | −0.74765 | −0.74802 ± 0.00026 (24) |
| (2, 0, 0) | +1 | −0.59832 | −0.62934 | −0.59828 | −0.58785 | −0.58849 ± 0.00044 (6) |
| | −1 | −0.59081 | | −0.59083 | −0.58616 | −0.58611 ± 0.00027 (18) |
| (0.5, 0, 1) | +1 | −0.89724 | −0.95276 | −0.89693 | −0.84050 | −0.84108 ± 0.00031 (8) |
| | −1 | −0.87352 | | −0.87400 | −0.89403 | −0.89389 ± 0.00033 (16) |
| (−1, 0, 0) | +1 | −0.55444 | −0.25358 | −0.55380 | −0.48703 | −0.48799 ± 0.00073 (7) |
| | −1 | −0.33945 | | −0.33981 | −0.37604 | −0.37633 ± 0.00039 (17) |
| (−1, 0, 1) | +1 | −1.16193 | −0.86106 | −1.16023 | −0.95593 | −0.95767 ± 0.00065 (7) |
| | −1 | −0.94693 | | −0.94778 | −1.00328 | −1.00293 ± 0.00047 (17) |
| (−2, 0, 0) | +1 (a ≤ −1) | −0.55179 | −0.09602 | −0.55052 | −0.42161 | −0.42580 ± 0.00280 (8) |
| | −1 (a ≥ 1) | −0.09602 | | −0.09605 | −0.10023 | −0.10202 ± 0.00073 (16) |

The β = −1, α = 0 rows reproduce the referee's independent exact limits (`ref_c/kink_ref.py`: −0.55380 / −0.33981,
−1.16023 / −0.94778 at t = 0.002; −0.48703 / −0.37604, −0.95593 / −1.00328 at t = 0.2). The (−2, 0, 0) branches test
both saturated cases of k(a); on σ = −1 the flip term vanishes and the kink-free value is exact. Finite-n gaps are
≤ 2.5 se (`kink_n.py`, (−1, 0, 1) at n = 4·10⁶: −0.95674 ± 0.00032 / −1.00342 ± 0.00032).

The kink-free formula is off by a factor 1.9 at (β, α) = (−1, 0.1). This is not a bound: the ratio
(Φ + αΦ(−β) − (1−α)βφ)/(Φ + αΦ(−β)) is 1.897 / 2.092 / 1.807 at α = 0.1 and 2.434 / 3.526 / 4.287 at α = 0.01, for
β = −1 / −1.5 / −2 (referee), unbounded as α → 0, β → −∞. Here the flip term changes the coefficient, not its sign
(Φ(β) − βφ(β) > 0). A zero created or removed by the flip term needs other constants; none is claimed.

## 4. Goal 4: the level-2 certificate

### 4.0 Definition (FGR₁ cell)

A cell S at step k is **FGR₁** if on (0, t₁) its limit numerator is N_k(t) = E[Ψ(N, t; s_t)] with N a random vector
independent of t, s_t moving indicators 1[X_j + tH_j > 0] each satisfying Thm A(a), Ψ bounded and C¹ in t for each
indicator pattern with derivative ≤ K(Y), P(two flips) = o(t), and normaliser D_k(t) → D_* > 0. Any optimizer: a
step-l update enters N with a factor t, so Adam's ratio terms (O(t log t) in mean, Prop L) are o(t) here. Example K
is FGR₁ for α > 0, and per branch (conditional on σ) for α = 0.

### 4.1 Definition (FGR₂ cell)

A cell S at step k is **FGR₂** (finite Gaussian representation, order 2) under sign or Lion if:
- on (0, t₁) its limit numerator is N_k(t) = E[Ψ(N, t; s_t)], where N is a random vector independent of t;
- the normaliser D_k(t) → D_* > 0 (full factors), or D_k(t)/t → D′_* > 0 (trained parts);
- N, Ψ and the moving indicators satisfy Thm J2's hypotheses (one indicator per init kink argument).

MM's mean-type cell at k = 3 is FGR₂ under sign and Lion (N = (G, V), moving indicators on V and on G or G − g*). Under
Adam no general class is defined: the certificate below is proved for MM's cell itself, by Thm M2.

**Certificate (level 2).** Applies when level 1 vanishes identically: c₁ = 0, for example by parity (T1c Prop 3.3).
- Sign / Lion: compute c₂ := ½∂_t²EΨ(N, 0; s₀) + Σ_jΛ₂^{(j)} + Σ_{i<j}C_ij.
- Adam, MM only: compute (L, M) of Thm M2.

Every ingredient is an init-law quantity:
- second-order tangents at fixed indicators (T1c's tangent recursion to second order);
- one-sided surface densities p_j(0|·) of the init kink arguments, and the jumps J_j and tangents H_j at the init
  surfaces {κ_j⁰ = 0};
- normal derivatives ∂ₓ(p_jJ_jH_j²);
- corner densities p_ij(0, 0);
- for Adam, d = a₂ − b₂ and the constants C₊ and FP.

For Gaussian N all of these are Gaussian integrals over hyperplanes and their intersections.

### 4.2 Theorem C2 (soundness) — PROVED

For an FGR₂ cell under sign / Lion, or MM's mean-type cell under Adam, with c₁ = 0:
- (i) N_k(t) = c₂t² + o(t²) (sign / Lion), resp. L t² log(1/t) + M t² + o(t²) (Adam, MM).
- (ii) If c₂ ≠ 0 (resp. L ≠ 0, or L = 0 ≠ M), there is t₀ > 0 with ρ̄_k(t) ≠ 0 for every t ∈ (0, t₀). Where ρ̄_k(t)
  exists (NA_t), (LA) therefore holds at step k for every t ∈ (0, t₀) with a deterministic limit.
- (iii) The certificate is one-way: c₂ = 0 decides nothing (MM, sign, 𝒮, b = 0: c₂ = 0 but m₂ ~ c³p′(g*)t³ ≠ 0).

*Proof.*
- (i) For sign and Lion, Thm J2 applies. For Adam in MM, this is Thm M2.
- (ii) The leading term dominates the remainder for t < t₀, so N_k(t) ≠ 0, and ρ̄_k(t) = N_k(t)/D_k(t) with
  D_k(t) → D_* > 0 (or D′_*t).
- (iii) Thm M1. ∎

*Necessity of the hypotheses* (each shown failing without it):
- Density at the surfaces: an atom of a kink argument (NA₀(i)) makes the flip term O(1).
- Bounded kernels: β₂ > 0 unless β₁ = 0 (T1c §2.3).
- For Adam, the log term: dropping it (treating Adam like sign) mispredicts M by an unbounded amount (raw m₂/t²
  diverges, §2.7).
- Deterministic sign of every χ_l (t < t_χ): at a root of χ₁, m₂ is in law (finite-n sign of a CLT scalar).

### 4.3 What remains OPEN, and the precise obstruction

FGR₂ for general multi-layer trained programs. At fixed t the TP limit is E[Ψ(N, t)] with N = Σ(t)^{−½}Ẑ fixed,
where Σ(t) is the Gram of the MatMul inputs. But Σ(0) is singular, because step copies coincide at t = 0. The
Cholesky pivot of Ẑ^{W₀x_t} against Ẑ^{W₀x₀} is t·√S(t), with S(t) the Schur complement of the tangent δx_t against x₀:
- If S(0) > 0 (the tangent has a component orthogonal to the old input), √S is as smooth as S and the induction over
  instructions goes through, with Ż coefficients expanded by Gaussian IBP.
- If S(0) = 0 (tangent ∝ old input, or a flip-supported tangent as in Ex 4.6), √S(t) ~ √t and half-integer orders
  enter the base. The Ż coefficients then need IBP against a singular Σ(0).

A theorem would need "nondegenerate tangent Gram at every MatMul" (checkable from the init law) plus that
bookkeeping. Not done here.

Also open:
- An Adam FGR₂ class beyond MM. Thm M2's proof uses, beyond the step-2 structure sign(A)q(B/A) with
  B/A = r_χλ_Vλ_σ: (a) independence of the readout-driven and self-driven crossing variables (V ⊥ G), for the R-bound
  on the cross term; (b) E[sign A] = 0 at every t, which gives E[Q] = E[sign A(q(λ) − 1)]; and an MM-specific M
  (Π, φ(0), the relu D-term). A general class would require (a), (b) and give M as the sum of Prop L's constant terms
  (FP_Y, C_{sign H}, −2dHp log|H|), Lemma L2's PV term, Thm A for relu layers, and the r_χ contribution. Not done.
- Adam with several crossing factors, or B > 1.
- Adam at k ≥ 4: longer histories, whose log coefficients are presumably Σ_l ∂_lQ at constant histories.
- B > 1 with relu columns (curved surfaces, T1c §4.6).
- Nonvanishing of the t³ coefficient for Lion, 𝒮, b = 0.

## 5. Engine and T1c table consequences

- **Mean-type cell, sign-type row** (T1c §6.2): "k_S = 3 OPEN" becomes:
  - MM: k_S = 3 PROVED, order t² (sign, Lion with a trained readout) or t² log(1/t) (Adam, β₁ ≠ β₂, trained
    readout). Certificate: M (or L) of Thm M2, from init-law constants.
  - Lion + relu + frozen readout: k_S = ∞, a sound structural-zero rule (Prop M4), valid only for Lion when every
    gradient of each unit is a nonnegative multiple of one fixed vector.
  - Deep nets: level-2 certificate for sign / Lion FGR₂ cells; Adam outside MM and everything else "undetermined".
- **Sign-type jets are not Taylor jets of the SGD kind:** the coefficients contain flip-surface densities, and Adam
  adds a log. Never use a sign-type level-1 zero as a k_S = ∞ certificate (MM: c₁ ≡ 0 but m₂ ≠ 0).
- **⟨y, dy⟩:** first run the homogeneity test on the graph downstream of y. p = 1 gives k_S = 2; p = 0 gives an
  exact zero (k_S = ∞, structural). Otherwise use the c₁ certificate *with* flip terms (Thm K1); C7's kink-free
  formula is valid only on kink-free paths, as T1c states.
- **Relu (any activation with a zero-gradient region) acting coordinatewise right after a norm** makes the dead rows' step-1 update a CLT-scale nonzero
  (projection term), so the layer's step-1 update is in law and T1c's level-0 formulas do not apply to it. The engine's
  NA₀(ii) check must accept an A = ∅ row only when it is an exact finite-n zero; the level-1 slope is a two-point law
  (Example K).

## 6. Scripts (`scripts/round2/c/`)

- `limit.py`: exact MM limit m₂(t) by nested quadrature (sign / Lion / Adam; relu / SiLU / GELU).
- `asym.py`: Thm M2's L, M (C₊ by quadrature, E[G log|ψ′|]) against `limit.py` at small t.
- `sim.py`: n × n network, shipped update formulas.
- `rowsim.py`: row form, exact in law.
- `ksteps.py`: Prop M3.
- `lion0.py`: Prop M4.
- `sim4cmp.py`: T1c sim4 configuration.
- `glog.py`: E[G log|ψ′(G)|]/s².
- `kink.py`: Example K (exact limit with the σ·sign(Y) dead shift, Thm K1 slopes per branch, kink-free slopes,
  n = 10⁶ row form split by realised σ).
- `kink_n.py`: Example K finite-n gap at n = 10⁶ and 4·10⁶ for one (β, b).

## 7. Changes after referee

Referee report: `referee/C_jet2_referee.md` (scripts `scripts/round2/ref_c/`). All MUST-FIX items accepted.
- **T1c C7 (MUST-FIX 1).** Withdrawn: "the kink-free formula of T1c C7 is wrong". C7 states it only for kink-free
  paths and lists kinks as OPEN; Thm K1 closes that case for FGR₁ cells (now defined, Def 4.0). "Up to 1.9" replaced
  by "1.9 in this example", with the referee's ratios showing it is unbounded (§0 row 3, §3.2, §3.3, §5).
- **Example K, α = 0 (MUST-FIX 2).** The dead-row shift is tcσ·sign(Y), not a uniform tc·sd; the old formula held only
  for β ≥ 0 (sd = −σ). New per-branch formula with e(β) and k(a), including the saturated cases |a| ≥ 1 (§3.3).
  `kink.py` rewritten to compute exactly these (exact limit with the true shift, per-branch Thm K1, finite-n split by
  the realised σ with the σ-correlated CLT term subtracted); it reproduces the referee's β = −1 numbers. It also fixes
  an O(t²) error of the old exact code (dead rows got a spurious (tb)²/2 in E[R₁²]), which changed the old table's
  t = 0.2 value −0.89291 to −0.89403; slopes were unaffected. New `kink_n.py`.
- **Prop M4 (MUST-FIX 3).** Restated as an exact finite-n identity on {χ_l < 0}, so k_S = ∞ on that whole t-set, and
  explained by the readout reflection v ↦ −v ∈ 𝒯 (F-exact oddness, T2 Q4). "Not a T2 law symmetry" dropped (§0, §2.5,
  §2.6, §5).
- **Thm C2 for Adam (MUST-FIX 4).** Restricted to MM's mean-type cell. The hypotheses a general class needs (V ⊥ G,
  E[sign A] ≡ 0, general M) are listed as OPEN in §4.3. Def 4.1 is now sign / Lion only.
- **SHOULD-FIX, all accepted:** "sign / Lion never produce logs" → "no logs through order t² under J2", with the
  Z₁Z₂ and Lion product-kink t² log(1/t) exceptions (§0, §1.6); J2 scope (one indicator per init kink argument;
  multi-step cells via Prop M3 in MM only); the + side non-transversal term is t²E[g·min(∂_tH_+, 0); H_+(0+) = 0];
  NA₀ finding reframed against T1c Lemma 1.3(β), C1 and the §6 table, with the amendment (§3.3); Euler p = 1 argument
  written out without T1c's not-re-refereed quotient-scalar proof (§3.1); β₁ = β₂ entries marked computed, and the
  𝒮, b = 0, β₁ = β₂ order marked unresolved (§2.6); Prop L domination bound corrected; §2.7 finite-n table demoted to
  a sanity check; "negative t³ term" now describes the shape only.

