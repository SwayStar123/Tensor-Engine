# Design A: an exact symbolic decider stack for Gaussian moments (research only; nothing run beyond grep/wc/python on claims.json)

Labels: QUOTED (path:line), PROVED (argument given, checked by hand, NOT by Lean), CONJECTURE. Sizes marked "measured" are `wc -l`.

## 0. Verdict (read this first)

| Question | Answer |
|---|---|
| Can a once-proved exact calculus turn the *scalar Gaussian-moment* claims into computed queries? | Yes, for the closed-form / piecewise-homogeneous / even-odd-reflection class (relu, abs, leaky, silu/gelu abs-mean, truncated means, sign/orthant). The value AND its parametric dependence (all v, all s) are decided, because the normal form is symbolic in v. PROVED on 7 real claims (section 4). |
| Does it replace the Gaussian-quadrature bracket claims (tanh, sigmoid, gelu^2, readout brackets)? | No, not exactly. A non-homogeneous transcendental integrand (tanh^2, gelu'^2) has no closed form. Exact stack returns "no normal form"; the answer falls to the existing certified quadrature (Core/Gauss.lean) over a BOX. Uniformity over unbounded v needs one monotone-in-scale lemma plus one box (section 5). |
| How many hand-written claims become queries? | MEASURED (python over claims.json): 1421 claims; 118 mention `gaussianReal`, 434 `∫`, 108 `MemLp`, 119 `IndepFun`. Only **16** match the scalar pattern `∫ _, _ ∂(gaussianReal 0 _)` with no Ω / iIndepFun; 43 claims carry `consts`, of which about 17 are Gaussian-moment constants (act_relu_forward, abs_forward, leaky, tanh/silu/gelu/relu6/sin_lower, abs_mean, backward_lower, gelu_backward_lower, mlp_init_forward/backward, gaussian_layer_kurtosis, readout brackets); the other ~26 are NS-polynomial bands, SDE, gate levels (out of scope). Honest size of the win: ~15-30 claims become queries today, plus every FUTURE activation / pair kernel for free. Hundreds of claims is not what this stack delivers: most `∫`/`IndepFun` claims are structural (G5, D1, A1, R1) and the calculus does not touch them. |
| Size | CONJECTURE: ~1.4k Lean core + ~4.6k proof lines (precedent: Gauss stack measured 792 core / 2484 proof, section 7). |

## 1. The calculus

### 1.1 Syntax (term language, in `Core/Moment/Term.lean`)

```
Var   : Gaussian atoms z_1..z_n, jointly centred Gaussian with covariance Σ (symbolic entries Σ_ij : Param)
Scal  := Q | Param v | Scal+Scal | Scal*Scal | sqrt Scal | pi | arcsin Scal | exp Scal | Φ(Scal) | φ(Scal)
Fn    := poly(z)                         -- polynomials, Q[Scal][z]
       | ind(ℓ(z) > c)                   -- half-line indicators, ℓ linear in z
       | |ℓ(z)|, relu(ℓ), leaky_s(ℓ)    -- piecewise-poly sugar over ind: relu(u)=u·ind(u>0)
       | erf/Φ(ℓ(z)), sign(ℓ(z))        -- atoms with known reflection pair
       | exp(ℓ(z))                       -- exp-affine (real mgf), and exp(i ℓ(z)) for cos/sin
       | Fn*Fn | Fn+Fn | Fn∘(c·) | D Fn -- D = symbolic derivative (Stein/Price)
Query := E[Fn] | E[Fn] ≤ / = Scal-expression
```
The Core's `Instr` (Core/Program.lean:9-26: rat pi param var add sub mul neg sq inv sqrt exp tanh erf sin softplus) is already a straight-line program over this atom set; I reuse it as the carrier of `Fn` and ADD only: `ind`, `abs`, and a multi-variable `var i`. (QUOTED Core/Program.lean:9)

### 1.2 Semantics
`⟦E[f]⟧_Σ = ∫ f dN(0,Σ)` (Mathlib `gaussianReal` for n=1, `Measure.pi`/`HasGaussianLaw` for n>1 after the Cholesky pushforward `z = L ξ`, one lemma). A claim stated over an abstract Ω with `HasLaw Z (gaussianReal 0 1)`, `IndepFun` reduces to the canonical space by `HasLaw.integral_comp` (as used already, Proofs/SignLaws/Arcsine.lean:~25 `arcsine_sign_integral_prod`, QUOTED). This bridge is proved once, generically.

### 1.3 Rewriting steps (each = one soundness lemma, each already half-present in the repo)

| Step | Statement | Existing Lean evidence |
|---|---|---|
| R1 scale | `E f(z), z~N(0,v)` = `E f(√v ξ)`, ξ~N(0,1); homogeneity degree d of f gives `v^{d/2}·E f(ξ)` | `gaussianReal_map_const_mul` (used in relu_shift_tail_lower proof, Generated/Coefficients.lean:77 doc) |
| R2 Wick | `E ∏ z_i = Σ_{pairings} ∏ Σ_ij`; polynomial case closes | no Isserlis in repo (CONJECTURE: grep `Isserlis` empty) ; derivable from R4 by induction |
| R3 half-line/orthant table | `E z^k ind(z>0)` = `v^{k/2}(k-1)!!·{1/2 (k even), 1/√(2π) (k odd)}`; truncated `E z ind(a<z<b) = v(p(a)-p(b))`; orthant `P(z1>0,z2>0) = 1/4 + arcsin ρ/(2π)` | arcsine/orthant proved: Proofs/SignLaws/Arcsine.lean (378 lines, measured), `integral_sq_gaussianReal_zero`, `Updates.integral_abs_gaussianReal` (Proofs/Updates.lean) |
| R4 Stein | `E z_i F(z) = Σ_j Σ_ij E ∂_j F(z)` (needs growth premise, a decidable syntactic check: polynomial/Lipschitz growth) | claim `gaussian_stein` Generated/Programs.lean:76 IS this lemma (QUOTED): it becomes a *rule*, not a query |
| R5 Price/Mehler | `∂_ρ E f(z1)g(z2) = E f'(z1) g'(z2)` ; Hermite expansion `E h_m(z1)h_n(z2) = δ_mn n! ρ^n` | repo has only the sign case; relu/abs pair kernels = CONJECTURE new |
| R6 reflection/symmetry | `E f(z) = E (f(z)+f(-z))/2`; pointwise pair identities (`σ(z)+σ(-z)=1`, `|silu z|+|silu(-z)|=|z|`, `relu z² + relu(-z)² = z²`) | used as the *proof* of act_abs_mean and act_relu_forward today |
| R7 exp-affine / CF | `E exp(bz)=exp(b²v/2)`, `E e^{iaz}=e^{-a²v/2}` | `integral_exp_mul_pdf` (Proofs/Core/Gauss.lean:93) real b only; imaginary b = new |

### 1.4 Normal form
Ring `NF = Q[v^{1/2}, π^{-1/2}, arcsin ρ, √(1−ρ²), exp(Q·v), Φ-values]` (monomials in the Param atoms with rational coefficients; atoms are algebraically independent EXCEPT √ and π-powers which are normalised by exponent reduction). Decision = Q-linear-combination comparison of monomials after exponent normalisation: `NF` equality is *decidable by kernel*, `decide +kernel` on a `Rat`-coefficient `HashMap`-free assoc list (no native_decide). Independence of `π`, `arcsin ρ`, `exp(c v)` over Q is NOT needed for soundness of an equality check that succeeds (we check syntactic equality of normal forms: sound by construction); incompleteness (two equal values with different NFs) is allowed and reported as "undecided".

### 1.5 Decision procedure
`decide(claim) := normalise(E[Fn]) ; match goal : eq => NF equal ; le => NF difference has all-nonnegative "sign-pattern" (each monomial coefficient ≥0 given Params ≥ 0 and atom positivity facts: exp>0, √≥0, π>0)`. Failure returns `Undecided(first stuck subterm)`.

### 1.6 Soundness theorem statements
```
theorem normalise_sound  (t : Fn) (Σ) (h : Valid t Σ) : ⟦E t⟧_Σ = evalNF (normalise t Σ)
theorem decide_eq_sound  : decideEq t nf = true → Valid t Σ → ⟦E t⟧_Σ = evalNF nf
theorem decide_le_sound  : decideLe t nf = true → Valid t Σ → ⟦E t⟧_Σ ≤ evalNF nf
```
`Valid` is a decidable syntactic predicate (integrability by growth class: poly ≤ P, exp-affine needs Gaussian mgf finiteness, i.e. always; products of exp-affine need ΣΣ-bounded exponent: checked by the existing `Grow` analysis in Core/Gauss.lean:60-80). Each of R1-R7 is one lemma feeding `normalise_sound` by induction on `t` (`normalise` is a rewrite *strategy* in Lean, proved sound step by step, not a search in Python).

## 2. Connecting a claim's Lean statement to the decider (reflection)

1. Per primitive, ONCE: `denote_relu : Ops.relu x = Fn.denote (.relu (.var 0)) [x]` (~10-15 lines each; the Ops layer is already total functions on ℝ, proofs `relu_real`, `absAct_real`, `leakyRelu_real` exist, Proofs/ElementwiseClaims.lean:52-68, QUOTED). This is the only per-activation Lean: the engine's primitive rule adds an Fn expression; a new activation = one row of this table, not a theorem about its moments.
2. The generated claim becomes `theorem X : ⟦E (relu²)⟧_{v} = v * (1/2) := by decide_moment` where `decide_moment` is a thin tactic: `refine decide_eq_sound _ _ ?_ ?_; decide +kernel`. The generator (`python -m tensor_engine.claims --write`) emits the *statement* (as today) and the one-line proof; the constant `1/2` is no longer a field `consts`, the generator asks the core library (`tensor_engine/core.py` entry `moment_nf(term)`) for it.
3. Constants in the statement: the engine's rule `Rule` obtains `k = nf_to_rat(E[term]/v^{d/2})` from the same compiled core function the Lean statement was checked against → no twin (same Lean function compiled into the native lib, per CLAUDE.md "Verified core, single source").

## 3. Coverage map (MEASURED classification of what this stack does to the Gaussian claims)

| Class | Example claims | Stack | Notes |
|---|---|---|---|
| homogeneous activation second/first moments | act_relu_forward, act_abs_forward, act_leaky_relu_forward (Elementwise.lean:32,115), act_homogeneous_mean | exact, all v, all s | R1+R3 |
| reflection identities | act_abs_mean (ActLower.lean:201), act_homogeneous_mean (1) | exact | R6 + R3 |
| truncated/ tail | relu_shift_tail_lower (Coefficients.lean:77) | exact identity + one sign fact | R3 truncated |
| sign / orthant / arcsine | sign_product_arcsine (SignLaws.lean:12) | table row (already proved by hand) | R3 orthant |
| Stein | gaussian_stein (Programs.lean:76) | is rule R4 | stays proved once |
| exp-trig | act_sin_lower (ActLower.lean:187) | value exact; inequality needs 1 Taylor lemma | R7 |
| tanh/sigmoid/gelu² brackets | act_tanh_lower (ActLower.lean:19), act_gaussian_brackets (ActLower.lean:222) | NOT closed form → certified quadrature on a box | section 5 |
| 2-D nested readout | smooth_readout_bracket_gelu/silu (Coefficients.lean:143) | NOT: ∀ c∈ℝ; box quadrature only | section 5 |
| structural (IndepFun, HasLaw, rank-one conditioning, CLT, TP master theorem, sign_update_coherence) | gaussian_conditioning_rank_one, netsor_master_theorem, trained_* | out of scope (G5/A1/R1) | not a moment evaluation |
| distribution-free (Jensen, Hölder, Cauchy–Schwarz parts) | act_homogeneous_mean (2),(3), act_tanh_lower (1) | out (D1: a separate inequality-schema decider) | |

## 4. Worked derivations of existing claims (my derivations; PROVED by hand, not Lean-checked)

**W1. act_relu_forward** (Generated/Elementwise.lean:32). Claim: `∫ relu(z)² ∂N(0,v) = v·(1/2)`; constant `second_moment = 1/2`.
Steps: reflect `relu z = z·ind(z>0)` (denote_relu); square: `z²·ind(z>0)` (ind²=ind, pointwise, one rule); R1 (degree 2): `v·E ξ²ind(ξ>0)`; R3 table k=2 even: `(2-1)!!·1/2 = 1/2`. NF = `1/2 · v`. Compare: matches `1/2`. Quantifier ∀ v:NNReal is free (v is a symbol; v=0 handled since R1's `√v ξ` map is a Dirac pushforward, one sublemma). Decided, uniform. 

**W2. act_leaky_relu_forward** (Elementwise.lean:115). Claim: `E leaky_s(z)² = v(1/2 + (1/2)s²)`. `leaky_s(u)=u·ind(u>0)+s·u·ind(u<0)`; square (cross term has ind(>0)·ind(<0)=0, pointwise rule): `z²ind(z>0)+s²z²ind(z<0)`; R3 + symmetry `ind(z<0)` = `ind(-z>0)` with even k: `v/2 + s²v/2`. NF over `Q[s][v]`: coefficients (1/2, 1/2) = the two `consts`. Quantified over every real s: yes, s is a Param in NF.

**W3. act_abs_mean** (ActLower.lean:201). Claim `E|silu z| = (E|z|)·(1/2)` and gelu likewise, constant `abs_ratio=1/2`. Steps: R6 symmetrise `E|silu z| = E (|silu z|+|silu(-z)|)/2`; the Fn pair rule for `act(z)=z·s(z)` with atom reflection `s(z)+s(-z)=1` (σ and Φ each one entry in the atom-reflection table, `s≥0` known): `|silu z|+|silu(-z)| = |z|(s(z)+s(-z))=|z|`; hence `E|silu| = E|z|/2`. Then R3: `E|z| = √(2v/π)` (QUOTED claim text: `2√(v/(2π))`). NF `√2·π^{-1/2}·v^{1/2}/2`. Matches `1/2` ratio and the `√(v/(2π))` closed form that the claim text states.

**W4. relu_shift_tail_lower** (Coefficients.lean:77). Claim: `L(1-Φ(L/√v)) ≤ E min(L, max(a,0))`, a~N(0,v). Steps: `min(L,max(a,0)) = a·ind(0<a<L) + L·ind(a≥L)` (piecewise pointwise rule); R3 truncated moment (itself R4 Stein with F=ind, i.e. density derivative): `E a ind(0<a<L) = √v(φ(0)−φ(L/√v))`, `E L ind(a≥L) = L(1−Φ(L/√v))`. NF of RHS − LHS = `√v(φ(0)−φ(L/√v)) = √v(1/√(2π))(1 − exp(−L²/(2v)))`; sign pattern: `√v≥0, π^{-1/2}>0, 1−exp(−x)≥0` for `x=L²/2v ≥ 0` (one fact: exp ≤ 1 on ≤0; decidable by the NF positivity table). For all v>0, L≥0: uniform because the identity is symbolic and the sign check is syntactic. The existing proof uses an ad-hoc indicator minorant; here equality is derived, not guessed.

**W5. sign_product_arcsine** (SignLaws.lean:12). Claim `E sign(Z1)sign(ρZ1+√(1−ρ²)Z2) = (2/π)arcsin ρ`, orthant prob `1/4+arcsin ρ/(2π)`. Steps: reflect sign into `2ind(>0)−1`; the pair `(Z1,Y)` is N(0,[[1,ρ],[ρ,1]]); R3 orthant row `P(z1>0,z2>0)=1/4+arcsin ρ/(2π)` (this row IS what Arcsine.lean currently proves by hand, 378 lines measured, once, as the soundness lemma of the row); expand `E(2I1−1)(2I2−1)=4P11−2P1−2P2+1 = 4(1/4+a/(2π))−1−1+1 ... = 2a/π` using `P1=P2=1/2`: NF `2·π^{-1}·arcsin ρ`. Matches. Other correlated kernels (relu×relu arc-cosine, abs×abs, `E relu(z1)relu(z2)=(√(1−ρ²)+ρ(π/2+arcsin ρ))/(2π)` in unit variance) are one Price step: differentiate `∂_ρ E rr = E ind(z1>0)ind(z2>0)` (R5) and integrate the table row in ρ: CONJECTURE (new Lean: Price's theorem proof, ~600 lines).

**W6. act_sin_lower** (ActLower.lean:187). Value: `sin²=(1−cos 2z)/2`; R7 with imaginary exponent `E cos(2z)=exp(−2v)`: NF `(1−exp(−2v))/2` (matches the claim text's "(1 - e^{-2v})/2", QUOTED). Statement `l·v ≤ E + l²v²` for v≥0, l∈[0,1]: NF difference `(1−e^{−2v})/2 + l²v² − lv`. Not a sign-pattern of NF monomials: needs `e^{−x} ≤ 1−x+x²/2` (x≥0). Class: one **Taylor-alternation lemma schema for exp** (one soundness lemma, decide the polynomial remainder). Candidly: equality part decided; the inequality is a pointwise *real* exp inequality, decided by that schema, not by Gaussian moments. Quantifier ∀ l ∈[0,1] ∀ v≥0: schema is uniform (algebraic in x=2lv). 

**W7. act_gaussian_moments / act_relu6_lower** partial: relu6 = relu(z)−relu(z−6): `E relu6² = Σ` of three truncated/shifted moments: R3 + R4: `E relu(z−6)²` uses Φ(−6/√v), φ(6/√v) atoms. NF contains Φ(c/√v), φ(c/√v) atoms. Bound `E ≥ lv/2 − l²v²/48` (constants `linear_coef=1/2, quartic_coef=1/48`) becomes an inequality between an NF containing non-algebraic atoms and a polynomial in v: needs monotone/interval facts on Φ → falls to quadrature box for the compact part and a tail argument for large v (section 5). Candidly NOT closed by NF alone.

## 5. What it cannot do; what certified quadrature adds

| Statement | Exact stack | Box quadrature (Core/Gauss.lean) |
|---|---|---|
| `E tanh(z)² ≥ v/(1+3v)` ∀ v≥0 (ActLower.lean:19, QUOTED `act_tanh_lower`) | no closed form for E tanh² | checks `lo ≤ E ≤ hi` per box `[a,b]` of v (parameters in a box, QUOTED Gauss.lean header "every parameter in a box"); finite boxes only |
| uniform in v ∈ [0,∞) | no | **NOT given**: a computation decides a value / finite box, not an unbounded axis (compute_not_prove (U)). Candid recipe (CONJECTURE, new lemmas): (a) lemma `scale-monotone`: f even, increasing on [0,∞) ⇒ v ↦ E f(√v ξ) nondecreasing (coupling ξ fixed, pointwise monotone: one short Lean lemma, mechanisable by checking `f' ≥ 0` on [0,∞) via the existing jet); (b) one box `[B0,B]` and the tail `v≥B` use monotonicity: `E(v) ≥ E(B)` against `RHS(v)=v/(1+3v) ≤ 1/3` (monotone, bounded: decidable rational function) with `E tanh²(ξ)≈0.394` (value quoted in ActLower.lean:222 docstring) `>1/3`. (c) near 0 both sides vanish: quadrature interval touches 0 (lo ≤ E fails by rounding slack); fix by dividing by v: `E ξ²(tanh(√v ξ)/(√v ξ))²` is analytic; Core jets (IJ) support Taylor enclosures but `tanh u/u` at 0 is a removable singularity not in `Instr` (new `Instr.sinc`-style slot, ~100 lines). |
| `smooth_readout_bracket_gelu` ∀c∈ℝ, σ,τ≥0 (Coefficients.lean:143) | no | 2-D nested integral over a box of (c,σ,τ): needs an iterated-cell product rule (new, Fubini in Lean, ~500 lines) ; the doc says the shipped certificate uses it "only on its eta ≤ 10 box" ⇒ box statement is what the consumer needs, the ∀ form is stronger than use (finding) |
| `MemLp`, `IndepFun`, `HasLaw` structural claims, CLT limits, optimizer recursions | no | no |
| distribution-free inequalities `(E z²)³ ≤ (E|z|)²E z⁴` | no (D1) | no |
| non-left-invariant / non-Gaussian weights | `Opaque` refusal | — |

Failure modes are explicit: `Undecided(term)` is returned (never a silent fallback); the engine then reports the coefficient "uncertified/undetermined" per CLAUDE.md.

## 6. Engine integration and deletions

Runtime: `tensor_engine/core.py` exports `moment_nf(term_bytes) -> (tier, rational coefficients, atoms)` and `moment_le(term, nf)`. Primitive rules (`primitives/act.py`) carry an `Fn` term (data, replaces constants.py's scalar tables); `claimed_second_moment`, `act_rms`, `act_abs_mean` etc. call the core. The claim's `consts` field and its Python `evaluator` disappear (43 `consts` claims; ~17 Gaussian-moment ones: act_*, mlp_init_*, gaussian_layer_kurtosis, readout brackets). The `{k_second_moment}` placeholder in `lean` becomes the NF printed from the same core function.

Candidate deletions (CONJECTURE: named from the file listing only, not checked for other users):
- Hand proofs now generic: Proofs/ElementwiseClaims.lean:52-90 (relu/abs/leaky forward), Proofs/ActLower/Moments.lean (212), parts of ActLower/Gaussian.lean (513) and Pointwise.lean (254) for homogeneous/sin cases, Proofs/SignLaws/Arcsine.lean (378, becomes the soundness lemma of one R3 row, so kept but moved to `Core` proofs), Proofs/Coefficients.lean relu_shift_tail_lower (~40 lines).
- Tests: per "Proofs replace tests": tests/test_claims_act_lower.py (quadrature constants inside brackets, doc of act_gaussian_brackets), differential spot-checks of the moment table remain as the boundary tests only.
- Python: `constants.act_rms/act_abs/claimed_second_moment` numeric tables, `gauss_quad.act_moment_bound` for the closed-form class.
- `ActLower.bracketOk` (Check.lean) per-activation decision procedure: replaced by NF+box check for the closed forms; kept for tanh/sigmoid until the box+monotone route (section 5) exists.

## 7. Lean size estimates (precedents MEASURED by `wc -l`)

Precedent, Gauss stack: Core Cell 15 + Gauss 148 + GaussApi 78 + Program 198 + Elementary 186 + Dyadic 167 = **792** core lines; Proofs/Core Cell 81 + Gauss 669 + Program 492 + Elementary 866 + Dyadic 376 = **2484** proof lines (ratio ~3:1). Existing per-activation hand work to be partly replaced: Proofs/ActLower/* 1218 + ActLower.lean 282 + ElementwiseClaims 142 + Arcsine 378.

| Component | Core (CONJ) | Proof (CONJ) | Basis |
|---|---|---|---|
| Term / Fn syntax, denote, Valid growth check (reuse Instr, Grow) | 250 | 500 | Program 198/492 |
| Per-primitive reflection lemmas (~20 prims x 12) | 0 | 250 | ElementwiseClaims 142 |
| NF ring + equality/sign-pattern decider | 300 | 700 | Cert.lean style |
| R1 scale + R3 half-line/orthant table | 200 | 900 | Arcsine 378 + Gamma integrals |
| R2 Wick (via R4) | 100 | 500 | new |
| R4 Stein (already proved scalar/vector; generalise to Σ) | 100 | 300 | Programs claim exists |
| R5 Price/Mehler | 150 | 1200 | new, hard (Hermite orthogonality) |
| R6 symmetry + atom reflection table | 50 | 200 | pair lemmas exist |
| R7 CF/exp-affine (complex) | 100 | 300 | `integral_exp_mul_pdf` 8 lines real |
| Reflection tactic / generator glue | 150 | 150 | — |
| **Total** | **~1.4k** | **~5.0k** | consistent with the given §2.3 "≈4-5k" |

Staging (value per line): (1) R1+R3+R6+reflection+NF, ~1.5k, covers W1-W4 and all homogeneous/reflection claims, then every new homogeneous activation is free; (2) R7 + Taylor schema (W6); (3) R4/R2 multi-variable Wick (needed for kurtosis, `gaussian_layer_kurtosis` E z⁴=3v², mlp_init_backward); (4) R5 Price only when a pair-kernel consumer exists (HyperP / attention coupling).

## 8. Honest limitations summary
1. Exact stack is a closed-form machine: its coverage is the piecewise-polynomial / exp-affine / sign / erf-reflection class. tanh, sigmoid, gelu², softmax moments are outside; they need quadrature (certified, box-finite).
2. Uniform ∀v for non-homogeneous integrands needs analytic lemmas (monotonicity, Taylor schema), each proved once; the computation alone cannot give (U).
3. Normal-form incompleteness: equal values with different NFs (e.g. algebraic relations between `arcsin` values) report `Undecided`; sound but incomplete.
4. Roughly 1300+ of the 1421 claims are untouched by this calculus (structure, limits, dynamics, assumptions); only the ~16 scalar pattern claims + ~15 coefficient/pair claims turn into queries today. The largest win is *future* activations/kernels at zero proof cost, and removing the duplicated constants (`consts`) between Python and Lean.
