# L — Literature verification for the generic dichotomy (D4, Cor A, separate analyticity, o-minimal integration)

Method. Text read by `curl | sed` (tags stripped, nothing saved) of the ar5iv HTML renderings of arXiv papers, so quotes
are literal text of the arXiv source; math symbols are as rendered in the stripped page (I normalised spacing only). The
WebFetch summariser refused verbatim quoting, and compressed PDFs (Boman's note, Jarnicki–Pflug draft, Saint-Raymond's
AIF paper, Bochnak–Siciak, van den Dries–Miller, Lion–Speissegger 2000) could not be decoded without running code: they
are marked NOT READ. Nothing was run besides curl/sed reads. Hand proofs (items 2, 3-elementary) are mine, flagged.

## 0. Verdicts (short)

| Item | Verdict |
|---|---|
| CM11 Thm 1.3, Def 1.1, Def 1.2 (verbatim) | CONFIRMED. Def 1.1 literal text puts "for each x ∈ X" inside the case condition (pointwise reading intended; W7's integrand is integrable for every (c,ρ), so either reading is fine) |
| CM11 Thm 3.11: cylindrical in all variables, centre for every coordinate, one centre θ per cell, α rational, only ℓ-tuples distinct | CONFIRMED. DIFFERS (harmless): products run over J = asymptotically undetermined coordinates only; cells in Thm 3.11 need not be open (λ-cells) |
| CM11 Def 3.4(1) strong units | CONFIRMED. DIFFERS: no σ ↦ σ^{-1} rescaling exists; β_j ∈ ℚ of any sign, φ only required bounded. W7's parenthetical remark is vacuous |
| CM11 Def 3.1–3.2 centres | CONFIRMED: θ_i analytic term on Π_{i-1}(A), x̃_i ∉ {−1,0,1} on A (so graph disjoint from Π_i(A), and x̃_i lies in one of 4 intervals) |
| H2 membership in ℝ_an | CONFIRMED by definition of ℝ_an (restricted analytic + semialgebraic, first-order closure). Citable: CM11 §1.1 and CCMRS Def 1.1 (quoted); van den Dries–Miller Duke 84 (1996) and Tame topology NOT READ |
| W7 repaired D4 proof steps (c1)–(c4) | SURVIVE unchanged. Two cosmetic edits (§1.6) |
| Cor A constants | The referee is right: s = 1/(8A²), ε₁ = (8A²Λ′)^{-1/2} give s+Λ′ε₁² = 1/(4A²), bound (T) = ∞. The proof's 16 in both places is correct. Corrected statement in §2 |
| Elementary claim (Borel, separately analytic on a box ⇒ f ≡ 0 or {f=0} null) | TRUE; short proof §3.4 |
| Siciak 1969 / Saint-Raymond 1990 / Siciak 1991 | Only abstracts and Lemma 4 of the cross theorem READ. "Separately analytic ⇒ analytic off a closed set with pluripolar projections" is verbatim from the abstracts; the exact several-variable theorem and its nowhere-density corollary NOT READ |
| Bochnak–Siciak line theorem | Statement read second-hand (Fridman–Ma, arXiv 1005.0859), attributed to Studia Math 35 (1970) papers, NOT Studia 39 (1971); Studia 39 text NOT READ |
| Pluripolar ∩ ℝⁿ null | CITABLE: Sadullaev, as Theorem 1.1 of Edigarian–Wiegerinck arXiv 0810.4878 (maximal totally real C³ submanifold; ℝⁿ qualifies) |
| ℝ_an,exp-definable Gaussian integrals | OPEN. Only known theorem: Kaiser–Ruppert, 1-D Gaussian mass of definable A_u in the Pfaffian closure. No published analytic cell decomposition statement for P(ℝ_an,exp) found |
| Gaussian pushforward density analytic off critical ∪ asymptotic critical values | No published theorem found in this form. Ingredients quoted: Valette–Valette Def 3.2/Thm 3.3 (K(f) of dim < k), KOS fibration (abstract-level, second hand); Sattelberger–Sturmfels Prop 2.11 (holonomic closure under definite integration) |

## 1. Cluckers–Miller, Duke Math. J. 156 (2011), arXiv 0911.4373 (source: https://ar5iv.labs.arxiv.org/html/0911.4373)

### 1.1 Globally subanalytic, §1.1 (verbatim)
"A function f : X ⊂ ℝ^n → ℝ is called globally subanalytic if its graph is a globally subanalytic set, and a set A ⊂ ℝ^n
is called globally subanalytic if its image under the natural embedding of ℝ^n into n-dimensional real projective space,
namely ℝ^n → ℙ^n(ℝ): (x_1,…,x_n) ↦ (1 : x_1 : ⋯ : x_n), is a subanalytic subset of ℙ^n(ℝ) in the classical sense. This
condition on A is equivalent to saying that A is definable in the expansion of the real field by all restricted analytic
functions f : ℝ^k → ℝ, with k ∈ ℕ, where a restricted analytic function f is, by definition, associated to an analytic
function f_0 on an open U ⊂ ℝ^k containing [−1,1]^k and defined by f = f_0 on [−1,1]^k, 0 otherwise."
"Henceforth, in the whole paper, we abbreviate the terminology and consequently use the word subanalytic to mean globally
subanalytic, for both sets and functions. It is important to note that with this convention on our terminology, the
natural logarithm log : (0,+∞) → ℝ is not subanalytic."

### 1.2 Item (1): Def 1.1, Def 1.2, Thm 1.3 (verbatim)
**Definition 1.1.** "For X a subanalytic set, m ≥ 0 an integer, and f : X × ℝ^m → ℝ a Lebesgue measurable function,
consider the parameterized integral I_X(f) : X → ℝ : x ↦ { ∫_{ℝ^m} f(x,y)dy, if f(x,·) is integrable for each x ∈ X;
0, otherwise }, with dy = dy_1 ∧ … ∧ dy_m the Lebesgue measure on ℝ^m and f(x,·) the function y ∈ ℝ^m ↦ f(x,y), and where
integrable means Lebesgue integrable."
**Definition 1.2.** "For each subanalytic set X, let 𝒞(X) be the ℝ-algebra of real-valued functions on X generated by all
subanalytic functions on X and the functions x ↦ log f(x), where f : X → (0,+∞) is subanalytic. We call f ∈ 𝒞(X) a
constructible function on X, and 𝒞(X) is called the algebra of constructible functions on X."
**Theorem 1.3 (Stability under integration).** "Let f be in 𝒞(X × ℝ^m) for some subanalytic set X. Then I_X(f) is in 𝒞(X)."
Next paragraph: "The definition of I_X deals crudely with integrability issues. So in order to apply Theorem 1.3 in
combination with Fubini's theorem, we show that for constructible functions, the notion of 'integrable almost everywhere'
has a subanalytic interpretation." (Thm 1.4: f ∈ 𝒞(ℝ^{n+1}) integrable in z for all y in a dense C ⇒ subanalytic dense C′
with f(y,·) integrable for y ∈ C′.)
Verdict: CONFIRMED as W7 wrote it (§2 of W7). Note the printed Def 1.1 reads "if f(x,·) is integrable for each x ∈ X"
(ambiguous; in the intended pointwise-in-x reading it is the integrability locus). W7 Step 1 applies Thm 1.3 to a
function integrable in u for EVERY (c,ρ) (|g| ≤ C(1+ρ)^q times a finite density), so the case "0 otherwise" never
occurs under either reading.

### 1.3 Item (4): Defs 2.2, 3.1, 3.2 (verbatim)
**Def 2.2.** "Call a function f : X ⊂ ℝ^ℓ → ℝ^k analytic if it extends to an analytic function on an open neighborhood of X.
An analytic function u : A → ℝ on a set A ⊂ ℝ^n is a unit on A if either u(x) > 0 on A or u(x) < 0 on A." Also: "A subanalytic
term is a function which can be constructed as a finite composition of restricted analytic functions, the algebraic
operations of addition and multiplication, and the rational power functions …".
**Def 2.3 (cylinder, fat; centre).** Form 4: "A = {(x,y) ∈ B × ℝ : a(x) < y < b(x)} where a, b : B → ℝ are analytic subanalytic
terms and a(x) < b(x) on B." "If A is a fat subanalytic cylinder with base B, a center for A is an analytic subanalytic term
θ : B → ℝ whose graph is disjoint from A."
**Def 3.1.** "A subanalytic cell is a set A ⊂ ℝ^n such that Π_i(A) is a subanalytic cylinder for all i ∈ {1,…,n}. There exists a
unique increasing function λ : {1,…,d} → {1,…,n} whose image is the set {i : Π_i(A) is fat}. We call A a λ-cell …" "In the previous
definition, A is clearly a connected analytic submanifold of ℝ^n of dimension d, and the projection Π_λ : A → ℝ^d is an
analytic isomorphism onto its image, which is an open subanalytic cell in ℝ^d."
**Def 3.2.** "Suppose that A ⊂ ℝ^n is an open subanalytic cell. For each i ∈ {1,…,n}, let θ_i : Π_{i−1}(A) → ℝ be an analytic
subanalytic term, and write x̃_i := x_i − θ_i(x_1,…,x_{i−1}). If x̃_i ∉ {−1,0,1} for all i ∈ {1,…,n} and all x ∈ A, then we call
θ = (θ_1,…,θ_n) : A → ℝ^n a center for A and call x̃ = (x̃_1,…,x̃_n) the coordinates for A with center θ."
Verdict: CONFIRMED exactly as the referee's item (4): θ_i analytic on Π_{i−1}(A); x̃_i ≠ 0 on A is the graph-disjointness;
x̃_i additionally avoids ±1, so on A each x̃_i has constant sign and constant side of 1 (A_bd construction of Def 3.4).

### 1.4 Item (3): Def 3.4 (verbatim, relevant parts)
"Let A ⊂ ℝ^n be a d-dimensional subanalytic λ-cell with center θ. Then for all i ∈ im(λ), the set {x̃_i : x ∈ A} is contained
in either (−∞,−1), (−1,0), (0,1), or (1,+∞), so there exist unique ε_i, ζ_i ∈ {−1,1} such that 0 < ε_i x̃_i^{ζ_i} < 1 for all x ∈ A.
Define A_bd = {(ε_i x̃_i^{ζ_i})_{i∈im(λ)} : x ∈ A}. …"
"1. A strong subanalytic unit on A with center θ is a function of the form u = U ∘ φ, where φ : A → ℝ^N is a bounded function of
the form φ(x) = (|x̃|^{β_1}, …, |x̃|^{β_N}) for some natural number N and β_1,…,β_N ∈ ℚ^{im(λ)}, and U is an analytic unit on the
closure of the image of φ."
Notation 3.3: "|x̃|^α = ∏_{i∈im(λ)} |x̃_i|^{α_i}" for α a tuple of rationals.
Verdict: CONFIRMED that φ is a BOUNDED map of rational monomials in all coordinates x̃ and U is an analytic unit on
cl(im φ) (Def 2.2: extends analytically to an open neighbourhood; cl(im φ) compact since φ bounded). DIFFERS from W7's
parenthetical: there is no σ ↦ σ^{-1} treatment; the ε_i, ζ_i inversion only builds A_bd, used to define "prepared" for the
cell's own boundary functions (Def 3.4(3)), not inside the units. Cells with |x̃_j| > 1 simply carry β_j of whatever sign making
φ bounded. For W7 (c1) this changes nothing (it only uses: bounded, rational exponents, U analytic on a neighbourhood of
the compact closure). One standard fact W7 (c1) uses silently: a real-analytic function on a neighbourhood of a compact
K ⊂ ℝ^N extends holomorphically to a neighbourhood of K in ℂ^N (not quoted from a source here; textbook, e.g. Krantz–Parks,
A Primer of Real Analytic Functions — NOT READ).

### 1.5 Item (2): Defs 3.7/3.8 and Thm 3.11 (verbatim)
**Def 3.7.** "Inductively define a subanalytic cell decomposition of a subanalytic set X ⊂ ℝ^n to be a finite partition 𝒜 of X by
subanalytic cells such that, when n > 0, {Π_{n−1}(A) : A ∈ 𝒜} is a subanalytic cell decomposition of Π_{n−1}(X)."
**Theorem 3.11 (Cell preparation of constructible functions).** "Suppose that ℱ is a finite set of functions in 𝒞(X) for a
subanalytic set X ⊂ ℝ^n, and that 𝒮 is a finite set of subanalytic subsets of X. There exists a finite subanalytic cell
decomposition of X, compatible with 𝒮, such that for each cell A in this decomposition, there exists a center θ such that A
is prepared with center θ and the following hold: Suppose that A is a d-dimensional λ-cell, let x̃ = (x̃_{λ(1)},…,x̃_{λ(d)}) be
the coordinates for A with center θ, and let J = {j ∈ im(λ) : x̃_j is asymptotically undetermined on A}. Each f ∈ ℱ can be
written as a finite sum f(x) = Σ_{i∈I} T_i(x) on A, where each term T_i(x) is of the form
u_i(x̃) (∏_{j∈J} |x̃_j|^{α_j(i)} (log|x̃_j|)^{ℓ_j(i)}) for rational numbers α_j(i), integers ℓ_j(i) ≥ 0, and strong subanalytic units
u_i with center θ. Moreover, the tuples (ℓ_j(i))_{j∈J} are distinct for different i in I."
Answers to the four questions:
- Cylindrical in all variables: YES, by Def 3.7 (the decomposition of Π_{n−1}(X) is again a cell decomposition, recursively).
  For an open cell A ⊂ ℝ^{p+1}, all Π_i(A) are fat, so Π_p(A) is an open cell of the induced decomposition of Π_p(X). For
  X = K°×(0,∞), over every open base cell B the fibre is an open interval cut into finitely many graphs and bands, so every
  open base cell carries at least one band and the non-open base cells are null. W7 Step 2 CONFIRMED.
- Centres for every coordinate, parameters included: YES (Def 3.2: θ_i for each i ∈ {1,…,n}; (θ_1,…,θ_p) is a centre of Π_p(A)).
- α_j(i) rational: YES. Only the ℓ-tuples are asserted distinct (the exponents α need not be): CONFIRMED, as W7 §2 says.
- One centre θ for all T_i (indeed all f ∈ ℱ) on a cell: YES ("there exists a center θ such that A is prepared with center θ …
  each f ∈ ℱ").
- DIFFERS (harmless): the product ranges over J (asymptotically undetermined coordinates, Def 3.4(2)); a coordinate that is
  asymptotically determined (b_i < C a_i) carries α = ℓ = 0 and enters only through the units. W7's f_i(c)σ^{r_i}(log σ)^{s_i}
  with product over all j ≤ p is a superset (take α_j = ℓ_j = 0 off J), so (c2)'s classes C_{ρ,s} are unaffected. Also cells of the
  decomposition need not be open (λ-cells); W7 only uses the open ones plus nullity of the rest.
- Extra (Remark 3.12): "if each of the fibers of Π_i(A) over Π_{i−1}(A) are unbounded, then θ_i = 0" — consistent with W7's
  case split (unbounded band ⇒ centre Θ = 0, σ = ρ).

### 1.6 Do W7's steps (c1)–(c4) survive? YES
(c1) uses bounded φ_i with rational exponents and U_i analytic on a neighbourhood of cl φ_i(A): exactly Def 3.4(1).
(c2)–(c4) use only the finite-sum form (3.5)–(3.6) (no distinctness). Two cosmetic edits to W7: (i) delete the σ^{-1}
remark in Step 3 and in check 4 (Def 3.4 has no inversion; β_{il} just has either sign; boundedness forces β_{il} ≥ 0 near the
centre wall and ≤ 0 at ∞, as W7 argues); (ii) say "J = asymptotically undetermined coordinates; f_i(c) = product over
j ≤ p, j ∈ J". The one-side-of-Θ argument in Step 2 is a consequence of x̃_{p+1} ∉ {−1,0,1} (Def 3.2), which is stronger than
W7's path argument. Residual: W7's Step 3 case x̃_{p+1} ∈ (1,∞) (band at distance ≥ 1 from Θ) is case (a)/(b) with α ≥ 1, fine.
What the proof still rests on: the passage "real-analytic U on a neighbourhood of compact cl(im φ) ⇒ holomorphic on a
complex neighbourhood" (textbook) and H2.

### 1.7 Item (5): H2 membership in ℝ_an
- ℝ_an: "definable in the expansion of the real field by all restricted analytic functions" (§1.1 quote above). CCMRS
  (arXiv 1601.01850, Def 1.1, verbatim): "In model-theoretic terms, a set is globally subanalytic if and only if it is definable in
  the structure ℝ_an, the expansion of the ordered real field by all restricted analytic functions (as defined in [15]). By
  [17, 12, 13], this is an o-minimal structure …" and "the collection of globally subanalytic sets is closed under projections".
- CM11 cites for background "Bierstone and Milman [3], Denef and van den Dries [13, Section 4], and van den Dries and C. Miller
  [24, 2.5. Examples(4)]" (the last is Duke Math. J. 84 (1996) 497–540, NOT READ; I cannot quote it).
- Consequences (my verification, from the definition): definable sets of a first-order structure form a Boolean algebra closed
  under products and projections and definable functions are closed under composition (this is what "definable" means; cite van
  den Dries, Tame topology and o-minimal structures, Ch. 1 — NOT READ, quote unavailable). Then:
  (a) a real-analytic a on an open U ⊃ K, K a compact box: a(c)·1_K(c) is a restricted analytic function composed with the
      affine rescaling K → [−1,1]^p, hence definable; polynomials in (c,x), √, ratios, max/min and case distinctions are
      semialgebraic, hence definable (semialgebraic ⊂ ℝ_an);
  (b) Q₀(g) = Σ a_l g_l/√(Σ b_l g_l²) (value 0 where the radicand vanishes) is a definable function by cases;
  (c) 1_{P(c,x)>0} with P polynomial in x and analytic coefficients on K is the indicator of a definable set;
  (d) stereographic integrand θ(u) = (2u,|u|²−1)/(|u|²+1), density (2/(1+|u|²))^{M−1}, factor ρ^{M−1}: rational maps, definable;
      the stereographic density formula is the standard conformal factor (not looked up).
  Verdict: CONFIRMED (H2 holds for the listed classes), with the single non-quoted reference being van den Dries–Miller / Tame
  topology for the closure properties (they are definitional).

## 2. Theorem A / Cor A constants (W1 §2, §3.4) — hand check

Setting of the proof (§3.4): ε = |c−c₀|_∞, Λ′ = 4ΛC_m²J/R₁², A = (1+C_m)^J max(1, β√J), β = √3 max_j ‖D_{j0}‖.
(T) derivation re-checked: t_J ≤ (1+C_m)^J(1+β√J|Ñ|) ≤ A(1+|Ñ|), (1+|X̃|)² ≤ 2A²(1+|Ñ|²), and
E exp(a|Ñ|²) = (1−2a)^{-K/2} for a < ½ with a = 2rA², so for 4rA² < 1:
 E exp(r(1+|X̃|)²) ≤ e^{2rA²}(1−4rA²)^{-K/2}. ✓.
(i) Statement's constants: s = 1/(8A²), ε₁² = 1/(8A²Λ′) so Λ′ε₁² = 1/(8A²); s + Λ′ε₁² = 1/(8A²)+1/(8A²) = 1/(4A²).
    The envelope is ρ̃·exp((s+Λ′ε²)(1+|x|)²), so r = 1/(4A²), 4rA² = 1, and (T) = (1−1)^{-K/2} = ∞: the statement's bound is
    vacuous. Referee CONFIRMED.
(ii) Proof's constants: s = 1/(16A²), ε₁ = min(R₁,(16A²Λ′)^{-1/2}): Λ′ε₁² ≤ 1/(16A²), s+Λ′ε² ≤ 1/(8A²), r = 1/(8A²),
    4rA² = ½ < 1, (T) = e^{1/4}·2^{K/2} < ∞. ✓. "16 in both places" is correct (any pair with s + Λ′ε₁² < 1/(4A²) works; the
    symmetric choice 16/16 gives total 1/(8A²)).
(iii) The constant c_{q,s} = sup_{u≥0} u^q e^{−su²} = (q/(2es))^{q/2} (q > 0; 1 if q = 0) = (8A²q/e)^{q/2} at s = 1/(16A²) (hand-computed:
    maximiser u² = q/(2s)).

**Corollary A (corrected, every constant).** Assume (C1), (C2h), the uniform linear growth |m_j(c,y)| ≤ C_m(1+|y|) on
Δ(c₀,R) × ℝ^{K_{<j}}, and |H(c,x)| ≤ C_H(1+|x|)^q on Δ(c₀,R) × ℝ^K. Let R₁ ≤ R satisfy
sup_{Δ(c₀,R₁)} ‖D_j(c)−D_{j0}‖ ≤ 1/(8‖D_{j0}^{-1}‖) for all j; Λ = max_j ‖D_{j0}^{-1}‖²; β = √3 max_j ‖D_{j0}‖;
A = (1+C_m)^J max(1, β√J); Λ′ = 4ΛC_m²J/R₁²; C₀ = ∏_j (8/7)^{K_j} 3^{K_j/2}.
Put ε₁ = min(R₁, (16A²Λ′)^{-1/2}) (= R₁ if C_m = 0). Then I(c) = ∫ H(c,x)ρ_c(x)dx converges absolutely, is holomorphic on
Δ(c₀,ε₁), real-analytic near c₀ in ℝ^p, and sup_{Δ(c₀,ε₁)} ∫|H||ρ_c| ≤ B, with
 B = C₀ C_H (8A²q/e)^{q/2} e^{1/4} 2^{K/2}  (K = ΣK_j; factor (8A²q/e)^{q/2} read as 1 for q = 0).
The envelope used is |Hρ_c| ≤ C_H C₀ c_{q,s} ρ̃(x) exp((1/(8A²))(1+|x|)²), s = 1/(16A²). Cor A′: same ε₁ (independent of
C_H, q₁, q₂, y); bound C_H B_{q₂}(1+|y|)^{q₁} with B_{q₂} = C₀ (8A²q₂/e)^{q₂/2} e^{1/4} 2^{K/2}. (Lean `lemmaA` must carry 16.)

## 3. Separate analyticity

### 3.1 Siciak 1969 (cross theorem), Saint-Raymond 1990, Siciak 1991
- Siciak, "Separately analytic functions and envelopes of holomorphy of some lower dimensional subsets of ℂ^n", Ann. Polon. Math.
  22 (1969/70) 145–171, and Siciak, "Analyticity and separate analyticity of functions defined on lower dimensional subsets of ℂ^n",
  Zeszyty Nauk. Uniw. Jagiello. Prace Mat. 13 (1969) 53–70: NOT READ directly. A verbatim statement of the latter's result as
  Lemma 4 of A. Tumanov, "Analytic continuation from a family of lines", arXiv 0801.0462 (https://ar5iv.labs.arxiv.org/html/0801.0462):
  "Lemma 4. (Siciak [S1]) Let E_ν ⊂ **C** (ν = 1,2) be the domain bounded by the ellipse with foci ±r_ν, and let I_ν = [−r_ν, r_ν] ⊂ **R**.
  Let X = (E_1 × I_2) ∪ (I_1 × E_2) ⊂ **C**². Let f : X → **C** be separately holomorphic, that is, for every x_1 ∈ I_1, f(x_1,·) is holomorphic
  in E_2, and for every x_2 ∈ I_2, f(·,x_2) is holomorphic in E_1. Then f holomorphically extends into a neighborhood of X."
  This is the UNIFORM-ellipse case: separately real-analytic with extension to a common ellipse is jointly analytic. It does not
  give analyticity off a small set for arbitrary separately real-analytic functions (no common ellipse).
- Saint-Raymond, "Fonctions séparément analytiques", Ann. Inst. Fourier 40 (1990) 79–101 (numdam 10.5802/aif.1204). Abstract (numdam
  page, via fetch tool): "On étudie les fonctions de deux variables réelles qui sont séparément analytiques sur un ouvert du plan."
  "On montre que ces fonctions sont analytiques en tout point du domaine de définition hors d'un fermé de ce domaine" (the abstract
  continues, per the same page, with the projections-polar statement; full abstract not reproduced literally). Full text NOT READ.
- Siciak, "Singular sets of separately analytic functions", in: K. Diederich (ed.), Complex Analysis, Vieweg 1991, pp. 278–286
  (Springer abstract, https://link.springer.com/chapter/10.1007/978-3-322-86856-5_41, read verbatim): "Saint Raymond [4] characterized
  singular sets of separately analytic functions of two real variables. The present author studies separately analytic functions of
  several vector variables. He proves that such functions are jointly analytic everywhere exept of a closed set S whose projections on
  some coordinate subspaces are pluripolar. For every closed set S with pluripolar projections there exists a separately analytic
  function whose domain of analyticity is the complement of S."
- Jarnicki–Pflug, Separately Analytic Functions (EMS Tracts 16, 2011): only the 2008 draft's existence and a search-engine summary
  ("separately real analytic ... x1x2/(x1²+x2²) not real analytic") were seen; draft PDF not decodable. The theorem "separately
  real-analytic ⇒ real-analytic off a closed nowhere dense set" is NOT READ in the book; Siciak 1991's abstract is the closest
  verbatim source. What the abstract does not say: that S is nowhere dense (the projection condition is on "some coordinate
  subspaces"), nor that S is Lebesgue-null. Counterexample cited (Boman's note, via search summary, NOT READ): x₁x₂/(x₁²+x₂²) (value
  0 at the origin) is separately real-analytic and not real-analytic at 0, so an exceptional set can be nonempty.
- Project reading: the dichotomy proof does NOT need these. Use the elementary lemma of 3.4 for nullity of zero sets; use the
  Siciak 1991 abstract only as context that the singular set of a merely separately analytic function can be nonempty.

### 3.2 Bochnak–Siciak line theorem (exact statement, second hand)
Fridman–Ma, "Osgood-Hartogs type properties of power series and smooth functions", arXiv 1005.0859 (https://ar5iv.labs.arxiv.org/html/1005.0859):
"The Bochnak-Siciak Theorem [Bo,Si]. Let f ∈ C^∞(D), D is a domain, 0 ∈ D ⊂ ℝ^n. Suppose f is analytic on every line segment through
0. Then f is analytic in a neighborhood of 0 (as a function of n variables)." References there: [Bo] J. Bochnak, Analytic functions in
Banach spaces, Studia Math. 35 (1970) 273–292; [Si] J. Siciak, A characterization of analytic functions of n real variables,
Studia Math. 35 (1970) 293–297. The user's citation Studia Math. 39 (1971) 77–112 (Bochnak–Siciak, "Analytic functions in
topological vector spaces") exists (eudml 217556) but its text is NOT READ; do not cite it for this statement without reading.
Hypothesis check for the project: needs f ∈ C^∞ and analyticity on EVERY line through the point (not just coordinate lines). The
related 2-plane theorem is a different result: "Bochnak and Siciak proved in 1971 [BS71, BS18] that a function f : ℝ^n → ℝ is real analytic iff its
restriction to any 2-plane is analytic" (arXiv 1812.00806, authors not checked; BS71 there is an IHES mimeographed preprint, BS18 is Ann. Polon. Math.
2018, DOI 10.4064/ap180119-26-3); second hand.

### 3.3 Pluripolar ∩ ℝⁿ is Lebesgue-null (citable)
Edigarian–Wiegerinck, "Shcherbina's theorem for finely holomorphic functions", arXiv 0810.4878 (https://ar5iv.labs.arxiv.org/html/0810.4878):
"A. Sadullaev (see [12]) proved the following result. **Theorem 1.1.** Let P ⊂ ℂ^n be a pluripolar set and let M be a maximal totally
real submanifold of class C³ in some domain D ⊂ ℂ^n. Then P ∩ M has zero measure on M." and "a submanifold M of ℂ^n is maximal totally
real if it has real dimension n and the tangent space T_zM at any point z ∈ M does no contain a complex line." ℝⁿ ⊂ ℂⁿ (any open
subset) is a real-analytic maximal totally real submanifold (T = ℝⁿ contains no complex line, dimension n), so P ∩ ℝⁿ has Lebesgue
measure 0 for every pluripolar P ⊂ ℂⁿ; equivalently every Borel subset of ℝⁿ of positive Lebesgue measure is non-pluripolar.
Also (Pluripolarity of manifolds, arXiv 0712.0028): "Pluripolar sets are polar, so they have Lebesgue measure zero".
Original Sadullaev reference [12] (a boundary uniqueness theorem in ℂⁿ, Mat. Sb.) NOT READ.

### 3.4 The elementary claim: TRUE (own proof)
**Claim.** Let I = (a,b), f : I^p → ℝ Borel, with t ↦ f(x_1,…,t,…,x_p) real-analytic on I for every coordinate and every choice of the
other coordinates. Then f ≡ 0 or Leb^p{f = 0} = 0. (Same for any product of open intervals.)
**Proof** by induction on p. p = 1: a real-analytic function on a connected interval is ≡ 0 or has a discrete zero set. p ≥ 2: write
x = (x′,y), x′ ∈ I^{p−1}. Z := {f=0} is Borel. For each x′, y ↦ f(x′,y) is analytic on I, so either ≡ 0 or {y : f(x′,y)=0} is countable.
Put E := {x′ : f(x′,·) ≡ 0} = {x′ : f(x′,y_n)=0 for a countable dense (y_n) in I} (continuity in y), a Borel set. By Tonelli
Leb^p(Z) = ∫ Leb¹{y : f(x′,y)=0}dx′ = (b−a)·Leb^{p−1}(E). Suppose Leb^p(Z) > 0; then Leb^{p−1}(E) > 0. Fix any y ∈ I. The function
g_y(x′) := f(x′,y) is Borel on I^{p−1}, separately real-analytic in each coordinate, and vanishes on E, a set of positive measure; by the induction
hypothesis g_y ≡ 0. As y was arbitrary, f ≡ 0. ∎
**Extension to a connected open Ω ⊂ ℝ^p** (separately analytic along coordinate lines inside Ω): if Leb{f=0} > 0 then f ≡ 0 on Ω. Proof:
Z has density points; some open box B ⊂ Ω has Leb(Z∩B) > 0, so f ≡ 0 on B by the claim. Let U₀ = {x ∈ Ω : f ≡ 0 on a neighbourhood of x}.
U₀ is open and nonempty; if q ∈ cl(U₀) ∩ Ω, take a box B_q ∋ q inside Ω; B_q ∩ U₀ is a nonempty open set, so Leb(Z ∩ B_q) > 0 and the claim gives
f ≡ 0 on B_q, so q ∈ U₀. Ω connected ⇒ U₀ = Ω. ∎
What it gives: for every coefficient function that is Borel and real-analytic in each variable separately (including the separately-analytic
limit scalars one might meet), "not identically zero ⇒ zero set null" with no citation of Siciak or pluripolar theory. It does NOT give analyticity
(hence not that the exceptional set of D4 is closed). The pluripolar citation of 3.3 is the alternative route; it is not needed for this claim.

## 4. Integration beyond CM11 for ℝ_an,exp-definable and Pfaffian integrands

### 4.1 Cluckers–Comte–Miller–Rolin–Servi, Duke Math. J. 167 (2018) 1239–1309, arXiv 1601.01850 (https://ar5iv.labs.arxiv.org/html/1601.01850)
Abstract (verbatim): "We prove the stability under integration and under Fourier transform of a concrete class of functions containing
all globally subanalytic functions and their complex exponentials."
Def 2.2: "𝒞^naive_exp(X) = the ring of functions on X generated by 𝒞(X) ∪ {e^{if(x)} : f ∈ 𝒮(X)}" ("f ∈ 𝒞^naive_exp(X) iff f(x) = Σ_j f_j(x) e^{iφ_j(x)},
f_j ∈ 𝒞(X), φ_j ∈ 𝒮(X)"; the class 𝒞^exp used in the theorem is a more careful subring, Def 2.5–2.7, not reproduced).
Theorem 2.12 (Stability under integration): "Let f ∈ 𝒞^exp(X × ℝ^n) for some subanalytic set X ⊆ ℝ^m and n ∈ ℕ. Then there exists F ∈ 𝒞^exp(X)
such that F(x) = ∫_{ℝ^n} f(x,y)dy, for all x ∈ Int(f,X)." with Def 2.10: "Int(f,X) := {x ∈ X : f(x,·) ∈ L¹(D_x)}".
Remark 5.8: "For all m ∈ ℕ, subanalytic X ⊆ ℝ^m, and g ∈ 𝒞^exp(X), there exists a finite partition 𝒜 of X into subanalytic cells (see Definition 3.3) such that g↾A is
analytic for each open set A ∈ 𝒜."
What it gives: an analytic-cell-decomposition statement for the oscillatory class (imaginary exponentials of subanalytic phases). It does NOT
cover real Gaussian weights: e^{−ρ²/2} is a REAL unbounded exponential, not e^{iφ} with φ subanalytic. So it does not close the Gaussian ρ-integral
of D4 Step 3; D4's own CM11 route (Step 3 by hand) remains necessary. Possible use: Gaussian = Fourier-dual of Gaussian, but the Fourier
dual of the pushforward density is the characteristic function, which is not in the class either (Gaussian factor again). Hypotheses to check for
any use: integrand in 𝒞^exp (phases must be subanalytic functions, e^{iφ} only).

### 4.2 Kaiser–Ruppert, arXiv 1710.07085 (https://ar5iv.labs.arxiv.org/html/1710.07085), "Asymptotics of parameterized exponential integrals given by Brownian motion on globally subanalytic sets"
Intro (verbatim): "Speissegger [21] has shown that the antiderivative of a function definable in an o-minimal structure on the real field is definable in an
o-minimal expansion, to be more precise in its Pfaffian closure. Comte, Lion and Rolin [5, 20] have studied parameterized integrals x ↦ ∫ f(x,y)dy where
f(x,y) is globally subanalytic. They have shown that the set of parameters where the integral exists is again globally subanalytic and that its evaluation
on this set is a finite sum of finite products of globally subanalytic functions and logarithms of positive globally subanalytic functions (which have been
later called constructible functions)."
Theorem 2.1 (= Thm A): "Let ℳ be an o-minimal structure on the real field. Let p ∈ ℕ₀ and let A ⊂ ℝ^p × ℝ be definable in ℳ. Then the parameterized integral
χ = χ_A : ℝ^p × ℝ × ℝ_{>0} → [0,1], (u,a,t) ↦ P_a(B_t ∈ A_u) = (1/√(2πt)) ∫_{A_u} e^{−(x−a)²/(2t)} dx is definable in the Pfaffian closure 𝒫(ℳ) of ℳ."
Proof route (page text): χ is built from erf(·) composed with definable endpoint functions, and erf is definable in 𝒫(ℳ); "note that 𝒫(ℳ) is again o-minimal
(see Speissegger [21])". Also read: "Since erf(x) = 1 + o(x^{-N}) as x → ∞ for every N" (van den Dries et al. [9, (5.7)]).
What it gives: for ℳ = ℝ_an (or ℝ_an,exp) and ONE Gaussian variable x ∈ ℝ with parameters, the Gaussian MASS (not a general integrand) of a definable
A_u is definable in an o-minimal structure (so piecewise C^k in the parameters, off a null closed set). It is an indicator-only, one-dimensional theorem:
M ≥ 2 and non-indicator integrands (tanh, sigmoid, SiLU) are not covered; parametric antiderivatives F(c,y) = ∫_0^y h(c,t)dt need not be Pfaffian over
the parameters, because the Pfaffian form would need ∂_cF (this is the Bröcker-type problem). No analytic regularity (only o-minimal) is asserted.

### 4.3 Speissegger, "The Pfaffian closure of an o-minimal structure", J. reine angew. Math. 508 (1999) 189–211, arXiv math/9710220
Abstract (verbatim): "Every o-minimal expansion R-tilde of the real field has an o-minimal expansion P(R-tilde) in which the solutions to Pfaffian equations with
definable C^1 coefficients are definable." Full text NOT READ (so the parametric/discontinuous-integrand statements remain unverified).

### 4.4 Analytic cell decomposition
- Lion–Speissegger, "The theorem of the complement for nested sub-Pfaffian sets", arXiv math/0602196 (https://arxiv.org/html/math/0602196v1), Intro (verbatim):
  "Then [16] there is an o-minimal expansion 𝒫(ℛ) of ℛ, called the Pfaffian closure of ℛ, such that every Pfaffian function over 𝒫(ℛ) is definable in 𝒫(ℛ)." and
  "Main Theorem 0. Assume that ℛ admits analytic cell decomposition. Then the complement of every nested sub-Pfaffian set over ℛ is again nested sub-Pfaffian
  over ℛ, that is, 𝒩(ℛ) is model complete." and "The model completeness of 𝒫(ℛ) or 𝒩(ℛ) remains an open problem if ℛ does not admit analytic cell decomposition."
  So "admits analytic cell decomposition" is a genuine hypothesis on ℛ, and nothing here asserts it for 𝒫(ℛ) itself.
- Lion–Speissegger, "Analytic stratification in the Pfaffian closure of an o-minimal structure", Duke Math. J. 103 (2000) 215–231,
  DOI 10.1215/S0012-7094-00-10322-5: abstract NOT READ (Project Euclid page not decodable). A search snippet (researchgate, unreadable page) said that if ℛ
  admits analytic cell decomposition then so does 𝒫(ℛ); that is UNVERIFIED here and must be checked in the paper.
- Lion–Speissegger, "Hausdorff limits of Rolle leaves", arXiv 1107.0648 (https://ar5iv.labs.arxiv.org/html/1107.0648): "Assume that ℛ admits analytic cell
  decomposition. (1) Every T^∞-limit over 𝒫(ℛ) is definable in 𝒫(ℛ)" and the proof "Replacing once more ℛ by 𝒫(ℛ), Theorem B is now proved", which is consistent with
  (but does not state) analytic cell decomposition for 𝒫(ℛ).
- ℝ_an,exp: Opris, "On preparation theorems for ℝ_an,exp-definable functions", arXiv 2112.08161 (abstract, verbatim): "By a deep model theoretic fact of Van den Dries,
  Macintyre and Marker every ℝ_an,exp-definable function is piecewise given by L_an(exp,log)-terms". My inference (not a quoted theorem): such terms are analytic
  on the interior of their natural domains, which would give piecewise analyticity of ℝ_an,exp-definable functions; a cited statement "ℝ_an,exp admits analytic cell
  decomposition" was not read (search report of a thesis by Tom Foster for ℝ_exp, unread).
- Counter-examples to the automatic property: Le Gal–Rolin, "An o-minimal structure which does not admit C^∞ cellular decomposition", Ann. Inst. Fourier 59 (2009) (title and
  search summary only; NOT READ).
- erf: Kaiser–Ruppert (4.2) show erf ∈ 𝒫(ℳ); the claim "erf is not definable in ℝ_an,exp" was reported by a search engine from an unnamed paper citing van den Dries–Miller;
  I did not locate the source: UNVERIFIED.

### 4.5 What 4 gives the project (answer per sub-question)
(i) Parametric Gaussian integrals of ℝ_an,exp-definable g: published theorems are CM11/CCMRS (no real Gaussian weight; CCMRS yields analytic cells only for imaginary
exponentials) and Kaiser–Ruppert (1-D indicator mass). No published theorem gives "E g(c,N) is real-analytic off a closed null set" for tanh/sigmoid/SiLU: STILL OPEN.
(ii) Pfaffian closure ACD: open in what I could read; the controlling paper (Lion–Speissegger, Duke 2000) is not read; Rolin et al. counterexamples say ACD is not
automatic. (iii) erf/Gaussian-weighted integrals are definable in a known o-minimal structure only in the Kaiser–Ruppert 1-D indicator case (𝒫(ℳ)). To close the
D4 tanh case via this route one must (a) prove ACD for 𝒫(ℝ_an,exp), (b) prove definability of M-dim Gaussian integrals of non-indicator definable g with parameters in
𝒫(ℝ_an,exp). Neither is in the literature read here.

## 5. Gaussian pushforward densities

No theorem found in the exact form "density of a pushforward of a Gaussian (or of a measure with analytic density) under a polynomial/analytic/Pfaffian map is real-analytic
off critical ∪ asymptotic critical values". Pieces:
- Generalised critical values. Valette–Valette, "A generalized Sard theorem on real closed fields", arXiv 1503.04300 (https://ar5iv.labs.arxiv.org/html/1503.04300) Def 3.2:
  "K(f) := {y ∈ ℝ^k | ∃ x_n ∈ X, f(x_n) → y and (1+|x_n|) ν(d_{x_n}f) → 0} is called the set of generalized critical values."; Thm 3.3: "Let f : X → ℝ^k be a C¹ semi-algebraic
  mapping, where X is a C¹-submanifold of ℝ^n. The set of asymptotic critical values has dimension less than k." (ν = Rabier function, distance of d f to non-surjective maps.)
  They report (same page): Kurdyka–Orro–Simon (J. Differential Geom. 56 (2000) 67–92) showed K_∞ has dimension < k and "This result lead them to establish a generalization of
  Ehresmann's fibration theorem for nonproper mappings." KOS abstract (EMIS mirror, via fetch tool): the set of generalized critical values of a semialgebraic differentiable
  mapping has measure zero; in the complex polynomial case it is a proper algebraic set. KOS full text and the fibration statement: NOT READ.
- Holonomic closure. Sattelberger–Sturmfels, "D-modules and holonomic functions", arXiv 1910.01395 (https://ar5iv.arxiv.org/html/1910.01395): "The reason is that the singular locus
  of a holonomic D-ideal is an algebraic variety in ℂ^n." and "2.11 Proposition. For a holonomic function f : ℝ^n → ℂ, the definite integral F(x_1,…,x_{n−1}) = ∫_a^b f(x_1,…,x_n)dx_n is a
  holonomic function in n−1 variables, assuming the integral exists." (a, b constants; proof written for n = 2, "the general case being proven in the very same manner"; integration
  ideal cited to Takayama [Tak13, Thm 6.10.3]). Gelfand–Leray, Bernstein, Malgrange: no source read that states a real-analytic-density theorem.
- Gelfand–Leray function: a 2018-era arXiv note (found by search, not opened) defines J(t) = ∫_{f=t} ω/df for ω with compact support on fibres and says it is well-defined at regular
  values; real analyticity in t at regular values (AGV, Singularities of Differentiable Maps II) NOT READ.
What it gives the project: (a) For polynomial parameters a ∈ ℝ^m and polynomial g, the Gaussian expectation is holonomic in a, hence real-analytic off a proper algebraic hypersurface (the
reasoning requires "holonomic function" in the sense of 1910.01395: annihilated by a holonomic D-ideal and the Gaussian-times-algebraic integrand is holonomic: not verified in
the text read; indicator integrands and the singular-locus bookkeeping on non-compact domains are NOT covered by the quoted Prop 2.11). (b) The Valette–Valette/KOS statements show the exceptional
set K(f) for a semialgebraic map is small (dim < k), the natural candidate for Σ in a pushforward density statement, but they give only a fibration/triviality, not analytic dependence
of Gaussian-weighted fibre integrals; analytic dependence would additionally need analytic trivialisations with uniform Gaussian domination (the content of Lemma A-type bounds). So this item
does not close D4 for analytic or Pfaffian g; the hypotheses that would have to be checked in the polynomial case: semialgebraic f, K(f) ∪ (parameter-degenerate set) null, and the analytic
coefficient map c ↦ a(c) not landing inside the holonomic singular locus (W7 §4 point).

## 6. Not read / unverified (complete list)
CM11 PDF itself (read the ar5iv HTML of the arXiv version; arXiv version vs Duke printing numbering may differ); Lion–Rolin 1997/1998; Comte–Lion–Rolin 2000; Speissegger 1999 full text;
Lion–Speissegger Duke 2000 abstract; Le Gal–Rolin; Siciak 1969/70 and 1991 full texts; Saint-Raymond full text; Jarnicki–Pflug book; Boman's note; Bochnak 1970, Siciak 1970,
Bochnak–Siciak 1971; Sadullaev's original paper; van den Dries–Miller 1996; van den Dries, Tame topology; Krantz–Parks; KOS and Rabier full texts; AGV; Takayama; Opris full text.
