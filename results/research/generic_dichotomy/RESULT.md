# Generic-constants dichotomy for TP training limits — RESULT

Sources: worker files `W1_lemmaA.md` … `W8_certificate.md` (this directory), adversarial referee `W9_referee.md`,
setting and givens `FRAMEWORK.md`, plan and log `PLAN.md`. P450 / P452 results are quoted as givens (P452 is not yet
refereed; nothing below depends on it). Statements marked PROVED were checked by the lead and, where noted, by W9.

## 0. Verdict

**PARTIAL — PROVED in a large explicit class, REFUTED in the unrestricted form, OPEN at three named obstructions.**

Target (as asked): at fixed step k, every width-limit quantity N(c) of a TP training program with the listed
primitives and optimizers satisfies, on each component of an explicit open full-measure set, (D1) N ≡ 0 or (D2) Z(N)
is closed and null; and (C) a computable certificate decides which.

- **PROVED (Theorem B + members).** For every training program that has an *admissibility certificate* (carrier typing,
  §2), every limit scalar (moments, Ż coefficients, χ's, energies, ρ̄ numerators and energies, outer-kernel scalars) is
  real-analytic on an explicit open set Ω whose complement is closed and Lebesgue-null; hence on each component of Ω
  (D1) N ≡ 0 or (D2) Z(N) is closed and null, and NA holds on all or none of each component. The class contains:
  deep MLPs (≥ 1 hidden n×n matrix) with relu, leaky relu, abs, tanh, sigmoid, softplus, SiLU, GELU under SGD ± heavy
  ball ± weight decay on hidden matrices and readout, **any step k, any fixed batch B**, jointly in all constants
  without input bias and on the slice η_b/η_U fixed with it (Thm M1, W9-refereed). Lead-checked only (not refereed by
  W9): the same with Muon (M2); Adam / sign / Lion / relative-ε Adam on every hidden matrix except the top one, any k,
  B, history (M3a); one kernel step on a φ-fed input layer with strip-holomorphic φ (M4a); pre-norm residual nets with
  RMS/LayerNorm and frozen gains under SGD on every parameter (M5a). W9-refereed with gaps: non-gated pre-norm
  transformers (relu / GELU / SiLU MLP, softmax attention, LM head, CE, frozen gains) under SGD at every step, and
  under Adam on everything through the first update, under semantic hypotheses H-fresh, H-tok, H-α, H-ρ, H-V₁
  (B·P ≤ V − 1), α_res ≠ 0 (Thm T). Every member also needs the non-degeneracy of its pivots on the component.
  This is **larger than asked on two axes**: the activation may be any c-free Lipschitz φ with φ′ bounded and either
  continuous or piecewise constant with finitely many pieces (the proof never uses analyticity or o-minimality of φ:
  no Lemma P, no Cluckers–Miller), and Adam/sign/Lion kernels on hidden matrices are covered with arbitrary history
  and batch, including nested outer integrals (P450 §4.4 OPEN). It closes P450's OPEN cells "smooth non-polynomial φ
  at step ≥ 2", "relu / SGD", and "sign / Adam / Lion on hidden matrices" inside these architectures.
- **REFUTED (unrestricted).** The statement refuted: "for every program built from c-free Borel (even C^∞) activations
  of polynomial growth, every limit scalar is analytic off a closed null set". Counterexample X2: N(c) =
  E[g(h) relu(h − c)] with g Lipschitz, g′ = 1_K (K a fat Cantor set), c a threshold (a trained scalar bias, as in
  CE-3a), is non-analytic at every point of K, a positive-measure set with empty interior; X3: a C^∞ activation of
  quadratic growth gives N ≥ 0 with zero set exactly K. T4 refutes the same for the moving-direction *model*
  s(c) = E_Y β(Y, a(Y,c)) with a bounded entire slope (sin y + sin √2 y): analytic at no point of an interval; it is
  not shown to be a training program. No counterexample uses an engine primitive.
- **OPEN.** (O1) moving directions: two-layer nets at k ≥ 2, Adam on the top hidden matrix at k ≥ 2, kernel-trained
  input layers at k ≥ 2, weight decay on a φ-fed input layer, independent (η_U, η_b); (O2) superlinear shifts: SwiGLU
  past θ₀ under any optimizer, SGD-trained norm gains from the second update; (O1, attention) Adam on everything at the
  second update of a transformer. Sharpest obstructions in §6.
- **(C) Certificate.** D2 on a component is semi-decidable with a finite, checkable certificate (rational witness point
  with interval enclosures, or a nonzero jet at η = 0). D1 has sound certificates (symmetry, exact identities, disjoint
  supports) but no known complete one; full decision is impossible in Richardson-complete classes. The engine must
  report undetermined when neither certificate is found. One certificate settles one component only.

## 1. Setting (FRAMEWORK §1, §3)

Fixed step k, batch B, read points, width n → ∞, Gaussian init. Constants c ∈ U ⊂ ℝ^p open connected (lr multipliers,
init stds, residual multipliers, weight decays, relative ε̃; β's fixed). A limit scalar N(c) is any scalar of the TP
limit program (P450 NETSOR⊤⁺ with Outer instructions), identified with the width limit by P450 T1a Thm C under Tier 1
and NA (external premise; P450 refereed). Base: independent standard Gaussian blocks N_j (Cholesky pivots of each
matrix family and orientation, init blocks).

**Carrier chain at c₀.** X_j = D_j(c)N_j + m_j(c, X_{<j}), with (C1) D_j holomorphic on a polydisc Δ(c₀,R), real on
reals, D_j(c₀) invertible; (C2) m_j(·, y) holomorphic on Δ, real on reals, Borel in y, |m_j(c,y)| ≤ C(1+|y|) on Δ.
Density ρ_c(x) = Π_j N(x_j; m_j(c,x_{<j}), D_jD_jᵀ(c)) > 0 everywhere. A program variable is CF if it is a c-free
Borel function of X; CH if it is holomorphic in c with polynomial growth in x.

## 2. Theorems A and B

**Theorem A (W1 Thm A*, Cor A, Cor A′; W9: CORRECT; independently re-proved in W6 §1).**
Let (D_j, m_j) satisfy (C1), (C2h) [holomorphy only]. Fix R₁ ≤ R with
sup_{c ∈ Δ(c₀,R₁)} ‖D_j(c) − D_j(c₀)‖ ≤ 1/(8‖D_j(c₀)^{-1}‖) for every j (necessary: with D(c) = c, c₀ = 1, R₁ = 2,
m = 0, H = |x| the integral √(2/π)|c| is not analytic at 0 ∈ Δ(1,2); W10). Put M_j(y) := sup_{Δ(c₀,R₁)} |m_j(c,y) − m_j(c₀,y)|,
Λ := max_j ‖D_j(c₀)^{-1}‖². Let H(c,x) be Borel in x, holomorphic in c on Δ(c₀,R₁), G(x) := sup_c |H(c,x)|. If
 (E) ∃ τ > 0: E[G(X̃) exp(τ Σ_j M_j(X̃_{<j})²)] < ∞, with X̃ the c-free chain X̃_j = m_j(c₀,X̃_{<j}) + √3 D_j(c₀)Ñ_j,
then I(c) = ∫ H(c,x)ρ_c(x)dx is holomorphic on Δ(c₀, min(R₁, R₁√(τ/Λ))), hence real-analytic near c₀.
Under (C2) and |H| ≤ C(1+|x|)^q, (E) holds with explicit constants (Cor A). **Outer closure (Cor A′):** if
|H(c,y,x)| ≤ C(1+|y|)^{q₁}(1+|x|)^{q₂}, then F(c,y) = ∫H(c,y,x)ρ_c(x)dx is holomorphic on a polydisc independent of y,
jointly Borel, and |F| ≤ C′(1+|y|)^{q₁}. Chains concatenate and nest (W1 Prop C).
Hypotheses: (C1) necessary (E min(|c||N|,1); T3 Prop 1.3); holomorphy of H in c necessary (CE-3a); (E) sharp for the
absolute-integrability route (shift c·y² gives ∫|ρ_c| = ∞ for Im c ≠ 0) but **not** necessary for analyticity
(E h(κY₁Y₂+N) is analytic on κ ≠ 0 for every bounded Borel h, W1 §4(d), W5 §2); D_j must not depend on x_{<j} beyond a
scalar factor allowed by (E) (W6 E3). Lean: needs Osgood (separately holomorphic + continuous ⇒ holomorphic) in
several variables and holomorphic parameter integrals over ℂ^p, absent from Mathlib (W1 §6).
Proof: W1 §3 (Lemma D: |N_C(x)| ≤ (8/7)^K 3^{K/2} N(x; m₀, 3S₀) exp(‖D₀^{-1}‖²|δ|²) using the holomorphic factor
sgn det D₀ / det D(c), no square-root branch; Schwarz lemma on the shift; dominated convergence + Morera + Osgood).

**Companion lemmas (W1 §5, W2 §3.1; PROVED).** (NA-independence) for a c-free Borel A, P_c(X ∈ A) = 0 iff Leb(A) = 0,
for every c. (Lemma Z) a real-analytic f ≢ 0 on a connected open set has a closed null zero set (density-point
argument; the stratification into analytic submanifolds is quoted from Łojasiewicz, not needed).

**Admissibility (W2 §1.3, rules T1–T14).** A certificate assigns, per integral and per c₀ (equivalently per component,
since the side conditions are identities in c), a carrier chain such that: every argument of a non-polynomial map is
CF, or (rule SS) is V₀ + Σδ_q(c)B_q with V₀ CF, B_q bounded c-free and φ holomorphic with polynomial bound on a strip;
every vector in a shift is Tier 1 (linear growth: φ Lipschitz, φ′ bounded; no products of two unbounded vectors);
each outer kernel's scaled row variables are CF in the enclosing chain. The workhorse rule is **absorption by the
latest fresh coordinate** (T10): an argument V = α(c)N_t + m(c, X_{<t}) whose latest coordinate N_t is read by no other
non-polynomial argument becomes the carrier X_t := V (D = α), whatever the c-dependence of m; several arguments sharing
N_t need c-free proportionality (criterion PC), whose failure is (O1).

**Theorem B (W2 §3; W9: CORRECT WITH GAPS, gaps filled below).** Let P be a Tier-1 program with an admissibility
certificate, whose Ż coefficients satisfy property Γ (W2 §2.3: each is a finite sum of analytic scalars times
E[(CF Borel) × (CH_poly)], the regression form; Stein's identity for smooth maps, P450's definition for Borel maps). Define Ω_0 := U and, instruction by instruction, Ω_i := Ω_{i−1} minus the zero sets, on the components of
Ω_{i−1} where they are ≢ 0, of the removal functions of instruction i (pivots ϖ, carrier scales det D, normaliser
energies when ε_norm = 0, scalars read by sign-type maps, singular values of scalar functions, Muon Frobenius norms);
Ω := Ω_T. Then (1) Ω is open and U ∖ Ω is closed and null; (2) every limit scalar is real-analytic on Ω; (3) on each
component C of Ω each scalar N is ≡ 0 on C or Z(N|_C) is closed and null; (4) NA holds on all of C or on none of it.
Proof: induction over instructions (W2 §3.2): each integral, written in the certificate's chain, has an integrand
holomorphic in c with polynomial growth, so Theorem A applies; Lemma Z and countable components give (1), (3); (4)
from NA-independence. Fixes from W9: removal functions are defined on the previous stage's good set (the
non-degeneracy hypothesis is "pivot ≢ 0 on each component of Ω_{i−1}", not "on a component of U"); a term whose χ is
≡ 0 on a component is dropped (no χ removal needed there). Necessary removals: η = 0, χ = 0, pivots = 0 (T3 Prop 1.3:
a fresh-coordinate scale → 0 leaves C^∞ but not analyticity).

**NA in the members (W9 §1.4, replacing W2 §3.4's corollary, which is false for general Borel φ′).** If φ′ is
continuous (smooth φ) NA is vacuous; if φ′ is piecewise constant with finitely many pieces (relu, leaky relu, abs):
fixing the backward carriers, the input-layer argument A_{k′}(x) is affine in X_U with gradient x̃ ≠ 0 on each of
finitely many polyhedral cells, so {A ∈ S} is null; forward carriers have positive density. Hence NA holds on all of
Ω_M1 and Ω_M5 for these φ′ (a member-level argument, not part of Theorem B), and the P450 identification applies
there. For a general Borel φ′ with a fat discontinuity set NA fails. NA for the sign-type kernel reads of M3 / M4a
(the event {G = 0} for the kernel argument G) is not argued beyond P450's structural-zero reading: those members are
stated for the analytic recursion, and their identification with width limits additionally assumes NA there.

## 3. Members (Lean-formalisable statements; every hypothesis marked)

Notation (W2 §4): input layer U ∈ ℝ^{n×d} (+ bias b), hidden W_1..W_L (L ≥ 1), readout v (μP mean-field scaling),
loss ℓ with ℓ′(·,y) real-analytic; φ ∈ 𝒜 := {relu, leaky relu, abs, tanh, sigmoid, softplus, SiLU, GELU} (more
generally: c-free, Lipschitz, φ′ bounded and either continuous or piecewise constant with finitely many pieces).
Removal list R_M1: forward pivots of every hidden family at every distinct input (all steps ≤ k, batch ∪ reads),
backward pivots of every Wᵀ family at every (l, u), χ_u^{(l)} where ≢ 0.

**Thm M1 (deep MLP, SGD) — PROVED (W2 §5; W9 CORRECT WITH GAPS, filled).** For every k, B, read set, L ≥ 1, φ ∈ 𝒜,
SGD ± heavy ball (β fixed) ± weight decay on hidden matrices and v, with η_b/η_U = ρ fixed and no decay on U, b:
Theorem B's conclusions hold on Ω_M1 := U ∖ (zero sets of R_M1). Without input bias the ray condition disappears
(the coefficient ξ_u·x is c-free), so the statement is joint in all constants.
Hypotheses: L ≥ 1 necessary for this proof (L = 0 is (O1)); ρ fixed and no decay on U, b necessary for this proof
(PC fails, W2 §5.5; not refuted); φ′ bounded necessary for this proof (Tier 1 / (C2)); **pivot non-degeneracy
necessary for this proof**: every pivot is ≢ 0 on each component of the previous stage's good set. A pivot ≡ 0 is
covered only when the linear relation it creates has c-free coefficients (W2 §3.5(iii)); with a non-constant relation
the component is untyped and is excluded from the theorem (then U ∖ Ω need not be null).
Fixed batch: the same B examples at every step (fresh batches are P452's topic, out of scope).
Bookkeeping (W10): forward coordinates are each read by one non-polynomial argument; a backward carrier X_{lu} is
read by many arguments A_{k′}(x), always with c-free coefficients θ_{k′lu}(ξ_u·x + ρ)φ′(A_l(ξ_u)), which is what PC
permits.
Key steps: hidden pre-activations are absorbed by their own fresh forward pivot; the input-layer argument
A_{k′}(x) = x̃·X_U − Σ_{l<k′,u} θ_{k′lu}(ξ_u·x + ρ) φ′(A_l(ξ_u)) X_{lu} is a c-free function of the carriers
X_{lu} := η_U χ_u^{(l)} W_1^{(l)ᵀ}δ_1^{(l)}(u) (fresh backward coordinate of W_1ᵀ, scale η_U χ s π^b); the readout v₀ is
never a carrier, it enters only shifts and polynomial factors (W9 1a: no second use of any coordinate).

**Thm M2 (Muon on hidden matrices) — PROVED (W2 §6, lead-checked).** As M1, removing also the zero sets of the
momentum matrices' Frobenius limits; the Newton–Schulz update is A Q′ Bᵀ/n with Q′ polynomial in Gram scalars over
powers of the Frobenius norm (P450's exact reduction, H-Mu). Muon on U is not covered.

**Thm M3 (outer kernels on hidden matrices) — M3a PROVED (W2 §7, lead-checked; not in W9's scope), M3b boundary.**
(M3a) Adam (Q₀), sign, Lion, relative-ε Adam (ε̃(c) analytic, Re ε̃ > 0) on any subset of the hidden matrices that
excludes the top one W_L; any k, B, history; U, b, v under SGD as in M1 or frozen: conclusions of M1 on Ω_M1.
Carriers: scaled rows χ_u^{(l)}g_i^{(l)}(u) of the fresh W_{i+1}ᵀ coordinates; kernel outputs are bounded and
holomorphic in c uniformly in the row variable (Cor A′, q₁ = 0) and are absorbed in the next forward pivot.
(M3b) W_L kernel-trained: PROVED for k ≤ 1 (any B), and for all k when ℓ′ is c-free and v frozen. OPEN for k ≥ 2 with
χ^{(1)}/χ^{(0)} non-constant: the single readout coordinate v₀ enters Q₀(A_0, τ(c)A_1), τ = χ^{(1)}/χ^{(0)}.

**Thm M4a (kernel on the input layer, one step) — PROVED (W2 §8, lead-checked).** U, b trained by Q₀ / sign / Lion /
relative-ε for k = 1, any B, φ strip-holomorphic with |φ| ≤ C(1+|z|), |φ′| ≤ C on the strip (tanh, sigmoid,
softplus, SiLU, GELU), L ≥ 0: rule SS (bounded analytic shift −ηQ of a strip-holomorphic φ). k ≥ 2 or relu with
B ≥ 2: OPEN (O1: φ′(A_1(c)) enters the second kernel's argument).

**Thm M5a (residual + norms, SGD) — PROVED (W2 §9.2, lead-checked).** Pre-norm residual blocks
x_t = x_{t−1} + α_t W_2^{(t)}φ(W_1^{(t)}Nrm(x_{t−1})), RMSNorm or LayerNorm without trained gains, ε_norm ≥ 0, SGD ± hb
± wd on every parameter **with independent lrs and decay on the embedding**: conclusions of Theorem B on U minus
pivots and (if ε_norm = 0) energies. Reason: no non-polynomial map reads a trained init vector; every φ-argument
has a fresh pivot. Kernel-trained matrices other than the last stream writer: carrier table only (W2 §9.3, OUTLINE).

**Thm T (non-gated pre-norm transformer) — PROVED under the non-degeneracy hypotheses (W3 §1–§5; W9 CORRECT WITH
GAPS).** Fixed P positions (causal or bidirectional), B, V; token embeddings, softmax attention over scalar scores,
relu / GELU / SiLU MLP, RMSNorm with frozen gains, LM head, CE.
(T-S) SGD ± momentum ± wd on everything, any k: Theorem B holds on Ω_T := U minus pivots of every hidden family
(H-fresh), α_res = 0, and the rank conditions H-tok (repeated tokens in block-1 attention columns).
(T-A) Adam / sign / Lion on everything: Theorem B holds for every scalar up to level L1 (θ₁ forward/backward and the
first update's outputs) under H-fresh, H-tok, H-α (invertible attention matrix at θ₁), H-ρ (constant rank of the
softmax-Jacobian factorisation dS = ABᵀ), H-V₁ (B·P ≤ V − 1, conservative). Level L2: OPEN (§6).
H-fresh, H-tok, H-ρ are semantic (pivot / rank ≢ 0 on the component); they are checked by the same evaluation
certificate as D2 (a certified positive pivot at the witness point), §4.

## 4. Certificate (C) (W8; lead-checked)

**C1 computability — PROVED.** Every limit scalar of an admissible program with the §1 primitives is a computable real
with certified enclosures (Darboux enclosures on Gaussian cubes + explicit Gaussian tails; termination by dominated
convergence under NA, which the member proofs give on all of Ω_M1, Ω_M5). Cost is exponential in the number of nested coordinates:
a computability theorem, not an algorithm the engine should run at scale.
**C2 evaluation certificate — PROVED.** A rational c* with certified enclosures excluding 0 for every removal function
(pivots, scales, energies, sign-read scalars, Frobenius norms) and for N(c*) proves c* ∈ Ω and N ≢ 0 on the component
of c*, hence D2 there. To transfer the verdict to the user's tuned c₀ the certificate must also show that c₀ lies in
the same component: a chain of certified boxes from c* to c₀ inside Ω (each box with removal functions bounded away
from 0), or c* := c₀ itself.
**C3 completeness — PROVED relative to C1.** D2 is r.e. per component; D1 is co-r.e.; D1 decidable iff r.e.
**Jet certificate at η = 0 — PROVED.** For smooth φ (T3 Thm 1.1: C^∞ at η = 0 with formal jets): if the leading jets of
the Gram determinants Δ_j(t) are nonzero, the small-t segment of the ray lies in one component of Ω; a nonzero jet of N
then gives D2 on that component. A zero jet decides nothing. P450 level-0/1/2 certificates play this role for relu /
sign-type optimizers, one-way, on the small-t component.
**Components.** One certificate gives D2 on its own component only; verdicts can differ across a wall
(E[relu(β+Z)relu(β−Z)] ≡ 0 for β ≤ 0, > 0 for β > 0). "One component per sign pattern" is false in general.
The engine should report the wall list (removal functions), per (N, component) a status — D2 (witness + box chain),
D1 (certificate type), or undetermined — and the direct enclosure at the tuned c₀, which is stronger.
**D1.** Sound certificate rules: symmetry/involution (P450 C1–C8), pointwise rewrite, Gaussian integration by parts
(Stein zeros), disjoint supports, L²-dependence. D1 ⇔ all jets vanish at one point ⇔ N = 0 on a set of positive
measure. D1 decidable for the polynomial class (P448/P450 Thm 3.1); for the engine's primitives OPEN; undecidable for
Richardson-complete classes (P450 T2 Thm 4.4; whether those classes are admissible was not checked).

**In-law form (W8 Thm L — PROVED under (L1)–(L3)).** (L1) the degenerate scalars' CLT-scale limit ξ ~ N(0, Γ(c)) with
Γ analytic, positive definite; (L2) finitely many c-free open regime sets O_e of full measure; (L3) each regime a
deterministic admissible program. Then p_e(c) = P(ξ ∈ O_e) is analytic and > 0 on the component, and off a closed null
set P_c(ρ̄ = 0) = Σ_{e: ρ̄^e ≡ 0} p_e(c). So the atom at 0 is analytic and lies strictly in (0,1) on the whole component
when some but not all regimes are ≡ 0 (consistent with Program G's atom ½). (L1), (L2) necessary (arcsin ρ at ρ → 1;
CE-3b moving boundary). For the engine "(LA) in law" means P(ρ̄ ≠ 0) = 1 iff every regime has a D2 certificate.
P452 T4a (CLT at fixed ε̃ > 0 given (RS), unrefereed) is the natural source of (L1) for Adam with ε.

## 5. Counterexamples (checked by hand; W9 re-checked T4, E2, X2)

| # | Example | Refutes | Engine primitive? |
|---|---|---|---|
| X2 (W6) | g Lipschitz, g′ = 1_K, K fat Cantor; N(c) = E[g(h) relu(h − c)] non-analytic at every point of K | dichotomy for non-tame activations (non-analytic set of positive measure, empty interior) | no |
| X3 (W6) | C^∞ activation (Whitney) with N ≥ 0, Z(N) = K | "zero set closed null" for C^∞ non-tame activations | no |
| T4 (W4) | s(c) = (2π)^{−1/2}E|c − sin Y − sin √2 Y|: s″ ∝ density of R(Y), unbounded near a dense set of critical values in an interval | moving-direction dichotomy with bounded entire slopes; route "exceptional c = critical values" (closure can have interior) | no (sin); W9 fixed a constant (η′ ≤ mη/32) |
| E2 (W5) | E[h(κY₁Y₂+N)ψ(Y₁Y₂)], h, ψ lacunary cosine series: non-analytic at κ₀ ≠ 0 | Lemma A with polynomial-growth shifts | no |
| W6 §3 | M(b) = E relu(tanh h − b): C^∞, flat, ≡ 0 for b ≥ 1, > 0 for b < 1; relu(SiLU h − b): √-branch at SiLU's minimum | nothing; shows Ω must also remove kink coincidences, (asymptotic) critical values of thresholded activations | yes, realisable with a trained scalar b, as CE-3a |
| CE-3a, CE-3b, T3 Prop 1.3 (given) | two c-shifts on one coordinate; quadratic shift; scale → 0 | necessity of PC, (C2), (C1) | yes |

Tameness: the engine's primitives are definable in an o-minimal structure (semialgebraic: relu, leaky relu, abs;
ℝ_exp: tanh, sigmoid, softplus, SiLU; Pfaffian closure: GELU), which kills the mechanisms of T4, X2, X3 (finitely many
critical values / pieces). This does not prove the dichotomy for tame primitives outside the admissible class; it shows
any general statement must assume tameness.

## 6. Open problems, with the sharpest obstruction known

1. **(O1) moving direction.** Canonical model s(c) = E_Y[β(Y, Σ_l λ_l(c)g_l(Y))], β(y,a) = E_V h(y, aV), non-analytic in
   a at 0. Proved: cone case g_l ≥ 0, λ_l(c₀) > 0, any Borel h, g (W4 T1); one-dimensional Y with polynomial / dominated
   g (W4 T2, T2′: exceptional set closed, null, discrete in one variable). Open: Y of dimension ≥ 2 with tame g and mixed
   signs; fibrewise T2 fails on the fibre-collision hypersurface. TP instances: two-layer nets at k ≥ 2 (P452 T1.3 and
   R2-D D1 cover one SGD step along lr rays), Adam on the top hidden matrix at k ≥ 2 (Q₀(A_0, τ(c)A_1)), kernel-trained
   input layers at k ≥ 2, decay on a φ-fed input layer, independent (η_U, η_b), the last stream writer under Adam.
   Next: Gelfand–Leray forms with Gaussian weight, or the o-minimal Pfaffian-closure route (W7 item 3).
2. **(O2) superlinear shifts / tilted gate.** SwiGLU: Ż^{W_downᵀ dx} = γ SiLU(a)⊙b has quadratic growth and enters
   the gate argument. Proved: hidden-scale form T₀(y)Λ(c)ζ (W5 T4), sign-type tilts (T5), SwiGLU at θ₁ when γ ≡ 0 and
   the batch coupling is proportional to a fixed matrix (B = 1). Open model problem (W5 §6):
   K(α, β) = E[Φ(αA − βB)] with two non-proportional analytic coefficients, where the sector-bounded continuation fails.
   SGD-trained norm gains from the second update reduce to the same problem when the gain-scaled vector feeds φ.
3. **(O1, attention / LM head under Adam at the second update.)** Block-1 W_Q/W_K/W_V columns come only from the
   embeddings (one source, two CF-required variables with a c-dependent relation); a trained LM head needs V ≤ B·P for
   its shift part and B·P ≤ V − 1 for its row part (W3 §2).
4. **Analyticity without tameness of the integrand in D4's class** (W7): ℝ_an,exp / Pfaffian parametric Gaussian
   integrals (tanh-type) analytic off a closed null set — no published theorem found; would follow from an analytic
   cell decomposition for the Pfaffian closure P(ℝ_an,exp).
5. **D1 completeness** for the engine's primitives, and whether a flat nonzero N occurs in the engine class (makes the
   jet certificate incomplete).

**D4 (P450 R2-D) is now unconditional (W7, lead-checked).** Its conclusion (Gaussian expectations of globally
subanalytic integrands of polynomial growth with analytic parameter dependence are analytic off a closed null set)
follows from Cluckers–Miller, Duke 2011, Thm 1.3 and Thm 3.11 (arXiv 0911.4373), after repairing step 3's α ≡ 0 case
(expand units in t = σ^{1/q}, group (ρ, s) classes, real boundedness forces the singular classes' coefficients to
vanish, identity theorem, dominated convergence). Residual risk: CM11 Def 3.4 was read through a summary, not
verbatim; confirm before it enters a Lean claim. Cor D4.1 remains conditional on GNA′ and T1c Thm 3.3's induction.

## 7. Engine consequences

**What Theorem B gives the engine.** At fixed k, a limit scalar that is ≢ 0 on the component of Ω containing the
constants is nonzero off a closed null set of analytic walls; a D2 certificate proves ≢ 0, a D1 certificate proves a
structural zero, otherwise undetermined. It proves nonvanishing only, not signs, not uniform constant factors, not
statements about a step that grows with the width. Per Stated premise (texts on origin/master, 2026-12-10):
- `READOUT_COHERENCE_GENERIC` (`tensor_engine/assumptions.py`, "coherence coefficient (1/n)Σ_j Z_W,j dx_j bounded
  away from zero", generic constants): **discharged** at fixed k in the proved class — the coefficient's limit is a
  limit scalar; on a D2-certified component it is nonzero for a.e. constants.
- `MOMENTUM_NONCANCELLATION` ("leading coefficients of different steps do not cancel"): **discharged** at fixed k in
  the proved class — the summed leading coefficient is a limit scalar.
- `SUMMED_BACKWARD_NONCANCELLATION`: the non-cancellation half (the summed Ż and CLT parts do not cancel) is
  **discharged** at fixed k where the summed coefficient is a limit scalar; the "not coherently past a constant" half
  is an upper scale bound, not addressed.
- `PRODUCT_CHANGE_MOMENTS` ("within constant factors"): only the lower-bound half (the term's limit mean square is
  nonzero) follows, a.e. at fixed k; the uniform upper half is not addressed. **Partially discharged.**
- `NONCANCELLING_CHANGE_TERMS` ("pairwise nonnegatively correlated"): a sign premise, **not proved**. Its use
  (`noncancel_sum`: each term attained) can be **replaced** by the weaker, now proved, premise "the sum's leading
  coefficient is ≢ 0 on the component" (generic nonvanishing of a limit scalar), which a D2 certificate checks.
- `TRAINED_ALIGNMENT` (`tensor_engine/onset.py`, "attainment step undetermined", may grow with the width): **not
  discharged**, k is not fixed there. Theorem B supports the p450_followups replacement "alignment from step 2": at
  fixed k = 2 the alignment scalar is ≢ 0 (D2-certified) or ≡ 0 (D1) per component; whether a fixed k suffices is
  the separate, open, part. In the OPEN cells (SwiGLU, two-layer k ≥ 2, Adam on the top matrix at k ≥ 2,
transformer Adam at L2) nothing is discharged; the premises stay as they are. For the release models (Llama-type
SwiGLU + AdamW) **nothing is discharged yet**: O2 is the blocking item.
Scope sentence for reports: "nonzero for a.e. constants on this component; no claim across a wall".

**What the verified core would check (one certificate per derivation).**
(i) *Admissibility certificate*: a finite derivation in rules T1–T14 — per integral a chain (block order, scale
expressions s_j, shift expressions m_j, PC coefficients β_V, μ_V), each side condition a syntactic identity
(c-freeness of β_V, μ_V; Tier-1 growth by syntax; "every non-polynomial argument is CF or SS") — plus the removal list.
This is a type-checking problem on the program text, decidable, and the right object for the Lean core (soundness =
Theorem B; its analytic input = Theorem A).
(ii) *Nonvanishing witness*: a rational c*, certified positive enclosures of the removal functions at c* (this also
discharges H-fresh / H-tok / H-ρ), and an enclosure of N(c*) excluding 0 — or a nonzero jet coefficient at η = 0 with
nonzero Gram-determinant jets. (iii) *D1 certificates* by the sound rules of §4. Absent (ii) and (iii): undetermined.
The p450_followups replacement of `TRAINED_ALIGNMENT` ("alignment from step 2") becomes, in the proved class, a
D2-certified statement per component instead of a Stated premise.

## 8. Lean-formalisable statements (sketch)

- `lemmaA`: ∀ (D : Fin J → ℂ^p → Matrix) (m : Fin J → ℂ^p → (ℝ^K_{<j}) → ℂ^{K_j}) (H : ℂ^p → ℝ^K → ℂ),
  [hD : ∀ j, AnalyticOn D j (ball c₀ R) ∧ IsUnit (D j c₀)] [hm : holomorphic in c, Borel in y, linear bound]
  [hH : holomorphic in c, Borel in x, polynomial bound] → AnalyticAt ℝ (fun c => ∫ x, H c x * ρ c x) c₀.
- `zeroSet_null`: AnalyticOnNhd ℝ f C → IsConnected C → IsOpen C → (∃ x ∈ C, f x ≠ 0) → volume (C ∩ f⁻¹{0}) = 0
  ∧ IsClosed (relative).
- `theoremB`: ∀ P : Program, Admissible P cert → TierOne P → let Ω := goodSet P cert;
  IsOpen Ω ∧ volume (U \ Ω) = 0 ∧ ∀ N ∈ scalars P, AnalyticOnNhd ℝ N Ω ∧ ∀ C ∈ components Ω, (∀ c ∈ C, N c = 0) ∨
  volume (C ∩ N⁻¹{0}) = 0. `Admissible` is the decidable typing of §2; `goodSet` is computed from the removal list.
- `memberM1 : Admissible (mlpSGD k B L φ ρ) (certM1 …)` for φ ∈ 𝒜 — a finite derivation per (k, B, L).
Missing Mathlib pieces: several-variable Osgood and holomorphic parameter integrals over polydiscs; complex Gaussian
densities with complex mean. The TP Master Theorem identification stays an external premise (P450 T1a Thm C).

## 9. Referee record

W9 (adversarial, W1–W4 headline claims): Theorem A CORRECT; M1 + Theorem B CORRECT WITH GAPS (NA corollary false for
general Borel φ′ — replaced by the finite-piece argument in §2; "any Borel φ" narrowed to Lipschitz φ with φ′ its
derivative; pivot hypothesis re-typed on the previous stage's good set; property Γ is an external P450 premise
affecting only the identification with width limits); T4 CORRECT after a constant fix; E2, X2 CORRECT; Thm T CORRECT
WITH GAPS (H-tok added to the hypothesis list; H-fresh semantic, checked by the evaluation certificate). Not refereed
by W9: M2, M3, M4a, M5a, W4 T1/T2, W5 T4/T5, W6 X3, W7, W8 — lead-checked only. Cold referee of this document: §10.

## 10. Cold referee (W10, `W10_cold_referee.md`)

Verdict: **ACCEPT WITH CORRECTIONS.** Re-derived independently: Lemma D and Theorem A's domination, Lemma Z, Theorem
B's Ω induction (well-typed, countable components, U ∖ Ω closed and null), M1's input-layer and hidden carriers (no
second use of any coordinate), X2, X3, T4. Must-fix items, all applied above: (1) Theorem A lacked the radius condition
on D_j (counterexample D = c, c₀ = 1, R₁ = 2); (2) §7 overclaimed discharges (sign, constant-factor and growing-step
premises) — rewritten premise by premise; (3) pivot non-degeneracy is necessary, not convenience, and Thm T's semantic
hypotheses belong in §0. Should-fix items applied: property Γ listed in Theorem B; lead-checked-only members tagged in
§0; NA for kernel reads scoped; activation class stated exactly; the refuted statement stated; C2's path from c* to
c₀; fixed batch. Minor: D4's citation still read via summary (§6 says so).
