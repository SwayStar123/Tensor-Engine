# I2: inventory B (momentum, trained alignment, INIT_NONATOMIC, every new Stated premise of spec v2/v3)
Read-only; nothing run. Sources (all `git show`): master = origin/master 15411d06e4-era; PA = origin/pro-answers.
Abbrev: spec v3 = `PA:results/specs/p450_followups_v3.md` (v3), v2 = `.../p450_followups_v2.md`; RES = `PA:results/research/
onset_open_problems/RESULT.md`; DICH = `PA:results/research/generic_dichotomy/RESULT.md`; DREF = `PA:results/audits/dichotomy_referee.md`;
T3 = `PA:results/pro_answers/P452/T3.md`; CLT = `PA:results/research/trained_clt_release/RESULT.md`. Marks: QUOTED (path:line),
PROVED (argument given here), CONJECTURE. "Fixed-k scalar" = a scalar function of (constants, data pattern) obtained as an expectation /
recursion of expectations of limiting per-coordinate random variables of the TP program at fixed step k, batch B, positions P, depth L.
## 0. Common frame (what every "nonzero" below is made of)
- QUOTED: the FB reduction. "FB run = a program P_δ of P450's class with the data as n-independent constants" (T3:13). Alignment at
  step k is "(LA)": P(|ρ_k| ≥ |ρ̄|/2) → 1 (T1c, `PA:results/pro_answers/P450/T1c.md:75`), ρ_k the alignment ratio of a sum S.
- ρ̄ at fixed k and fixed lr t is the n→∞ limit of ρ_k, an expectation of the limit variables of the TP program run k−1 steps
  (n→∞ first, then t fixed). At small lr, T3 Thm 2.1 gives the t→0 limit: "scalar type E[F₁^*F₂^*]/(‖F₁^*‖‖F₂^*‖; matrix–vector type
  ‖E_s[ψ_*^{(k)}Z^b]‖_{L²(r)}/(‖ψ_*^{(k)}‖‖Z^b‖)" (T3:105-107), with ψ_*^{(k)} = (D*_{k−1})_W, D* = −η̂ Σ_{m<k} U_*^{(m)},
  U_*^{(m)} = Q₀(G₀^{(1)},…,G₀^{(m)}) (T3:96-99). Q₀ is an entrywise map (Adam: Σ a_l g_l/√Σ b_l g_l²; sign; Lion; Muon matrix-NS).
- DIMENSION (PROVED by reading T3:96-107): the base randomness is the TP variable family of the unrolled program: one fresh
  Gaussian pivot per (matmul, orientation, batch input, position, step) that is not in the span of earlier vectors. So the integration
  dimension grows ~ linearly in k·B·P·(#matrices·L), and a matrix entry's gradient is a function of a (row block r, column block s) pair.
  Adam/sign/Lion entrywise maps of G₀^{(l)}(r,s) inside E_s[...] then E_r[(...)²] are NESTED integrals (DICH calls these "nested outer
  integrals (P450 §4.4 OPEN)" and says they are covered in M3a, DICH:30-31). DICH C1: "Cost is exponential in the number of nested
  coordinates: a computability theorem, not an algorithm the engine should run at scale." (DICH:182).
- Gaussian structure: each new vector is Gaussian conditionally on the earlier ones (mixture), later layers are nonlinear (relu, softmax,
  norm, top-k) functions of it. So it is a finite-dim integral of a piecewise-smooth function against an explicit Gaussian mixture,
  not "finitely many jointly Gaussian coordinates" except for the first step / linear parts. At fixed (k, B, P, L) it is finite-dim.
- Strongest relevant existing statement (QUOTED, DICH:184-188): "C2 evaluation certificate — PROVED. A rational c* with certified
  enclosures excluding 0 for every removal function (pivots, scales, energies, sign-read scalars, Frobenius norms) and for N(c*) proves
  c* ∈ Ω and N ≢ 0 on the component of c*... or c* := c₀ itself." And DREF: "certify by a C2 enclosure at c₀ itself, which needs no
  dichotomy" (DREF:104). So the compute-not-prove idea is already the DICH route for premises about limit scalars at fixed k.
  What it can never cover (DICH:262): "not signs, not uniform constant factors, not statements about a step that grows with the width."
## 1. MOMENTUM_NONCANCELLATION (master only; attached in `step_damping.py:187`)
(a) QUOTED `origin/master:tensor_engine/assumptions.py:1240-1244`: "The leading exponent of the filtered gradient numerator is the largest
exponent in its history; leading coefficients of different steps do not cancel." Attachment: `step_damping._damping` adds it to
`derivation.stated` for every call (`step_damping.py:185-187`), default `damping(derivation, optimizer, steps: int = 3)` (:177).
Also cited as "a coefficient-level `momentum numerator noncancellation`" in ATTAINED_STEP_MAGNITUDE (`assumptions.py:1405`), and v-specs
propose it on the THRESHOLD row-cut path (`PA:results/pro_answers/verify/P214.md` item 2: "Probe: an exactly cancelling step-2 gradient
zeroes pre at r = 100"). It is NOT attached in `onset.py`/`calculus.py` (grep: only step_damping, assumptions, formalization map).
(b) Quantity. Let g_l be a trained parameter's gradient at θ_{l−1}, l ≤ k, with engine exponent e_l (rms ≍ n^{e_l}) and normalised
per-coordinate limit Γ_l := lim n^{−e_l} g_l (a random variable of the TP program, coordinates indexed by the (r,s) variables).
The filtered numerator is N_k = Σ_{l≤k} h_{k,l} g_l with h from the transform's linear filter (`Transform.filtered`, `form.filter`):
Adam bias-corrected m̂: h_{k,l} ∝ (1−β₁)β₁^{k−l}; heavy ball β^{k−l}; Lion argument β₁m_{k−1} + (1−β₁)g_k with m_{k−1} the β₂-EMA
(`calculus.py` Lion `filtered`: "b1 m + (1 - b1) g, then m <- b2 m + (1 - b2) g"). Let M = argmax_l e_l. PROVED (trivial): ord N_k ≤
max e_l, and the premise says equality. Leading coefficient: C_k := Σ_{l∈M} h_{k,l} Γ_l. The premise ⇔ ‖C_k‖_{L²} > 0, i.e. the
quadratic form Σ_{l,m∈M} h_l h_m E[Γ_l Γ_m] > 0 (a scalar: a quadratic form in the Gram of the limit gradient variables on the
max-exponent steps, weighted by the fixed filter weights). Steps with e_l < max never matter (no cancellation possible across different
exponents: PROVED, the lower-exponent terms are o of the leader). If |M| = 1: C_k = h Γ_l, nonzero iff e_l is attained, i.e. the
premise reduces to "the engine's exponent for that gradient is attained" (the engine's `Estimate.status` can be "upper_bound").
CAVEAT (PROVED by definition): the tie set M and the exponents e_l are width-exponent statements; only the C_k test is a limit scalar.
Exact cancellation (PROVED, direct): C_k = 0 iff Σ_{l∈M} h_l Γ_l = 0 a.s., e.g. M = {1,2}: Γ₂ = −(h₁/h₂)Γ₁ coordinatewise.
 - Adam, k=2: m_2 = β₁(1−β₁)g₁ + (1−β₁)g₂ so the numerator dies iff g₂ = −β₁ g₁ (equal exponents, opposite sign, ratio β₁).
 - Lion, k=2: QUOTED T3:212 "Lion: the step-2 argument is ḡ₁[β₁(1−β₂) − (1−β₁)λ]" (g₂ = −λg₁): zero at one ratio λ.
 - Heavy ball, k=2: numerator βg₁ + g₂ dies iff g₂ = −βg₁; for k=3, iff g₃ + βg₂ + β²g₁ = 0 (any such linear relation among equal-exponent steps).
 - A related but different cancellation (of NORMALISED updates over steps, not the numerator): QUOTED T3:207-211 table, "Adam only at
   one ratio λ*(β) ≥ 1 (exists iff β₂ > β₁(2+β₁))" (T3:14). Do not conflate with the premise.
 It is a codimension-1 event in the constants (the ratio λ = −g₂/g₁ is a function of lr multipliers): generic nonzero, exactly zero at
 isolated values (e.g. a sign-flipping residual overshoot; CONJECTURE that this occurs in practice at user constants).
(c) Dimension. The premise itself needs only second moments E[Γ_lΓ_m] (no nested integral for the test) but Γ_l for l ≥ 2 is the gradient
at θ_{l−1}: it contains l−1 updates U_*, each an entrywise nonlinear map of earlier gradient coordinates ⇒ nesting depth l−1 (k=2: one
level; k=3: two). Dimension: the unrolled program's Gaussian pivots for l batches. Fixed-k scalar: YES when every e_l in M is the
TP-limit scale (e=0 in normalised units). If the leading exponent is a CLT-scale (n^{−1/2}) or a log-corrected one, Γ is not a plain
TP-limit scalar (needs the CLT-level covariance, P450 T4a/T4b), so NOT covered by fixed-k TP evaluation. Non-finite parts: the
exponent bookkeeping and the tie set M (engine LP, exact rationals; a width statement) and any k(n).
(d) Finite-dimensional: yes at fixed k, B, P, L in the proved class; not for attention-softmax/top-k at k ≥ 2 beyond the M-cells (DREF).
(e) Data dependence: through Γ_l(δ): the input Gram/token-coincidence pattern and labels of batches 1..l. A fixed-batch statement
(`dichotomy` setting: "a fixed batch repeated at each step", DREF finding 9) does not transfer to fresh batches (T3 Lemma 1.1 repairs
it per δ, but the premise then holds per δ, and cancellation is a data event: T3:207, Lion positive data probability for every β).
(f) Theorem-chase verdicts. QUOTED DICH:266-267: "`MOMENTUM_NONCANCELLATION` ... **discharged** at fixed k in the proved class — the
summed leading coefficient is a limit scalar." The referee DOWNGRADES: DREF:95 "**Not discharged.** Cannot certify at c₀ (only a C2
enclosure at c₀ can). For Adam, reachable only on M3a matrices; Adam on everything at k ≥ 2 is outside" and DREF fix: "reduced to a
per-component nonvanishing certificate, at fixed (k, B, P, L, V), in the proved class" (DREF:101). W10 cold referee: "`MOMENTUM_
NONCANCELLATION` is a statement about leading exponents of a general parameterisation". So the compute route directly fits: the C2
evaluation at c₀ replaces the a.e. theorem. It does not touch the exponent/tie part nor steps beyond the `steps=3` the damping module reads.
## 2. TRAINED_ALIGNMENT ("attainment step undetermined")
(a) QUOTED `origin/master:tensor_engine/onset.py:62-70`: "onset reads every step's gradients and changes from step 2 at the training
scale ...: the alignment training builds (a sum aligned once trained, e.g. a scan's or a depth read's value sums) as built by the first
update. The orders listed (`Orders.trained_alignment`) differ at the recurrence's fixed point from the same recurrence at the init-scale
coherence throughout (`Orders.lower`), so they rest on that alignment, and the step it is built by is not derived: it may grow with
the width, so `Orders.fixed_point` is where the recurrence stabilises and those orders hold from it only if the alignment is built by
then." todo (`master:docs/todo.md:617`): "Not a solver statement: needs (i) the training-scale recurrence proved an upper bound at every
step and (ii) a per-primitive Θ(1) lower bound on alignment built k steps after a path's first update, carried by a third recurrence
that must reach the aligned fixed point at a width-independent step." Usage: 130 models / 566 uses (todo). Code: `onset.py:1142-1154`,
`Orders.trained_alignment`, `Orders.fixed_point()` (:782-791, an int from the exponent recurrence, width-independent by construction).
The experiment `experiments/onset_attainment.py` measures finite-width slopes at later steps, it never derives the step.
(b) Quantity. For each listed sum S (a contraction over the growing axis, e.g. Σ_j a_j b_j) and step k: coherence ρ_k(S) = (1/n)Σ a_jb_j
over its rms scales; "aligned" ⇔ limit ρ̄_k(S) ≠ 0 (else the sum is √n-incoherent, a lower exponent). In TP terms a_j,b_j are limit
coordinate variables, ρ̄ = E[AB]/(‖A‖‖B‖) ≠ 0, i.e. the "alignment scalar" of §0 (T3 Thm 2.1 form, or its fixed-t analogue).
 - Fixed-k part (PROVED/computable in principle): ρ̄_k(S) at each k ≤ k₀ := `fixed_point()` is a fixed-k scalar; if k₀ ≤ 3 the
   whole "alignment built by the fixed point" is a finite list of ρ̄_k scalars. NOT automatic: k₀ can exceed 3.
 - NOT fixed-k (three parts): (i) "orders hold from it" = for ALL k ≥ k₀ up to the run's T, an infinite range; (ii) (LA) can fail at
   isolated k: QUOTED P450 T1c:15 "(LA) at every k ≥ k_S ... REFUTED ... the good steps form a set K_S, not a half-line", and Program G fails
   at k = 3 with probability ½ for sign; spec v3:11 "`onset._recurrence` :1330 assumes K_S ⊇ {2, 3, …}"; (iii) the quote's "it may grow with
   the width": k(n) is a genuine possibility, see below. - k(n): QUOTED RES §2 Thm O12.1/O12.2: "T_i ≥ c n^{L_i^all}", "c n^{L_i} ≤ T_i ≤ N C n^{L_i} ln n" (RES:49-58): the first onset of a
   growing quantity can take n^σ steps, polynomial in width. A computation at k ≤ 3 cannot see it. DREF (TRAINED_ALIGNMENT row, after :95):
   "attainment step may grow with n | nothing (k fixed) | **Not discharged** (agrees with RESULT)"; DICH:276-279: "**not discharged**, k is
   not fixed there. ... at fixed k = 2 the alignment scalar is ≢ 0 (D2-certified) or ≡ 0 (D1) per component; whether a fixed k suffices   is the separate, open, part."
(c) Dimension: as §0 per ρ̄_k; grows with k via nested Q₀ levels; each S is a different cell (ΔW·x, ΔWᵀdz, relu change, residual add,
 gates). (d) Fixed-k part finite-dim (TP, nested integrals); the "for all k ≥ k₀ and n" part is a uniform-in-k, uniform-in-n statement.
(e) Data: ρ̄_k(δ) per data pattern (§3).
(f) Spec v2:56-63 replaces it by "alignment from step 2 ... K_S ... no step is derived to be in K_S" (QUOTED), i.e. the project already
 concluded the premise cannot be a width-free step claim; computing ρ̄_k for k ≤ 3 shrinks K_S to "confirmed at k ∈ {2,3}, unknown above".
## 3. INIT_NONATOMIC (PROPOSED, not on master: `git grep INIT_NONATOMIC origin/master` is empty)
(a) QUOTED v3:158-163: "each trained tensor's active-set gradient sums are nonzero unless the active set holds only position classes
of identical law with a uniform label histogram (class balance, NA0(ii)) ...; and for each step k the ratio rho_*^(k)(delta) (P452 T3
Thm 2.1) is nonzero off the data events listed with the cell. Then step k's sum is aligned with probability at most 1 - nu(Z_ex) at
every base lr and at least 1 - nu(Z) as the base lr goes to 0; no base lr is uniform over continuous data (P452 T3 Ex 1.6)." "Not stated
on constant-kernel cells." v2 wording (v2:141-148) adds NA0(i)/(iii)/NA0^FB: "each kink argument at init has an atomless limit or is an exact
structural zero (NA0(i)); ...; each scalar parameter's init gradient has a nonzero limit (NA0(iii)); under Lion no two batches' init
gradients cancel its step exactly (NA0^FB ...); ... ρ_*^(k)(δ) ... is nonzero for almost every data draw δ."
(b) Components, formally (all at the t→0 first-order level unless stated):
 - NA0(i) (T3:115): kink argument K(r,s) at init (limit variable) has an atomless law: P(K=0)=0. For a Gaussian-mixture vector this is
   "conditional variance (pivot) > 0 a.s." PROVED scalar test: a Gram pivot of the limit covariance > 0. Finite-dim.
 - NA0(ii) amended: P(active-set gradient sum G₀ = 0) = 0; with vector χ the form is class balance (CB), "a decidable integer test"
   (RES:122-123): a pure integer/histogram test on the data pattern (not a TP expectation). - NA0(iii): the scalar's init gradient limit ≠ 0: a fixed-k TP scalar (k=1 level, no nesting).
 - NA0^FB (Lion): QUOTED T3:139-142 "P(L_m(G₀^{(1..m)}) = 0, not all A^{(l)} = ∅) = 0: **new**, a condition on a combination across
   batches. Sufficient (Gaussian columns ...): χ̊_u ≠ 0, P(w_u = 0) = 0 for all inputs of batches 1..m, and the joint Gram of the column
   preactivations over all mB inputs nonsingular". PROVED: Gram nonsingular is a determinant ≠ 0 of an (mB·P)×(mB·P) limit kernel matrix:
   certifiable by interval enclosure of leading minors (a positive-pivot certificate). Necessity example T3:149-156.
 - ρ_*^{(k)}(δ) ≠ 0: the §0 expectation at small lr: first-order direction D* = −η̂Σ_mQ₀(history) pushed through the tangent recursion;
   a nonlinear nested-integral scalar, k−1 history entries. Closed forms exist only in models (E1: sign 0, Adam (0.9,0.999) 0.34625,
   Lion (0.9,0.99) 0.03634: T3:190-194; Lion in MM 0.0112237 at RES:269).
 - The probabilistic conclusion "aligned w.p. ≤ 1−ν(Z_ex) at every lr, ≥ 1−ν(Z) as lr→0": a statement about the DATA law ν (an event
   mass), the small-lr limit t→0 (liminf), non-uniformity in t (Ex 1.6: p₃(t) = 1 − Θ(t)). It is NOT a fixed-t scalar.
(c) Dimension: per ρ_*: as §0, grows with (k−1) histories; Lion/Adam: nested map of up to k−1 gradient entries; Gram: (k−1)·B·P.
(d) Finite-dim fixed-δ: yes (Thm 2.1 gives an init-limit expectation); data events: finite sums over coincidence patterns for finite-
 support token data (≤ Bell(M) patterns, RES Thm O8.2), continuous ν: not finite.
(e) Data: ρ depends on δ only via the token/position coincidence partition and label partition (iid tokens, H_unif, untied exchangeable
 init; RES:182-183), or via input Grams ξ_u·ξ_u' for continuous inputs (T3 Ex 2.4 style). ν input is a new engine axis (v3:20-27).
 Zero events: unseen token slot (mass Σπ_j(1−π_j)^N, N = (k−1)·B·P_in, RES Thm O8.3), label balance, V=2 opposing batches, constant-kernel
 sign parity C(k−1,(k−1)/2)2^{−(k−1)} at odd k (RES O8.5), antiparallel Lion, etc. Overlap does not imply ρ̄ ≠ 0 (RES:190-191).
(f) Verdicts. QUOTED RES §0: "O8 ν(ρ̄_*^{(k)} = 0) = 0 on release-like data | **REFUTED as worded**; class theorems **PROVED** | token
data have positive-mass exact zeros; report p_k as an interval [1 − ν(Z), 1 − ν(Z_ex)]"; "O8 data-uniform p_k(t) ≥ 1 − Ct | **REFUTED**
when ν(Z_ex) > 0". "(O1) Decide ν(c = 0) = 0 from (graph, token law) | **REFUTED** for token data". RES:317 "per-pattern enclosures over
Bell(M) patterns; a class-level certificate is the missing piece". So: a per-pattern enclosure of ρ_*^{(k)} IS what the compute idea would
supply (a finite list of patterns for finite-support token data); the mass ν(Z) is data-law information the engine does not have unless
the user declares a token law (v3:23-27: "Non-iid corpora: no number").
## 4. Every other new/changed Stated premise (v2/v3), with depth on nonzero/atom/mass ones
Quotes are from v3 (:158-186) unless marked v2. Status for each: what limit quantity, finite-dim fixed-k?
4.1 IN_LAW_ALIGNMENT (v3:74-78 over v2:64-73). "in (b) sign and Adam (beta2 > 0) have no atom at steps 2, 3, with fresh batches too, unless
 beta1 = 0 and two batch gradients are exactly antiparallel (atom mass 1); Lion's atom is arccos(rho_L)/pi at every eps ... Proved in P452
 T5's Model F at k = 3 when |r12| < 1 (assumed); assumed for other in-law sources." Quantity: for a zero-limit scalar source (no growing dim /
 vanishing init scale) the first step is a function of the √n-scale fluctuation ζ ~ N(0,Γ); atom mass at 0 of the downstream ratio =
 P(sign-type ratio = 0). Computable closed form given r̂ = limit correlation of the two batch-gradient fluctuations: sign atom arccos(r̂)/π
 (orthant probability of a bivariate Gaussian; "0.39688 for orthogonal inputs", v2:93; RES Thm O11). FINITE-DIM: bivariate/trivariate
 Gaussian, exact closed form. But r̂12 itself is a CLT-scale covariance of init gradients (not a TP-limit mean: needs the n^{−½}-level
 covariance Γ, P450 T1b/T5). Non-finite: it is a mass of a law in the n→∞ limit, "in law, not in probability"; "no atom" = P(ratio=0)=0 =
 |r̂|<1 and nondegenerate Γ (a scalar inequality: certifiable). Data: r̂ depends on the two batches' inputs (Gram). (f) RES O11: "**PROVED**
 (Model F, k = 3 under (INN)); type T COND"; "Not uniform in ε̃: mass near arccos(r̂)/π within O(ε̃) of 0".
4.3 SMALL_LR_SUPPORT (v2:74-80). "onset's liveness (a sum of structurally nonzero terms is nonzero; liveness only grows) is generic in the
 base constants on the component of base lr meeting zero, per data draw." Quantity: the sum of live factors with kink-shifted supports is
 not identically zero: ρ̄(t,δ) ≢ 0 for t∈(0,t₀(k,δ)); t₀ is a threshold (CE-3a: zero from step 1+β₀/t). Parts: fixed-k nonvanishing at
 the user's t is computable; "generic on the component" and the t→0 interval are not; the threshold t₀ "is neither computable" (v3:17-18: "neither
 t₀ nor C ... is computable: print none" for finite support). Data: per data region (token seen, relu active sets).
4.4 INIT_KINK_DENSITY (v2:82-84): "a kink whose argument a zero-limit scalar shifts at init has a bounded density at the kink, so its
 step-1 CLT reading bounds it (P452 T5 Prop 5: density exponent kappa > 0 gives n^-(1-kappa)/2)". Quantity: bounded density of the limit
 law of the kink argument near 0 (an inequality on a density, finite-dim Gaussian ⇒ explicit bound computable: density of a Gaussian
 mixture at 0) and an exponent statement (1−κ)/2. Mixed: the density sup is a fixed-k Gaussian scalar; the exponent is not.
4.5 LOGIT_FIRST_ORDER (v3:173-176): "for almost every draw, class balance (CB) holds and c_{u,k}(delta) != 0; false for token data when a
 decoupled read, weighted label balance, V = 2 opposing batches, a (CB) failure or an uncertified kernel coincidence has positive
 probability". Quantity: c_{u,k}(δ) = ⟨χ̊_u, T_u⟩, T_u = −Σ_p η̂_p E[∂_p z_u·Σ_{l<k} W_{k−1,l}U_*^{p,(l)}] (RES:113, QUOTED); SGD family:
 c = −Σ_l W_{k−1,l}Σ_{u'∈B_l}Θ(u,u')(δ_{ℓ_uℓ_u'} − 1/V) (RES:127). So c is a FIXED-k scalar: a finite sum of Gaussian-expectation kernels Θ
 (label-free vocab-diagonal NTK) with integer-weighted label deltas; for SGD it is a finite sum of explicit scalars (interval-friendly,
 RES "NZ(u,k) ... (ii) an exact rational / interval enclosure of Thm O1.2's sum excluding 0"). Sign/Adam/Lion at B·T>1, k≥3: nonlinear history
 maps, "no kernel form" (RES:319), nested integrals. Dimension: B·P·(k−1) kernel entries. Data: label partition + coincidence pattern.
 (f) RES §0 O1: "limit S_u/t → c_{u,k}(δ) under FB | **PROVED** (on the NA₀^V event)"; "decide ν(c = 0) = 0 ... **REFUTED** for token data;
 **COND on (AN)** for continuous inputs". Computation excludes 0 per pattern; the "almost every draw" = data law.
4.6 PATTERN_NONZERO (v3:176-177): "every positive-mass pattern outside Z_ex and the undefined or in-law events has rho_*^(k) != 0 (NA_t
 there)" (then p_k = 1 − ν(Z_ex) below t₀). Quantity: ρ_*^{(k)}(pattern) ≠ 0 for each of finitely many coincidence patterns (finite for
 finite-support tokens; class-level partition) AND NA_t, t₀. The first part is exactly "compute at the user's constants per pattern, exclude
 0 with interval enclosures": number of patterns Bell(M) in the naive count, class-level formula claimed in RES:317 "(missing)". NA_t and "below t₀" are small-lr statements, not fixed-k scalars.
4.7 UNIFORM_MARGIN (v3:177-178): "(continuous ν): the scalars read by sign before step k have a bounded conditional density at zero, so
 p_k >= 1 - nu(Z) - C t (C not computed)". Quantity: a density bound (analytic, per scalar) and a constant C: a data-law/continuum
 statement, uniform in δ. NOT a fixed-k limit scalar (it is a sup over the data space of an anti-concentration estimate); Ex 1.6 attains
 C = 2.4504 (QUOTED RES:24, T3:77-78) in one model. Cannot be certified at the user's constants without ν.
4.8 FROZEN_COLUMNS (v3:178-179): "the mean-type cell's columns are iid relu-of-Gaussian with Gram Sigma_X, unmoved at O(t) by upstream
 training". A structural modelling premise (columns frozen at first order); not a nonvanishing statement. Computation relevance: the
 O9 coefficients (Σ_X ≻ 0 test, rational leading minors) are fixed-k Gaussian scalars once frozen; "unmoved at O(t) by upstream
 training" is a perturbation statement; RES: "trained upstream is a conjecture" (RES:266-267 `FROZEN_COLUMNS` [N for the certificate]).
4.9 MEAN_K3_DATA (v3:179-180): "at label ratio mu0 (with a witness), Adam's k = 3 coefficient is nonzero for almost every input draw off
 the antipodal read". Quantity (RES Thm O9.1, QUOTED RES:273): Adam (β₂>0) m₂ = L_A t² log(1/t) + O(t²), L_A = 2γbφ(0)P₁₂E[1{X₁X₂>0}X*D(μX₂/X₁)],
 D(ρ) = ρ(β₂ − β₁ρ)√(1+β₂)/((1+β₁)(β₂+ρ²)^{3/2}); Θ_A the E-factor; nonzero off the analytic hypersurface Z_A = {Θ_A = 0} for μ>0, b>0. Fixed-k
 scalar: YES, and low-dim: X₁, X₂, X* are 3 jointly Gaussian relu-columns (Gram Σ_X) with one-dimensional kernel D: a 3-dim Gaussian integral
 over the orthant {X₁X₂>0} of an explicit rational-sqrt function: very amenable to certified quadrature. Witness failing: "the all-ones
 witness fails at μ₀ = β₂/β₁" (v3:111-112, RES:278): the chase could not exclude 0 there. Non-finite parts: the data statement "a.e. input
 draw" (Σ_X varies with input; Z_A a null hypersurface in Σ_X-space), the t→0 asymptotics (t² log(1/t)), k=3 only, ε=0, B=1.
4.10 DECAY_TANGENT (v3:181-183; v2's DECAY_DESCENT: v2:157-159). "decay adds -lr*decay*(k-1)*theta_0 to step k's first-order direction; the
 first-order numerator is a parity-selected polynomial of degree <= 2 in the per-group decays, assumed not identically zero and the decays
 off its zero set". Quantity: a polynomial P(γ) in the decay products γ_p = (k−1)η̂_pλ_p with coefficients given by the §0 first-order
 limit scalars (RES Lemma O3.0: T[D^{AW}] = T[D*] − Σ_pγ_pΘ_p). FIXED-k and finite-dim: the coefficients are limit scalars; "not identically
 zero" = some coefficient ≠ 0 (compute), "decays off its zero set" = evaluate P at the user's γ with enclosure (a point statement: compute
 at c₀). Mixed with t→0 first-order level. (f) RES O3: "**COND** (tangent continuity at the rescaled point)", "a.e.-in-data nonvanishing of the decayed
 numerator" is OPEN (RES:323); O16 in v3 §C.
4.11 SECOND_ORDER_JET (RES:173 stated "false for Adam at ε̃ = 0"; v3:184 "Decided"). "(J2) z_{u,k−1}(t) = tw + t²w₂ + o(t²)". Quantity: existence
 of a second-order small-t expansion: a smoothness/small-t statement, not a fixed-t scalar. w₂ "not available for general networks" (RES:168).
 Compute at fixed small t is a different object (finite-t enclosure), cannot certify an expansion.
4.12 TRAINED_CLT (v3:164-167; v2:149-156). "Assumed: (RS) where not refused, the fresh-batch lift for vectors, and many more width units
 than queries per step (n >> Q). Not licensed under sign, Lion or eps-free Adam on a hidden matrix (n^-1/4 ...)". Quantity: a rate/size
 statement (CLT coherence at the init level n^{-1/2}) for sums certified unaligned; (RS) = rank stability of limit Grams (fixed-k scalar:
 Gram rank/nonsingularity, computable); n ≫ Q and the fresh-batch lift are NOT TP-limit scalars (fixed Q, n→∞ vs Q ∝ n: CLT:Q≫n open item,
 v3:296-301). Exponent/rate statements, not nonvanishing.
4.13 RANDOM_LIMIT_ENVIRONMENT (v3:168-172). "a read depending on the init environment xi ... has a random limit Theta(xi): its exponent is read
 per draw (attained if Theta(xi) != 0 almost surely) and it fluctuates at n^-1/2 around Theta(xi) in law, not in mean (Theorem RE ...)". Quantity:
 P(Θ̊(ξ) = 0) = 0 over the init environment ξ (e.g. a scale-free random direction after a fixed-fan-out RMSNorm). Θ̊(ξ) is a random variable, so
 "nonzero a.s." is the probability statement; a quenched, per-draw nonvanishing: the compute idea must integrate over ξ (a finite-dim Gaussian in
 low fixed dims, e.g. KV head dim 16/64) and exclude a positive-probability zero set; but "n^-1/2 fluctuation in law" is a rate theorem, CONDITIONAL
 ([H0],[H-T],[H-W],[H-N]; "gaps: Lemma E1 needs J ≤ n independent queries"). Not a fixed-k expectation test.
4.14 Exponent-level premises, no limit-scalar test beyond leader attainment. EPS_DAMPED_ONSET (master `assumptions.py:901`: "so it damps no step";
 v2/v3: "whose readings are exact orders (P452 T5 Thm 1)"): ord ε vs the leader's exact order (Thm Z degree j/2). ONSET_INCREMENT_MODEL / ONSET_SATURATION
 (v3:250-253: "(U) a quantity that reaches its steady order stays below a width-independent multiple of it; (L) ... above a width-independent
 fraction"): all steps to onset, k(n) = n^σ. FALLING_STEP, HEAD_AVERAGED_SCORES, UNIT_LOSS_GRADIENT: exponent/placement edits. NEVER_ALIGNED, DECAY_FREE:
 decided (structural). DECAY_DESCENT deleted (v3:186).
## 5. Candid assessment (CONJECTURE unless marked)
1. PROVED-by-structure: momentum (§1), c_{u,k} for SGD (§4.5), MEAN_K3_DATA's L_A/Θ_A (§4.9), DECAY_TANGENT's polynomial coefficients (§4.10) are
   fixed-k scalars (finite sums/low-dim integrals of explicit limit variables at fixed constants). The idea "compute at c₀ and exclude 0" is   already DICH's C2 and is the right fix there.
2. Premises with a DATA-LAW component (INIT_NONATOMIC, PATTERN_NONZERO, LOGIT_FIRST_ORDER, IN_LAW atom masses, UNIFORM_MARGIN) need the mass ν(Z):
   computation yields per-pattern verdicts, but the engine needs a declared token law to turn them into masses; RES refutes any "a.e. data" claim for token
   data, so the compute route yields an interval or per-event list, not "nonzero".
3. Premises about a t→0 limit (INIT_NONATOMIC's liminf, SMALL_LR_SUPPORT, SECOND_ORDER_JET, UNIFORM_MARGIN) are not covered by a fixed-t evaluation; they
   need either a jet certificate (DICH:190-193) or reformulation at the user's actual t (then ρ̄_k(t) is the target, evaluated at c₀).
4. TRAINED_ALIGNMENT (the biggest user: 130 models / 566 uses) is only partly computable: ρ̄_k at k ≤ fixed_point if fixed_point ≤ 3 (else the recurrence
   would need more steps, with deeper nesting); the all-k ≥ k₀ part and k(n) onset (n^σ steps) are outside. Computing shows alignment is not blocked
   at the early steps; it cannot show alignment persists.
5. Exponent/tie statements (the momentum "largest exponent" half, ONSET_*, EPS rows, TRAINED_CLT rates, n ≫ Q) remain width-exponent facts for the LP/theory
   side; only the "leading coefficient ≠ 0" tail of each is a candidate for computation.
6. Cost caveat QUOTED DICH:182: exponential in nested coordinates. k = 2 (one Adam/sign/Lion nesting) is feasible in low-dim cells (MM, 3-dim Gaussian);
   a deep transformer with B·P tokens is not (CONJECTURE). Cells where only a first step is needed (k=2, the init-limit ρ̄ per T3 Thm 2.1) are cheapest.
## 6. Summary table
| premise | quantity | finite-dim fixed-k part | non-finite parts | dimension growth | data dependence |
|---|---|---|---|---|---|
| MOMENTUM_NONCANCELLATION (master) | ‖Σ_{l∈M} h_{k,l}Γ_l‖_{L²} > 0 on max-exponent steps M | the quadratic form Σh_lh_mE[Γ_lΓ_m] at k ≤ 3 (TP-limit scale) | exponent bookkeeping/tie set M; leading exponent attained; CLT-scale Γ; k(n) | nesting depth l−1 (nested Q₀ maps), pivots ∝ l·B·P·L | Γ_l(δ): Gram/labels of batches 1..l; cancellation codim-1 in constants (ratio g₂/g₁) |
| TRAINED_ALIGNMENT (master) | ρ̄_k(S) = E[AB]/(‖A‖‖B‖) ≠ 0 for each listed sum at k ≤ fixed_point | ρ̄_k for k ≤ k₀ if k₀ ≤ 3 | all k ≥ k₀ (K_S a set, not half-line); k(n) onset n^σ (RES O12); 130 models | nested levels ∝ k; per-sum cells | per δ (pattern/Gram) |
| INIT_NONATOMIC (spec) | NA0(i) atomless kinks; NA0(ii) CB; NA0(iii); NA0^FB Gram; ρ_*^{(k)}(δ) ≠ 0; p_k bounds | each ρ_*^{(k)}(δ) per pattern; Gram minors; pivots | ν(Z), ν(Z_ex) (data law); t→0 liminf; t₀ nonuniform (Ex 1.6) | Gram (k−1)BP; nested Q₀ k−1 deep | coincidence partition + label partition (≤ Bell(M)); unseen-token mass Σπ(1−π)^{(k−1)BP_in} |
| IN_LAW_ALIGNMENT (spec) | no atom at 0 in (b); sign atom arccos(r̂)/π; Lion arccos(ρ_L)/π | closed form given r̂ (bivariate/trivariate Gaussian orthant); |r̂|<1 | CLT-scale covariance r̂; in-law (not in prob); proved only in Model F | 2–3 batch fluctuations (low) | the two batches' Gram |
| LOGIT_FIRST_ORDER (spec) | c_{u,k}(δ) = ⟨χ̊,T⟩ ≠ 0 and (CB) | SGD family: finite kernel sum, interval-checkable; Adam/sign/Lion B·T=1 k=2 closed form | a.e. draw (ν); nonlinear history maps k ≥ 3 | B·P·(k−1) kernel terms | label partition, token coincidences; Z1/Bal/V=2 events |
| PATTERN_NONZERO (spec) | ρ_*^{(k)} ≠ 0 on every positive-mass pattern outside Z_ex | per-pattern enclosure | pattern count, NA_t, t₀ | as INIT_NONATOMIC | the token law |
| UNIFORM_MARGIN (spec) | bounded conditional density at 0 of the sign-read scalars; C | density of each scalar at fixed δ | sup over δ (uniform); C not computed | one scalar per sign read | continuous ν |
| FROZEN_COLUMNS (spec) | columns iid relu-Gaussian, frozen at O(t) | Σ_X ≻ 0 minors | frozenness under upstream training (conjecture) | |inputs| | input Gram Σ_X |
| MEAN_K3_DATA (spec) | Θ_A(·, μ₀) ≠ 0, L_A ≠ 0 (Adam, k=3, MM) | 3-dim Gaussian orthant integral, explicit D(ρ) | witness fails at μ₀ = β₂/β₁; "a.e. input"; t² log(1/t) asymptotics | 3 (X₁,X₂,X*) | Σ_X, label ratio μ |
| DECAY_TANGENT (spec) | parity-selected degree ≤ 2 polynomial in γ_p not ≡ 0, γ off zero set | coefficients = fixed-k first-order scalars; evaluate at user γ | first-order (t→0) level; "a.e. in data" O16 | one scalar per parity class | δ via coefficients |
| SMALL_LR_SUPPORT (spec) | liveness ρ̄(t,δ) ≢ 0 on t ∈ (0,t₀) | nonzero at the user's t | t₀, genericity on component | as ρ̄ | per data region |
| TRAINED_CLT (spec) | CLT n^{-1/2} coherence for unaligned sums; (RS) | (RS) Gram rank | rate; n ≫ Q; FB vector lift | fixed Q = B·T·K | — |
| RANDOM_LIMIT_ENVIRONMENT (spec) | P(Θ̊(ξ)=0)=0; n^{-1/2} fluctuation in law | integral over low-dim ξ | Theorem RE (CONDITIONAL) | fixed-fan-out dim (16/64) | init environment |
