# Worker D: the data obstruction to "compute the limit quantity, certify it excludes 0"

Sources read (no code run). RES = `results/research/onset_open_problems/RESULT.md`. V3 = `git show origin/pro-answers:results/specs/p450_followups_v3.md`.
T3 = `git show origin/pro-answers:results/pro_answers/P452/T3.md`. REF = `results/audits/P452_referee_T3.md`.
Labels: QUOTED (exact text with path:line), PROVED (argument given here), CONJECTURE.

## 0. What the quantity depends on (facts)

- QUOTED, T3:26-28: "For each δ, ω ↦ Φ_n(ω, δ) is the quantity of a program P_δ in P450's class ... with kB + r inputs as
  n-independent constants". REF §1: "Lemma 1.1: CONFIRMED."
- QUOTED, T3:40-45 (Prop 1.2a): "(LA) holds unconditionally ⟺ ν(x = 0) = 0", x(δ) the limit given δ.
- QUOTED, T3:376-379 (Prop 4.1): "Premises holding only on a data event F give ρ_k → 0 on F: a data-probability, not K_S = ∅."
- QUOTED, V3:12-14: "K_S = ∅ only from premises holding ν-a.e. (Prop 4.1), i.e. ν(Z_ex) = 1; a zero on a data event is a data
  probability, never ∅, never CLT-read."
- QUOTED, V3:20-29 ("ν input (new)"): "Default: a symbolic report per cell listing the certified exact-zero predicates (an unseen
  token among the (k−1)·B·P_in slots; a decoupled read; label balance; V = 2 opposing batches in a readout-only graph;
  constant-kernel sign parity at odd k) and the certified-nonzero classes ... Optional: a user-declared iid finite-support
  token law (π, B, P_in), an assumption, never estimated; the core computes class-level closed-form masses (exact rationals
  for rational π) ... Non-iid corpora: no number."
- QUOTED, RES:126 (Thm O1.2, PROVED): "c depends on δ only through (token/position coincidence pattern, label partition)."
- QUOTED, RES:183 (Thm O8.2, PROVED): "Under iid tokens, H_unif, untied exchangeable init: the cell depends on δ only through the
  coincidence partition of token occurrences (S_V-diagonal; S_V × S_V untied): ≤ Bell(M) patterns, independent of V."
- QUOTED, RES:184-185 (Thm O8.3a): "zero iff the read token is absent from the N = (k−1)·B·P_in training input slots; mass
  Σπ_j(1−π_j)^N".
- QUOTED, RES:134 (Zero events): "Bal (weighted label balance, SGD family; sign at B·T = 1 per step): pure data, no architecture removes it."
- QUOTED, RES:192 (Thm O8.4): "SGD ± momentum, any k, B, atomless labels, one trained factor: ν(ρ̄ = 0) ≤ ν(∀u C_u = 0)
  (labels-Fubini, no analyticity)."
- QUOTED, RES:317: "deciding ν(c = 0) or ν(ρ̄ = 0) exactly needs ℚ-independence of class kernels (false in general: rational
  kernels) or per-pattern enclosures over Bell(M) patterns; a class-level certificate is the missing piece."
- QUOTED, RES:343-344 (R7 should-fix): "the engine takes no ν, so the O8 interval needs an input rule (user-declared token law
  or a stated data premise)".
- QUOTED, RES:200: "partition + closed-form mass (class-level formula, not a Bell(M) list)."

Consequence (PROVED from the above): there is no data-free statement "N ≠ 0" for token data in general. Every certified-nonzero
claim is either (i) per datum / per pattern, (ii) per data-law class (atomless labels, ν ≪ Leb, ...), or (iii) a data-free kernel positivity
certificate in the few cells whose Z_ex is empty. All three are covered below.

## 1. Option (c): worst case over all laws (do first, it is the negative result)

Claim C1 (PROVED). Let Z be the zero set of N in data space. If Z contains one admissible datum (a batch, read input, labels),
the point-mass law on it has ν(N = 0) = 1, so inf over laws of |N| = 0 and "ν-a.e. for every law" is false. Since a point mass is
a finite-support law (a fixed batch is exactly that, per the task), worst-case-over-laws certifies nothing unless Z = ∅.
So (c) is a decision problem "is Z empty?" (exists a zero datum), not a number.

Exact-zero data, each with the short reason (all with zero-init readout, first-order coefficient c, no bias):
- Unseen read token (RES:184-185): the read embedding row never gets a gradient, c = 0 for every optimizer. Datum: read token ∉ training slots.
- Label balance, V classes on one input (PROVED): the readout gradient of a CE term at zero logits is (1/V − e_ℓ) ⊗ h(x);
  summed over a batch repeating the same input once per label, Σ_ℓ(1/V − e_ℓ) = 0, so the step-1 gradient vanishes. RES:126
  says the same through "Σ_ℓ c(ℓ) = 0". Needs the batch size to be a multiple of V.
- Antipodal pair (PROVED, odd net, no bias, zero-init readout): h(−x) = −h(x), equal labels ⇒ the two gradients cancel exactly.
  V3:113 lists "Z_ex: EZ1 antipodal read".
- V = 2 two opposing batches (QUOTED V3:21-22, RES:136 region "U₂ = −U₁"): zero only "in a readout-only graph".
- Constant-kernel sign at odd k (QUOTED RES:196-197, Thm O8.5): "ν(first-order dead) = C(k−1,(k−1)/2)2^{−(k−1)} for odd k"; k = 3 gives 2/4 = ½.
- Rational-kernel coincidences (QUOTED RES:136-137): "T1 Prop 2.2's K = ½, ½, ¼ with labels (1,2,2): c = 0 with unbalanced labels."

When is Z = ∅ (a data-free certificate exists)? PROVED for the simplest case: QUOTED RES:128-129 "k = 2, B·T = 1 in batch 1 ... c =
−G(ℓ_u, ℓ₁)A(u,1), G = [ℓ = ℓ′] − 1/V ≠ 0, A label-free: c = 0 iff A = 0." G ≠ 0 for every label pair (V ≥ 2). So c ≠ 0 for ALL data iff the
label-free kernel A(u,1) is strictly positive for every admissible pair. A is strictly positive when the read and train features
always overlap: QUOTED RES:132-134: Z1 is empty with "a shared BOS, an additive position table, a non-centred activation or a bias".
So (c) succeeds exactly on cells where the structure forces A > 0 and the label pattern cannot cancel (B·T = 1 per step, or SGD
with V ∤ (k−1)BT per RES:143 "(the V-way label factor never vanishes)"). Where Bal can occur (V | (k−1)BT) the worst case is 0.
Release LMs: Z1 empty by BOS, but Bal has positive mass (see §4 on its size).

Caveat on inf |N| > 0 over continuous data (PROVED by Ex 1.6): even with Z = ∅, a positive inf needs a compact normalised data
domain; labels near the flip set give ν(|N| < ε) = Θ(ε) (T3:74-79, "P(|y| < tA) → 2φ(0)E[A] = 2.4504 t"). So (c) never gives a
uniform margin; it gives only nonvanishing.

## 2. Option (a): compute over a declared law, or a sample treated as the law

Two readings.
(a1) User declares a law ν (iid finite-support token law, V3:24-27). Exact for finite support, §3.
(a2) User supplies a sample (batch) δ. Evaluate N(c, δ) with certified interval bounds at the user's constants.

Q1: is it theory-only? PROVED by analogy with what CLAUDE.md already admits: the engine already takes the graph, input dimensions and
the optimizer descriptor as inputs and states assumptions (`Derivation.stated`); the CLAUDE.md prohibition is on coefficients from "a
training run, sweep or fitted constant". A data law or sample declared by the user is an input of the same kind as the graph
(user-supplied, never produced by an experiment, never fitted to a loss). Evaluating a limit functional of (graph, optimizer,
constants, declared law) is deterministic mathematics, not training. Three conditions keep it theory-only:
1. The law is declared, never estimated from the run: V3:25-26 "an assumption, never estimated". For a sample: "the law := the empirical
   law of this sample (or its iid resampling for FB)" is a declaration made by the user. The engine does not infer anything.
2. It checks a premise; it does not set a coefficient. Exponents/multipliers come from the derivation as now. The output only
   changes the status of a Stated premise from "nonzero (unverified)" to "nonzero at <declared law>, certified" or "zero on event E of mass m".
   (This does not make coefficients data-dependent: the premise is one the coefficients already assume.)
3. Labelling. Every number is printed as "Stated: data law = L (declared). Certified at L: ...". Never "almost surely" without naming L.
   A certificate valid at L does not discharge `INIT_NONATOMIC`-type premises for any other law (their text, V3:174-178, says "for almost every
   draw"; the report must say "for ν_L-almost every draw, ν_L declared").
Risk (honest): a sample is an input "that is not theory" only if the engine silently uses it to alter coefficients; the rule above forbids that.
A user who feeds a hand-chosen favourable sample can launder a premise; the label "at this sample" is the defence and the report should print the
atoms of Z it could not exclude.

Q2: fixed batch as a proxy for the FB premise.
- PROVED (T3 Lemma 1.1 + Prop 1.2a): unconditional alignment at step k ⟺ k ∈ K_S(t, δ) for ν-a.e. δ. Certifying N(δ₀) ≠ 0 certifies it for
  δ₀ only. It is a fixed-batch statement: exactly the TP fixed-batch setting of T1c, which REF §1 stresses is "not about such programs"
  (the FB program P_δ has per-step batches; a fixed batch repeats one). So a fixed batch is a proxy for a FB *run on that data sequence δ =
  (batch₁, ..., batch_{k−1}, read)*: the declared sample must be the whole data tuple that enters P_δ, not one batch repeated.
- Finite collection of certified draws: for a general ν, no a.e. conclusion and no mass lower bound (a finite sample has measure 0 under
  continuous ν; under finite support it covers only the atoms drawn). A lower bound on ν(N ≠ 0) from m certified draws is a Clopper-Pearson-type
  sampling statement about ν: probabilistic, not a certificate, requires sampling ν. CONJECTURE that it is acceptable as a labelled
  "Monte-Carlo, uncertified, declared law" side channel; I recommend NOT shipping it: the spec already has exact masses where the law is finite-support,
  and for continuous ν the witness route (next) is stronger and exact.
- Witness lemma, continuous ν (PROVED, standard): if N(·) is real-analytic on a connected open set Ω of data, ν ≪ Leb with ν(Ω) = 1, and N(δ₀) ≠ 0
  for one δ₀ ∈ Ω, then {N = 0} is Lebesgue-null, so ν(N = 0) = 0. RES:~165 quotes the same idea inside its class: "Class R SGD: s̄ analytic in τ,
  so one rational witness decides." Limits: (i) needs analyticity in the data (relu/sign/Adam ψ make N only piecewise analytic: a witness certifies
  only its own piece, so per-piece witnesses are needed and the piece masses are not computable); (ii) T3 Prop 5.1: "Atomless is not enough: ν =
  ½law(Ze₁) + ½law(Ze₂) gives (½)^N"; the premise is "ν charges no hyperplane/analytic set", a law-class premise; (iii) ties to Lemma G: "a.e. η̂" is vacuous on a tied ray
  (V3:30-31), so the witness must be at the user's tied constants, which is what the task asks.
  So the sample-witness is valid as a certificate **under the stated law-class premise** "ν ≪ Lebesgue on the input space (analytic cell)", not as a sampling estimate.
- Token data: the witness lemma fails (finite support, atoms). There the right object is the exact mass over patterns (§3), not draws.

## 3. Finite combinatorial object and exact masses (Q3)

What N depends on: QUOTED RES:126 and RES:183: only the coincidence partition of the token occurrences (plus label partition). Reason (PROVED for the
iid, untied, exchangeable-init case, RES:183): the embedding rows are iid, so the input Gram of the occurrences is determined by which occurrences share a
token (identity block-structure), and every limit quantity is a function of the Gram of the first layer (TP master theorem at P_δ, T3 Lemma 1.1:
the data enter P_δ only as the inputs). Position encodings, BOS, causal prefixes add structure (per-position classes; RES:131 semiring) but still finitely
many classes. SGD family: c = −Σ_l W_{k−1,l} Σ_{u′∈B_l} Θ(u,u′)(δ_{ℓ_uℓ_{u′}} − 1/V) (RES §Thm O1.2): the data enter through the pattern and V.

Count of patterns, M = number of token slots that matter, M_in = (k−1)·B·P_in training inputs + read slots (V3:21 "(k−1)·B·P_in"); labels add a
joint partition (labels coincide with inputs in an LM: next-token labels are tokens, so the joint partition runs over inputs ∪ labels):
- Upper bound Bell(M) (RES:183). Values: Bell(3) = 5, Bell(5) = 52, Bell(6) = 203, Bell(8) = 4140, Bell(10) = 115 975, Bell(12) = 4 213 597,
  Bell(15) ≈ 1.4·10⁹, Bell(20) ≈ 5.2·10¹³. (Standard Bell numbers; I did not run code, these are recalled values: verify before printing.)
- Smaller than Bell: the cell is invariant under permuting batch elements within a batch (and under S_V), so orbits are fewer by up to B!^(k−1); and the
  constant-kernel / label-free structure collapses to pair-coincidence counts (class-level, below). The label partition multiplies this when labels are not
  determined by inputs; k ≤ 3, B = 1, P = 1 gives M_in = 3 (Bell 5) and ~6 slots with labels (Bell 203): trivially feasible.
- Feasible by plain enumeration: M ≲ 10 (≈10⁵ patterns, one interval evaluation each). Borderline M = 12-13 (10⁶-10⁷). Infeasible: B·P in the hundreds,
  and every release LM (P ~ thousands, B·P·(k−1) ~ 10⁶ slots).
- Where enumeration is not needed: class-level formulas. Thm O8.3a mass Σπ_j(1−π_j)^N is closed form with no enumeration. The SGD-family c is a sum of pair terms,
  so N is a function of a few integer statistics (pair-coincidence counts per label relation); the mass of "statistic = s" under iid π is a rational-in-π coefficient
  extraction (CONJECTURE for the general kernel, PROVED for the label-balance event: balance of the weighted histogram has the multinomial mass
  N!/∏(n_j!)·∏π_j^{n_j} summed over the balanced histograms, exact rational for rational π). RES:317 names the missing piece: "a class-level certificate".
- When the mass is exact: finite-support iid π (rational): each pattern with b blocks has mass = Σ over injective assignments of π's, a polynomial in π,
  exact. Total over zero patterns = ν(Z_ex) exactly (V3:26 "exact rationals for rational π"). Non-iid corpora (context-dependent tokens, causal attention
  reading a prefix): the partition no longer determines the Gram law (attention Gram depends on the context tuple): "Non-iid corpora: no number" (V3:28-29).
- Option (c) as enumeration: list all patterns where N = 0 (exact) or the enclosure straddles 0 (undetermined) or excludes 0 (nonzero). Sound output:
  "zero on patterns P₁..P_r", "undetermined on Q₁..", "nonzero elsewhere". The worst-case flag is then "∃ zero pattern" (finite check of C1).

Exactness gap (PROVED necessary): interval bounds can only certify N ≠ 0 (enclosure excludes 0). A pattern with an exact zero has an enclosure straddling 0 forever;
a pattern with a tiny nonzero value straddles until refined. RES:317 "ℚ-independence of class kernels (false in general: rational kernels)": at kernels with
rational values (K = ½, ¼) exact zeros occur at nongeneric labels, so zero vs tiny nonzero is an exact-arithmetic question. Policy: enclosure excludes 0 ⇒ certified
nonzero; straddles ⇒ "undetermined", never "zero" and never "nonzero"; "zero" only from the structural certificates (disjoint supports, balance, antipodal, parity).
Also N depends on the user's O(1) constants through Lemma G (polynomial in group lrs; and on β's), so the certificate is at the user's constants and must be re-run when
they change; "a.e. in constants" is not available on a tied ray.

Worked small instance (PROVED from CE-A, RES:~140 "CE-A: V = 2, readout-only, ... c = 0 ... mass 1 − Σπ_j²"): token law π, k = 2, read token vs 1 trained token: P(same) = Σπ_j²,
c = −η̂(δ_{ℓ₁} − ½) there, 0 elsewhere (readout-only). Two patterns, masses Σπ_j² and 1 − Σπ_j²; the engine reads "aligned with mass Σπ_j² at most" and the quantity at the "same"
pattern is a one-line certified interval (≠ 0 since G ≠ 0). Verifies the pipeline without sampling.

How big is Z for release data? Bal needs the label histogram to be (weighted) uniform over V classes: positive but astronomically small (multinomial pmf with N ~ 10⁶ slots, V ~ 10⁵):
exactly computable for rational π, would print as a tiny exact rational or its log; Z1 empty (BOS). Unseen-token mass Σπ_j(1−π_j)^N with N ~ 10⁶: dominated by tokens
with π_j ≲ 1/N, i.e. the Zipf tail: NOT small (CONJECTURE, depends on the declared π; computable exactly). This is the honest number a declared unigram law gives, and the
spec's "(k−1)·B·P_in" slots are what drives it.

## 4. Option (b): data-free sufficient conditions

Existing and valid (all QUOTED from V3 Task 5, line numbers V3:88-130):
- Zero-flag/disjoint-support, C1, C2 over GF(2)^P, C6, tight coefficients, Lemma F: certify never-aligned (K_S = ∅) for every δ or a.e. δ (T3:81-83 (ii)).
- Sign-pattern certificate (V3 Task 5 item 3): "each term one sign; the Gram its nonvanishing term needs positive definite: pairs rational r > −1, triples
  rational leading minors of Σ_X". It is data-free in the labels but PD of the Gram is data-dependent: holds iff inputs are distinct and non-parallel; tied tokens
  (coincidence) give a singular Gram. So even here the data enter through the coincidence pattern: the certificate is "per pattern" with an integer/rational test.
- Kernel positivity: c = −G·A with G ≠ 0 and A > 0 (§1): data-free for every datum when features always overlap (BOS, non-centred act). Valid at k = 2, B·T = 1.
- Law-class certificates (premises on ν, not on δ): RES:192 Thm O8.4 (atomless labels, SGD ± momentum, one trained factor) and T3 Prop 5.1 (ν charges no hyperplane).
  These are Stated law-class premises: "labels atomless", "inputs have a density". For token data (labels are tokens) the premise fails by construction.
Limits (PROVED by the Z_ex list, §1): for token data with V | (k−1)BT, Bal has positive mass under every nondegenerate finite-support law, so no data-free "N ≠ 0" exists;
RES:134 "pure data, no architecture removes it". And RES:316: "nonnegative correlations give no sign control" for nonlinear history maps (Adam/Lion/Muon k ≥ 3), so positivity
certificates stop at k = 2 (SGD, memoryless sign at B·T = 1).

## 5. Recommendation

1. Adopt the **symbolic exact-zero report + certified-nonzero classes** as the data-free default (this is V3:20-24 as written; option (b) + (c)-as-enumeration for small M).
   It states what cannot be excluded and never labels a cell K_S = ∅ / "a.e." unless an a.e.-valid certificate exists.
2. Adopt (a1) as the *only* source of numbers: user-declared iid finite-support law (π, B, P_in) ⇒ exact class-level masses; interval [1 − ν(Z), 1 − ν(Z_ex)] (RES:199).
   Print it as "under the declared law L: aligned with probability in [lo, hi] (exact rationals)". Not a claim about the user's corpus beyond L.
3. Allow (a2) only as the *finite law* of a sample or as a witness under a stated law-class premise (ν ≪ Leb, analytic cell): "certified N ≠ 0 at this sample; under the
   stated premise ν ≪ Leb this holds ν-a.e. on the analytic piece". Never as a statistical estimate. Do not ship Monte-Carlo mass bounds.
4. Option (c) is a search for a zero datum (finite pattern enumeration at M ≲ 10; class-level structural certificates beyond). A found zero is reported as a failure
   witness: "this data tuple makes the quantity exactly zero (mass m under L)". If none exists and a positive kernel certificate applies: "nonzero for every data (kernel positive)".
5. What stays undetermined: any pattern whose enclosure straddles 0 without a structural zero certificate; non-iid corpora; Adam/Lion/Muon at k ≥ 3 with no kernel form (RES:316).
6. Cost caution: enumeration is exponential in slots; require a user-declared (B, P_in) small enough, else fall back to class-level formulas or "no number" (V3:28-29).

| option | theory-only? | sound for FB premise? | computable? | cost | output wording |
|---|---|---|---|---|---|
| (a1) declared iid finite-support law | yes if declared, not estimated, and it only checks a premise | yes: FB premise is ν-a.e.; exact ν(Z), ν(Z_ex) at L | exact for rational π when class-level formulas exist (RES:184-185); Bell(M) enumeration only small M | small M: ≤10⁵ interval evals; large M: need class-level formulas (missing) | "Stated: law L. Aligned w.p. in [lo, hi] (exact); zero on <events>" |
| (a2) one sample as law | yes if labelled; no coefficient change | no: certifies that δ only (T3 Prop 1.2a); fixed batch ≠ FB (REF §1) | yes (interval at user's constants) | one evaluation | "Certified nonzero at this sample; says nothing about other draws" |
| (a2') sample as witness + premise ν ≪ Leb, analytic | yes (premise stated) | yes on the analytic piece, a.e.; not for token data; piecewise maps only per piece | yes | one evaluation per piece | "nonzero ν-a.e. on <piece> under Stated: ν ≪ Leb" |
| (a2'') Monte-Carlo mass lower bound | borderline (sampling of a declared ν) | probabilistic only | yes | many certified draws | do not ship; if ever: "estimate, uncertified" |
| (b) data-free certificates | yes | yes where they apply (kernel positive, k = 2, B·T = 1; law-class premises); fails for token data with Bal (positive mass) | yes (Lean checkers) | cheap | "nonzero for every data / for ν-a.e. data under Stated <law class>" |
| (c) worst case / zero-datum search | yes | yes as a refusal: any zero datum ⇒ no a.e.-for-all-laws; inf over laws is 0 whenever Z ≠ ∅ | finite pattern enumeration, M ≲ 10; structural certificates beyond | Bell(M) growth; infeasible for LM batches | "zero on pattern P (mass m under L)" or "no zero datum: kernel positive" |
