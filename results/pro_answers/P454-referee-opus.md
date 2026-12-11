# P454 referee (native Opus, 2026-12-11): answers P454-astra.md and P454-sol.md

Givens used: P449 §§1–3, P446b-referee (consolidated), P449b2-referee (T2, T3), P449d2-referee (T6–T8), with the
P449b/b2/d2-neon definitions (T2.2, MomBddFast, ZdotSumMomFast, DirFlatFast, NCPI, T2-A, T2-G, T2-H, Stein refocusing
trees, M_T). Lean names cited in both formalisation plans were grepped in `formal/TensorEngine`; all exist, including
`vardim_initial_scalars_balanced_rate_identity(_holds)` (Generated/VardimPL.lean:209, Proofs/VardimPL.lean:65) and
`ClipMom.profile_moment_tables` (ProfileMoments.lean:342). Numerics (scratch only) confirmed the two kink-density
counterexamples: astra's spike h_j/n^{1/4} = 0.19 ± 0.01 for n = 10^4…10^7 (8th-moment lower bound grows like n); sol's
q-term fourth moment grows like n^{1/10} (0.043 → 0.102), as claimed.

## Overall verdicts

- **astra: ACCEPT WITH FIXES.** Three substantive new results hold: (i) the T2 rank-free theorem at every PL degree with
  (H-cont) moments and continuous Φ, plus a Hölder-in-θ extension; (ii) a thin-set lemma that settles transposed,
  cascaded Regime II at a single-exponential floor, given moment control; (iii) the refocusing-monomial (Dyck) region
  for polynomial bodies. Gaps: the T3 theorem's hypotheses are execution-level (floor; MomBddFast or T3.3 hyp. 4), and
  its "iff" is the trivial T2.2-type direction. The polynomial-branching bookkeeping in T7 is a prose sketch. No
  certified counterexample is contradicted.
- **sol: ACCEPT.** Every claim checks, but the scope is narrower. Its T2 theorem matches astra's (and its first lemma
  answers P449b2's question ★ literally, for index families). Its T3 result is a terminal affine slice that astra's
  theorem subsumes whenever moments are controlled. Its exact T7 two-use slice agrees with astra's. No contradictions.
- **Disagreements.** None in mathematics. Sol labels general cascaded Regime II OPEN ("smoothing cannot net a random
  Borel prefix"); astra proves it, modulo MomBddFast, with a route that never smooths. I checked astra's route (below)
  and it holds, so the item moves from OPEN to PROVED-conditional. Sol says it has no sufficiency theorem on the M_T
  polytope; astra proves one for affine and polynomial bodies only. Both agree the Borel moment-free case is OPEN.

## Result table

### astra

| # | Claim | Verdict | Reason / fix |
|---|---|---|---|
| A1 | T2 register substitution: locally jointly PL(p) φ (any p), (H-cont) ψ any degree, Φ Borel continuous at θ* ⇒ T2.2 (1)–(3), square | ACCEPT | Clamp registers, take outer-probability ∃-register bounds from the Lean theorem, then a prefix induction with T2.2. Needs no G9 = θ* identification: the Lean centre only bounds moments. Excludes T2-G (not jointly PL in θ), 3.2 and T2-A (non-PL φ). Answers the P449b2 OPEN item "PL(p≥1) φ with non-PL ψ / non-Lipschitz Φ". |
| A2 | Compact-family ★ (sup inside P) for one jointly PL parametrisation | ACCEPT | The two-stage finite cover (s = 1 for the threshold B, then per s) is correct. Scope is stated correctly: not arbitrary index families (sol's S1 covers those). |
| A3 | Hölder-α parameter increment suffices | ACCEPT | The lacunary embedding E_r has \|s−t\|^α ≤ C‖E(s)−E(t)‖ (checked: the j-term ≥ 2 sin(1/4)·2^{−αj}, both tails < sin(1/4) for large M). The McShane extension in z is jointly PL. No conflict with T2-G: its knot spacing ≈ 2^{−m^5}/m² against jumps ≈ 1/m is not Hölder for any α, and its θ-metric is not doubling. |
| A4 | Balanced VarDim T2 (incl. Hölder), local and box-uniform | ACCEPT WITH FIXES | The two-copy compile and the dilation centre-uniqueness argument are sound in outline. Write out the frozen `vardim_borel_local_rate` step and the finite-cover uniformity. Sketch level. |
| A5 | Less θ-regularity refuted (T2-G) | ACCEPT | Restatement of a given. |
| A6 | Bounded limiting kink density REFUTED (PExpr, no non-PL Φ) | ACCEPT | The one-spike event has probability bounded below. Exact identity h_j = √n·avg(Ex); plateau fraction ≍ n^{−1/4}; mom₈ ≳ n. Numerics agree. |
| A7 | Opposite-only reduced identity with surrogate for earlier inexact coords REFUTED | ACCEPT | d = mB1 is inexact (so (a'-red) fails at d), w ≡ 0 on the surrogate d = 0; h_j ∝ n^{5/16} on the spike gives mom₄ ≳ n^{1/4}. Distinct from T2-H (here the reduced composition is identically 0). |
| A8 | No iff from wiring + limit data | ACCEPT | Mask replaced by 0: same frozen maps and recursion, opposite outcome. |
| A9 | Algorithmic no-go (halting reduction) | ACCEPT (scope) | Π₁-hardness for a language that admits computable scalar maps continuous at the limit; \|T_e(m)\| ≤ \|m\|. It excludes nothing for restricted DSLs (stated). Low value. |
| A10 | Thin-set lemma (1) | ACCEPT | Checked: the image representation z = Ty is exact; the predictable killing holds; the actual kernel density ≤ (2π)^{−h/2}2^{h/2}T_jj^{−h} regardless of the conditional mean; the comparison lower bound uses ‖y'‖ ≤ (D+1)√n; the net mesh e^{−(kC+2)n} keeps ‖y'−y‖_F ≤ √n; the subset trace bound ≤ 1/4; (D₀v)^h with h ∝ n beats e^{O(n)} union and domination factors. Fix: state the kernel domination as an inequality of killed path measures with measurable versions (the proof's own last sentence). |
| A11 | Transposed (cascaded) Regime II: ∀s∃C_s floor at positive pivots + (H2)(b) + MomBddFast (or T3.3 hyp. 4 with all zeros inexact) ⇒ rate for all (H2)(b) tests | ACCEPT WITH FIXES | Sound. A frozen coupling plus an rms induction, with Lusin plus A10 handling Borel F₀ at actual rows; the floor is used only in A10. Fixes: (a) the "iff" is the trivial direction (power tests ⇒ MomBddFast), an execution-level equivalence, not a program characterisation; (b) "settles θ-dependent pre-leak inputs / inputs behind inexact pivots" only modulo MomBddFast or flatness; (c) the exact-label/partitioned variant (restricted single-row AC) is a sketch, so cite it separately. Consistent with C3 (zero innovation), T3.5-sharp (super-exponential), T3.4-tr (improves ∀c to ∃C). |
| A12 | Below-every-exponential extension refuted; floor not necessary per program | ACCEPT | Cites T3.5-sharp; the C3 prefix with g³ = Ag¹ is moment-free (P446b Prop 6.1(2)). |
| A13 | Floor quantifier order matters (∀s∃C_s holds, ∃C∀s fails, theorem applies) | ACCEPT | P(nm² > a log(n+1)) is polynomial in n; pivot = t·D_n with D_n ∈ [½, 2] off exponentially small sets; the decoder is continuous at the limit. |
| A14 | Finite feature-dictionary certificate ⇒ NCPI + flatness (product-of-sources variant ⇒ floor) | ACCEPT WITH FIXES | Core point correct: every rms-unit vector in a fixed feature span with PD empirical Gram has coefficients ≤ λ^{−1/2}, hence is flat. State: features need all μ_P-moments; inputs reading an inexact zero coordinate are excluded unless representable; the induction pairing with A11 needs writing out. It is a program-level replacement for NCPI/DirFlatFast on this class (a P449 OPEN item, partly closed). |
| A15 | Dyck region suffices: affine moment-free bodies, polynomial readouts, every-order tracking on {max_T M_T ≤ R}; with 7.1-Nec(2), exact tightness region for the class | ACCEPT WITH FIXES | Checked: an erased opposite pair extracts √(n_{o_in(s)}/n_{o_out(s)}), the M_T factor of the later node; no nonroot singletons; components ≤ 1; the cross-replica zero-deficit argument. Fixes: prove "primitive block ⇒ a valid Stein refocusing tree of the program" (asserted via the reads); Nelson hypercontractivity is not in Mathlib. Tightness iff only (necessity is non-tightness, not a tracking converse; stated). |
| A16 | Polynomial programs: tracking in probability iff W₂ − 2LW₁ + L² → 0 | ACCEPT | L = the degree-0 part of W₁ is the moving centre (dilation plus UI from hypercontractive Paley–Zygmund). Both directions hold. |
| A17 | Branching extension: polynomial bodies, polynomial feedback | ACCEPT WITH FIXES (proof incomplete) | The link-tree/head invariant ("each extracted factor charged once, weight is an M_T") is described, not proved. Plausible, but needs an independent written proof before it is relied on. |
| A18 | Subpower schedules: all polynomial programs track, so the polytope is not necessary for tracking | ACCEPT | Nonnegative-degree homogeneous parts vanish on all integer profiles, hence identically. Agrees with sol S14. |
| A19 | Feedback class with a terminal moment + continuous scalar: every unbounded M_T can obstruct tracking | ACCEPT | Escaping centres plus a locally finite V-dip map Ψ (continuous everywhere) give empirical 1 against centre 0 with probability ≥ ½. A non-uniform-continuity mechanism, valid for the stated class only. |
| A20 | Decoder on Y destroys tracking at any unbounded n_c/n_d | ACCEPT | avg_d g⁴ = γ(avg g¹ + t·avg\|g¹\|) exactly; γ·t ≍ √γ → ∞. |
| A21 | Hoisting of in(k) = ∅ uses; forced edge outside U_R harmless | ACCEPT | Pointwise linear identity; example mean √(n_d/n_c) ≠ 0 recomputed. |
| A22 | Direct return u = W1/√b, y = Wᵀu/√a: polynomial tests track iff log(a/b)/log b → 0 | ACCEPT | Var(S^p) ≥ 2p²/a by the chi-square recurrence and Cauchy–Schwarz; monotone covariance ≥ 0; lower bound 2p²γ^{2p−2}/b → ∞. |

### sol

| # | Claim | Verdict | Reason / fix |
|---|---|---|---|
| S1 | Uniform polynomial tails for a compact frozen PL family (sup_ϑ P), and P(sup_ϑ) under joint PL | ACCEPT WITH FIXES | Uses the profile table with a coordinate cap ν^a, a Lipschitz constant O(ν^{−1/(2q)}) on D_ϑ, McShane, and the Gaussian distance moment (h+√2)^{2h}: correct. It answers ★ as literally posed (index families). Fix: write the common clipping certificate over the index set explicitly. |
| S2 | Locally jointly PL φ any order + (H-cont) ψ + continuous Φ ⇒ rate (square) | ACCEPT | Same theorem as A1, by a different route. |
| S3 | Population bounded kink density REFUTED | ACCEPT | Checked: plateau rows ≍ b, coefficient of q ≥ c b, mom₄ ≥ c b⁴/a = c\|m\|^{−1/5} → ∞ (slow; numerics agree). The (H-cont) envelope must use b = \|m\|^{1/10} as the supplied scalar (it does). |
| S4 | (H-cont) + (a'-red) at every zero pivot ⇒ all-degree rate | ACCEPT | Small lemma: (H-cont) ⇒ (H1-comp) under moving continuous embeddings (ball/tail split), then Thm 1.1B. |
| S5 | Opposite-only reduced identity on a putative reduction REFUTED (T2-A spliced with 1{v' ≠ v}) | ACCEPT | Equivalent to A7. |
| S6 | Flat (e^{−1/m²}) kink perturbation still fails | ACCEPT | The factor cancels in y_i; the coefficient ⟨E,x⟩ does not involve π. |
| S7 | Frozen-graph iff candidate REFUTED (T2-A vs constant input) | ACCEPT | Equivalent to A8. |
| S8 | Single-exponential terminal theorem, exact affine Gaussian dictionary | ACCEPT | The Chernoff exponent is made arbitrarily large by L¹ approximation; a finite list for the prefix is essential (stated). Subsumed by A11 when MomBddFast holds; an independent technique. |
| S9 | Dictionary variant (iid seeds, finite Borel prefix list) | ACCEPT WITH FIXES | Direct extension; sketch level. |
| S10 | Transposed example g = A1, v = A(1+αg), h = Aᵀ1, y = A((1+δ)v) at the ∃C floor | ACCEPT | Block decomposition y = β₁g + β₂E₂ + γ₀1 + σ(I−P₁)E₃ verified; tests of (g,y) only. |
| S11 | Legal decoder realising α = e^{−cn} | ACCEPT | Rationally independent Cantor code plus a disjoint-range length decoder; P(\|m\| < e^{−cn}) ≤ √(2n/π)e^{−cn}. |
| S12 | A necessary positive-pivot floor REFUTED (g, v, y = Ag, h = Aᵀ1) | ACCEPT | Equivalent to A12. |
| S13 | Necessity of DirFlatFast REFUTED (spiky inexact pivot, transpose reads 1) | ACCEPT | Correct but mild: the transpose input is insensitive. |
| S14 | Two-use slice g = A1, y = Aᵀh(g): all Borel h, readouts track iff log(1+γ) = o(log ν) | ACCEPT | Conditional law recomputed (mean γD, variance V(1−1/b)). The density-segment estimate gives sufficiency; the monomial d > 1 + 1/(2δ) gives necessity in probability. Same boundary as A22 (Borel h here, polynomial there). |
| S15 | Feedback restores necessity of the direct edge (x = g(1+H(\|m\|))) | ACCEPT | avg y = γS(1+H) exactly. |
| S16 | U_R with the original scalar DAG not necessary (forced edge, y = J(m)g) | ACCEPT | Equivalent to A21. |
| S17 | Hoisting identity | ACCEPT | Trivial. |
| S18 | Indirect edge necessary with feedback: Y plus pair code with row access to g³ | ACCEPT | Identity avg g⁴ = γ avg(g¹g³) + γβ avg\|g¹\| verified; g³ rows distinct a.s.; the (H-cont) envelope of the code is via dyadic cells. Equivalent to A20. |

No REJECTs. Every REFUTED claim in both answers was re-verified (program legality, the (H-cont)/PExpr status of every
gate, the zero-pivot status, and the numbers). None contradicts T2-G, T2-H, 3.2, T2-A, C3, T3.5-sharp, CE 7.6 or C5.
Each new positive theorem excludes them for an identified reason (shown in the tables).

## Consolidated status per target

### T2 (rank-free, all degrees)
- **Established:** the rate holds for locally jointly PL(p) φ of any degree, (H-cont) ψ and tests of any degree, and
  Borel Φ continuous at θ* (A1 = S2). This includes θ-Hölder φ (A3) and, at sketch level, VarDim boxes (A4). The
  uniform-tail question ★ holds, both for index families (S1) and for jointly PL families with sup inside (A2). Full
  (a'-red) at every zero pivot plus (H-cont) gives the rate (S4).
- **Refuted:**
  - bounded kink density at the limit, for PExpr switching (A6, S3);
  - opposite-only reduced identities with surrogates for earlier inexact coordinates (A7, S5);
  - any criterion from wiring plus limit data, even under infinitely flat scalar agreement (A8, S6, S7);
  - a compiler-decidable iff in a language that admits computable continuous-at-limit scalar maps (A9).
- **Open:** a semantic program-level iff for non-PL (H-cont) φ. Also open: finite-width density control of switching
  arguments at the leak scale (practical ReLU backward), and θ-moduli between Hölder and T2-G (non-doubling).

### T3 (zero pivots with transposes)
- **Established:**
  - the thin-set lemma (A10);
  - multi-step transposed Regime II at a ∀s∃C_s single-exponential floor, given MomBddFast or T3.3 hyp. 4 (A11). This
    answers "∀c vs ∃C" (∃C suffices) and covers cascades on one matrix modulo moment control;
  - the terminal affine-dictionary theorem (S8, S10);
  - the feature-dictionary certificate, a program-level NCPI/flatness replacement on its class (A14);
  - the floor quantifier order matters (A13);
  - the floor and DirFlatFast are not necessary per program (A12, S12, S13);
  - a legal decoder sitting exactly at e^{−cn} (S11).
- **Refuted:** going uniformly below every exponential (a given, T3.5-sharp).
- **Open:**
  - a program-level discharge of MomBddFast for Borel programs with transposes;
  - a program-level iff, or a per-execution Regime II–III boundary;
  - which scalar-to-row maps can exploit a sub-exponential innovation;
  - the partitioned exact-label variant of A11 (sketch).

### T7 (feedback, transposes, unbalanced widths)
- **Established:**
  - two-use slice: the exact moving-centre iff, log(1+γ) = o(log ν) (S14 for Borel, A22 for polynomial);
  - the polytope is not necessary for tracking (subpower: A18, S14);
  - feedback makes the direct edge necessary (S15). Every unbounded M_T obstructs tracking in a class with a terminal
    continuous scalar (A19), and a decoder on Y makes an indirect edge necessary (A20, S18);
  - in(k) = ∅ uses are hoistable, so U_R on the original scalar DAG is not necessary (A21, S16, S17);
  - an exact tracking test for polynomial programs (A16);
  - the Dyck region is the exact tightness region for affine bodies with polynomial tests (A15, with fixes).
- **Proof incomplete:** the polynomial-branching and polynomial-feedback extension (A17).
- **Open:**
  - Borel moment-free sufficiency on {M_T ≤ R};
  - classification of feedback information patterns (a row tag plus intervening scalar reads);
  - moving-centre necessity for general Borel programs.

## Safe to formalise
- **Now:**
  - A1/A2: the register theorem over `vardim_initial_scalars_balanced_rate_identity_holds`. Paper prerequisite: a
    formal T2.2.
  - A3: the Hölder encoding.
  - The counterexamples A6, A7, A8 and S3, S6 (Gaussian counting).
  - The S14/A22 two-use slice (the necessity half needs the chi-square moment lemma; A22 also needs Paley–Zygmund
    with a hypercontractive constant).
  - Hoisting (A21/S17).
  - S10, S11.
- **After write-up fixes:**
  - A10: state the killed-kernel domination measure-theoretically first; this is the critical-path lemma.
  - A11, with execution-level hypotheses named as such.
  - A14.
  - S1: write the uniform clipping certificate.
  - A15: prove the block ⇒ refocusing-tree map; Nelson is missing from Mathlib.
- **Not yet:** A17 (needs an independent proof), A4 (sketch), A9 (low value).
