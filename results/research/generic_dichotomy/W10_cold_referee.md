# W10 cold referee of RESULT.md

Read RESULT.md in full; opened W1 (Lemma D, Thm A* proofs), W2 (§1-§9), W4 (T2 scope), W6 (X2, X3), W7 (head), W9 (all),
FRAMEWORK, PLAN, and `tensor_engine/assumptions.py` / `onset.py` (premise texts). Nothing run, checked out or committed.

## Overall verdict: ACCEPT WITH CORRECTIONS

The mathematical core (Theorem A, Theorem B's induction, M1, T4, X2, X3) survives my independent re-derivation.
The problems are statement-level: one literally false statement (Theorem A as written in §2), hypotheses that are
mislabelled or missing from the PROVED headline, PROVED labels on unrefereed items, and an over-reaching §7. "PARTIAL"
is the right verdict line; "larger than asked" cannot be judged from the document (the ask is never stated in it).

## Findings

| # | Where | Sev | Problem | Fix |
|---|---|---|---|---|
| 1 | §2 Thm A | must-fix | R₁ is never constrained. W1 needs sup‖D_j(c)−D_j(c₀)‖ ≤ 1/(8‖D_j(c₀)^{-1}‖) on Δ(c₀,R₁) (Lemma D uses γ ≤ 1/8). As written the statement is false: D(c)=c, c₀=1, R=R₁=2, m=0, H=|x|: M_j=0 so (E) holds for every τ, ε₁=R₁=2, yet I(c)=E|cN|=√(2/π)|c| is not analytic at c=0 ∈ Δ(1,2). | Add the D-closeness condition to the definition of R₁ and state ε₁ under it. |
| 2 | §7 | must-fix | "Premises discharged" overreaches. The quoted premises are not all "limit quantity ≢ 0": `NONCANCELLING_CHANGE_TERMS` asserts pairwise *nonnegative correlation* (a sign claim), `PRODUCT_CHANGE_MOMENTS` asserts mean squares *within constant factors* and no concentration (uniformity), `TRAINED_ALIGNMENT` is about the step by which alignment is built, which "may grow with the width" (k not fixed), `MOMENTUM_NONCANCELLATION` is a statement about leading exponents of a general parameterisation. Theorem B gives a.e. nonvanishing of a fixed-k μP width-limit scalar; it gives no sign, no uniform constant, no k(n). Line numbers cited are stale (580/702/1240/1246/2134 vs actual 578/700/1315/1321/2182). | Say which part of which premise (nonvanishing of a named fixed-k limit coefficient) is covered and that sign/uniformity/k(n)/exponent parts are untouched; drop line numbers; list the premises that are not discharged. |
| 3 | §0, §3 M1 | must-fix | Hypothesis mislabelled: "pivot non-degeneracy: convenience". W2 §3.5(iii)/§5.1 says a pivot ≡ 0 with non-constant relation coefficient is *untyped*, so the component is outside the certificate and "U∖Ω null" fails there. It is convenience only when the relation has c-free coefficients. Also §0's PROVED list for Thm T omits H-fresh, H-tok, H-α, H-ρ, H-V₁ (B·P ≤ V−1, which fails for realistic token batches vs vocabulary), frozen gains, α_res ≠ 0, and says nothing of their unproved generic validity (W9 §4). | State (ND) "each pivot ≢ 0, or ≡ 0 with c-free relation, on every component of the preceding good set" as a hypothesis of M1/B; put Thm T's hypotheses into §0. |
| 4 | §2 Thm B, §1 | should-fix | Property Γ (Ż coefficients as E[ψ(CF)·CH] regression moments) is used in the induction (T4/T6) but is not a hypothesis of Theorem B; §9 calls it "affecting only the identification". W2 §11.1: for Borel φ′ (relu) the typing of γ rests on it. | Make Γ part of the definition of "limit scalar" in §1 and say so; keep the width-limit identification separate. |
| 5 | §0 PROVED list, §9 | should-fix | Items marked PROVED in §0 that W9 did not referee: M2, M3a, M4a, M5a, T1/T2, W8 (C1-C3, Thm L), W7. M3a (Adam/sign/Lion on hidden matrices, any k, B, history) is the headline new capability and the one P450 left open, yet is lead-checked only. | Tag each §0 item "(refereed)" / "(lead-checked, unrefereed)"; call M3a PLAUSIBLE-PROVED until refereed. (My own pass over W2 §7.2 found no error, see D4.) |
| 6 | §2 NA paragraph | should-fix | "NA holds on all of Ω in M1-M5" is argued only for the input-layer relu argument A_{k′}. Not argued: sign-type reads of kernel arguments G_l (M3, M4a; non-structural zeros of Σ_u ρ_u s_u are null by Fubini in the fresh carrier Y_{lu}, but this is not written) and the W2 §3.4 Corollary it replaced is the false one. | Add the one-line Fubini argument for G_l = Σ_u φ′(X^f)Y_{lu}s_u and for the transposed kernels, or restrict the NA claim to M1/M2/M5a. |
| 7 | §0 "tame", §5 | should-fix | §0 says "any tame Lipschitz map" but the actual class is Lipschitz with φ′ bounded and (continuous or piecewise constant): it includes non-tame C¹ activations, and the proof "never uses tameness". The refuted statement ("unrestricted") is never stated. X2 is an inadmissible program (c inside the threshold relu(h−c)); X3's activation g=(h²−1)u−2hu′+u″ has quadratic growth (not Tier 1), so neither contradicts M1; realisability "trained scalar threshold" is asserted, not constructed from the constants list; T4 is a model, not a program. | Replace "tame" by the precise class; state the refuted claim (dichotomy for arbitrary Borel Lipschitz / polynomially bounded C^∞ activations when c enters a threshold, in P450's limit-program setting); mark X3 "checked by W10, not W9"; say T4 is a model class. |
| 8 | §4 C2, §7 | should-fix | D2 "on the component" certifies N ≢ 0 on the component of c*. Discharging a premise at the user's c₀ also needs c₀ and c* in the same component of Ω: a certified path/box chain avoiding all removal sets. §4 mentions "box chain" only in the wall-list sentence; C2 does not include it. C1 says NA is "given by Theorem B on all of Ω": Thm B (4) gives only all-or-none; "all" comes from the member proofs. | Put the connecting path into C2; fix the sentence. |
| 9 | §1 | should-fix | Setting is a fixed batch repeated at each step (FRAMEWORK §1); fresh-vs-fixed is explicitly out of scope in CLAUDE.md, yet §7 applies results to engine premises about ordinary training. | State "fixed batch" in §0 and §7. |
| 10 | §6 D4 | minor | "now unconditional" rests on Cluckers-Miller read through a summarising tool (W7 header); RESULT admits it in one clause. | Say "conditional on CM11 Def 3.4/Thm 3.11 as summarised". |
| 11 | §2, §3 | minor | "Necessary removals η=0, χ=0, pivots=0" is example-level necessity (T3 Prop 1.3 for tanh), not necessity for every program. M1 omits optional hidden biases and ℓ′ analytic, f^{(0)}≡0 (μP readout) from the statement. | Wording. |
| 12 | §0 | minor | "larger than asked on two axes": the ask is not in RESULT; PLAN states P450's OPEN cells. | Quote the ask, or drop the sentence. |

## Details

### D1. Theorem A (re-derived)
Lemma D (W1 §3.1): D=D₀(I+G), γ=‖G‖≤1/8; u=(I+G)^{-1}(w−η), w=D₀^{-1}(x−m₀), η=D₀^{-1}δ. Writing u=a−r with |r|≤γ′|a|,
γ′≤1/7: Re uᵀu ≥ Re aᵀa − ν|a|², ν=2γ′+γ′²≤15/49 (bilinear Cauchy-Schwarz is valid for complex vectors). With a=p+iq,
Re aᵀa=|p|²−|q|² so Re uᵀu ≥ (1−ν)|w−Re η|² − (1+ν)|Im η|²; |w−Re η|²≥½|w|²−|Re η|² gives
|e^{−½uᵀu}| ≤ exp(−(1−ν)|w|²/4 + (1+ν)|η|²/2) ≤ exp(−|w|²/6 + |η|²) since (1−ν)/4 ≥ 17/98 > 1/6 and (1+ν)/2 ≤ 32/49 < 1.
|s/det D| ≤ (8/7)^K/|det D₀| from |det(I+G)| ≥ (1−γ)^K. Normalising N(x;m₀,3S₀) gives the stated constant. All steps check.
The holomorphic factor s/det D(c) avoids any square-root branch: correct. Schwarz step on the vector function
g(ζ)=m(c₀+ζu,y)−m(c₀,y): |δ|≤M|c−c₀|_∞/R₁, hence Λ|δ|²≤τM² for |c−c₀|_∞≤R₁√(τ/Λ): radius as stated. Dominated
convergence + Morera + Osgood (Lemma P): correct. The radius uses R₁ with the D-closeness condition; RESULT omits it (#1).
Corollary A′ (ε₁ independent of y and of q's): correct; outer functions are holomorphic with a y-uniform bound when q₁=0.
Lemma Z (density point, minimal-order homogeneous polynomial P_m, E_r↓{P_m=0}): correct.

### D2. Theorem B
Ω_i := Ω_{i−1} minus the zero sets of the removal functions on those components where they are ≢ 0. The functions are
analytic on Ω_{i−1} (induction invariant), so the typing is sound; countably many components (second countability); the
union of relatively closed subsets of disjoint open components is relatively closed, so Ω_i is open and U∖Ω_i closed and a
countable union of null sets. Claims (1)-(3) follow. (4): ρ_c>0, so P_c(X∈A)=0 ⇔ Leb(A)=0, independent of c: correct.
The "closed" in (3) is relative to the component C, not in U; harmless. Gap: the induction needs the certificate (chain per
component) at every stage; on a component with a ≡ 0 pivot and non-constant relation there is none (#3). Γ enters
the step for γ (#4).

### D3. M1 carrier check (hand re-derivation)
Input layer, step k′: A_{k′}(x)=x̃·X_U − Σ_{l<k′,u} θ_{k′lu}(ξ_u·x+ρ) φ′(A_l(ξ_u)) X_{lu}, X_{lu}=η_Uχ_u^{(l)}g_0^{(l)}(u)
=D_{lu}N^b_{1,l,u}+m_{lu}. Recomputed ΔU, Δb on h_0(x): −η_Uχ(ξ_u·x+η_b/η_U)φ′(A_l)g_0. Coefficient of X_U is exactly 1
(no decay), of X_{lu} is c-free given ρ fixed and β fixed. Note the claim is **not** "each fresh coordinate is read by only one
non-polynomial argument": X_{lu} is read by every A_{k′}(x), k′>l, all x, with c-free coefficients; the working criterion is
"A is a c-free Borel function of the carriers, carriers being the scaled whole vectors". RESULT §2's wording ("read by
no other non-polynomial argument, else PC") is accurate for hidden forward coordinates only; §3 should say this.
Search for a second use with a different c-scale: N^b_{1,l,u} appears (i) in X_{lu} only, (ii) polynomially via Cholesky
inside later m's (N=D^{-1}(X−m), holomorphic), never in φ or φ′ elsewhere; the g_0 of step l is consumed only by the
U/b update (W_1's own update uses δ_1 and a_0, not g_0). X_U appears as A's coefficient-1 term and polynomially. v₀ enters
δ_L=v^{(l)}φ′(h_L), hence m of X^f_{L,k′,x}, never a φ argument. Hidden biases: inside the absorbing carrier. Ż terms:
Σγ′a_0(x″)=Σγ′φ(A) is CF-linear-growth (φ Lipschitz, A linear in carriers with c-free coefficients because |φ′|≤C).
I found no second use. Hidden pre-activation: h_i^{(k′)}(x)=s_{k′}π^f N^f+m, single argument, T10 applies; all c-dependence
(κ, γ, L, s) sits in m; shifts are scalar(c)×Tier-1 vector (δ=φ′·g with g linear in carriers, δ_L=v·φ′), no product of two
unbounded vectors. Holomorphy with uniform linear bound on a small polydisc: yes.
Without input bias: coefficient (ξ_u·x) c-free, no ρ constraint, joint in all constants including η_U, σ_U: confirmed.
With bias, ρ=η_b/η_U fixed is a one-parameter slice (independent (η_U, η_b) is OPEN M1′b, as RESULT says). Antipodal/duplicate
inputs and χ^{(0)}≡0 give constant-coefficient relations and are fine; only non-constant relations are untyped (#3).
NA for relu: A_{k′} piecewise affine in X_U with slope x̃≠0 on finitely many polyhedral cells (φ′ piecewise constant), done in
carrier coordinates (Lebesgue null in X-space is the right notion by NA-independence): correct.

### D4. M3a spot check (unrefereed)
Rows ρ^i_{lu}(r)=φ′(X^f_{i,l,ξ_u}(r))·Y^i_{lu}(r), Y=χ g_i a scaled fresh backward carrier of W_{i+1}^T; columns
φ(X^f_{i−1}(s)). Kernel argument G_l is a c-free function of carriers; Q bounded; F(c,ρ) holomorphic and y-uniformly bounded by
Cor A′ (q₁=0); F enters only m of the next forward carrier (single-argument absorption) and of Y^{i−1} for the transposed
shift. Order of chain (backward L→1 within a step) makes the r-integral in F^T a prefix integral. Relative-ε: |√(Σbg²)+ε̃|≥Re ε̃
gives holomorphy. I found no error; the top-matrix obstruction (single coordinate v₀ with ratio χ^{(1)}/χ^{(0)}) is
correctly identified. Still unrefereed.

### D5. Counterexamples
T4: E relu(aV)=|a|/√(2π), so s(c)=(2π)^{-1/2}E|c−R(Y)|, R=sin y+sin√2 y; s″=2ν(density of R(Y))/√(2π)
in distributions. If s analytic near c then the density is bounded near c. R′=cos y+√2cos√2y; critical points are nondegenerate
(sin²θ₁=4sin²θ₂ and cos²θ₁=2cos²θ₂ force 1=2+2sin²θ₂, impossible), each gives ν([v,v+t))≳√t, so the density is unbounded
at every critical value; critical values are dense in an interval by Kronecker density plus transversality. Hence s is analytic
at no point of that interval. W9's constant fix (η′≤mη/32) is needed and should be written into W4/RESULT. Correct.
It is a statement about the moving-direction *model* with a non-polynomial slope; it does not contradict T2 (polynomial).
X2: N(c)=E[g(h)(h−c)₊], N″=g(c)φ(c), analytic N ⇒ g′ analytic and =1_K a.e., a {0,1}-valued a.e. analytic function is constant on
an interval, contradicting |K∩I|>0 and I∖K open nonempty for c₀∈K. Correct. X3 (not W9-refereed): G=φu, g=G″/φ
=(h²−1)u−2hu′+u″, N=∫_c^∞(h−c)G″=G(c)=φ(c)u(c)≥0 with zero set exactly K; Whitney's u from memory (standard); correct,
but g grows quadratically.

### D6. §0 verdict line
"PROVED in a class" is supported for M1 (modulo #1-#4 corrections), Theorem B and Theorem A. Not supported as PROVED without a
qualifier: M2, M3a, M4a, M5a, T (semantic hypotheses), C1-C3, Thm L (#5, #3). "REFUTED unrestricted" is supported only in the
sense of #7. "OPEN at four named obstructions": §6 lists O1, O2, attention-Adam, plus items 4-5; the count "four" does not
match the §0 list of three (O1, O2, O1-attention); fix the count.

### D7. Engine consequences
Logic of "Theorem B + D2 certificate ⇒ nonzero a.e. on the component" is valid (analytic N≢0 on connected open C ⇒ null
closed zero set; certificate gives a point of Ω with N≠0). What it cannot give: nonzero at the user's c₀ (a null set may contain
it; §7's scope sentence says this, good), results across walls, anything for the release models (SwiGLU+AdamW: RESULT
says nothing discharged, which is honest). #2 and #8 are the corrections needed. The "verified core would check" paragraph
(admissibility as a type-checking problem) is a design claim: decidable only given the scale expressions in a decidable field
of expressions; fine as stated.

### D8. Internal consistency
Theorem A statement (§2) vs W1 radius (#1). §0 "any tame" vs §3 class (#7). §2 "NA ... all of Ω in M1-M5" vs W9 (#6).
§3 "convenience" vs W2 §3.5(iii) (#3). §10 is "(pending)": this file. No other contradictions found.
