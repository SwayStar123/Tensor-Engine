# P446b referee report (native Opus, 2026-12-09): the retry answer P446b-neon.md

All six required items fixed; no new counterexample survives; wording-level fixes only.

1. Thm 1.1B fixes 1–4: ACCEPT (leverage display; G_r = Q(D̄_r + D̄_r^{p+1}) with all six product terms re-derived;
   Hyp(k) recursion non-circular, c_k(θ*) = c*_k and continuity derived; "strictly contains (H2)(b)" withdrawn,
   given Hyp(k) every (H2)(b) observable is (H1-comp)).
2. Repaired Thm 1.2 (Z₀ = Z_ex ⊔ Z_dead; exactness on Z_ex identically in v_dead; dead matrices never reused;
   DeadOsc envelopes): ACCEPT WITH MINOR FIXES: (a) the syntactic "otherwise k cannot lie in Z_ex" is only
   sufficient (symmetric dependence allowed); (b) the "only-if is false" example needs a direct argument for (H2)(b)
   tests (G7 covers only PL tests); (c) Step 3 assumes the rate form of (I5); (d) define H in Case 2 as in Case 2a.
   Referee B's counterexample is excluded; attempts to break it (dead coordinates feeding moments, Borel decoders,
   transposes of live matrices, S_X = ∅ dead steps) fail.
3. VarDim feedback Thms 3.1, 3.2, 3.3(2): ACCEPT (class factorisation, window-average Lemma 1.2 along ratioFilter,
   weights, cross-scale seeds, M₄, block-diagonal P_U, two-tail continuity of θ*(r) and realLimit, compactness;
   3.2(4) scope fixed).
4. §3.3 corrections: ACCEPT (any-collection asRankStab implied only under Cor 1.1A).
5. C1b (φ₂ = 1 + 𝟏{m ≠ 0}), C1c (Φ₂ = 𝟏{θ₁ ≠ 0}): ACCEPT.
6. Thm 4.1 (forward-only VarDim scope): ACCEPT. Thm 4.2 VarDim box: ACCEPT. Prop 6.1: ACCEPT ((2) only for u_P
   tests; (3) delete inline "Wait", define A_{n,r,ε} via ∃θ). §7 errata: ACCEPT.

## Consolidated status of P446 (first answer as refereed + retry)

Standing: square NETSOR⊤⁺, any transposes, φ, ψ jointly Borel, Φ Borel continuous at θ*, frozen maps polynomially
bounded; "rate" = O(n⁻ˢ) every ε, s, hence a.s. under every coupling.

Proved: Lemmas 1.1–1.5; Thm 1.1B (Hyp(K): (H1-comp) for every φ_k at (μ_{P_{k−1}}, θ*_k), (H2)(a'-red) at every zero
pivot, (H1-comp) for ψ; every (H1-comp) test and every scalar at rate); Cor 1.1A ((H1) + constant-c* (H2)(a)-uniform:
every (H1) test, in particular every parameter-free Borel polynomially bounded test); Prop 1.1B-rel; Thm 1.3 (on the
prefix rank event R_n, (H2)(b) observables); repaired Thm 1.2; Thm 1.4 modes (exchangeability; bounded tests: Lʳ,
uniform single-row means, conditional L¹ and a.s., iid distinct rows; unbounded tests with global polynomial bounds in
(u, θ)); Prop 1.5 (limit = frozen-θ* law = TP3's Z); Thm 2.1 (moment-free square zero / relation / Gram stability, C₀
independent of f); Lemma 2.2 (Lean form); Thm 2.3 (VarDim box zero / relation / Gram stability); Thm 2.4; any-collection
asRankStab under Cor 1.1A; Thm 3.1 (VarDim feedback at one ρ, ratio schedules); Thm 3.2 (balanced box: continuity of
θ*(r), realLimit; uniform tails around the moving centre; a.s. on summable schedules; modes); Thm 3.3; Thm 4.1
(controlled class, square one-orientation, VarDim forward-only); Thm 4.2 (rank-free, (H2)-free, (H-cont) degree ≤ 1 φ,
≤ 2 ψ, any transposes, square and VarDim box); Prop 6.1.

Refuted: TP3's PL⁺ with polynomially bounded tests and PC theorem (G4); dropping (H1) on a test/moment (C1), a
nonlinearity (C1b), its local uniform bound (C1''); Φ discontinuous (C1c); pointwise-in-θ exactness (C2b);
(H1) + (H2)(b) + terminal asRankStab (C3); Lʳ modes without global θ-bounds (C4); unbalanced widths with transposes
(C5); hypotheses missing at one ratio of a box (C6, C7); controlled growth with transposes (G2); original Thm 1.2 and
its "iff"; "Thm 1.1B ⇒ any-collection asRankStab"; "(a'-red) + (H1-comp) strictly contains (H2)(b)".

Open: necessity / characterisation for multi-step programs with zero pivots and transposes (full-row Borel tests);
rank-free non-PL Thm 4.2 at degree p > 1 with transposes; feedback with transposes on unbalanced widths; VarDim
versions of repaired Thm 1.2 and Thm 1.3; when (H2)(b) tests survive reuse of an inexact-pivot matrix.
