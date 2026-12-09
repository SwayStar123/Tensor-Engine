## Focus (in priority order)

The referees agree: T2's naive extension is REFUTED (Counterexample 3.2 meets Thm 4.2's hypotheses at uses 0–3);
Lemma T2.1 holds; Thm T2.2 is a reduction lemma (rate at all degrees ⇔ MomBddFast ⇔ ZdotSumMomFast), not a
program-level characterisation; Thm T2.3 holds after repairing condition (iv) (both referees list the repair); the
counterexamples survive. T3: Thm T3.1, Prop T3.2 PROVED; T3.3 holds under execution-level NCPI + DirFlatFast with a
critical proof fix (unmasked projected answers on {L̂_mm = 0}); T3.4 is proved for one 3-step program without
transposes; CE T3.5 survives; the general "four-regime dichotomy" is rejected.

1. **T2, the program-level hypothesis.** The open core: a checkable condition on the program (not on its execution)
   implying ZdotSumMomFast (= MomBddFast) for locally JointPL φ (or bounded-kink-density PExpr) with interleaved
   transposes. T2-F shows any proof must control the basis-invariant sum Ż^sum, not its terms. Candidates: pivot
   stability of every coordinate feeding an opposite-orientation use, derived from exact all-u identities (an
   (H2)(a′)-type syntactic condition); a growth-degree budget along opposite-orientation paths (as in G9's d_g, d_h).
   Prove the best one, and give a counterexample for each weaker condition. State the repaired T2.3 in full first.
2. **T3, general Regime II.** Prove or refute: for every multi-step square program (with transposes) whose empirical
   pivots satisfy P(L̂_kk < e^{−cn}) = O(n^{−s}) for all c, s at every k reached by a reused inexact-pivot matrix,
   every (H2)(b) test converges at every rate under every continuous-at-θ* Borel decoder. T3.4's proof uses the
   absence of Aᵀ (a₃ independent of what decoders read); find what replaces it with transposes, or a counterexample.
   Then the boundary between Regimes II and III.
3. All must-fix items of both referees (T2.3 (iv) both repairs; T3.3 Step 4(1) unmasked answers, cond_fluct_le with
   the projected Gaussian, (I4-Γ) for unbounded f, example (c)'s range [3/11, 3/5]; Cor T3.1b with constant c*;
   T3.4 Step 3 direct MomBddFast proof and TV ≤ C√r; T3.5's Φ as an explicit Borel map of (m, y); citations outside
   §2 replaced with exact statements; VarDim parts written or marked sketch).
