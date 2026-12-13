# SR-p479-conv: adversarial statement review of origin/cl-136-p479-conv (P479 §2 converses)

Verdict: **APPROVE** (no must-fix; optional items below).

## Checks

1. **Converse form.** `¬ Tendsto (P(1/2 ≤ |chainPower … − L j|)) (𝓝 0)` for every `L : ℕ → ℝ` says the test does
   not converge in probability to any deterministic sequence (at the fixed ε = 1/2). The paper's tracking is absolute
   convergence in probability to the moving centre (P479 §2.2 step (4): e_j = X_j − Φ_j = o_P(1)), so this is exactly
   its negation, for every centre at once. `¬(→0)` = "∃ε, frequently P ≥ ε", which is the failure notion of
   Theorem 2b ("along that subsequence"). Hypothesis `∃ᶠ j, n_c^δ ≤ M_T` with `1 ≤ 2δp` (forces δ > 0, p ≥ 1) is
   Theorem 2b's "infinitely often" and weaker than Theorem 2's (ii) along the whole schedule. Powers: closing test
   u_k^{p+1} with 2δp ≥ 1 (paper: one of u_k..u_k^{p+1}, p = ⌈1/(2δ)⌉+2); downstream u_a^p (paper u^{2p}, 4δp > 1);
   inner u_k^p. Each is a single named test, stronger than the paper's disjunctions.
2. **`ChainAdmissible`.** Gates read only `U.reads` (locality), are measurable and polynomially bounded, and
   `ConstantHyp` holds at every edge scale: the witness is a legal moment-free program in the sufficiency class.
   It is proved from the read chain and nodup (`chain_admissible`), not trivially true, and belongs in the
   conclusion (it certifies the witness), not as a hypothesis. Same conjunct as `vardim_stein_monomial_necessity`.
3. **`chainPower`** is `(chainProgram U l).average .input n o_k (x ↦ x_last^p)`: the class average of the executed
   chain program's terminal coordinate to the p-th power. Gates: 1 at the head (x_r = 1), identity read of the
   predecessor elsewhere, 0 off-chain; linear, moment-free. `execution` ties it to the walk polynomial. Genuine TP
   program test, same form as the reviewed `chainMean` (p = 1).
4. **Lemma 2c.** Lean: any u ∈ `T.derive.chain` (r included, k excluded), c = `outputClass u`, hypothesis only that
   r's matrix is absent from `derive.chain.tail`; conclusion `2 M_T²/n_c ≤ Var[chainMean]`. Paper: simple graph,
   matched pair (u, s_u), c = o_out(u), Var(d̂_k) ≥ 2M_T²/n_c, with d̂_k = Ave_{o_k} g^k under x_r = 1. Same class set
   (C(T) via output classes of chain elements), weaker hypothesis. `Var` lower bounds cannot be met by Mathlib's
   junk value 0 because the left side is positive.
5. **Stronger-than-paper claims are real.** No A15 / Theorem 1 (no Δ → 0 step: a direct Wick-positive variance floor
   on the single test replaces the elimination); no bounded proper subtrees; no ν → ∞; no simplicity (only 2c's
   root-matrix condition); no clean path (2b); no n_c ≤ n_{o_k} (2c). Not vacuous: `Refocusing` instances exist
   (Witness.lean, M_T = √(j+1)); balanced widths give M_T = 1, so with δ > 0 the hypothesis then holds only at
   n_c = 1, i.e. the content lives on imbalanced schedules, as in the paper.
6. **Docstrings** match the theorems; formalization.md lines are accurate.

## Optional

- The proof (`failure`) gives a width-free bound P ≥ (3/4)²/9^{len·p} whenever n_c^δ ≤ M_T; stating it pointwise
  (as `vardim_stein_monomial_necessity` does) would subsume the ∃ᶠ/¬Tendsto wrapper.
- Claim `statement` strings: say "fails to track every deterministic centre" and mention the admissible witness;
  in 2c's variance string, n is the cut's output-class width.
- `ChainAdmissible` sits after `∀ δ p, 1 ≤ 2δp →` though it depends on neither; could precede it.
- Without ν → ∞ the hypothesis also holds on bounded-width schedules, where the conclusion is plain finite-width
  noise; harmless (it only makes the statement stronger), but the prose "defeats tracking" means n_c → ∞.
