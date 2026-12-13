# P478 — G5: general necessity with zero pivots and transposes

Please give complete proofs or explicit counterexamples, with every key step. For each target give a verdict: **PROVED**
(with exactly the hypotheses used), **REFUTED** (with a concrete counterexample and the strongest true replacement), or
**OPEN** (with what you could show). Aim for the complete end-goal theorem, not the next increment, and go further where
the mathematics leads: find the characterisation rather than a sufficient condition, and say what the most valuable next
result is. The givens are refereed: use them, do not re-derive them. Targets are ordered by value.

## 1. Setting and givens (read these files; they are part of this prompt)

All paths are under `D:/MyStuff/Programming/Python/AI/projects/Tensor Engine/`.

- Setting, limit, pivots, hypotheses (H1), (H2)(a'-red), (H1-comp), (H2)(b), (H-cont), "rate":
  `results/pro_prompts/P449_tp_master_theorem_leftovers.md` §1. Square NETSOR⊤⁺ programs, width n, any transposes,
  Borel maps, moment feedback, scalar maps continuous at the limit.
- Refereed givens: `results/lead136/givens/P449b2-neon.md` with `P449b2-referee.md` (Reduction Lemma T2.2, MomBddFast,
  T3.x Regime II/III, T3.5-sharp, C3), `results/lead136/givens/P446b-neon.md` with `P446b-referee.md` (Prop 6.1, rank
  events), and P454: `results/pro_answers/P454-astra.md`, `P454-sol.md`, judged by `P454-referee-opus.md` (use the
  referee's verdicts; claims it rejects or marks sketch are not givens).
- What is proved in Lean today (square and VarDim Borel feedback): `docs/formalization.md` in the worktree
  `.claude/worktrees/tp-master-g-abd6b2/`, the G5 section (search "G5 (H)"). The square master `borel_feedback_master`
  assumes exact relations at zero pivots near the limiting scalars and H1 after reconstruction; counterexamples C1,
  C1b, C1c, C3 are in Lean, C2a, C2b, C4, C6, C7 are paper only.

Already settled (do not redo): sufficiency under (a'-red)+(H1-comp) and under (H-cont)+(a'-red) (S4); transposed Regime
II at a ∀s∃C_s single-exponential floor given MomBddFast (A11) and the thin-set lemma (A10); no iff from wiring plus
limit data (A8: masking a scalar by 0 keeps the frozen maps and the recursion and flips the outcome); no compiler-
decidable iff in a language admitting computable continuous-at-limit scalar maps (A9); the floor and DirFlatFast are not
necessary per program (A12, S12, S13).

## 2. What "general necessity" must mean

A8 shows that any exact criterion has to see how the scalar maps behave near θ* together with the fluctuations of the
executed scalars θ_n, not just the frozen limit data. So the target is a criterion stated on **frozen-register
families**: the programs P(ϑ) obtained by deleting scalar instructions and feeding registers ϑ, evaluated on the
population law and on finite-n Gaussian draws at fixed ϑ, together with the law of the executed scalar vector θ_n.
Nothing may refer to the executed program's empirical Grams, pivots or moments beyond θ_n itself. A criterion that
quantifies over such families is "program-level"; MomBddFast of the executed G-columns is execution-level.

## 3. Targets

**T1 (main). A program-level iff with zero pivots and transposes.** For the square class of §1 (any transposes, zero
pivots allowed, Borel maps), characterise the programs for which every rate conclusion holds: convergence at rate (O(n^-s)
failure for every s at each fixed tolerance) of every moment, every scalar and every polynomially bounded Borel test
satisfying (H1) at the limit. Prove necessity and sufficiency of one program-level condition, or prove that no
program-level condition can be necessary and sufficient (a pair of programs with identical frozen-register families
and identical laws of θ_n with opposite outcomes, or a reduction showing the criterion must be execution-level), and
then give the sharpest program-level necessary condition and the sharpest program-level sufficient condition with the
exact gap between them.

**T2. Necessity of reconstruction at a zero pivot.** For a single zero pivot k reached with transposes (e.g. C3's
prefix g¹ = A1, g² = A(1 + m g¹) and its transposed variants), prove a converse: if the reduced relation (a'-red) fails
near θ* in a quantified non-degenerate way (state it on the frozen family), some (H1) test or moment fails to converge
at rate, or even in probability. Identify the per-program Regime II / Regime III boundary in program-level terms. If a
universal converse is false, give the counterexample and the strongest true converse (e.g. for scalar maps that are
locally Lipschitz, or analytic, at θ*).

**T3. Program-level discharge of MomBddFast for Borel programs with transposes.** Under the hypotheses of A11 except
MomBddFast, find a program-level condition (on frozen families and θ_n) that implies MomBddFast for the executed
G-columns, ideally one that is also necessary, so A11 becomes a program-level theorem.

**T4. VarDim.** Carry whatever holds in T1–T3 to balanced VarDim boxes (widths in [m, Rm], source normalisation) with
the same proof, or say exactly where it breaks.

## 4. Output

Write your answer to `.claude/worktrees/tp-master-g-abd6b2/results/pro_answers/P478-opus.md` (create it; overwrite nothing else). Start with a verdict table,
then one section per target with complete proofs. For each PROVED item add a short "Lean plan": the statement in the
vocabulary of the Lean files named in `docs/formalization.md` (e.g. `borel_feedback_master`, `Proofs/BorelFeedback/`),
the lemmas it needs that Lean lacks, and an estimate in lines. Mark every step that relies on an unrefereed claim. Do
not run lean, lake, pytest or any heavy computation; small numeric sanity checks in Python with n ≤ 10⁴ are fine. Do
not edit any repository file other than your answer, and do not kill processes you did not start.
