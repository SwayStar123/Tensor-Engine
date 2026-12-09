# P449 Lean fill: ConditionalTails.lean (T8)

You fill the `sorry` proofs of ONE Lean 4 + Mathlib file. You CANNOT write files (writes are denied): return the COMPLETE new file content in one ```lean code block in your reply. The file:
`C:/Users/ASUS/.ccpool/worktrees/fa3c2092/formal/TensorEngine/Proofs/ProgramsModes/ConditionalTails.lean`
Write no file. Run no commands that build or change anything (no lake, lean, git). You cannot compile: write
proofs carefully, preferring robust tactics and explicit Mathlib lemma names you have checked by reading the Mathlib
source at `D:/wt/csa2/formal/.lake/packages/mathlib` (read_file / grep it for every lemma you use; Mathlib renames
often: e.g. `condExp` not `condexp`, `eLpNorm` not `snorm`).

HARD RULES
- Never change a theorem statement, its hypotheses, binder order, or name. Never weaken a statement.
- Never derive False from a sorry, never add `axiom`, `sorry`-backed helper lemmas, `admit`, `native_decide`, or
  `@[implemented_by]`. Private helper lemmas with real proofs are fine (put them above their first use).
- If a proof is beyond reach, leave exactly that theorem's `sorry` and say why; finish the others.
- Match the surrounding code style: short one-line comments at key steps, no long prose.

MATH (refereed; read for the proofs):
- `C:/Users/ASUS/.ccpool/worktrees/fa3c2092/results/p449/P449d-neon.md`, section "Target T8": Theorem 8.1 (proof of
  (4)⇒(2), (2)⇒(1), (3)⇒(4) with the typewriter sets J_m, Steps 1–5), Corollary 8.2, Corollary 8.3.
- The retry `results/p449/P449d2-neon.md` §5 (Lean-ready statements, repaired CE 8.4).

REUSE (read these files; they compile on this branch):
- `formal/TensorEngine/Proofs/ProgramsModes/WidthConditioning.lean`: `condMean_complete_of_tails` (gives (4)⇒(2)
  from `MeanPower μ X c 1`, which follows from the tails condition and integrability on probability spaces),
  `condMean_deviation_mul_le_tail` (private there; re-derive what you need or copy its argument),
  `condMean_l1_of_meanPower`.
- `formal/TensorEngine/Proofs/ProgramsAS/Coupling.lean`: `ProgramsAS.ae_tendsto_of_summable` ((2)⇒(1)),
  `ProgramsAS.ae_tendsto_product_iff`.
- Definitions `CvI`, `SummableRate`, `MeanPower`: grep `def CvI`, `def SummableRate`, `def MeanPower` under
  `formal/TensorEngine/`.
- Mathlib: `MeasureTheory.Measure.infinitePi`, `measurePreserving_eval_infinitePi`, `MeasureTheory.condExp`,
  `condExp_of_stronglyMeasurable`, `setIntegral_condExp`, `MeasurableSpace.generateFrom`, unitInterval `volume`
  (`Mathlib/MeasureTheory/Constructions/UnitInterval.lean`), `Measure.prod`, `measure_limsup_eq_zero`
  (first Borel–Cantelli), Hölder `integral_mul_le_Lp_mul_Lq_of_nonneg`, Markov `mul_meas_ge_le_integral`.

Order of work: `tails_of_eLpNorm_le` (Hölder + Markov, simplest), then `tails_iff_complete_of_bounded`, then the
(←) directions of `condMean_ae_iff_tails` via the reuse lemmas, then `tails_of_condMean_ae` (the typewriter
construction: two-atom conditional expectation on `generateFrom {F}` equals the average on F / Fᶜ a.e.), then the
(→) directions of `condMean_ae_iff_tails` by instantiating Ω := (∀ n, A n) × unitInterval with
`(Measure.infinitePi μ).prod volume`, W n := fun ω => ω.1 n, and applying `tails_of_condMean_ae`.

Reply with: the list of theorems proved / still sorry, every Mathlib lemma name used (with the file you found it in),
and any step you are unsure compiles.
