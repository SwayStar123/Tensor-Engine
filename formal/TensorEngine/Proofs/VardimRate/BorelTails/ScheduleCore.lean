import TensorEngine.Proofs.ProgramsAS.Coupling
import TensorEngine.Proofs.VardimRate.BorelTails.Model
import TensorEngine.Proofs.VardimRate.Shared

open Filter MeasureTheory
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.VardimReal.BorelTails

open VardimRate Forward

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C]

/-- Ratio schedules need not be monotone or injective; the real reference width must diverge. -/
structure RatioSchedule (n : ℕ → C → ℕ) (w : ℕ → ℝ) (r : C → ℝ) : Prop where
  pos : ∀ c, 0 < r c
  width : Tendsto w atTop atTop
  ratio : ∀ c, Tendsto (fun m => (n m c : ℝ) / w m) atTop (𝓝 (r c))

omit [DecidableEq C] in
/-- A positive ratio schedule eventually stays in a box and escapes every finite minimum width. -/
lemma ratio_eventually_box {n : ℕ → C → ℕ} {w : ℕ → ℝ} {r : C → ℝ} (hn : RatioSchedule n w r) :
    ∃ R ≥ (1 : ℝ), Tendsto n atTop (profileAtTop C ⊓ 𝓟 (box R)) := by
  obtain ⟨R, a, ha, hev⟩ := eventually_balanced_minDim hn.pos hn.ratio
  obtain ⟨_, he⟩ := hev.exists
  refine ⟨R, he.1.R_one_le, tendsto_inf.2 ⟨?_, tendsto_principal.2 (hev.mono fun _ h => h.1)⟩⟩
  apply tendsto_comap_iff.2
  apply tendsto_atTop.2
  intro k
  filter_upwards [hev, (tendsto_atTop.1 hn.width) ((k : ℝ) / a)] with m hm hw
  exact_mod_cast (le_trans (((div_le_iff₀ ha).1 hw).trans_eq (mul_comm _ _)) hm.2.2 :
    (k : ℝ) ≤ minDim (n m))

/-- Exact summability at every positive exponent constant. -/
abbrev CostSum := ScaleSummable

/-- First Borel–Cantelli on the actual marginal deviations. -/
def CompleteOn (P : Observable C) (n : ℕ → C → ℕ) (r : C → ℝ) : Prop :=
  ∀ ε > (0 : ℝ), (∑' m, tail P (n m) (center P r) ε) ≠ ∞

/-- Fresh independent draws at occurrence m, even when an earlier occurrence has the same profile. -/
def ProductAS (P : Observable C) (n : ℕ → C → ℕ) (r : C → ℝ) : Prop :=
  ∀ᵐ W ∂Measure.infinitePi (fun m => law P.spec (n m)),
    Tendsto (fun m => average P (n m) (W m) - center P r) atTop (𝓝 0)

/-- Every occurrence-wise coupling, using the existing moving-centre coupling predicate with a constant centre. -/
abbrev AllAS (P : Observable C) (n : ℕ → C → ℕ) (r : C → ℝ) : Prop :=
  ProgramsAS.EveryCouplingAS (fun m => law P.spec (n m)) (fun m => average P (n m)) (fun _ => center P r)

omit [Fintype C] [Nonempty C] in
/-- First and second BC give the exact fixed-observable criterion; no use of a class-optimal upper exponent. -/
theorem vardim_borel_actual_tail_iff (P : Observable C) (n : ℕ → C → ℕ) (r : C → ℝ)
    (hX : ∀ m, Measurable (average P (n m))) :
    (AllAS P n r ↔ CompleteOn P n r) ∧ (ProductAS P n r ↔ CompleteOn P n r) := by
  have h := ProgramsAS.every_coupling_equivalence (fun m => law P.spec (n m)) hX (fun _ => center P r)
  exact ⟨h.2, h.1.symm.trans h.2⟩

omit [Fintype C] [Nonempty C] in
/-- The program marginals are measurable, including any finite zero-width prefix before the positive tail. -/
lemma observable_average_measurable (P : Observable C)
    (hp : MeasProgram P.spec P.D) (hm : Measurable P.test) (n : C → ℕ) :
    Measurable (average P n) := by
  let S := P.spec
  have hE : ∀ k ≤ P.D, Measurable fun W : WIdx S n → ℝ => execute S n W k := by
    intro k
    induction k with
    | zero =>
      intro _
      exact measurable_pi_iff.2 fun i => Fin.elim0 i
    | succ k ih =>
      intro hk
      have hprev := ih (Nat.le_of_succ_le hk)
      have hinput (i : ℕ) : Measurable fun W : WIdx S n → ℝ => input S n (execute S n W k) i := by
        have hh : Measurable fun W : WIdx S n → ℝ => history S (S.inputClass k) (execute S n W k) i :=
          measurable_pi_iff.2 fun t => by
            unfold history
            split_ifs
            · exact (measurable_pi_apply i).comp ((measurable_pi_apply t).comp hprev)
            · exact measurable_const
        have he : (fun W : WIdx S n → ℝ => input S n (execute S n W k) i) =
            fun W => S.σ k * S.φ k 0 (history S (S.inputClass k) (execute S n W k) i) := by
          funext W
          unfold input
          rw [hp.momentFree k (Nat.lt_of_succ_le hk)]
        rw [he]
        exact (hp.measurable k (Nat.lt_of_succ_le hk)).comp hh
      refine measurable_pi_iff.2 fun t => ?_
      cases t using Fin.lastCases with
      | cast t =>
        simp only [execute, Fin.snoc_castSucc]
        change Measurable ((fun H : Fin k → ℕ → ℝ => H t) ∘
          (fun W : WIdx S n → ℝ => execute S n W k))
        exact (measurable_pi_apply t).comp hprev
      | last =>
        simp only [execute, Fin.snoc_last]
        refine measurable_pi_iff.2 fun i => ?_
        unfold next
        split_ifs
        all_goals
          unfold Programs.eg
          split_ifs
          · simp only [Ops.linear, Ops.linearT, Ops.dot, Ops.sumFin_eq_sum, matrix]
            exact Measurable.mul (Finset.measurable_sum _ fun j _ =>
              by first | exact (hinput _).mul (measurable_pi_apply _) | exact (measurable_pi_apply _).mul (hinput _))
              measurable_const
          · exact measurable_const
  exact (measurable_empiricalAverage_history S n P.cls hm).comp (hE P.D le_rfl)

#print axioms vardim_borel_actual_tail_iff

end TensorEngine.VardimReal.BorelTails
