/- P483 §13 probability accounting: the failure probability of the good event of a sample from the failure
   probabilities of its energy checks and local sampling events. -/
import TensorEngine.Proofs.DyckTracking.Good

open MeasureTheory Finset Real
open scoped ENNReal Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k p : ℕ} {R : ℝ} {U : Usage C M}
  {E : FitData U p} {ch : Chains E K R} {thr ε' : ℕ → Fin 4 → ℕ → ℝ} {ε : ℝ}

/-- The constant of the failure recursion of `K` steps. -/
def recConst (K : ℕ) : ℕ := (rec_bound K).choose

/-- A good sample with a step record and the dead steps has an ok step. -/
lemma stepOk_of_chk (h : Admissible U K) (htt : ∀ j < K, Link U j (E.tt j)) {i : Region U K R}
    {En : ∀ k, Sample U K R k → Prop} (S : ChkSetup ch i ε thr ε' En) (hk : k < K) {e : StageSeed i k}
    (hc : Chk ch thr En (⟨i, e⟩ : Sample U K R k)) (hd : Dead E.tt (⟨i, e⟩ : Sample U K R k)) :
    StepOk E.tt (⟨i, e⟩ : Sample U K R k) := by
  obtain ⟨hr, hl⟩ := chk_record h htt S k hk.le e hc
  obtain ⟨hstep, hlv⟩ := chk_step h htt S hk hc hd hr hl
  exact fun hp => ⟨hlv, hstep.pos.mpr hp⟩

/-- The good event fails with probability at most `recConst K` times `β`, when at every step the energy checks fail
and the local sampling events fail on the earlier good seeds with total probability at most `β`. -/
theorem chk_fail (h : Admissible U K) (htt : ∀ j < K, Link U j (E.tt j)) {i : Region U K R}
    (Ens : ℕ → Finset (ℕ × ℝ)) (hT : ∀ k, ∀ pr ∈ Ens k, 0 < pr.2) (S : ChkSetup ch i ε thr ε' (EnergyOk Ens))
    {V : ℕ → ℝ} {d : ℕ → ℕ} (hd : ∀ j, 1 ≤ d j) (hV : ∀ j, 0 ≤ V j)
    (hv : ∀ j < K, ∀ u, |feature U j (E.tt j) u| ≤ V j * (1 + ‖u‖)^(d j)) (hB : ∀ j, 0 ≤ E.B j)
    (hpoly : ∀ k < K, PolyMoments (laws U K R k i)) {bN : ℕ → ℝ≥0∞}
    (hN : ∀ k < K, ∀ e ∈ ChkSet i ch thr (EnergyOk Ens) k ∩ PreSet i (EnergyOk Ens) E k,
      stdPi (Width i.val) {z | snocCol (e, z) ∈ {e : StageSeed i (k+1) | NoBad ch thr (⟨i, e⟩ : Sample U K R (k+1))}ᶜ} ≤
        bN k) {β : ℝ≥0∞}
    (hβ : ∀ k < K, ∑ pr ∈ Ens k, ENNReal.ofReal (momConst (fun j => E.B j * E.ρ i.val ^ E.c j) V
      (fun j => E.B j * E.ρ i.val ^ E.c j) d k pr.1 / pr.2) + bN k ≤ β) :
    seedLaw i K (ChkSet i ch thr (EnergyOk Ens) K)ᶜ ≤ recConst K * β := by
  set q : ℕ → ℝ≥0∞ := fun k => seedLaw i k (ChkSet i ch thr (EnergyOk Ens) k)ᶜ with hq
  set δ : ℕ → ℝ≥0∞ := fun k => seedLaw i k {e | ¬ Dead E.tt (⟨i, e⟩ : Sample U K R k)} with hδ
  have hEn := fun k (hk : k < K) => measurableSet_energyOk i h Ens hk.le
  have hstepOk (j : ℕ) (hj : j < K) : seedLaw i j {e | ¬ StepOk E.tt (⟨i, e⟩ : Sample U K R j)} ≤ q j + δ j := by
    refine (measure_mono fun e he => ?_).trans (measure_union_le _ _)
    by_cases hc : e ∈ ChkSet i ch thr (EnergyOk Ens) j
    · exact Or.inr fun hd' => he (stepOk_of_chk h htt S hj hc hd')
    · exact Or.inl hc
  have hE (k : ℕ) (hk : k < K) := energy_prob i h htt Ens hT S hd hV hv hB hk.le
  have hD (k : ℕ) (hk : k < K) : seedLaw i k (ChkSet i ch thr (EnergyOk Ens) k ∩
      {e | ¬ Dead E.tt (⟨i, e⟩ : Sample U K R k)}) ≤ δ k := measure_mono Set.inter_subset_right
  have hprob := chk_prob i h htt hEn hE hD hN
  have hq1 (k : ℕ) (hk : k ≤ K) : q k ≤ k * β + ∑ j ∈ range k, δ j := by
    refine (hprob k hk).trans ?_
    calc _ = ∑ j ∈ range k, (∑ pr ∈ Ens j, ENNReal.ofReal (momConst (fun j => E.B j * E.ρ i.val ^ E.c j) V
          (fun j => E.B j * E.ρ i.val ^ E.c j) d j pr.1 / pr.2) + bN j) + ∑ j ∈ range k, δ j := by
          rw [← sum_add_distrib]
          exact sum_congr rfl fun j _ => by ring
      _ ≤ k * β + ∑ j ∈ range k, δ j := by
          refine add_le_add ?_ le_rfl
          refine (sum_le_sum fun j hj => hβ j ((mem_range.mp hj).trans_le hk)).trans ?_
          rw [sum_const, card_range, nsmul_eq_mul]
  have hδ1 (k : ℕ) (hk : k < K) : δ k ≤ 2 * 2 ^ k * ∑ j ∈ range k, (q j + δ j) := by
    calc δ k ≤ 2 * (2 ^ k * ∑ j ∈ range k, seedLaw i j {e | ¬ StepOk E.tt (⟨i, e⟩ : Sample U K R j)}) :=
          dead_prob h htt i hk (hpoly k hk)
      _ ≤ 2 * (2 ^ k * ∑ j ∈ range k, (q j + δ j)) :=
          mul_le_mul' le_rfl (mul_le_mul' le_rfl (sum_le_sum fun j hj => hstepOk j ((mem_range.mp hj).trans hk)))
      _ = _ := by rw [mul_assoc]
  exact ((rec_bound K).choose_spec β q δ hq1 hδ1).1 K le_rfl
