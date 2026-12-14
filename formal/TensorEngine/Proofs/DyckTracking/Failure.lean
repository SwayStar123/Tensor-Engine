/- P483 §13 probability accounting: the failure probability of the good event of a sample from the failure
   probabilities of its energy checks and local sampling events. -/
import TensorEngine.Proofs.DyckTracking.Good

open MeasureTheory Finset Real
open scoped ENNReal Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k p : ℕ} {R : WithTop ℝ} {U : Usage C M}
  {E : FitData U p} {ch : Chains E K R} {thr ε' : ℕ → Fin 5 → ℕ → ℝ} {ε : ℝ}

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

/-- The probability bound of `local_floor_energy` for a test of growth `A`, degree `q`, fitted shift and scale bounds
`a`, `S`, feature growth `V` and empirical energy bound `Eg`, at floor `η √(mL / width)` and moment order `s`. -/
def floorBound (p s mL : ℕ) (η A a V S Eg : ℝ) (q : ℕ) : ℝ≥0∞ :=
  ENNReal.ofReal ((boundedCost p (2*s) / η^(4*s) + tailCost p * (rawMoment A a V S q (4*s+4) * Eg) / η^2) / mL^s)

/-- The row scales of a step are at most its fitted scale. -/
lemma rowScale_le {x : Sample U K R k} {t : ℕ} {S : ℝ} (hS : scaleHat x ≤ S)
    (j : Fin (width x.i (U.skeleton.outputClass k))) : 0 ≤ rowScale x t j ∧ rowScale x t j ≤ S := by
  have h0 := proj_nonneg x t j
  have hy : √(1 - proj x t j j) ≤ 1 := sqrt_le_one.mpr (by linarith)
  refine ⟨mul_nonneg (sqrt_nonneg _) (sqrt_nonneg _), (mul_le_of_le_one_right (sqrt_nonneg _) hy).trans hS⟩

/-- The local sampling events of the later chains reading the class of step `k` fail, given a good prefix with its
checks, with probability at most the sum of their floor bounds. -/
theorem noBad_prob (h : Admissible U K) (htt : ∀ j < K, Link U j (E.tt j)) {i : Region U K R}
    {En : ∀ k, Sample U K R k → Prop} (S : ChkSetup ch i ε thr ε' En) (hk : k < K)
    {e : StageSeed i k} (hc : Chk ch thr En (⟨i, e⟩ : Sample U K R k)) (hd : Dead E.tt (⟨i, e⟩ : Sample U K R k))
    {V : ℝ} {dk : ℕ} (hdk : 1 ≤ dk) (hV : 0 ≤ V) (hv : ∀ u, |feature U k (E.tt k) u| ≤ V * (1 + ‖u‖)^dk)
    (s : ℕ → Fin 5 → ℕ) {mL : ℕ} (hmL : 0 < mL) (η : ℕ → Fin 5 → ℝ) (hη : ∀ m a, 0 < η m a)
    (hthr : ∀ m a, k < m → testClass U E.cls m a = U.skeleton.outputClass k →
      thr m a k = η m a * √((mL : ℝ) / width i (U.skeleton.outputClass k))) (Eg : ℕ → Fin 5 → ℝ)
    (hE : ∀ m : Fin (K + 1), ∀ a, k < m.val → testClass U E.cls m a = U.skeleton.outputClass k →
      emp (⟨i, e⟩ : Sample U K R k) (U.skeleton.outputClass k)
        (energy U (U.skeleton.outputClass k) ((4 * s m a + 4) * dk * (ch.pkg m m.2).r a (k+1))) ≤ Eg m a)
    (hr : Record E.B E.c ε (E.ρ i.val) E.tt (⟨i, e⟩ : Sample U K R k))
    (hl : LevOk E.tt (⟨i, e⟩ : Sample U K R k)) :
    stdPi (Width i.val) {z | snocCol (e, z) ∈
        {e : StageSeed i (k+1) | NoBad ch thr (⟨i, e⟩ : Sample U K R (k+1))}ᶜ} ≤
      ∑ m : Fin (K + 1), ∑ a : Fin 5, if k < m.val ∧ testClass U E.cls m a = U.skeleton.outputClass k then
        floorBound p (s m a) mL (η m a) ((ch.pkg m m.2).Bg a * E.ρ i.val ^ (ch.pkg m m.2).cg a)
          (E.B k * E.ρ i.val ^ E.c k) V (E.B k * E.ρ i.val ^ E.c k) (Eg m a) ((ch.pkg m m.2).r a (k+1)) else 0 := by
  obtain ⟨hstep, hlev⟩ := chk_step h htt S hk hc hd hr hl
  set T : Fin (K + 1) → Fin 5 → Set (Row (Width i.val)) := fun m a =>
    if k < m.val ∧ testClass U E.cls m a = U.skeleton.outputClass k then
      {z | thr m a k ≤ ⨆ y : {y : Param p // inside y}, |emp (push (⟨i, e⟩ : Sample U K R k) z)
          (U.skeleton.outputClass k) (fun u => (ch.pkg m m.2).G a i.val (k+1) u (base p) y) -
        predict (⟨i, e⟩ : Sample U K R k) (E.tt k) (fun u => (ch.pkg m m.2).G a i.val (k+1) u (base p)
          y)|} else ∅ with hT
  have hsub : {z | snocCol (e, z) ∈ {e : StageSeed i (k+1) | NoBad ch thr (⟨i, e⟩ : Sample U K R (k+1))}ᶜ} ⊆
      ⋃ m, ⋃ a, T m a := by
    intro z hz
    simp only [Set.mem_ofPred_eq, Set.mem_compl_iff, NoBad, not_forall, not_not] at hz
    obtain ⟨m, hm, a, hkm, hcl, hge⟩ := hz
    simp only [Set.mem_iUnion]
    refine ⟨⟨m, hm⟩, a, ?_⟩
    have hcond : k < m ∧ testClass U E.cls m a = U.skeleton.outputClass k := ⟨hkm, hcl⟩
    have e1 : (⟨i, snocCol (e, z)⟩ : Sample U K R (k+1)).prev = ⟨i, e⟩ := by
      simp only [Sample.prev, initCol_snocCol]
    rw [e1] at hge
    simp only [hT, hcond, and_self, ite_true, Set.mem_ofPred_eq]
    exact hge
  refine (measure_mono hsub).trans ((measure_iUnion_fintype_le _ _).trans (sum_le_sum fun m _ => ?_))
  refine (measure_iUnion_fintype_le _ _).trans (sum_le_sum fun a _ => ?_)
  by_cases hcond : k < m.val ∧ testClass U E.cls m a = U.skeleton.outputClass k
  · simp only [hT, hcond, and_self, ite_true]
    have hF := (ch.pkg m m.2).fam a i.val (k+1) hcond.1
    have hR : ∀ a' y, inside y → Reads U (U.skeleton.outputClass k) fun u => (ch.pkg m m.2).G a i.val (k+1) u a' y :=
      fun a' y hy => hcond.2 ▸ (ch.pkg m m.2).reads a i.val (k+1) hcond.1 a' y hy
    have H := local_floor_energy (htt k hk) h hk (x := (⟨i, e⟩ : Sample U K R k)) hF hR hlev hmL (hη m a) hdk hV hv
      hstep.slope_ctl (rowScale_le hstep.scale_ctl) (hE m a hcond.1 hcond.2)
    rw [hthr m a hcond.1 hcond.2]
    exact H
  · simp [hT, hcond]

end TensorEngine.DyckTracking
