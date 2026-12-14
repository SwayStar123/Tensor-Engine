/- P484 §11.4: exact null relations along an empirical prefix, as explicit seed-law bounds. A live step needs leverage at
   most one half and a positive fitted scale; a dead step (zero pivot) needs nothing and fits exactly zero. -/
import TensorEngine.Proofs.DyckTracking.Support
import TensorEngine.Proofs.DyckTracking.Record

open MeasureTheory ProbabilityTheory Finset Filter Real
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k : ℕ} {R : ℝ} {U : Usage C M}
local notation "outC" => U.skeleton.outputClass k
local notation "inC" => U.skeleton.inputClass k

/-- The seeds on which the class `a` of the empirical prefix has a row where `F` does not vanish. -/
def AvoidBad (i : Region U K R) (a : C) (F : Row k → ℝ) : Set (StageSeed i k) :=
  {e | ∃ j : Fin (Width i.val), j.val < width i a ∧ F (rows (⟨i, e⟩ : Sample U K R k) j) ≠ 0}

/-- A live step has leverage at most one half and a positive fitted scale; a dead step has no condition. -/
def StepOk (tt : ℕ → ℕ) (x : Sample U K R k) : Prop :=
  0 < pivot U x.i.val k → (∀ j, proj x (tt k) j j ≤ 1/2) ∧ 0 < scaleHat x

lemma measurableSet_avoidBad (h : Admissible U K) (hk : k ≤ K) (i : Region U K R) (a : C) {F : Row k → ℝ}
    (hm : Measurable F) : MeasurableSet (AvoidBad i a F) := by
  unfold AvoidBad
  rw [Set.setOf_exists]
  refine MeasurableSet.iUnion fun j => ?_
  by_cases hj : j.val < width i a
  · simp only [hj, true_and]
    exact ((hm.comp ((measurable_pi_apply j).comp (rows_meas h hk i))) (MeasurableSet.singleton 0).compl)
  · simp [hj]

lemma Admissible.pivot_nonneg (h : Admissible U K) (hk : k < K) (n : PosProfile C) : 0 ≤ pivot U n k := by
  rw [h.pivot_eq n hk]
  exact integral_nonneg fun _ => sq_nonneg _

lemma avoidBad_zero (i : Region U K R) (a : C) {F : Row 0 → ℝ} (hz : F =ᵐ[laws U K R 0 i] 0)
    (hm : Measurable F) : AvoidBad i a F = ∅ := by
  have h : F Fin.elim0 = 0 := (ae_dirac_iff (measurableSet_eq_fun hm measurable_const)).mp hz
  ext e
  simp only [AvoidBad, Set.mem_setOf_eq, Set.mem_empty_iff_false, iff_false, not_exists, not_and]
  intro j _
  rw [Subsingleton.elim (rows (⟨i, e⟩ : Sample U K R 0) j) Fin.elim0]
  exact not_not.mpr h

omit [Nonempty C] in
private lemma arith (n : ℕ) (a b : ℝ≥0∞) :
    2 ^ n * a ≤ 2 ^ (n+1) * (a + b) ∧ b + 2 ^ n * a ≤ 2 ^ (n+1) * (a + b) ∧
      2 ^ n * a + 2 ^ n * a ≤ 2 ^ (n+1) * (a + b) := by
  have h1 : 2 ^ n * a ≤ 2 ^ (n+1) * a := mul_le_mul_left (pow_le_pow_right₀ (by norm_num) (Nat.le_succ n)) a
  have h2 : b ≤ 2 ^ (n+1) * b := le_mul_of_one_le_left bot_le (one_le_pow₀ (by norm_num))
  refine ⟨h1.trans (by gcongr; exact le_self_add), ?_, ?_⟩
  · rw [mul_add]
    exact add_comm b _ ▸ add_le_add h1 h2
  · calc 2 ^ n * a + 2 ^ n * a = 2 ^ (n+1) * a := by rw [← two_mul, ← mul_assoc, ← pow_succ']
      _ ≤ 2 ^ (n+1) * (a + b) := by gcongr; exact le_self_add

/-- The null relations of the next prefix hold off the bad steps: the bad seeds of `F` are bounded by the bad steps
and, at a dead step, twice the earlier bad seeds. -/
theorem avoid_prob {tt : ℕ → ℕ} (h : Admissible U K) (htt : ∀ j < K, Link U j (tt j)) (i : Region U K R) :
    ∀ k ≤ K, ∀ (a : C) (F : Row k → ℝ), Measurable F → Reads U a F → F =ᵐ[laws U K R k i] 0 →
      seedLaw i k (AvoidBad i a F) ≤
        2 ^ k * ∑ j ∈ range k, seedLaw i j {e | ¬ StepOk tt (⟨i, e⟩ : Sample U K R j)} := by
  intro k
  induction k with
  | zero =>
    intro _ a F hm _ hz
    rw [avoidBad_zero i a hz hm]
    simp
  | succ k ih =>
    intro hk a F hm hr hz
    have hkK : k < K := hk
    have hn := null_fiber h hkK i hz
    rw [sum_range_succ]
    generalize hP : ∑ j ∈ range k, seedLaw i j {e | ¬ StepOk tt (⟨i, e⟩ : Sample U K R j)} = P at ih ⊢
    obtain ⟨h1, h2, h3⟩ := arith k P (seedLaw i k {e | ¬ StepOk tt (⟨i, e⟩ : Sample U K R k)})
    by_cases hne : a = U.skeleton.outputClass k
    · subst hne
      rcases h.pivot_nonneg hkK i.val |>.eq_or_lt with hz0 | hlive
      · have hdz : drop F =ᵐ[laws U K R k i] 0 := by
          filter_upwards [hn] with u hu
          obtain ⟨z, he⟩ := hu.exists
          rw [dead_extend h hkK i hz0.symm] at he
          exact he
        have hgz := gate_ae_zero h hkK i hz0.symm
        have hsub : AvoidBad i (U.skeleton.outputClass k) F ⊆
            initCol ⁻¹' (AvoidBad i (U.skeleton.outputClass k) (drop F) ∪ AvoidBad i (U.skeleton.inputClass k) (gate U k)) := by
          rintro e ⟨j, hj, hne'⟩
          by_contra hcon
          have hc1 : initCol e ∉ AvoidBad i (U.skeleton.outputClass k) (drop F) := fun hh => hcon (Or.inl hh)
          have hc2 : initCol e ∉ AvoidBad i (U.skeleton.inputClass k) (gate U k) := fun hh => hcon (Or.inr hh)
          have hg : ∀ l : Fin (Width i.val), l.val < width i (U.skeleton.inputClass k) →
              gate U k (rows (⟨i, e⟩ : Sample U K R (k+1)).prev l) = 0 :=
            fun l hl => by_contra fun hx => hc2 ⟨l, hl, hx⟩
          refine hne' ?_
          rw [dead_row (htt k hkK) h hkK ⟨i, e⟩ hg j hj]
          exact by_contra fun hx => hc1 ⟨j, hj, hx⟩
        have hA := ih hkK.le _ (drop F) (drop_meas hm) hr.drop hdz
        have hB := ih hkK.le _ (gate U k) (h.regular.1 k hkK) (gate_reads U k) hgz
        calc seedLaw i (k+1) (AvoidBad i (U.skeleton.outputClass k) F)
            ≤ seedLaw i (k+1) (initCol ⁻¹' _) := measure_mono hsub
          _ ≤ seedLaw i k _ := seedLaw_initCol_le i _
          _ ≤ _ := measure_union_le _ _
          _ ≤ 2 ^ k * P + 2 ^ k * P := add_le_add hA hB
          _ ≤ _ := h3
      · have hD := measurableSet_avoidBad h hk i (U.skeleton.outputClass k) hm
        have hn' : nullProbe F =ᵐ[laws U K R k i] 0 := by
          filter_upwards [hn] with u hu
          have hs : 0 < scale i k := sqrt_pos.mpr hlive
          have h' := volume_null (u := u) (a := meanAt U i.val k u) hm hs hu
          unfold nullProbe
          rw [gaussianReal_absolutelyContinuous 0 one_ne_zero h']
          rfl
        have hIH := ih hkK.le _ (nullProbe F) (nullProbe_meas hm) (nullProbe_reads hr) hn'
        have hb := seedLaw_cond i hD ({e | StepOk tt (⟨i, e⟩ : Sample U K R k)} ∩
            (AvoidBad i (U.skeleton.outputClass k) (nullProbe F))ᶜ) (b := 0) fun e ⟨hok, hav⟩ => by
          obtain ⟨hh, hs⟩ := hok hlive
          have hae : ∀ᵐ z ∂stdPi (Width i.val), ∀ j : Fin (Width i.val), j.val < width i (U.skeleton.outputClass k) →
              F (rows (push (⟨i, e⟩ : Sample U K R k) z) j) = 0 := by
            rw [ae_all_iff]
            intro j
            by_cases hj : j.val < width i (U.skeleton.outputClass k)
            · have hu : nullProbe F (focus (⟨i, e⟩ : Sample U K R k) ⟨j, hj⟩) = 0 :=
                ((nullProbe_reads hr).mask _).trans (by_contra fun hx => hav ⟨j, hj, hx⟩)
              exact (conditional_null (htt k hkK) h hkK hh hs hr ⟨j, hj⟩ hu).mono fun z hz _ => hz
            · exact ae_of_all _ fun _ hj' => (hj hj').elim
          refine (measure_mono_null (t := {z | ¬ ∀ j : Fin (Width i.val), j.val < width i (U.skeleton.outputClass k) →
            F (rows (push (⟨i, e⟩ : Sample U K R k) z) j) = 0}) ?_ (ae_iff.mp hae)).le
          rintro z ⟨j, hj, hne'⟩ hall
          exact hne' (hall j hj)
        calc seedLaw i (k+1) (AvoidBad i (U.skeleton.outputClass k) F) ≤ _ := hb
          _ ≤ (seedLaw i k {e | ¬ StepOk tt (⟨i, e⟩ : Sample U K R k)} +
              seedLaw i k (AvoidBad i (U.skeleton.outputClass k) (nullProbe F))) + 0 := by
            gcongr
            rw [Set.compl_inter, compl_compl]
            exact measure_union_le _ _
          _ ≤ _ := by
            rw [add_zero]
            exact (add_le_add le_rfl hIH).trans h2
    · have hdz : drop F =ᵐ[laws U K R k i] 0 := by
        filter_upwards [hn] with u hu
        obtain ⟨z, he⟩ := hu.exists
        exact (reads_append_eq hne hr u _).symm.trans he
      have hsub : AvoidBad i a F ⊆ initCol ⁻¹' AvoidBad i a (drop F) := by
        rintro e ⟨j, hj, hne'⟩
        refine ⟨j, hj, ?_⟩
        have hrow : rows (⟨i, e⟩ : Sample U K R (k+1)) j = append (rows (⟨i, initCol e⟩ : Sample U K R k) j)
            (GenX.colOf (rows (⟨i, e⟩ : Sample U K R (k+1))) k j) :=
          resGen_succ_row (mat := U.skeleton.mat) (tr := U.skeleton.tr)
            (X := U.skeleton.paddedWith .input i.val (fun _ => none)) e j
        rw [← reads_append_eq hne hr _ (GenX.colOf (rows (⟨i, e⟩ : Sample U K R (k+1))) k j), ← hrow]
        exact hne'
      calc seedLaw i (k+1) (AvoidBad i a F) ≤ seedLaw i (k+1) (initCol ⁻¹' _) := measure_mono hsub
        _ ≤ seedLaw i k _ := seedLaw_initCol_le i _
        _ ≤ 2 ^ k * P := ih hkK.le a (drop F) (drop_meas hm) hr.drop hdz
        _ ≤ _ := h1

/-- At a dead step the fitted scale and slope are exactly zero, off the bad seeds of the earlier steps. -/
theorem dead_zero {tt : ℕ → ℕ} (h : Admissible U K) (htt : ∀ j < K, Link U j (tt j)) (i : Region U K R)
    (hk : k < K) (hz : pivot U i.val k = 0) (t : ℕ) :
    seedLaw i k {e | ¬ (scaleHat (⟨i, e⟩ : Sample U K R k) = 0 ∧ slopeHat (⟨i, e⟩ : Sample U K R k) t = 0)} ≤
      2 ^ k * ∑ j ∈ range k, seedLaw i j {e | ¬ StepOk tt (⟨i, e⟩ : Sample U K R j)} := by
  refine le_trans (measure_mono fun e he => ?_)
    (avoid_prob h htt i k hk.le (U.skeleton.inputClass k) (gate U k) (h.regular.1 k hk) (gate_reads U k)
      (gate_ae_zero h hk i hz))
  by_contra hc
  exact he (dead_hats (t := t) (⟨i, e⟩ : Sample U K R k) fun j hj => by_contra fun hx => hc ⟨j, hj, hx⟩)

/-- The record of a live step gives the leverage and scale conditions of `StepOk` once the Gram floor holds. -/
lemma StepRecord.stepOk {B ε ρ : ℝ} {c dm : ℕ} {tt : ℕ → ℕ} {y : Sample U K R k}
    (h : StepRecord B c dm ε ρ (tt k) y)
    (hlive : 0 < pivot U y.i.val k → ∃ l, 0 < l ∧ l ≤ pop y.i (fun u => feature U k (tt k) u ^ 2) ∧
      B * ρ ^ c * ε ≤ l / 2 ∧ 4 * (B * ρ ^ c) ≤ (l / 2) ^ 2 * width y.i (U.skeleton.outputClass k)) :
    StepOk tt y := fun hp => by
  obtain ⟨l, hl, hpop, hε, hw⟩ := hlive hp
  exact ⟨h.half hl hpop hε hw, h.pos.mpr hp⟩

end TensorEngine.DyckTracking
