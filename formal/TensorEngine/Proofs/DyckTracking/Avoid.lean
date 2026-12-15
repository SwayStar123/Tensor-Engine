/- P484 §11.4: exact null relations along an empirical prefix, as explicit seed-law bounds. A live step needs leverage
at most one half and a positive fitted scale; a dead step (zero pivot) needs the empirical scalars within the inactive
radius, and then fits exactly zero. -/
import TensorEngine.Proofs.DyckTracking.Skip
import TensorEngine.Proofs.DyckTracking.Support

open MeasureTheory ProbabilityTheory Finset Filter Real
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ} {R : WithTop ℝ} {U : Usage C M L}
local notation "outC" => U.skeleton.outputClass k
local notation "inC" => U.skeleton.inputClass k

/-- The seeds on which the class `a` of the empirical prefix has a row where `F` does not vanish. -/
def AvoidBad (i : Region U K R) (a : C) (F : Row k → ℝ) : Set (StageSeed i k) :=
  {e | ∃ j : Fin (Width i.val), j.val < width i a ∧ F (rows (⟨i, e⟩ : Sample U K R k) j) ≠ 0}

/-- A live step has leverage at most one half and a positive fitted scale; a dead step has no condition. -/
def StepOk (tt : ℕ → ℕ) (x : Sample U K R k) : Prop :=
  0 < pivot U x.i.val k → (∀ j, proj x (tt k) j j ≤ 1/2) ∧ 0 < scaleHat x

/-- The failure of a step's record: leverage or fitted scale at a live step, or scalars further than `ε` from the
population ones. -/
def StepFail (tt : ℕ → ℕ) (ε : ℝ) (i : Region U K R) (k : ℕ) : ℝ≥0∞ :=
  seedLaw i k {e | ¬ StepOk tt (⟨i, e⟩ : Sample U K R k)} + seedLaw i k {e | ¬ ThetaRecord ε (⟨i, e⟩ : Sample U K R k)}

/-- Every step has bounded population invariants at its prefix. -/
def BoundedSteps (U : Usage C M L) (K : ℕ) (R : WithTop ℝ) : Prop :=
  ∀ k < K, ∃ ρ, BoundedStep U (fun i : Region U K R => i.val) ρ k

/-- At a dead step, an input-class null function: it vanishes on the executed rows only if the gate does at every
scalar vector within `ε` of the population one. -/
def DeadNull (U : Usage C M L) (K : ℕ) (R : WithTop ℝ) (ε : ℝ) (i : Region U K R) : Prop :=
  ∀ k < K, pivot U i.val k = 0 → ∃ Z : Row k → ℝ, Measurable Z ∧ Reads U (U.skeleton.inputClass k) Z ∧
    Z =ᵐ[laws U K R k i] 0 ∧ ∀ e : StageSeed i k, ThetaRecord ε (⟨i, e⟩ : Sample U K R k) →
      (∀ j : Fin (Width i.val), j.val < width i (U.skeleton.inputClass k) → Z (rows (⟨i, e⟩ : Sample U K R k) j) = 0) →
      ∀ j : Fin (Width i.val), j.val < width i (U.skeleton.inputClass k) →
        gate U k (rows (⟨i, e⟩ : Sample U K R k) j) (thetaHat (⟨i, e⟩ : Sample U K R k)) = 0

lemma measurableSet_avoidBad (h : Admissible U K) (hk : k ≤ K) (i : Region U K R) (a : C) {F : Row k → ℝ}
    (hm : Measurable F) : MeasurableSet (AvoidBad i a F) := by
  unfold AvoidBad
  rw [Set.setOf_exists]
  refine MeasurableSet.iUnion fun j => ?_
  by_cases hj : j.val < width i a
  · simp only [hj, true_and]
    exact ((hm.comp ((measurable_pi_apply j).comp (rows_meas h hk i))) (MeasurableSet.singleton 0).compl)
  · simp [hj]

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
    2 ^ n * a ≤ 2 ^ (n+1) * (a + b) ∧ (∀ c ≤ b, c + 2 ^ n * a ≤ 2 ^ (n+1) * (a + b)) ∧
      ∀ c ≤ b, 2 ^ n * a + 2 ^ n * a + c ≤ 2 ^ (n+1) * (a + b) := by
  have h1 : 2 ^ n * a ≤ 2 ^ (n+1) * a := mul_le_mul_left (pow_le_pow_right₀ (by norm_num) (Nat.le_succ n)) a
  have h2 : b ≤ 2 ^ (n+1) * b := le_mul_of_one_le_left bot_le (one_le_pow₀ (by norm_num))
  refine ⟨h1.trans (by gcongr; exact le_self_add), fun c hc => ?_, fun c hc => ?_⟩
  · calc c + 2 ^ n * a ≤ 2 ^ (n+1) * b + 2 ^ (n+1) * a := add_le_add (hc.trans h2) h1
      _ = 2 ^ (n+1) * (a + b) := by rw [← mul_add, add_comm b a]
  · calc 2 ^ n * a + 2 ^ n * a + c ≤ 2 ^ (n+1) * a + 2 ^ (n+1) * b := by
          rw [← two_mul, ← mul_assoc, ← pow_succ']
          exact add_le_add le_rfl (hc.trans h2)
      _ = 2 ^ (n+1) * (a + b) := (mul_add _ _ _).symm

/-- The null relations of the next prefix hold off the failing steps: the bad seeds of `F` are bounded by the failing
steps and, at a dead step, twice the earlier bad seeds. -/
theorem avoid_prob {tt : ℕ → ℕ} {ε : ℝ} (h : Admissible U K) (htt : ∀ j < K, Link U j (tt j))
    (hb : BoundedSteps U K R) (i : Region U K R) (hd : DeadNull U K R ε i) :
    ∀ k ≤ K, ∀ (a : C) (F : Row k → ℝ), Measurable F → Reads U a F → F =ᵐ[laws U K R k i] 0 →
      seedLaw i k (AvoidBad i a F) ≤ 2 ^ k * ∑ j ∈ range k, StepFail tt ε i j := by
  intro k
  induction k with
  | zero =>
    intro _ a F hm _ hz
    rw [avoidBad_zero i a hz hm]
    simp
  | succ k ih =>
    intro hk a F hm hr hz
    have hkK : k < K := hk
    obtain ⟨ρ, hρ⟩ := hb k hkK
    have hn := null_fiber h hkK hρ i hz
    rw [sum_range_succ]
    generalize hP : ∑ j ∈ range k, StepFail tt ε i j = P at ih ⊢
    obtain ⟨h1, h2, h3⟩ := arith k P (StepFail tt ε i k)
    by_cases hne : a = U.skeleton.outputClass k
    · subst hne
      rcases h.pivot_nonneg hkK i.val |>.eq_or_lt with hz0 | hlive
      · obtain ⟨Z, hZm, hZr, hZz, hZd⟩ := hd k hkK hz0.symm
        have hdz : drop F =ᵐ[laws U K R k i] 0 := by
          filter_upwards [hn] with u hu
          obtain ⟨z, he⟩ := hu.exists
          rw [dead_extend hρ i hz0.symm] at he
          exact he
        have hsub : AvoidBad i (U.skeleton.outputClass k) F ⊆
            initCol ⁻¹' (AvoidBad i (U.skeleton.outputClass k) (drop F) ∪ AvoidBad i (U.skeleton.inputClass k) Z ∪
              {e | ¬ ThetaRecord ε (⟨i, e⟩ : Sample U K R k)}) := by
          rintro e ⟨j, hj, hne'⟩
          by_contra hcon
          have hc1 : initCol e ∉ AvoidBad i (U.skeleton.outputClass k) (drop F) := fun hh => hcon (Or.inl (Or.inl hh))
          have hc2 : initCol e ∉ AvoidBad i (U.skeleton.inputClass k) Z := fun hh => hcon (Or.inl (Or.inr hh))
          have hc3 : ThetaRecord ε (⟨i, initCol e⟩ : Sample U K R k) := not_not.mp fun hh => hcon (Or.inr hh)
          have hg := hZd (initCol e) hc3 fun l hl => by_contra fun hx => hc2 ⟨l, hl, hx⟩
          refine hne' ?_
          rw [dead_row (htt k hkK) h hkK ⟨i, e⟩ hg j hj]
          exact by_contra fun hx => hc1 ⟨j, hj, hx⟩
        have hA := ih hkK.le _ (drop F) (drop_meas hm) hr.drop hdz
        have hB := ih hkK.le _ Z hZm hZr hZz
        calc seedLaw i (k+1) (AvoidBad i (U.skeleton.outputClass k) F)
            ≤ seedLaw i (k+1) (initCol ⁻¹' _) := measure_mono hsub
          _ ≤ seedLaw i k _ := seedLaw_initCol_le i _
          _ ≤ (seedLaw i k _ + seedLaw i k _) + seedLaw i k _ := (measure_union_le _ _).trans
            (add_le_add_left (measure_union_le _ _) _)
          _ ≤ (2 ^ k * P + 2 ^ k * P) + seedLaw i k {e | ¬ ThetaRecord ε (⟨i, e⟩ : Sample U K R k)} :=
            add_le_add (add_le_add hA hB) le_rfl
          _ ≤ _ := h3 _ le_add_self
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
            exact (add_le_add le_rfl hIH).trans (h2 _ le_self_add)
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

/-- At a dead step the fitted scale and slope are exactly zero, off the bad seeds of the earlier steps and the
failures of the scalar record at the step itself. -/
theorem dead_zero {tt : ℕ → ℕ} {ε : ℝ} (h : Admissible U K) (htt : ∀ j < K, Link U j (tt j)) (hb : BoundedSteps U K R)
    (i : Region U K R) (hd : DeadNull U K R ε i) (hk : k < K) (hz : pivot U i.val k = 0) (t : ℕ) :
    seedLaw i k {e | ¬ (scaleHat (⟨i, e⟩ : Sample U K R k) = 0 ∧ slopeHat (⟨i, e⟩ : Sample U K R k) t = 0)} ≤
      2 ^ k * ∑ j ∈ range k, StepFail tt ε i j + seedLaw i k {e | ¬ ThetaRecord ε (⟨i, e⟩ : Sample U K R k)} := by
  obtain ⟨Z, hZm, hZr, hZz, hZd⟩ := hd k hk hz
  refine le_trans (measure_mono fun e he => ?_) ((measure_union_le _ _).trans
    (add_le_add (avoid_prob h htt hb i hd k hk.le _ Z hZm hZr hZz) le_rfl))
  by_cases hr : ThetaRecord ε (⟨i, e⟩ : Sample U K R k)
  · refine Or.inl ?_
    by_contra hc
    exact he (dead_hats (t := t) (⟨i, e⟩ : Sample U K R k) (hZd e hr fun j hj => by_contra fun hx => hc ⟨j, hj, hx⟩))
  · exact Or.inr hr

section ZeroScalars

variable {U : Usage C M 0}

lemma thetaRecord_zero (ε : ℝ) (x : Sample U K R k) : ThetaRecord ε x := fun ℓ => ℓ.elim0

/-- Without scalars the failure of a step is that of its record. -/
lemma stepFail_zero (tt : ℕ → ℕ) (ε : ℝ) (i : Region U K R) (k : ℕ) :
    StepFail tt ε i k = seedLaw i k {e | ¬ StepOk tt (⟨i, e⟩ : Sample U K R k)} := by
  simp [StepFail, thetaRecord_zero]

lemma BoundedSteps.zero (h : Admissible U K) : BoundedSteps U K R := fun k hk =>
  ⟨_, (region_population h (Nat.succ_le_of_lt hk)).steps k (Nat.lt_succ_self k)⟩

/-- Without scalars the gate itself is the input-class null function of a dead step. -/
lemma DeadNull.zero (h : Admissible U K) (ε : ℝ) (i : Region U K R) : DeadNull U K R ε i := fun k hk hz =>
  ⟨gate₀ U k, h.gate_meas hk 0, gate_reads U k 0, by simpa only [thetaStar_zero] using gate_ae_zero h hk i hz,
    fun e _ hg j hj => by simpa only [thetaHat_zero] using hg j hj⟩

end ZeroScalars

end TensorEngine.DyckTracking
