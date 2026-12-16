/- P484 (66): the expectation of a test over the new column is its prediction, bounded by the earlier energy. -/
import TensorEngine.Proofs.DyckTracking.CubeSup
import TensorEngine.Proofs.DyckTracking.Skip
import TensorEngine.Proofs.DyckTracking.Smoothing
import TensorEngine.Proofs.DyckTracking.Telescope

open MeasureTheory ProbabilityTheory Matrix Finset Real
open scoped ENNReal Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

local notation "γ" => gaussianReal 0 1

variable {n : ℕ} {P : Matrix (Fin n) (Fin n) ℝ} {f : Fin n → ℝ → ℝ}

lemma integrable_coord (hs : Pᵀ = P) (hP : P * P = P) (hd : ∀ i, P i i ≤ 1 / 2) (hf : ∀ i, Measurable (f i))
    (hi : ∀ i, Integrable (f i) γ) (i : Fin n) : Integrable (fun e => f i ((projStd P *ᵥ e) i)) (stdPi n) := by
  have h := (innovation_law hs hP hd).2 i
  have h2 : Integrable (f i) (((stdPi n).map (innovation P)).map (fun T => T i)) := h ▸ hi i
  rw [integrable_map_measure (hf i).aestronglyMeasurable (measurable_coord i).aemeasurable,
    integrable_map_measure ((hf i).comp (measurable_coord i)).aestronglyMeasurable
      (measurable_innovation P).aemeasurable] at h2
  exact h2

lemma integrable_deviation (hs : Pᵀ = P) (hP : P * P = P) (hd : ∀ i, P i i ≤ 1 / 2) (hf : ∀ i, Measurable (f i))
    (hi : ∀ i, Integrable (f i) γ) : Integrable (deviation P f) (stdPi n) := by
  unfold deviation
  refine Integrable.const_mul ?_ _
  exact integrable_finsetSum (μ := stdPi n) (f := fun i e => f i ((projStd P *ᵥ e) i) - ∫ x, f i x ∂γ) univ
    fun i _ => (integrable_coord hs hP hd hf hi i).sub (integrable_const _)

/-- The standardised innovations have Gaussian marginals, so the deviation has mean zero. -/
lemma integral_deviation (hs : Pᵀ = P) (hP : P * P = P) (hd : ∀ i, P i i ≤ 1 / 2) (hf : ∀ i, Measurable (f i))
    (hi : ∀ i, Integrable (f i) γ) : ∫ e, deviation P f e ∂stdPi n = 0 := by
  have hm (i) : ∫ e, f i ((projStd P *ᵥ e) i) ∂stdPi n = ∫ x, f i x ∂γ := by
    have h := (innovation_law hs hP hd).2 i
    rw [← h, integral_map (measurable_coord i).aemeasurable (hf i).aestronglyMeasurable,
      integral_map (measurable_innovation P).aemeasurable (f := fun T : EuclideanSpace ℝ (Fin n) => f i (T.ofLp i))
        ((hf i).comp (measurable_coord i)).aestronglyMeasurable]
    rfl
  have hint := integrable_coord hs hP hd hf hi
  unfold deviation
  have hs' : ∫ e, ∑ i, (f i ((projStd P *ᵥ e) i) - ∫ x, f i x ∂γ) ∂stdPi n = 0 := by
    rw [integral_finsetSum (f := fun i e => f i ((projStd P *ᵥ e) i) - ∫ x, f i x ∂γ) _
      fun i _ => (hint i).sub (integrable_const _)]
    simp [integral_sub (hint _) (integrable_const _), hm]
  rw [integral_const_mul, hs', mul_zero]

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k t : ℕ} {R : WithTop ℝ} {U : Usage C M L}
  {x : Sample U K R k} {g : Row (k+1) → ℝ}
local notation "outC" => U.skeleton.outputClass k

lemma measurable_deviation (P : Matrix (Fin n) (Fin n) ℝ) (hf : ∀ i, Measurable (f i)) :
    Measurable (deviation P f) :=
  measurable_const.mul ((fluct_measurable hf).comp (measurable_innovation P))

/-- A test of the next prefix is integrable over the new column, with expectation its prediction. -/
lemma integral_emp_push (ht : Link U k t) (ha : Admissible U K) (hk : k < K) (h : ∀ j, proj x t j j ≤ 1/2)
    (hr : Reads U outC g) (hm : Measurable g) (hi : ∀ j, Integrable (conditional x t g j) γ) :
    Integrable (fun z => emp (push x z) outC g) (stdPi (Width x.i.val)) ∧
      ∫ z, emp (push x z) outC g ∂stdPi (Width x.i.val) = predict x t g := by
  have hN := le_outerWidth x.i.val.val outC
  have hs : (proj x t)ᵀ = proj x t := project_symm _
  have hP : proj x t * proj x t = proj x t := project_idem _
  have hmeas : ∀ j, Measurable (conditional x t g j) := fun j => conditional_meas hm x t j
  have hdm : Measurable (deviation (proj x t) (conditional x t g)) :=
    measurable_deviation (proj x t) hmeas
  have hT : Measurable fun z : Row (Width x.i.val) => trim hN z :=
    measurable_pi_iff.mpr fun _ => measurable_pi_apply _
  have e (z : Row (Width x.i.val)) : emp (push x z) outC g =
      predict x t g + deviation (proj x t) (conditional x t g) (trim hN z) := by
    rw [← centered_fiber ht ha hk h hr z]
    ring
  have hI : Integrable (fun z : Row (Width x.i.val) => deviation (proj x t) (conditional x t g) (trim hN z))
      (stdPi (Width x.i.val)) := by
    have := integrable_deviation hs hP h hmeas hi
    rw [← stdPi_map_castLE _ _ hN] at this
    exact (integrable_map_measure hdm.aestronglyMeasurable hT.aemeasurable).mp this
  simp_rw [e]
  refine ⟨(integrable_const _).add hI, ?_⟩
  rw [integral_add (integrable_const _) hI]
  have h0 : ∫ z, deviation (proj x t) (conditional x t g) (trim hN z) ∂stdPi (Width x.i.val) = 0 := by
    have := integral_map hT.aemeasurable hdm.aestronglyMeasurable (μ := stdPi (Width x.i.val))
    erw [stdPi_map_castLE] at this
    rw [← this]
    exact integral_deviation hs hP h hmeas hi
  rw [h0]
  simp

variable {p : ℕ} {A : ℝ}

/-- The expectation of a test of the next prefix is at most a raw constant times the earlier energy, off a bad fit. -/
lemma integral_emp_push_le (ht : Link U k t) (ha : Admissible U K) (hk : k < K) (h : ∀ j, proj x t j j ≤ 1/2)
    (hA : 0 ≤ A) (hg : Test U outC A p g) {d : ℕ} {V a S D : ℝ} (hd : 1 ≤ d) (hV : 0 ≤ V)
    (hv : ∀ u, |feature U k t (thetaHat x) u| ≤ V * (1 + ‖u‖)^d) (hsl : |slopeHat x t| ≤ a)
    (hs : ∀ j, 0 ≤ rowScale x t j ∧ rowScale x t j ≤ S) (hD : emp x outC (energy U outC (1*d*p)) ≤ D) :
    Integrable (fun z => emp (push x z) outC g) (stdPi (Width x.i.val)) ∧
      ∫ z, emp (push x z) outC g ∂stdPi (Width x.i.val) ≤ rawMoment A a V S p 1 * D := by
  have hi (j) : Integrable (conditional x t g j) γ :=
    memLp_one_iff_integrable.mp (by simpa using conditional_lp hg x t j 1)
  refine ⟨(integral_emp_push ht ha hk h hg.reads hg.meas hi).1, ?_⟩
  rw [(integral_emp_push ht ha hk h hg.reads hg.meas hi).2]
  have hn := width_pos x.i outC
  have hc := conditional_moment_raw (t := t) (x := x) hA hg hd hV hv hsl hs 1 hD
  have hsum : ∑ j, ∫ y, conditional x t g j y ∂γ ≤ width x.i outC * (rawMoment A a V S p 1 * D) :=
    (sum_le_sum fun j _ => integral_mono (hi j) (hi j).abs fun y => le_abs_self _).trans
      (by simpa only [pow_one] using hc)
  unfold predict
  rw [← div_eq_inv_mul, div_le_iff₀ hn]
  linarith

lemma measurable_energy (U : Usage C M L) (c : C) (h : ℕ) {r : ℕ} : Measurable (energy (k := r) U c h) :=
  (measurable_const.add (measurable_mask (P := U.skeleton) c).norm).pow_const _

/-- A column of another class does not enlarge the energy of class `c`. -/
lemma drop_energy_le {c : C} (hc : outC ≠ c) (h : ℕ) (u : Row k) :
    drop (energy (k := k+1) U c h) u ≤ energy (k := k) U c h u := by
  have hn : ‖U.skeleton.mask c (append u 0)‖ ≤ ‖U.skeleton.mask c u‖ := by
    refine (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun i => ?_
    cases i using Fin.lastCases with
    | last => simpa [VarDim.Program.mask, append, hc] using norm_nonneg _
    | cast j =>
      by_cases hj : U.skeleton.outputClass j = c
      · simpa [VarDim.Program.mask, append, hj] using norm_le_pi_norm (U.skeleton.mask c u) j
      · simpa [VarDim.Program.mask, append, hj] using norm_nonneg _
  exact pow_le_pow_left₀ (by positivity) (add_le_add le_rfl hn) h

lemma rawMoment_nonneg {a V S : ℝ} (ha : 0 ≤ a) (hV : 0 ≤ V) (hS : 0 ≤ S) (p r : ℕ) :
    0 ≤ rawMoment 1 a V S p r := by
  unfold rawMoment
  have := gauss_moment_nonneg (r*p)
  positivity

lemma energy_reads (c : C) (h : ℕ) {r : ℕ} : Reads U c (energy (k := r) U c h) := fun u v huv => by
  have e : U.skeleton.mask c u = U.skeleton.mask c v := by
    funext i
    unfold VarDim.Program.mask
    split_ifs with hi
    exacts [huv i hi, rfl]
  simp only [DyckTracking.energy, e]

/-- A column of another class does not enlarge the energy average of class `c`. -/
lemma emp_push_energy_le {c : C} (hc : outC ≠ c) (h : ℕ) (z : Row (Width x.i.val)) :
    emp (push x z) c (energy (k := k+1) U c h) ≤ emp x c (energy (k := k) U c h) := by
  have hg (u : Row k) (v : ℝ) : energy (k := k+1) U c h (append u v) = drop (energy (k := k+1) U c h) u :=
    reads_append_eq hc.symm (energy_reads c h) u v
  unfold emp
  refine winAvg_mono _ fun j _ => ?_
  rw [rows_next, hg]
  exact drop_energy_le hc h _

/-- One step of the stopped moments: the expected energy of class `c` after the new column, on the preimage of a
stopped set, is a raw constant times the expected energy of degree `d h` before it. -/
theorem mom_step (ht : Link U k t) (ha : Admissible U K) (hk : k < K) (i : Region U K R)
    {Gd : Set (StageSeed i k)} (hGm : MeasurableSet Gd) {d : ℕ} {V a S : ℝ} (hd : 1 ≤ d) (hV : 0 ≤ V)
    (hv : ∀ e ∈ Gd, ∀ u, |feature U k t (thetaHat (⟨i, e⟩ : Sample U K R k)) u| ≤ V * (1 + ‖u‖)^d)
    (hG : ∀ e ∈ Gd, (∀ j, proj (⟨i, e⟩ : Sample U K R k) t j j ≤ 1/2) ∧
      |slopeHat (⟨i, e⟩ : Sample U K R k) t| ≤ a ∧ scaleHat (⟨i, e⟩ : Sample U K R k) ≤ S) (c : C) (h : ℕ) :
    ∫⁻ e in initCol ⁻¹' Gd, ENNReal.ofReal (emp (⟨i, e⟩ : Sample U K R (k+1)) c (energy (k := k+1) U c h))
        ∂seedLaw i (k+1) ≤
      ENNReal.ofReal (rawMoment 1 a V S h 1 + 1) *
        ∫⁻ e in Gd, ENNReal.ofReal (emp (⟨i, e⟩ : Sample U K R k) c (energy (k := k) U c (d*h))) ∂seedLaw i k := by
  have hFm : Measurable fun e : StageSeed i (k+1) =>
      ENNReal.ofReal (emp (⟨i, e⟩ : Sample U K R (k+1)) c (energy (k := k+1) U c h)) :=
    ENNReal.measurable_ofReal.comp (emp_meas ha hk i c (measurable_energy U c h))
  have hGm' : MeasurableSet (initCol ⁻¹' Gd : Set (StageSeed i (k+1))) := (measurable_initCol _ _) hGm
  have hm2 := (hFm.indicator hGm').comp (measurable_snocCol (Width i.val) k)
  rw [← lintegral_indicator hGm', seedLaw, weightLaw_eq_snocCol,
    lintegral_map (hFm.indicator hGm') (measurable_snocCol _ _)]
  erw [lintegral_prod _ hm2.aemeasurable]
  rw [← lintegral_indicator hGm, ← lintegral_const_mul' _ _ ENNReal.ofReal_ne_top]
  refine lintegral_mono fun e => ?_
  by_cases he : e ∈ Gd
  · obtain ⟨hlev, hsl, hsc⟩ := hG e he
    have e1 (y : Row (Width i.val)) :
        ((initCol ⁻¹' Gd).indicator fun e => ENNReal.ofReal (emp (⟨i, e⟩ : Sample U K R (k+1)) c
          (energy (k := k+1) U c h))) (snocCol (e, y)) =
        ENNReal.ofReal (emp (push (⟨i, e⟩ : Sample U K R k) y) c (energy (k := k+1) U c h)) := by
      rw [Set.indicator_of_mem (by simpa [initCol_snocCol] using he)]
      rfl
    rw [Set.indicator_of_mem he]
    refine (le_of_eq (lintegral_congr e1)).trans ?_
    have hD0 := emp_energy_nonneg (⟨i, e⟩ : Sample U K R k) c (d*h)
    have ha0 : 0 ≤ a := (abs_nonneg _).trans hsl
    have hS0 : 0 ≤ S := (sqrt_nonneg _).trans hsc
    have hr0 := rawMoment_nonneg ha0 hV hS0 h 1
    by_cases hc : outC = c
    · subst hc
      have hg : Test (k := k+1) U outC 1 h (energy (k := k+1) U outC h) := by
        have e : dom (k := k+1) U outC 1 h = energy (k := k+1) U outC h := funext fun u => one_mul _
        exact e ▸ dom_test (U := U) (k := k) (r := k+1) (A := 1) (q := h) zero_le_one
      obtain ⟨hint, hle⟩ := integral_emp_push_le ht ha hk hlev zero_le_one hg hd hV (hv e he) hsl
        (fun j => ⟨(rowScale_nonneg_le _ t j).1, (rowScale_nonneg_le _ t j).2.trans hsc⟩)
          (D := emp (⟨i, e⟩ : Sample U K R k) outC (energy (k := k) U outC (d*h)))
        (by rw [one_mul])
      rw [← ofReal_integral_eq_lintegral_ofReal hint (ae_of_all _ fun y => emp_energy_nonneg _ _ _)]
      rw [← ENNReal.ofReal_mul (by linarith)]
      exact ENNReal.ofReal_le_ofReal (hle.trans (by nlinarith))
    · have hb (y : Row (Width i.val)) := emp_push_energy_le (x := (⟨i, e⟩ : Sample U K R k)) hc h y
      have hmono : emp (⟨i, e⟩ : Sample U K R k) c (energy (k := k) U c h) ≤
          emp (⟨i, e⟩ : Sample U K R k) c (energy (k := k) U c (d*h)) :=
        winAvg_mono _ fun j _ => pow_le_pow_right₀ (le_add_of_nonneg_right (norm_nonneg _))
          (Nat.le_mul_of_pos_left h hd)
      refine (lintegral_mono fun y => ENNReal.ofReal_le_ofReal (hb y)).trans ?_
      rw [lintegral_const, measure_univ, mul_one, ← ENNReal.ofReal_mul (by linarith)]
      exact ENNReal.ofReal_le_ofReal (hmono.trans (by nlinarith))
  · simp [Set.indicator_of_notMem, he]

/-- Seeds whose executed scalars are within `ε` of the population ones, at which the step from the prefix has leverage
at most one half and bounded fitted shift and scale. -/
def stepSet (i : Region U K R) (t : ℕ) (a S ε : ℝ) (k : ℕ) : Set (StageSeed i k) :=
  {e | ThetaRecord ε (⟨i, e⟩ : Sample U K R k) ∧ (∀ j, proj (⟨i, e⟩ : Sample U K R k) t j j ≤ 1/2) ∧
    |slopeHat (⟨i, e⟩ : Sample U K R k) t| ≤ a ∧ scaleHat (⟨i, e⟩ : Sample U K R k) ≤ S}

/-- Seeds all of whose prefix steps satisfy their step bounds. -/
def stopped (i : Region U K R) (tt : ℕ → ℕ) (a S : ℕ → ℝ) (ε : ℝ) : ∀ k, Set (StageSeed i k)
  | 0 => Set.univ
  | k+1 => initCol ⁻¹' (stopped i tt a S ε k ∩ stepSet i (tt k) (a k) (S k) ε k)

/-- The features of the first `K` steps are bounded by `V j (1 + ‖u‖)^(d j)` at the scalars of every seed whose scalars
are within `ε`. -/
def FeatBound (i : Region U K R) (tt : ℕ → ℕ) (V : ℕ → ℝ) (d : ℕ → ℕ) (ε : ℝ) : Prop :=
  ∀ j < K, ∀ e : StageSeed i j, ThetaRecord ε (⟨i, e⟩ : Sample U K R j) → ∀ u,
    |feature U j (tt j) (thetaHat (⟨i, e⟩ : Sample U K R j)) u| ≤ V j * (1 + ‖u‖)^(d j)

/-- The constant of the stopped moment of degree `h` after `k` steps, by the recursion of `mom_step`. -/
def momConst (a V S : ℕ → ℝ) (d : ℕ → ℕ) : ℕ → ℕ → ℝ
  | 0, _ => 1
  | k+1, h => (rawMoment 1 (a k) (V k) (S k) h 1 + 1) * momConst a V S d k (d k * h)

lemma momConst_nonneg {a V S : ℕ → ℝ} {d : ℕ → ℕ} :
    ∀ k, (∀ j < k, 0 ≤ a j ∧ 0 ≤ V j ∧ 0 ≤ S j) → ∀ h, 0 ≤ momConst a V S d k h
  | 0, _, _ => zero_le_one
  | k+1, hj, h => by
    obtain ⟨ha, hV, hS⟩ := hj k (Nat.lt_succ_self k)
    exact mul_nonneg (by linarith [rawMoment_nonneg ha hV hS h 1])
      (momConst_nonneg k (fun j hjk => hj j (hjk.trans (Nat.lt_succ_self k))) _)

/-- The sum of the Gaussian absolute moments up to degree `N`, plus one each: a monotone cap for every smaller
degree. -/
def gaussCap (N : ℕ) : ℝ := ∑ h ∈ range (N + 1), (gaussAbsMoment h + 1)

lemma gaussCap_mono {N N' : ℕ} (h : N ≤ N') : gaussCap N ≤ gaussCap N' :=
  sum_le_sum_of_subset_of_nonneg (range_mono (by omega)) fun j _ _ => by
    linarith [gauss_moment_nonneg j]

lemma gaussCap_ge {h N : ℕ} (hN : h ≤ N) : gaussAbsMoment h + 1 ≤ gaussCap N :=
  single_le_sum (f := fun h => gaussAbsMoment h + 1) (fun j _ => by linarith [gauss_moment_nonneg j])
    (mem_range.mpr (Nat.lt_succ_of_le hN))

lemma gaussCap_one_le (N : ℕ) : 1 ≤ gaussCap N := by
  linarith [gaussCap_ge (Nat.zero_le N), gauss_moment_nonneg 0]

/-- One step of `momConst` is at most a power of the size bound `X` times the Gaussian cap, for every degree `h ≤ N`. -/
lemma rawMoment_succ_le {a V S X : ℝ} (ha : 0 ≤ a) (hV : 0 ≤ V) (hS : 0 ≤ S) (hX : 1 ≤ X)
    (hb : 1 + a * V + S ≤ X) {h N : ℕ} (hN : h ≤ N) : rawMoment 1 a V S h 1 + 1 ≤ X ^ N * gaussCap N := by
  have hg := gauss_moment_nonneg h
  have h0 : 0 ≤ 1 + a * V + S := by positivity
  have h1 : (1 + a * V + S) ^ h ≤ X ^ N := (pow_le_pow_left₀ h0 hb h).trans (pow_le_pow_right₀ hX hN)
  have h2 : 1 ≤ X ^ N := one_le_pow₀ hX
  unfold rawMoment
  rw [one_pow, one_mul, one_mul]
  nlinarith [mul_le_mul_of_nonneg_right h1 hg, gaussCap_ge hN]

/-- `momConst` is at most `k` powers of a size bound `X` at the largest degree reached. -/
lemma momConst_le {a V S : ℕ → ℝ} {d : ℕ → ℕ} {X : ℝ} {δ : ℕ} (hX : 1 ≤ X) :
    ∀ k : ℕ, (∀ j < k, 0 ≤ a j ∧ 0 ≤ V j ∧ 0 ≤ S j ∧ 1 + a j * V j + S j ≤ X ∧ 1 ≤ d j ∧ d j ≤ δ) → ∀ h,
      momConst a V S d k h ≤ (X ^ (δ ^ k * h) * gaussCap (δ ^ k * h)) ^ k
  | 0, _, _ => by simp [momConst]
  | k+1, hj, h => by
    have hδ : 1 ≤ δ := (hj 0 (Nat.succ_pos k)).2.2.2.2.1.trans (hj 0 (Nat.succ_pos k)).2.2.2.2.2
    obtain ⟨ha, hV, hS, hb, hd1, hd2⟩ := hj k (Nat.lt_succ_self k)
    have hδk : 1 ≤ δ ^ k := one_le_pow₀ hδ
    have hY : 1 ≤ X ^ (δ ^ (k+1) * h) * gaussCap (δ ^ (k+1) * h) :=
      one_le_mul_of_one_le_of_one_le (one_le_pow₀ hX) (gaussCap_one_le _)
    have e1 := rawMoment_succ_le ha hV hS hX hb (N := δ ^ (k+1) * h)
      (Nat.le_mul_of_pos_left h (pow_pos (by omega) _))
    have hle : δ ^ k * (d k * h) ≤ δ ^ (k+1) * h :=
      calc δ ^ k * (d k * h) ≤ δ ^ k * (δ * h) := Nat.mul_le_mul_left _ (Nat.mul_le_mul_right _ hd2)
        _ = δ ^ (k+1) * h := by ring
    have e2 := momConst_le hX k (fun j hjk => hj j (hjk.trans (Nat.lt_succ_self k))) (d k * h)
    have hg1 := gaussCap_one_le (δ ^ k * (d k * h))
    calc momConst a V S d (k+1) h = (rawMoment 1 (a k) (V k) (S k) h 1 + 1) * momConst a V S d k (d k * h) := rfl
      _ ≤ (X ^ (δ ^ (k+1) * h) * gaussCap (δ ^ (k+1) * h)) * (X ^ (δ ^ (k+1) * h) * gaussCap (δ ^ (k+1) * h)) ^ k :=
        mul_le_mul e1 (e2.trans (pow_le_pow_left₀ (by positivity)
          (mul_le_mul (pow_le_pow_right₀ hX hle) (gaussCap_mono hle) (by linarith) (by positivity)) k))
          (momConst_nonneg k (fun j hjk => (fun ⟨a, b, c, _⟩ => ⟨a, b, c⟩) (hj j (hjk.trans (Nat.lt_succ_self k)))) _)
            (by positivity)
      _ = _ := by ring

/-- Controlled shift, feature and scale constants give a stopped-moment constant polynomial in the size, with exponent
linear in the degree: the coefficient depends on the degree, the exponent factor `2 c δ^k k` does not. -/
lemma momConst_pow_le {a V S : ℕ → ℝ} {d : ℕ → ℕ} {ρ α : ℝ} {c δ : ℕ} (hρ : 1 ≤ ρ) (hα : 0 ≤ α) (k : ℕ)
    (hj : ∀ j < k, (0 ≤ a j ∧ a j ≤ α * ρ ^ c) ∧ (0 ≤ V j ∧ V j ≤ α * ρ ^ c) ∧ (0 ≤ S j ∧ S j ≤ α * ρ ^ c) ∧
      1 ≤ d j ∧ d j ≤ δ) (h : ℕ) :
    momConst a V S d k h ≤ ((1 + α + α ^ 2) ^ (δ ^ k * h) * gaussCap (δ ^ k * h)) ^ k *
      ρ ^ (2 * c * δ ^ k * k * h) := by
  have hρ0 : 0 ≤ ρ := zero_le_one.trans hρ
  have h1 : 1 ≤ ρ ^ c := one_le_pow₀ hρ
  have h2 : ρ ^ c ≤ ρ ^ (2 * c) := pow_le_pow_right₀ hρ (by omega)
  have h3 : ρ ^ c * ρ ^ c = ρ ^ (2 * c) := by rw [← pow_add]; ring_nf
  have hβ : 1 ≤ 1 + α + α ^ 2 := by nlinarith [sq_nonneg α]
  have hX : 1 ≤ (1 + α + α ^ 2) * ρ ^ (2 * c) :=
    one_le_mul_of_one_le_of_one_le hβ (h1.trans h2)
  refine (momConst_le (δ := δ) hX k (fun j hjk => ?_) h).trans_eq ?_
  · obtain ⟨⟨ha0, ha⟩, ⟨hV0, hV⟩, ⟨hS0, hS⟩, hd1, hd2⟩ := hj j hjk
    refine ⟨ha0, hV0, hS0, ?_, hd1, hd2⟩
    have hp : a j * V j ≤ α ^ 2 * ρ ^ (2 * c) := by
      calc a j * V j ≤ (α * ρ ^ c) * (α * ρ ^ c) := mul_le_mul ha hV hV0 (by positivity)
        _ = α ^ 2 * ρ ^ (2 * c) := by rw [← h3]; ring
    nlinarith [mul_le_mul_of_nonneg_left h2 hα, h1.trans h2]
  · rw [mul_pow, mul_pow, ← pow_mul, mul_pow, ← pow_mul]
    ring

section Stopped

lemma measurableSet_thetaRecord (ha : Admissible U K) (hk : k ≤ K) (i : Region U K R) (ε : ℝ) :
    MeasurableSet {e : StageSeed i k | ThetaRecord ε (⟨i, e⟩ : Sample U K R k)} := by
  have e : {e : StageSeed i k | ThetaRecord ε (⟨i, e⟩ : Sample U K R k)} =
      ⋂ ℓ : Fin L, ⋂ (_ : U.skeleton.time ℓ ≤ k), {e | θerr (⟨i, e⟩ : Sample U K R k) ℓ ≤ ε} := by
    ext e
    simp [ThetaRecord]
  rw [e]
  exact MeasurableSet.iInter fun ℓ => MeasurableSet.iInter fun _ => measurableSet_le
    (show Measurable fun e : StageSeed i k => |thetaHat (⟨i, e⟩ : Sample U K R k) ℓ - thetaStar U i.val k ℓ| from
      (((measurable_pi_apply ℓ).comp (measurable_thetaHat ha i hk)).sub_const _).abs) measurable_const

lemma measurableSet_stepSet (ha : Admissible U K) (hk : k < K) (ht : Link U k t) (i : Region U K R) (a S ε : ℝ) :
    MeasurableSet (stepSet i t a S ε k) := by
  unfold stepSet
  refine (measurableSet_thetaRecord ha hk.le i ε).inter (MeasurableSet.inter ?_ (MeasurableSet.inter ?_ ?_))
  · refine (MeasurableSet.iInter fun j : Fin (width i (U.skeleton.outputClass k)) =>
      measurableSet_le (measurable_projDiag ha hk ht i j) (measurable_const (a := (1 / 2 : ℝ)))).congr ?_
    ext
    simp only [Set.mem_iInter, Set.mem_setOf_eq]
    exact Iff.rfl
  · exact measurableSet_le (measurable_slopeHat ha hk ht i).abs measurable_const
  · exact measurableSet_le (measurable_scaleHat ha hk i) measurable_const

lemma measurableSet_stopped (ha : Admissible U K) {tt : ℕ → ℕ} (htt : ∀ j < K, Link U j (tt j)) (i : Region U K R)
    (a S : ℕ → ℝ) (ε : ℝ) : ∀ k ≤ K, MeasurableSet (stopped i tt a S ε k)
  | 0, _ => MeasurableSet.univ
  | k+1, hk => (measurable_initCol _ _) ((measurableSet_stopped ha htt i a S ε k (Nat.le_of_succ_le hk)).inter
      (measurableSet_stepSet ha hk (htt k hk) i _ _ _))

/-- P484 (66): the expected energy of every class on the stopped event of the first `k` steps is bounded by the
recursion constant, for every degree at once. The features are bounded at the scalars of every seed whose scalars
are within `ε`. -/
theorem stopped_moment (ha : Admissible U K) {tt : ℕ → ℕ} (htt : ∀ j < K, Link U j (tt j)) (i : Region U K R)
    {a V S : ℕ → ℝ} {d : ℕ → ℕ} {ε : ℝ} (hd : ∀ j, 1 ≤ d j) (ha0 : ∀ j, 0 ≤ a j) (hV : ∀ j, 0 ≤ V j)
    (hS : ∀ j, 0 ≤ S j)
    (hv : FeatBound i tt V d ε) :
    ∀ k ≤ K, ∀ (c : C) (h : ℕ), ∫⁻ e in stopped i tt a S ε k, ENNReal.ofReal (emp (⟨i, e⟩ : Sample U K R k) c
        (energy (k := k) U c h)) ∂seedLaw i k ≤ ENNReal.ofReal (momConst a V S d k h)
  | 0, _, c, h => by
    have h1 (e : StageSeed i 0) : emp (⟨i, e⟩ : Sample U K R 0) c (energy (k := 0) U c h) = 1 := by
      rw [emp_zero]
      simp [DyckTracking.energy, norm_of_subsingleton]
    simp only [stopped, Measure.restrict_univ, h1, ENNReal.ofReal_one, lintegral_const, measure_univ, mul_one,
      momConst, le_refl]
  | k+1, hk, c, h => by
    have hk' : k < K := hk
    have hGm := (measurableSet_stopped ha htt i a S ε k hk'.le).inter
      (measurableSet_stepSet ha hk' (htt k hk') i (a k) (S k) ε)
    refine (mom_step (htt k hk') ha hk' i hGm (hd k) (hV k)
      (fun e he u => hv k hk' e he.2.1 u) (fun e he => he.2.2) c h).trans ?_
    rw [momConst, ENNReal.ofReal_mul (by linarith [rawMoment_nonneg (ha0 k) (hV k) (hS k) h 1])]
    exact mul_le_mul' le_rfl ((lintegral_mono_set Set.inter_subset_left).trans
      (stopped_moment ha htt i hd ha0 hV hS hv k hk'.le c (d k * h)))

/-- Markov: the stopped event on which the average energy of degree `H` exceeds `T` has probability at most the
stopped moment over `T`. -/
theorem stopped_markov (ha : Admissible U K) {tt : ℕ → ℕ} (htt : ∀ j < K, Link U j (tt j)) (i : Region U K R)
    {a V S : ℕ → ℝ} {d : ℕ → ℕ} {ε : ℝ} (hd : ∀ j, 1 ≤ d j) (ha0 : ∀ j, 0 ≤ a j) (hV : ∀ j, 0 ≤ V j)
    (hS : ∀ j, 0 ≤ S j)
    (hv : FeatBound i tt V d ε)
    (hk : k ≤ K) (c : C) (H : ℕ) {T : ℝ} (hT : 0 < T) :
    seedLaw i k {e | e ∈ stopped i tt a S ε k ∧ T < emp (⟨i, e⟩ : Sample U K R k) c (energy (k := k) U c H)} ≤
      ENNReal.ofReal (momConst a V S d k H / T) := by
  have hm : Measurable fun e : StageSeed i k => emp (⟨i, e⟩ : Sample U K R k) c (energy (k := k) U c H) :=
    emp_meas ha hk i c (measurable_energy U c H)
  have hS' : MeasurableSet {e | e ∈ stopped i tt a S ε k ∧
      T < emp (⟨i, e⟩ : Sample U K R k) c (energy (k := k) U c H)} :=
    (measurableSet_stopped ha htt i a S ε k hk).inter (measurableSet_lt measurable_const hm)
  have h : ENNReal.ofReal T * seedLaw i k {e | e ∈ stopped i tt a S ε k ∧
      T < emp (⟨i, e⟩ : Sample U K R k) c (energy (k := k) U c H)} ≤ ENNReal.ofReal (momConst a V S d k H) :=
    calc _ = ∫⁻ e in _, ENNReal.ofReal T ∂seedLaw i k := by rw [setLIntegral_const, mul_comm]
      _ ≤ ∫⁻ e in _, ENNReal.ofReal (emp (⟨i, e⟩ : Sample U K R k) c (energy (k := k) U c H)) ∂seedLaw i k :=
          setLIntegral_mono' hS' fun e he => ENNReal.ofReal_le_ofReal he.2.le
      _ ≤ ∫⁻ e in stopped i tt a S ε k, ENNReal.ofReal (emp (⟨i, e⟩ : Sample U K R k) c (energy (k := k) U c H))
          ∂seedLaw i k := lintegral_mono_set fun e he => he.1
      _ ≤ _ := stopped_moment ha htt i hd ha0 hV hS hv k hk c H
  rw [ENNReal.ofReal_div_of_pos hT, ENNReal.le_div_iff_mul_le (Or.inl (ENNReal.ofReal_pos.mpr hT).ne')
    (Or.inl ENNReal.ofReal_ne_top), mul_comm]
  exact h

end Stopped

end TensorEngine.DyckTracking
