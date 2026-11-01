/- The input layer's response Λ (`lamK`), the step direction `dnK` and the first pre-activation `hRowK` of a row, at
   any depth, with their monotonicity, Lipschitz, oddness and moment facts; Gaussian linear forms miss null sets
   (`stdG_lin_null`, `dot_null`). -/
import TensorEngine.Proofs.Programs.Stability.Tail
import TensorEngine.Proofs.Programs.Training.Adam
import TensorEngine.Soundness.GradBasic
import TensorEngine.Soundness.Vec

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Soundness

open Programs (stdPi stdG)
open Programs.Training (memLp_of_pow_bound adamDir adamDir_lip)

/-! ### Gaussian facts -/

section Gauss

/-- A nonzero linear form of N(0, I) has a density, so it misses every null set almost surely. -/
lemma stdG_lin_null {ι : Type*} [Fintype ι] {c : ι → ℝ} (hc : c ≠ 0) {N : Set ℝ} (hN : volume N = 0) :
    stdG ι {r | ∑ b, r b * c b ∈ N} = 0 := by
  obtain ⟨N', hNN', hN'm, hN'0⟩ := exists_measurable_superset_of_null hN
  obtain ⟨b, hb⟩ : ∃ b, c b ≠ 0 := by simpa [funext_iff] using hc
  have hpos : 0 < ∑ b, c b ^ 2 :=
    lt_of_lt_of_le (by positivity)
      (Finset.single_le_sum (f := fun b => c b ^ 2) (fun b _ => sq_nonneg _) (Finset.mem_univ b))
  have hv : (∑ b, c b ^ 2).toNNReal ≠ 0 := by simpa using hpos
  have hmeas : Measurable fun r : ι → ℝ => ∑ b, r b * c b := by fun_prop
  have h : (stdG ι).map (fun r : ι → ℝ => ∑ b, r b * c b) N' = 0 := by
    rw [show (stdG ι).map (fun r : ι → ℝ => ∑ b, r b * c b) =
      gaussianReal 0 (∑ b, c b ^ 2).toNNReal from Programs.Stab.map_sum_gaussian c]
    exact gaussianReal_absolutelyContinuous 0 hv hN'0
  rw [Measure.map_apply hmeas hN'm] at h
  exact measure_mono_null (fun r hr => hNN' hr) h

/-- Given the coefficients, a dot product with an independent N(0, I) vector misses every null set unless the
    coefficients vanish. -/
lemma dot_null {Ω' : Type*} [MeasurableSpace Ω'] (μ' : Measure Ω') [IsProbabilityMeasure μ'] {ι : Type*}
    [Fintype ι] (a : Ω' → ι → ℝ) (ha : Measurable a) {N : Set ℝ} (hN : volume N = 0) :
    (μ'.prod (stdG ι)) {w | ∑ j, a w.1 j * w.2 j ∈ N} ≤
      (μ'.prod (stdG ι)) {w | ∑ j, a w.1 j ^ 2 = 0} := by
  obtain ⟨N', hNN', hN'm, hN'0⟩ := exists_measurable_superset_of_null hN
  have hA : ∀ j, Measurable fun w : Ω' × (ι → ℝ) => a w.1 j := fun j =>
    (measurable_pi_apply j).comp (ha.comp measurable_fst)
  have hZ : ∀ j, Measurable fun w : Ω' × (ι → ℝ) => w.2 j := fun j =>
    (measurable_pi_apply j).comp measurable_snd
  have hdot : Measurable fun w : Ω' × (ι → ℝ) => ∑ j, a w.1 j * w.2 j :=
    Finset.measurable_sum _ fun j _ => (hA j).mul (hZ j)
  have hS' : MeasurableSet {w : Ω' × (ι → ℝ) | ∑ j, a w.1 j * w.2 j ∈ N'} := hdot hN'm
  have hS0 : MeasurableSet {w : Ω' × (ι → ℝ) | ∑ j, a w.1 j ^ 2 = 0} :=
    measurableSet_eq_fun (Finset.measurable_sum _ fun j _ => (hA j).pow_const 2) measurable_const
  refine (measure_mono (t := {w : Ω' × (ι → ℝ) | ∑ j, a w.1 j * w.2 j ∈ N'}) fun w hw => hNN' hw).trans ?_
  rw [Measure.prod_apply hS', Measure.prod_apply hS0]
  refine lintegral_mono fun u => ?_
  by_cases h : ∑ j, a u j ^ 2 = 0
  · have : Prod.mk u ⁻¹' {w : Ω' × (ι → ℝ) | ∑ j, a w.1 j ^ 2 = 0} = Set.univ := by
      ext
      simp [h]
    rw [this, measure_univ]
    exact prob_le_one
  · have hv : (∑ j, a u j ^ 2).toNNReal ≠ 0 := by
      have : 0 < ∑ j, a u j ^ 2 := lt_of_le_of_ne (Finset.sum_nonneg fun j _ => sq_nonneg _) (Ne.symm h)
      simpa using this
    have hmeas : Measurable fun y : ι → ℝ => ∑ j, y j * a u j := by fun_prop
    have h0 : stdG ι (Prod.mk u ⁻¹' {w : Ω' × (ι → ℝ) | ∑ j, a w.1 j * w.2 j ∈ N'}) = 0 := by
      have h1 : (stdG ι).map (fun y : ι → ℝ => ∑ j, y j * a u j) N' = 0 := by
        rw [show (stdG ι).map (fun y : ι → ℝ => ∑ j, y j * a u j) =
          gaussianReal 0 (∑ j, a u j ^ 2).toNNReal from Programs.Stab.map_sum_gaussian (a u)]
        exact gaussianReal_absolutelyContinuous 0 hv hN'0
      rw [Measure.map_apply hmeas hN'm] at h1
      convert h1 using 2
      ext y
      simp [mul_comm]
    rw [h0]
    exact zero_le

end Gauss

/-! ### Moments of row functions -/

section Rows

variable {d : ℕ}

/-- A function with `|w| ≤ C ‖r‖` has every power in L². -/
lemma memLp_pow_row {w : (Fin (d + 1) → ℝ) → ℝ} (hw : Continuous w) {C : ℝ} (hC : 0 ≤ C)
    (hb : ∀ r, |w r| ≤ C * ‖r‖) (q : ℕ) : MemLp (fun r => w r ^ q) 2 (stdPi (d + 1)) :=
  memLp_of_pow_bound (hw.pow q).aestronglyMeasurable (pow_nonneg hC q) q fun r => by
    rw [abs_pow, ← mul_pow]
    exact (pow_le_pow_left₀ (abs_nonneg _) ((hb r).trans (mul_le_mul_of_nonneg_left (by linarith) hC)) q)

/-- The second moment of a nowhere-null (almost surely) L² function is positive. -/
lemma integral_sq_pos {w : (Fin (d + 1) → ℝ) → ℝ} (h2 : MemLp (fun r => w r ^ 2) 2 (stdPi (d + 1)))
    (hne : ∀ᵐ r ∂(stdPi (d + 1)), w r ≠ 0) : 0 < ∫ r, w r ^ 2 ∂(stdPi (d + 1)) := by
  rw [integral_pos_iff_support_of_nonneg (fun r => sq_nonneg (w r)) (h2.integrable one_le_two), pos_iff_ne_zero]
  intro h0
  obtain ⟨r, h1, h3⟩ := (hne.and (measure_eq_zero_iff_ae_notMem.1 h0)).exists
  exact h3 (by simpa using h1)

end Rows

/-! ### The step direction on a unit-RMS gradient -/

section Dir

private lemma dir_one_neg (o : Opt) (ε t : ℝ) : o.dir ε 1 (-t) = -o.dir ε 1 t := by
  cases o <;> simp [Opt.dir, adamDir, abs_neg, neg_div]

private lemma dir_one_strictMono (o : Opt) {ε : ℝ} (hε : 0 < ε) : StrictMono (o.dir ε 1) := by
  cases o
  · intro x y h
    simpa [Opt.dir] using h
  · intro x y h
    simp only [Opt.dir, adamDir, mul_one]
    rw [div_lt_div_iff₀ (by positivity) (by positivity)]
    rcases abs_cases x with ⟨hx, hx0⟩ | ⟨hx, hx0⟩ <;> rcases abs_cases y with ⟨hy, hy0⟩ | ⟨hy, hy0⟩ <;>
      rw [hx, hy] <;> nlinarith

private lemma dir_one_lip (o : Opt) {ε : ℝ} (hε : 0 < ε) : ∃ L, LipschitzWith L (o.dir ε 1) := by
  cases o
  · exact ⟨1, LipschitzWith.of_dist_le_mul fun x y => by simp [Opt.dir]⟩
  · refine ⟨(1 / ε).toNNReal, LipschitzWith.of_dist_le_mul fun x y => ?_⟩
    rw [Real.coe_toNNReal _ (by positivity : (0 : ℝ) ≤ 1 / ε), Real.dist_eq, Real.dist_eq]
    simpa [Opt.dir] using adamDir_lip (ε := ε) hε x y

end Dir

/-! ### The input layer's response Λ -/

section Resp

variable {g : ℝ → ℝ} {d : ℕ} (y : Fin d → ℝ)

private lemma resp_strictMono (hg : StrictMono g) (hy : y ≠ 0) :
    StrictMono fun t => ∑ a, g (t * y a) * y a := by
  obtain ⟨a0, ha0⟩ : ∃ a, y a ≠ 0 := by simpa [funext_iff] using hy
  intro s t hst
  refine Finset.sum_lt_sum (fun a _ => ?_) ⟨a0, Finset.mem_univ _, ?_⟩
  · rcases lt_trichotomy (y a) 0 with h | h | h
    · exact (mul_le_mul_of_nonpos_right (hg.monotone (by nlinarith)) h.le)
    · simp [h]
    · exact mul_le_mul_of_nonneg_right (hg.monotone (by nlinarith)) h.le
  · rcases lt_or_gt_of_ne ha0 with h | h
    · exact mul_lt_mul_of_neg_right (hg (by nlinarith)) h
    · exact mul_lt_mul_of_pos_right (hg (by nlinarith)) h

private lemma resp_lip {K : NNReal} (hg : LipschitzWith K g) :
    ∃ L, LipschitzWith L fun t => ∑ a, g (t * y a) * y a := by
  refine ⟨(K * ∑ a, y a ^ 2 : ℝ).toNNReal, LipschitzWith.of_dist_le_mul fun s t => ?_⟩
  have hK : (0 : ℝ) ≤ K * ∑ a, y a ^ 2 := by positivity
  rw [Real.coe_toNNReal _ hK, Real.dist_eq, Real.dist_eq, ← Finset.sum_sub_distrib, mul_assoc, Finset.sum_mul,
    Finset.mul_sum]
  refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun a _ => ?_)
  rw [← sub_mul, abs_mul]
  have h := hg.dist_le_mul (s * y a) (t * y a)
  rw [Real.dist_eq, Real.dist_eq, ← sub_mul, abs_mul] at h
  calc |g (s * y a) - g (t * y a)| * |y a| ≤ K * (|s - t| * |y a|) * |y a| :=
        mul_le_mul_of_nonneg_right h (abs_nonneg _)
    _ = K * (y a ^ 2 * |s - t|) := by
        rw [← sq_abs (y a)]
        ring

end Resp

section Defs

variable {k d : ℕ} (S : Setup k d)

/-- The input layer's response Λ to a normalised backprop entry t (odd, strictly increasing). -/
def Setup.lamK (t : ℝ) : ℝ :=
  match S.opt with
  | .sgd => S.c (0, .mu) * (d * rms S.x) * t
  | .adam => S.c (0, .mu) * rms S.x * ∑ a, adamDir S.ε₀ (t * (S.x a / rms S.x)) * (S.x a / rms S.x)

/-- The step direction on a unit-RMS gradient entry. -/
def Setup.dnK (t : ℝ) : ℝ := S.opt.dir S.ε₀ 1 t

/-- The first pre-activation of a row (W_in row, ·). -/
def hRowK (r : Fin (d + 1) → ℝ) : ℝ := S.c (0, .sigma) * ∑ a, r a.castSucc * S.x a

lemma dnK_odd : Function.Odd S.dnK := fun t => dir_one_neg S.opt S.ε₀ t

/-- A sign `s = ±1` passes through the step direction on a unit-RMS entry. -/
lemma dir_sign_mul {s : ℝ} (hs : s = 1 ∨ s = -1) (u : ℝ) : S.opt.dir S.ε₀ 1 (s * u) = s * S.dnK u := by
  rcases hs with h | h
  · simp [h, Setup.dnK]
  · rw [h, neg_one_mul, neg_one_mul]
    exact dnK_odd S u

lemma dnK_strictMono (hS : Hyp S) : StrictMono S.dnK := dir_one_strictMono S.opt hS.eps

lemma dnK_lip (hS : Hyp S) : ∃ L, LipschitzWith L S.dnK := dir_one_lip S.opt hS.eps

lemma dnK_sgd (hopt : S.opt = .sgd) (t : ℝ) : S.dnK t = t := by
  simp [Setup.dnK, hopt, Opt.dir]

lemma abs_dnK_le_one (hS : Hyp S) (hopt : S.opt = .adam) (t : ℝ) : |S.dnK t| ≤ 1 := by
  simp only [Setup.dnK, hopt, Opt.dir, mul_one, adamDir, abs_div]
  have hε : 0 < S.ε₀ := hS.eps
  rw [abs_of_pos (by positivity : 0 < |t| + S.ε₀), div_le_one (by positivity)]
  linarith

/-- Λ = c rms(x) Σ_a dn(t x_a / rms x) x_a / rms x. -/
lemma lamK_eq (hS : Hyp S) (t : ℝ) :
    S.lamK t = S.c (0, .mu) * rms S.x * ∑ a, S.dnK (t * (S.x a / rms S.x)) * (S.x a / rms S.x) := by
  have hx : rms S.x ≠ 0 := rms_ne_zero hS.input
  obtain ⟨a0, -⟩ : ∃ a, S.x a ≠ 0 := by simpa [funext_iff] using hS.input
  have hd : (d : ℝ) ≠ 0 := (Nat.cast_pos.2 (Fin.pos a0)).ne'
  unfold Setup.lamK Setup.dnK
  cases hopt : S.opt
  · have hsq : ∑ a, (S.x a / rms S.x) ^ 2 = d := by
      have h : ∑ i, S.x i ^ 2 = rms S.x ^ 2 * d := by
        rw [rms_sq S.x]
        field_simp
      simp only [div_pow, ← Finset.sum_div]
      rw [h]
      field_simp
    simp only [Opt.dir, div_one]
    calc S.c (0, .mu) * (d * rms S.x) * t
        = S.c (0, .mu) * rms S.x * (t * ∑ a, (S.x a / rms S.x) ^ 2) := by
          rw [hsq]
          ring
      _ = _ := by
          rw [Finset.mul_sum]
          congr 1
          exact Finset.sum_congr rfl fun a _ => by ring
  · simp [Opt.dir]

lemma lamK_odd (hS : Hyp S) : Function.Odd S.lamK := by
  intro t
  have h : ∀ x, S.dnK (-x) = -S.dnK x := dnK_odd S
  simp only [lamK_eq S hS, neg_mul, h, Finset.sum_neg_distrib, mul_neg]

lemma lamK_strictMono (hS : Hyp S) : StrictMono S.lamK := by
  have hx : rms S.x ≠ 0 := rms_ne_zero hS.input
  have hy : (fun a => S.x a / rms S.x) ≠ 0 := by
    obtain ⟨a, ha⟩ : ∃ a, S.x a ≠ 0 := by simpa [funext_iff] using hS.input
    exact fun h => ha (by simpa [hx] using congrFun h a)
  have hc : 0 < S.c (0, .mu) * rms S.x :=
    mul_pos (hS.consts _) (lt_of_le_of_ne (rms_nonneg _) hx.symm)
  intro s t hst
  simp only [lamK_eq S hS]
  exact mul_lt_mul_of_pos_left (resp_strictMono (fun a => S.x a / rms S.x) (dnK_strictMono S hS) hy hst) hc

lemma lamK_lip (hS : Hyp S) : ∃ L, LipschitzWith L S.lamK := by
  obtain ⟨K, hK⟩ := dnK_lip S hS
  obtain ⟨L, hL⟩ := resp_lip (fun a => S.x a / rms S.x) hK
  have hc : 0 ≤ S.c (0, .mu) * rms S.x := mul_nonneg (hS.consts _).le (rms_nonneg _)
  refine ⟨(S.c (0, .mu) * rms S.x).toNNReal * L, LipschitzWith.of_dist_le_mul fun s t => ?_⟩
  have h := hL.dist_le_mul s t
  simp only [lamK_eq S hS, Real.dist_eq, NNReal.coe_mul, Real.coe_toNNReal _ hc] at h ⊢
  rw [← mul_sub, abs_mul, abs_of_nonneg hc]
  exact (mul_le_mul_of_nonneg_left h hc).trans_eq (by ring)

/-- φ and φ' are Lipschitz and bounded by one constant. -/
lemma phi_bounds (hS : Hyp S) :
    ∃ L : ℝ, 0 ≤ L ∧ (∀ t, |S.φ t| ≤ L * |t|) ∧ ∀ t, |deriv S.φ t| ≤ L := by
  obtain ⟨L, hL⟩ := hS.lip
  exact ⟨L, L.2, S.abs_phi_le hS hL, S.abs_deriv_phi_le hL⟩

/-- The coefficients of the first pre-activation h = c_in ⟨u, x⟩ on a row (u, v). -/
private def hCoef : Fin (d + 1) → ℝ := Fin.snoc (α := fun _ => ℝ) (fun a => S.c (0, .sigma) * S.x a) 0

private lemma hRowK_eq (r : Fin (d + 1) → ℝ) : hRowK S r = ∑ b, r b * hCoef S b := by
  rw [Fin.sum_univ_castSucc]
  simp only [hRowK, hCoef, Fin.snoc_castSucc, Fin.snoc_last, mul_zero, add_zero, Finset.mul_sum]
  exact Finset.sum_congr rfl fun a _ => by ring

lemma hRowK_cont : Continuous (hRowK S : (Fin (d + 1) → ℝ) → ℝ) := by
  unfold hRowK
  fun_prop

private lemma hCoef_ne (hS : Hyp S) : hCoef S ≠ 0 := by
  obtain ⟨a, ha⟩ : ∃ a, S.x a ≠ 0 := by simpa [funext_iff] using hS.input
  intro h
  have := congrFun h a.castSucc
  simp [hCoef] at this
  exact ha (this.resolve_left (hS.consts _).ne')

/-- The first pre-activation of a row misses every null set almost surely. -/
lemma hRowK_null (hS : Hyp S) {N : Set ℝ} (hN : volume N = 0) : stdPi (d + 1) {r | hRowK S r ∈ N} = 0 := by
  have := stdG_lin_null (hCoef_ne S hS) hN
  rw [Programs.stdG_fin] at this
  simpa only [hRowK_eq] using this

/-- The first pre-activation grows at most linearly in the row. -/
lemma abs_hRowK_le (hS : Hyp S) (r : Fin (d + 1) → ℝ) :
    |hRowK S r| ≤ S.c (0, .sigma) * (∑ a, |S.x a|) * ‖r‖ := by
  have hc := (hS.consts (0, .sigma)).le
  have h : ∀ a : Fin d, |r a.castSucc * S.x a| ≤ ‖r‖ * |S.x a| := fun a => by
    rw [abs_mul]
    exact mul_le_mul_of_nonneg_right (by simpa using norm_le_pi_norm r a.castSucc) (abs_nonneg _)
  calc |hRowK S r| = S.c (0, .sigma) * |∑ a, r a.castSucc * S.x a| := by
        rw [hRowK, abs_mul, abs_of_nonneg hc]
    _ ≤ S.c (0, .sigma) * ∑ a, ‖r‖ * |S.x a| :=
        mul_le_mul_of_nonneg_left ((Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun a _ => h a)) hc
    _ = _ := by
        rw [← Finset.mul_sum]
        ring

/-- Every power of φ(h) of a row is in L². -/
lemma memLp_phi_hRowK (hS : Hyp S) (q : ℕ) : MemLp (fun r => S.φ (hRowK S r) ^ q) 2 (stdPi (d + 1)) := by
  obtain ⟨L, hL, hφ, -⟩ := phi_bounds S hS
  have hc := (hS.consts (0, .sigma)).le
  refine memLp_pow_row (hS.smooth.continuous.comp (hRowK_cont S))
    (C := L * (S.c (0, .sigma) * ∑ a, |S.x a|)) (by positivity) (fun r => ?_) q
  calc |S.φ (hRowK S r)| ≤ L * |hRowK S r| := hφ _
    _ ≤ L * (S.c (0, .sigma) * (∑ a, |S.x a|) * ‖r‖) := mul_le_mul_of_nonneg_left (abs_hRowK_le S hS r) hL
    _ = _ := by ring

/-- The second moment of φ(h) of a row is positive. -/
lemma phi_hRowK_pos (hS : Hyp S) : 0 < ∫ r, S.φ (hRowK S r) ^ 2 ∂(stdPi (d + 1)) := by
  refine integral_sq_pos (memLp_phi_hRowK S hS 2) (ae_iff.2 <| measure_mono_null (t := {r | hRowK S r ∈ ({0} : Set ℝ)})
    (fun r hr => ?_) (hRowK_null S hS (by simp)))
  have h : S.φ (hRowK S r) = 0 := by simpa using hr
  exact hS.mono.injective (h.trans hS.odd.map_zero.symm)

/-- The sign flip of a row's readout entry. -/
def flipLast (r : Fin (d + 1) → ℝ) : Fin (d + 1) → ℝ := Function.update r (Fin.last d) (-r (Fin.last d))

lemma flipLast_mp : MeasurePreserving (flipLast (d := d)) (stdPi (d + 1)) (stdPi (d + 1)) := by
  have h : (flipLast (d := d)) = fun a i => (fun i (x : ℝ) => if i = Fin.last d then -x else x) i (a i) := by
    funext r i
    by_cases hi : i = Fin.last d
    · subst hi
      simp [flipLast]
    · simp [flipLast, hi]
  rw [h]
  unfold stdPi
  refine measurePreserving_pi (fun _ : Fin (d + 1) => gaussianReal 0 1) (fun _ : Fin (d + 1) => gaussianReal 0 1)
    (f := fun i (x : ℝ) => if i = Fin.last d then -x else x) fun i => ?_
  by_cases hi : i = Fin.last d
  · simp only [hi, ite_true]
    exact ⟨measurable_neg, by simpa using gaussianReal_map_neg (μ := 0) (v := 1)⟩
  · simp only [hi, ite_false]
    exact MeasurePreserving.id (gaussianReal 0 1)

lemma hRowK_flip (r : Fin (d + 1) → ℝ) : hRowK S (flipLast r) = hRowK S r := by
  unfold hRowK
  refine congrArg _ (Finset.sum_congr rfl fun a _ => ?_)
  rw [flipLast, Function.update_of_ne (Fin.castSucc_lt_last a).ne]

end Defs

end TensorEngine.Soundness
