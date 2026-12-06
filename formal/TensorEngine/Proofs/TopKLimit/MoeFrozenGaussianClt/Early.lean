import Mathlib.Algebra.Order.Chebyshev
import TensorEngine.Proofs.TopKLimit.FreshReadoutClt
import TensorEngine.Proofs.CLT.VectorDelta
import TensorEngine.Proofs.Programs.Plumbing
import TensorEngine.Proofs.Programs.Tight
import TensorEngine.Proofs.Programs.Stability.Basic
import TensorEngine.Proofs.Programs.Stability.Tail

/-! Identification of the first two coarse keys. No conditioning on reaching a prefix: the
selected sets below are arbitrary *deterministic* sets, and can even be empty. We only compare
logits at order one; the comparison at time 1 need not be correct on the CLT scale. -/
open MeasureTheory ProbabilityTheory Filter Topology
noncomputable section

namespace TensorEngine.TopKLimit.B6

variable {T B N : ℕ}

private abbrev EIdx (T B N : ℕ) := Hist (T+1) B N × Fin (T+1) × Fin B × Fin N
private abbrev EarlyLaw (N : ℕ) := fun n => moeLaw N n
private abbrev key (act : ℝ → ℝ) (xs : Fin B → Fin 2 → ℝ) (b : Fin B) (e : Fin N)
    (n : ℕ) (θ : MoeW N n) := moeLogit act (1 / (n : ℝ)) θ (xs b) e

/-- Init member readout before gating (the scalar called r_e in moeDLogit). -/
def memberRead (act : ℝ → ℝ) (x : Fin 2 → ℝ) {n : ℕ} (θ : MoeW N n) (e : Fin N) :=
  (∑ i, wv θ i * moeU act θ x e i) / n

/-- Stream preactivation update profile with gate, loss derivative, data and dact(h1)
factored out. Both transposes use the corresponding *forward* matrix. -/
def expertBack (act dact : ℝ → ℝ) (x : Fin 2 → ℝ) {n : ℕ} (θ : MoeW N n) (e : Fin N) :=
  Ops.linearT (1 / Real.sqrt n) (wW θ e) fun j =>
    Ops.linearT (1 / Real.sqrt n) (wW2 θ e) (wv θ) j * dact (moeH2 act θ x e j)

/-- Initialization bounds sufficient for one-step comparison: these are ungated profiles, so
the bounds do not assert moments of reciprocals of random gate denominators. -/
structure InitBounds (act dact : ℝ → ℝ) (xs : Fin B → Fin 2 → ℝ) (N : ℕ) : Prop where
  pre (p : ℕ) (b : Fin B) : Programs.Tight (EarlyLaw N) fun n θ =>
    (∑ i, |moeH1 θ (xs b) i| ^ p) / n
  rowQ (p : ℕ) (e : Fin N) : Programs.Tight (EarlyLaw N) fun n θ =>
    (∑ i, |wQ θ e i| ^ p) / n
  back (p : ℕ) (b : Fin B) (e : Fin N) : Programs.Tight (EarlyLaw N) fun n θ =>
    (∑ i, |expertBack act dact (xs b) θ e i| ^ p) / n
  member (b : Fin B) (e : Fin N) : InProbTo (EarlyLaw N)
    (fun _ θ => memberRead act (xs b) θ e) 0
  router (b : Fin B) (e : Fin N) : InProbTo (EarlyLaw N) (key act xs b e) 0

open scoped ENNReal NNReal

section InitMoments

variable {Ω Ξ : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] [∀ n, MeasurableSpace (Ξ n)]
  {P : ∀ n, Measure (Ω n)} {R : ∀ n, Measure (Ξ n)} {I J : ℕ → Type*}

private def moment (p : ℕ) (x : ℝ) : ENNReal := ENNReal.ofReal ((x ^ 2) ^ p)

@[fun_prop] private lemma measurable_moment (p : ℕ) : Measurable (moment p) := by
  unfold moment
  fun_prop

private lemma moment_abs (p : ℕ) (x : ℝ) :
    moment p x = ENNReal.ofReal (|x| ^ (2 * p)) := by
  rw [moment, pow_mul, sq_abs]

/-- Uniform coordinate moments; the coordinates need not be independent. -/
private structure InitMoments (P : ∀ n, Measure (Ω n)) (X : ∀ n, Ω n → I n → ℝ) : Prop where
  meas : ∀ n i, Measurable (fun ω => X n ω i)
  bound : ∀ p, ∃ C : ℝ≥0, ∀ n, 0 < n → ∀ i, (∫⁻ ω, moment p (X n ω i) ∂P n) ≤ C

private lemma InitMoments.pull {X : ∀ n, Ω n → I n → ℝ} (h : InitMoments P X)
    (f : ∀ n, Ξ n → Ω n) (hf : ∀ n, MeasurePreserving (f n) (R n) (P n))
    (j : ∀ n, J n → I n) :
    InitMoments R (fun n ω i => X n (f n ω) (j n i)) := by
  refine ⟨fun n i => (h.meas n _).comp (hf n).measurable, ?_⟩
  intro p
  obtain ⟨C, hC⟩ := h.bound p
  refine ⟨C, fun n hn i => ?_⟩
  exact ((hf n).lintegral_comp ((measurable_moment p).comp (h.meas n (j n i)))).le.trans
    (hC n hn (j n i))

private lemma InitMoments.mul {X Y : ∀ n, Ω n → I n → ℝ}
    (hX : InitMoments P X) (hY : InitMoments P Y) :
    InitMoments P (fun n ω i => X n ω i * Y n ω i) := by
  refine ⟨fun n i => (hX.meas n i).mul (hY.meas n i), ?_⟩
  intro p
  obtain ⟨C, hC⟩ := hX.bound (p + p)
  obtain ⟨D, hD⟩ := hY.bound (p + p)
  refine ⟨C + D, fun n hn i => ?_⟩
  calc
    _ ≤ ∫⁻ ω, moment (p + p) (X n ω i) + moment (p + p) (Y n ω i) ∂P n := by
      apply lintegral_mono
      intro ω
      simp only [moment]
      rw [← ENNReal.ofReal_add (by positivity) (by positivity)]
      apply ENNReal.ofReal_le_ofReal
      rw [mul_pow, mul_pow, pow_add, pow_add]
      nlinarith [sq_nonneg ((X n ω i ^ 2) ^ p - (Y n ω i ^ 2) ^ p),
        sq_nonneg ((X n ω i ^ 2) ^ p), sq_nonneg ((Y n ω i ^ 2) ^ p)]
    _ ≤ _ := by
      have hm : Measurable (fun ω => moment (p + p) (X n ω i)) :=
        (measurable_moment _).comp (hX.meas n i)
      rw [lintegral_add_left hm (fun ω => moment (p + p) (Y n ω i)), ENNReal.coe_add]
      exact add_le_add (hC n hn i) (hD n hn i)

private lemma one_add_abs_pow_le (x : ℝ) (p : ℕ) :
    (1 + |x|) ^ p ≤ 2 ^ p * (1 + |x| ^ p) := by
  by_cases hx : |x| ≤ 1
  · have hb := pow_le_pow_left₀ (by positivity : 0 ≤ 1 + |x|) (show 1 + |x| ≤ 2 by linarith) p
    exact hb.trans (le_mul_of_one_le_right (by positivity) (le_add_of_nonneg_right (by positivity)))
  · have hb := pow_le_pow_left₀ (by positivity : 0 ≤ 1 + |x|)
      (show 1 + |x| ≤ 2 * |x| by linarith [lt_of_not_ge hx]) p
    rw [mul_pow] at hb
    exact hb.trans (mul_le_mul_of_nonneg_left (le_add_of_nonneg_left zero_le_one) (by positivity))

private lemma InitMoments.map [∀ n, IsProbabilityMeasure (P n)]
    {X : ∀ n, Ω n → I n → ℝ} (h : InitMoments P X) {g : ℝ → ℝ} (hg : Measurable g)
    {A : ℝ} (hA : 0 ≤ A) {r : ℕ} (hgrow : ∀ x, |g x| ≤ A * (1 + |x|) ^ r) :
    InitMoments P (fun n ω i => g (X n ω i)) := by
  refine ⟨fun n i => hg.comp (h.meas n i), ?_⟩
  intro p
  obtain ⟨C, hC⟩ := h.bound (r * p)
  let K : ℝ≥0 := (A ^ (2 * p) * 2 ^ (2 * (r * p))).toNNReal
  have hK : (K : ℝ) = A ^ (2 * p) * 2 ^ (2 * (r * p)) := Real.coe_toNNReal _ (by positivity)
  refine ⟨K * (1 + C), fun n hn i => ?_⟩
  calc
    _ ≤ ∫⁻ ω, (K : ENNReal) * (1 + moment (r * p) (X n ω i)) ∂P n := by
      apply lintegral_mono
      intro ω
      dsimp only
      rw [moment_abs, moment_abs, ← ENNReal.ofReal_one,
        ← ENNReal.ofReal_add zero_le_one (by positivity), ← ENNReal.ofReal_coe_nnreal,
        ← ENNReal.ofReal_mul K.coe_nonneg, hK]
      apply ENNReal.ofReal_le_ofReal
      refine (pow_le_pow_left₀ (abs_nonneg _) (hgrow _) _).trans ?_
      rw [mul_pow, ← pow_mul, show r * (2 * p) = 2 * (r * p) by ring, mul_assoc]
      exact mul_le_mul_of_nonneg_left (one_add_abs_pow_le _ _) (by positivity)
    _ ≤ _ := by
      have hm : Measurable (fun ω => 1 + moment (r * p) (X n ω i)) :=
        measurable_const.add ((measurable_moment _).comp (h.meas n i))
      rw [lintegral_const_mul _ hm, lintegral_add_left (f := fun _ => 1) measurable_const
        (fun ω => moment (r * p) (X n ω i)), lintegral_const]
      simp only [measure_univ, mul_one, ENNReal.coe_mul, ENNReal.coe_add, ENNReal.coe_one]
      exact mul_le_mul_right (add_le_add (le_refl 1) (hC n hn i)) _

private lemma c11_growth {g dg : ℝ → ℝ} (h : C11W g dg) :
    ∃ A : ℝ, 0 ≤ A ∧ ∃ r : ℕ, ∀ x, |g x| ≤ A * (1 + |x|) ^ r := by
  obtain ⟨hd, L, r, hL⟩ := h
  have hb (x : ℝ) : 1 ≤ 1 + |x| := le_add_of_nonneg_right (abs_nonneg _)
  have extend (x A : ℝ) (hA : 0 ≤ A) (p : ℕ) :
      A * (1 + |x|) ^ p * |x| ≤ A * (1 + |x|) ^ (p + 1) := by
    rw [pow_succ, ← mul_assoc]
    exact mul_le_mul_of_nonneg_left (by linarith) (by positivity)
  have hder (x : ℝ) : |dg x| ≤ (|L| + |dg 0|) * (1 + |x|) ^ (r + 1) := by
    have hh := hL x 0
    simp only [abs_zero, add_zero, sub_zero] at hh
    calc
      |dg x| ≤ |dg x - dg 0| + |dg 0| := by
        simpa only [sub_add_cancel] using abs_add_le (dg x - dg 0) (dg 0)
      _ ≤ |L| * (1 + |x|) ^ r * |x| + |dg 0| :=
        add_le_add (hh.trans (mul_le_mul_of_nonneg_right
          (mul_le_mul_of_nonneg_right (le_abs_self L) (by positivity)) (abs_nonneg _))) le_rfl
      _ ≤ _ := by
        rw [add_mul]
        exact add_le_add (extend x _ (abs_nonneg _) _)
          (le_mul_of_one_le_right (abs_nonneg _) (one_le_pow₀ (hb x)))
  refine ⟨|L| + |dg 0| + |g 0|, by positivity, r + 1 + 1, fun x => ?_⟩
  let D := (|L| + |dg 0|) * (1 + |x|) ^ (r + 1)
  have hx : x ∈ Set.Icc (-|x|) |x| := ⟨neg_abs_le x, le_abs_self x⟩
  have h0 : (0 : ℝ) ∈ Set.Icc (-|x|) |x| :=
    ⟨neg_nonpos.mpr (abs_nonneg _), abs_nonneg _⟩
  have hdiff := (convex_Icc (-|x|) |x|).norm_image_sub_le_of_norm_deriv_le
    (f := g) (C := D) (fun y _ => (hd y).differentiableAt) (fun y hy => by
      rw [(hd y).deriv, Real.norm_eq_abs]
      refine (hder y).trans (mul_le_mul_of_nonneg_left ?_ (by positivity))
      exact pow_le_pow_left₀ (by positivity) (add_le_add (le_refl 1) (abs_le.mpr hy)) _) h0 hx
  rw [Real.norm_eq_abs, Real.norm_eq_abs, sub_zero] at hdiff
  calc
    |g x| ≤ |g x - g 0| + |g 0| := by
      simpa only [sub_add_cancel] using abs_add_le (g x - g 0) (g 0)
    _ ≤ D * |x| + |g 0| := add_le_add hdiff le_rfl
    _ ≤ _ := by
      rw [add_mul]
      exact add_le_add (extend x _ (by positivity) _)
        (le_mul_of_one_le_right (abs_nonneg _) (one_le_pow₀ (hb x)))

private def stdMoment (p : ℕ) := ∫⁻ z, moment p z ∂gaussianReal 0 1

private lemma stdMoment_ne_top (p : ℕ) : stdMoment p ≠ ∞ := by
  simp_rw [stdMoment, moment_abs]
  rw [← ofReal_integral_eq_lintegral_ofReal (Limits.integrable_abs_pow_gaussian (2 * p) 1)
    (Eventually.of_forall fun _ => by positivity)]
  exact ENNReal.ofReal_ne_top

private lemma gaussian_moment (p : ℕ) (q : ℝ) (hq : 0 ≤ q) :
    ∫⁻ z, moment p z ∂gaussianReal 0 q.toNNReal = ENNReal.ofReal (q ^ p) * stdMoment p := by
  rw [Limits.gaussianReal_eq_map_sqrt, lintegral_map (measurable_moment p) (by fun_prop)]
  have hs : ((NNReal.sqrt q.toNNReal : ℝ) ^ 2) = q := by
    rw [Real.coe_sqrt, Real.sq_sqrt q.toNNReal.coe_nonneg, Real.coe_toNNReal _ hq]
  simp_rw [moment, mul_pow, hs, ENNReal.ofReal_mul (pow_nonneg hq p)]
  rw [lintegral_const_mul _ (by fun_prop)]
  rfl

private lemma row_moment {d : ℕ} (a : Fin d → ℝ) (k : ℝ) (p : ℕ) :
    ∫⁻ w, moment p ((∑ j, w j * a j) * k) ∂Programs.stdPi d =
      ENNReal.ofReal ((k ^ 2 * ∑ j, a j ^ 2) ^ p) * stdMoment p := by
  rw [← lintegral_map (measurable_moment p) (by fun_prop)]
  change (∫⁻ z, moment p z ∂(Measure.pi fun _ : Fin d => gaussianReal 0 1).map _) = _
  rw [Limits.map_row_gaussian]
  exact gaussian_moment _ _ (by positivity)

private lemma average_moment {n : ℕ} (hn : 0 < n) (a : Fin n → ℝ) (p : ℕ) :
    ENNReal.ofReal ((∑ j, a j ^ 2) / n) ^ p ≤ (∑ j, moment p (a j)) / (n : ENNReal) := by
  have hn' : (0 : ℝ) < n := Nat.cast_pos.mpr hn
  have h := Real.pow_arith_mean_le_arith_mean_pow Finset.univ (fun _ : Fin n => (n : ℝ)⁻¹)
    (fun j => a j ^ 2) (fun _ _ => by positivity) (by simp [hn'.ne']) (fun j _ => sq_nonneg (a j)) p
  rw [← Finset.mul_sum, ← Finset.mul_sum] at h
  simp only [← div_eq_inv_mul] at h
  have hs : ENNReal.ofReal (∑ j, (a j ^ 2) ^ p) = ∑ j, moment p (a j) :=
    ENNReal.ofReal_sum_of_nonneg fun _ _ => by positivity
  simpa only [ENNReal.ofReal_pow (by positivity : 0 ≤ (∑ j, a j ^ 2) / n),
    ENNReal.ofReal_div_of_pos hn', ENNReal.ofReal_natCast, hs] using ENNReal.ofReal_le_ofReal h

private lemma lintegral_average {n : ℕ} (hn : 0 < n) {A : Fin n → Ω n → ENNReal}
    (hA : ∀ j, Measurable (A j)) {C : ℝ≥0} (hC : ∀ j, (∫⁻ ω, A j ω ∂P n) ≤ C) :
    (∫⁻ ω, (∑ j, A j ω) / (n : ENNReal) ∂P n) ≤ C := by
  simp_rw [div_eq_mul_inv]
  rw [lintegral_mul_const _ (Finset.measurable_sum _ fun j _ => hA j),
    lintegral_finsetSum _ (fun j _ => hA j)]
  calc
    _ ≤ (∑ _ : Fin n, (C : ENNReal)) * (n : ENNReal)⁻¹ :=
      mul_le_mul_left (Finset.sum_le_sum fun j _ => hC j) _
    _ = _ := by
      simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      rw [mul_comm (n : ENNReal), mul_assoc,
        ENNReal.mul_inv_cancel (by exact_mod_cast hn.ne') (ENNReal.natCast_ne_top n), mul_one]

/-- Conditional row moments, with arbitrary dependence among the input coordinates. -/
private lemma InitMoments.linear [∀ n, IsProbabilityMeasure (R n)]
    {a : ∀ n, Ω n → I n × Fin n → ℝ} (ha : InitMoments P a)
    (row : ∀ n, I n → Ξ n → Fin n → ℝ)
    (hr : ∀ n i, MeasurePreserving (row n i) (R n) (Programs.stdPi n)) :
    InitMoments (fun n => (P n).prod (R n)) (fun n z i =>
      (∑ j, row n i z.2 j * a n z.1 (i, j)) * (1 / Real.sqrt n)) := by
  have hm (n : ℕ) (i : I n) : Measurable (fun z : Ω n × Ξ n =>
      (∑ j, row n i z.2 j * a n z.1 (i, j)) * (1 / Real.sqrt n)) :=
    (Finset.measurable_sum _ fun j _ =>
      ((measurable_pi_apply j).comp ((hr n i).measurable.comp measurable_snd)).mul
        ((ha.meas n (i, j)).comp measurable_fst)).mul_const _
  refine ⟨hm, fun p => ?_⟩
  obtain ⟨C, hC⟩ := ha.bound p
  let K := (stdMoment p).toNNReal
  have hK : (K : ENNReal) = stdMoment p := ENNReal.coe_toNNReal (stdMoment_ne_top p)
  refine ⟨C * K, fun n hn i => ?_⟩
  have hsec (ω : Ω n) :
      ∫⁻ w, moment p ((∑ j, row n i w j * a n ω (i, j)) * (1 / Real.sqrt n)) ∂R n =
        ENNReal.ofReal ((∑ j, a n ω (i, j) ^ 2) / n) ^ p * stdMoment p := by
    rw [(hr n i).lintegral_comp (show Measurable (fun w : Fin n → ℝ =>
      moment p ((∑ j, w j * a n ω (i, j)) * (1 / Real.sqrt n))) by fun_prop), row_moment,
      one_div, inv_pow, Real.sq_sqrt (Nat.cast_nonneg _), ← div_eq_inv_mul, ENNReal.ofReal_pow (by positivity)]
  have hmp : Measurable (fun z : Ω n × Ξ n =>
      moment p ((∑ j, row n i z.2 j * a n z.1 (i, j)) * (1 / Real.sqrt n))) :=
    (measurable_moment p).comp (hm n i)
  rw [lintegral_prod _ hmp.aemeasurable]
  simp_rw [hsec]
  calc
    _ ≤ ∫⁻ ω, ((∑ j, moment p (a n ω (i, j))) / (n : ENNReal)) * stdMoment p ∂P n :=
      lintegral_mono fun ω => mul_le_mul_left (average_moment hn _ p) _
    _ ≤ _ := by
      have hma : Measurable (fun ω => (∑ j, moment p (a n ω (i, j))) / (n : ENNReal)) :=
        (Finset.measurable_sum _ fun j _ => (measurable_moment p).comp (ha.meas n (i, j))).div_const _
      rw [lintegral_mul_const _ hma, ENNReal.coe_mul, hK]
      exact mul_le_mul_left (lintegral_average hn
        (fun j => (measurable_moment p).comp (ha.meas n (i, j))) (fun j => hC n hn (i, j))) _

end InitMoments

section InitTails

variable {Ω Ξ : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] [∀ n, MeasurableSpace (Ξ n)]
  {P : ∀ n, Measure (Ω n)} {R : ∀ n, Measure (Ξ n)} {I J : ℕ → Type*}

private lemma InitMoments.reindex {X : ∀ n, Ω n → I n → ℝ} (h : InitMoments P X)
    (j : ∀ n, J n → I n) :
    InitMoments P (fun n ω i => X n ω (j n i)) :=
  h.pull (fun _ => id) (fun _ => MeasurePreserving.id _) j

private lemma InitMoments.fst [∀ n, IsProbabilityMeasure (R n)]
    {X : ∀ n, Ω n → I n → ℝ} (h : InitMoments P X) :
    InitMoments (fun n => (P n).prod (R n)) (fun n ω i => X n ω.1 i) :=
  h.pull (fun _ => Prod.fst) (fun _ => measurePreserving_fst) (fun _ => id)

private lemma InitMoments.gaussian {X : ∀ n, Ω n → I n → ℝ} {q : ℝ} (hq : 0 ≤ q)
    (h : ∀ n i, MeasurePreserving (fun ω => X n ω i) (P n) (gaussianReal 0 q.toNNReal)) :
    InitMoments P X := by
  refine ⟨fun n i => (h n i).measurable, fun p => ?_⟩
  let C := ENNReal.ofReal (q ^ p) * stdMoment p
  have hC : C ≠ ∞ := ENNReal.mul_ne_top ENNReal.ofReal_ne_top (stdMoment_ne_top p)
  refine ⟨C.toNNReal, fun n _ i => ?_⟩
  rw [(h n i).lintegral_comp (measurable_moment p), gaussian_moment p q hq, ENNReal.coe_toNNReal hC]

private lemma tail_of_lintegral {n : ℕ} {Y : Ω n → ℝ} (hY : Measurable Y)
    {K : ℝ} (hK : 0 < K) {C : ℝ≥0}
    (hC : (∫⁻ ω, ENNReal.ofReal (Y ω) ∂P n) ≤ C) :
    P n {ω | K ≤ Y ω} ≤ ENNReal.ofReal ((C : ℝ) / K) := by
  have hT := meas_ge_le_lintegral_div (hY.ennreal_ofReal.aemeasurable (μ := P n))
    (ENNReal.ofReal_ne_zero_iff.mpr hK) ENNReal.ofReal_ne_top
  rw [ENNReal.ofReal_div_of_pos hK, ENNReal.ofReal_coe_nnreal]
  refine (measure_mono (t := {ω | ENNReal.ofReal K ≤ ENNReal.ofReal (Y ω)})
    fun ω hω => ENNReal.ofReal_le_ofReal hω).trans (hT.trans ?_)
  exact ENNReal.div_le_div_right hC _

private lemma InitMoments.tight [∀ n, IsProbabilityMeasure (P n)]
    {X : ∀ n, Ω n → Fin n → ℝ} (h : InitMoments P X) (p : ℕ) :
    Programs.Tight P (fun n ω => (∑ j, |X n ω j| ^ p) / n) := by
  apply Programs.tight_of_tail
  intro ε hε
  obtain ⟨C, hC⟩ := h.bound p
  let K := ((1 + C : ℝ≥0) : ℝ) / ε
  have hK : 0 < K := by positivity
  refine ⟨K, (eventually_gt_atTop 0).mono fun n hn => ?_⟩
  let Y := fun ω => (∑ j, |X n ω j| ^ p) / (n : ℝ)
  have hY : Measurable Y := (Finset.measurable_sum _ fun j _ => (h.meas n j).abs.pow_const _).div_const _
  have hYb : (∫⁻ ω, ENNReal.ofReal (Y ω) ∂P n) ≤ (↑(1 + C) : ENNReal) := by
    refine le_trans (lintegral_mono (g := fun ω =>
      (∑ j, (1 + moment p (X n ω j))) / (n : ENNReal)) fun ω => ?_) ?_
    · have hn' : 0 < (n : ℝ) := Nat.cast_pos.mpr hn
      dsimp [Y]
      rw [ENNReal.ofReal_div_of_pos hn', ENNReal.ofReal_natCast,
        ENNReal.ofReal_sum_of_nonneg (fun _ _ => by positivity)]
      gcongr with j _
      rw [moment_abs, ← ENNReal.ofReal_one, ← ENNReal.ofReal_add zero_le_one (by positivity)]
      apply ENNReal.ofReal_le_ofReal
      by_cases hj : |X n ω j| ≤ 1
      · have hb := pow_le_pow_left₀ (abs_nonneg _) hj p
        simp only [one_pow] at hb
        linarith [pow_nonneg (abs_nonneg (X n ω j)) (2 * p)]
      · have hb := pow_le_pow_right₀ (le_of_not_ge hj) (show p ≤ 2 * p by omega)
        linarith
    · refine lintegral_average hn (fun j =>
        measurable_const.add ((measurable_moment p).comp (h.meas n j))) (fun j => ?_)
      change (∫⁻ ω, 1 + moment p (X n ω j) ∂P n) ≤ _
      rw [lintegral_add_left (f := fun _ => 1) measurable_const (fun ω => moment p (X n ω j)),
        lintegral_const, measure_univ, mul_one, ENNReal.coe_add, ENNReal.coe_one]
      exact add_le_add (le_refl 1) (hC n hn j)
  refine (measure_mono (t := {ω | K ≤ Y ω}) fun ω (hω : K < Y ω) => show K ≤ Y ω from hω.le).trans
    ((tail_of_lintegral hY hK hYb).trans ?_)
  have hpos : 0 < 1 + (C : ℝ) := by positivity
  apply ENNReal.ofReal_le_ofReal
  dsimp [K]
  rw [div_div_eq_mul_div, mul_div_cancel_left₀ ε hpos.ne']

/-- A normalized readout with bounded second moment vanishes at the coarser scale. -/
private lemma InitMoments.small {X : ∀ n, Ω n → Unit → ℝ} (h : InitMoments P X) :
    InProbTo P (fun n ω => X n ω () / Real.sqrt n) 0 := by
  obtain ⟨C, hC⟩ := h.bound 1
  intro ε hε
  have hlim : Tendsto (fun n : ℕ => ENNReal.ofReal (((C : ℝ) / ε ^ 2) / n)) atTop (𝓝 0) := by
    simpa using ENNReal.tendsto_ofReal
      (tendsto_const_div_atTop_nhds_zero_nat ((C : ℝ) / ε ^ 2))
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hlim
    (Eventually.of_forall fun _ => bot_le) ((eventually_gt_atTop 0).mono fun n hn => ?_)
  have hn' : 0 < (n : ℝ) := Nat.cast_pos.mpr hn
  have hs : 0 < Real.sqrt n := Real.sqrt_pos.2 hn'
  have hT := tail_of_lintegral (P := P) ((h.meas n ()).pow_const 2)
    (show 0 < ε ^ 2 * (n : ℝ) by positivity)
    (show (∫⁻ ω, ENNReal.ofReal (X n ω () ^ 2) ∂P n) ≤ C by
      simpa only [moment, pow_one] using hC n hn ())
  rw [← div_div] at hT
  refine (measure_mono (t := {ω | ε ^ 2 * (n : ℝ) ≤ X n ω () ^ 2}) fun ω hω => ?_).trans hT
  have hh : ε * Real.sqrt n ≤ |X n ω ()| := by
    simpa only [sub_zero, abs_div, abs_of_pos hs, le_div_iff₀ hs] using (show ε ≤ |X n ω () / Real.sqrt n - 0| from hω)
  have hb := pow_le_pow_left₀ (by positivity : 0 ≤ ε * Real.sqrt n) hh 2
  rwa [mul_pow, Real.sq_sqrt hn'.le, sq_abs] at hb

end InitTails

private abbrev initU (n : ℕ) := Limits.weightLaw n 2
private abbrev initQ (N n : ℕ) := Limits.weightLaw N n
private abbrev initW (N n : ℕ) := Measure.pi fun _ : Fin N => Limits.weightLaw n n
private abbrev initP1 (N n : ℕ) := (initU n).prod (initQ N n)
private abbrev initP2 (N n : ℕ) := (initP1 N n).prod (initW N n)
private abbrev initP3 (N n : ℕ) := (initP2 N n).prod (initW N n)
private abbrev initP4 (N n : ℕ) := (initP3 N n).prod (Programs.stdPi n)

private lemma init_assoc (N n : ℕ) :
    MeasurePreserving (fun θ : MoeW N n => ((((θ.1, θ.2.1), θ.2.2.1), θ.2.2.2.1), θ.2.2.2.2))
      (moeLaw N n) (initP4 N n) := by
  have h1 := (measurePreserving_prodAssoc (initU n) (initQ N n)
    ((initW N n).prod ((initW N n).prod (Programs.stdPi n)))).symm MeasurableEquiv.prodAssoc
  have h2 := (measurePreserving_prodAssoc (initP1 N n) (initW N n)
    ((initW N n).prod (Programs.stdPi n))).symm MeasurableEquiv.prodAssoc
  have h3 := (measurePreserving_prodAssoc (initP2 N n) (initW N n)
    (Programs.stdPi n)).symm MeasurableEquiv.prodAssoc
  exact h3.comp (h2.comp h1)

private lemma weight_row {m n : ℕ} (i : Fin m) :
    MeasurePreserving (fun w : Fin m → Fin n → ℝ => w i)
      (Limits.weightLaw m n) (Programs.stdPi n) :=
  measurePreserving_eval _ i

private lemma expert_row {N n : ℕ} (e : Fin N) (i : Fin n) :
    MeasurePreserving (fun w : Fin N → Fin n → Fin n → ℝ => w e i)
      (initW N n) (Programs.stdPi n) :=
  (weight_row i).comp (measurePreserving_eval _ e)

private lemma init_pre (x : Fin 2 → ℝ) :
    InitMoments initU (fun n (w : Fin n → Fin 2 → ℝ) i => Ops.linear 1 w x i) := by
  apply InitMoments.gaussian (q := ∑ j, x j ^ 2) (by positivity)
  intro n i
  have h : MeasurePreserving (fun w : Fin 2 → ℝ => (∑ j, w j * x j) * 1)
      (Programs.stdPi 2) (gaussianReal 0 (∑ j, x j ^ 2).toNNReal) :=
    ⟨by fun_prop, by simpa only [Programs.stdPi, one_pow, one_mul] using Limits.map_row_gaussian 1 x⟩
  simpa only [Ops.linear_apply, Function.comp_def] using h.comp (weight_row i)

private lemma init_stream {act : ℝ → ℝ} (ha : Measurable act)
    {A : ℝ} (hA : 0 ≤ A) {r : ℕ} (hgrow : ∀ x, |act x| ≤ A * (1 + |x|) ^ r)
    (x : Fin 2 → ℝ) :
    InitMoments initU (fun _ w i => act (Ops.linear 1 w x i)) :=
  (init_pre x).map ha hA hgrow

private lemma init_expert {act dact ddact : ℝ → ℝ} (ha : C11W act dact) (hd : C11W dact ddact)
    (x : Fin 2 → ℝ) (e : Fin N) :
    InitMoments (EarlyLaw N) (fun _ θ i => expertBack act dact x θ e i) ∧
      InProbTo (EarlyLaw N) (fun _ θ => memberRead act x θ e) 0 := by
  obtain ⟨A, hA, r, hgrow⟩ := c11_growth ha
  obtain ⟨D, hD, s, hgrow'⟩ := c11_growth hd
  have hm : Measurable act := (continuous_iff_continuousAt.mpr fun x => (ha.1 x).continuousAt).measurable
  have hm' : Measurable dact := (continuous_iff_continuousAt.mpr fun x => (hd.1 x).continuousAt).measurable
  have h : InitMoments (initP1 N) (fun _ w i => act (Ops.linear 1 w.1 x i)) :=
    (init_stream hm hA hgrow x).fst
  have h2 : InitMoments (initP2 N) (fun n w i =>
      Ops.linear (1 / Real.sqrt n) (w.2 e) (fun j => act (Ops.linear 1 w.1.1 x j)) i) := by
    simpa only [Ops.linear_apply] using
      (h.reindex (fun n (i : Fin n × Fin n) => i.2)).linear (R := initW N)
        (fun _ i w => w e i) (fun _ i => expert_row e i)
  have wcoord : InitMoments (initP2 N) (fun n w (ij : Fin n × Fin n) => w.2 e ij.2 ij.1) := by
    apply InitMoments.gaussian (q := 1) zero_le_one
    intro n ij
    simp only [Real.toNNReal_one]
    exact ((measurePreserving_eval (fun _ : Fin n => gaussianReal 0 1) ij.1).comp
      (expert_row e ij.2)).comp measurePreserving_snd
  have coeff := wcoord.mul ((h2.map hm' hD hgrow').reindex
    (fun n (ij : Fin n × Fin n) => ij.2))
  -- Move the outer transpose onto the coefficients before applying the fresh W2 rows.
  have proj := (coeff.reindex (fun n (ikj : (Fin n × Fin n) × Fin n) => (ikj.1.1, ikj.2))).linear (R := initW N)
    (fun _ ik w => w e ik.2) (fun _ ik => expert_row e ik.2)
  have back := proj.linear (fun _ _ v => v) (fun n _ => MeasurePreserving.id (Programs.stdPi n))
  have u := ((h2.map hm hA hgrow).reindex (fun n (ij : Fin n × Fin n) => ij.2)).linear (R := initW N)
    (fun _ i w => w e i) (fun _ i => expert_row e i)
  have read := (u.reindex (fun n (ij : Unit × Fin n) => ij.2)).linear
    (fun _ _ v => v) (fun n _ => MeasurePreserving.id (Programs.stdPi n))
  constructor
  · have hb := back.pull _ (init_assoc N) (fun _ => id)
    convert hb using 1
    funext n θ i
    simp only [expertBack, Ops.linearT_apply, moeH2, wW, wW2, wv]
    congr 1
    simp only [Finset.mul_sum, Finset.sum_mul]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun k _ => by
      have hH : moeH act θ x = fun l => act (Ops.linear 1 θ.1 x l) := rfl
      simp only [id_eq, hH]
      ring
  · have hr := (read.pull _ (init_assoc N) (fun _ => id)).small
    convert hr using 1
    funext n θ
    simp only [memberRead, moeU, moeH2, moeH, moeH1, wU, wW, wW2, wv, Ops.linear_apply]
    rw [one_div, ← div_eq_mul_inv, div_div, Real.mul_self_sqrt (Nat.cast_nonneg _)]

private lemma init_router {act dact : ℝ → ℝ} (ha : C11W act dact)
    (xs : Fin B → Fin 2 → ℝ) (b : Fin B) (e : Fin N) :
    InProbTo (EarlyLaw N) (key act xs b e) 0 := by
  obtain ⟨A, hA, r, hgrow⟩ := c11_growth ha
  have hm : Measurable act := (continuous_iff_continuousAt.mpr fun x => (ha.1 x).continuousAt).measurable
  have h := ((init_stream hm hA hgrow (xs b)).reindex (fun n (ij : Unit × Fin n) => ij.2)).linear (R := initQ N)
    (fun _ _ w => w e) (fun _ _ => weight_row e)
  have hp (n : ℕ) : MeasurePreserving (fun θ : MoeW N n => (θ.1, θ.2.1))
      (moeLaw N n) (initP1 N n) :=
    measurePreserving_fst.comp (measurePreserving_fst.comp (measurePreserving_fst.comp (init_assoc N n)))
  have hr := (h.pull _ hp (fun _ => id)).small
  convert hr using 1
  funext n θ
  simp only [key, moeLogit, wQ, moeH, moeH1, wU]
  rw [mul_comm (1 / (n : ℝ)), ← div_eq_mul_one_div, ← div_eq_mul_one_div, div_div,
    Real.mul_self_sqrt (Nat.cast_nonneg _)]

/-- All fixed initialization moments are bounded, including for the reused transpose.
The scalar reads vanish because their independent Gaussian rows use an extra width scaling. -/
theorem init_bounds {act dact ddact : ℝ → ℝ} (ha : C11W act dact) (hd : C11W dact ddact)
    (xs : Fin B → Fin 2 → ℝ) : InitBounds act dact xs N := by
  let _ (n : ℕ) : IsProbabilityMeasure (moeLaw N n) := by
    unfold moeLaw
    infer_instance
  constructor
  · intro p b
    have hu (n : ℕ) : MeasurePreserving (fun θ : MoeW N n => θ.1) (moeLaw N n) (initU n) :=
      measurePreserving_fst
    exact ((init_pre (xs b)).pull _ hu (fun _ => id)).tight p
  · intro p e
    have hQ : InitMoments (EarlyLaw N) (fun _ θ i => wQ θ e i) := by
      apply InitMoments.gaussian (q := 1) zero_le_one
      intro n i
      simp only [Real.toNNReal_one]
      exact ((measurePreserving_eval (fun _ : Fin n => gaussianReal 0 1) i).comp
        (weight_row e)).comp (measurePreserving_fst.comp measurePreserving_snd)
    exact hQ.tight p
  · exact fun p b e => (init_expert ha hd (xs b) e).1.tight p
  · exact fun b e => (init_expert ha hd (xs b) e).2
  · exact init_router ha xs

variable {act dact ddact φ dφ ddφ : ℝ → ℝ} {η : ℝ}
  {dl ddl : Fin B → ℝ → ℝ} {xs : Fin B → Fin 2 → ℝ}

/-- Coefficients in the two terms of the stream backward pass (at n cR = 1). -/
def FirstCoeffs (act φ dφ : ℝ → ℝ) (dl : Fin B → ℝ → ℝ) (xs : Fin B → Fin 2 → ℝ)
    (S : Fin B → Finset (Fin N)) : Prop :=
  ∀ b e,
    InProbTo (EarlyLaw N) (fun n θ =>
      dl b (moeOut act φ (1 / (n : ℝ)) (S b) θ (xs b)) *
        moeDLogit act φ dφ (1 / (n : ℝ)) (S b) θ (xs b) e) 0 ∧
    InProbTo (EarlyLaw N) (fun n θ =>
      dl b (moeOut act φ (1 / (n : ℝ)) (S b) θ (xs b)) *
        moeGate act φ (1 / (n : ℝ)) (S b) θ (xs b) e)
      (if e ∈ S b then dl b 0 / (S b).card else 0)

private lemma moeOut_eq_sum_memberRead {n : ℕ} (S : Finset (Fin N)) (θ : MoeW N n)
    (x : Fin 2 → ℝ) :
    moeOut act φ (1 / (n : ℝ)) S θ x =
      ∑ e ∈ S, moeGate act φ (1 / (n : ℝ)) S θ x e * memberRead act x θ e := by
  simp only [moeOut, moeY, Ops.linear_apply, memberRead, Finset.mul_sum, div_eq_mul_inv, one_mul]
  rw [Finset.sum_comm, Finset.sum_mul]
  exact Finset.sum_congr rfl fun e _ => by
    rw [Finset.sum_mul, Finset.sum_mul, Finset.mul_sum]
    exact Finset.sum_congr rfl fun i _ => by ring

/-- P420 astra §2, freeze the step-0 coefficients (S; P422 scalar localization).
Every r and logit vanishes; on a nonempty set D → |S|φ(0) > 0. Off S both terms are zero. -/
theorem coeffs_at_zero (hs : MoeSmooth act dact ddact φ dφ ddφ) (hl : ∀ b, C11W (dl b) (ddl b))
    (h : InitBounds act dact xs N) (S : Fin B → Finset (Fin N)) : FirstCoeffs act φ dφ dl xs S := by
  intro b e
  let ψ := key (N := N) act xs b
  let r (j : Fin N) (n : ℕ) (θ : MoeW N n) := memberRead act (xs b) θ j
  let g (j : Fin N) (n : ℕ) (θ : MoeW N n) :=
    moeGate act φ (1 / (n : ℝ)) (S b) θ (xs b) j
  let D (n : ℕ) (θ : MoeW N n) := ∑ j ∈ S b, φ (ψ j n θ)
  let d : ℝ := ((S b).card : ℝ)
  have hD : Programs.CvP (EarlyLaw N) D (d * φ 0) := by
    simpa [D, d] using Programs.CvP.finset_sum (S b) (fun j _ =>
      (show Programs.CvP (EarlyLaw N) (ψ j) 0 from h.router b j).comp φ
        (hs.φ_c11.1 0).continuousAt)
  by_cases he : e ∈ S b
  · have hd : d ≠ 0 := by
      dsimp [d]
      exact_mod_cast (Finset.card_pos.mpr ⟨e, he⟩).ne'
    have hden := mul_ne_zero hd (hs.φ_pos 0).ne'
    have hg (j : Fin N) (hj : j ∈ S b) : Programs.CvP (EarlyLaw N) (g j) (1 / d) := by
      have hφ := (show Programs.CvP (EarlyLaw N) (ψ j) 0 from h.router b j).comp φ
        (hs.φ_c11.1 0).continuousAt
      have hh := hφ.div hD hden
      have hlim : φ 0 / (d * φ 0) = 1 / d := by
        field_simp [hd, (hs.φ_pos 0).ne']
      simpa only [g, moeGate, ite_eq_left hj, ← hlim] using hh
    have hr (j : Fin N) : Programs.CvP (EarlyLaw N) (r j) 0 := h.member b j
    have ho : Programs.CvP (EarlyLaw N) (fun n θ =>
        moeOut act φ (1 / (n : ℝ)) (S b) θ (xs b)) 0 := by
      simpa only [moeOut_eq_sum_memberRead, g, r, mul_zero, Finset.sum_const_zero] using
        Programs.CvP.finset_sum (S b) (fun j hj => (hg j hj).mul (hr j))
    have hχ := ho.comp (dl b) ((hl b).1 0).continuousAt
    have hder := (show Programs.CvP (EarlyLaw N) (ψ e) 0 from h.router b e).comp dφ
      (hs.dφ_c11.1 0).continuousAt
    have hδ := (hder.div hD hden).mul ((hr e).sub ho)
    have hread (n : ℕ) (θ : MoeW N n) (j : Fin N) :
        (1 / (n : ℝ)) * ∑ i, wv θ i * moeU act θ (xs b) j i = r j n θ := by
      simp only [r, memberRead, div_eq_inv_mul, mul_one]
    constructor
    · change Programs.CvP _ _ _
      simpa only [moeDLogit, ite_eq_left he, hread, moeOut_eq_sum_memberRead, g, ψ, key, D,
        sub_zero, mul_zero] using hχ.mul hδ
    · change Programs.CvP _ _ _
      simpa only [ite_eq_left he, g, ← div_eq_mul_one_div, d] using hχ.mul (hg e he)
  · constructor
    · change Programs.CvP _ _ _
      simpa only [moeDLogit, ite_eq_right he, mul_zero] using
        Programs.CvP.const (μ := EarlyLaw N) 0
    · change Programs.CvP _ _ _
      simpa only [moeGate, ite_eq_right he, mul_zero] using
        Programs.CvP.const (μ := EarlyLaw N) 0

/-- The gate-independent comparison stream: throw out Q, take score identically 1 and
score derivative zero, and clamp the loss derivative at f=0 before making the first step. -/
def ungatedH (act dact : ℝ → ℝ) (η : ℝ) (dl : Fin B → ℝ → ℝ) (xs : Fin B → Fin 2 → ℝ)
    (S : Fin B → Finset (Fin N)) (b : Fin B) (n : ℕ) (θ : MoeW N n) :=
  let θ₀ : MoeW N n := (wU θ, 0, wW θ, wW2 θ, wv θ)
  moeH act (moeSgdStep act dact (fun _ => 1) (fun _ => 0) (1 / (n : ℝ))
    η (fun c _ => dl c 0) xs S θ₀) (xs b)

def proxyRead (act dact : ℝ → ℝ) (η : ℝ) (dl : Fin B → ℝ → ℝ) (xs : Fin B → Fin 2 → ℝ)
    (S : Fin B → Finset (Fin N)) (b : Fin B) (e : Fin N) (n : ℕ) (θ : MoeW N n) :=
  (∑ i, wQ θ e i * ungatedH act dact η dl xs S b n θ i) / n

/-- The gate and loss derivative factor out of both expert transposes. -/
private theorem expertBack_scaled {n : ℕ} (c : ℝ) (θ : MoeW N n) (S : Finset (Fin N))
    (x : Fin 2 → ℝ) (χ : ℝ) (e : Fin N) (i : Fin n) :
    Ops.linearT (1 / Real.sqrt n) (wW θ e) (moeDelta2 act dact φ c S θ x χ e) i =
      (χ * moeGate act φ c S θ x e) * expertBack act dact x θ e i := by
  have hδ : moeDelta2 act dact φ c S θ x χ e = fun j =>
      (χ * moeGate act φ c S θ x e) *
        (Ops.linearT (1 / Real.sqrt n) (wW2 θ e) (wv θ) j * dact (moeH2 act θ x e j)) := by
    funext j
    rw [moeDelta2, Ops.linearT_smul, mul_assoc]
  rw [hδ, Ops.linearT_smul, expertBack]

/-- P420 astra §2, unroll the first batch step (S; SGD only).
The expert profile carries χg and the router profile χD. The factor n in the step
cancels the readout scale; θ, including the matrices in expertBack, is pre-update. -/
theorem first_profiles {n : ℕ} (hn : 0 < n) (θ : MoeW N n) (S : Fin B → Finset (Fin N))
    (x : Fin 2 → ℝ) :
    let c := 1 / (n : ℝ)
    let θ' := moeSgdStep act dact φ dφ c η dl xs S θ
    let χ := fun b => dl b (moeOut act φ c (S b) θ (xs b))
    let α := fun b e => χ b * moeDLogit act φ dφ c (S b) θ (xs b) e
    let β := fun b e => χ b * moeGate act φ c (S b) θ (xs b) e
    (∀ i, moeH1 θ' x i = moeH1 θ x i - η * ∑ b,
        ((∑ l, xs b l * x l) * dact (moeH1 θ (xs b) i) *
         ∑ e, (α b e * wQ θ e i + β b e * expertBack act dact (xs b) θ e i))) ∧
    (∀ e i, wQ θ' e i = wQ θ e i - η * ∑ b, α b e * moeH act θ (xs b) i) := by
  intro c θ' χ α β
  have hnR : (n : ℝ) ≠ 0 := by
    exact_mod_cast (Nat.ne_of_gt hn)
  have hc : (n : ℝ) * c = 1 := by
    dsimp [c]
    rw [one_div, mul_inv_cancel₀ hnR]
  let profile (b : Fin B) (i : Fin n) :=
    ∑ e, (α b e * wQ θ e i + β b e * expertBack act dact (xs b) θ e i)
  have hδ (b : Fin B) (i : Fin n) :
      moeDeltaH act dact φ dφ c (S b) θ (xs b) (χ b) i = profile b i := by
    simp only [moeDeltaH, hc, one_mul, expertBack_scaled, profile, α, β]
  have hU (i : Fin n) (l : Fin 2) :
      wU θ' i l = wU θ i l - η * ∑ b,
        profile b i * dact (moeH1 θ (xs b) i) * xs b l := by
    change wU θ i l - η * n * (∑ b,
      moeDeltaH act dact φ dφ c (S b) θ (xs b) (χ b) i *
        dact (moeH1 θ (xs b) i) * xs b l / n) = _
    rw [mul_assoc, Finset.mul_sum]
    apply congrArg (fun z : ℝ => wU θ i l - η * z)
    apply Finset.sum_congr rfl
    intro b _
    rw [hδ, ← mul_div_assoc, mul_comm (n : ℝ), mul_div_cancel_right₀ _ hnR]
  constructor
  · intro i
    change moeH1 θ' x i = moeH1 θ x i - η * ∑ b,
      (∑ l, xs b l * x l) * dact (moeH1 θ (xs b) i) * profile b i
    simp only [moeH1, Ops.linear_apply, mul_one, hU, sub_mul, Finset.sum_sub_distrib]
    apply congrArg (fun z : ℝ => (∑ l, wU θ i l * x l) - z)
    simp only [Finset.mul_sum, Finset.sum_mul]
    rw [Finset.sum_comm]
    apply Finset.sum_congr rfl
    intro b _
    apply Finset.sum_congr rfl
    intro l _
    ring
  · intro e i
    change wQ θ e i - η * n * (∑ b, α b e * c * moeH act θ (xs b) i) = _
    rw [mul_assoc, Finset.mul_sum]
    apply congrArg (fun z : ℝ => wQ θ e i - η * z)
    apply Finset.sum_congr rfl
    intro b _
    rw [← mul_assoc, mul_left_comm (n : ℝ), hc, mul_one]

/-- A polynomial derivative bound gives a polynomially weighted mean-value bound. -/
private theorem activation_diff_bound (ha : C11W act dact) :
    ∃ C : ℝ, 0 ≤ C ∧ ∃ p : ℕ, ∀ x y,
      |act x - act y| ≤ C * (1 + |x| + |y|) ^ p * |x - y| := by
  obtain ⟨L, p, hL⟩ := ha.2
  refine ⟨|dact 0| + |L|, by positivity, p + 1, fun x y => ?_⟩
  let R := |x| + |y|
  have hx : x ∈ Set.Icc (-R) R := by
    apply abs_le.mp
    dsimp [R]
    linarith [abs_nonneg y]
  have hy : y ∈ Set.Icc (-R) R := by
    apply abs_le.mp
    dsimp [R]
    linarith [abs_nonneg x]
  have hder (z : ℝ) (hz : z ∈ Set.Icc (-R) R) :
      ‖deriv act z‖ ≤ (|dact 0| + |L|) * (1 + R) ^ (p + 1) := by
    have hz' : |z| ≤ R := abs_le.mpr hz
    have hR : 0 ≤ R := by
      dsimp [R]
      positivity
    rw [(ha.1 z).deriv, Real.norm_eq_abs]
    have h := abs_add_le (dact z - dact 0) (dact 0)
    rw [sub_add_cancel] at h
    have hstep : |dact z - dact 0| ≤ |L| * (1 + R) ^ p * (1 + R) := by
      refine (hL z 0).trans ?_
      simp only [abs_zero, add_zero, sub_zero]
      gcongr
      · exact le_abs_self L
      · linarith
    have hpow : 1 ≤ (1 + R) ^ (p + 1) := one_le_pow₀ (by linarith)
    rw [pow_succ] at hpow ⊢
    calc
      _ ≤ |L| * (1 + R) ^ p * (1 + R) + |dact 0| := h.trans (add_le_add_left hstep _)
      _ ≤ _ := by
        rw [add_mul]
        nlinarith [mul_le_mul_of_nonneg_left hpow (abs_nonneg (dact 0))]
  simpa only [Real.norm_eq_abs, R, add_assoc] using
    (convex_Icc (-R) R).norm_image_sub_le_of_norm_deriv_le
      (fun z _ => (ha.1 z).differentiableAt) hder hy hx

/-- Jensen on the finite profile index, with a constant profile for the unit term. -/
private theorem tight_profile_envelope {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    {P : ∀ n, Measure (Ω n)} {I : Type*} [Fintype I] (v : I → ∀ n, Ω n → Fin n → ℝ)
    (q : ℕ) (hv : ∀ j, Programs.Tight P fun n ω => (∑ i, |v j n ω i| ^ (q + 1)) / n) :
    Programs.Tight P fun n ω => (∑ i, (1 + ∑ j, |v j n ω i|) ^ (q + 1)) / n := by
  classical
  let K : ℝ := (Fintype.card (Option I) : ℝ) ^ q
  refine Programs.Tight.mono (Y' := fun n ω => K * (1 + ∑ j, (∑ i, |v j n ω i| ^ (q + 1)) / n))
    (Eventually.of_forall fun n ω => ?_) ?_
  · have h (i : Fin n) : (1 + ∑ j, |v j n ω i|) ^ (q + 1) ≤
        K * (1 + ∑ j, |v j n ω i| ^ (q + 1)) := by
      let f : Option I → ℝ := fun o => o.elim 1 (fun j => |v j n ω i|)
      have hf (j : Option I) : 0 ≤ f j := by
        cases j with
        | none => exact zero_le_one
        | some j => exact abs_nonneg _
      simpa [K, f, Fintype.sum_option] using
        (pow_sum_le_card_mul_sum_pow (s := Finset.univ) (f := f) (fun j _ => hf j) q)
    refine (div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => h i) (Nat.cast_nonneg n)).trans ?_
    rw [← Finset.mul_sum, mul_div_assoc, Finset.sum_add_distrib, Finset.sum_comm (s := Finset.univ)]
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one,
      add_div, Finset.sum_div]
    gcongr
    exact div_self_le_one _
  · exact ((Programs.tight_const 1).add (Programs.Tight.sum Finset.univ fun j _ => hv j)).const_mul
      (by
        dsimp [K]
        positivity)

/-- Bound a finite linear combination by the coefficient and profile absolute sums. -/
private theorem abs_profile_sum_le {I : Type*} [Fintype I] (a w : I → ℝ) :
    |∑ j, a j * w j| ≤ (∑ j, |a j|) * (1 + ∑ j, |w j|) := by
  calc
    _ ≤ ∑ j, |a j * w j| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ j, |a j| * (1 + ∑ k, |w k|) := by
      apply Finset.sum_le_sum
      intro j _
      rw [abs_mul]
      refine mul_le_mul_of_nonneg_left ?_ (abs_nonneg _)
      have := Finset.single_le_sum (f := fun k => |w k|) (fun k _ => abs_nonneg _) (Finset.mem_univ j)
      linarith
    _ = _ := by rw [Finset.sum_mul]

/-- P420 astra §2, coarse scalar restoration (M; P422 scalar localization).
In a finite linear combination of profiles with tight empirical moments, one can freeze the
scalar coefficients before applying the activation in mean square. No independence is assumed. -/
theorem mixture_stability {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] (P : ∀ n, Measure (Ω n))
    {I : Type*} [Fintype I] (v : I → ∀ n, Ω n → Fin n → ℝ) (c : I → ∀ n, Ω n → ℝ) (d : I → ℝ)
    (hd : ∀ j, InProbTo P (c j) (d j))
    (hv : ∀ j (q : ℕ), Programs.Tight P fun n ω => (∑ i, |v j n ω i|^q) / n)
    (ha : C11W act dact) :
    let y := fun n (ω : Ω n) i => act (∑ j, d j * v j n ω i)
    Programs.Tight P (fun n ω => (∑ i, (y n ω i)^2) / n) ∧
    InProbTo P (fun n ω => (∑ i, (act (∑ j, c j n ω * v j n ω i) - y n ω i)^2) / n) 0 := by
  classical
  obtain ⟨C, hC, p, hact⟩ := activation_diff_bound ha
  let V (n : ℕ) (ω : Ω n) (i : Fin n) := 1 + ∑ j, |v j n ω i|
  let Δ (n : ℕ) (ω : Ω n) := ∑ j, |c j n ω - d j|
  let D : ℝ := 1 + ∑ j, |d j|
  let A := C * (1 + 2 * D) ^ p
  let M (n : ℕ) (ω : Ω n) := (∑ i, (V n ω i ^ (p + 1)) ^ 2) / n
  let X (n : ℕ) (ω : Ω n) (i : Fin n) := ∑ j, c j n ω * v j n ω i
  let Y (n : ℕ) (ω : Ω n) (i : Fin n) := ∑ j, d j * v j n ω i
  have hV n ω i : 1 ≤ V n ω i := le_add_of_nonneg_right (Finset.sum_nonneg fun j _ => abs_nonneg _)
  have hD : 0 ≤ D := by
    dsimp [D]
    positivity
  have hA : 0 ≤ A := by
    dsimp [A]
    positivity
  have hM : Programs.Tight P M := by
    have he : (p + 1) * 2 - 1 + 1 = (p + 1) * 2 := by omega
    simpa only [M, ← pow_mul, he] using
      tight_profile_envelope v ((p + 1) * 2 - 1) (fun j => hv j _)
  have hΔ : Programs.CvP P Δ 0 := by
    have hj (j : I) : Programs.CvP P (fun n ω => |c j n ω - d j|) 0 := by
      have hc : Programs.CvP P (c j) (d j) := hd j
      simpa using hc.comp (fun z => |z - d j|) (by fun_prop)
    simpa [Δ] using Programs.CvP.finset_sum Finset.univ (fun j _ => hj j)
  have hY n ω i : |Y n ω i| ≤ D * V n ω i :=
    (abs_profile_sum_le d (fun j => v j n ω i)).trans
      (mul_le_mul_of_nonneg_right (by
        dsimp [D]
        linarith) (by linarith [hV n ω i]))
  have hXY n ω i : |X n ω i - Y n ω i| ≤ Δ n ω * V n ω i := by
    simpa only [X, Y, Δ, V, ← Finset.sum_sub_distrib, ← sub_mul] using
      abs_profile_sum_le (fun j => c j n ω - d j) (fun j => v j n ω i)
  have hX n ω i (h : Δ n ω ≤ 1) : |X n ω i| ≤ D * V n ω i := by
    refine (abs_profile_sum_le (fun j => c j n ω) (fun j => v j n ω i)).trans
      (mul_le_mul_of_nonneg_right ?_ (by linarith [hV n ω i]))
    have hh : (∑ j, |c j n ω|) ≤ Δ n ω + ∑ j, |d j| := by
      dsimp only [Δ]
      rw [← Finset.sum_add_distrib]
      exact Finset.sum_le_sum fun j _ => by simpa using abs_add_le (c j n ω - d j) (d j)
    dsimp [D]
    linarith
  have hbound {x y U a : ℝ} (hU : 1 ≤ U) (hx : |x| ≤ D * U) (hy : |y| ≤ D * U)
      (hxy : |x - y| ≤ a * U) : |act x - act y| ≤ (A * a) * U ^ (p + 1) := by
    have hbase : 1 + |x| + |y| ≤ (1 + 2 * D) * U := by nlinarith
    calc
      _ ≤ C * (1 + |x| + |y|) ^ p * |x - y| := hact x y
      _ ≤ C * ((1 + 2 * D) * U) ^ p * (a * U) := by gcongr
      _ = _ := by
        dsimp only [A]
        rw [mul_pow, pow_succ]
        ring
  have havg (n : ℕ) (ω : Ω n) (f : Fin n → ℝ) (K : ℝ)
      (h : ∀ i, |f i| ≤ K * V n ω i ^ (p + 1)) :
      (∑ i, f i ^ 2) / n ≤ K ^ 2 * M n ω := by
    dsimp only [M]
    rw [← mul_div_assoc, Finset.mul_sum]
    refine div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => ?_) (Nat.cast_nonneg n)
    rw [← mul_pow, ← sq_abs (f i)]
    exact pow_le_pow_left₀ (abs_nonneg _) (h i) _
  constructor
  · refine Programs.Tight.mono (Eventually.of_forall fun n ω => ?_)
      (hM.const_mul (a := (|act 0| + A * D) ^ 2) (sq_nonneg _))
    apply havg
    intro i
    have h := hbound (hV n ω i) (hY n ω i)
      (show |(0 : ℝ)| ≤ D * V n ω i by
        rw [abs_zero]
        exact mul_nonneg hD (by linarith [hV n ω i]))
      (by simpa using hY n ω i)
    have h₀ := abs_add_le (act (Y n ω i) - act 0) (act 0)
    rw [sub_add_cancel] at h₀
    rw [add_mul]
    rw [add_comm]
    exact h₀.trans (add_le_add h
      (le_mul_of_one_le_right (abs_nonneg _) (one_le_pow₀ (hV n ω i))))
  · intro ε hε
    simp only [sub_zero]
    apply ENNReal.tendsto_nhds_zero.2
    intro δ hδ
    obtain ⟨K, hK⟩ := hM (δ / 2) (ENNReal.half_pos hδ.ne')
    let t := min 1 (Real.sqrt (ε / (2 * (1 + A ^ 2 * |K|))))
    have ht : 0 < t := by
      dsimp [t]
      positivity
    have ht1 : t ≤ 1 := min_le_left _ _
    have htK : (A * t) ^ 2 * |K| < ε := by
      have h := pow_le_pow_left₀ ht.le (min_le_right 1 (Real.sqrt (ε / (2 * (1 + A ^ 2 * |K|))))) 2
      rw [Real.sq_sqrt (by positivity)] at h
      have hmul := mul_le_mul_of_nonneg_left h (show 0 ≤ A ^ 2 * |K| by positivity)
      rw [mul_pow, mul_right_comm]
      refine hmul.trans_lt ?_
      have hden : 0 < 2 * (1 + A ^ 2 * |K|) := by positivity
      rw [← mul_div_assoc, div_lt_iff₀ hden]
      nlinarith [mul_nonneg hε.le (show 0 ≤ A ^ 2 * |K| by positivity)]
    have hsmall := (ENNReal.tendsto_nhds_zero.1 (hΔ t ht)) (δ / 2)
      (ENNReal.half_pos hδ.ne')
    filter_upwards [hK, hsmall] with n hn hm
    refine le_trans (measure_mono (t := {ω | K < M n ω} ∪ {ω | t ≤ |Δ n ω - 0|}) ?_) ?_
    · intro ω hω
      by_cases hKω : K < M n ω
      · exact Or.inl hKω
      by_cases htω : t ≤ |Δ n ω - 0|
      · exact Or.inr htω
      exfalso
      have hΔ₀ : 0 ≤ Δ n ω := Finset.sum_nonneg fun j _ => abs_nonneg _
      have ht' : Δ n ω ≤ t := by
        simpa [abs_of_nonneg hΔ₀] using (lt_of_not_ge htω).le
      have hb := havg n ω (fun i => act (X n ω i) - act (Y n ω i)) (A * Δ n ω)
        (fun i => hbound (hV n ω i) (hX n ω i (ht'.trans ht1)) (hY n ω i) (hXY n ω i))
      have hpos : 0 ≤ (∑ i, (act (X n ω i) - act (Y n ω i)) ^ 2) / n := by positivity
      have hle : (A * Δ n ω) ^ 2 * M n ω ≤ (A * t) ^ 2 * |K| := by
        gcongr
        exact (le_of_not_gt hKω).trans (le_abs_self K)
      exact (not_lt_of_ge (show ε ≤ |(∑ i, (act (X n ω i) - act (Y n ω i)) ^ 2) / n| from hω))
        (by
          rw [abs_of_nonneg hpos]
          exact hb.trans_lt (hle.trans_lt htK))
    · exact (measure_union_le _ _).trans ((add_le_add hn hm).trans (ENNReal.add_halves δ).le)

/-- Polynomial growth preserves tight empirical moments. -/
private theorem tight_moments_map {X : ∀ n, MoeW N n → Fin n → ℝ} {g dg : ℝ → ℝ}
    (hX : ∀ p : ℕ, Programs.Tight (EarlyLaw N) fun n θ => (∑ i, |X n θ i| ^ p) / n)
    (hg : C11W g dg) (p : ℕ) :
    Programs.Tight (EarlyLaw N) (fun n θ => (∑ i, |g (X n θ i)| ^ p) / n) := by
  obtain ⟨A, hA, r, hr⟩ := c11_growth hg
  let K : ℝ := A ^ p * 2 ^ (r * p)
  refine Programs.Tight.mono (Eventually.of_forall fun n θ => ?_)
    (((Programs.tight_const 1).add (hX (r * p))).const_mul (a := K) (by
      dsimp [K]
      positivity))
  calc
    _ ≤ (∑ i, K * (1 + |X n θ i| ^ (r * p))) / n := by
      refine div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => ?_) (Nat.cast_nonneg n)
      refine (pow_le_pow_left₀ (abs_nonneg _) (hr _) p).trans ?_
      dsimp only [K]
      rw [mul_pow, ← pow_mul, mul_assoc]
      exact mul_le_mul_of_nonneg_left (one_add_abs_pow_le _ _) (by positivity)
    _ ≤ _ := by
      rw [← Finset.mul_sum, mul_div_assoc, Finset.sum_add_distrib, add_div]
      simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one]
      gcongr
      exact div_self_le_one _

/-- Constant scaling preserves tight empirical moments. -/
private theorem tight_moment_const_mul {X : ∀ n, MoeW N n → Fin n → ℝ} {p : ℕ}
    (hX : Programs.Tight (EarlyLaw N) fun n θ => (∑ i, |X n θ i| ^ p) / n) (k : ℝ) :
    Programs.Tight (EarlyLaw N) (fun n θ => (∑ i, |k * X n θ i| ^ p) / n) := by
  simpa only [abs_mul, mul_pow, ← Finset.mul_sum, mul_div_assoc] using
    hX.const_mul (a := |k| ^ p) (by positivity)

/-- Tight doubled moments control the empirical moment of a product. -/
private theorem tight_moment_mul {X Y : ∀ n, MoeW N n → Fin n → ℝ} {p : ℕ}
    (hX : Programs.Tight (EarlyLaw N) fun n θ => (∑ i, |X n θ i| ^ (p * 2)) / n)
    (hY : Programs.Tight (EarlyLaw N) fun n θ => (∑ i, |Y n θ i| ^ (p * 2)) / n) :
    Programs.Tight (EarlyLaw N) (fun n θ => (∑ i, |X n θ i * Y n θ i| ^ p) / n) := by
  refine Programs.Tight.mono (Eventually.of_forall fun n θ => ?_) (hX.add hY)
  rw [← add_div, ← Finset.sum_add_distrib]
  refine div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => ?_) (Nat.cast_nonneg n)
  rw [abs_mul, mul_pow, pow_mul, pow_mul]
  nlinarith [sq_nonneg (|X n θ i| ^ p - |Y n θ i| ^ p)]

/-- A tight-times-small bound on a square forces the variable to vanish in probability. -/
private theorem read_zero_of_sq_le_mul {X Y Z : ∀ n, MoeW N n → ℝ}
    (hY : Programs.Tight (EarlyLaw N) Y) (hZ : InProbTo (EarlyLaw N) Z 0)
    (hY₀ : ∀ n θ, 0 ≤ Y n θ) (h : ∀ n θ, X n θ ^ 2 ≤ Y n θ * Z n θ) :
    Programs.CvP (EarlyLaw N) X 0 := by
  intro ε hε
  simp only [sub_zero]
  apply ENNReal.tendsto_nhds_zero.2
  intro δ hδ
  have hd := ENNReal.half_pos hδ.ne'
  obtain ⟨K, hK⟩ := hY (δ / 2) hd
  let M := max K 1
  have hM : 0 < M := zero_lt_one.trans_le (le_max_right _ _)
  have ht := ENNReal.tendsto_nhds_zero.1 (hZ (ε ^ 2 / M) (by positivity)) _ hd
  filter_upwards [hK, ht] with n hn hs
  refine (measure_mono (t := {θ | K < Y n θ} ∪ {θ | ε ^ 2 / M ≤ |Z n θ - 0|}) ?_).trans
    ((measure_union_le _ _).trans ((add_le_add hn hs).trans (ENNReal.add_halves δ).le))
  intro θ hθ
  by_contra hb
  simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_lt, sub_zero, not_le] at hb
  have hεX : ε ≤ |X n θ| := hθ
  have hsquare := pow_le_pow_left₀ hε.le hεX 2
  rw [sq_abs] at hsquare
  have hlt : Y n θ * Z n θ < ε ^ 2 := calc
    _ ≤ Y n θ * |Z n θ| := mul_le_mul_of_nonneg_left (le_abs_self _) (hY₀ n θ)
    _ ≤ M * |Z n θ| := mul_le_mul_of_nonneg_right (hb.1.trans (le_max_left _ _)) (abs_nonneg _)
    _ < M * (ε ^ 2 / M) := mul_lt_mul_of_pos_left hb.2 hM
    _ = ε ^ 2 := by rw [mul_div_cancel₀ _ hM.ne']
  exact hlt.not_ge (hsquare.trans (h n θ))

/-- P420 astra §2, first SGD step (M; P422: restore on the same matrices). Use first_profiles for
both trajectories, at the same θ except for Q. Use mixture_stability on the
two preactivations and Cauchy–Schwarz on the first Q update (oₚ(1) in normalized row norm). -/
theorem first_read_comparison (hs : MoeSmooth act dact ddact φ dφ ddφ)
    (h : InitBounds act dact xs N) (S : Fin B → Finset (Fin N)) (hc : FirstCoeffs act φ dφ dl xs S)
    (b : Fin B) (e : Fin N) :
    Programs.Tight (EarlyLaw N) (fun n θ => (∑ i, (ungatedH act dact η dl xs S b n θ i)^2) / n) ∧
    InProbClose (EarlyLaw N) (fun n θ => key act xs b e n
      (moeSgdStep act dact φ dφ (1 / (n : ℝ)) η dl xs S θ)) (proxyRead act dact η dl xs S b e) := by
  classical
  let step (n : ℕ) (θ : MoeW N n) := moeSgdStep act dact φ dφ (1 / (n : ℝ)) η dl xs S θ
  let H (n : ℕ) (θ : MoeW N n) := moeH act (step n θ) (xs b)
  let Hbar := ungatedH act dact η dl xs S b
  let Q (n : ℕ) (θ : MoeW N n) := wQ θ e
  let Q' (n : ℕ) (θ : MoeW N n) := wQ (step n θ) e
  let α (j : Fin B × Fin N) (n : ℕ) (θ : MoeW N n) :=
    dl j.1 (moeOut act φ (1 / (n : ℝ)) (S j.1) θ (xs j.1)) *
      moeDLogit act φ dφ (1 / (n : ℝ)) (S j.1) θ (xs j.1) j.2
  let β (j : Fin B × Fin N) (n : ℕ) (θ : MoeW N n) :=
    dl j.1 (moeOut act φ (1 / (n : ℝ)) (S j.1) θ (xs j.1)) *
      moeGate act φ (1 / (n : ℝ)) (S j.1) θ (xs j.1) j.2
  let βbar (j : Fin B × Fin N) := if j.2 ∈ S j.1 then dl j.1 0 / (S j.1).card else 0
  let k (a : Fin B) := -η * ∑ l, xs a l * xs b l
  let D (a : Fin B) (n : ℕ) (θ : MoeW N n) (i : Fin n) := dact (moeH1 θ (xs a) i)
  have hvD (a : Fin B) (p : ℕ) : Programs.Tight (EarlyLaw N)
      (fun n θ => (∑ i, |D a n θ i| ^ p) / n) :=
    tight_moments_map (fun q => h.pre q a) hs.dact_c11 p
  -- The base preactivation, followed by the router and expert profiles.
  let J := Option ((Fin B × Fin N) ⊕ (Fin B × Fin N))
  let v : J → ∀ n, MoeW N n → Fin n → ℝ
    | none => fun _ θ i => moeH1 θ (xs b) i
    | some (.inl j) => fun n θ i => k j.1 * (D j.1 n θ i * wQ θ j.2 i)
    | some (.inr j) => fun n θ i => k j.1 * (D j.1 n θ i * expertBack act dact (xs j.1) θ j.2 i)
  let c : J → ∀ n, MoeW N n → ℝ
    | none => fun _ _ => 1
    | some (.inl j) => α j
    | some (.inr j) => β j
  let d : J → ℝ
    | none => 1
    | some (.inl _) => 0
    | some (.inr j) => βbar j
  have hcd (j : J) : InProbTo (EarlyLaw N) (c j) (d j) := by
    rcases j with _ | (j | j)
    · exact Programs.CvP.const 1
    · exact (hc j.1 j.2).1
    · exact (hc j.1 j.2).2
  have hv (j : J) (p : ℕ) : Programs.Tight (EarlyLaw N) (fun n θ => (∑ i, |v j n θ i| ^ p) / n) := by
    rcases j with _ | (j | j)
    · exact h.pre p b
    · exact tight_moment_const_mul (tight_moment_mul (hvD j.1 _) (h.rowQ _ j.2)) (k j.1)
    · exact tight_moment_const_mul (tight_moment_mul (hvD j.1 _) (h.back _ j.1 j.2)) (k j.1)
  have hprof {n : ℕ} (hn : 0 < n) (θ : MoeW N n) :=
    first_profiles (act := act) (dact := dact) (φ := φ) (dφ := dφ) (η := η)
      (dl := dl) (xs := xs) hn θ S (xs b)
  have hH (n : ℕ) (θ : MoeW N n) (i : Fin n) : H n θ i = act (∑ j, c j n θ * v j n θ i) := by
    obtain rfl | hn := Nat.eq_zero_or_pos n
    · exact i.elim0
    change act (moeH1 (step n θ) (xs b) i) = _
    apply congrArg act
    rw [(hprof hn θ).1 i]
    rw [Fintype.sum_option, sub_eq_add_neg, ← neg_mul]
    simp only [Fintype.sum_sum_type, Fintype.sum_prod_type, c, v, one_mul]
    simp only [Finset.mul_sum, ← Finset.sum_add_distrib]
    apply congrArg (fun z : ℝ => moeH1 θ (xs b) i + z)
    apply Finset.sum_congr rfl
    intro a _
    apply Finset.sum_congr rfl
    intro f _
    dsimp only [k, D, α, β]
    ring
  have hHbar (n : ℕ) (θ : MoeW N n) (i : Fin n) : Hbar n θ i = act (∑ j, d j * v j n θ i) := by
    obtain rfl | hn := Nat.eq_zero_or_pos n
    · exact i.elim0
    let θ₀ : MoeW N n := (wU θ, 0, wW θ, wW2 θ, wv θ)
    have hβ (a : Fin B) (f : Fin N) :
        dl a 0 * moeGate act (fun _ => 1) (1 / (n : ℝ)) (S a) θ₀ (xs a) f = βbar (a, f) := by
      by_cases hf : f ∈ S a
      · simp [moeGate, βbar, hf, div_eq_mul_inv]
      · simp [moeGate, βbar, hf]
    change act (moeH1 (moeSgdStep act dact (fun _ => 1) (fun _ => 0) (1 / (n : ℝ))
      η (fun a _ => dl a 0) xs S θ₀) (xs b) i) = _
    apply congrArg act
    rw [(first_profiles (η := η) (xs := xs) (dl := fun a _ => dl a 0) (act := act)
      (dact := dact) (φ := fun _ => 1) (dφ := fun _ => 0) hn θ₀ S (xs b)).1 i]
    simp only [moeDLogit, zero_div, zero_mul, ite_self, hβ, mul_zero, zero_add]
    change moeH1 θ (xs b) i - η * (∑ a, (∑ l, xs a l * xs b l) * D a n θ i *
      ∑ f, βbar (a, f) * expertBack act dact (xs a) θ f i) = _
    rw [Fintype.sum_option, sub_eq_add_neg, ← neg_mul]
    simp only [Fintype.sum_sum_type, Fintype.sum_prod_type, d, v, one_mul,
      zero_mul, Finset.sum_const_zero, zero_add, Finset.mul_sum]
    apply congrArg (fun z : ℝ => moeH1 θ (xs b) i + z)
    apply Finset.sum_congr rfl
    intro a _
    apply Finset.sum_congr rfl
    intro f _
    dsimp only [k]
    ring
  obtain ⟨hbar, hdiff⟩ := mixture_stability (EarlyLaw N) v c d hcd hv hs.act_c11
  have hbar' : Programs.Tight (EarlyLaw N) (fun n θ => Programs.Stab.ms (Hbar n θ)) := by
    simpa only [Programs.Stab.ms, hHbar] using hbar
  have hdiff' : InProbTo (EarlyLaw N) (fun n θ => Programs.Stab.ms (H n θ - Hbar n θ)) 0 := by
    simpa only [Programs.Stab.ms, Pi.sub_apply, hH, hHbar] using hdiff
  refine ⟨hbar', ?_⟩
  have hdiffT : Programs.Tight (EarlyLaw N) (fun n θ => Programs.Stab.ms (H n θ - Hbar n θ)) := by
    intro δ hδ
    refine ⟨1, (ENNReal.tendsto_nhds_zero.1 (hdiff' 1 zero_lt_one) δ hδ).mono fun n hn => ?_⟩
    exact (measure_mono fun θ (hθ : 1 < Programs.Stab.ms (H n θ - Hbar n θ)) =>
      show 1 ≤ |Programs.Stab.ms (H n θ - Hbar n θ) - 0| by
        rw [sub_zero]
        exact hθ.le.trans (le_abs_self _)).trans hn
  have hHT : Programs.Tight (EarlyLaw N) (fun n θ => Programs.Stab.ms (H n θ)) := by
    refine Programs.Tight.mono (Eventually.of_forall fun n θ => ?_)
      ((hdiffT.const_mul (a := 2) zero_le_two).add (hbar'.const_mul (a := 2) zero_le_two))
    simpa only [sub_add_cancel] using Programs.Stab.ms_add_le (H n θ - Hbar n θ) (Hbar n θ)
  let u (a : Fin B) (n : ℕ) (θ : MoeW N n) (i : Fin n) := -η * moeH act θ (xs a) i
  have hu (a : Fin B) (p : ℕ) : Programs.Tight (EarlyLaw N) (fun n θ => (∑ i, |u a n θ i| ^ p) / n) :=
    tight_moment_const_mul (tight_moments_map (fun q => h.pre q a) hs.act_c11 p) (-η)
  have hid : C11W (fun z : ℝ => z) (fun _ => 1) := by
    refine ⟨fun z => hasDerivAt_id z, 0, 0, ?_⟩
    simp
  have hQ (n : ℕ) (θ : MoeW N n) (i : Fin n) :
      Q' n θ i - Q n θ i = ∑ a, α (a, e) n θ * u a n θ i := by
    obtain rfl | hn := Nat.eq_zero_or_pos n
    · exact i.elim0
    change wQ (step n θ) e i - wQ θ e i = _
    rw [(hprof hn θ).2 e i, sub_sub_cancel_left, ← neg_mul, Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro a _
    exact mul_left_comm _ _ _
  -- The router update is itself a mixture, with identity activation and zero frozen coefficients.
  have hQdiff : InProbTo (EarlyLaw N) (fun n θ => Programs.Stab.ms (Q' n θ - Q n θ)) 0 := by
    have := (mixture_stability (EarlyLaw N) u (fun a => α (a, e)) (fun _ => 0)
      (fun a => (hc a e).1) hu hid).2
    simpa only [Programs.Stab.ms, Pi.sub_apply, hQ, zero_mul, Finset.sum_const_zero, sub_zero] using this
  have hQT : Programs.Tight (EarlyLaw N) (fun n θ => Programs.Stab.ms (Q n θ)) := by
    simpa only [Programs.Stab.ms, Q, sq_abs] using h.rowQ 2 e
  let A (n : ℕ) (θ : MoeW N n) := (∑ i, (Q' n θ i - Q n θ i) * H n θ i) / n
  let E (n : ℕ) (θ : MoeW N n) := (∑ i, Q n θ i * (H n θ i - Hbar n θ i)) / n
  have hA : Programs.CvP (EarlyLaw N) A 0 :=
    read_zero_of_sq_le_mul hHT hQdiff (fun n θ => Programs.Stab.ms_nonneg (H n θ)) fun n θ => by
      rw [mul_comm]
      exact Programs.Stab.avg_mul_sq_le (Q' n θ - Q n θ) (H n θ)
  have hE : Programs.CvP (EarlyLaw N) E 0 :=
    read_zero_of_sq_le_mul hQT hdiff' (fun n θ => Programs.Stab.ms_nonneg (Q n θ)) fun n θ =>
      Programs.Stab.avg_mul_sq_le (Q n θ) (H n θ - Hbar n θ)
  have hclose : Programs.CvP (EarlyLaw N) (fun n θ => key act xs b e n (step n θ) -
      proxyRead act dact η dl xs S b e n θ) 0 := by
    refine Programs.CvP.congr (fun n θ => ?_) (by simpa only [add_zero] using hA.add hE)
    change A n θ + E n θ = (1 / (n : ℝ)) * (∑ i, Q' n θ i * H n θ i) -
      (∑ i, Q n θ i * Hbar n θ i) / n
    dsimp only [A, E]
    rw [one_div_mul_eq_div, ← add_div, ← sub_div, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
    congr 1
    apply Finset.sum_congr rfl
    intro i _
    ring
  intro ε hε
  simpa only [sub_zero] using hclose ε hε

/-- The clamped step has measurable coordinates, even without regularity of the loss. -/
private theorem measurable_ungatedH (ha : Continuous act) (hd : Continuous dact)
    (S : Fin B → Finset (Fin N)) (b : Fin B) (n : ℕ) (i : Fin n) :
    Measurable (fun θ : MoeW N n => ungatedH act dact η dl xs S b n θ i) := by
  simp only [ungatedH, moeH, moeH1, moeSgdStep, moeBatchGrad, moeGrad, moeDeltaH, moeDelta2,
    moeH2, moeGate, moeDLogit, wU, wQ, wW, wW2, wv, Ops.linear_apply, Ops.linearT_apply,
    zero_div, zero_mul]
  fun_prop

/-- Chebyshev on a single held-out Gaussian row. -/
private theorem gaussian_row_read_tail {n : ℕ} (a : Fin n → ℝ) (ε : ℝ) (hε : 0 < ε) :
    Programs.stdPi n {q | ε ≤ |(∑ i, q i * a i) / n|} ≤
      ENNReal.ofReal (((∑ i, a i ^ 2) / n) / ε ^ 2 / n) := by
  let v := ((1 / (n : ℝ)) ^ 2 * ∑ i, a i ^ 2).toNNReal
  have hm := Limits.map_row_gaussian (1 / (n : ℝ)) a
  change (Programs.stdPi n).map _ = gaussianReal 0 v at hm
  let E : Set ℝ := {x | ε ≤ |x|}
  have hE : MeasurableSet E := measurableSet_le measurable_const (by fun_prop)
  have hc := meas_ge_le_variance_div_sq (μ := gaussianReal 0 v) (memLp_id_gaussianReal 2) hε
  rw [variance_id_gaussianReal] at hc
  change gaussianReal 0 v {x | ε ≤ |x - ∫ y, y ∂gaussianReal 0 v|} ≤ _ at hc
  rw [integral_id_gaussianReal] at hc
  simp only [sub_zero] at hc
  rw [← hm, Measure.map_apply (by fun_prop) hE] at hc
  have hv : (v : ℝ) / ε ^ 2 = ((∑ i, a i ^ 2) / n) / ε ^ 2 / n := by
    dsimp only [v]
    rw [Real.coe_toNNReal _ (by positivity)]
    ring
  simpa only [E, Set.preimage_ofPred_eq, mul_one_div, hv] using hc

/-- P420 sol §2, held-out Gaussian row (S; P423: exclude Q on every token).
Given the proxy stream, the proxy read has variance ms(h)/n. Tightness suffices at coarse
scale; no positivity or deterministic trained Gram limit is needed. -/
theorem proxy_read_zero (hs : C11W act dact) (hd : C11W dact ddact) (S : Fin B → Finset (Fin N))
    (b : Fin B) (e : Fin N) (hb : Programs.Tight (EarlyLaw N) (fun n θ =>
      (∑ i, (ungatedH act dact η dl xs S b n θ i)^2) / n)) :
    InProbTo (EarlyLaw N) (proxyRead act dact η dl xs S b e) 0 := by
  classical
  have ha : Continuous act := continuous_iff_continuousAt.2 fun z => (hs.1 z).continuousAt
  have hd' : Continuous dact := continuous_iff_continuousAt.2 fun z => (hd.1 z).continuousAt
  intro ε hε
  simp only [sub_zero]
  apply ENNReal.tendsto_nhds_zero.2
  intro δ hδ
  obtain ⟨K, hK⟩ := hb (δ / 2) (ENNReal.half_pos hδ.ne')
  have ht : Tendsto (fun n : ℕ => ENNReal.ofReal ((|K| / ε ^ 2) / n)) atTop (𝓝 0) := by
    simpa using ENNReal.tendsto_ofReal (tendsto_const_div_atTop_nhds_zero_nat (|K| / ε ^ 2))
  filter_upwards [hK, ENNReal.tendsto_nhds_zero.1 ht (δ / 2) (ENNReal.half_pos hδ.ne')] with n hn ht'
  let μU := Limits.weightLaw n 2
  let μQ := Limits.weightLaw N n
  let μR := (Measure.pi fun _ : Fin N => Limits.weightLaw n n).prod
    ((Measure.pi fun _ : Fin N => Limits.weightLaw n n).prod (Programs.stdPi n))
  let μ := μU.prod μR
  let perm := fun θ : MoeW N n => ((θ.1, θ.2.2), θ.2.1)
  have hm : Measurable perm := by fun_prop
  have : IsProbabilityMeasure μU := by
    dsimp [μU, Limits.weightLaw]
    infer_instance
  have : IsProbabilityMeasure μQ := by
    dsimp [μQ, Limits.weightLaw]
    infer_instance
  have : IsProbabilityMeasure μR := by
    dsimp [μR, Limits.weightLaw, Programs.stdPi]
    infer_instance
  have hmap : (moeLaw N n).map perm = μ.prod μQ := by
    change (μU.prod (μQ.prod μR)).map perm = (μU.prod μR).prod μQ
    apply Measure.ext_prod₃_iff'.2
    intro s t u hs' ht'' hu
    rw [Measure.map_apply hm ((hs'.prod ht'').prod hu)]
    have he : perm ⁻¹' ((s ×ˢ t) ×ˢ u) = s ×ˢ (u ×ˢ t) := by
      ext θ
      simp only [perm, Set.mem_preimage, Set.mem_prod]
      tauto
    rw [he]
    simp only [Measure.prod_prod]
    ac_rfl
  let h := fun (z : (Fin n → Fin 2 → ℝ) × _) => ungatedH act dact η dl xs S b n (z.1, 0, z.2)
  have hh (i : Fin n) : Measurable fun z => h z i :=
    (measurable_ungatedH ha hd' S b n i).comp (by fun_prop)
  let ms := fun z => (∑ i, h z i ^ 2) / n
  have hms : Measurable ms := by
    dsimp [ms]
    fun_prop
  -- Truncate by feature energy so the Gaussian tail bound is uniform on the fibers.
  let a := fun z i => if ms z ≤ |K| then h z i else 0
  have ham (i : Fin n) : Measurable fun z => a z i :=
    Measurable.ite (measurableSet_le hms measurable_const) (hh i) measurable_const
  have haK z : (∑ i, a z i ^ 2) / n ≤ |K| := by
    by_cases hz : ms z ≤ |K|
    · simpa only [a, ite_eq_left hz, ms] using hz
    · simp [a, hz]
  let E := {z : _ × (Fin N → Fin n → ℝ) | ε ≤ |(∑ i, z.2 e i * a z.1 i) / n|}
  have hE : MeasurableSet E := measurableSet_le measurable_const (by fun_prop)
  have htail : (μ.prod μQ) E ≤ ENNReal.ofReal ((|K| / ε ^ 2) / n) := by
    rw [Measure.prod_apply hE]
    calc
      _ ≤ (∫⁻ _, ENNReal.ofReal ((|K| / ε ^ 2) / n) ∂μ) := by
        apply lintegral_mono
        intro z
        have hrow := (measurePreserving_eval (fun _ : Fin N => Programs.stdPi n) e).map_eq
        change μQ.map (Function.eval e) = Programs.stdPi n at hrow
        let F := {q : Fin n → ℝ | ε ≤ |(∑ i, q i * a z i) / n|}
        have hF : MeasurableSet F := measurableSet_le measurable_const (by fun_prop)
        change μQ ((Function.eval e) ⁻¹' F) ≤ _
        rw [← Measure.map_apply (measurable_pi_apply e) hF, hrow]
        exact (gaussian_row_read_tail (a z) ε hε).trans
          (ENNReal.ofReal_le_ofReal (div_le_div_of_nonneg_right
            (div_le_div_of_nonneg_right (haK z) (sq_nonneg _)) (Nat.cast_nonneg n)))
      _ = _ := by simp [μ]
  refine (measure_mono (t := {θ | K < ms (perm θ).1} ∪ perm ⁻¹' E) ?_).trans ?_
  · intro θ hθ
    by_cases hg : K < ms (perm θ).1
    · exact Or.inl hg
    · right
      have hg' := (le_of_not_gt hg).trans (le_abs_self K)
      simpa only [E, Set.mem_preimage, Set.mem_ofPred_eq, a, ite_eq_left hg', perm, h,
        proxyRead, ungatedH, wQ, wU, wW, wW2, wv] using hθ
  · have hhK : (moeLaw N n) {θ | K < ms (perm θ).1} ≤ δ / 2 := hn
    have hp : (moeLaw N n) (perm ⁻¹' E) ≤ δ / 2 := by
      rw [← Measure.map_apply hm hE, hmap]
      exact htail.trans ht'
    exact (measure_union_le _ _).trans ((add_le_add hhK hp).trans (ENNReal.add_halves δ).le)

variable {a : Hist (T+1) B N → Fin (T+1) → Fin B → Fin N → ℝ}
variable {R : EIdx T B N → EIdx T B N → ℝ}

section Identification

local instance (n : ℕ) : IsProbabilityMeasure (EarlyLaw N n) := by
  unfold EarlyLaw moeLaw Limits.weightLaw Programs.stdPi
  infer_instance

local instance : IsProbabilityMeasure (gaussLaw R) := by
  unfold gaussLaw
  infer_instance

/-- Translate bounded continuous tests to Mathlib’s weak convergence. -/
private lemma inLawTo_distribution {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    {E : Type*} [TopologicalSpace E] [MeasurableSpace E] [OpensMeasurableSpace E]
    {P : ∀ n, Measure (Ω n)} [∀ n, IsProbabilityMeasure (P n)]
    {X : ∀ n, Ω n → E} {ν : Measure E} [IsProbabilityMeasure ν]
    (h : InLawTo P X ν) : TendstoInDistribution X atTop id P ν :=
  (tendstoInDistribution_iff_forall_integral_rclike_tendsto ℝ h.1 aemeasurable_id).2
    (fun g => h.2 g g.continuous ⟨‖g‖, fun x => (Real.norm_eq_abs _).symm.trans_le (g.norm_coe_le_norm x)⟩)

/-- P420 sol §1, coarse identification (S; no repair). Project InLawTo to one key; tightness
at √n scale forces its unscaled center, as in CLT.cvpDist_of_sqrt_tendstoInDistribution. -/
theorem coarse_from_fine (hc : MoeGaussianCLT act dact φ dφ η dl xs a R) (i : EIdx T B N) :
    InProbTo (EarlyLaw N) (fun _ θ => frozenLogit act dact φ dφ η dl xs θ i)
      (a i.1 i.2.1 i.2.2.1 i.2.2.2) := by
  let c := a i.1 i.2.1 i.2.2.1 i.2.2.2
  let F := fluctField act dact φ dφ η dl xs a
  have hd := (inLawTo_distribution hc).continuous_comp (continuous_apply i)
  -- The CLT supplies a.e. measurability, so use a measurable version before rescaling.
  let Y n := (hd.forall_aemeasurable n).mk (fun θ => F n θ i)
  let U (n : ℕ) (θ : MoeW N n) := Y n θ / Real.sqrt n + c
  have hUm (n : ℕ) : Measurable (U n) :=
    ((hd.forall_aemeasurable n).measurable_mk.div_const _).add_const _
  have hY (n : ℕ) : (fun θ => F n θ i) =ᵐ[EarlyLaw N n] Y n :=
    (hd.forall_aemeasurable n).ae_eq_mk
  have hU : TendstoInDistribution (fun (n : ℕ) θ => Real.sqrt n • (U n θ - c))
      atTop (fun x => x i) (EarlyLaw N) (gaussLaw R) := by
    refine hd.congr (fun n => ?_) EventuallyEq.rfl
    by_cases hn : n = 0
    · subst n
      exact Eventually.of_forall fun θ => by simp [fluctField]
    · have hs : Real.sqrt (n : ℝ) ≠ 0 := by positivity
      filter_upwards [hY n] with θ hθ
      change F n θ i = Real.sqrt n * (U n θ - c)
      rw [hθ]
      simp [U, hs, mul_div_cancel₀]
  apply Programs.CvP.congr_ae (X := U)
  · filter_upwards [eventually_gt_atTop 0] with n hn
    have hs : Real.sqrt (n : ℝ) ≠ 0 := by positivity
    filter_upwards [hY n] with θ hθ
    simp [U, ← hθ, F, fluctField, c, hs]
  · exact CLT.cvp_iff_cvpDist.mpr (CLT.cvpDist_of_sqrt_tendstoInDistribution hUm hU)

/-- The empirical energy of one init token converges by the iid-row LLN. -/
private lemma init_stream_gram (ha : C11W act dact) (b : Fin B) :
    Programs.CvP initU (fun n (w : Fin n → Fin 2 → ℝ) =>
      (1 / (n : ℝ)) * ∑ i, act (Ops.linear 1 w (xs b) i) * act (Ops.linear 1 w (xs b) i))
      (streamKer act xs b b) := by
  let L (w : Fin 2 → ℝ) := ∑ j, w j * xs b j
  have hL : MeasurePreserving L (Programs.stdPi 2)
      (gaussianReal 0 (∑ j, xs b j ^ 2).toNNReal) :=
    ⟨by
      unfold L
      fun_prop, by
      simpa only [L, Programs.stdPi, mul_one, one_pow, one_mul] using Limits.map_row_gaussian 1 (xs b)⟩
  have hm : Measurable act :=
    (continuous_iff_continuousAt.mpr fun x => (ha.1 x).continuousAt).measurable
  obtain ⟨A, hA, r, hgrow⟩ := c11_growth ha
  have hpoly (x : ℝ) : |act x| ≤ (A * 2 ^ r) * (1 + |x| ^ r) :=
    (hgrow x).trans (by
      rw [mul_assoc]
      exact mul_le_mul_of_nonneg_left (one_add_abs_pow_le x r) hA)
  have hsq : MemLp (fun w => act (L w) ^ 2) 2 (Programs.stdPi 2) :=
    (Limits.memLp_two_of_growth (hm.pow_const 2) (Limits.growth_sq hpoly)
      (∑ j, xs b j ^ 2).toNNReal).comp_measurePreserving hL
  have he (n : ℕ) (w : Fin n → Fin 2 → ℝ) :
      (∑ i, act (L (w i)) ^ 2) / (n : ℝ) =
        (1 / (n : ℝ)) * ∑ i, act (Ops.linear 1 w (xs b) i) * act (Ops.linear 1 w (xs b) i) := by
    simp only [Ops.linear_apply, L, mul_one, pow_two, div_eq_inv_mul]
  have hlln : Programs.CvP initU (fun n (w : Fin n → Fin 2 → ℝ) =>
      (∑ i, act (L (w i)) ^ 2) / (n : ℝ)) (streamKer act xs b b) := by
    change Programs.CvP (fun n => Measure.pi fun _ : Fin n => Programs.stdPi 2) _ _
    simpa only [streamKer, pow_two, L] using Programs.CvP.pi_mean (Programs.stdPi 2) hsq
  exact hlln.congr he

/-- Distinct singleton-token Gaussian rows have contrast variance twice the row variance. -/
private lemma gaussField_singleton_contrast (k : ℝ) (hk : 0 ≤ k) (e f : Fin N) (hef : e ≠ f) :
    (gaussField N (fun _ _ : Fin 1 => Real.sqrt k)).map (fun x => x e 0 - x f 0) =
      gaussianReal 0 (2 * k).toNNReal := by
  classical
  unfold gaussField
  rw [Measure.map_map (by fun_prop) (by fun_prop)]
  let c (a : Fin N × Fin 1) : ℝ :=
    (if a.1 = e then Real.sqrt k else 0) - (if a.1 = f then Real.sqrt k else 0)
  have hc : (fun x => x e 0 - x f 0) ∘
      (fun (ξ : Fin N × Fin 1 → ℝ) e (j : Fin 1) => ∑ l : Fin 1, Real.sqrt k * ξ (e, l)) =
        fun ξ => ∑ a, ξ a * c a := by
    funext ξ
    simp [c, Fintype.sum_prod_type, mul_sub, Finset.sum_sub_distrib, mul_comm]
  rw [hc, Programs.stdG, Programs.Stab.map_sum_gaussian]
  have hc2 (i : Fin N) :
      c (i, 0) ^ 2 = (if i = e then k else 0) + (if i = f then k else 0) := by
    by_cases he : i = e
    · subst i
      simp [c, hef, Real.sq_sqrt hk]
    · by_cases hf : i = f
      · simp [c, hf, hef.symm, Real.sq_sqrt hk]
      · simp [c, he, hf]
  simp [Fintype.sum_prod_type, hc2, Finset.sum_add_distrib, two_mul]

/-- P420 sol §2, held-out readout at initialization (M; no repair). Take the iid-row LLN
for the stream Gram and project fresh_readout_clt_identity_holds at two distinct members;
the variance is twice the stream diagonal, including the singular zero-diagonal case. -/
theorem init_diff_law (ha : C11W act dact) (b : Fin B) (e f : Fin N) (hef : e ≠ f) :
    InLawTo (EarlyLaw N) (fun n θ => Real.sqrt n * (key act xs b e n θ - key act xs b f n θ))
      (gaussianReal 0 (2 * streamKer act xs b b).toNNReal) := by
  let k := streamKer act xs b b
  have hk : 0 ≤ k := integral_nonneg fun ζ => mul_self_nonneg _
  let H (n : ℕ) (u : Fin n → Fin 2 → ℝ) (_ : Fin 1) (i : Fin n) :=
    act (Ops.linear 1 u (xs b) i)
  have hH (n : ℕ) : Measurable (H n) := by
    have : Continuous act := continuous_iff_continuousAt.mpr fun x => (ha.1 x).continuousAt
    unfold H
    simp only [Ops.linear_apply]
    fun_prop
  have hR (j j' : Fin 1) : k = ∑ _ : Fin 1, Real.sqrt k * Real.sqrt k := by
    simp [Real.mul_self_sqrt hk]
  let Y (n : ℕ) (_ : Fin n → Fin 2 → ℝ) : Fin 0 → ℝ := 0
  let μY : Measure (Fin 0 → ℝ) := Measure.dirac 0
  have : IsProbabilityMeasure μY := by
    dsimp [μY]
    infer_instance
  have hY : InLawTo initU Y μY := by
    refine ⟨fun _ => aemeasurable_const, fun g _ _ => ?_⟩
    simp only [Y, μY, integral_dirac, integral_const, probReal_univ, one_smul]
    exact tendsto_const_nhds
  have hfresh := fresh_readout_clt_identity_holds (N := N) initU H hH
    (fun _ _ => k) (fun _ _ => Real.sqrt k) hR (fun _ _ => init_stream_gram ha b) Y μY hY
  let C (x : (Fin N → Fin 1 → ℝ) × (Fin 0 → ℝ)) : ℝ := x.1 e 0 - x.1 f 0
  have hC : Continuous C := by
    unfold C
    fun_prop
  have hp (n : ℕ) : MeasurePreserving (fun θ : MoeW N n => (θ.1, θ.2.1))
      (EarlyLaw N n) (initP1 N n) :=
    measurePreserving_fst.comp (measurePreserving_fst.comp (measurePreserving_fst.comp (init_assoc N n)))
  have he (n : ℕ) (θ : MoeW N n) :
      Real.sqrt n * (key act xs b e n θ - key act xs b f n θ) =
        C ((fun j _ => (1 / Real.sqrt n) * ∑ i, θ.2.1 j i * H n θ.1 0 i), Y n θ.1) := by
    simp only [C, H, key, moeLogit, wQ, moeH, moeH1, wU, mul_sub, ← mul_assoc,
      ← div_eq_mul_inv, Real.sqrt_div_self', one_div]
  have hmap : ((gaussField N (fun _ _ : Fin 1 => Real.sqrt k)).prod μY).map C =
      gaussianReal 0 (2 * k).toNNReal := by
    let D (x : Fin N → Fin 1 → ℝ) := x e 0 - x f 0
    have hD : Measurable D := by
      unfold D
      fun_prop
    rw [show C = D ∘ Prod.fst from rfl, ← Measure.map_map hD measurable_fst,
      Measure.map_fst_prod, measure_univ, one_smul]
    exact gaussField_singleton_contrast k hk e f hef
  refine ⟨fun n => ?_, fun g hg ⟨A, hA⟩ => ?_⟩
  · simp_rw [he]
    have hm := hC.measurable.comp_aemeasurable (hfresh.1 n)
    change AEMeasurable _ (initP1 N n) at hm
    rw [← (hp n).map_eq] at hm
    exact hm.comp_measurable (hp n).measurable
  · have htest := hfresh.2 (g ∘ C) (hg.comp hC) ⟨A, fun x => hA (C x)⟩
    have hlim := integral_map hC.measurable.aemeasurable
      (hg.aestronglyMeasurable (μ := ((gaussField N (fun _ _ : Fin 1 => Real.sqrt k)).prod μY).map C))
    rw [hmap] at hlim
    simp only [Function.comp_apply] at htest
    rw [← hlim] at htest
    refine htest.congr fun n => ?_
    have hm := ((hg.comp hC).measurable.comp_aemeasurable (hfresh.1 n)).aestronglyMeasurable
    change AEStronglyMeasurable _ (initP1 N n) at hm
    rw [← (hp n).map_eq] at hm
    have htransport := integral_map (hp n).measurable.aemeasurable hm
    rw [(hp n).map_eq] at htransport
    simpa only [Function.comp_apply, he] using htransport

/-- Subtracting two Gaussian rows gives the Gaussian law of their difference. -/
private lemma gaussLaw_map_contrast (i j : EIdx T B N) :
    (gaussLaw R).map (fun x => x i - x j) = gaussianReal 0 (contrastVar R i j).toNNReal := by
  unfold gaussLaw
  rw [Measure.map_map (by fun_prop) (by fun_prop)]
  have he : (fun x => x i - x j) ∘ (fun (ξ : EIdx T B N → ℝ) k => ∑ l, R k l * ξ l) =
      fun ξ => ∑ l, ξ l * (R i l - R j l) := by
    funext ξ
    simp only [Function.comp_apply, mul_sub, ← Finset.sum_sub_distrib, mul_comm]
  rw [he]
  exact Programs.Stab.map_sum_gaussian (fun l => R i l - R j l)

/-- P420 astra §4, equality of Gaussian contrast laws (S; no repair). For zero init centers
project the joint law onto e−f. Uniqueness and map_row_gaussian identify variance without
invoking uniform integrability or using gaussian_contrast_null backwards. -/
theorem identify_init_contrast (hc : MoeGaussianCLT act dact φ dφ η dl xs a R)
    (hz : ∀ A b e, a A 0 b e = 0) (A : Hist (T+1) B N) (b : Fin B) (e f : Fin N) (v : ℝ)
    (hv : 0 ≤ v) (hdiff : InLawTo (EarlyLaw N)
      (fun n θ => Real.sqrt n * (key act xs b e n θ - key act xs b f n θ))
      (gaussianReal 0 v.toNNReal)) :
    contrastVar R (A,0,b,e) (A,0,b,f) = v := by
  let i : EIdx T B N := (A, 0, b, e)
  let j : EIdx T B N := (A, 0, b, f)
  let C : (EIdx T B N → ℝ) → ℝ := fun x => x i - x j
  have hC : Continuous C := (continuous_apply i).sub (continuous_apply j)
  have hproj := (inLawTo_distribution hc).continuous_comp hC
  have hinit (n : ℕ) :
      C ∘ fluctField act dact φ dφ η dl xs a n =
        fun θ => Real.sqrt n * (key act xs b e n θ - key act xs b f n θ) := by
    funext θ
    simp [C, i, j, fluctField, frozenLogit, moeSgdFrozen, hz, key, mul_sub]
  simp only [hinit] at hproj
  have he := tendstoInDistribution_unique _ hproj (inLawTo_distribution hdiff)
  rw [Measure.map_id, show C ∘ id = C from rfl, gaussLaw_map_contrast i j] at he
  have hvar := congrArg NNReal.toReal (gaussianReal_ext_iff.mp he).2
  rwa [Real.coe_toNNReal _ (by
    unfold contrastVar
    positivity), Real.coe_toNNReal _ hv] at hvar

end Identification

/-- P420 astra §2/§4, identify B6's side conditions (S; no rank or reachability repair
is needed here). Use uniqueness in probability twice and read off the variance from the
projected Gaussian law, not from limits of unbounded second-moment tests. -/
theorem early_identification (hs : MoeSmooth act dact ddact φ dφ ddφ) (hl : ∀ b, C11W (dl b) (ddl b))
    (hc : MoeGaussianCLT act dact φ dφ η dl xs a R) :
    (∀ A b e, a A 0 b e = 0) ∧ (∀ (h : 1 < T+1) A b e, a A ⟨1,h⟩ b e = 0) ∧
      ∀ A b e f, e ≠ f → contrastVar R (A,0,b,e) (A,0,b,f) = 2 * streamKer act xs b b := by

  letI (n : ℕ) : IsProbabilityMeasure (EarlyLaw N n) := by
    unfold EarlyLaw moeLaw Limits.weightLaw Programs.stdPi
    infer_instance
  have hb := init_bounds (N := N) hs.act_c11 hs.dact_c11 xs
  have hz : ∀ A b e, a A 0 b e = 0 := by
    intro A b e
    apply Programs.CvP.unique (coarse_from_fine hc (A,0,b,e))
    simpa [Programs.CvP, InProbTo, frozenLogit, moeSgdFrozen, key] using hb.router b e
  refine ⟨hz, ?_, ?_⟩
  · intro ht A b e
    let S := A 0
    obtain ⟨hB, hclose⟩ := first_read_comparison (η := η) hs hb S (coeffs_at_zero hs hl hb S) b e
    have hz' := proxy_read_zero hs.act_c11 hs.dact_c11 S b e hB
    let X := fun n θ => key act xs b e n (moeSgdStep act dact φ dφ (1 / (n : ℝ)) η dl xs S θ)
    let Y := proxyRead act dact η dl xs S b e
    have hdiff : Programs.CvP (EarlyLaw N) (fun n θ => X n θ - Y n θ) 0 := by
      simpa only [Programs.CvP, InProbClose, sub_zero, X, Y] using hclose
    have hzero : Programs.CvP (EarlyLaw N) X 0 := by
      simpa only [sub_add_cancel, add_zero, Y] using Programs.CvP.add hdiff hz'
    apply Programs.CvP.unique (coarse_from_fine hc (A,⟨1,ht⟩,b,e))
    simpa [frozenLogit, moeSgdFrozen, X, key, S] using hzero
  · intro A b e f hef
    have hv : 0 ≤ 2 * streamKer act xs b b := by
      unfold streamKer
      exact mul_nonneg zero_le_two (integral_nonneg fun _ => mul_self_nonneg _)
    exact identify_init_contrast hc hz A b e f _ hv (init_diff_law hs.act_c11 b e f hef)

end TensorEngine.TopKLimit.B6
