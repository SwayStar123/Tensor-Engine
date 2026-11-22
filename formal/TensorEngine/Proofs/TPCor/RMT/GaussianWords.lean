import Mathlib.Analysis.CStarAlgebra.Matrix
import Mathlib.Analysis.SpecificLimits.Basic
import Mathlib.Probability.Distributions.Gaussian.Multivariate
import TensorEngine.Proofs.DepthRay.DriftHalf
import TensorEngine.Proofs.Programs.Rate.Ideal
import TensorEngine.Proofs.Programs.Stability.OpNorm
import TensorEngine.Proofs.ProgramsAS.Coupling
import TensorEngine.Proofs.TPCor.RMT.Moments

open MeasureTheory Filter
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.TPCor.RMT

open DepthRay.DriftHalf (Mom MomM)

/-- A real Gaussian generator in either orientation, or a member of one external algebra. -/
inductive Letter (M D : ℕ) where
  | weight (w : Fin M) (transpose : Bool)
  | external (d : Fin D)
  deriving DecidableEq

def Letter.eval {M D n : ℕ} (W : Fin M → Square n) (B : Fin D → Square n) :
    Letter M D → Square n
  | .weight w tr => if tr then (W w).conjTranspose else W w
  | .external d => B d

def wordTrace {M D n : ℕ} (v : List (Letter M D)) (W : Fin M → Square n)
    (B : Fin D → Square n) : ℝ := normalizedTrace ((v.map (Letter.eval W B)).prod)

private def opposite {M D : ℕ} (w : Fin M) (tr : Bool) : Letter M D → Bool
  | .weight w' tr' => decide (w = w' ∧ tr ≠ tr')
  | .external _ => false

/-- A matched circular pair splits a trace in two. External letters retain their order on each face. -/
def planar {M D n : ℕ} (B : Fin D → Square n) :
    ℕ → Square n → List (Letter M D) → ℝ
  | 0, A, [] => normalizedTrace A
  | 0, _, _ :: _ => 0
  | t + 1, A, [] => normalizedTrace A
  | t + 1, A, .external d :: v => planar B t (A * B d) v
  | t + 1, A, .weight w tr :: v =>
    ∑ j : Fin v.length, if opposite w tr (v.get j) then
      planar B t 1 (v.take j.val) * planar B t A (v.drop (j.val + 1)) else 0

def planarTrace {M D n : ℕ} (v : List (Letter M D)) (B : Fin D → Square n) : ℝ :=
  planar B v.length 1 v

variable {M D : ℕ}

def wordMean {n : ℕ} (v : List (Letter M D)) (B : Fin D → Square n) : ℝ :=
  ∫ G, wordTrace v (gaussianFamily G) B ∂(Programs.matsLaw M n)

/-- The two-boundary error in a Gaussian trace contraction is uniformly O(n⁻²). -/
theorem word_covariance_bound (u v : List (Letter M D)) (R : ℝ) :
    ∃ C : ℝ, ∀ (n : ℕ) (B : Fin D → Square (n + 1)),
      (∀ d, Programs.Stab.OpNormLe (B d) R) →
      |∫ G, (wordTrace u (gaussianFamily G) B - wordMean u B) *
        (wordTrace v (gaussianFamily G) B - wordMean v B) ∂(Programs.matsLaw M (n + 1))| ≤
        C / (n + 1 : ℝ) ^ 2 := by
  sorry

/-- One Gaussian integration by parts splits the head from an oppositely oriented occurrence. -/
theorem word_mean_cut (u : List (Fin D)) (w : Fin M) (t : Bool) (v : List (Letter M D)) (R : ℝ) :
    ∃ C : ℝ, ∀ (n : ℕ) (B : Fin D → Square (n + 1)),
      (∀ d, Programs.Stab.OpNormLe (B d) R) →
      let prefixLetters := u.map (Letter.external (M := M))
      |wordMean (prefixLetters ++ (.weight w t :: v)) B -
        ∑ j : Fin v.length, if opposite w t (v.get j) then
          wordMean (v.take j.val) B * wordMean (prefixLetters ++ v.drop (j.val + 1)) B
        else 0| ≤ C / (n + 1 : ℝ) := by
  sorry

/-- Gaussian integration by parts leaves the opposite-orientation planar cuts at leading order. -/
theorem word_mean_planar (v : List (Letter M D)) (R : ℝ) :
    ∃ C : ℝ, ∀ (n : ℕ) (B : Fin D → Square (n + 1)),
      (∀ d, Programs.Stab.OpNormLe (B d) R) →
      |wordMean v B - planarTrace v B| ≤ C / (n + 1 : ℝ) := by
  sorry

/-- The Gaussian rotation bound has a dimension-independent exponent for Euclidean Lipschitz tests. -/
theorem gaussian_lipschitz_tail {q : ℕ} (F : EuclideanSpace ℝ (Fin q) → ℝ) (K : NNReal)
    (hK : 0 < K) (hF : LipschitzWith K F) (t : ℝ) (ht : 0 < t) :
    let γ := ProbabilityTheory.stdGaussian (EuclideanSpace ℝ (Fin q))
    γ {x | t ≤ |F x - ∫ y, F y ∂γ|} ≤
      ENNReal.ofReal (2 * Real.exp (-(2 * t ^ 2) / (Real.pi ^ 2 * (K : ℝ) ^ 2))) := by
  sorry

/-- On a common Gaussian operator ball the fixed-test fluctuation tail has speed n². -/
theorem word_localized_tail (v : List (Letter M D)) (R ε : ℝ) (hε : 0 < ε) :
    ∃ c : ℝ, 0 < c ∧ ∀ᶠ n : ℕ in atTop, ∀ (B : Fin D → Square (n + 1)),
      (∀ d, Programs.Stab.OpNormLe (B d) R) →
      (Programs.matsLaw M (n + 1))
        {G | (∀ w, Programs.Stab.OpNormLe (gaussianFamily G w) 8) ∧
          ε ≤ |wordTrace v (gaussianFamily G) B - wordMean v B|} ≤
        ENNReal.ofReal (Real.exp (-c * (n + 1 : ℝ) ^ 2)) := by
  sorry

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]

def PlanarAS (P : Measure Ω) (W : (n : ℕ) → Ω → Fin M → Square (n + 1))
    (B : (n : ℕ) → Ω → Fin D → Square (n + 1)) : Prop :=
  ∀ v, ASLimit P (fun n ω => wordTrace v (W n ω) (B n ω) - planarTrace v (B n ω)) 0

/-- Gaussian word traces have every finite polynomial moment. -/
private lemma wordTrace_mom {n : ℕ} (v : List (Letter M D)) (B : Fin D → Square n) :
    Mom (fun G => wordTrace v (gaussianFamily G) B) := by
  have hweight (w : Fin M) (i j : Fin n) :
      Mom (fun G => gaussianFamily G w i j) := by
    simpa [gaussianFamily, Programs.blk] using
      (Mom.coord (w, i, j)).const_mul (Real.sqrt n)⁻¹
  have hletter (l : Letter M D) (i j : Fin n) :
      Mom (fun G => Letter.eval (gaussianFamily G) B l i j) := by
    cases l with
    | external d => exact Mom.const (B d i j)
    | weight w tr =>
      cases tr with
      | false => exact hweight w i j
      | true =>
        change Mom (fun G => (gaussianFamily G w).conjTranspose i j)
        simpa only [Matrix.conjTranspose_eq_transpose_of_trivial, Matrix.transpose_apply] using
          hweight w j i
  have hprod (u : List (Letter M D)) :
      MomM (fun G => (u.map (Letter.eval (gaussianFamily G) B)).prod) := by
    induction u with
    | nil => exact MomM.const (1 : Square n)
    | cons l u ih =>
      simpa only [List.map_cons, List.prod_cons] using MomM.mul (hletter l) ih
  exact ((Mom.sum Finset.univ (fun i _ => hprod v i i)).const_mul (n : ℝ)⁻¹).congr fun G => by
    simp only [wordTrace, normalizedTrace, Matrix.trace, Matrix.diag_apply, div_eq_mul_inv, mul_comm]

/-- A fixed inverse-width error is eventually below any positive tolerance. -/
private lemma eventually_width_div_lt (C : ℝ) {ε : ℝ} (hε : 0 < ε) :
    ∀ᶠ n : ℕ in atTop, C / (n + 1 : ℝ) < ε := by
  obtain ⟨N, hN⟩ := exists_nat_gt (C / ε)
  filter_upwards [eventually_ge_atTop N] with n hn
  have hn' : (N : ℝ) ≤ n := by exact_mod_cast hn
  apply (div_lt_iff₀ (by positivity)).2
  calc
    C < (N : ℝ) * ε := (div_lt_iff₀ hε).1 hN
    _ = ε * (N : ℝ) := mul_comm _ _
    _ ≤ ε * (n + 1 : ℝ) := mul_le_mul_of_nonneg_left (by linarith) hε.le

/-- The external algebra can contain arbitrary uniformly operator-bounded deterministic matrices. -/
theorem deterministic_planarAS (X : SquareDraw P M) (B : (n : ℕ) → Fin D → Square (n + 1))
    (R : ℝ) (hB : ∀ n d, Programs.Stab.OpNormLe (B n d) R) :
    PlanarAS P X.weight (fun n _ => B n) := by
  intro v
  obtain ⟨C, hC⟩ := word_covariance_bound v v R
  obtain ⟨C', hC'⟩ := word_mean_planar v R
  let F (n : ℕ) (G : Programs.Idx M (n + 1) → ℝ) :=
    wordTrace v (gaussianFamily G) (B n) - wordMean v (B n)
  have htail (ε : ℝ) (hε : 0 < ε) :
      ∑' n, Programs.matsLaw M (n + 1) {G | ε ≤ |F n G|} ≠ ∞ := by
    have hsum := Rate.tsum_inv_sq_ne_top (C := ENNReal.ofReal (C / ε ^ 2)) ENNReal.ofReal_ne_top
    refine ne_top_of_le_ne_top hsum (ENNReal.tsum_le_tsum fun n => ?_)
    have hi : Integrable (fun G => F n G ^ 2) (Programs.matsLaw M (n + 1)) :=
      ((wordTrace_mom v (B n)).sub (Mom.const (wordMean v (B n)))).memLp_two.integrable_sq
    have hm := mul_meas_ge_le_integral_of_nonneg (ae_of_all _ fun G => sq_nonneg (F n G)) hi (ε ^ 2)
    have hsets : {G | ε ^ 2 ≤ F n G ^ 2} = {G | ε ≤ |F n G|} := by
      ext G
      change ε ^ 2 ≤ F n G ^ 2 ↔ ε ≤ |F n G|
      rw [← sq_abs (F n G)]
      exact sq_le_sq₀ hε.le (abs_nonneg _)
    rw [hsets] at hm
    have hv : (∫ G, F n G ^ 2 ∂(Programs.matsLaw M (n + 1))) ≤ C / (n + 1 : ℝ) ^ 2 := by
      simp only [F, pow_two]
      exact (le_abs_self _).trans (by simpa only [pow_two] using hC n (B n) (hB n))
    have hreal : ((Programs.matsLaw M (n + 1)) {G | ε ≤ |F n G|}).toReal ≤
        (C / ε ^ 2) / (n + 1 : ℝ) ^ 2 := by
      calc
        _ ≤ (C / (n + 1 : ℝ) ^ 2) / ε ^ 2 :=
          (le_div_iff₀ (sq_pos_of_pos hε)).2 (by simpa only [measureReal_def, mul_comm] using hm.trans hv)
        _ = (C / ε ^ 2) / (n + 1 : ℝ) ^ 2 := by ring
    calc
      _ = ENNReal.ofReal (((Programs.matsLaw M (n + 1)) {G | ε ≤ |F n G|}).toReal) :=
        (ENNReal.ofReal_toReal (measure_ne_top _ _)).symm
      _ ≤ ENNReal.ofReal ((C / ε ^ 2) / (n + 1 : ℝ) ^ 2) := ENNReal.ofReal_le_ofReal hreal
      _ = _ := by
        simpa only [Nat.cast_succ] using Rate.ofReal_div_sq (C / ε ^ 2) (Nat.succ_ne_zero n)
  have hcenter := ProgramsAS.ae_tendsto_of_summable (X := F) (c := 0)
    (fun ε hε => by simpa only [sub_zero] using htail ε hε)
    P X.raw (fun n => (X.law n).measurable) (fun n => (X.law n).map_eq)
  have hbias : Tendsto (fun n => wordMean v (B n) - planarTrace v (B n)) atTop (𝓝 0) := by
    apply Metric.tendsto_atTop.2
    intro ε hε
    apply eventually_atTop.1
    filter_upwards [eventually_width_div_lt C' hε] with n hn
    simpa only [Real.dist_eq, sub_zero] using (hC' n (B n) (hB n)).trans_lt hn
  filter_upwards [hcenter] with ω hω
  have hsum := hω.add hbias
  rw [zero_add] at hsum
  exact hsum.congr' (Eventually.of_forall fun n => by
    dsimp [F, SquareDraw.weight]
    ring)

open scoped Matrix.Norms.L2Operator

/-- The square-sum stability bound is the Euclidean operator-norm bound. -/
private lemma opNormLe_iff_l2 {n : ℕ} (A : Square n) {C : ℝ} (hC : 0 ≤ C) :
    Programs.Stab.OpNormLe A C ↔ ‖A‖ ≤ C := by
  let L := Matrix.toEuclideanCLM (n := Fin n) (𝕜 := ℝ) A
  change Programs.Stab.OpNormLe A C ↔ ‖L‖ ≤ C
  constructor
  · intro h
    refine L.opNorm_le_bound hC fun x => ?_
    apply (sq_le_sq₀ (norm_nonneg _) (mul_nonneg hC (norm_nonneg x))).1
    rw [mul_pow, EuclideanSpace.real_norm_sq_eq, EuclideanSpace.real_norm_sq_eq]
    exact h (WithLp.ofLp x)
  · intro h x
    let y : EuclideanSpace ℝ (Fin n) := WithLp.toLp 2 x
    have hy : ‖L y‖ ≤ C * ‖y‖ :=
      (L.le_opNorm y).trans (mul_le_mul_of_nonneg_right h (norm_nonneg y))
    have hsq := (sq_le_sq₀ (norm_nonneg _) (mul_nonneg hC (norm_nonneg y))).2 hy
    rw [mul_pow, EuclideanSpace.real_norm_sq_eq, EuclideanSpace.real_norm_sq_eq] at hsq
    exact hsq

/-- The normalized trace has operator-norm bound one. -/
private lemma abs_normalizedTrace_le {n : ℕ} (A : Square (n + 1)) :
    |normalizedTrace A| ≤ ‖A‖ := by
  have hdiag (i : Fin (n + 1)) : |A i i| ≤ ‖A‖ := by
    let e : Fin (n + 1) → ℝ := Pi.single i 1
    have hentry (j : Fin (n + 1)) : (∑ k, A j k * e k) = A j i := by
      rw [Finset.sum_eq_single i]
      · simp [e]
      · intro k _ hk
        simp [e, Pi.single_apply, hk, Ne.symm hk]
      · simp
    have he : (∑ j, e j ^ 2) = 1 := by
      rw [Finset.sum_eq_single i]
      · simp [e]
      · intro j _ hj
        simp [e, Pi.single_apply, hj, Ne.symm hj]
      · simp
    have h := (opNormLe_iff_l2 A (norm_nonneg A)).2 le_rfl e
    simp only [hentry, he, mul_one] at h
    apply (sq_le_sq₀ (abs_nonneg _) (norm_nonneg A)).1
    rw [sq_abs]
    exact (Finset.single_le_sum (fun j _ => sq_nonneg (A j i)) (Finset.mem_univ i)).trans h
  rw [normalizedTrace, abs_div, abs_of_nonneg (Nat.cast_nonneg _)]
  apply (div_le_iff₀ (by positivity)).2
  calc
    |A.trace| ≤ ∑ i, |A i i| := by
      simpa only [Matrix.trace, Matrix.diag_apply] using Finset.abs_sum_le_sum_abs (fun i => A i i) Finset.univ
    _ ≤ ∑ _i : Fin (n + 1), ‖A‖ := Finset.sum_le_sum fun i _ => hdiag i
    _ = ‖A‖ * ((n + 1 : ℕ) : ℝ) := by
      simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_comm]

/-- Telescoping a word on an operator ball gives a width-independent modulus. -/
private lemma wordTrace_sub_le {n : ℕ} (v : List (Letter M D))
    (W : Fin M → Square (n + 1)) (B B' : Fin D → Square (n + 1))
    {K δ : ℝ} (hK : 1 ≤ K) (hδ : 0 ≤ δ)
    (hW : ∀ w, ‖W w‖ ≤ K) (hB : ∀ d, ‖B d‖ ≤ K) (hB' : ∀ d, ‖B' d‖ ≤ K)
    (hclose : ∀ d, ‖B d - B' d‖ ≤ δ) :
    |wordTrace v W B - wordTrace v W B'| ≤ (2 * K) ^ v.length * δ := by
  have hK₀ : 0 ≤ K := zero_le_one.trans hK
  have hletter (l : Letter M D) :
      ‖l.eval W B‖ ≤ K ∧ ‖l.eval W B'‖ ≤ K ∧ ‖l.eval W B - l.eval W B'‖ ≤ K * δ := by
    cases l with
    | external d =>
      exact ⟨hB d, hB' d, (hclose d).trans (by simpa using mul_le_mul_of_nonneg_right hK hδ)⟩
    | weight w tr =>
      cases tr <;> simp [Letter.eval, Matrix.l2_opNorm_conjTranspose, hW w, mul_nonneg hK₀ hδ]
  let U (B : Fin D → Square (n + 1)) (u : List (Letter M D)) := (u.map (Letter.eval W B)).prod
  have hprod (u : List (Letter M D)) :
      ‖U B u‖ ≤ (2 * K) ^ u.length ∧ ‖U B' u‖ ≤ (2 * K) ^ u.length ∧
        ‖U B u - U B' u‖ ≤ (2 * K) ^ u.length * δ := by
    induction u with
    | nil =>
      have h1 : ‖(1 : Square (n + 1))‖ ≤ 1 := by
        rw [← Matrix.diagonal_one, Matrix.l2_opNorm_diagonal]
        exact (pi_norm_le_iff_of_nonneg zero_le_one).2 fun i => by simp
      simp [U, h1, hδ]
    | cons l u ih =>
      let A := l.eval W B
      let A' := l.eval W B'
      let C := (2 * K) ^ u.length
      have hC : 0 ≤ C := by
        dsimp [C]
        positivity
      have ha : ‖A‖ ≤ K ∧ ‖A'‖ ≤ K ∧ ‖A - A'‖ ≤ K * δ := hletter l
      have hmul : A * U B u - A' * U B' u = (A - A') * U B u + A' * (U B u - U B' u) := by
        rw [sub_mul, mul_sub]
        abel
      rw [List.length_cons, pow_succ']
      change ‖A * U B u‖ ≤ 2 * K * C ∧ ‖A' * U B' u‖ ≤ 2 * K * C ∧
        ‖A * U B u - A' * U B' u‖ ≤ 2 * K * C * δ
      have hbound : K * C ≤ 2 * K * C := by
        exact mul_le_mul_of_nonneg_right (by linarith) hC
      refine ⟨(Matrix.l2_opNorm_mul _ _).trans ((mul_le_mul ha.1 ih.1 (norm_nonneg _) hK₀).trans hbound),
        (Matrix.l2_opNorm_mul _ _).trans ((mul_le_mul ha.2.1 ih.2.1 (norm_nonneg _) hK₀).trans hbound), ?_⟩
      rw [hmul]
      calc
        _ ≤ ‖(A - A') * U B u‖ + ‖A' * (U B u - U B' u)‖ := norm_add_le _ _
        _ ≤ (K * δ) * C + K * (C * δ) := add_le_add
          ((Matrix.l2_opNorm_mul _ _).trans (mul_le_mul ha.2.2 ih.1 (norm_nonneg _) (mul_nonneg hK₀ hδ)))
          ((Matrix.l2_opNorm_mul _ _).trans (mul_le_mul ha.2.1 ih.2.2 (norm_nonneg _) hK₀))
        _ = 2 * K * C * δ := by ring
  change |normalizedTrace (U B v) - normalizedTrace (U B' v)| ≤ _
  have hsub : normalizedTrace (U B v - U B' v) =
      normalizedTrace (U B v) - normalizedTrace (U B' v) := by
    simp only [normalizedTrace, Matrix.trace_sub, sub_div]
  rw [← hsub]
  exact (abs_normalizedTrace_le _).trans (hprod v).2.2

/-- All weights share the same operator ball. -/
private def OnGaussianBall {n : ℕ} (G : Programs.Idx M n → ℝ) : Prop :=
  ∀ w, Programs.Stab.OpNormLe (gaussianFamily G w) 8

/-- The operator-ball complement is summable over positive widths. -/
private lemma gaussianBall_bad_summable (M : ℕ) :
    ∑' n : ℕ, Programs.matsLaw M (n + 1) {G | ¬ OnGaussianBall G} ≠ ∞ := by
  let q := ENNReal.ofReal (81 * Real.exp (-8))
  have hq : q < 1 := ENNReal.ofReal_lt_one.2 Programs.Stab.eighty_one_exp_lt_one
  let A (w : Fin M) (n : ℕ) : Set (Programs.Idx M (n + 1) → ℝ) :=
    {G | ¬ Programs.Stab.OpNormLe (gaussianFamily G w) 8}
  have hA (w : Fin M) : Rate.SummableRate (fun n => Programs.matsLaw M (n + 1) (A w n)) := by
    refine ne_top_of_le_ne_top ((tsum_geometric_lt_top.2 hq).ne) (ENNReal.tsum_le_tsum fun n => ?_)
    have hscale (G : Programs.Idx M (n + 1) → ℝ) :
        gaussianFamily G w = fun i j => Programs.blk G w i j / Real.sqrt (n + 1 : ℝ) := by
      funext i j
      simp [gaussianFamily, div_eq_mul_inv, mul_comm]
    calc
      Programs.matsLaw M (n + 1) (A w n) ≤ ENNReal.ofReal ((81 * Real.exp (-8)) ^ (n + 1)) := by
        simpa only [A, hscale, Nat.cast_succ] using Programs.Stab.opNorm_bad_le M w (n + 1)
      _ = q ^ (n + 1) := by rw [ENNReal.ofReal_pow (by positivity)]
      _ = q ^ n * q := pow_succ q n
      _ ≤ q ^ n := by simpa only [mul_one] using mul_le_mul_left' hq.le (q ^ n)
  refine Rate.rateIdeal_summableRate.mono (fun n => ?_)
    (Rate.rateIdeal_summableRate.finset_sum Finset.univ fun w _ => hA w)
  rw [show {G | ¬ OnGaussianBall G} = ⋃ w, A w n by
    ext G
    simp only [OnGaussianBall, A, Set.mem_setOf_eq, Set.mem_iUnion, not_forall]]
  exact measure_iUnion_fintype_le _ _

/-- A planar deviation is counted only inside the common operator ball. -/
private def planarBad {n : ℕ} (v : List (Letter M D)) (t : ℝ) (B : Fin D → Square n) :
    Set (Programs.Idx M n → ℝ) :=
  {G | OnGaussianBall G ∧ t ≤ |wordTrace v (gaussianFamily G) B - planarTrace v B|}

/-- The uniformly vanishing bias preserves the localized Gaussian tail. -/
private lemma planar_localized_tail (v : List (Letter M D)) (R t : ℝ) (ht : 0 < t) :
    ∃ c : ℝ, 0 < c ∧ ∀ᶠ n : ℕ in atTop, ∀ (B : Fin D → Square (n + 1)),
      (∀ d, Programs.Stab.OpNormLe (B d) R) →
      Programs.matsLaw M (n + 1) (planarBad v t B) ≤
        ENNReal.ofReal (Real.exp (-c * (n + 1 : ℝ) ^ 2)) := by
  obtain ⟨c, hc, htail⟩ := word_localized_tail v R (t / 2) (half_pos ht)
  obtain ⟨C, hC⟩ := word_mean_planar v R
  refine ⟨c, hc, ?_⟩
  filter_upwards [htail, eventually_width_div_lt C (half_pos ht)] with n hn hε
  intro B hB
  refine (measure_mono ?_).trans (hn B hB)
  intro G hG
  refine ⟨hG.1, ?_⟩
  have hb := (hC n B hB).trans hε.le
  have htri := abs_sub_le (wordTrace v (gaussianFamily G) B) (wordMean v B) (planarTrace v B)
  linarith [hG.2]

/-- Quadratic exponential decay absorbs any fixed exponential growth in the number of tests. -/
private lemma eventual_mesh_decay {c : ℝ} (hc : 0 < c) (a : ℝ) :
    ∀ᶠ n : ℕ in atTop, ENNReal.ofReal (Real.exp (a * (n + 1 : ℝ) + -c * (n + 1 : ℝ) ^ 2)) ≤
      ENNReal.ofReal (Real.exp (-1)) ^ n := by
  filter_upwards [eventually_width_div_lt (a + 1) hc] with n hn
  rw [← ENNReal.ofReal_pow (Real.exp_nonneg _), ← Real.exp_nat_mul]
  apply ENNReal.ofReal_le_ofReal
  apply Real.exp_le_exp.mpr
  have hn' := (div_lt_iff₀ (show 0 < (n + 1 : ℝ) by positivity)).1 hn
  have hmul := mul_le_mul_of_nonneg_right hn'.le (show 0 ≤ (n + 1 : ℝ) by positivity)
  nlinarith only [hmul]

/-- For each word one Gaussian event works for all sequences in the bounded diagonal cube. -/
theorem diagonal_planar_uniform (X : SquareDraw P M) (v : List (Letter M D)) (R : ℝ) :
    ∀ᵐ ω ∂P, ∀ b : (n : ℕ) → Fin D → Fin (n + 1) → ℝ, (∀ n d i, |b n d i| ≤ R) →
      Tendsto (fun n =>
        let B := fun d => Matrix.diagonal (b n d)
        wordTrace v (X.weight n ω) B - planarTrace v B) atTop (𝓝 0) := by
  classical
  let S := max 1 R
  let K := max 8 S
  let L := (2 * K) ^ v.length
  have hS : 0 ≤ S := zero_le_one.trans (le_max_left _ _)
  have hK : 1 ≤ K := (by norm_num : (1 : ℝ) ≤ 8).trans (le_max_left _ _)
  have hL : 0 < L := pow_pos (mul_pos (by norm_num) (zero_lt_one.trans_le hK)) _
  let B {n : ℕ} (b : Fin D → Fin (n + 1) → ℝ) := fun d => Matrix.diagonal (b d)
  have hdiag {n : ℕ} (b : Fin D → Fin (n + 1) → ℝ) (hb : ∀ d i, |b d i| ≤ S) (d : Fin D) :
      ‖B b d‖ ≤ S := by
    change ‖Matrix.diagonal (b d)‖ ≤ S
    rw [Matrix.l2_opNorm_diagonal]
    exact (pi_norm_le_iff_of_nonneg hS).2 fun i => by simpa only [Real.norm_eq_abs] using hb d i
  have hmod {n : ℕ} (G : Programs.Idx M (n + 1) → ℝ) (hG : OnGaussianBall G)
      (b b' : Fin D → Fin (n + 1) → ℝ) (hb : ∀ d i, |b d i| ≤ S) (hb' : ∀ d i, |b' d i| ≤ S)
      {δ : ℝ} (hδ : 0 ≤ δ) (hclose : ∀ d i, |b d i - b' d i| ≤ δ) :
      |wordTrace v (gaussianFamily G) (B b) - wordTrace v (gaussianFamily G) (B b')| ≤ L * δ := by
    refine wordTrace_sub_le v _ _ _ hK hδ
      (fun w => ((opNormLe_iff_l2 _ (by norm_num)).1 (hG w)).trans (le_max_left _ _))
      (fun d => (hdiag b hb d).trans (le_max_right _ _))
      (fun d => (hdiag b' hb' d).trans (le_max_right _ _)) (fun d => ?_)
    have hsub : B b d - B b' d = Matrix.diagonal (b d - b' d) := by
      ext i j
      by_cases hij : i = j <;> simp [B, Matrix.diagonal, hij]
    rw [hsub, Matrix.l2_opNorm_diagonal]
    exact (pi_norm_le_iff_of_nonneg hδ).2 fun i => by
      simpa only [Pi.sub_apply, Real.norm_eq_abs] using hclose d i
  have hc (t : ℝ) (ht : 0 < t) :
      ∀ᵐ ω ∂P, ∀ᶠ n : ℕ in atTop, ∀ b : Fin D → Fin (n + 1) → ℝ,
        (∀ d i, |b d i| ≤ S) →
        |wordTrace v (X.weight n ω) (B b) - planarTrace v (B b)| ≤ 5 * t := by
    let δ := t / L
    have hδ : 0 < δ := div_pos ht hL
    have hIcc : IsCompact (Set.Icc (-S) S) := isCompact_Icc
    obtain ⟨s, hs, hfinite, hcover⟩ := Metric.finite_approx_of_totallyBounded hIcc.totallyBounded δ hδ
    letI : Fintype s := hfinite.fintype
    let Grid (n : ℕ) := Fin D → Fin (n + 1) → s
    let grid {n : ℕ} (j : Grid n) (d : Fin D) (i : Fin (n + 1)) : ℝ := j d i
    have hgrid {n : ℕ} (j : Grid n) (d : Fin D) (i : Fin (n + 1)) : |grid j d i| ≤ S :=
      abs_le.2 (hs (j d i).property)
    let a := (D : ℝ) * Real.log ((Fintype.card s : ℝ) + 1)
    have hcard (n : ℕ) : (Fintype.card (Grid n) : ℝ) ≤ Real.exp (a * (n + 1 : ℝ)) := by
      have he : Fintype.card (Grid n) = (Fintype.card s) ^ ((n + 1) * D) := by
        simp only [Grid, Fintype.card_fun, Fintype.card_fin, ← pow_mul]
      rw [he, Nat.cast_pow]
      calc
        _ ≤ ((Fintype.card s : ℝ) + 1) ^ ((n + 1) * D) :=
          pow_le_pow_left₀ (by positivity) (by linarith) _
        _ = (Real.exp (Real.log ((Fintype.card s : ℝ) + 1))) ^ ((n + 1) * D) := by
          rw [Real.exp_log (by positivity)]
        _ = _ := by
          rw [← Real.exp_nat_mul]
          congr 1
          dsimp [a]
          push_cast
          ring
    obtain ⟨c, hc, htail⟩ := planar_localized_tail v S t ht
    let r := ENNReal.ofReal (Real.exp (-1))
    have hr : r < 1 := ENNReal.ofReal_lt_one.2 (by
      calc
        Real.exp (-1) < Real.exp 0 := Real.exp_lt_exp.mpr (by norm_num)
        _ = 1 := Real.exp_zero)
    let μ (n : ℕ) := Programs.matsLaw M (n + 1)
    let E (n : ℕ) := {G : Programs.Idx M (n + 1) → ℝ | ¬ OnGaussianBall G} ∪
      ⋃ j : Grid n, planarBad v t (B (grid j))
    have hnet : ∀ᶠ n : ℕ in atTop,
        μ n (⋃ j : Grid n, planarBad v t (B (grid j))) ≤ r ^ n := by
      filter_upwards [htail, eventual_mesh_decay hc a] with n hn hd
      let p := Real.exp (-c * (n + 1 : ℝ) ^ 2)
      calc
        _ ≤ ∑ j : Grid n, μ n (planarBad v t (B (grid j))) := measure_iUnion_fintype_le _ _
        _ ≤ ∑ _j : Grid n, ENNReal.ofReal p := Finset.sum_le_sum fun j _ =>
          hn _ (fun d => (opNormLe_iff_l2 _ hS).2 (hdiag _ (hgrid j) d))
        _ = ENNReal.ofReal ((Fintype.card (Grid n) : ℝ) * p) := by
          rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul, ENNReal.ofReal_mul (Nat.cast_nonneg _),
            ENNReal.ofReal_natCast]
        _ ≤ r ^ n := by
          refine (ENNReal.ofReal_le_ofReal (mul_le_mul_of_nonneg_right (hcard n) (Real.exp_nonneg _))).trans ?_
          change ENNReal.ofReal (Real.exp _ * Real.exp _) ≤ r ^ n
          rw [← Real.exp_add]
          exact hd
    have hrSum := (tsum_geometric_lt_top.2 hr).ne
    have hnetSum := Rate.rateIdeal_summableRate.mono_eventually (fun _ => prob_le_one) hnet hrSum
    have hESum : Rate.SummableRate (fun n => μ n (E n)) :=
      Rate.rateIdeal_summableRate.mono (fun _ => measure_union_le _ _)
        (Rate.rateIdeal_summableRate.add (gaussianBall_bad_summable M) hnetSum)
    let q := ENNReal.ofReal (1 / 4)
    have hsmall {f : ℕ → ℝ≥0∞} (hf : Rate.SummableRate f) :
        ∀ᶠ n in atTop, f n < q :=
      (ENNReal.tendsto_atTop_zero_of_tsum_ne_top hf).eventually
        (gt_mem_nhds (ENNReal.ofReal_pos.2 (by norm_num)))
    have hsingle : ∀ᶠ n : ℕ in atTop, ∀ b : Fin D → Fin (n + 1) → ℝ,
        (∀ d i, |b d i| ≤ S) → μ n (planarBad v t (B b)) < q := by
      filter_upwards [htail, eventual_mesh_decay hc 0, hsmall hrSum] with n hn hd hh
      intro b hb
      have hd' : ENNReal.ofReal (Real.exp (-c * (n + 1 : ℝ) ^ 2)) ≤ r ^ n := by
        simpa only [zero_mul, zero_add] using hd
      exact (hn _ (fun d => (opNormLe_iff_l2 _ hS).2 (hdiag b hb d))).trans_lt (hd'.trans_lt hh)
    have havoid := ProgramsAS.ae_eventually_of_summable (A := E) hESum P X.raw
      (fun n => (X.law n).measurable) (fun n => (X.law n).map_eq)
    filter_upwards [havoid] with ω hω
    filter_upwards [hω, hsmall hESum, hsingle] with n hn hE hbSingle
    intro b hb
    have hmesh (G : Programs.Idx M (n + 1) → ℝ) (hG : G ∉ E n) :
        OnGaussianBall G ∧ ∀ j : Grid n,
          |wordTrace v (gaussianFamily G) (B (grid j)) - planarTrace v (B (grid j))| < t := by
      have hball : OnGaussianBall G := by
        by_contra hbad
        exact hG (Or.inl hbad)
      exact ⟨hball, fun j => lt_of_not_ge fun hj => hG
        (Or.inr (Set.mem_iUnion.2 ⟨j, hball, hj⟩))⟩
    have hround (d : Fin D) (i : Fin (n + 1)) : ∃ z : s, |b d i - (z : ℝ)| < δ := by
      have hi := hcover (abs_le.1 (hb d i))
      obtain ⟨z, hz, hi⟩ := Set.mem_iUnion₂.1 hi
      exact ⟨⟨z, hz⟩, by simpa only [Metric.mem_ball, Real.dist_eq] using hi⟩
    choose j hj using hround
    -- A second draw that works at both diagonal choices transfers the trace modulus to the planar values.
    have hsample : ∃ G, G ∉ E n ∧ G ∉ planarBad v t (B b) := by
      by_contra hnone
      have hu : E n ∪ planarBad v t (B b) = Set.univ := by
        apply Set.eq_univ_of_forall
        intro G
        by_cases hG : G ∈ E n
        · exact Or.inl hG
        · by_cases hG' : G ∈ planarBad v t (B b)
          · exact Or.inr hG'
          · exact (hnone ⟨G, hG, hG'⟩).elim
      have hprob : μ n (E n ∪ planarBad v t (B b)) < 1 := by
        calc
          _ ≤ μ n (E n) + μ n (planarBad v t (B b)) := measure_union_le _ _
          _ ≤ q + q := add_le_add hE.le (hbSingle b hb).le
          _ < 1 := by
            dsimp [q]
            rw [← ENNReal.ofReal_add (by norm_num) (by norm_num)]
            exact ENNReal.ofReal_lt_one.2 (by norm_num)
      rw [hu, measure_univ] at hprob
      exact (lt_irrefl 1) hprob
    obtain ⟨G, hG, hGb⟩ := hsample
    have hGmesh := hmesh G hG
    have hωmesh := hmesh (X.raw n ω) hn
    have hGtest : |wordTrace v (gaussianFamily G) (B b) - planarTrace v (B b)| < t :=
      lt_of_not_ge fun ht' => hGb ⟨hGmesh.1, ht'⟩
    have hmod' (G' : Programs.Idx M (n + 1) → ℝ) (hG' : OnGaussianBall G') :
        |wordTrace v (gaussianFamily G') (B b) - wordTrace v (gaussianFamily G') (B (grid j))| ≤ t := by
      have h := hmod G' hG' b (grid j) hb (hgrid j) hδ.le (fun d i => (hj d i).le)
      have he : L * δ = t := by
        calc
          L * δ = t * (L / L) := by
            dsimp [δ]
            ring
          _ = t := by rw [div_self hL.ne', mul_one]
      simpa only [he] using h
    have hplanar : |planarTrace v (B (grid j)) - planarTrace v (B b)| ≤ 3 * t := by
      have h1 := abs_sub_le (planarTrace v (B (grid j))) (wordTrace v (gaussianFamily G) (B (grid j)))
        (planarTrace v (B b))
      have h2 := abs_sub_le (wordTrace v (gaussianFamily G) (B (grid j))) (wordTrace v (gaussianFamily G) (B b))
        (planarTrace v (B b))
      have hm := hGmesh.2 j
      have hmove := hmod' G hGmesh.1
      rw [abs_sub_comm] at hm hmove
      linarith only [h1, h2, hm, hmove, hGtest]
    change |wordTrace v (gaussianFamily (X.raw n ω)) (B b) - planarTrace v (B b)| ≤ 5 * t
    have h1 := abs_sub_le (wordTrace v (gaussianFamily (X.raw n ω)) (B b))
      (wordTrace v (gaussianFamily (X.raw n ω)) (B (grid j))) (planarTrace v (B b))
    have h2 := abs_sub_le (wordTrace v (gaussianFamily (X.raw n ω)) (B (grid j)))
      (planarTrace v (B (grid j))) (planarTrace v (B b))
    linarith only [h1, h2, hplanar, hmod' _ hωmesh.1, hωmesh.2 j]
  filter_upwards [ae_all_iff.2 (fun k : ℕ => hc (1 / ((k : ℝ) + 1)) (by positivity))] with ω hω
  intro b hb
  apply Metric.tendsto_atTop.2
  intro ε hε
  obtain ⟨k, hk⟩ := exists_nat_one_div_lt (div_pos hε (by norm_num : (0 : ℝ) < 5))
  apply eventually_atTop.1
  filter_upwards [hω k] with n hn
  have ht := hn (b n) (fun d i => (hb n d i).trans (le_max_right _ _))
  simpa only [B, Real.dist_eq, sub_zero] using ht.trans_lt (by linarith)

/-- Specialize the common event to diagonals read from the same draw as the weights. -/
theorem diagonal_planarAS (X : SquareDraw P M) (b : (n : ℕ) → Ω → Fin D → Fin (n + 1) → ℝ)
    (R : ℝ) (hb : ∀ n ω d i, |b n ω d i| ≤ R) :
    PlanarAS P X.weight (fun n ω d => Matrix.diagonal (b n ω d)) := by
  intro v
  exact (diagonal_planar_uniform X v R).mono fun ω hω =>
    hω (fun n => b n ω) (fun n d i => hb n ω d i)

end TensorEngine.TPCor.RMT
