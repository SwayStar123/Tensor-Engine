/- Tools of the forward-init limit (`Soundness/DeepInit.lean`): pseudo-Lipschitz functions of one variable and
   their Gaussian L² / Lipschitz-in-scale bounds, convergence in probability pulled back along measure-preserving
   maps, and the deterministic scales `Setup.scale` (positive for every layer). -/
import Mathlib.Probability.Distributions.Gaussian.Real
import TensorEngine.Proofs.Limits.GaussianRows
import TensorEngine.Proofs.Programs.Plumbing
import TensorEngine.Soundness.Act

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Soundness

open Programs (CvP)

/-! ### Pseudo-Lipschitz functions of one variable -/

/-- `F` is pseudo-Lipschitz: `|F a - F b| ≤ L (1 + |a| + |b|)^p |a - b|` (`Limits.PseudoLipschitz` on `Fin 1 → ℝ`).
    Test functions: `φ²`, `φ⁴` (`Setup.pl1_phi`, `PL1.sq`), `(φ')²` (`PL1.of_lipschitz` on `hS.lipDeriv`). -/
def PL1 (F : ℝ → ℝ) : Prop :=
  ∃ (L : ℝ) (p : ℕ), ∀ a b, |F a - F b| ≤ L * (1 + |a| + |b|) ^ p * |a - b|

private lemma norm_fin1 (u : Fin 1 → ℝ) : ‖u‖ = |u 0| := by
  rw [Pi.norm_def]
  simp

private lemma pl1_fin {F : ℝ → ℝ} {L : ℝ} {p : ℕ} :
    (∀ a b, |F a - F b| ≤ L * (1 + |a| + |b|) ^ p * |a - b|) ↔
      Limits.PseudoLipschitz (fun u : Fin 1 → ℝ => F (u 0)) L p := by
  refine ⟨fun h u u' => ?_, fun h a b => ?_⟩
  · simpa [norm_fin1] using h (u 0) (u' 0)
  · simpa [norm_fin1] using h (fun _ => a) (fun _ => b)

namespace PL1

variable {F : ℝ → ℝ}

lemma continuous (hF : PL1 F) : Continuous F := by
  obtain ⟨L, p, h⟩ := hF
  exact show Continuous ((fun u : Fin 1 → ℝ => F (u 0)) ∘ fun t _ => t) from
    (pl1_fin.1 h).continuous.comp (continuous_pi fun _ => continuous_id)

/-- Polynomial growth. -/
lemma growth (hF : PL1 F) : ∃ (C : ℝ) (q : ℕ), 0 ≤ C ∧ ∀ t, |F t| ≤ C * (1 + |t|) ^ q := by
  obtain ⟨L, p, h⟩ := hF
  refine ⟨|F 0| + |L|, p + 1, by positivity, fun t => ?_⟩
  simpa [norm_fin1] using (pl1_fin.1 h).growth (fun _ => t)

lemma sq (hF : PL1 F) : PL1 fun t => F t ^ 2 := by
  obtain ⟨L, p, h⟩ := hF
  exact ⟨_, _, pl1_fin.2 (pl1_fin.1 h).sq⟩

lemma of_lipschitz {f : ℝ → ℝ} {L : NNReal} (h : LipschitzWith L f) : PL1 f :=
  ⟨L, 0, fun a b => by simpa [Real.dist_eq] using h.dist_le_mul a b⟩

end PL1

/-! ### Gaussian L² bounds -/

/-- A continuous function of polynomial growth is in L² of every centred Gaussian. -/
lemma memLp_gauss_of_growth {f : ℝ → ℝ} (hf : Continuous f) {C : ℝ} {q : ℕ}
    (hb : ∀ t, |f t| ≤ C * (1 + |t|) ^ q) (v : NNReal) : MemLp f 2 (gaussianReal 0 v) := by
  rw [memLp_two_iff_integrable_sq hf.aestronglyMeasurable]
  refine Integrable.mono' ((Limits.integrable_one_add_abs_pow (2 * q) v).const_mul (C ^ 2))
    (hf.pow 2).aestronglyMeasurable (Filter.Eventually.of_forall fun t => ?_)
  rw [Real.norm_eq_abs, abs_pow]
  calc |f t| ^ 2 ≤ (C * (1 + |t|) ^ q) ^ 2 := by
        gcongr
        exact hb t
    _ = C ^ 2 * (1 + |t|) ^ (2 * q) := by ring

private lemma one_add_mul_le (a t : ℝ) : 1 + |a| * |t| ≤ (1 + |a|) * (1 + |t|) := by
  nlinarith [abs_nonneg a, abs_nonneg t]

/-- `y ↦ F (a y)` is in L² of every centred Gaussian. -/
lemma PL1.memLp_scale {F : ℝ → ℝ} (hF : PL1 F) (a : ℝ) (v : NNReal) :
    MemLp (fun y => F (a * y)) 2 (gaussianReal 0 v) := by
  obtain ⟨C, q, hC, hb⟩ := hF.growth
  refine memLp_gauss_of_growth (hF.continuous.comp (continuous_const.mul continuous_id))
    (C := C * (1 + |a|) ^ q) (q := q) (fun y => ?_) v
  calc |F (a * y)| ≤ C * (1 + |a * y|) ^ q := hb _
    _ ≤ C * ((1 + |a|) * (1 + |y|)) ^ q := by
        rw [abs_mul]
        gcongr
        exact one_add_mul_le a y
    _ = C * (1 + |a|) ^ q * (1 + |y|) ^ q := by rw [mul_pow, mul_assoc]

/-- `θ ↦ F (c θ x)` is Lipschitz near `θs`, with a constant of polynomial growth in `x`. -/
lemma PL1.lipschitz_scale {F : ℝ → ℝ} (hF : PL1 F) {c : ℝ} (hc : 0 ≤ c) (θs : ℝ) :
    ∃ K : ℝ → ℝ, MemLp K 2 (gaussianReal 0 1) ∧ (∀ x, 0 ≤ K x) ∧
      ∀ θ x, |θ - θs| ≤ 1 → |F (c * θ * x) - F (c * θs * x)| ≤ |θ - θs| * K x := by
  obtain ⟨L, p, h⟩ := hF
  set M : ℝ := 1 + 2 * c * (|θs| + 1) with hM
  have hM1 : 1 ≤ M := by
    have : 0 ≤ c * (|θs| + 1) := by positivity
    linarith
  set K : ℝ → ℝ := fun x => |L| * c * M ^ p * (1 + |x|) ^ (p + 1) with hK
  have hK0 : ∀ x, 0 ≤ K x := fun x => by positivity
  refine ⟨K, memLp_gauss_of_growth (by fun_prop) (C := |L| * c * M ^ p) (q := p + 1) (fun x => ?_) 1, hK0,
    fun θ x hθ => ?_⟩
  · rw [abs_of_nonneg (hK0 x)]
  · set d := |θ - θs| with hd
    have h1 : |θ| ≤ |θs| + 1 := by
      have := abs_sub_abs_le_abs_sub θ θs
      linarith
    have h2 : 1 + |c * θ * x| + |c * θs * x| ≤ M * (1 + |x|) := by
      have ha : |c * θ * x| ≤ c * (|θs| + 1) * |x| := by
        rw [abs_mul, abs_mul, abs_of_nonneg hc]
        gcongr
      have hb : |c * θs * x| ≤ c * (|θs| + 1) * |x| := by
        rw [abs_mul, abs_mul, abs_of_nonneg hc]
        gcongr
        linarith [abs_nonneg θs]
      rw [hM]
      nlinarith [abs_nonneg x, mul_nonneg hc (abs_nonneg θs), mul_nonneg hc (abs_nonneg x)]
    have h3 : |c * θ * x - c * θs * x| = c * |x| * d := by
      rw [show c * θ * x - c * θs * x = c * x * (θ - θs) by ring, abs_mul, abs_mul, abs_of_nonneg hc]
    calc |F (c * θ * x) - F (c * θs * x)|
        ≤ L * (1 + |c * θ * x| + |c * θs * x|) ^ p * |c * θ * x - c * θs * x| := h _ _
      _ ≤ |L| * (M * (1 + |x|)) ^ p * (c * |x| * d) := by
          rw [h3]
          gcongr
          exact le_abs_self L
      _ ≤ d * K x := by
          simp only [hK]
          rw [mul_pow]
          have : |x| ≤ 1 + |x| := by linarith
          have hx : (1 + |x|) ^ p * |x| ≤ (1 + |x|) ^ p * (1 + |x|) :=
            mul_le_mul_of_nonneg_left this (by positivity)
          have hp : 0 ≤ |L| * M ^ p * c * d := by positivity
          calc |L| * (M ^ p * (1 + |x|) ^ p) * (c * |x| * d)
              = |L| * M ^ p * c * d * ((1 + |x|) ^ p * |x|) := by ring
            _ ≤ |L| * M ^ p * c * d * ((1 + |x|) ^ p * (1 + |x|)) := mul_le_mul_of_nonneg_left hx hp
            _ = d * (|L| * c * M ^ p * (1 + |x|) ^ (p + 1)) := by ring

/-! ### Convergence in probability along measure-preserving maps -/

/-- A limit in probability of `X ∘ f` under the source law is a limit of `X` under the image law. -/
lemma cvP_of_mp {Ω Ω' : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] [∀ n, MeasurableSpace (Ω' n)]
    {μ : ∀ n, Measure (Ω n)} {μ' : ∀ n, Measure (Ω' n)} {f : ∀ n, Ω' n → Ω n}
    (hf : ∀ n, MeasurePreserving (f n) (μ' n) (μ n)) {X : ∀ n, Ω n → ℝ} (hX : ∀ n, Measurable (X n))
    {c : ℝ}
    (h : CvP μ' (fun n ω => X n (f n ω)) c) : CvP μ X c := by
  intro ε hε
  refine (h ε hε).congr fun n => (hf n).measure_preimage ?_
  exact (measurableSet_le measurable_const (continuous_abs.measurable.comp ((hX n).sub_const c))).nullMeasurableSet

/-! ### The scales -/

/-- E[F(s y)²] > 0 for y ~ N(0, 1), s ≠ 0 and F vanishing only on a null set. -/
lemma integral_sq_scale_pos {F : ℝ → ℝ} (hF : PL1 F) (hz : volume {t | F t = 0} = 0) {s : ℝ} (hs : s ≠ 0) :
    0 < ∫ y, F (s * y) ^ 2 ∂gaussianReal 0 1 := by
  have hm := (hF.sq.memLp_scale s 1).integrable one_le_two
  rw [integral_pos_iff_support_of_nonneg (fun y => sq_nonneg _) hm, pos_iff_ne_zero]
  intro h0
  have hnull : gaussianReal 0 1 {y : ℝ | F (s * y) = 0} = 0 := by
    refine gaussianReal_absolutelyContinuous 0 one_ne_zero ?_
    have := Real.volume_preimage_mul_left hs {t : ℝ | F t = 0}
    rw [hz, mul_zero] at this
    exact this
  obtain ⟨y, h1, h3⟩ := ((measure_eq_zero_iff_ae_notMem.1 hnull).and (measure_eq_zero_iff_ae_notMem.1 h0)).exists
  exact h3 (by simpa using h1)

namespace Setup

variable {k d : ℕ} (S : Setup k d)

/-- The init std constant of layer `l` (1 past the readout, where no layer exists). -/
def cσ (l : ℕ) : ℝ := if h : l < k + 1 then S.c (⟨l, h⟩, .sigma) else 1

/-- The scale of the init pre-activation h_m at x*: its entries are `scale m` times a standard Gaussian in the
    limit, `scale 0 = c ‖x‖`, `scale (m + 1) = c √E φ(scale m · y)²`. -/
def scale : ℕ → ℝ
  | 0 => S.cσ 0 * Real.sqrt (∑ a, S.x a ^ 2)
  | m + 1 => S.cσ (m + 1) * Real.sqrt (∫ y, S.φ (scale m * y) ^ 2 ∂gaussianReal 0 1)

lemma cσ_pos (hS : Hyp S) (l : ℕ) : 0 < S.cσ l := by
  unfold cσ
  split_ifs
  · exact hS.consts _
  · exact one_pos

lemma pl1_phi (hS : Hyp S) : PL1 S.φ := by
  obtain ⟨L, hL⟩ := hS.lip
  exact PL1.of_lipschitz hL

/-- The second moment of φ under a nonzero scale is positive. -/
lemma integral_phi_pos (hS : Hyp S) {s : ℝ} (hs : s ≠ 0) : 0 < ∫ y, S.φ (s * y) ^ 2 ∂gaussianReal 0 1 :=
  integral_sq_scale_pos (S.pl1_phi hS) (S.phi_zero_null hS) hs

lemma scale_pos (hS : Hyp S) (hx : S.x ≠ 0) (m : ℕ) : 0 < S.scale m := by
  induction m with
  | zero =>
    obtain ⟨a, ha⟩ : ∃ a, S.x a ≠ 0 := by simpa [funext_iff] using hx
    have : 0 < ∑ a, S.x a ^ 2 :=
      lt_of_lt_of_le (by positivity) (Finset.single_le_sum (f := fun a => S.x a ^ 2) (fun a _ => sq_nonneg _)
        (Finset.mem_univ a))
    exact mul_pos (S.cσ_pos hS 0) (Real.sqrt_pos.2 this)
  | succ m ih =>
    exact mul_pos (S.cσ_pos hS _) (Real.sqrt_pos.2 (S.integral_phi_pos hS ih.ne'))

end Setup

end TensorEngine.Soundness
