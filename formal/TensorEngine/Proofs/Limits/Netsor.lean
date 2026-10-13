/- Master theorem for NETSOR programs in which every matrix is used once (no transposes): averages of a
   pseudo-Lipschitz function of the G-vars' coordinates converge in probability to its expectation under
   independent Gaussians with the recursively computed variances. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Limits.MLP

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Limits

/-! ### Norms of `Fin.snoc` (sup norm) -/

lemma norm_snoc_le {k : ℕ} (u : Fin k → ℝ) (a : ℝ) :
    ‖(Fin.snoc (α := fun _ => ℝ) u a : Fin (k + 1) → ℝ)‖ ≤ ‖u‖ + |a| := by
  refine (pi_norm_le_iff_of_nonneg (by positivity)).2 fun i => ?_
  refine Fin.lastCases ?_ (fun j => ?_) i
  · simp only [Fin.snoc_last, Real.norm_eq_abs]
    linarith [norm_nonneg u]
  · simp only [Fin.snoc_castSucc]
    exact (norm_le_pi_norm u j).trans (le_add_of_nonneg_right (abs_nonneg a))

lemma norm_snoc_sub_left {k : ℕ} (u u' : Fin k → ℝ) (a : ℝ) :
    ‖(Fin.snoc (α := fun _ => ℝ) u a : Fin (k + 1) → ℝ) - Fin.snoc (α := fun _ => ℝ) u' a‖ ≤ ‖u - u'‖ := by
  refine (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun i => ?_
  refine Fin.lastCases ?_ (fun j => ?_) i
  · simp
  · simp only [Pi.sub_apply, Fin.snoc_castSucc]
    exact norm_le_pi_norm (u - u') j

lemma norm_snoc_sub_right {k : ℕ} (u : Fin k → ℝ) (a b : ℝ) :
    ‖(Fin.snoc (α := fun _ => ℝ) u a : Fin (k + 1) → ℝ) - Fin.snoc (α := fun _ => ℝ) u b‖ ≤ |a - b| := by
  refine (pi_norm_le_iff_of_nonneg (abs_nonneg _)).2 fun i => ?_
  refine Fin.lastCases ?_ (fun j => ?_) i
  · simp [Real.norm_eq_abs]
  · simp

/-! ### Pseudo-Lipschitz functions -/

lemma PseudoLipschitz.abs_const {k : ℕ} {f : (Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ}
    (hf : PseudoLipschitz f L p) : PseudoLipschitz f |L| p := fun u u' =>
  (hf u u').trans (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right (le_abs_self L) (by positivity))
    (norm_nonneg _))

/-- Growth: |f u| ≤ (|f 0| + |L|) (1 + ‖u‖)^(p+1). -/
lemma PseudoLipschitz.growth {k : ℕ} {f : (Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ}
    (hf : PseudoLipschitz f L p) (u : Fin k → ℝ) :
    |f u| ≤ (|f 0| + |L|) * (1 + ‖u‖) ^ (p + 1) := by
  have h := hf.abs_const u 0
  simp only [norm_zero, add_zero, sub_zero] at h
  have h1 : (1 : ℝ) ≤ (1 + ‖u‖) ^ (p + 1) := one_le_pow₀ (by linarith [norm_nonneg u])
  have h2 : (1 + ‖u‖) ^ p * ‖u‖ ≤ (1 + ‖u‖) ^ (p + 1) := by
    rw [pow_succ]
    exact mul_le_mul_of_nonneg_left (by linarith) (by positivity)
  calc |f u| ≤ |f 0| + |f u - f 0| := by
        have := abs_add_le (f 0) (f u - f 0)
        simpa using this
    _ ≤ |f 0| * 1 + |L| * ((1 + ‖u‖) ^ p * ‖u‖) := by rw [mul_one, ← mul_assoc]; linarith
    _ ≤ |f 0| * (1 + ‖u‖) ^ (p + 1) + |L| * (1 + ‖u‖) ^ (p + 1) := by
        gcongr
    _ = (|f 0| + |L|) * (1 + ‖u‖) ^ (p + 1) := by ring

lemma PseudoLipschitz.continuous {k : ℕ} {f : (Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ}
    (hf : PseudoLipschitz f L p) : Continuous f := by
  rw [Metric.continuous_iff]
  intro u ε hε
  set K : ℝ := |L| * (2 + 2 * ‖u‖) ^ p + 1
  have hK : 0 < K := by positivity
  refine ⟨min 1 (ε / K), lt_min one_pos (div_pos hε hK), fun u' hu' => ?_⟩
  rw [Real.dist_eq, dist_eq_norm] at *
  have h1 : ‖u' - u‖ < 1 := hu'.trans_le (min_le_left _ _)
  have h2 : ‖u' - u‖ < ε / K := hu'.trans_le (min_le_right _ _)
  have hn : ‖u'‖ ≤ ‖u‖ + 1 := by
    have := norm_le_insert' u' u
    linarith [norm_sub_rev u' u]
  have hb : (1 + ‖u'‖ + ‖u‖) ^ p ≤ (2 + 2 * ‖u‖) ^ p :=
    pow_le_pow_left₀ (by positivity) (by linarith) p
  calc |f u' - f u| ≤ |L| * (1 + ‖u'‖ + ‖u‖) ^ p * ‖u' - u‖ := hf.abs_const u' u
    _ ≤ |L| * (2 + 2 * ‖u‖) ^ p * ‖u' - u‖ := by gcongr
    _ ≤ K * ‖u' - u‖ := by gcongr; linarith
    _ < K * (ε / K) := by gcongr
    _ = ε := by field_simp

/-- u ↦ (1 + ‖u‖)^(q+1) is pseudo-Lipschitz (constant q + 1, degree q). -/
lemma pseudoLipschitz_one_add_norm_pow {k : ℕ} (q : ℕ) :
    PseudoLipschitz (fun u : Fin k → ℝ => (1 + ‖u‖) ^ (q + 1)) (q + 1) q := by
  intro u u'
  have h := abs_pow_sub_pow_le (1 + ‖u‖) (1 + ‖u'‖) (q + 1)
  simp only [Nat.add_sub_cancel] at h
  have hd : |1 + ‖u‖ - (1 + ‖u'‖)| ≤ ‖u - u'‖ := by
    rw [show 1 + ‖u‖ - (1 + ‖u'‖) = ‖u‖ - ‖u'‖ by ring]
    exact abs_norm_sub_norm_le u u'
  have hm : max |1 + ‖u‖| |1 + ‖u'‖| ≤ 1 + ‖u‖ + ‖u'‖ := by
    rw [abs_of_nonneg (by positivity), abs_of_nonneg (by positivity)]
    exact max_le (by linarith [norm_nonneg u']) (by linarith [norm_nonneg u])
  calc |(1 + ‖u‖) ^ (q + 1) - (1 + ‖u'‖) ^ (q + 1)|
      ≤ |1 + ‖u‖ - (1 + ‖u'‖)| * ↑(q + 1) * max |1 + ‖u‖| |1 + ‖u'‖| ^ q := h
    _ ≤ ‖u - u'‖ * ↑(q + 1) * (1 + ‖u‖ + ‖u'‖) ^ q := by
        gcongr
    _ = (↑q + 1) * (1 + ‖u‖ + ‖u'‖) ^ q * ‖u - u'‖ := by push_cast; ring

/-- The square of a pseudo-Lipschitz function is pseudo-Lipschitz (degree 2p + 1). -/
lemma PseudoLipschitz.sq {k : ℕ} {f : (Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hf : PseudoLipschitz f L p) :
    PseudoLipschitz (fun u => f u ^ 2) (2 * (|f 0| + |L|) * |L|) (2 * p + 1) := by
  intro u u'
  set G := |f 0| + |L|
  set s := 1 + ‖u‖ + ‖u'‖
  have hs1 : 1 ≤ s := by have := norm_nonneg u; have := norm_nonneg u'; linarith
  have hgu : |f u| ≤ G * s ^ (p + 1) :=
    (hf.growth u).trans (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity)
      (by linarith [norm_nonneg u']) _) (by positivity))
  have hgu' : |f u'| ≤ G * s ^ (p + 1) :=
    (hf.growth u').trans (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity)
      (by linarith [norm_nonneg u]) _) (by positivity))
  have hdiff := hf.abs_const u u'
  calc |f u ^ 2 - f u' ^ 2| = |f u - f u'| * |f u + f u'| := by
        rw [← abs_mul]; congr 1; ring
    _ ≤ (|L| * s ^ p * ‖u - u'‖) * (2 * G * s ^ (p + 1)) := by
        gcongr
        exact (abs_add_le _ _).trans (by linarith)
    _ = 2 * G * |L| * s ^ (2 * p + 1) * ‖u - u'‖ := by ring

/-! ### Gaussian integrals of pseudo-Lipschitz functions of (u, z) -/

lemma one_add_pow_le (x : ℝ) (hx : 0 ≤ x) (q : ℕ) : (1 + x) ^ q ≤ 2 ^ q * (1 + |x| ^ q) := by
  rw [abs_of_nonneg hx]
  calc (1 + x) ^ q ≤ (2 * max 1 x) ^ q :=
        pow_le_pow_left₀ (by positivity) (by linarith [le_max_left 1 x, le_max_right 1 x]) q
    _ = 2 ^ q * max 1 x ^ q := mul_pow _ _ _
    _ ≤ 2 ^ q * (1 + x ^ q) := by
        gcongr
        rcases le_total 1 x with h | h
        · rw [max_eq_right h]; linarith [one_le_pow₀ (M₀ := ℝ) (n := q) h]
        · rw [max_eq_left h, one_pow]; linarith [pow_nonneg hx q]

lemma integrable_one_add_abs_pow (q : ℕ) (v : NNReal) :
    Integrable (fun z : ℝ => (1 + |z|) ^ q) (gaussianReal 0 v) := by
  refine Integrable.mono' ((integrable_of_growth (f := fun z : ℝ => (1 + |z|) ^ q) (by fun_prop)
    (C := 2 ^ q) (p := q) (fun x => ?_) v)) (by fun_prop)
    (Eventually.of_forall fun x => by rw [Real.norm_eq_abs, abs_of_nonneg (by positivity)])
  rw [abs_of_nonneg (by positivity)]
  have := one_add_pow_le |x| (abs_nonneg x) q
  rwa [abs_abs] at this

lemma sq_mul_pow_succ (G a b : ℝ) (p : ℕ) :
    (G * (a * b) ^ (p + 1)) ^ 2 = G ^ 2 * a ^ (2 * (p + 1)) * b ^ (2 * (p + 1)) := by
  rw [mul_pow, mul_pow, pow_mul, pow_mul, ← mul_pow, ← mul_pow]
  ring

/-- (1 + ‖snoc u z‖) ≤ (1 + ‖u‖)(1 + |z|). -/
lemma one_add_norm_snoc_le {k : ℕ} (u : Fin k → ℝ) (z : ℝ) :
    1 + ‖(Fin.snoc (α := fun _ => ℝ) u z : Fin (k + 1) → ℝ)‖ ≤ (1 + ‖u‖) * (1 + |z|) := by
  have := norm_snoc_le u z
  nlinarith [norm_nonneg u, abs_nonneg z, mul_nonneg (norm_nonneg u) (abs_nonneg z)]

/-- ψ(snoc u ·) is integrable and square integrable under every centred Gaussian. -/
lemma memLp_snoc {k : ℕ} {ψ : (Fin (k + 1) → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hψ : PseudoLipschitz ψ L p)
    (u : Fin k → ℝ) (v : NNReal) :
    MemLp (fun z => ψ (Fin.snoc (α := fun _ => ℝ) u z)) 2 (gaussianReal 0 v) := by
  have hc : Continuous fun z => ψ (Fin.snoc (α := fun _ => ℝ) u z) :=
    hψ.continuous.comp (continuous_const.finSnoc continuous_id)
  rw [memLp_two_iff_integrable_sq hc.aestronglyMeasurable]
  set G := |ψ 0| + |L|
  refine Integrable.mono' (((integrable_one_add_abs_pow (2 * (p + 1)) v).const_mul
    (G ^ 2 * (1 + ‖u‖) ^ (2 * (p + 1))))) (hc.pow 2).aestronglyMeasurable
    (Eventually.of_forall fun z => ?_)
  rw [Real.norm_eq_abs, abs_pow]
  have hg := hψ.growth (Fin.snoc (α := fun _ => ℝ) u z)
  have hb : (1 + ‖(Fin.snoc (α := fun _ => ℝ) u z : Fin (k + 1) → ℝ)‖) ^ (p + 1)
      ≤ ((1 + ‖u‖) * (1 + |z|)) ^ (p + 1) :=
    pow_le_pow_left₀ (by positivity) (one_add_norm_snoc_le u z) _
  calc |ψ (Fin.snoc (α := fun _ => ℝ) u z)| ^ 2
      ≤ (G * ((1 + ‖u‖) * (1 + |z|)) ^ (p + 1)) ^ 2 := by
        gcongr
        exact hg.trans (mul_le_mul_of_nonneg_left hb (by positivity))
    _ = G ^ 2 * (1 + ‖u‖) ^ (2 * (p + 1)) * (1 + |z|) ^ (2 * (p + 1)) := sq_mul_pow_succ _ _ _ _

lemma integrable_snoc {k : ℕ} {ψ : (Fin (k + 1) → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hψ : PseudoLipschitz ψ L p)
    (u : Fin k → ℝ) (v : NNReal) :
    Integrable (fun z => ψ (Fin.snoc (α := fun _ => ℝ) u z)) (gaussianReal 0 v) :=
  (memLp_snoc hψ u v).integrable one_le_two

/-- The conditional average over the new coordinate: u ↦ E ψ(u, Z), Z ~ N(0, v). -/
def condAvg {k : ℕ} (ψ : (Fin (k + 1) → ℝ) → ℝ) (v : NNReal) (u : Fin k → ℝ) : ℝ :=
  ∫ z, ψ (Fin.snoc (α := fun _ => ℝ) u z) ∂(gaussianReal 0 v)

/-- The conditional average of a pseudo-Lipschitz function is pseudo-Lipschitz (same degree). -/
lemma pseudoLipschitz_condAvg {k : ℕ} {ψ : (Fin (k + 1) → ℝ) → ℝ} {L : ℝ} {p : ℕ}
    (hψ : PseudoLipschitz ψ L p) (v : NNReal) :
    PseudoLipschitz (condAvg ψ v) (|L| * 2 ^ p * ∫ z, (1 + |z|) ^ p ∂(gaussianReal 0 v)) p := by
  intro u u'
  set s := 1 + ‖u‖ + ‖u'‖
  have hs : 1 ≤ s := by have := norm_nonneg u; have := norm_nonneg u'; linarith
  have hpt : ∀ z, |ψ (Fin.snoc (α := fun _ => ℝ) u z) - ψ (Fin.snoc (α := fun _ => ℝ) u' z)|
      ≤ |L| * 2 ^ p * s ^ p * ‖u - u'‖ * (1 + |z|) ^ p := by
    intro z
    have h := hψ.abs_const (Fin.snoc (α := fun _ => ℝ) u z) (Fin.snoc (α := fun _ => ℝ) u' z)
    have h1 := norm_snoc_le u z
    have h2 := norm_snoc_le u' z
    have hw : 1 + ‖(Fin.snoc (α := fun _ => ℝ) u z : Fin (k + 1) → ℝ)‖
        + ‖(Fin.snoc (α := fun _ => ℝ) u' z : Fin (k + 1) → ℝ)‖ ≤ 2 * s * (1 + |z|) := by
      nlinarith [abs_nonneg z]
    calc |ψ (Fin.snoc (α := fun _ => ℝ) u z) - ψ (Fin.snoc (α := fun _ => ℝ) u' z)|
        ≤ |L| * (1 + ‖(Fin.snoc (α := fun _ => ℝ) u z : Fin (k + 1) → ℝ)‖
            + ‖(Fin.snoc (α := fun _ => ℝ) u' z : Fin (k + 1) → ℝ)‖) ^ p
          * ‖(Fin.snoc (α := fun _ => ℝ) u z : Fin (k + 1) → ℝ) - Fin.snoc (α := fun _ => ℝ) u' z‖ := h
      _ ≤ |L| * (2 * s * (1 + |z|)) ^ p * ‖u - u'‖ :=
          mul_le_mul (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) hw p) (abs_nonneg L))
            (norm_snoc_sub_left u u' z) (norm_nonneg _) (by positivity)
      _ = |L| * 2 ^ p * s ^ p * ‖u - u'‖ * (1 + |z|) ^ p := by rw [mul_pow, mul_pow]; ring
  have hint := integrable_snoc hψ u v
  have hint' := integrable_snoc hψ u' v
  unfold condAvg
  rw [← integral_sub hint hint']
  refine (abs_integral_le_integral_abs).trans ?_
  calc ∫ z, |ψ (Fin.snoc (α := fun _ => ℝ) u z) - ψ (Fin.snoc (α := fun _ => ℝ) u' z)| ∂(gaussianReal 0 v)
      ≤ ∫ z, |L| * 2 ^ p * s ^ p * ‖u - u'‖ * (1 + |z|) ^ p ∂(gaussianReal 0 v) :=
        integral_mono (hint.sub hint').abs ((integrable_one_add_abs_pow p v).const_mul _) hpt
    _ = |L| * 2 ^ p * (∫ z, (1 + |z|) ^ p ∂(gaussianReal 0 v)) * s ^ p * ‖u - u'‖ := by
        rw [integral_const_mul]; ring

/-- ψ(snoc u (x z)) is integrable under N(0, 1). -/
lemma integrable_snoc_mul {k : ℕ} {ψ : (Fin (k + 1) → ℝ) → ℝ} {L : ℝ} {p : ℕ}
    (hψ : PseudoLipschitz ψ L p) (u : Fin k → ℝ) (x : ℝ) :
    Integrable (fun z => ψ (Fin.snoc (α := fun _ => ℝ) u (x * z))) (gaussianReal 0 1) := by
  have hmap := gaussianReal_map_const_mul (μ := 0) (v := 1) x
  rw [mul_zero] at hmap
  have h : Integrable (fun z => ψ (Fin.snoc (α := fun _ => ℝ) u z)) ((gaussianReal 0 1).map (x * ·)) := by
    rw [hmap]
    exact integrable_snoc hψ u _
  exact h.comp_measurable (measurable_const_mul x)

/-- The conditional average moves with the standard deviation: for √v, √w ≤ R,
    |E ψ(u, √v Z) − E ψ(u, √w Z)| ≤ |L| 2^p (1+R)^p M (1 + ‖u‖)^p |√v − √w|, M = E (1+|Z|)^(p+1). -/
lemma condAvg_sub_le {k : ℕ} {ψ : (Fin (k + 1) → ℝ) → ℝ} {L : ℝ} {p : ℕ}
    (hψ : PseudoLipschitz ψ L p) {v w : NNReal} {R : ℝ} (hv : (NNReal.sqrt v : ℝ) ≤ R)
    (hw : (NNReal.sqrt w : ℝ) ≤ R) (u : Fin k → ℝ) :
    |condAvg ψ v u - condAvg ψ w u| ≤ |L| * 2 ^ p * (1 + R) ^ p
      * (∫ z, (1 + |z|) ^ (p + 1) ∂(gaussianReal 0 1)) * (1 + ‖u‖) ^ p
      * |(NNReal.sqrt v : ℝ) - NNReal.sqrt w| := by
  have hR : 0 ≤ R := (NNReal.coe_nonneg _).trans hv
  set a := (NNReal.sqrt v : ℝ)
  set b := (NNReal.sqrt w : ℝ)
  have ha : 0 ≤ a := NNReal.coe_nonneg _
  have hb : 0 ≤ b := NNReal.coe_nonneg _
  have hc : Continuous fun z => ψ (Fin.snoc (α := fun _ => ℝ) u z) :=
    hψ.continuous.comp (continuous_const.finSnoc continuous_id)
  have hrep : ∀ x : NNReal, condAvg ψ x u
      = ∫ z, ψ (Fin.snoc (α := fun _ => ℝ) u ((NNReal.sqrt x : ℝ) * z)) ∂(gaussianReal 0 1) := by
    intro x
    unfold condAvg
    rw [gaussianReal_eq_map_sqrt x, integral_map (by fun_prop) hc.aestronglyMeasurable]
  have hpt : ∀ z, |ψ (Fin.snoc (α := fun _ => ℝ) u (a * z)) - ψ (Fin.snoc (α := fun _ => ℝ) u (b * z))|
      ≤ |L| * 2 ^ p * (1 + R) ^ p * (1 + ‖u‖) ^ p * |a - b| * (1 + |z|) ^ (p + 1) := by
    intro z
    have h := hψ.abs_const (Fin.snoc (α := fun _ => ℝ) u (a * z)) (Fin.snoc (α := fun _ => ℝ) u (b * z))
    have h1 := norm_snoc_le u (a * z)
    have h2 := norm_snoc_le u (b * z)
    have haz : |a * z| ≤ R * |z| := by rw [abs_mul, abs_of_nonneg ha]; gcongr
    have hbz : |b * z| ≤ R * |z| := by rw [abs_mul, abs_of_nonneg hb]; gcongr
    have hw : 1 + ‖(Fin.snoc (α := fun _ => ℝ) u (a * z) : Fin (k + 1) → ℝ)‖
        + ‖(Fin.snoc (α := fun _ => ℝ) u (b * z) : Fin (k + 1) → ℝ)‖
        ≤ 2 * (1 + ‖u‖) * (1 + R) * (1 + |z|) := by
      nlinarith [abs_nonneg z, norm_nonneg u, mul_nonneg hR (abs_nonneg z),
        mul_nonneg (norm_nonneg u) (mul_nonneg hR (abs_nonneg z)), mul_nonneg (norm_nonneg u) hR,
        mul_nonneg (norm_nonneg u) (abs_nonneg z)]
    have hd : ‖(Fin.snoc (α := fun _ => ℝ) u (a * z) : Fin (k + 1) → ℝ) - Fin.snoc (α := fun _ => ℝ) u (b * z)‖
        ≤ |a - b| * (1 + |z|) := by
      refine (norm_snoc_sub_right u _ _).trans ?_
      rw [← sub_mul, abs_mul]
      gcongr
      linarith
    calc |ψ (Fin.snoc (α := fun _ => ℝ) u (a * z)) - ψ (Fin.snoc (α := fun _ => ℝ) u (b * z))|
        ≤ |L| * (1 + ‖(Fin.snoc (α := fun _ => ℝ) u (a * z) : Fin (k + 1) → ℝ)‖
            + ‖(Fin.snoc (α := fun _ => ℝ) u (b * z) : Fin (k + 1) → ℝ)‖) ^ p
          * ‖(Fin.snoc (α := fun _ => ℝ) u (a * z) : Fin (k + 1) → ℝ)
              - Fin.snoc (α := fun _ => ℝ) u (b * z)‖ := h
      _ ≤ |L| * (2 * (1 + ‖u‖) * (1 + R) * (1 + |z|)) ^ p * (|a - b| * (1 + |z|)) :=
          mul_le_mul (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) hw p) (abs_nonneg L))
            hd (norm_nonneg _) (by positivity)
      _ = |L| * 2 ^ p * (1 + R) ^ p * (1 + ‖u‖) ^ p * |a - b| * (1 + |z|) ^ (p + 1) := by
          rw [mul_pow, mul_pow, mul_pow, pow_succ]; ring
  rw [hrep, hrep]
  rw [← integral_sub (integrable_snoc_mul hψ u a) (integrable_snoc_mul hψ u b)]
  refine (abs_integral_le_integral_abs).trans ?_
  calc ∫ z, |ψ (Fin.snoc (α := fun _ => ℝ) u (a * z)) - ψ (Fin.snoc (α := fun _ => ℝ) u (b * z))|
        ∂(gaussianReal 0 1)
      ≤ ∫ z, |L| * 2 ^ p * (1 + R) ^ p * (1 + ‖u‖) ^ p * |a - b| * (1 + |z|) ^ (p + 1)
          ∂(gaussianReal 0 1) :=
        integral_mono ((integrable_snoc_mul hψ u a).sub (integrable_snoc_mul hψ u b)).abs
          ((integrable_one_add_abs_pow (p + 1) 1).const_mul _) hpt
    _ = _ := by rw [integral_const_mul]; ring

/-- The conditional second moment: for √v ≤ R, E ψ(u, √v Z)² ≤ G² (1+R)^(2(p+1)) M (1 + ‖u‖)^(2(p+1)),
    G = |ψ 0| + |L|, M = E (1+|Z|)^(2(p+1)). -/
lemma condSq_le {k : ℕ} {ψ : (Fin (k + 1) → ℝ) → ℝ} {L : ℝ} {p : ℕ}
    (hψ : PseudoLipschitz ψ L p) {v : NNReal} {R : ℝ} (hv : (NNReal.sqrt v : ℝ) ≤ R) (u : Fin k → ℝ) :
    ∫ z, ψ (Fin.snoc (α := fun _ => ℝ) u z) ^ 2 ∂(gaussianReal 0 v)
      ≤ (|ψ 0| + |L|) ^ 2 * (1 + R) ^ (2 * (p + 1))
        * (∫ z, (1 + |z|) ^ (2 * (p + 1)) ∂(gaussianReal 0 1)) * (1 + ‖u‖) ^ (2 * (p + 1)) := by
  set a := (NNReal.sqrt v : ℝ)
  have ha : 0 ≤ a := NNReal.coe_nonneg _
  have hc : Continuous fun z => ψ (Fin.snoc (α := fun _ => ℝ) u z) ^ 2 :=
    (hψ.continuous.comp (continuous_const.finSnoc continuous_id)).pow 2
  rw [gaussianReal_eq_map_sqrt v, integral_map (by fun_prop) hc.aestronglyMeasurable]
  set G := |ψ 0| + |L|
  have hpt : ∀ z, ψ (Fin.snoc (α := fun _ => ℝ) u (a * z)) ^ 2
      ≤ G ^ 2 * (1 + R) ^ (2 * (p + 1)) * (1 + ‖u‖) ^ (2 * (p + 1)) * (1 + |z|) ^ (2 * (p + 1)) := by
    intro z
    have hg := hψ.growth (Fin.snoc (α := fun _ => ℝ) u (a * z))
    have h1 := one_add_norm_snoc_le u (a * z)
    have haz : 1 + |a * z| ≤ (1 + R) * (1 + |z|) := by
      rw [abs_mul, abs_of_nonneg ha]
      nlinarith [abs_nonneg z, mul_le_mul_of_nonneg_right hv (abs_nonneg z), ha.trans hv]
    have hb : 1 + ‖(Fin.snoc (α := fun _ => ℝ) u (a * z) : Fin (k + 1) → ℝ)‖
        ≤ (1 + ‖u‖) * ((1 + R) * (1 + |z|)) :=
      h1.trans (mul_le_mul_of_nonneg_left haz (by positivity))
    calc ψ (Fin.snoc (α := fun _ => ℝ) u (a * z)) ^ 2
        = |ψ (Fin.snoc (α := fun _ => ℝ) u (a * z))| ^ 2 := (sq_abs _).symm
      _ ≤ (G * ((1 + ‖u‖) * ((1 + R) * (1 + |z|))) ^ (p + 1)) ^ 2 := by
          gcongr
          exact hg.trans (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) hb _) (by positivity))
      _ = G ^ 2 * (1 + R) ^ (2 * (p + 1)) * (1 + ‖u‖) ^ (2 * (p + 1)) * (1 + |z|) ^ (2 * (p + 1)) := by
          rw [sq_mul_pow_succ, mul_pow]; ring
  have hint : Integrable (fun z => ψ (Fin.snoc (α := fun _ => ℝ) u (a * z)) ^ 2) (gaussianReal 0 1) := by
    refine Integrable.mono' ((integrable_one_add_abs_pow (2 * (p + 1)) 1).const_mul
      (G ^ 2 * (1 + R) ^ (2 * (p + 1)) * (1 + ‖u‖) ^ (2 * (p + 1))))
      ((hc.comp (continuous_const_mul a)).aestronglyMeasurable) (Eventually.of_forall fun z => ?_)
    rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
    exact (hpt z).trans_eq (by ring)
  calc ∫ z, ψ (Fin.snoc (α := fun _ => ℝ) u (a * z)) ^ 2 ∂(gaussianReal 0 1)
      ≤ ∫ z, G ^ 2 * (1 + R) ^ (2 * (p + 1)) * (1 + ‖u‖) ^ (2 * (p + 1)) * (1 + |z|) ^ (2 * (p + 1))
          ∂(gaussianReal 0 1) :=
        integral_mono hint ((integrable_one_add_abs_pow (2 * (p + 1)) 1).const_mul _) hpt
    _ = _ := by rw [integral_const_mul]; ring

/-- Chebyshev for independent, not identically distributed coordinates: under the product of m copies of ν,
    P(|(1/m) Σ_i h_i(y_i) − (1/m) Σ_i E h_i| ≥ ε) ≤ Σ_i E h_i² / (m² ε²). -/
lemma cheb_pi (ν : Measure ℝ) [IsProbabilityMeasure ν] {m : ℕ} (h : Fin m → ℝ → ℝ)
    (hh : ∀ i, MemLp (h i) 2 ν) (hm : 0 < m) {ε : ℝ} (hε : 0 < ε) :
    (Measure.pi fun _ : Fin m => ν) {y | ε ≤ |(∑ i, h i (y i)) / m - (∑ i, ∫ x, h i x ∂ν) / m|}
      ≤ ENNReal.ofReal ((∑ i, ∫ x, h i x ^ 2 ∂ν) / (m ^ 2 * ε ^ 2)) := by
  set P := Measure.pi fun _ : Fin m => ν
  have hm' : (m : ℝ) ≠ 0 := by exact_mod_cast hm.ne'
  set g : Fin m → ℝ → ℝ := fun i x => (m : ℝ)⁻¹ * h i x with hg
  set X : (Fin m → ℝ) → ℝ := ∑ i, fun y => g i (y i) with hXdef
  have hXa : ∀ y, X y = ∑ i, g i (y i) := fun y => by simp [X]
  have hX : ∀ y, X y = (∑ i, h i (y i)) / m := by
    intro y
    simp [hXa, g, Finset.mul_sum, div_eq_inv_mul]
  have hmem : ∀ i, MemLp (g i) 2 ν := fun i => (hh i).const_mul _
  have hcomp : ∀ i, MemLp (fun y : Fin m → ℝ => g i (y i)) 2 P :=
    fun i => (hmem i).comp_measurePreserving (measurePreserving_eval _ i)
  have hXL2 : MemLp X 2 P := by
    rw [hXdef]
    exact memLp_finsetSum' _ fun i _ => hcomp i
  have hint : ∀ i, ∫ y, g i (y i) ∂P = (m : ℝ)⁻¹ * ∫ x, h i x ∂ν := by
    intro i
    have h' := integral_map (μ := P) (φ := fun y : Fin m → ℝ => y i) (f := g i)
      (measurable_pi_apply i).aemeasurable
      (by rw [(measurePreserving_eval _ i).map_eq]; exact (hmem i).aestronglyMeasurable)
    rw [(measurePreserving_eval _ i).map_eq] at h'
    rw [← h', integral_const_mul]
  have hmean : P[X] = (∑ i, ∫ x, h i x ∂ν) / m := by
    show ∫ y, X y ∂P = _
    simp_rw [hXa]
    rw [integral_finsetSum _ fun i _ => (hcomp i).integrable one_le_two]
    simp only [hint, ← Finset.mul_sum]
    field_simp
  have hvar : Var[X; P] ≤ (∑ i, ∫ x, h i x ^ 2 ∂ν) / m ^ 2 := by
    rw [hXdef, variance_sum_pi hmem]
    simp only [g, variance_const_mul]
    rw [← Finset.mul_sum, div_eq_inv_mul, inv_pow]
    refine mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun i _ => ?_) (by positivity)
    exact (variance_le_expectation_sq (hh i).aestronglyMeasurable).trans_eq rfl
  have hcheb := meas_ge_le_variance_div_sq hXL2 hε
  rw [hmean] at hcheb
  have hset : {y | ε ≤ |(∑ i, h i (y i)) / m - (∑ i, ∫ x, h i x ∂ν) / m|}
      = {y | ε ≤ |X y - (∑ i, ∫ x, h i x ∂ν) / m|} := by
    ext y
    simp [hX]
  rw [hset]
  refine hcheb.trans (ENNReal.ofReal_le_ofReal ?_)
  calc Var[X; P] / ε ^ 2 ≤ ((∑ i, ∫ x, h i x ^ 2 ∂ν) / m ^ 2) / ε ^ 2 :=
        div_le_div_of_nonneg_right hvar (sq_nonneg ε)
    _ = (∑ i, ∫ x, h i x ^ 2 ∂ν) / (m ^ 2 * ε ^ 2) := by rw [div_div]

/-- Measurability of an average of a pseudo-Lipschitz test function over the coordinates. -/
lemma measurable_avg {Ω : Type*} [MeasurableSpace Ω] {k n : ℕ} {G : Ω → Fin n → Fin k → ℝ}
    (hG : Measurable G) {f : (Fin k → ℝ) → ℝ} (hf : Continuous f) :
    Measurable fun ω => (∑ i, f (G ω i)) / n :=
  (Finset.measurable_sum _ fun i _ => hf.measurable.comp (measurable_pi_apply i |>.comp hG)).div_const _

/-- `(sqrt ((σ² r).toNNReal) : ℝ)` is continuous in r. -/
lemma continuous_sqrt_var (σ : ℝ) : Continuous fun r : ℝ => (NNReal.sqrt (σ ^ 2 * r).toNNReal : ℝ) :=
  NNReal.continuous_coe.comp (NNReal.continuous_sqrt.comp
    (continuous_real_toNNReal.comp (continuous_const.mul continuous_id)))

/-- **One instruction of a NETSOR program (each matrix used once).** For each width n, the previous
    instructions (any probability space Ω n) produce measurable coordinates G n ω i ∈ ℝ^k (i < n) such that
    for every pseudo-Lipschitz f, (1/n) Σ_i f(G_i) → T f in probability. The next instruction draws a fresh
    n × n matrix W with iid N(0, 1) entries (product measure) and appends the coordinate
    g_i = `Ops.linear (σ/√n) W x` i with x_j = φ(G_j), φ pseudo-Lipschitz. Then for every pseudo-Lipschitz
    ψ on ℝ^(k+1), (1/n) Σ_i ψ(G_i, g_i) → T (u ↦ E ψ(u, Z)) in probability, Z ~ N(0, σ² T(φ²)).

    Proof: given the past, the g_i are iid N(0, v̂), v̂ = σ² ms(x) (`map_linear_gaussian`); Chebyshev for the
    independent, non-identical summands ψ(G_i, g_i) (`cheb_pi`) with conditional second moments
    ≤ K (1 + ‖G_i‖)^(2p+2) (`condSq_le`); the conditional mean (1/n) Σ_i E ψ(G_i, √v̂ Z) is within
    K' |√v̂ − √v*| (1/n) Σ_i (1 + ‖G_i‖)^p of (1/n) Σ_i E ψ(G_i, √v* Z) (`condAvg_sub_le`), which converges
    to the target by the hypothesis applied to the pseudo-Lipschitz u ↦ E ψ(u, √v* Z)
    (`pseudoLipschitz_condAvg`); v̂ → v* and the moment averages are controlled by the hypothesis applied
    to φ², (1 + ‖u‖)^(p+1), (1 + ‖u‖)^(2p+2). -/
theorem netsor_step {k : ℕ} {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] (μ : ∀ n, Measure (Ω n))
    [∀ n, IsProbabilityMeasure (μ n)] (G : ∀ n, Ω n → Fin n → Fin k → ℝ) (hG : ∀ n, Measurable (G n))
    (T : ((Fin k → ℝ) → ℝ) → ℝ)
    (hIH : ∀ (f : (Fin k → ℝ) → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz f L p → ∀ δ > 0,
      Tendsto (fun n => μ n {ω | δ ≤ |(∑ i, f (G n ω i)) / n - T f|}) atTop (𝓝 0))
    (σ : ℝ) {φ : (Fin k → ℝ) → ℝ} {Lφ : ℝ} {pφ : ℕ} (hφ : PseudoLipschitz φ Lφ pφ)
    {ψ : (Fin (k + 1) → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hψ : PseudoLipschitz ψ L p) {ε : ℝ} (hε : 0 < ε) :
    Tendsto (fun n => ((μ n).prod (weightLaw n n))
      {z | ε ≤ |(∑ i, ψ (Fin.snoc (α := fun _ => ℝ) (G n z.1 i)
          (Ops.linear (σ / Real.sqrt n) z.2 (fun j => φ (G n z.1 j)) i))) / n
        - T (condAvg ψ (σ ^ 2 * T (fun u => φ u ^ 2)).toNNReal)|}) atTop (𝓝 0) := by
  -- the limit variance, its square root, and the target
  set vs : NNReal := (σ ^ 2 * T (fun u => φ u ^ 2)).toNNReal with hvs
  set c : ℝ := T (condAvg ψ vs) with hc
  set R : ℝ := (NNReal.sqrt vs : ℝ) + 1 with hR
  have hR0 : 0 ≤ R := by positivity
  -- constants of the conditional estimates
  set M1 : ℝ := ∫ z, (1 + |z|) ^ (p + 1) ∂(gaussianReal 0 1)
  set M2 : ℝ := ∫ z, (1 + |z|) ^ (2 * (p + 1)) ∂(gaussianReal 0 1)
  set K2 : ℝ := |L| * 2 ^ p * (1 + R) ^ p * M1 with hK2
  set K3 : ℝ := (|ψ 0| + |L|) ^ 2 * (1 + R) ^ (2 * (p + 1)) * M2 with hK3
  have hM1 : 0 ≤ M1 := integral_nonneg fun z => by positivity
  have hM2 : 0 ≤ M2 := integral_nonneg fun z => by positivity
  have hK2 : 0 ≤ K2 := by positivity
  have hK3 : 0 ≤ K3 := by positivity
  -- test functions for the hypothesis
  set w1 : (Fin k → ℝ) → ℝ := fun u => (1 + ‖u‖) ^ (p + 1)
  set w2 : (Fin k → ℝ) → ℝ := fun u => (1 + ‖u‖) ^ ((2 * p + 1) + 1)
  have hw1 : PseudoLipschitz w1 (p + 1) p := pseudoLipschitz_one_add_norm_pow p
  have hw2 : PseudoLipschitz w2 (((2 * p + 1 : ℕ) : ℝ) + 1) (2 * p + 1) :=
    pseudoLipschitz_one_add_norm_pow (2 * p + 1)
  set A1 : ℝ := |T w1 + 1|
  set A2 : ℝ := |T w2 + 1|
  -- choice of the tolerance on √v̂
  set η : ℝ := min 1 (ε / (3 * (K2 * A1 + 1))) with hη
  have hη0 : 0 < η := lt_min one_pos (div_pos hε (by positivity))
  have hη1 : η ≤ 1 := min_le_left _ _
  have hηK : K2 * η * A1 ≤ ε / 3 := by
    have h1 : η ≤ ε / (3 * (K2 * A1 + 1)) := min_le_right _ _
    have hA : 0 ≤ K2 * A1 := by positivity
    calc K2 * η * A1 = (K2 * A1) * η := by ring
      _ ≤ (K2 * A1) * (ε / (3 * (K2 * A1 + 1))) := mul_le_mul_of_nonneg_left h1 hA
      _ ≤ ε / 3 := by
          rw [mul_div_assoc', div_le_div_iff₀ (by positivity) (by norm_num)]
          nlinarith
  obtain ⟨δ1, hδ1, hsq⟩ := Metric.continuousAt_iff.mp (continuous_sqrt_var σ).continuousAt η hη0
  -- the four events on the previous layers
  set E1 : ∀ n, Set (Ω n) := fun n => {ω | δ1 ≤ |(∑ i, (fun u => φ u ^ 2) (G n ω i)) / n - T (fun u => φ u ^ 2)|}
  set E2 : ∀ n, Set (Ω n) := fun n => {ω | 1 ≤ |(∑ i, w1 (G n ω i)) / n - T w1|}
  set E3 : ∀ n, Set (Ω n) := fun n => {ω | 1 ≤ |(∑ i, w2 (G n ω i)) / n - T w2|}
  set E4 : ∀ n, Set (Ω n) := fun n => {ω | ε / 3 ≤ |(∑ i, condAvg ψ vs (G n ω i)) / n - c|}
  have hφ2 := hφ.sq
  have hcA := pseudoLipschitz_condAvg hψ vs
  have hE1 := hIH _ _ _ hφ2 δ1 hδ1
  have hE2 := hIH _ _ _ hw1 1 one_pos
  have hE3 := hIH _ _ _ hw2 1 one_pos
  have hE4 := hIH _ _ _ hcA (ε / 3) (by linarith)
  have hmE : ∀ n, MeasurableSet (E1 n ∪ E2 n ∪ E3 n ∪ E4 n) := by
    intro n
    refine (((measurableSet_le measurable_const ?_).union (measurableSet_le measurable_const ?_)).union
      (measurableSet_le measurable_const ?_)).union (measurableSet_le measurable_const ?_)
    · exact ((measurable_avg (hG n) (hφ.continuous.pow 2)).sub_const _).abs
    · exact ((measurable_avg (hG n) hw1.continuous).sub_const _).abs
    · exact ((measurable_avg (hG n) hw2.continuous).sub_const _).abs
    · exact ((measurable_avg (hG n) hcA.continuous).sub_const _).abs
  -- the new coordinate, as executed
  set lin : ∀ n, (Fin n → Fin n → ℝ) → Ω n → Fin n → ℝ :=
    fun n W ω => Ops.linear (σ / Real.sqrt n) W (fun j => φ (G n ω j)) with hlin
  have hlinm : ∀ n i, Measurable fun z : Ω n × (Fin n → Fin n → ℝ) => lin n z.2 z.1 i := by
    intro n i
    have hφm : Measurable φ := hφ.continuous.measurable
    have hGn := hG n
    simp only [hlin, Ops.linear_apply]
    refine Measurable.mul_const (Finset.measurable_sum _ fun j _ => ?_) _
    have h1 : Measurable fun z : Ω n × (Fin n → Fin n → ℝ) => z.2 i j := by fun_prop
    have h2 : Measurable fun z : Ω n × (Fin n → Fin n → ℝ) => φ (G n z.1 j) := by fun_prop
    exact h1.mul h2
  have hsnoc : Continuous fun q : (Fin k → ℝ) × ℝ => ψ (Fin.snoc (α := fun _ => ℝ) q.1 q.2) :=
    hψ.continuous.comp (Continuous.finSnoc (A := fun _ => ℝ) continuous_fst continuous_snd)
  have hS : ∀ n, MeasurableSet {z : Ω n × (Fin n → Fin n → ℝ) |
      ε ≤ |(∑ i, ψ (Fin.snoc (α := fun _ => ℝ) (G n z.1 i) (lin n z.2 z.1 i))) / n - c|} := by
    intro n
    refine measurableSet_le measurable_const (((Finset.measurable_sum _ fun i _ => ?_).div_const _).sub_const _).abs
    exact hsnoc.measurable.comp (((measurable_pi_apply i).comp ((hG n).comp measurable_fst)).prodMk (hlinm n i))
  -- the bound for each ω on the previous layers
  have hslice : ∀ n, 0 < n → ∀ ω : Ω n,
      weightLaw n n {W | ε ≤ |(∑ i, ψ (Fin.snoc (α := fun _ => ℝ) (G n ω i) (lin n W ω i))) / n - c|}
        ≤ (E1 n ∪ E2 n ∪ E3 n ∪ E4 n).indicator 1 ω + ENNReal.ofReal (K3 * A2 / (n * (ε / 3) ^ 2)) := by
    intro n hn ω
    by_cases hω : ω ∈ E1 n ∪ E2 n ∪ E3 n ∪ E4 n
    · rw [Set.indicator_of_mem hω]
      exact prob_le_one.trans (le_add_of_nonneg_right zero_le)
    rw [Set.indicator_of_notMem hω, zero_add]
    simp only [Set.mem_union, not_or] at hω
    obtain ⟨⟨⟨h1, h2⟩, h3⟩, h4⟩ := hω
    simp only [E1, E2, E3, E4, Set.mem_ofPred_eq, not_le] at h1 h2 h3 h4
    have hn' : (0 : ℝ) < n := by exact_mod_cast hn
    -- the conditional variance and its square root
    set x : Fin n → ℝ := fun j => φ (G n ω j) with hx
    set vh : NNReal := (σ ^ 2 * Ops.meanSquare n x).toNNReal with hvh
    have hms : Ops.meanSquare n x = (∑ i, (fun u => φ u ^ 2) (G n ω i)) / n := by
      rw [Ops.meanSquare_eq]
    have hsqrt : |(NNReal.sqrt vh : ℝ) - NNReal.sqrt vs| < η := by
      have := hsq (x := Ops.meanSquare n x) (by rw [Real.dist_eq, hms]; exact h1)
      rwa [Real.dist_eq] at this
    have hvhR : (NNReal.sqrt vh : ℝ) ≤ R := by
      have := (abs_lt.mp hsqrt).2
      rw [hR]; linarith
    have hvsR : (NNReal.sqrt vs : ℝ) ≤ R := by rw [hR]; linarith
    have hA1 : (∑ i, w1 (G n ω i)) / n ≤ A1 := by
      have := (abs_lt.mp h2).2
      exact (by linarith : (∑ i, w1 (G n ω i)) / n ≤ T w1 + 1).trans (le_abs_self _)
    have hA2 : (∑ i, w2 (G n ω i)) / n ≤ A2 := by
      have := (abs_lt.mp h3).2
      exact (by linarith : (∑ i, w2 (G n ω i)) / n ≤ T w2 + 1).trans (le_abs_self _)
    -- the law of the new coordinate given ω
    have hlaw := map_linear_gaussian (m := n) (σ / Real.sqrt n) x
    rw [factor_sq_sum] at hlaw
    have hf : Measurable fun W : Fin n → Fin n → ℝ => lin n W ω := by
      rw [measurable_pi_iff]
      intro i
      simp only [hlin, Ops.linear_apply]
      exact Measurable.mul_const (Finset.measurable_sum _ fun j _ =>
        ((measurable_pi_apply j).comp (measurable_pi_apply i)).mul_const _) _
    set hfun : Fin n → ℝ → ℝ := fun i a => ψ (Fin.snoc (α := fun _ => ℝ) (G n ω i) a) with hhfun
    have hB : MeasurableSet {y : Fin n → ℝ | ε ≤ |(∑ i, hfun i (y i)) / n - c|} :=
      measurableSet_le measurable_const (((Finset.measurable_sum _ fun i _ =>
        (hsnoc.comp (continuous_const.prodMk continuous_id)).measurable.comp (measurable_pi_apply i)).div_const _).sub_const _).abs
    have hpre : {W : Fin n → Fin n → ℝ | ε ≤ |(∑ i, ψ (Fin.snoc (α := fun _ => ℝ) (G n ω i) (lin n W ω i))) / n - c|}
        = (fun W => lin n W ω) ⁻¹' {y | ε ≤ |(∑ i, hfun i (y i)) / n - c|} := rfl
    rw [hpre, ← Measure.map_apply hf hB]
    have hlaw' : (weightLaw n n).map (fun W => lin n W ω)
        = Measure.pi fun _ : Fin n => gaussianReal 0 vh := hlaw
    rw [hlaw']
    -- the conditional mean is within 2ε/3 of c
    set mh : ℝ := (∑ i, ∫ a, hfun i a ∂(gaussianReal 0 vh)) / n
    have hmean : |mh - c| < 2 * ε / 3 := by
      have hdiff : |mh - (∑ i, condAvg ψ vs (G n ω i)) / n| ≤ K2 * η * A1 := by
        have : mh - (∑ i, condAvg ψ vs (G n ω i)) / n
            = (∑ i, (condAvg ψ vh (G n ω i) - condAvg ψ vs (G n ω i))) / n := by
          simp only [mh, hhfun, condAvg, Finset.sum_sub_distrib, sub_div]
        rw [this, abs_div, abs_of_pos hn', div_le_iff₀ hn']
        refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
        have hterm : ∀ i, |condAvg ψ vh (G n ω i) - condAvg ψ vs (G n ω i)|
            ≤ K2 * η * w1 (G n ω i) := by
          intro i
          refine (condAvg_sub_le hψ hvhR hvsR (G n ω i)).trans ?_
          have hpw : (1 + ‖G n ω i‖) ^ p ≤ w1 (G n ω i) :=
            pow_le_pow_right₀ (by linarith [norm_nonneg (G n ω i)]) (Nat.le_succ p)
          calc K2 * (1 + ‖G n ω i‖) ^ p * |(NNReal.sqrt vh : ℝ) - NNReal.sqrt vs|
              ≤ K2 * w1 (G n ω i) * η := by gcongr
            _ = K2 * η * w1 (G n ω i) := by ring
        calc ∑ i, |condAvg ψ vh (G n ω i) - condAvg ψ vs (G n ω i)|
            ≤ ∑ i, K2 * η * w1 (G n ω i) := Finset.sum_le_sum fun i _ => hterm i
          _ = K2 * η * ((∑ i, w1 (G n ω i)) / n) * n := by
              rw [← Finset.mul_sum]; field_simp
          _ ≤ K2 * η * A1 * n := by gcongr
      have := abs_sub_le mh ((∑ i, condAvg ψ vs (G n ω i)) / n) c
      linarith
    -- the event forces a deviation ≥ ε/3 from the conditional mean
    have hsub : {y : Fin n → ℝ | ε ≤ |(∑ i, hfun i (y i)) / n - c|}
        ⊆ {y | ε / 3 ≤ |(∑ i, hfun i (y i)) / n - mh|} := by
      intro y hy
      simp only [Set.mem_ofPred_eq] at hy ⊢
      have := abs_sub_le ((∑ i, hfun i (y i)) / n) mh c
      linarith
    refine (measure_mono hsub).trans ?_
    refine (cheb_pi (gaussianReal 0 vh) hfun (fun i => memLp_snoc hψ (G n ω i) vh) hn
      (by linarith : (0 : ℝ) < ε / 3)).trans (ENNReal.ofReal_le_ofReal ?_)
    -- the conditional second moments
    have hsq2 : ∑ i, ∫ a, hfun i a ^ 2 ∂(gaussianReal 0 vh) ≤ K3 * A2 * n := by
      calc ∑ i, ∫ a, hfun i a ^ 2 ∂(gaussianReal 0 vh) ≤ ∑ i, K3 * w2 (G n ω i) := by
            refine Finset.sum_le_sum fun i _ => (condSq_le hψ hvhR (G n ω i)).trans_eq ?_
            show _ = K3 * (1 + ‖G n ω i‖) ^ (2 * p + 1 + 1)
            rw [show 2 * p + 1 + 1 = 2 * (p + 1) by ring]
        _ = K3 * ((∑ i, w2 (G n ω i)) / n) * n := by rw [← Finset.mul_sum]; field_simp
        _ ≤ K3 * A2 * n := by gcongr
    calc (∑ i, ∫ a, hfun i a ^ 2 ∂(gaussianReal 0 vh)) / (n ^ 2 * (ε / 3) ^ 2)
        ≤ K3 * A2 * n / (n ^ 2 * (ε / 3) ^ 2) := by gcongr
      _ = K3 * A2 / (n * (ε / 3) ^ 2) := by
          rw [div_eq_div_iff (by positivity) (by positivity)]; ring
  -- integrate over the previous layers
  have hbound : ∀ n, 0 < n → ((μ n).prod (weightLaw n n))
      {z | ε ≤ |(∑ i, ψ (Fin.snoc (α := fun _ => ℝ) (G n z.1 i) (lin n z.2 z.1 i))) / n - c|}
        ≤ μ n (E1 n) + μ n (E2 n) + μ n (E3 n) + μ n (E4 n) + ENNReal.ofReal (K3 * A2 / (n * (ε / 3) ^ 2)) := by
    intro n hn
    rw [Measure.prod_apply (hS n)]
    calc ∫⁻ ω, weightLaw n n (Prod.mk ω ⁻¹' {z | ε ≤ |(∑ i, ψ (Fin.snoc (α := fun _ => ℝ) (G n z.1 i)
            (lin n z.2 z.1 i))) / n - c|}) ∂μ n
        ≤ ∫⁻ ω, ((E1 n ∪ E2 n ∪ E3 n ∪ E4 n).indicator 1 ω
            + ENNReal.ofReal (K3 * A2 / (n * (ε / 3) ^ 2))) ∂μ n := lintegral_mono fun ω => hslice n hn ω
      _ = μ n (E1 n ∪ E2 n ∪ E3 n ∪ E4 n) + ENNReal.ofReal (K3 * A2 / (n * (ε / 3) ^ 2)) := by
          rw [lintegral_add_right _ measurable_const, lintegral_indicator_one (hmE n), lintegral_const,
            measure_univ, mul_one]
      _ ≤ μ n (E1 n) + μ n (E2 n) + μ n (E3 n) + μ n (E4 n)
            + ENNReal.ofReal (K3 * A2 / (n * (ε / 3) ^ 2)) := by
          refine add_le_add ?_ le_rfl
          refine (measure_union_le _ _).trans ?_
          gcongr
          refine (measure_union_le _ _).trans ?_
          gcongr
          exact measure_union_le _ _
  have hlim : Tendsto (fun n : ℕ => μ n (E1 n) + μ n (E2 n) + μ n (E3 n) + μ n (E4 n)
      + ENNReal.ofReal (K3 * A2 / (n * (ε / 3) ^ 2))) atTop (𝓝 0) := by
    have h5 : Tendsto (fun n : ℕ => ENNReal.ofReal (K3 * A2 / (n * (ε / 3) ^ 2))) atTop (𝓝 0) := by
      rw [← ENNReal.ofReal_zero]
      refine ENNReal.tendsto_ofReal ?_
      have : Tendsto (fun n : ℕ => K3 * A2 / (ε / 3) ^ 2 / (n : ℝ)) atTop (𝓝 0) :=
        tendsto_const_div_atTop_nhds_zero_nat _
      refine this.congr fun n => ?_
      rw [div_div, mul_comm ((ε / 3) ^ 2)]
    simpa using (((hE1.add hE2).add hE3).add hE4).add h5
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hlim
    (Eventually.of_forall fun n => zero_le) ?_
  filter_upwards [eventually_gt_atTop 0] with n hn
  exact hbound n hn

/-! ### The program of `Defs.lean`: induction over instructions -/

theorem progLaw_isProbabilityMeasure (n : ℕ) : ∀ k, IsProbabilityMeasure (progLaw n k)
  | 0 => @Measure.dirac.isProbabilityMeasure (PSpace n 0) _ ()
  | k + 1 => by
      have := progLaw_isProbabilityMeasure n k
      constructor
      show (progLaw n k).prod (weightLaw n n) Set.univ = 1
      rw [← Set.univ_prod_univ, Measure.prod_prod, measure_univ, measure_univ, mul_one]

instance (n k : ℕ) : IsProbabilityMeasure (progLaw n k) := progLaw_isProbabilityMeasure n k

theorem measurable_gvars (σ : ℕ → ℝ) {φ : (k : ℕ) → (Fin k → ℝ) → ℝ} (hφ : ∀ k, Continuous (φ k)) (n : ℕ) :
    ∀ k, Measurable (gvars σ φ n k)
  | 0 => measurable_const
  | k + 1 => by
      have ih := measurable_gvars σ hφ n k
      rw [measurable_pi_iff]
      intro i
      show Measurable fun z : PSpace n k × (Fin n → Fin n → ℝ) =>
        (Fin.snoc (α := fun _ => ℝ) (gvars σ φ n k z.1 i)
          (Ops.linear (σ k / Real.sqrt n) z.2 (fun j => φ k (gvars σ φ n k z.1 j)) i) : Fin (k + 1) → ℝ)
      have hφm : Measurable (φ k) := (hφ k).measurable
      have hlin : Measurable fun z : PSpace n k × (Fin n → Fin n → ℝ) =>
          Ops.linear (σ k / Real.sqrt n) z.2 (fun j => φ k (gvars σ φ n k z.1 j)) i := by
        simp only [Ops.linear_apply]
        refine Measurable.mul_const (Finset.measurable_sum _ fun j _ => ?_) _
        have h1 : Measurable fun z : PSpace n k × (Fin n → Fin n → ℝ) => z.2 i j := by fun_prop
        have h2 : Measurable fun z : PSpace n k × (Fin n → Fin n → ℝ) => φ k (gvars σ φ n k z.1 j) := by
          fun_prop
        exact h1.mul h2
      exact (Continuous.finSnoc (A := fun _ => ℝ) continuous_fst continuous_snd).measurable.comp
        (((measurable_pi_apply i).comp (ih.comp measurable_fst)).prodMk hlin)

theorem gaussIter_progVar_succ (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) (k : ℕ)
    (ψ : (Fin (k + 1) → ℝ) → ℝ) :
    gaussIter (k + 1) (progVar σ φ (k + 1)) ψ
      = gaussIter k (progVar σ φ k)
          (condAvg ψ (σ k ^ 2 * gaussIter k (progVar σ φ k) (fun u => φ k u ^ 2)).toNNReal) := by
  show gaussIter k (Fin.init (progVar σ φ (k + 1))) _ = _
  simp only [progVar, Fin.init_snoc, Fin.snoc_last]
  rfl

/-- **Master theorem for NETSOR programs in which every matrix is used once** (no transposes, no matrix
    reused). Instruction k multiplies a fresh n × n matrix with iid N(0, 1) entries (factor σ k / √n, the
    executed `Ops.linear`) by the vector with coordinates φ k (g^0_j, ..., g^(k-1)_j); every φ k is
    pseudo-Lipschitz. Then for every k and every pseudo-Lipschitz ψ : ℝ^k → ℝ,
    (1/n) Σ_i ψ(g^0_i, ..., g^(k-1)_i) → E ψ(Z^0, ..., Z^(k-1)) in probability as n → ∞, the Z^m independent
    N(0, v m) with v m = σ_m² E φ_m(Z^0, ..., Z^(m-1))² (`gaussIter`, `progVar`). -/
theorem netsor_master (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ)
    (hφ : ∀ k, ∃ L p, PseudoLipschitz (φ k) L p) :
    ∀ k (ψ : (Fin k → ℝ) → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz ψ L p → ∀ ε > 0,
      Tendsto (fun n => progLaw n k {ω | ε ≤ |(∑ i, ψ (gvars σ φ n k ω i)) / n
        - gaussIter k (progVar σ φ k) ψ|}) atTop (𝓝 0)
  | 0 => by
      intro ψ L p _ ε hε
      refine tendsto_const_nhds.congr' ?_
      filter_upwards [eventually_gt_atTop 0] with n hn
      have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
      have hempty : {ω : PSpace n 0 | ε ≤ |(∑ i, ψ (gvars σ φ n 0 ω i)) / n
          - gaussIter 0 (progVar σ φ 0) ψ|} = ∅ := by
        ext ω
        simp only [gvars, gaussIter, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
          Set.mem_ofPred_eq, Set.mem_empty_iff_false, iff_false, not_le]
        rw [mul_div_cancel_left₀ _ hn', sub_self, abs_zero]
        exact hε
      rw [hempty, measure_empty]
  | k + 1 => by
      intro ψ L p hψ ε hε
      obtain ⟨Lφ, pφ, hφk⟩ := hφ k
      have hcont : ∀ m, Continuous (φ m) := fun m => by
        obtain ⟨L', p', h'⟩ := hφ m
        exact h'.continuous
      have h := netsor_step (fun n => progLaw n k) (fun n => gvars σ φ n k)
        (fun n => measurable_gvars σ hcont n k) (gaussIter k (progVar σ φ k))
        (netsor_master σ φ hφ k) (σ k) hφk hψ hε
      rw [gaussIter_progVar_succ]
      exact h

/-! ### The iterated Gaussian integral is the expectation under independent Gaussians -/

lemma one_add_le_prod {k : ℕ} (u : Fin k → ℝ) (m : Fin k) : 1 + |u m| ≤ ∏ j, (1 + |u j|) := by
  rw [← Finset.mul_prod_erase Finset.univ (fun j => 1 + |u j|) (Finset.mem_univ m)]
  have h1 : 1 ≤ ∏ j ∈ Finset.univ.erase m, (1 + |u j|) :=
    Finset.one_le_prod₀ (fun j _ => by linarith [abs_nonneg (u j)])
  nlinarith [abs_nonneg (u m)]

lemma one_add_norm_pow_le_prod {k : ℕ} (u : Fin k → ℝ) (q : ℕ) :
    (1 + ‖u‖) ^ q ≤ ∏ j, (1 + |u j|) ^ q := by
  rw [Finset.prod_pow]
  refine pow_le_pow_left₀ (by positivity) ?_ q
  have hP : 1 ≤ ∏ j, (1 + |u j|) := Finset.one_le_prod₀ (fun j _ => by linarith [abs_nonneg (u j)])
  have : ‖u‖ ≤ ∏ j, (1 + |u j|) - 1 := by
    refine (pi_norm_le_iff_of_nonneg (by linarith)).2 fun m => ?_
    rw [Real.norm_eq_abs]
    linarith [one_add_le_prod u m]
  linarith

/-- A pseudo-Lipschitz function is integrable under a product of centred Gaussians. -/
lemma integrable_pi_gaussian {k : ℕ} {ψ : (Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hψ : PseudoLipschitz ψ L p)
    (v : Fin k → NNReal) : Integrable ψ (Measure.pi fun m => gaussianReal 0 (v m)) := by
  refine Integrable.mono' ((Integrable.fintype_prod (f := fun m (x : ℝ) => (1 + |x|) ^ (p + 1))
    (μ := fun m => gaussianReal 0 (v m)) fun m => integrable_one_add_abs_pow (p + 1) (v m)).const_mul
    (|ψ 0| + |L|)) hψ.continuous.aestronglyMeasurable (Eventually.of_forall fun u => ?_)
  rw [Real.norm_eq_abs]
  exact (hψ.growth u).trans (mul_le_mul_of_nonneg_left (one_add_norm_pow_le_prod u _) (by positivity))

/-- Fubini over the last coordinate of a product of probability measures on ℝ^(k+1). -/
lemma integral_pi_snoc {k : ℕ} (μ : Fin (k + 1) → Measure ℝ) [∀ m, IsProbabilityMeasure (μ m)]
    {f : (Fin (k + 1) → ℝ) → ℝ} (hf : Integrable f (Measure.pi μ)) :
    ∫ x, f x ∂(Measure.pi μ)
      = ∫ u, ∫ a, f (Fin.snoc (α := fun _ => ℝ) u a) ∂(μ (Fin.last k)) ∂(Measure.pi fun j => μ j.castSucc) := by
  have hmp := (measurePreserving_piFinSuccAbove (α := fun _ => ℝ) μ (Fin.last k)).symm
  have hsymm : ∀ z : ℝ × (Fin k → ℝ),
      (MeasurableEquiv.piFinSuccAbove (fun _ => ℝ) (Fin.last k)).symm z
        = Fin.snoc (α := fun _ => ℝ) z.2 z.1 := by
    intro z
    simp [MeasurableEquiv.piFinSuccAbove_symm_apply, Fin.insertNthEquiv, Fin.insertNth_last']
  have hsucc : (fun j : Fin k => μ ((Fin.last k).succAbove j)) = fun j => μ j.castSucc := by
    funext j
    rw [Fin.succAbove_last]
  rw [← hmp.integral_comp' (g := f)]
  have hint : Integrable (fun z => f ((MeasurableEquiv.piFinSuccAbove (fun _ => ℝ) (Fin.last k)).symm z))
      ((μ (Fin.last k)).prod (Measure.pi fun j => μ ((Fin.last k).succAbove j))) :=
    (hmp.integrable_comp_emb (MeasurableEquiv.measurableEmbedding _)).mpr hf
  rw [integral_prod_symm _ hint]
  simp only [hsymm]
  rw [hsucc]

/-- `gaussIter` is the expectation under the product of the Gaussians N(0, v m) (pseudo-Lipschitz ψ). -/
theorem gaussIter_eq_integral : ∀ (k : ℕ) (v : Fin k → NNReal) (ψ : (Fin k → ℝ) → ℝ) (L : ℝ) (p : ℕ),
    PseudoLipschitz ψ L p → gaussIter k v ψ = ∫ u, ψ u ∂(Measure.pi fun m => gaussianReal 0 (v m))
  | 0 => by
      intro v ψ L p _
      rw [Measure.pi_of_empty _ Fin.elim0, integral_dirac]
      rfl
  | k + 1 => by
      intro v ψ L p hψ
      have hIH := gaussIter_eq_integral k (Fin.init v) (condAvg ψ (v (Fin.last k))) _ _
        (pseudoLipschitz_condAvg hψ (v (Fin.last k)))
      show gaussIter k (Fin.init v) (condAvg ψ (v (Fin.last k))) = _
      rw [hIH, integral_pi_snoc (fun m => gaussianReal 0 (v m)) (integrable_pi_gaussian hψ v)]
      rfl

end TensorEngine.Limits
