import Mathlib.Analysis.Calculus.FDeriv.Symmetric
import Mathlib.Analysis.Convex.Integral
import Mathlib.Analysis.SpecialFunctions.Pow.Deriv
import Mathlib.Analysis.SpecialFunctions.JapaneseBracket
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Bounds
import Mathlib.Analysis.Calculus.ContDiff.FiniteDimension
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
import TensorEngine.Proofs.Programs.OuterNG.Partials
import TensorEngine.Proofs.Programs.OuterRate.Master
import TensorEngine.Proofs.Programs.Univ.Backprop.Bound
import TensorEngine.Proofs.Programs.Univ.Lindeberg.Entry
import TensorEngine.Proofs.Programs.Univ.PolySmooth

open MeasureTheory ProbabilityTheory Filter Topology
open scoped ENNReal ContDiff

noncomputable section

namespace TensorEngine.Programs.OuterNG

open OuterAS Univ

/-- A mixed monomial is dominated by the two moments of its total degree. -/
private theorem mixed_pow_bound (a b : ℝ) (i j : ℕ) :
    |a| ^ i * |b| ^ j ≤ |a| ^ (i + j) + |b| ^ (i + j) := by
  rcases le_total |a| |b| with h | h
  · calc
      _ ≤ |b| ^ i * |b| ^ j :=
        mul_le_mul_of_nonneg_right (pow_le_pow_left₀ (abs_nonneg _) h _) (by positivity)
      _ ≤ _ := by
        rw [← pow_add]
        exact le_add_of_nonneg_left (by positivity)
  · calc
      _ ≤ |a| ^ i * |a| ^ j :=
        mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (abs_nonneg _) h _) (by positivity)
      _ ≤ _ := by
        rw [← pow_add]
        exact le_add_of_nonneg_right (by positivity)

/-- A sum costs at most the sum of the individual moments times a power of two. -/
private theorem add_abs_pow_bound (p : ℕ) (a b : ℝ) :
    |a + b| ^ p ≤ (2 : ℝ) ^ p * (|a| ^ p + |b| ^ p) := by
  let c := max |a| |b|
  have hc : |a + b| ≤ 2 * c := by
    have h := abs_add_le a b
    have ha : |a| ≤ c := le_max_left _ _
    have hb : |b| ≤ c := le_max_right _ _
    linarith
  calc
    _ ≤ (2 * c) ^ p := pow_le_pow_left₀ (abs_nonneg _) hc _
    _ ≤ _ := by
      rw [mul_pow]
      apply mul_le_mul_of_nonneg_left _ (by positivity)
      rcases le_total |a| |b| with h | h
      · dsimp [c]
        rw [max_eq_right h]
        exact le_add_of_nonneg_left (by positivity)
      · dsimp [c]
        rw [max_eq_left h]
        exact le_add_of_nonneg_right (by positivity)

/-- Finite moments are closed under addition. -/
private theorem integrable_abs_pow_add {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}
    {f g : Ω → ℝ} {p : ℕ} (hf : Measurable f) (hg : Measurable g)
    (hi : Integrable (fun w => |f w| ^ p) μ) (hj : Integrable (fun w => |g w| ^ p) μ) :
    Integrable (fun w => |f w + g w| ^ p) μ :=
  ((hi.add hj).const_mul ((2 : ℝ) ^ p)).mono'
    ((hf.add hg).abs.pow_const p).aestronglyMeasurable
    (ae_of_all _ fun w => by
      rw [Real.norm_eq_abs, abs_of_nonneg (by positivity)]
      exact add_abs_pow_bound p (f w) (g w))

/-- The absolute moment controls signed monomials of the same total degree. -/
private theorem integrable_mixed_pow {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}
    {f g : Ω → ℝ} {p : ℕ} (hf : Measurable f) (hg : Measurable g)
    (hi : Integrable (fun w => |f w| ^ p) μ) (hj : Integrable (fun w => |g w| ^ p) μ)
    (i j : ℕ) (hp : i + j = p) : Integrable (fun w => f w ^ i * g w ^ j) μ :=
  (hi.add hj).mono' ((hf.pow_const i).mul (hg.pow_const j)).aestronglyMeasurable
    (ae_of_all _ fun w => by
      simpa only [Real.norm_eq_abs, abs_mul, abs_pow, hp, Pi.add_apply] using mixed_pow_bound (f w) (g w) i j)

/-- Differentiate an integrated monomial using a local envelope of its total degree. -/
private theorem hasDerivAt_mixed_moment {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω)
    (S D : Ω → ℝ) (hS : Measurable S) (hD : Measurable D) (i j : ℕ)
    (hs : Integrable (fun w => |S w| ^ (i + 1 + j)) μ)
    (hd : Integrable (fun w => |D w| ^ (i + 1 + j)) μ) (t : ℝ) :
    HasDerivAt (fun u : ℝ => ∫ w, (S w + u * D w) ^ (i + 1) * D w ^ j ∂μ)
      ((i + 1 : ℝ) * ∫ w, (S w + t * D w) ^ i * D w ^ (j + 1) ∂μ) t := by
  let X (u : ℝ) (w : Ω) := S w + u * D w
  let A (w : Ω) := |S w| + (|t| + 1) * |D w|
  let H (u : ℝ) (w : Ω) := X u w ^ (i + 1) * D w ^ j
  let J (u : ℝ) (w : Ω) := (i + 1 : ℝ) * (X u w ^ i * D w ^ (j + 1))
  have hX (u : ℝ) : Measurable (X u) := hS.add (measurable_const.mul hD)
  have hH (u : ℝ) : Measurable (H u) := ((hX u).pow_const _).mul (hD.pow_const _)
  have hJ : Measurable (J t) :=
    measurable_const.mul (((hX t).pow_const _).mul (hD.pow_const _))
  have hscaled (u : ℝ) : Integrable (fun w => |u * D w| ^ (i + 1 + j)) μ := by
    simpa only [abs_mul, mul_pow] using hd.const_mul (|u| ^ (i + 1 + j))
  have hi := integrable_mixed_pow (hX t) hD
    (integrable_abs_pow_add hS (measurable_const.mul hD) hs (hscaled t)) hd (i + 1) j rfl
  have hA : Integrable (fun w => A w ^ (i + 1 + j)) μ := by
    have hscale : Integrable (fun w => abs ((|t| + 1) * |D w|) ^ (i + 1 + j)) μ := by
      simpa only [abs_mul, abs_abs, abs_of_nonneg (by positivity : 0 ≤ |t| + 1), mul_pow] using
        hd.const_mul ((|t| + 1) ^ (i + 1 + j))
    have hsd := integrable_abs_pow_add hS.abs (measurable_const.mul hD.abs)
      (by simpa only [abs_abs] using hs) hscale
    change Integrable (fun w => |A w| ^ (i + 1 + j)) μ at hsd
    have hAn (w : Ω) : |A w| = A w := by
      apply abs_of_nonneg
      dsimp [A]
      positivity
    simpa only [hAn] using hsd
  have hbound : ∀ᵐ w ∂μ, ∀ u ∈ Metric.ball t 1, ‖J u w‖ ≤ (i + 1 : ℝ) * A w ^ (i + 1 + j) := by
    refine ae_of_all _ fun w u hu => ?_
    have hut : |u - t| < 1 := by simpa only [Metric.mem_ball, Real.dist_eq] using hu
    have habsu : |u| ≤ |t| + 1 := by
      have h := abs_add_le (u - t) t
      rw [sub_add_cancel] at h
      linarith
    have hxa : |X u w| ≤ A w := calc
      _ ≤ |S w| + |u| * |D w| := by simpa only [X, abs_mul] using abs_add_le (S w) (u * D w)
      _ ≤ _ := by
        have := mul_le_mul_of_nonneg_right habsu (abs_nonneg (D w))
        dsimp [A]
        linarith
    have hda : |D w| ≤ A w := by
      dsimp [A]
      nlinarith [abs_nonneg (S w), mul_nonneg (abs_nonneg t) (abs_nonneg (D w))]
    simp only [J]
    rw [Real.norm_eq_abs, abs_mul, abs_mul, abs_pow, abs_pow,
      abs_of_nonneg (by positivity : 0 ≤ (i + 1 : ℝ))]
    calc
      _ ≤ (i + 1 : ℝ) * (A w ^ i * A w ^ (j + 1)) :=
        mul_le_mul_of_nonneg_left
          (mul_le_mul (pow_le_pow_left₀ (abs_nonneg _) hxa _)
            (pow_le_pow_left₀ (abs_nonneg _) hda _) (by positivity)
            (pow_nonneg ((abs_nonneg (D w)).trans hda) _)) (by positivity)
      _ = _ := by rw [← pow_add, show i + (j + 1) = i + 1 + j by omega]
  have hdiff : ∀ᵐ w ∂μ, ∀ u ∈ Metric.ball t 1, HasDerivAt (fun v => H v w) (J u w) u := by
    refine ae_of_all _ fun w u _ => ?_
    have hu : HasDerivAt (fun v : ℝ => X v w) (D w) u := by
      simpa [X] using ((hasDerivAt_id u).mul_const (D w)).const_add (S w)
    convert (hu.pow (i + 1)).mul_const (D w ^ j) using 1
    simp only [J, Nat.cast_add, Nat.cast_one, Nat.add_sub_cancel, pow_succ (D w) j]
    ring
  have h := (hasDerivAt_integral_of_dominated_loc_of_deriv_le
    (μ := μ) (F := H) (F' := J) (Metric.ball_mem_nhds t zero_lt_one)
    (Eventually.of_forall fun u => (hH u).aestronglyMeasurable) hi
    hJ.aestronglyMeasurable hbound (hA.const_mul _) hdiff).2
  simpa only [H, X, J, integral_const_mul] using h

/-- Natural even powers are insensitive to the sign of their argument. -/
private theorem abs_pow_two_mul (x : ℝ) (j : ℕ) : |x| ^ (2 * j) = x ^ (2 * j) := by
  rw [pow_mul, pow_mul, sq_abs]

/-- The Hessian term is controlled by Hölder at the two even moments. -/
private theorem mixed_second_moment_le {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω)
    (k : ℕ) (hk : 0 < k) (X D : Ω → ℝ) (hX : Measurable X) (hD : Measurable D)
    (hx : Integrable (fun w => |X w| ^ (2 * k)) μ) (hd : Integrable (fun w => |D w| ^ (2 * k)) μ) :
    ∫ w, X w ^ (2 * k - 2) * D w ^ 2 ∂μ ≤
      (∫ w, |X w| ^ (2 * k) ∂μ) ^ (1 - 1 / (k : ℝ)) *
        (∫ w, |D w| ^ (2 * k) ∂μ) ^ (1 / (k : ℝ)) := by
  by_cases h : k = 1
  · subst k
    simp [sq_abs]
  let a : ℝ := (k : ℝ) / ((k : ℝ) - 1)
  have hk1 : (1 : ℝ) < k := by exact_mod_cast (show 1 < k by omega)
  have ha : 1 < a := (lt_div_iff₀ (by linarith : 0 < (k : ℝ) - 1)).2 (by linarith)
  have har : 1 / a = 1 - 1 / (k : ℝ) := by
    have hkne : (k : ℝ) ≠ 0 := by positivity
    have hk'mne : (k : ℝ) - 1 ≠ 0 := by linarith
    dsimp [a]
    field_simp [hkne, hk'mne] <;> ring
  have hab : a.HolderConjugate (k : ℝ) := by
    refine Real.holderConjugate_iff.mpr ⟨ha, ?_⟩
    simp only [← one_div, har]
    ring
  let f (w : Ω) := |X w| ^ (2 * k - 2)
  let g (w : Ω) := |D w| ^ (2 : ℕ)
  have hf0 (w : Ω) : 0 ≤ f w := pow_nonneg (abs_nonneg _) _
  have hg0 (w : Ω) : 0 ≤ g w := pow_nonneg (abs_nonneg _) _
  have hfa (w : Ω) : f w ^ a = |X w| ^ (2 * k) := by
    have hcast : ((2 * k - 2 : ℕ) : ℝ) = 2 * ((k : ℝ) - 1) := by
      rw [Nat.cast_sub (by omega), Nat.cast_mul]
      norm_num <;> ring
    change (|X w| ^ (2 * k - 2)) ^ a = _
    rw [← Real.rpow_natCast_mul (abs_nonneg _), hcast]
    dsimp only [a]
    have he : 2 * ((k : ℝ) - 1) * ((k : ℝ) / ((k : ℝ) - 1)) = ((2 * k : ℕ) : ℝ) := by
      push_cast
      field_simp [show (k : ℝ) - 1 ≠ 0 by linarith] <;> ring
    rw [he, Real.rpow_natCast]
  have hgb (w : Ω) : g w ^ (k : ℝ) = |D w| ^ (2 * k) := by
    change (|D w| ^ (2 : ℕ)) ^ (k : ℝ) = _
    rw [← Real.rpow_natCast_mul (abs_nonneg _), ← Nat.cast_mul, Real.rpow_natCast]
  have hf : MemLp f (ENNReal.ofReal a) μ := by
    have ha0 : 0 < a := by linarith
    apply (integrable_norm_rpow_iff (p := ENNReal.ofReal a)
      (hX.abs.pow_const (2 * k - 2)).aestronglyMeasurable
      (ENNReal.ofReal_pos.2 ha0).ne' ENNReal.ofReal_ne_top).1
    have hfn : (fun x => ‖f x‖ ^ (ENNReal.ofReal a).toReal) = fun w => |X w| ^ (2 * k) := by
      funext w
      rw [ENNReal.toReal_ofReal ha0.le, Real.norm_of_nonneg (hf0 w), hfa w]
    rw [hfn]
    exact hx
  have hg : MemLp g (ENNReal.ofReal (k : ℝ)) μ := by
    have hk0 : 0 < (k : ℝ) := by positivity
    apply (integrable_norm_rpow_iff (p := ENNReal.ofReal (k : ℝ))
      (hD.abs.pow_const 2).aestronglyMeasurable
      (ENNReal.ofReal_pos.2 hk0).ne' ENNReal.ofReal_ne_top).1
    have hgn : (fun x => ‖g x‖ ^ (ENNReal.ofReal (k : ℝ)).toReal) = fun w => |D w| ^ (2 * k) := by
      funext w
      rw [ENNReal.toReal_ofReal hk0.le, Real.norm_of_nonneg (hg0 w), hgb w]
    rw [hgn]
    exact hd
  have hEven : 2 * k - 2 = 2 * (k - 1) := by omega
  have hh := integral_mul_le_Lp_mul_Lq_of_nonneg hab (ae_of_all _ hf0) (ae_of_all _ hg0) hf hg
  simp only [hfa, hgb, har] at hh
  simpa only [f, g, hEven, abs_pow_two_mul, sq_abs] using hh


/-- The squared L²ᵏ norm grows by at most 2k−1 times the squared norm of a martingale increment. -/
theorem even_moment_increment {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
    (k : ℕ) (hk : 0 < k) (S D : Ω → ℝ) (hS : Measurable S) (hD : Measurable D)
    (hs : Integrable (fun w => |S w| ^ (2 * k)) μ) (hd : Integrable (fun w => |D w| ^ (2 * k)) μ)
    (hc : ∫ w, S w ^ (2 * k - 1) * D w ∂μ = 0) :
    (∫ w, |S w + D w| ^ (2 * k) ∂μ) ^ (1 / (k : ℝ)) ≤
      (∫ w, |S w| ^ (2 * k) ∂μ) ^ (1 / (k : ℝ)) +
        (2 * (k : ℝ) - 1) * (∫ w, |D w| ^ (2 * k) ∂μ) ^ (1 / (k : ℝ)) := by
  let p : ℕ := 2 * k
  let r : ℝ := 1 / (k : ℝ)
  let X (t : ℝ) (w : Ω) := S w + t * D w
  let u (t : ℝ) := ∫ w, X t w ^ p ∂μ
  let A (t : ℝ) := ∫ w, X t w ^ (p - 1) * D w ∂μ
  let H (t : ℝ) := ∫ w, X t w ^ (p - 2) * D w ^ 2 ∂μ
  let m := ∫ w, |D w| ^ p ∂μ
  let L := 2 * ((p : ℝ) - 1) * m ^ r
  have hm : 0 ≤ m := integral_nonneg fun _ => by positivity
  have hp : 2 ≤ p := by
    dsimp [p]
    omega
  have hkR : (1 : ℝ) ≤ k := by exact_mod_cast (show 1 ≤ k by omega)
  have hr : 0 < r := one_div_pos.mpr (by positivity)
  have hr1 : r ≤ 1 := (div_le_iff₀ (by positivity : 0 < (k : ℝ))).2 (by simpa using hkR)
  have huAbs (t : ℝ) : u t = ∫ w, |X t w| ^ p ∂μ := by
    simp only [u, p, abs_pow_two_mul]
  have hu0 (t : ℝ) : 0 ≤ u t := by
    rw [huAbs]
    exact integral_nonneg fun w => by positivity
  have hX (t : ℝ) : Measurable (X t) := hS.add (measurable_const.mul hD)
  have hiX (t : ℝ) : Integrable (fun w => |X t w| ^ p) μ := by
    apply integrable_abs_pow_add hS (measurable_const.mul hD) hs
    have h2 := hd.const_mul (|t| ^ p)
    simpa only [Pi.mul_apply, abs_mul, mul_pow] using h2
  have hp1 : p - 1 + 1 = p := by omega
  have hp2 : p - 2 + 1 = p - 1 := by omega
  have hpcast : ((p - 1 : ℕ) : ℝ) = (p : ℝ) - 1 := by
    exact Nat.cast_pred (by omega)
  have hpcast₁ : ((p - 1 : ℕ) : ℝ) + 1 = p := by rw [hpcast, sub_add_cancel]
  have hpcast₂ : ((p - 2 : ℕ) : ℝ) + 1 = (p : ℝ) - 1 := by
    have h : ((p - 2 : ℕ) : ℝ) + 1 = ((p - 2 + 1 : ℕ) : ℝ) := by push_cast; ring
    rw [h, hp2, hpcast]
  have hu (t : ℝ) : HasDerivAt u ((p : ℝ) * A t) t := by
    have hs' : Integrable (fun w => |S w| ^ (p - 1 + 1 + 0)) μ := by simpa only [Nat.add_zero, hp1] using hs
    have hd' : Integrable (fun w => |D w| ^ (p - 1 + 1 + 0)) μ := by simpa only [Nat.add_zero, hp1] using hd
    have ht := hasDerivAt_mixed_moment μ S D hS hD (p - 1) 0 hs' hd' t
    simpa only [u, A, X, pow_zero, mul_one, Nat.zero_add, pow_one, hp1, hpcast₁] using ht
  have hA (t : ℝ) : HasDerivAt A (((p : ℝ) - 1) * H t) t := by
    have hs' : Integrable (fun w => |S w| ^ (p - 2 + 1 + 1)) μ := by simpa only [hp2, hp1] using hs
    have hd' : Integrable (fun w => |D w| ^ (p - 2 + 1 + 1)) μ := by simpa only [hp2, hp1] using hd
    have ht := hasDerivAt_mixed_moment μ S D hS hD (p - 2) 1 hs' hd' t
    simpa only [A, H, X, pow_one, hp2, hpcast₂] using ht
  have hH (t : ℝ) : H t ≤ (u t) ^ (1 - r) * m ^ r := by
    rw [huAbs]
    exact mixed_second_moment_le μ k hk (X t) D (hX t) hD (hiX t) hd
  have hA0 : A 0 = 0 := by simpa only [A, X, zero_mul, add_zero, p] using hc
  have hrp : r * (p : ℝ) = 2 := by
    dsimp [r, p]
    push_cast
    field_simp [show (k : ℝ) ≠ 0 by positivity] <;> ring
  have regularized (τ : ℝ) (hτ : 0 < τ) :
      (u 1 + τ) ^ r ≤ (u 0 + τ) ^ r + L / 2 := by
    let w (t : ℝ) := u t + τ
    let v (t : ℝ) := r * (w t ^ (r - 1) * ((p : ℝ) * A t))
    let φ (t : ℝ) := w t ^ r
    have hw (t : ℝ) : 0 < w t := add_pos_of_nonneg_of_pos (hu0 t) hτ
    have hφ (t : ℝ) : HasDerivAt φ (v t) t := by
      apply ((Real.hasDerivAt_rpow_const (p := r) (Or.inl (hw t).ne')).comp t
        ((hu t).add_const τ)).congr_deriv
      dsimp only [v]
      ring
    have hv (t : ℝ) : HasDerivAt v
        (r * (((r - 1) * w t ^ (r - 2) * ((p : ℝ) * A t)) * ((p : ℝ) * A t) +
          w t ^ (r - 1) * ((p : ℝ) * (((p : ℝ) - 1) * H t)))) t := by
      have ht : HasDerivAt (fun x => w x ^ (r - 1))
          ((r - 1) * w t ^ (r - 2) * ((p : ℝ) * A t)) t := by
        have ht := (Real.hasDerivAt_rpow_const (p := r - 1) (Or.inl (hw t).ne')).comp t ((hu t).add_const τ)
        rwa [show r - 1 - 1 = r - 2 by ring] at ht
      exact (ht.mul ((hA t).const_mul (p : ℝ))).const_mul r
    have hv0 : v 0 = 0 := by simp [v, hA0]
    have hv_le (t : ℝ) : deriv v t ≤ L := by
      rw [(hv t).deriv]
      have hn : (r - 1) * w t ^ (r - 2) * ((p : ℝ) * A t) * ((p : ℝ) * A t) ≤ 0 := by
        rw [show (r - 1) * w t ^ (r - 2) * ((p : ℝ) * A t) * ((p : ℝ) * A t) =
          ((r - 1) * w t ^ (r - 2)) * ((p : ℝ) * A t) ^ 2 by ring]
        exact mul_nonpos_of_nonpos_of_nonneg
          (mul_nonpos_of_nonpos_of_nonneg (sub_nonpos.mpr hr1) (Real.rpow_nonneg (hw t).le _)) (sq_nonneg _)
      have hpow : w t ^ (r - 1) * w t ^ (1 - r) = 1 := by
        rw [← Real.rpow_add (hw t), show r - 1 + (1 - r) = 0 by ring, Real.rpow_zero]
      have hH' : H t ≤ w t ^ (1 - r) * m ^ r :=
        (hH t).trans (mul_le_mul_of_nonneg_right
          (Real.rpow_le_rpow (hu0 t) (le_add_of_nonneg_right hτ.le) (sub_nonneg.mpr hr1))
          (Real.rpow_nonneg hm _))
      have hpR : 0 ≤ (p : ℝ) - 1 := by exact sub_nonneg.mpr (by exact_mod_cast (show 1 ≤ p by omega))
      calc
        _ ≤ r * (w t ^ (r - 1) * ((p : ℝ) * (((p : ℝ) - 1) * H t))) :=
          mul_le_mul_of_nonneg_left (add_le_of_nonpos_left hn) hr.le
        _ ≤ r * (w t ^ (r - 1) * ((p : ℝ) * (((p : ℝ) - 1) * (w t ^ (1 - r) * m ^ r)))) :=
          mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left
            (mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hH' hpR) (by positivity))
            (Real.rpow_nonneg (hw t).le _)) hr.le
        _ = L := by
          calc
            _ = (r * (p : ℝ)) * ((p : ℝ) - 1) * (w t ^ (r - 1) * w t ^ (1 - r)) * m ^ r := by ring
            _ = L := by simp only [hrp, hpow, mul_one, L]
    have hvdec : Antitone (fun t : ℝ => v t - L * t) := by
      apply antitone_of_deriv_nonpos
      · exact fun t => ((hv t).sub ((hasDerivAt_id t).const_mul L)).differentiableAt
      · intro t
        have ht := (hv t).sub ((hasDerivAt_id t).const_mul L)
        rw [show (fun t => v t - L * t) = v - fun y => L * id y from rfl, ht.deriv, mul_one,
          ← (hv t).deriv]
        exact sub_nonpos.mpr (hv_le t)
    have hvt (t : ℝ) (ht : 0 ≤ t) : v t ≤ L * t := by
      have hh := hvdec ht
      dsimp only at hh
      linarith
    have hφsub (t : ℝ) : HasDerivAt (fun x => φ x - L / 2 * x ^ 2) (v t - L * t) t := by
      refine ((hφ t).sub (((hasDerivAt_id t).pow 2).const_mul (L / 2))).congr_deriv ?_
      norm_num
      ring
    have hφdec : AntitoneOn (fun t : ℝ => φ t - L / 2 * t ^ 2) (Set.Ici 0) := by
      refine antitoneOn_of_deriv_nonpos (convex_Ici 0)
        (fun t _ => (hφsub t).continuousAt.continuousWithinAt)
        (fun t _ => (hφsub t).differentiableAt.differentiableWithinAt) ?_
      intro t ht
      rw [(hφsub t).deriv]
      exact sub_nonpos.mpr (hvt t (interior_subset ht))
    have hh := hφdec (Set.self_mem_Ici : (0 : ℝ) ∈ Set.Ici 0) (show (1 : ℝ) ∈ Set.Ici 0 by norm_num) zero_le_one
    change φ 1 - L / 2 * 1 ^ 2 ≤ φ 0 - L / 2 * 0 ^ 2 at hh
    change φ 1 ≤ φ 0 + L / 2
    linarith only [hh]
  have hlim (t : ℝ) : Tendsto (fun τ : ℝ => (u t + τ) ^ r) (𝓝[>] 0) (𝓝 (u t ^ r)) := by
    have hcont : ContinuousAt (fun τ : ℝ => u t + τ) 0 :=
      (continuous_const.add continuous_id).continuousAt
    have ha : Tendsto (fun τ : ℝ => u t + τ) (𝓝[>] 0) (𝓝 (u t)) := by
      simpa only [add_zero] using hcont.tendsto.mono_left nhdsWithin_le_nhds
    exact (Real.continuousAt_rpow_const (u t) r (Or.inr hr.le)).tendsto.comp ha
  have hpos : ∀ᶠ τ in 𝓝[>] (0 : ℝ), 0 < τ := self_mem_nhdsWithin
  have hle := le_of_tendsto_of_tendsto (hlim 1) ((hlim 0).add_const (L / 2)) (hpos.mono regularized)
  have hL : L / 2 = (2 * (k : ℝ) - 1) * m ^ r := by
    dsimp [L, p]
    push_cast
    ring
  simpa only [hL, huAbs, X, one_mul, zero_mul, add_zero, r, m, p] using hle

/-- Moment integrability is stable under taking differences. -/
private theorem integrable_abs_pow_sub {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}
    {f g : Ω → ℝ} {p : ℕ} (hf : Measurable f) (hg : Measurable g)
    (hi : Integrable (fun w => |f w| ^ p) μ) (hj : Integrable (fun w => |g w| ^ p) μ) :
    Integrable (fun w => |f w - g w| ^ p) μ := by
  have h := integrable_abs_pow_add hf hg.neg hi (by simpa only [Pi.neg_apply, abs_neg] using hj)
  simpa only [Pi.add_apply, Pi.neg_apply, sub_eq_add_neg] using h


/-- A positive integral moment gives a finite first moment on a probability space. -/
private theorem integrable_of_abs_pow {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}
    [IsProbabilityMeasure μ] {f : Ω → ℝ} {p : ℕ} (hp : 0 < p) (hf : Measurable f)
    (h : Integrable (fun x => |f x| ^ p) μ) : Integrable f μ := by
  apply (integrable_norm_iff hf.aestronglyMeasurable).1
  simpa only [pow_one] using integrable_norm_pow_of_le hf.aestronglyMeasurable
    (p := 1) (by omega : 1 ≤ p) (by simpa only [Real.norm_eq_abs] using h)

/-- Jensen contracts an absolute moment when the second coordinate is averaged. -/
private theorem average_abs_pow {Ω Ξ : Type*} [MeasurableSpace Ω] [MeasurableSpace Ξ]
    {μ : Measure Ω} {ν : Measure Ξ} [IsProbabilityMeasure μ] [IsProbabilityMeasure ν]
    {F : Ω × Ξ → ℝ} (hF : Measurable F) {p : ℕ} (hp : 0 < p)
    (h : Integrable (fun z => |F z| ^ p) (μ.prod ν)) :
    Integrable (fun x => |∫ y, F (x, y) ∂ν| ^ p) μ ∧
      ∫ x, |∫ y, F (x, y) ∂ν| ^ p ∂μ ≤ ∫ z, |F z| ^ p ∂μ.prod ν := by
  have h1 := integrable_of_abs_pow hp hF h
  have hbound : ∀ᵐ x ∂μ, |∫ y, F (x, y) ∂ν| ^ p ≤ ∫ y, |F (x, y)| ^ p ∂ν := by
    filter_upwards [h1.prod_right_ae, h.prod_right_ae] with x hx hxp
    have hj := (convexOn_pow (𝕜 := ℝ) p).map_integral_le
      ((continuous_id.pow p).continuousOn) isClosed_Ici
      (f := fun y => |F (x, y)|) (ae_of_all _ fun y => Set.mem_Ici.2 (abs_nonneg _)) (by simpa using hx.norm) hxp
    calc
      _ ≤ (∫ y, |F (x, y)| ∂ν) ^ p := pow_le_pow_left₀ (abs_nonneg _)
        (by simpa only [Real.norm_eq_abs] using norm_integral_le_integral_norm (fun y => F (x, y))) _
      _ ≤ _ := hj
  have hm := hF.stronglyMeasurable.integral_prod_right' (ν := ν)
  have hi : Integrable (fun x => |∫ y, F (x, y) ∂ν| ^ p) μ :=
    h.integral_prod_left.mono' (hm.measurable.abs.pow_const p).aestronglyMeasurable
      (hbound.mono fun x hx => by rwa [Real.norm_eq_abs, abs_of_nonneg (by positivity)])
  refine ⟨hi, ?_⟩
  rw [integral_prod _ h]
  exact integral_mono_ae hi h.integral_prod_left hbound

/-- Transport a real integral along a measure-preserving map. -/
private theorem integral_preserved {Ω Ξ : Type*} [MeasurableSpace Ω] [MeasurableSpace Ξ]
    {μ : Measure Ω} {ν : Measure Ξ} {T : Ω → Ξ} (hT : MeasurePreserving T μ ν)
    {F : Ξ → ℝ} (hF : Integrable F ν) :
    ∫ x, F (T x) ∂μ = ∫ y, F y ∂ν := by
  have hm : AEStronglyMeasurable F (μ.map T) := hT.map_eq.symm ▸ hF.aestronglyMeasurable
  rw [← integral_map hT.measurable.aemeasurable hm, hT.map_eq]

/-- Raising a nonnegative moment root recovers the moment. -/
private theorem moment_root_pow (x : ℝ) (hx : 0 ≤ x) {k : ℕ} (hk : 0 < k) :
    (x ^ (1 / (k : ℝ))) ^ k = x := by
  rw [← Real.rpow_mul_natCast hx, one_div_mul_cancel (by positivity : (k : ℝ) ≠ 0), Real.rpow_one]

/-- A product martingale turns single-entry replacement costs into centered moments. -/
theorem centered_moment_of_replacements {M n : ℕ} (ν : Idx M n → Measure ℝ)
    [∀ e, IsProbabilityMeasure (ν e)] (F : (Idx M n → ℝ) → ℝ) (hF : Measurable F)
    (k : ℕ) (hk : 0 < k) (hi : Integrable (fun W => |F W| ^ (2 * k)) (prodLaw ν))
    (B : ℝ) (hB : 0 ≤ B)
    (h : ∀ e, ∫ z, |F z.1 - F (Function.update z.1 e z.2)| ^ (2 * k)
      ∂((prodLaw ν).prod (ν e)) ≤ B) :
    ∫ W, |F W - ∫ U, F U ∂prodLaw ν| ^ (2 * k) ∂prodLaw ν ≤
      ((2 * (k : ℝ) - 1) * Fintype.card (Idx M n)) ^ k * B := by
  classical
  let W := Idx M n → ℝ
  let μ := prodLaw ν
  let p := 2 * k
  let r : ℝ := 1 / (k : ℝ)
  let L : ℝ := 2 * (k : ℝ) - 1
  let mean (G : W → ℝ) := ∫ X, G X ∂μ
  have hp : 0 < p := by
    dsimp [p]
    omega
  have hL : 0 ≤ L := by
    have : (1 : ℝ) ≤ k := by exact_mod_cast (show 1 ≤ k by omega)
    dsimp [L]
    linarith
  have upd (e : Idx M n) :
      MeasurePreserving (fun z : W × ℝ => Function.update z.1 e z.2) (μ.prod (ν e)) μ := by
    simpa only [Function.update_eq_self] using measurePreserving_update ν e (ν e)
  have exchange (e f : Idx M n) :
      MeasurePreserving (fun z : (W × ℝ) × ℝ => (Function.update z.1.1 e z.2, z.1.2))
        ((μ.prod (ν f)).prod (ν e)) (μ.prod (ν f)) := by
    exact ((upd e).prod (MeasurePreserving.id (ν f))).comp
      ((measurePreserving_prodAssoc μ (ν e) (ν f)).symm.comp
        (((MeasurePreserving.id μ).prod (Measure.measurePreserving_swap (μ := ν f) (ν := ν e))).comp
          (measurePreserving_prodAssoc μ (ν f) (ν e))))
  have hstep (s : Finset (Idx M n)) (G : W → ℝ) (hG : Measurable G)
      (hGi : Integrable (fun X => |G X| ^ p) μ)
      (hs : ∀ X Y : W, (∀ e ∈ s, X e = Y e) → G X = G Y)
      (hcost : ∀ e ∈ s, ∫ z, |G z.1 - G (Function.update z.1 e z.2)| ^ p ∂μ.prod (ν e) ≤ B) :
      (∫ X, |G X - mean G| ^ p ∂μ) ^ r ≤ L * (s.card : ℝ) * B ^ r := by
    induction s using Finset.induction_on generalizing G with
    | empty =>
        have hconst : G = fun _ => G 0 := funext fun X => hs X 0 (by simp)
        rw [hconst]
        simp [mean, r, hp.ne']
        rw [Real.zero_rpow (inv_ne_zero (Nat.cast_ne_zero.2 hk.ne'))]
    | @insert e s he ih =>
        let A (X : W) := ∫ t, G (Function.update X e t) ∂ν e
        let S (X : W) := A X - mean G
        let D (X : W) := G X - A X
        let J (f : Idx M n) (z : W × ℝ) := G z.1 - G (Function.update z.1 f z.2)
        have hJ (f : Idx M n) : Measurable (J f) :=
          (hG.comp measurable_fst).sub (hG.comp (upd f).measurable)
        have hiJ (f : Idx M n) : Integrable (fun z => |J f z| ^ p) (μ.prod (ν f)) :=
          integrable_abs_pow_sub (hG.comp measurable_fst) (hG.comp (upd f).measurable)
            ((measurePreserving_fst (μ := μ) (ν := ν f)).integrable_comp_of_integrable hGi)
            ((upd f).integrable_comp_of_integrable hGi)
        have hGa : Measurable (fun z : W × ℝ => G (Function.update z.1 e z.2)) :=
          hG.comp (upd e).measurable
        have hA : Measurable A := (hGa.stronglyMeasurable.integral_prod_right' (ν := ν e)).measurable
        have hiA : Integrable (fun X => |A X| ^ p) μ :=
          (average_abs_pow hGa hp ((upd e).integrable_comp_of_integrable hGi)).1
        have hG1 := integrable_of_abs_pow hp hG hGi
        have hiGa : Integrable (fun z : W × ℝ => G (Function.update z.1 e z.2)) (μ.prod (ν e)) :=
          (upd e).integrable_comp_of_integrable hG1
        have hmean : mean A = mean G :=
          (integral_prod _ hiGa).symm.trans (integral_preserved (upd e) hG1)
        have hsA (X Y : W) (hXY : ∀ f ∈ s, X f = Y f) : A X = A Y := by
          apply integral_congr_ae
          refine ae_of_all _ fun t => hs _ _ fun f hf => ?_
          rcases Finset.mem_insert.mp hf with rfl | hf
          · simp
          · by_cases hfe : f = e
            · subst f
              simp
            · simpa only [Function.update_of_ne hfe] using hXY f hf
        have hAupdate (X : W) (t : ℝ) : A (Function.update X e t) = A X := by
          apply hsA
          intro f hf
          exact Function.update_of_ne (show f ≠ e from fun hfe => he (hfe ▸ hf)) t X
        have hcostA (f : Idx M n) (hf : f ∈ s) :
            ∫ z, |A z.1 - A (Function.update z.1 f z.2)| ^ p ∂μ.prod (ν f) ≤ B := by
          let T : (W × ℝ) × ℝ → W × ℝ := fun z => (Function.update z.1.1 e z.2, z.1.2)
          have hT : MeasurePreserving T ((μ.prod (ν f)).prod (ν e)) (μ.prod (ν f)) := exchange e f
          have hI := hT.integrable_comp_of_integrable (hiJ f)
          have hC := average_abs_pow ((hJ f).comp hT.measurable) hp hI
          have hiF : Integrable (fun z : W × ℝ => G (Function.update z.1 f z.2)) (μ.prod (ν f)) :=
            (upd f).integrable_comp_of_integrable hG1
          have hiF' := hT.integrable_comp_of_integrable hiF
          have hiG' := hT.integrable_comp_of_integrable
            ((measurePreserving_fst (μ := μ) (ν := ν f)).integrable_comp_of_integrable hG1)
          have hfe : f ≠ e := fun hfe => he (hfe ▸ hf)
          have heq : ∀ᵐ z ∂μ.prod (ν f), A z.1 - A (Function.update z.1 f z.2) =
              ∫ t, J f (T (z, t)) ∂ν e := by
            filter_upwards [hiG'.prod_right_ae, hiF'.prod_right_ae] with z hz hz'
            have hcomm (t : ℝ) : Function.update (Function.update z.1 e t) f z.2 =
                Function.update (Function.update z.1 f z.2) e t := Function.update_comm hfe.symm t z.2 z.1
            simp only [A]
            have hz1 : Integrable (fun t => G (Function.update z.1 e t)) (ν e) := hz
            have hz2 : Integrable (fun t => G (Function.update (Function.update z.1 f z.2) e t)) (ν e) := by
              simpa only [T, Function.comp_apply, hcomm] using hz'
            rw [← integral_sub hz1 hz2]
            exact integral_congr_ae (ae_of_all _ fun t => by simp only [J, T, hcomm])
          calc
            _ = ∫ z, |∫ t, J f (T (z, t)) ∂ν e| ^ p ∂μ.prod (ν f) :=
              integral_congr_ae (heq.mono fun z hz => by rw [hz])
            _ ≤ ∫ z, |J f (T z)| ^ p ∂(μ.prod (ν f)).prod (ν e) := hC.2
            _ = ∫ z, |J f z| ^ p ∂μ.prod (ν f) := integral_preserved hT (hiJ f)
            _ ≤ B := hcost f (Finset.mem_insert_of_mem hf)
        have hDi : Integrable (fun X => |D X| ^ p) μ :=
          integrable_abs_pow_sub hG hA hGi hiA
        have hDb : ∫ X, |D X| ^ p ∂μ ≤ B := by
          have hC := average_abs_pow (hJ e) hp (hiJ e)
          have heq : ∀ᵐ X ∂μ, D X = ∫ t, J e (X, t) ∂ν e := by
            filter_upwards [hiGa.prod_right_ae] with X hX
            simp [J, D, A, integral_sub (integrable_const (G X)) hX]
          have heq' : (fun X => |D X| ^ p) =ᵐ[μ] (fun X => |∫ t, J e (X, t) ∂ν e| ^ p) :=
            heq.mono fun _ hx => congrArg (fun x : ℝ => |x| ^ p) hx
          exact (integral_congr_ae heq').le.trans (hC.2.trans (hcost e (Finset.mem_insert_self _ _)))
        have hSm : Measurable S := hA.sub measurable_const
        have hDm : Measurable D := hG.sub hA
        have hSi : Integrable (fun X => |S X| ^ p) μ :=
          integrable_abs_pow_sub hA measurable_const hiA (integrable_const _)
        let O (X : W) := S X ^ (p - 1) * D X
        have hiO : Integrable O μ := by
          simpa only [O, pow_one] using integrable_mixed_pow hSm hDm hSi hDi (p - 1) 1 (by omega)
        have hc : ∫ X, O X ∂μ = 0 := by
          calc
            _ = ∫ z, O (Function.update z.1 e z.2) ∂μ.prod (ν e) :=
              (integral_preserved (upd e) hiO).symm
            _ = ∫ X, ∫ t, O (Function.update X e t) ∂ν e ∂μ :=
              integral_prod _ ((upd e).integrable_comp_of_integrable hiO)
            _ = ∫ _ : W, (0 : ℝ) ∂μ := by
              apply integral_congr_ae
              filter_upwards [hiGa.prod_right_ae] with X hx
              simp only [O, S, D, hAupdate, integral_const_mul]
              rw [integral_sub hx (integrable_const (A X))]
              simp [A]
            _ = 0 := integral_zero _ _
        have hSbound : (∫ X, |S X| ^ p ∂μ) ^ r ≤ L * (s.card : ℝ) * B ^ r := by
          simpa only [S, hmean] using ih A hA hiA hsA hcostA
        have hDroot : (∫ X, |D X| ^ p ∂μ) ^ r ≤ B ^ r :=
          Real.rpow_le_rpow (integral_nonneg fun _ => by positivity) hDb (one_div_nonneg.mpr (by positivity))
        have hsplit (X : W) : S X + D X = G X - mean G := by
          dsimp [S, D]
          ring
        calc
          _ = (∫ X, |S X + D X| ^ p ∂μ) ^ r := by simp only [hsplit]
          _ ≤ (∫ X, |S X| ^ p ∂μ) ^ r + L * (∫ X, |D X| ^ p ∂μ) ^ r :=
            even_moment_increment μ k hk S D hSm hDm hSi hDi hc
          _ ≤ L * (s.card : ℝ) * B ^ r + L * B ^ r :=
            add_le_add hSbound (mul_le_mul_of_nonneg_left hDroot hL)
          _ = L * ((insert e s).card : ℝ) * B ^ r := by
            rw [Finset.card_insert_of_notMem he, Nat.cast_add, Nat.cast_one]
            ring
  have hr := hstep Finset.univ F hF hi (fun X Y hXY => congrArg F (funext fun e => hXY e (Finset.mem_univ e)))
    (fun e _ => h e)
  let q := ∫ X, |F X - mean F| ^ p ∂μ
  have hq : 0 ≤ q := integral_nonneg fun X => by positivity
  have hr' : q ^ r ≤ (L * Fintype.card (Idx M n)) * B ^ r := by simpa only [Finset.card_univ] using hr
  calc
    _ = (q ^ r) ^ k := (moment_root_pow q hq hk).symm
    _ ≤ ((L * Fintype.card (Idx M n)) * B ^ r) ^ k :=
      pow_le_pow_left₀ (Real.rpow_nonneg hq _) hr' _
    _ = _ := by rw [mul_pow, moment_root_pow B hB hk]

/-- A constant directional derivative on the joint scalar and draw space. -/
private def directional {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (v : E) (F : E → ℝ) (x : E) : ℝ := fderiv ℝ F x v

/-- Smoothness is preserved under constant directional differentiation. -/
private theorem directional_smooth {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    {F : E → ℝ} (hF : ContDiff ℝ ∞ F) (v : E) : ContDiff ℝ ∞ (directional v F) :=
  (hF.fderiv_right (m := ∞) (by simp)).clm_apply contDiff_const

/-- The affine chain rule restricts a joint derivative to a slice. -/
private theorem directional_affine {E Y : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    [NormedAddCommGroup Y] [NormedSpace ℝ Y] {F : Y → ℝ} (hF : ContDiff ℝ ∞ F)
    (L : E →L[ℝ] Y) (b : Y) (v x : E) :
    directional v (fun y => F (L y + b)) x = directional (L v) F (L x + b) := by
  have h := (hF.differentiable (by simp) (L x + b)).hasFDerivAt.comp x (L.hasFDerivAt.add_const b)
  exact congrArg (fun D : E →L[ℝ] ℝ => D v) h.fderiv

/-- Symmetry of the second derivative allows two fixed directions to be exchanged. -/
private theorem directional_comm {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    {F : E → ℝ} (hF : ContDiff ℝ ∞ F) (v w : E) :
    directional v (directional w F) = directional w (directional v F) := by
  funext x
  have hD : DifferentiableAt ℝ (fderiv ℝ F) x :=
    (hF.fderiv_right (m := 1) (by simp)).differentiable (by simp) x
  have happly (a b : E) : directional a (directional b F) x = fderiv ℝ (fderiv ℝ F) x a b := by
    let ev : (E →L[ℝ] ℝ) →L[ℝ] ℝ := ContinuousLinearMap.apply ℝ ℝ b
    have h := ev.hasFDerivAt.comp x hD.hasFDerivAt
    exact congrArg (fun D : E →L[ℝ] ℝ => D a) h.fderiv
  rw [happly, happly]
  exact (hF.contDiffAt.isSymmSndFDerivAt (by simp)).eq v w

/-- Applying a scalar jet commutes with a fixed draw direction. -/
private theorem scalarPartial_joint {d : ℕ} {Y : Type*} [NormedAddCommGroup Y] [NormedSpace ℝ Y]
    (l : List (Fin d)) {F : (Fin d → ℝ) × Y → ℝ} (hF : ContDiff ℝ ∞ F) (v : Y) :
    let G := fun z : (Fin d → ℝ) × Y => scalarPartial l (fun c => F (c, z.2)) z.1
    ContDiff ℝ ∞ G ∧ directional (0, v) G =
      (fun z => scalarPartial l (fun c => directional (0, v) F (c, z.2)) z.1) := by
  induction l generalizing F with
  | nil => exact ⟨hF, rfl⟩
  | cons a l ih =>
      let u : (Fin d → ℝ) × Y := (Pi.single a 1, 0)
      have hsec {H : (Fin d → ℝ) × Y → ℝ} (hH : ContDiff ℝ ∞ H) (y : Y) :
          pdv (fun c => H (c, y)) a = fun c => directional u H (c, y) := by
        funext c
        simpa [pdv, directional, u] using
          (directional_affine hH (ContinuousLinearMap.inl ℝ (Fin d → ℝ) Y) (0, y) (Pi.single a 1) c)
      have h := ih (directional_smooth hF u)
      dsimp only at h ⊢
      simp only [scalarPartial, hsec hF, hsec (directional_smooth hF (0, v))]
      exact ⟨h.1, h.2.trans (by rw [directional_comm hF (0, v) u])⟩

/-- The derivative in the draw slice agrees with the corresponding joint derivative. -/
private theorem directional_draw {d : ℕ} {Y : Type*} [NormedAddCommGroup Y] [NormedSpace ℝ Y]
    {F : (Fin d → ℝ) × Y → ℝ} (hF : ContDiff ℝ ∞ F) (c : Fin d → ℝ) (v y : Y) :
    directional (0, v) F (c, y) = directional v (fun W => F (c, W)) y := by
  simpa using
    (directional_affine hF (ContinuousLinearMap.inr ℝ (Fin d → ℝ) Y) (c, 0) v y).symm

/-- Resample via the zero entry so the other entries retain their product law. -/
theorem replacement_moment {M d : ℕ} {m : ℕ → ℝ}
    (F : (n : ℕ) → (Fin d → ℝ) → (Idx M n → ℝ) → ℝ)
    (hF : ParamTame m (fun n (_ : Unit) c W => F n c W))
    (hD : ParamTame m (fun n (e : Idx M n) c W => (n : ℝ) * dir e (F n c) W))
    (l : List (Fin d)) (k : ℕ) :
    ∃ (C : ℝ) (D : ℕ), ∀ n, 0 < n → ∀ (ν : Idx M n → Measure ℝ),
      (∀ e, InClass m (ν e)) → ∀ e c,
      let G := fun W => scalarPartial l (fun u => F n u W) c
      ∫ z, |G z.1 - G (Function.update z.1 e z.2)| ^ (2 * k) ∂((prodLaw ν).prod (ν e))
        ≤ C * (1 + ‖c‖) ^ D / (n : ℝ) ^ (3 * k) := by
  by_cases hk : k = 0
  · subst k
    refine ⟨1, 0, ?_⟩
    intro n _ ν hν e c
    haveI : ∀ e, IsProbabilityMeasure (ν e) := fun e => (hν e).prob
    simp
  let p := 2 * k
  obtain ⟨A, D, hA⟩ := hD.moments l 0 (2 * p)
  refine ⟨(2 : ℝ) ^ (p + 1) * (|m (2 * p)| + |A|), D, ?_⟩
  intro n hn ν hν e c
  dsimp only
  haveI : ∀ e, IsProbabilityMeasure (ν e) := fun e => (hν e).prob
  let W := Idx M n → ℝ
  let μ := prodLaw ν
  let lam1 := (volume : Measure ℝ).restrict (Set.Ioc 0 1)
  haveI : IsProbabilityMeasure lam1 := ⟨by simp [lam1, Real.volume_Ioc]⟩
  let N := (n : ℝ) * Real.sqrt n
  let v : W := N • Pi.single e 1
  let Φ (z : (Fin d → ℝ) × W) := F n z.1 z.2
  let Ψ (z : (Fin d → ℝ) × W) := scalarPartial l (fun u => F n u z.2) z.1
  let G (X : W) := Ψ (c, X)
  let J (X : W) := scalarPartial l (fun u => (n : ℝ) * dir e (F n u) X) c
  have hp : 0 < p := by
    dsimp [p]
    omega
  have hnR : 0 < (n : ℝ) := Nat.cast_pos.mpr hn
  have hN : 0 < N := mul_pos hnR (Real.sqrt_pos.mpr hnR)
  have hΦ : ContDiff ℝ ∞ Φ := hF.smooth n ()
  have hΨ := scalarPartial_joint l hΦ v
  have hΨsmooth : ContDiff ℝ ∞ Ψ := hΨ.1
  have hG : ContDiff ℝ ∞ G := hΨsmooth.comp (contDiff_const.prodMk contDiff_id)
  have hentry {Q : (Fin d → ℝ) × W → ℝ} (hQ : ContDiff ℝ ∞ Q) (u : Fin d → ℝ) (X : W) :
      directional (0, v) Q (u, X) = (n : ℝ) * dir e (fun Y => Q (u, Y)) X := by
    rw [directional_draw hQ, directional, dir]
    dsimp only [v, N]
    rw [map_smul, smul_eq_mul, mul_assoc]
  have hJ (X : W) : J X = (n : ℝ) * dir e G X := by
    have hh := congrFun hΨ.2 (c, X)
    change directional (0, v) Ψ (c, X) =
      scalarPartial l (fun u => directional (0, v) Φ (u, X)) c at hh
    rw [hentry hΨsmooth] at hh
    simp_rw [hentry hΦ] at hh
    exact hh.symm
  have hJc : Continuous J := by
    rw [show J = fun X => (n : ℝ) * dir e G X from funext hJ]
    exact continuous_const.mul (hG.dir e).continuous
  let H (z : ℝ × W) := z.2 e * J (scaleAt e z.1 z.2)
  have hH : Continuous H :=
    ((continuous_apply e).comp continuous_snd).mul (hJc.comp (continuous_scaleAt_uncurry e))
  let R := |m (2 * p)| + |A|
  let U := R * (1 + ‖c‖) ^ D
  have hU1 : 1 ≤ (1 + ‖c‖) ^ D :=
    one_le_pow₀ (by linarith [norm_nonneg c])
  have hX : Integrable (fun X : W => |X e| ^ (2 * p)) μ :=
    (measurePreserving_eval ν e).integrable_comp_of_integrable ((hν e).mom _).1
  have hXb : ∫ X : W, |X e| ^ (2 * p) ∂μ ≤ m (2 * p) :=
    (integral_preserved (measurePreserving_eval ν e) ((hν e).mom _).1).le.trans ((hν e).mom _).2
  have hsec (t : ℝ) (ht : t ∈ Set.Icc (0 : ℝ) 1) :
      Integrable (fun X : W => |H (t, X)| ^ p) μ ∧ ∫ X : W, |H (t, X)| ^ p ∂μ ≤ U := by
    let ν' := Function.update ν e ((ν e).map (t * ·))
    have hν' : ∀ i, InClass m (ν' i) := inClass_update_map hν ht
    have hmap : MeasurePreserving (scaleAt e t) μ (prodLaw ν') :=
      ⟨(contDiff_scaleAt e t).continuous.measurable, map_scaleAt (ν := ν) e t⟩
    have hMJ : MomLe (prodLaw ν') J (2 * p) (A * (1 + ‖c‖) ^ D) := by
      simpa only [spd] using hA n e c ν' hν' [] (by simp)
    have hi := hmap.integrable_comp_of_integrable hMJ.1
    have hb : ∫ X : W, |J (scaleAt e t X)| ^ (2 * p) ∂μ ≤ A * (1 + ‖c‖) ^ D :=
      (integral_preserved hmap hMJ.1).le.trans hMJ.2
    have hdom (X : W) : |H (t, X)| ^ p ≤ |X e| ^ (2 * p) + |J (scaleAt e t X)| ^ (2 * p) := by
      change |X e * J (scaleAt e t X)| ^ p ≤ _
      rw [abs_mul, mul_pow, show 2 * p = p * 2 by omega,
        pow_mul (|X e|) p 2, pow_mul (|J (scaleAt e t X)|) p 2]
      nlinarith [sq_nonneg (|X e| ^ p - |J (scaleAt e t X)| ^ p),
        sq_nonneg (|X e| ^ p), sq_nonneg (|J (scaleAt e t X)| ^ p)]
    have hiH : Integrable (fun X : W => |H (t, X)| ^ p) μ :=
      (hX.add hi).mono' ((hH.comp (continuous_const.prodMk continuous_id)).abs.pow p).aestronglyMeasurable
        (ae_of_all _ fun X => by
          rw [Real.norm_eq_abs, abs_of_nonneg (pow_nonneg (abs_nonneg _) _)]
          exact hdom X)
    refine ⟨hiH, ?_⟩
    calc
      _ ≤ ∫ X : W, (|X e| ^ (2 * p) + |J (scaleAt e t X)| ^ (2 * p)) ∂μ :=
        integral_mono hiH (hX.add hi) hdom
      _ ≤ m (2 * p) + A * (1 + ‖c‖) ^ D := by
        exact (integral_add hX hi).le.trans (add_le_add hXb hb)
      _ ≤ U := by
        dsimp only [U, R]
        rw [add_mul]
        exact add_le_add ((le_abs_self _).trans (le_mul_of_one_le_right (abs_nonneg _) hU1))
          (mul_le_mul_of_nonneg_right (le_abs_self _) (by positivity))
  have htime : ∀ᵐ t ∂lam1, t ∈ Set.Icc (0 : ℝ) 1 :=
    (ae_restrict_mem (μ := (volume : Measure ℝ)) measurableSet_Ioc).mono
      fun _ ht => ⟨ht.1.le, ht.2⟩
  have hsecAE := htime.mono fun t ht => hsec t ht
  have hHp : Measurable (fun z : ℝ × W => |H z| ^ p) := (hH.abs.pow p).measurable
  have houter : Integrable (fun t => ∫ X : W, |H (t, X)| ^ p ∂μ) lam1 :=
    (integrable_const U).mono' (hHp.stronglyMeasurable.integral_prod_right' (ν := μ)).aestronglyMeasurable
      (hsecAE.mono fun t ht => by
        rw [Real.norm_eq_abs, abs_of_nonneg (integral_nonneg fun _ => by positivity)]
        exact ht.2)
  have hnorm (z : ℝ × W) : ‖|H z| ^ p‖ = |H z| ^ p :=
    Real.norm_of_nonneg (pow_nonneg (abs_nonneg _) _)
  have hiH : Integrable (fun z : ℝ × W => |H z| ^ p) (lam1.prod μ) :=
    (integrable_prod_iff hHp.aestronglyMeasurable).2
      ⟨hsecAE.mono (fun _ h => h.1), by simpa only [hnorm] using houter⟩
  have hiHb : ∫ z : ℝ × W, |H z| ^ p ∂lam1.prod μ ≤ U := by
    rw [integral_prod _ hiH]
    simpa using integral_mono_ae houter (integrable_const U) (hsecAE.mono fun _ h => h.2)
  have hAvg := average_abs_pow (hH.measurable.comp measurable_swap) hp hiH.swap
  let Z (X : W) := G X - G (Function.update X e 0)
  have hz (X : W) : Z X = (∫ t, H (t, X) ∂lam1) / N := by
    change G X - G (Function.update X e 0) = _
    rw [sub_update_zero_eq hn hG e X, intervalIntegral.integral_of_le zero_le_one, ← integral_div]
    apply integral_congr_ae
    refine ae_of_all _ fun t => ?_
    simp only [H, hJ, N]
    field_simp [hnR.ne', (Real.sqrt_pos.mpr hnR).ne'] <;> ring
  have hwidth : N ^ p = (n : ℝ) ^ (3 * k) := by
    dsimp [N, p]
    rw [mul_pow, pow_mul (Real.sqrt (n : ℝ)), Real.sq_sqrt hnR.le, ← pow_add]
    congr 1
    omega
  have hzpow (X : W) : |Z X| ^ p = |∫ t, H (t, X) ∂lam1| ^ p / (n : ℝ) ^ (3 * k) := by
    rw [hz, abs_div, abs_of_pos hN, div_pow, hwidth]
  have hiZ : Integrable (fun X : W => |Z X| ^ p) μ := by
    refine (hAvg.1.const_mul (((n : ℝ) ^ (3 * k))⁻¹)).congr (ae_of_all _ fun X => ?_)
    simp only [hzpow, Function.comp_apply, Prod.swap_prod_mk, div_eq_inv_mul]
  have hZb : ∫ X : W, |Z X| ^ p ∂μ ≤ U / (n : ℝ) ^ (3 * k) := by
    simp_rw [hzpow]
    rw [integral_div]
    apply div_le_div_of_nonneg_right _ (by positivity)
    exact hAvg.2.trans ((integral_preserved
      (Measure.measurePreserving_swap (μ := μ) (ν := lam1)) hiH).le.trans hiHb)
  have hup : MeasurePreserving (fun z : W × ℝ => Function.update z.1 e z.2) (μ.prod (ν e)) μ := by
    simpa only [Function.update_eq_self] using measurePreserving_update ν e (ν e)
  have hfst := measurePreserving_fst (μ := μ) (ν := ν e)
  have hZm : Measurable Z := hG.continuous.measurable.sub
    (hG.continuous.comp (continuous_id.update e continuous_const)).measurable
  have h1 := hfst.integrable_comp_of_integrable hiZ
  have h2 := hup.integrable_comp_of_integrable hiZ
  have hdiff (z : W × ℝ) : G z.1 - G (Function.update z.1 e z.2) =
      Z z.1 - Z (Function.update z.1 e z.2) := by
    simp only [Z, Function.update_idem]
    ring
  change ∫ z : W × ℝ, |G z.1 - G (Function.update z.1 e z.2)| ^ p ∂μ.prod (ν e) ≤ _
  simp_rw [hdiff]
  calc
    _ ≤ ∫ z : W × ℝ, (2 : ℝ) ^ p * (|Z z.1| ^ p + |Z (Function.update z.1 e z.2)| ^ p) ∂μ.prod (ν e) := by
      apply integral_mono (integrable_abs_pow_sub (hZm.comp measurable_fst) (hZm.comp hup.measurable) h1 h2)
        ((h1.add h2).const_mul _)
      intro z
      show |Z z.1 - Z (Function.update z.1 e z.2)| ^ p ≤
        (2 : ℝ) ^ p * (|Z z.1| ^ p + |Z (Function.update z.1 e z.2)| ^ p)
      have hb := add_abs_pow_bound p (Z z.1) (-Z (Function.update z.1 e z.2))
      rw [abs_neg] at hb
      rwa [sub_eq_add_neg]
    _ = (2 : ℝ) ^ p * ((∫ X : W, |Z X| ^ p ∂μ) + ∫ X : W, |Z X| ^ p ∂μ) := by
      rw [integral_const_mul]
      congr 1
      exact (integral_add h1 h2).trans
        (congrArg₂ (· + ·) (integral_preserved hfst hiZ) (integral_preserved hup hiZ))
    _ ≤ (2 : ℝ) ^ p * (U / (n : ℝ) ^ (3 * k) + U / (n : ℝ) ^ (3 * k)) :=
      mul_le_mul_of_nonneg_left (add_le_add hZb hZb) (by positivity)
    _ = _ := by
      rw [pow_succ]
      dsimp only [U, R]
      ring

variable {M V d K : ℕ} (P : PrimitiveProgram M V d) (E : EntryLaws M)
    {f : (Fin (K + K) → ℝ) → ℝ}

/-- Center the executed scalar at its own expectation with the scalar parameters held fixed. -/
def readoutMean (f : (Fin (K + K) → ℝ) → ℝ) (n : ℕ) (c : Fin d → ℝ) : ℝ :=
  ∫ x, P.avg f c x ∂drawLaw E V n

/-- Scalar jets are smooth in the parameter. -/
private theorem contDiff_scalarJet {d : ℕ} (l : List (Fin d))
    {F : (Fin d → ℝ) → ℝ} (hF : ContDiff ℝ ∞ F) : ContDiff ℝ ∞ (scalarPartial l F) := by
  induction l generalizing F with
  | nil => exact hF
  | cons a l ih =>
    exact ih ((hF.fderiv_right (m := ∞) le_rfl).clm_apply contDiff_const)

/-- Average the absolute-value FTC inequality over the choice of base point. -/
private theorem interval_jet_bound {G G' : ℝ → ℝ} (hG : Continuous G) (hG' : Continuous G')
    (hderiv : ∀ y, HasDerivAt G (G' y) y) {b x : ℝ} (hx : x ∈ Set.Icc b (b + 1)) :
    |G x| ≤ (∫ y in Set.Icc b (b + 1), |G y|) + ∫ y in Set.Icc b (b + 1), |G' y| := by
  have hb : b ≤ b + 1 := by linarith
  have hi : IntegrableOn (fun y => |G' y|) (Set.Icc b (b + 1)) :=
    (continuous_abs.comp hG').continuousOn.integrableOn_compact isCompact_Icc
  let B := ∫ y in Set.Icc b (b + 1), |G' y|
  have hdiff (u v : ℝ) (hu : b ≤ u) (hv : v ≤ b + 1) (huv : u ≤ v) :
      |G v - G u| ≤ B := by
    rw [← intervalIntegral.integral_eq_sub_of_hasDerivAt (fun y _ => hderiv y)
      (hG'.intervalIntegrable u v)]
    refine (intervalIntegral.abs_integral_le_integral_abs huv).trans ?_
    rw [intervalIntegral.integral_of_le huv, ← integral_Icc_eq_integral_Ioc]
    exact setIntegral_mono_set hi (ae_of_all _ fun _ => abs_nonneg _)
      (ae_of_all _ fun _ hy => Set.Icc_subset_Icc hu hv hy)
  have hpoint (y : ℝ) (hy : y ∈ Set.Icc b (b + 1)) : |G x| ≤ |G y| + B := by
    have hxy : |G x - G y| ≤ B := by
      rcases le_total y x with hyx | hxy
      · exact hdiff y x hy.1 hx.2 hyx
      · rw [abs_sub_comm]
        exact hdiff x y hx.1 hy.2 hxy
    calc
      |G x| = |(G x - G y) + G y| := by rw [sub_add_cancel]
      _ ≤ |G x - G y| + |G y| := abs_add_le _ _
      _ ≤ |G y| + B := by linarith
  have hint : IntervalIntegrable (fun y => |G y|) volume b (b + 1) :=
    (continuous_abs.comp hG).intervalIntegrable b (b + 1)
  have h := intervalIntegral.integral_mono_on hb
    (intervalIntegrable_const (c := |G x|)) (hint.add (intervalIntegrable_const (c := B))) hpoint
  rw [intervalIntegral.integral_add hint (intervalIntegrable_const (c := B)),
    intervalIntegral.integral_const, intervalIntegral.integral_const,
    intervalIntegral.integral_of_le hb, ← integral_Icc_eq_integral_Ioc] at h
  simpa [show b + 1 - b = 1 by ring, B] using h

/-- Inserting a fixed head shifts each differentiated coordinate by one. -/
private theorem scalarJet_finCons {d : ℕ} (l : List (Fin d))
    {F : (Fin (d + 1) → ℝ) → ℝ} (hF : ContDiff ℝ ∞ F) (s : ℝ) :
    scalarPartial l (fun y => F (Fin.cons s y)) =
      fun y => scalarPartial (l.map Fin.succ) F (Fin.cons s y) := by
  induction l generalizing F with
  | nil => rfl
  | cons a l ih =>
    let L : (Fin d → ℝ) →L[ℝ] (Fin (d + 1) → ℝ) :=
      ContinuousLinearMap.pi (Fin.cons 0 (fun j => ContinuousLinearMap.proj j))
    have hcons (y : Fin d → ℝ) :
        HasFDerivAt (fun v : Fin d → ℝ => (Fin.cons s v : Fin (d + 1) → ℝ)) L y := by
      dsimp only [L]
      apply hasFDerivAt_pi.mpr
      intro i
      refine Fin.cases ?_ (fun j => ?_) i
      · simpa only [Fin.cons_zero] using hasFDerivAt_const (𝕜 := ℝ) s y
      · simpa only [Fin.cons_succ] using
          hasFDerivAt_apply j y
    have hdir : L (Pi.single a 1) = Pi.single a.succ 1 := by
      funext i
      refine Fin.cases ?_ (fun j => ?_) i
      · simp [L, Pi.single_apply, Fin.succ_ne_zero]
      · simp [L, Pi.single_apply]
    have hp : pdv (fun y => F (Fin.cons s y)) a = fun y => pdv F a.succ (Fin.cons s y) := by
      funext y
      have hh := (hF.differentiable (by simp) (Fin.cons s y)).hasFDerivAt.comp y (hcons y)
      rw [pdv, show fderiv ℝ (fun y => F (Fin.cons s y)) y = _ from hh.fderiv]
      change fderiv ℝ F (Fin.cons s y) (L (Pi.single a 1)) = _
      rw [hdir] <;> rfl
    simp only [scalarPartial, List.map_cons, hp]
    exact ih (contDiff_scalarJet [a.succ] hF)

/-- Iterated one-dimensional FTC bounds a cube supremum by integrals of its mixed partials. -/
theorem unit_cube_jet_bound {d : ℕ} (F : (Fin d → ℝ) → ℝ) (hF : ContDiff ℝ ∞ F)
    (b x : Fin d → ℝ) (hx : x ∈ Set.Icc b (b + 1)) :
    |F x| ≤ ∑ r ∈ Finset.range (d + 1), ∑ t : Fin r → Fin d,
      ∫ u in Set.Icc b (b + 1), |scalarPartial (List.ofFn t) F u| := by
  classical
  induction d with
  | zero =>
    have hcube : Set.Icc b (b + 1) = Set.univ := by
      ext y
      exact iff_of_true ⟨le_of_eq (Subsingleton.elim _ _), le_of_eq (Subsingleton.elim _ _)⟩
        (Set.mem_univ y)
    simp only [hcube, Measure.restrict_univ, Measure.volume_pi_eq_dirac x]
    simp [scalarPartial]
  | succ d ih =>
    let μ := (volume : Measure ℝ).restrict (Set.Icc (b 0) (b 0 + 1))
    let ν := (volume : Measure (Fin d → ℝ)).restrict (Set.Icc (Fin.tail b) (Fin.tail b + 1))
    let ρ := (volume : Measure (Fin (d + 1) → ℝ)).restrict (Set.Icc b (b + 1))
    have hproduct {j : ℕ} (v : Fin j → ℝ) :
        (volume : Measure (Fin j → ℝ)).restrict (Set.Icc v (v + 1)) =
          Measure.pi (fun i => (volume : Measure ℝ).restrict (Set.Icc (v i) (v i + 1))) := by
      rw [← Set.pi_univ_Icc, volume_pi, Measure.restrict_pi_pi]
      rfl
    let e : ℝ × (Fin d → ℝ) ≃ᵐ (Fin (d + 1) → ℝ) :=
      (MeasurableEquiv.piFinSuccAbove (fun _ => ℝ) 0).symm
    have he : MeasurePreserving e (μ.prod ν) ρ := by
      rw [show ν = _ from hproduct (Fin.tail b), show ρ = _ from hproduct b]
      simpa only [e, μ, Fin.zero_succAbove, Fin.tail] using
        (measurePreserving_piFinSuccAbove
          (fun i => (volume : Measure ℝ).restrict (Set.Icc (b i) (b i + 1))) 0).symm
    have heq (z : ℝ × (Fin d → ℝ)) : e z = Fin.cons z.1 z.2 := by
      simp only [e, MeasurableEquiv.piFinSuccAbove_symm_apply, Fin.insertNthEquiv, Equiv.coe_fn_mk,
        Fin.insertNth_zero']
    have hsplit (J : (Fin (d + 1) → ℝ) → ℝ) (hJ : Continuous J) :
        Integrable (fun s => ∫ y, J (Fin.cons s y) ∂ν) μ ∧
          (∫ s, ∫ y, J (Fin.cons s y) ∂ν ∂μ) = ∫ u, J u ∂ρ := by
      have hI : Integrable J ρ := hJ.continuousOn.integrableOn_compact isCompact_Icc
      have hprod : Integrable (fun p : ℝ × (Fin d → ℝ) => J (Fin.cons p.1 p.2)) (μ.prod ν) := by
        simpa only [Function.comp_def, heq] using (he.integrable_comp_emb e.measurableEmbedding).2 hI
      refine ⟨hprod.integral_prod_left, ?_⟩
      rw [← he.integral_comp' J]
      simpa only [heq] using (integral_prod _ hprod).symm
    have htail : Fin.tail x ∈ Set.Icc (Fin.tail b) (Fin.tail b + 1) :=
      ⟨fun i => hx.1 i.succ, fun i => hx.2 i.succ⟩
    have hleft (s : ℝ) : ContDiff ℝ ∞ (fun y : Fin d → ℝ => (Fin.cons s y : Fin (d + 1) → ℝ)) := by
      apply contDiff_pi.mpr
      intro i
      refine Fin.cases ?_ (fun j => ?_) i
      · simpa only [Fin.cons_zero] using
          (contDiff_const : ContDiff ℝ ∞ (fun _ : Fin d → ℝ => s))
      · simpa only [Fin.cons_succ] using contDiff_apply ℝ ℝ j
    have hright : ContDiff ℝ ∞ (fun s : ℝ => Fin.cons s (Fin.tail x)) := by
      apply contDiff_pi.mpr
      intro i
      refine Fin.cases ?_ (fun j => ?_) i
      · simp only [Fin.cons_zero]
        exact contDiff_id
      · simpa only [Fin.cons_succ] using
          (contDiff_const : ContDiff ℝ ∞ (fun _ : ℝ => Fin.tail x j))
    have hslice (J : (Fin (d + 1) → ℝ) → ℝ) (hJ : ContDiff ℝ ∞ J) :
        (∫ s, |J (Fin.cons s (Fin.tail x))| ∂μ) ≤
          ∑ r ∈ Finset.range (d + 1), ∑ t : Fin r → Fin d, ∫ u,
            |scalarPartial (List.ofFn (Fin.succ ∘ t)) J u| ∂ρ := by
      let A (r : ℕ) (t : Fin r → Fin d) (s : ℝ) :=
        ∫ y, |scalarPartial (List.ofFn (Fin.succ ∘ t)) J (Fin.cons s y)| ∂ν
      have hA (r : ℕ) (t : Fin r → Fin d) := hsplit
        (fun u => |scalarPartial (List.ofFn (Fin.succ ∘ t)) J u|)
        (continuous_abs.comp (contDiff_scalarJet _ hJ).continuous)
      have hI : Integrable (fun s => |J (Fin.cons s (Fin.tail x))|) μ :=
        (continuous_abs.comp (hJ.comp hright).continuous).continuousOn.integrableOn_compact isCompact_Icc
      have hsum : Integrable (fun s => ∑ r ∈ Finset.range (d + 1), ∑ t : Fin r → Fin d, A r t s) μ :=
        integrable_finsetSum _ fun r _ => integrable_finsetSum _ fun t _ => (hA r t).1
      refine (integral_mono hI hsum (fun s => ?_)).trans_eq ?_
      · have h := ih (fun y => J (Fin.cons s y)) (hJ.comp (hleft s)) _ _ htail
        simpa only [A, ν, scalarJet_finCons _ hJ s, Function.comp_def, ← List.ofFn_comp'] using h
      · rw [integral_finsetSum _ (fun r _ => integrable_finsetSum _ fun t _ => (hA r t).1)]
        refine Finset.sum_congr rfl fun r _ => ?_
        rw [integral_finsetSum _ (fun t _ => (hA r t).1)]
        exact Finset.sum_congr rfl fun t _ => (hA r t).2
    have hderiv (s : ℝ) :
        HasDerivAt (fun v => F (Fin.cons v (Fin.tail x))) (pdv F 0 (Fin.cons s (Fin.tail x))) s := by
      have hlin : HasDerivAt (fun v => Fin.cons v (Fin.tail x)) (Pi.single 0 1) s := by
        apply hasDerivAt_pi.mpr
        intro i
        refine Fin.cases ?_ (fun j => ?_) i
        · simpa [Pi.single_apply] using hasDerivAt_id' s
        · simpa [Pi.single_apply] using hasDerivAt_const s (Fin.tail x j)
      exact (hF.differentiable (by simp) _).hasFDerivAt.comp_hasDerivAt s hlin
    have hd0 : ContDiff ℝ ∞ (pdv F 0) := contDiff_scalarJet [0] hF
    have hline := interval_jet_bound (hF.comp hright).continuous (hd0.comp hright).continuous
      hderiv (show x 0 ∈ Set.Icc (b 0) (b 0 + 1) from ⟨hx.1 0, hx.2 0⟩)
    simp only [Function.comp_apply, Fin.cons_self_tail] at hline
    let T (r : ℕ) (t : Fin r → Fin (d + 1)) := ∫ u, |scalarPartial (List.ofFn t) F u| ∂ρ
    let A (r : ℕ) := ∑ t : Fin r → Fin d, T r (Fin.succ ∘ t)
    let B (r : ℕ) := ∑ t : Fin r → Fin d, T (r + 1) (Fin.cons 0 (Fin.succ ∘ t))
    have hT (r : ℕ) (t : Fin r → Fin (d + 1)) : 0 ≤ T r t := integral_nonneg fun _ => abs_nonneg _
    have hsum {ι : Type} [Fintype ι] (r : ℕ) (j : ι → (Fin r → Fin (d + 1)))
        (hj : Function.Injective j) : ∑ t, T r (j t) ≤ ∑ t, T r t := by
      calc
        ∑ t, T r (j t) = ∑ t ∈ Finset.univ.image j, T r t := by
          rw [Finset.sum_image (fun _ _ _ _ hab => hj hab)]
        _ ≤ ∑ t, T r t :=
          Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) (fun t _ _ => hT r t)
    have hshift {r : ℕ} : Function.Injective (fun t : Fin r → Fin d => Fin.succ ∘ t) := by
      intro a b h
      exact funext fun i => Fin.succ_inj.mp (congrFun h i)
    have hAB (r : ℕ) : A (r + 1) + B r ≤ ∑ t, T (r + 1) t := by
      let j : (Fin (r + 1) → Fin d) ⊕ (Fin r → Fin d) → (Fin (r + 1) → Fin (d + 1)) :=
        Sum.elim (fun t => Fin.succ ∘ t) (fun t => Fin.cons 0 (Fin.succ ∘ t))
      have hj : Function.Injective j := by
        rintro (a | a) (b | b) h
        · exact congrArg Sum.inl (hshift h)
        · exact (Fin.succ_ne_zero (a 0) (by simpa [j] using congrFun h 0)).elim
        · exact (Fin.succ_ne_zero (b 0) (by simpa [j] using (congrFun h 0).symm)).elim
        · exact congrArg Sum.inr (hshift (Fin.cons_right_injective 0 h))
      simpa only [Fintype.sum_sum_type, j, Sum.elim_inl, Sum.elim_inr, A, B] using hsum (r + 1) j hj
    have ha : (∫ s, |F (Fin.cons s (Fin.tail x))| ∂μ) ≤ ∑ r ∈ Finset.range (d + 1), A r :=
      hslice F hF
    have hb : (∫ s, |pdv F 0 (Fin.cons s (Fin.tail x))| ∂μ) ≤ ∑ r ∈ Finset.range (d + 1), B r := by
      simpa only [B, T, List.ofFn_cons, scalarPartial] using hslice (pdv F 0) hd0
    calc
      |F x| ≤ (∑ r ∈ Finset.range (d + 1), A r) + ∑ r ∈ Finset.range (d + 1), B r :=
        hline.trans (add_le_add ha hb)
      _ ≤ (∑ r ∈ Finset.range (d + 2), A r) + ∑ r ∈ Finset.range (d + 1), B r := by
        rw [Finset.sum_range_succ A (d + 1)]
        have hA : 0 ≤ A (d + 1) := Finset.sum_nonneg fun t _ => hT (d + 1) (Fin.succ ∘ t)
        linarith
      _ = A 0 + ∑ r ∈ Finset.range (d + 1), (A (r + 1) + B r) := by
        rw [Finset.sum_range_succ' A (d + 1), Finset.sum_add_distrib]
        ring
      _ ≤ ∑ r ∈ Finset.range (d + 2), ∑ t, T r t := by
        rw [Finset.sum_range_succ' (fun r => ∑ t, T r t) (d + 1)]
        rw [add_comm (A 0)]
        exact add_le_add (Finset.sum_le_sum fun r _ => hAB r) (hsum 0 _ hshift)

/-- Concatenating jet lists applies the right list after the left list. -/
private theorem scalarJet_append {d : ℕ} (l r : List (Fin d)) (F : (Fin d → ℝ) → ℝ) :
    scalarPartial (l ++ r) F = scalarPartial r (scalarPartial l F) := by
  induction l generalizing F with
  | nil => rfl
  | cons a l ih => exact ih (pdv F a)

/-- A derivative on the scalar tuple is determined by its coordinate values. -/
private theorem linear_apply_eq_sum {d : ℕ} (L : (Fin d → ℝ) →L[ℝ] ℝ) (v : Fin d → ℝ) :
    L v = ∑ a, v a * L (Pi.single a 1) := by
  have hv : (∑ a, v a • Pi.single a (1 : ℝ)) = v := by
    funext j
    rw [Finset.sum_apply]
    refine (Finset.sum_eq_single j (fun a _ ha => ?_) (by simp)).trans ?_
    · simp [Pi.smul_apply, Pi.single_apply, ha, Ne.symm ha]
    · simp
  calc
    L v = L (∑ a, v a • Pi.single a 1) := congrArg L hv.symm
    _ = ∑ a, v a * L (Pi.single a 1) := by simp [map_sum, smul_eq_mul]

/-- The sum of absolute coordinate derivatives bounds the operator norm for the sup norm. -/
private theorem linear_norm_le_coord_sum {d : ℕ} (L : (Fin d → ℝ) →L[ℝ] ℝ) :
    ‖L‖ ≤ ∑ a, |L (Pi.single a 1)| := by
  refine L.opNorm_le_bound (Finset.sum_nonneg fun _ _ => abs_nonneg _) fun v => ?_
  calc
    ‖L v‖ = |∑ a, v a * L (Pi.single a 1)| := by rw [linear_apply_eq_sum, Real.norm_eq_abs]
    _ ≤ ∑ a, |v a * L (Pi.single a 1)| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ (∑ a, |L (Pi.single a 1)|) * ‖v‖ := by
      rw [Finset.sum_mul]
      refine Finset.sum_le_sum fun a _ => ?_
      rw [abs_mul, mul_comm |v a|]
      exact mul_le_mul_of_nonneg_left (by simpa only [Real.norm_eq_abs] using norm_le_pi_norm v a)
        (abs_nonneg _)

/-- A parameter section differentiates in the first factor of the product. -/
private theorem hasFDerivAt_section {A : Type*} [NormedAddCommGroup A] [NormedSpace ℝ A]
    {d : ℕ} {H : (Fin d → ℝ) × A → ℝ} (hH : ContDiff ℝ ∞ H) (c : Fin d → ℝ) (w : A) :
    HasFDerivAt (fun u => H (u, w))
      ((fderiv ℝ H (c, w)).comp (ContinuousLinearMap.inl ℝ (Fin d → ℝ) A)) c := by
  have hsection : HasFDerivAt (fun u : Fin d → ℝ => (u, w))
      (ContinuousLinearMap.inl ℝ (Fin d → ℝ) A) c := by
    exact (hasFDerivAt_id (𝕜 := ℝ) c).prodMk (hasFDerivAt_const w c)
  exact ((hH.differentiable (by simp) (c, w)).hasFDerivAt).comp c hsection

/-- Taking a fixed parameter jet preserves joint smoothness. -/
private theorem contDiff_scalarPartial {A : Type*} [NormedAddCommGroup A] [NormedSpace ℝ A]
    {d : ℕ} (l : List (Fin d)) {H : (Fin d → ℝ) × A → ℝ} (hH : ContDiff ℝ ∞ H) :
    ContDiff ℝ ∞ (fun z : (Fin d → ℝ) × A => scalarPartial l (fun u => H (u, z.2)) z.1) := by
  induction l generalizing H with
  | nil => exact hH
  | cons a l ih =>
    let J := fun z => fderiv ℝ H z (Pi.single a 1, 0)
    have hJ : ContDiff ℝ ∞ J := (hH.fderiv_right (m := ∞) le_rfl).clm_apply contDiff_const
    have hsection (w : A) : pdv (fun u => H (u, w)) a = fun u => J (u, w) := by
      funext u
      rw [pdv, (hasFDerivAt_section hH u w).fderiv] <;> rfl
    convert ih hJ using 1
    funext z
    exact congrArg (fun G => scalarPartial l G z.1) (hsection z.2)

/-- Integrate smooth jets using a local envelope obtained from their cube averages. -/
private theorem integrated_jet_smooth {Ω : Type*} [NormedAddCommGroup Ω] [NormedSpace ℝ Ω]
    [MeasurableSpace Ω] [BorelSpace Ω] [SecondCountableTopology Ω]
    {d : ℕ} (μ : Measure Ω) [IsFiniteMeasure μ] {H : (Fin d → ℝ) × Ω → ℝ}
    (hH : ContDiff ℝ ∞ H)
    (hMom : ∀ l : List (Fin d), ∃ (C : ℝ) (D : ℕ), ∀ c,
      Integrable (fun w => |scalarPartial l (fun u => H (u, w)) c|) μ ∧
      ∫ w, |scalarPartial l (fun u => H (u, w)) c| ∂μ ≤ C * (1 + ‖c‖) ^ D) :
    ContDiff ℝ ∞ (fun c => ∫ w, H (c, w) ∂μ) ∧
      ∀ l c, scalarPartial l (fun u => ∫ w, H (u, w) ∂μ) c =
        ∫ w, scalarPartial l (fun u => H (u, w)) c ∂μ := by
  classical
  let J (l : List (Fin d)) (z : (Fin d → ℝ) × Ω) := scalarPartial l (fun u => H (u, z.2)) z.1
  let G (l : List (Fin d)) (u : Fin d → ℝ) := ∫ w, J l (u, w) ∂μ
  have hJ (l : List (Fin d)) : ContDiff ℝ ∞ (J l) := contDiff_scalarPartial l hH
  have hJc (l : List (Fin d)) (u : Fin d → ℝ) : Continuous (fun w => J l (u, w)) :=
    (hJ l).continuous.comp (continuous_const.prodMk continuous_id)
  have hI (l : List (Fin d)) (u : Fin d → ℝ) : Integrable (fun w => J l (u, w)) μ := by
    obtain ⟨C, D, hCD⟩ := hMom l
    exact ((hCD u).1).mono' (hJc l u).aestronglyMeasurable
      (ae_of_all _ fun _ => (Real.norm_eq_abs _).le)
  have hD (l : List (Fin d)) (c : Fin d → ℝ) : ∃ L : (Fin d → ℝ) →L[ℝ] ℝ,
      HasFDerivAt (G l) L c ∧ ∀ v, L v = ∑ a, v a * G (l ++ [a]) c := by
    let b : Fin d → ℝ := fun i => c i - 1 / 2
    let s := Set.Icc b (b + 1)
    let ν := (volume : Measure (Fin d → ℝ)).restrict s
    have hsub : Metric.ball c (1 / 2 : ℝ) ⊆ s := by
      intro u hu
      have hdist : ‖u - c‖ < (1 / 2 : ℝ) := by simpa only [Metric.mem_ball, dist_eq_norm] using hu
      have hcoord (i : Fin d) : |u i - c i| < (1 / 2 : ℝ) :=
        lt_of_le_of_lt (by simpa only [Pi.sub_apply, Real.norm_eq_abs] using norm_le_pi_norm (u - c) i) hdist
      refine ⟨fun i => ?_, fun i => ?_⟩
      · change c i - 1 / 2 ≤ u i
        linarith [(abs_lt.mp (hcoord i)).1]
      · change u i ≤ c i - 1 / 2 + 1
        linarith [(abs_lt.mp (hcoord i)).2]
    have hN : s ∈ 𝓝 c := Filter.mem_of_superset (Metric.ball_mem_nhds c (by norm_num)) hsub
    have hsize (u : Fin d → ℝ) (hu : u ∈ s) : ‖u‖ ≤ ‖b‖ + 1 := by
      have hb₀ : 0 ≤ ‖b‖ + 1 := by positivity
      apply (pi_norm_le_iff_of_nonneg hb₀).2
      intro i
      rw [Real.norm_eq_abs, abs_le]
      have hb : |b i| ≤ ‖b‖ := by simpa only [Real.norm_eq_abs] using norm_le_pi_norm b i
      have hlo : b i ≤ u i := hu.1 i
      have hhi : u i ≤ b i + 1 := hu.2 i
      exact ⟨by linarith [(abs_le.mp hb).1], by linarith [(abs_le.mp hb).2]⟩
    have hInt (l' : List (Fin d)) : Integrable (fun w => ∫ u, |J l' (u, w)| ∂ν) μ := by
      obtain ⟨C, D, hCD⟩ := hMom l'
      have hj : AEStronglyMeasurable (fun z => |J l' z|) (ν.prod μ) :=
        (continuous_abs.comp (hJ l').continuous).aestronglyMeasurable
      have hu : Integrable (fun u => ∫ w, |J l' (u, w)| ∂μ) ν := by
        let A := max C 0 * (1 + (‖b‖ + 1)) ^ D
        have hA : Integrable (fun _ => A) ν :=
          continuousOn_const.integrableOn_compact (μ := volume) isCompact_Icc
        refine hA.mono' hj.integral_prod_right' ?_
        filter_upwards [ae_restrict_mem (μ := (volume : Measure (Fin d → ℝ)))
          (measurableSet_Icc : MeasurableSet s)] with u hu
        rw [Real.norm_of_nonneg (integral_nonneg fun _ => abs_nonneg _)]
        calc
          (∫ w, |J l' (u, w)| ∂μ) ≤ C * (1 + ‖u‖) ^ D := (hCD u).2
          _ ≤ A :=
            mul_le_mul (le_max_left _ _)
              (pow_le_pow_left₀ (by positivity) (by linarith [hsize u hu]) D)
              (by positivity) (le_max_right _ _)
      have hprod : Integrable (fun z => |J l' z|) (ν.prod μ) :=
        (integrable_prod_iff hj).2
          ⟨ae_of_all _ fun u => (hCD u).1, by simpa only [Real.norm_eq_abs, abs_abs] using hu⟩
      exact hprod.integral_prod_right
    let L (u : Fin d → ℝ) (w : Ω) :=
      (fderiv ℝ (J l) (u, w)).comp (ContinuousLinearMap.inl ℝ (Fin d → ℝ) Ω)
    have hL : Continuous (fun z : (Fin d → ℝ) × Ω => L z.1 z.2) :=
      ((hJ l).continuous_fderiv (by simp)).clm_comp continuous_const
    have hcoord (u : Fin d → ℝ) (w : Ω) (a : Fin d) : L u w (Pi.single a 1) = J (l ++ [a]) (u, w) := by
      change L u w (Pi.single a 1) = scalarPartial (l ++ [a]) (fun v => H (v, w)) u
      rw [scalarJet_append]
      change L u w (Pi.single a 1) = pdv (fun v => J l (v, w)) a u
      rw [pdv, (hasFDerivAt_section (hJ l) u w).fderiv] <;> rfl
    let B (a : Fin d) (r : ℕ) (t : Fin r → Fin d) (w : Ω) :=
      ∫ u, |J ((l ++ [a]) ++ List.ofFn t) (u, w)| ∂ν
    let U (w : Ω) := ∑ a : Fin d, ∑ r ∈ Finset.range (d + 1), ∑ t : Fin r → Fin d, B a r t w
    have hU : Integrable U μ := integrable_finsetSum _ fun a _ =>
      integrable_finsetSum _ fun r _ => integrable_finsetSum _ fun t _ => hInt _
    have hbound (w : Ω) (u : Fin d → ℝ) (hu : u ∈ s) : ‖L u w‖ ≤ U w := by
      refine (linear_norm_le_coord_sum _).trans (Finset.sum_le_sum fun a _ => ?_)
      rw [hcoord]
      have h := unit_cube_jet_bound (fun v => J (l ++ [a]) (v, w))
        ((hJ _).comp (contDiff_id.prodMk contDiff_const)) b u hu
      simpa only [B, ν, s, J, scalarJet_append] using h
    have hLc : AEStronglyMeasurable (L c) μ :=
      (hL.comp (continuous_const.prodMk continuous_id)).aestronglyMeasurable
    have hLI : Integrable (L c) μ := hU.mono' hLc
      (ae_of_all _ fun w => hbound w c (hsub (Metric.mem_ball_self (by norm_num))))
    have hdx : HasFDerivAt (G l) (∫ w, L c w ∂μ) c :=
      hasFDerivAt_integral_of_dominated_of_fderiv_le (F := fun u w => J l (u, w))
        hN (Eventually.of_forall fun u => (hJc l u).aestronglyMeasurable) (hI l c) hLc
        (ae_of_all _ hbound) hU (ae_of_all _ fun w u _ => hasFDerivAt_section (hJ l) u w)
    refine ⟨_, hdx, fun v => ?_⟩
    calc
      (∫ w, L c w ∂μ) v = ∫ w, L c w v ∂μ := ContinuousLinearMap.integral_apply hLI v
      _ = ∫ w, ∑ a, v a * J (l ++ [a]) (c, w) ∂μ := by
        apply integral_congr_ae (ae_of_all _ fun w => ?_)
        simp only [linear_apply_eq_sum (L c w) v, hcoord]
      _ = ∑ a, v a * G (l ++ [a]) c := by
        rw [integral_finsetSum _ (fun a _ => (hI (l ++ [a]) c).const_mul (v a))]
        simp only [G, integral_const_mul]
  have hFderiv (l : List (Fin d)) : Differentiable ℝ (G l) ∧
      ∀ c v, fderiv ℝ (G l) c v = ∑ a, v a * G (l ++ [a]) c := by
    refine ⟨fun c => ?_, fun c v => ?_⟩
    · obtain ⟨L, hL, _⟩ := hD l c
      exact hL.differentiableAt
    · obtain ⟨L, hL, he⟩ := hD l c
      rw [hL.fderiv, he]
  have hSmooth : ∀ q : ℕ, ∀ l : List (Fin d), ContDiff ℝ q (G l) := by
    intro q
    induction q with
    | zero =>
      intro l
      exact contDiff_zero.2 (hFderiv l).1.continuous
    | succ q ih =>
      intro l
      rw [Nat.cast_succ, contDiff_succ_iff_fderiv_apply]
      refine ⟨(hFderiv l).1, by simp, fun v => ?_⟩
      simp only [(hFderiv l).2]
      exact ContDiff.sum fun a _ => contDiff_const.mul (ih (l ++ [a]))
  have hpdv (l : List (Fin d)) (a : Fin d) : pdv (G l) a = G (l ++ [a]) := by
    funext c
    rw [pdv, (hFderiv l).2, Fintype.sum_eq_single a]
    · simp
    · intro j hj
      simp [Pi.single_apply, hj, Ne.symm hj]
  have hcomm (l l' : List (Fin d)) : scalarPartial l (G l') = G (l' ++ l) := by
    induction l generalizing l' with
    | nil => simp only [scalarPartial, List.append_nil]
    | cons a l ih =>
      rw [scalarPartial, hpdv, ih, List.append_assoc]
      rfl
  exact ⟨contDiff_infty.2 fun q => hSmooth q [], fun l c => congrFun (hcomm l []) c⟩

/-- Original and completion entries share one moment class. -/
private theorem encodedEntry_inClass : ∃ m : ℕ → ℝ, ∀ n e, InClass m (encodedEntry E V n e) := by
  obtain ⟨m, hm⟩ := E.moments
  obtain ⟨m', hmono, hGaussian⟩ := exists_inClass_gaussian m
  refine ⟨m', fun n e => ?_⟩
  unfold encodedEntry
  split
  · exact hmono _ (hm _ _)
  · exact hGaussian

/-- A completion with zero residual gives measurable primitive jets. -/
private theorem readoutJet_regular (n : ℕ)
    (h : ContDiff ℝ ∞ (fun z : (Fin d → ℝ) × (Idx ((M + 1) + V) n → ℝ) =>
      P.encoded.avg f z.1 n z.2)) :
    (∀ x : PrimitiveDraw M V n, ContDiff ℝ ∞ (fun u => P.avg f u x)) ∧
      ∀ (l : List (Fin d)) c, Measurable (fun x : PrimitiveDraw M V n =>
        scalarPartial l (fun u => P.avg f u x) c) := by
  obtain ⟨lift, hlaw, hmatch⟩ := gaussian_completion M V n
  have havg (x : PrimitiveDraw M V n) : (fun u => P.avg f u x) =
      (fun u => P.encoded.avg f u n (lift (x, 0))) :=
    funext fun u => (avg_of_completion P (hmatch x 0) f u).symm
  refine ⟨fun x => ?_, fun l c => ?_⟩
  · rw [havg x]
    exact h.comp (contDiff_id.prodMk contDiff_const)
  · have hJ : Measurable (fun W : Idx ((M + 1) + V) n → ℝ =>
        scalarPartial l (fun u => P.encoded.avg f u n W) c) :=
      ((contDiff_scalarPartial l h).continuous.comp (continuous_const.prodMk continuous_id)).measurable
    have hl : Measurable (fun x : PrimitiveDraw M V n => lift (x, 0)) :=
      hlaw.measurable.comp (measurable_id.prodMk measurable_const)
    convert hJ.comp hl using 1
    exact funext fun x => congrArg (fun F => scalarPartial l F c) (havg x)

/-- The encoded and decoded executions agree at every fixed jet. -/
private theorem readoutJet_readDraw {n : ℕ} (l : List (Fin d)) (c : Fin d → ℝ)
    (W : Idx ((M + 1) + V) n → ℝ) :
    scalarPartial l (fun u => P.encoded.avg f u n W) c =
      scalarPartial l (fun u => P.avg f u (readDraw W)) c :=
  congrArg (fun F => scalarPartial l F c) (funext fun u => avg_readDraw P f u W)

/-- Finite-width expectation commutes with scalar differentiation and has uniform polynomial slope. -/
theorem mean_scalar_stability (hs : SmoothPrefix P.encoded K) (hf : PolySmooth f) :
    (∀ n, ContDiff ℝ ∞ (readoutMean P E f n)) ∧
    (∀ n (l : List (Fin d)) c, scalarPartial l (readoutMean P E f n) c =
      ∫ x, scalarPartial l (fun u => P.avg f u x) c ∂drawLaw E V n) ∧
    ∃ (B : ℝ) (D : ℕ), ∀ n c c',
      |readoutMean P E f n c - readoutMean P E f n c'| ≤ B * (1 + ‖c‖ + ‖c'‖) ^ D * ‖c - c'‖ := by
  classical
  obtain ⟨m, hν⟩ := encodedEntry_inClass (V := V) E
  obtain ⟨hF, _⟩ := readout_partials P.encoded hs hf (scalarInputs_coord m)
  let μ (n : ℕ) := prodLaw (encodedEntry E V n)
  have htrans (n : ℕ) (l : List (Fin d)) (c : Fin d → ℝ) :
      (∫ W, scalarPartial l (fun u => P.encoded.avg f u n W) c ∂μ n) =
        ∫ x, scalarPartial l (fun u => P.avg f u x) c ∂drawLaw E V n := by
    have hp := readDraw_preserving E V n
    have hm := (readoutJet_regular P n (hF.smooth n ())).2 l c
    rw [← hp.map_eq, integral_map hp.measurable.aemeasurable hm.aestronglyMeasurable]
    exact integral_congr_ae (ae_of_all _ (readoutJet_readDraw P l c))
  have hmean (n : ℕ) : ContDiff ℝ ∞ (readoutMean P E f n) ∧
      ∀ l c, scalarPartial l (readoutMean P E f n) c =
        ∫ W, scalarPartial l (fun u => P.encoded.avg f u n W) c ∂μ n := by
    letI : ∀ e, IsProbabilityMeasure (encodedEntry E V n e) := fun e => (hν n e).prob
    letI : IsProbabilityMeasure (μ n) := by
      change IsProbabilityMeasure (Measure.pi (encodedEntry E V n))
      infer_instance
    have hm (l : List (Fin d)) : ∃ (C : ℝ) (D : ℕ), ∀ c,
        Integrable (fun W => |scalarPartial l (fun u => P.encoded.avg f u n W) c|) (μ n) ∧
        ∫ W, |scalarPartial l (fun u => P.encoded.avg f u n W) c| ∂μ n ≤ C * (1 + ‖c‖) ^ D := by
      obtain ⟨C, D, hCD⟩ := hF.moments l 0 1
      refine ⟨C, D, fun c => ?_⟩
      have h := hCD n () c (encodedEntry E V n) (hν n) [] (by simp)
      simpa only [MomLe, spd, pow_one, μ] using h
    have hr : readoutMean P E f n = fun c => ∫ W, P.encoded.avg f c n W ∂μ n :=
      funext fun c => (htrans n [] c).symm
    rw [hr]
    exact integrated_jet_smooth (μ n) (hF.smooth n ()) hm
  refine ⟨fun n => (hmean n).1, fun n l c => ((hmean n).2 l c).trans (htrans n l c), ?_⟩
  choose C D hCD using fun a : Fin d => hF.moments [a] 0 1
  refine ⟨∑ a, max (C a) 0, ∑ a, D a, fun n c c' => ?_⟩
  let R := ‖c‖ + ‖c'‖
  have hd (y : Fin d → ℝ) (hy : y ∈ Metric.closedBall (0 : Fin d → ℝ) R) :
      ‖fderiv ℝ (readoutMean P E f n) y‖ ≤ (∑ a, max (C a) 0) * (1 + R) ^ (∑ a, D a) := by
    have hy' : ‖y‖ ≤ R := by simpa only [Metric.mem_closedBall, dist_zero_right] using hy
    have h1R : (1 : ℝ) ≤ 1 + R := by
      have : (0 : ℝ) ≤ R := add_nonneg (norm_nonneg c) (norm_nonneg c')
      linarith
    refine (linear_norm_le_coord_sum _).trans ?_
    rw [Finset.sum_mul]
    refine Finset.sum_le_sum fun a _ => ?_
    have hm : (∫ W, |scalarPartial [a] (fun u => P.encoded.avg f u n W) y| ∂μ n) ≤
        C a * (1 + ‖y‖) ^ D a := by
      have h := (hCD a n () y (encodedEntry E V n) (hν n) [] (by simp)).2
      simpa only [spd, pow_one, μ] using h
    have hD : D a ≤ ∑ j, D j :=
      Finset.single_le_sum (fun j _ => Nat.zero_le (D j)) (Finset.mem_univ a)
    change |scalarPartial [a] (readoutMean P E f n) y| ≤ _
    rw [(hmean n).2 [a] y]
    calc
      |∫ W, scalarPartial [a] (fun u => P.encoded.avg f u n W) y ∂μ n| ≤
          ∫ W, |scalarPartial [a] (fun u => P.encoded.avg f u n W) y| ∂μ n :=
        abs_integral_le_integral_abs
      _ ≤ C a * (1 + ‖y‖) ^ D a := hm
      _ ≤ max (C a) 0 * (1 + R) ^ (∑ j, D j) := by
        refine mul_le_mul (le_max_left _ _) ?_ (by positivity) (le_max_right _ _)
        have h1 : (1 + ‖y‖) ^ D a ≤ (1 + R) ^ D a :=
          pow_le_pow_left₀ (by positivity) (by linarith) _
        exact h1.trans (pow_le_pow_right₀ h1R hD)
  have hc : c ∈ Metric.closedBall (0 : Fin d → ℝ) R := by
    rw [Metric.mem_closedBall, dist_zero_right]
    exact le_add_of_nonneg_right (norm_nonneg c')
  have hc' : c' ∈ Metric.closedBall (0 : Fin d → ℝ) R := by
    rw [Metric.mem_closedBall, dist_zero_right]
    exact le_add_of_nonneg_left (norm_nonneg c)
  have h := (convex_closedBall (0 : Fin d → ℝ) R).norm_image_sub_le_of_norm_fderiv_le
    (fun y _ => ((hmean n).1.differentiable (by simp) y)) hd hc' hc
  simpa only [Real.norm_eq_abs, R, add_assoc] using h

/-- Scalar jets preserve differences of smooth functions. -/
private theorem scalarJet_sub {d : ℕ} (l : List (Fin d)) {F G : (Fin d → ℝ) → ℝ}
    (hF : ContDiff ℝ ∞ F) (hG : ContDiff ℝ ∞ G) :
    scalarPartial l (fun u => F u - G u) = fun u => scalarPartial l F u - scalarPartial l G u := by
  induction l generalizing F G with
  | nil => rfl
  | cons a l ih =>
    have hp : pdv (fun u => F u - G u) a = fun u => pdv F a u - pdv G a u := by
      funext u
      simp only [pdv]
      rw [show (fun u => F u - G u) = F - G from rfl,
        fderiv_sub (hF.differentiable (by simp) u) (hG.differentiable (by simp) u)]
      rfl
    simp only [scalarPartial, hp]
    exact ih (contDiff_scalarJet [a] hF) (contDiff_scalarJet [a] hG)

/-- Mixed scalar derivatives of the centered readout have Gaussian-order even moments. -/
theorem centered_scalar_jets (hs : SmoothPrefix P.encoded K) (hf : PolySmooth f)
    (l : List (Fin d)) (k : ℕ) (hk : 0 < k) :
    ∃ (C : ℝ) (D : ℕ), ∀ n c,
      Integrable (fun x => |scalarPartial l (fun u => P.avg f u x - readoutMean P E f n u) c| ^ (2 * k))
        (drawLaw E V n) ∧
      ∫ x, |scalarPartial l (fun u => P.avg f u x - readoutMean P E f n u) c| ^ (2 * k)
        ∂drawLaw E V n ≤ C * (1 + ‖c‖) ^ D / ((n : ℝ) + 1) ^ k := by
  classical
  obtain ⟨m, hν⟩ := encodedEntry_inClass (V := V) E
  obtain ⟨hF, hD⟩ := readout_partials P.encoded hs hf (scalarInputs_coord m)
  obtain ⟨C, D, hRep⟩ := replacement_moment (fun n c W => P.encoded.avg f c n W) hF hD l k
  obtain ⟨A, p, hMom⟩ := hF.moments l 0 (2 * k)
  let Q := max C 0 * (2 : ℝ) ^ (3 * k)
  let L := (2 * (k : ℝ) - 1) * (((M + 1) + V : ℕ) : ℝ)
  refine ⟨L ^ k * Q, D, fun n c => ?_⟩
  let ν := encodedEntry E V n
  let μ := prodLaw ν
  letI : ∀ e, IsProbabilityMeasure (ν e) := fun e => (hν n e).prob
  letI : IsProbabilityMeasure μ := by
    change IsProbabilityMeasure (Measure.pi ν)
    infer_instance
  let G (W : Idx ((M + 1) + V) n → ℝ) :=
    scalarPartial l (fun u => P.encoded.avg f u n W) c
  let H (x : PrimitiveDraw M V n) := scalarPartial l (fun u => P.avg f u x) c
  let z := ∫ W, G W ∂μ
  have hGc : Continuous G := (contDiff_scalarPartial l (hF.smooth n ())).continuous.comp
    (continuous_const.prodMk continuous_id)
  have hG : MomLe μ G (2 * k) (A * (1 + ‖c‖) ^ p) :=
    hMom n () c ν (hν n) [] (by simp)
  let B := Q * (1 + ‖c‖) ^ D / ((n : ℝ) + 1) ^ (3 * k)
  have hB : 0 ≤ B := by
    dsimp [B, Q]
    positivity
  have hR (e : Idx ((M + 1) + V) n) :
      ∫ x, |G x.1 - G (Function.update x.1 e x.2)| ^ (2 * k) ∂(μ.prod (ν e)) ≤ B := by
    have hn : 0 < n := Nat.zero_lt_of_lt e.2.1.isLt
    have hnR : (0 : ℝ) < n := Nat.cast_pos.mpr hn
    have hn1 : (1 : ℝ) ≤ n := by exact_mod_cast (show 1 ≤ n from hn)
    have hpow : ((n : ℝ) + 1) ^ (3 * k) ≤ (2 * (n : ℝ)) ^ (3 * k) :=
      pow_le_pow_left₀ (by positivity) (by linarith) _
    calc
      (∫ x, |G x.1 - G (Function.update x.1 e x.2)| ^ (2 * k) ∂(μ.prod (ν e))) ≤
          C * (1 + ‖c‖) ^ D / (n : ℝ) ^ (3 * k) := hRep n hn ν (hν n) e c
      _ ≤ max C 0 * (1 + ‖c‖) ^ D / (n : ℝ) ^ (3 * k) := by
        exact div_le_div_of_nonneg_right
          (mul_le_mul_of_nonneg_right (le_max_left _ _) (by positivity)) (by positivity)
      _ ≤ B := by
        apply (div_le_div_iff₀ (pow_pos hnR _) (by positivity)).2
        calc
          max C 0 * (1 + ‖c‖) ^ D * (((n : ℝ) + 1) ^ (3 * k)) ≤
              max C 0 * (1 + ‖c‖) ^ D * ((2 * (n : ℝ)) ^ (3 * k)) :=
            mul_le_mul_of_nonneg_left hpow (by positivity)
          _ = Q * (1 + ‖c‖) ^ D * (n : ℝ) ^ (3 * k) := by
            dsimp [Q]
            rw [mul_pow]
            ring
  have hfactor : 0 ≤ 2 * (k : ℝ) - 1 := by
    have hk1 : (1 : ℝ) ≤ k := by exact_mod_cast (show 1 ≤ k from hk)
    linarith
  have hcard : (Fintype.card (Idx ((M + 1) + V) n) : ℝ) =
      (((M + 1) + V : ℕ) : ℝ) * (n : ℝ) ^ 2 := by
    simp only [Idx, Fintype.card_prod, Fintype.card_fin, Nat.cast_mul, pow_two]
  have hsize : (2 * (k : ℝ) - 1) * Fintype.card (Idx ((M + 1) + V) n) ≤
      L * ((n : ℝ) + 1) ^ 2 := by
    calc
      _ = L * (n : ℝ) ^ 2 := by
        rw [hcard]
        exact (mul_assoc _ _ _).symm
      _ ≤ _ := mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) (by linarith) _)
        (mul_nonneg hfactor (by positivity))
  have hrate : ∫ W, |G W - z| ^ (2 * k) ∂μ ≤ L ^ k * Q * (1 + ‖c‖) ^ D / ((n : ℝ) + 1) ^ k := by
    calc
      _ ≤ ((2 * (k : ℝ) - 1) * Fintype.card (Idx ((M + 1) + V) n)) ^ k * B :=
        centered_moment_of_replacements ν G hGc.measurable k hk hG.1 B hB hR
      _ ≤ (L * ((n : ℝ) + 1) ^ 2) ^ k * B :=
        mul_le_mul_of_nonneg_right (pow_le_pow_left₀ (mul_nonneg hfactor (by positivity)) hsize _) hB
      _ = _ := by
        have hnz : (n : ℝ) + 1 ≠ 0 := by positivity
        dsimp only [B]
        rw [mul_pow, ← pow_mul, show 3 * k = 2 * k + k by omega, pow_add]
        field_simp [hnz] <;> ring
  have hZ : MomLe μ (fun _ => -z) (2 * k) (|-z| ^ (2 * k)) := by
    exact ⟨integrable_const _, by simp [integral_const, probReal_univ]⟩
  have hI : Integrable (fun W => |G W - z| ^ (2 * k)) μ := by
    simpa only [sub_eq_add_neg] using (MomLe.add hGc continuous_const hG hZ).1
  have hp := readDraw_preserving E V n
  have hprim := readoutJet_regular P n (hF.smooth n ())
  have hH : Measurable H := hprim.2 l c
  have hAgree (W : Idx ((M + 1) + V) n → ℝ) : G W = H (readDraw W) := readoutJet_readDraw P l c W
  obtain ⟨hmean, hcomm, _⟩ := mean_scalar_stability P E hs hf
  have hz : scalarPartial l (readoutMean P E f n) c = z := by
    rw [hcomm n l c]
    change (∫ x, H x ∂drawLaw E V n) = z
    rw [← hp.map_eq, integral_map hp.measurable.aemeasurable hH.aestronglyMeasurable]
    exact integral_congr_ae (ae_of_all _ fun W => (hAgree W).symm)
  have he : (fun x : PrimitiveDraw M V n =>
      |scalarPartial l (fun u => P.avg f u x - readoutMean P E f n u) c| ^ (2 * k)) =
        fun x => |H x - z| ^ (2 * k) := by
    funext x
    rw [scalarJet_sub l (hprim.1 x) (hmean n)]
    beta_reduce
    rw [hz]
  have hm : Measurable (fun x => |H x - z| ^ (2 * k)) := (hH.sub measurable_const).abs.pow_const _
  rw [he]
  refine ⟨(hp.integrable_comp hm.aestronglyMeasurable).1 ?_, ?_⟩
  · simpa only [Function.comp_def, hAgree] using hI
  · rw [← hp.map_eq, integral_map hp.measurable.aemeasurable hm.aestronglyMeasurable]
    simpa only [← hAgree] using hrate

/-- Differentiation in scalar slots preserves smoothness jointly with the other slots. -/
private theorem scalarPartial_prod_smooth {d : ℕ} {X : Type*} [NormedAddCommGroup X] [NormedSpace ℝ X]
    {F : (Fin d → ℝ) × X → ℝ} (hF : ContDiff ℝ ∞ F) (l : List (Fin d)) :
    ContDiff ℝ ∞ (fun z : (Fin d → ℝ) × X => scalarPartial l (fun u => F (u, z.2)) z.1) := by
  induction l generalizing F with
  | nil => exact hF
  | cons a l ih =>
      let v : (Fin d → ℝ) × X := (Pi.single a 1, 0)
      let D (z : (Fin d → ℝ) × X) := fderiv ℝ F z v
      have hD : ContDiff ℝ ∞ D :=
        (ContinuousLinearMap.apply ℝ ℝ v).contDiff.comp (hF.fderiv_right le_rfl)
      have he (x : X) : pdv (fun u => F (u, x)) a = fun u => D (u, x) := by
        funext u
        have hd := (hF.differentiable (by simp) (u, x)).hasFDerivAt.comp u
          ((hasFDerivAt_id (𝕜 := ℝ) u).prodMk (hasFDerivAt_const x u))
        have hd' : HasFDerivAt (fun u => F (u, x)) _ u := hd
        rw [pdv, hd'.fderiv]
        simp [D, v]
      simpa only [scalarPartial, he] using ih hD

/-- A small symmetric atom lets a product moment bound control an individual draw. -/
private def atomWeight (x : ℝ) : ℝ := Real.exp (-|x|) / 4

/-- The remaining mass at zero keeps the same moment class for all atom locations. -/
private def atomLaw (x : ℝ) : Measure ℝ :=
  ENNReal.ofReal (atomWeight x) • Measure.dirac x + ENNReal.ofReal (atomWeight x) • Measure.dirac (-x) +
    ENNReal.ofReal (1 - 2 * atomWeight x) • Measure.dirac 0

/-- Every real location is admitted by one class with factorial moment bounds. -/
private theorem atomLaw_inClass (x : ℝ) : InClass (fun j => (j.factorial : ℝ) + 1) (atomLaw x) := by
  let a := atomWeight x
  have ha : 0 < a := div_pos (Real.exp_pos _) (by norm_num)
  have ha' : 0 ≤ 1 - 2 * a := by
    have he : Real.exp (-|x|) ≤ 1 := by
      rw [← Real.exp_zero]
      exact Real.exp_le_exp.mpr (neg_nonpos.mpr (abs_nonneg _))
    dsimp [a, atomWeight]
    linarith
  have hAtom (f : ℝ → ℝ) (w y : ℝ) : Integrable f (ENNReal.ofReal w • Measure.dirac y) :=
    (integrable_dirac enorm_lt_top).smul_measure ENNReal.ofReal_ne_top
  have hi (f : ℝ → ℝ) : Integrable f (atomLaw x) :=
    ((hAtom f a x).add_measure (hAtom f a (-x))).add_measure (hAtom f (1 - 2 * a) 0)
  have hInt (f : ℝ → ℝ) : (∫ y, f y ∂atomLaw x) = a * f x + a * f (-x) + (1 - 2 * a) * f 0 := by
    have hip := hAtom f a x
    have him := hAtom f a (-x)
    have hiz := hAtom f (1 - 2 * a) 0
    change (∫ y, f y ∂(ENNReal.ofReal a • Measure.dirac x + ENNReal.ofReal a • Measure.dirac (-x) +
      ENNReal.ofReal (1 - 2 * a) • Measure.dirac 0)) = _
    simp only [integral_add_measure (hip.add_measure him) hiz, integral_add_measure hip him,
      integral_smul_measure, integral_dirac, ENNReal.toReal_ofReal ha.le, ENNReal.toReal_ofReal ha',
      smul_eq_mul]
  have hpow (j : ℕ) : 2 * a * |x| ^ j ≤ (j.factorial : ℝ) / 2 := by
    have hp := (div_le_iff₀ (Nat.cast_pos.2 (Nat.factorial_pos j))).1
      (Real.pow_div_factorial_le_exp |x| (abs_nonneg x) j)
    have he : 2 * a * Real.exp |x| = 1 / 2 := by
      dsimp [a, atomWeight]
      rw [Real.exp_neg]
      field_simp [Real.exp_ne_zero]
      <;> ring
    calc
      _ ≤ (2 * a) * (Real.exp |x| * (j.factorial : ℝ)) := mul_le_mul_of_nonneg_left hp (by positivity)
      _ = _ := by rw [← mul_assoc, he, div_eq_mul_inv]; ring
  refine ⟨⟨?_⟩, ?_, ?_, fun j => ⟨hi _, ?_⟩⟩
  · change ((ENNReal.ofReal a • Measure.dirac x + ENNReal.ofReal a • Measure.dirac (-x) +
      ENNReal.ofReal (1 - 2 * a) • Measure.dirac 0 : Measure ℝ)) Set.univ = 1
    simp only [Measure.add_apply, MeasurableSet.univ, Measure.smul_apply, Measure.dirac_apply_of_mem,
      Set.mem_univ, smul_eq_mul, mul_one]
    rw [← ENNReal.ofReal_add ha.le ha.le, ← ENNReal.ofReal_add (by positivity) ha']
    simp [show a + a + (1 - 2 * a) = 1 by ring]
  · rw [hInt]
    ring
  · rw [hInt]
    have hh := hpow 2
    norm_num [sq_abs] at hh
    nlinarith only [hh]
  · rw [hInt, abs_neg]
    have hzero : |(0 : ℝ)| ^ j ≤ 1 := by
      simpa using (pow_le_pow_left₀ (show (0 : ℝ) ≤ 0 by rfl) (zero_le_one' ℝ) j)
    have hj : (0 : ℝ) ≤ (j.factorial : ℝ) := Nat.cast_nonneg _
    nlinarith only [hpow j, mul_le_mul_of_nonneg_left hzero ha', hj, ha]

/-- The forced atom has positive mass in every finite product, including the empty product. -/
private theorem atom_product_mass {N n : ℕ} (W : Idx N n → ℝ) :
    ENNReal.ofReal (∏ e, atomWeight (W e)) ≤ prodLaw (fun e => atomLaw (W e)) {W} := by
  letI (e : Idx N n) : IsProbabilityMeasure (atomLaw (W e)) := (atomLaw_inClass (W e)).prob
  rw [prodLaw, Measure.pi_singleton, ENNReal.ofReal_prod_of_nonneg (fun e _ => by unfold atomWeight; positivity)]
  refine Finset.prod_le_prod' fun e _ => ?_
  unfold atomLaw
  simp only [Measure.add_apply, measurableSet_singleton, Measure.smul_apply, smul_eq_mul,
    Measure.dirac_apply_of_mem (Set.mem_singleton _), mul_one]
  exact le_self_add.trans le_self_add

set_option maxHeartbeats 800000 in
/-- One envelope controls the centered field at all scalar parameters, including draw-dependent ones. -/
theorem uniform_fluctuations (hs : SmoothPrefix P.encoded K) (hf : PolySmooth f)
    (k : ℕ) (hk : 0 < k) :
    ∃ (D : ℕ) (C : ℝ) (Z : (n : ℕ) → PrimitiveDraw M V n → ℝ),
      (∀ n, Measurable (Z n)) ∧
      (∀ n, Integrable (fun x => |Z n x| ^ (2 * k)) (drawLaw E V n) ∧
        ∫ x, |Z n x| ^ (2 * k) ∂drawLaw E V n ≤ C / ((n : ℝ) + 1) ^ k) ∧
      ∀ n c x, |P.avg f c x - readoutMean P E f n c| ≤ |Z n x| * (1 + ‖c‖) ^ D := by
  classical
  let N := (M + 1) + V
  let q := 2 * k
  have hq : 0 < q := by dsimp [q]; omega
  have hqs : q - 1 + 1 = q := Nat.sub_add_cancel hq
  let J := Σ r : Fin (d + 1), Fin r.val → Fin d
  let indices (j : J) := List.ofFn j.2
  let μ := drawLaw E V
  let mean := readoutMean P E f
  let G (n : ℕ) (c : Fin d → ℝ) (x : PrimitiveDraw M V n) := P.avg f c x - mean n c
  let G' (n : ℕ) (z : (Fin d → ℝ) × (Idx N n → ℝ)) := P.encoded.avg f z.1 n z.2 - mean n z.1
  let jet (n : ℕ) (j : J) (x : PrimitiveDraw M V n) (u : Fin d → ℝ) :=
    scalarPartial (indices j) (fun c => G n c x) u
  obtain ⟨hmean, _, B, b, hB⟩ := mean_scalar_stability P E hs hf
  have hv := (readout_partials P.encoded hs hf (scalarInputs_coord (fun r => (r.factorial : ℝ) + 1))).1
  obtain ⟨A, a, hA⟩ := hv.moments [] 0 1
  choose lift hlaw hmatch using fun n => gaussian_completion M V n
  let W (n : ℕ) (x : PrimitiveDraw M V n) := lift n (x, 0)
  have hW (n : ℕ) : Measurable (W n) := (hlaw n).measurable.comp (measurable_id.prodMk measurable_const)
  have hcomp (n : ℕ) (x : PrimitiveDraw M V n) :
      (fun c => P.encoded.avg f c n (W n x)) = fun c => P.avg f c x :=
    funext fun c => avg_of_completion P (hmatch n x 0) f c
  have hG' (n : ℕ) : ContDiff ℝ ∞ (G' n) := (hv.smooth n ()).sub ((hmean n).comp contDiff_fst)
  have hjetEq (n : ℕ) (j : J) (x : PrimitiveDraw M V n) (u : Fin d → ℝ) :
      jet n j x u = scalarPartial (indices j) (fun c => G' n (c, W n x)) u := by
    have he : (fun c => G n c x) = (fun c => G' n (c, W n x)) :=
      funext fun c => congrArg (fun y => y - mean n c) (congrFun (hcomp n x) c).symm
    simp only [jet, he]
  have hjetMeas (n : ℕ) (j : J) : Measurable (fun z : PrimitiveDraw M V n × (Fin d → ℝ) =>
      jet n j z.1 z.2) := by
    have hm : Measurable (fun z : PrimitiveDraw M V n × (Fin d → ℝ) => (z.2, W n z.1)) :=
      measurable_snd.prodMk ((hW n).comp measurable_fst)
    have hc := (scalarPartial_prod_smooth (hG' n) (indices j)).continuous.measurable
    have heq : (fun z : PrimitiveDraw M V n × (Fin d → ℝ) => jet n j z.1 z.2) =
        (fun w : (Fin d → ℝ) × (Idx N n → ℝ) => scalarPartial (indices j) (fun u => G' n (u, w.2)) w.1) ∘
          (fun z : PrimitiveDraw M V n × (Fin d → ℝ) => (z.2, W n z.1)) := by
      funext z
      exact hjetEq n j z.1 z.2
    rw [heq]
    exact hc.comp hm
  have hjetCont (n : ℕ) (j : J) (x : PrimitiveDraw M V n) : Continuous (jet n j x) := by
    rw [funext (hjetEq n j x)]
    exact (scalarPartial_prod_smooth (hG' n) (indices j)).continuous.comp
      (continuous_id.prodMk continuous_const)
  choose B₀ a₀ h₀ using fun j : J => centered_scalar_jets P E hs hf (indices j) k hk
  let s₀ : ℕ := Finset.univ.sup a₀
  let s := s₀ + (d + 1)
  let D := max (max a (b + 1)) s
  let base (u : Fin d → ℝ) := 1 + ‖u‖
  have hbase (u : Fin d → ℝ) : 1 ≤ base u := by
    dsimp [base]
    linarith [norm_nonneg u]
  let T (u : Fin d → ℝ) := (base u ^ (d + 1))⁻¹
  have hT : Integrable T volume := by
    have hi : Integrable (fun u : Fin d → ℝ => (1 + ‖u‖) ^ (-((d + 1 : ℕ) : ℝ))) volume := by
      apply integrable_one_add_norm
      rw [Module.finrank_fin_fun]
      exact_mod_cast Nat.lt_succ_self d
    convert hi using 1
    funext u
    dsimp only [T, base]
    rw [Real.rpow_neg (by positivity), Real.rpow_natCast]
  let H (n : ℕ) (j : J) (x : PrimitiveDraw M V n) (u : Fin d → ℝ) :=
    ENNReal.ofReal (|jet n j x u| ^ q / base u ^ s)
  have hH (n : ℕ) (j : J) : Measurable (fun z : PrimitiveDraw M V n × (Fin d → ℝ) => H n j z.1 z.2) := by
    exact ENNReal.measurable_ofReal.comp (((hjetMeas n j).abs.pow_const _).div (by dsimp [base]; fun_prop))
  have hHm (n : ℕ) (j : J) : Measurable (fun x => ∫⁻ u, H n j x u) :=
    Measurable.lintegral_prod_right' (hH n j)
  let L : ℝ := (Fintype.card J : ℝ) ^ (q - 1)
  let S : ℝ := L * (2 : ℝ) ^ s
  let U (n : ℕ) (x : PrimitiveDraw M V n) := ENNReal.ofReal S * ∑ j, ∫⁻ u, H n j x u
  have hU (n : ℕ) : Measurable (U n) := by
    exact measurable_const.mul (Finset.measurable_fun_sum Finset.univ fun j _ => hHm n j)
  let C := S * ∑ j : J, |B₀ j| * (∫ u, T u)
  have hC : 0 ≤ C := mul_nonneg (by dsimp [S, L]; positivity)
    (Finset.sum_nonneg fun j _ => mul_nonneg (abs_nonneg _) (integral_nonneg fun u => by dsimp [T]; positivity))
  have hmoment (n : ℕ) : (∫⁻ x, U n x ∂μ n) ≤ ENNReal.ofReal (C / ((n : ℝ) + 1) ^ k) := by
    let den := ((n : ℝ) + 1) ^ k
    have hden : 0 < den := by dsimp [den]; positivity
    have hj (j : J) : (∫⁻ x, (∫⁻ u, H n j x u) ∂μ n) ≤
        ENNReal.ofReal ((|B₀ j| * (∫ u, T u)) / den) := by
      rw [lintegral_lintegral_swap (hH n j).aemeasurable]
      calc
        _ ≤ ∫⁻ u, ENNReal.ofReal ((|B₀ j| / den) * T u) := by
          apply lintegral_mono
          intro u
          obtain ⟨hi, hle⟩ := h₀ j n u
          change Integrable (fun x => |jet n j x u| ^ q) (μ n) at hi
          change (∫ x, |jet n j x u| ^ q ∂μ n) ≤ B₀ j * base u ^ a₀ j / den at hle
          simp only [H]
          rw [← ofReal_integral_eq_lintegral_ofReal (hi.div_const _) (ae_of_all _ fun _ => by positivity), integral_div]
          apply ENNReal.ofReal_le_ofReal
          have ha : a₀ j ≤ s₀ := Finset.le_sup (f := a₀) (Finset.mem_univ j)
          have hle' : B₀ j * base u ^ a₀ j ≤ |B₀ j| * base u ^ s₀ := by
            exact (mul_le_mul_of_nonneg_right (le_abs_self _) (by positivity)).trans
              (mul_le_mul_of_nonneg_left (pow_le_pow_right₀ (hbase u) ha) (abs_nonneg _))
          refine (div_le_div_of_nonneg_right
            (hle.trans (div_le_div_of_nonneg_right hle' hden.le)) (by positivity)).trans_eq ?_
          dsimp only [s, T]
          rw [pow_add]
          have hu : 0 < base u := zero_lt_one.trans_le (hbase u)
          field_simp [hu.ne', hden.ne']
          <;> ring
        _ = _ := by
          rw [← ofReal_integral_eq_lintegral_ofReal (hT.const_mul _) (ae_of_all _ fun _ => by positivity),
            integral_const_mul]
          congr 1
          ring
    change (∫⁻ x, (ENNReal.ofReal S * ∑ j, (∫⁻ u, H n j x u)) ∂μ n) ≤ ENNReal.ofReal (C / den)
    rw [lintegral_const_mul _ (Finset.measurable_fun_sum Finset.univ fun j _ => hHm n j),
      lintegral_finsetSum _ (fun j _ => hHm n j)]
    refine (mul_le_mul' le_rfl (Finset.sum_le_sum fun j _ => hj j)).trans_eq ?_
    change _ = ENNReal.ofReal ((S * ∑ j : J, |B₀ j| * ∫ u, T u) / den)
    rw [← ENNReal.ofReal_sum_of_nonneg (fun j _ => by positivity), ← ENNReal.ofReal_mul (by dsimp [S, L]; positivity),
      ← Finset.sum_div, ← mul_div_assoc]

  -- Every cube starts at the parameter being evaluated, so its weight is comparable to the global weight.
  have hqD : s ≤ D * q := (le_max_right _ _).trans (Nat.le_mul_of_pos_right _ hq)
  have hlocal (n : ℕ) (x : PrimitiveDraw M V n) (c : Fin d → ℝ) :
      ENNReal.ofReal (|G n c x| ^ q / base c ^ (D * q)) ≤ U n x := by
    let box := Set.Icc c (c + 1)
    let lbox := volume.restrict box
    have hbox : MeasurableSet box := measurableSet_Icc
    letI : IsProbabilityMeasure lbox := ⟨by
      rw [Measure.restrict_apply_univ, Real.volume_Icc_pi]
      simp [Pi.add_apply, Pi.one_apply]⟩
    let m (j : J) := ∫ u, |jet n j x u| ∂lbox
    let m' (j : J) := ∫ u, |jet n j x u| ^ q ∂lbox
    have hm (j : J) : 0 ≤ m j := integral_nonneg fun u => abs_nonneg _
    have hm' (j : J) : 0 ≤ m' j := integral_nonneg fun u => by positivity
    have hG : ContDiff ℝ ∞ (fun u => G n u x) := by
      have he : (fun u => G n u x) = (fun u => G' n (u, W n x)) :=
        funext fun u => congrArg (fun y => y - mean n u) (congrFun (hcomp n x) u).symm
      rw [he]
      exact (hG' n).comp (contDiff_id.prodMk contDiff_const)
    have hsum : |G n c x| ≤ ∑ j : J, m j := by
      rw [Fintype.sum_sigma]
      have hc : c ∈ box := ⟨le_rfl, fun i => by simp [Pi.add_apply, Pi.one_apply]⟩
      refine (unit_cube_jet_bound (fun u => G n u x) hG c c hc).trans (le_of_eq ?_)
      rw [← Fin.sum_univ_eq_sum_range (fun r => ∑ t : Fin r → Fin d,
        ∫ u in Set.Icc c (c + 1), |scalarPartial (List.ofFn t) (fun u => G n u x) u|) (d + 1)]
    have hjI (j : J) : Integrable (fun u => |jet n j x u| ^ q) lbox :=
      ((hjetCont n j x).abs.pow q).continuousOn.integrableOn_compact isCompact_Icc
    have hJensen (j : J) : m j ^ q ≤ m' j := by
      exact (convexOn_pow q).map_integral_le (continuous_pow q).continuousOn isClosed_Ici
        (ae_of_all _ fun u => Set.mem_Ici.2 (abs_nonneg _))
        ((hjetCont n j x).abs.continuousOn.integrableOn_compact isCompact_Icc) (hjI j)
    have hpow : |G n c x| ^ q ≤ L * ∑ j : J, m' j := by
      calc
        _ ≤ (∑ j : J, m j) ^ q := pow_le_pow_left₀ (abs_nonneg _) hsum _
        _ ≤ L * ∑ j : J, m j ^ q := by
          simpa only [L, Finset.card_univ, hqs] using
            (pow_sum_le_card_mul_sum_pow (s := Finset.univ) (fun j _ => hm j) (q - 1))
        _ ≤ _ := mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun j _ => hJensen j) (by dsimp [L]; positivity)
    have hcompare (u : Fin d → ℝ) (hu : u ∈ box) :
        base u ^ s ≤ (2 : ℝ) ^ s * base c ^ (D * q) := by
      have hdist : ‖u - c‖ ≤ 1 := (pi_norm_le_iff_of_nonneg zero_le_one).2 fun i => by
        rw [Pi.sub_apply, Real.norm_eq_abs, abs_le]
        have ha : c i ≤ u i := hu.1 i
        have hb : u i ≤ c i + 1 := hu.2 i
        constructor <;> linarith
      have hnorm : ‖u‖ ≤ 1 + ‖c‖ := by
        have hn := norm_add_le (u - c) c
        simp only [sub_add_cancel] at hn
        linarith
      have hbase' : base u ≤ 2 * base c := by dsimp [base]; linarith [norm_nonneg c]
      calc
        _ ≤ (2 * base c) ^ s := pow_le_pow_left₀ (by positivity) hbase' _
        _ ≤ _ := by rw [mul_pow]; exact mul_le_mul_of_nonneg_left (pow_le_pow_right₀ (hbase c) hqD) (by positivity)
    let den := base c ^ (D * q)
    have hden : 0 < den := pow_pos (zero_lt_one.trans_le (hbase c)) _
    have hj (j : J) : ENNReal.ofReal (m' j / den) ≤ ENNReal.ofReal ((2 : ℝ) ^ s) * ∫⁻ u, H n j x u := by
      dsimp only [m']
      rw [← integral_div, ofReal_integral_eq_lintegral_ofReal ((hjI j).div_const _) (ae_of_all _ fun _ => by positivity)]
      change (∫⁻ u in box, ENNReal.ofReal (|jet n j x u| ^ q / den)) ≤ _
      calc
        _ ≤ ∫⁻ u in box, ENNReal.ofReal ((2 : ℝ) ^ s) * H n j x u := by
          apply setLIntegral_mono' hbox
          intro u hu
          simp only [H]
          rw [← ENNReal.ofReal_mul (by positivity)]
          apply ENNReal.ofReal_le_ofReal
          rw [← mul_div_assoc]
          apply (div_le_div_iff₀ hden (pow_pos (zero_lt_one.trans_le (hbase u)) _)).2
          calc
            _ ≤ |jet n j x u| ^ q * ((2 : ℝ) ^ s * den) :=
              mul_le_mul_of_nonneg_left (hcompare u hu) (by positivity)
            _ = _ := by ring
        _ ≤ _ := by
          rw [lintegral_const_mul' _ _ ENNReal.ofReal_ne_top]
          exact mul_le_mul' le_rfl (lintegral_mono' Measure.restrict_le_self le_rfl)
    change ENNReal.ofReal (|G n c x| ^ q / den) ≤ _
    calc
      _ ≤ ENNReal.ofReal (L * ∑ j : J, m' j / den) := by
        apply ENNReal.ofReal_le_ofReal
        rw [← Finset.sum_div, ← mul_div_assoc]
        exact div_le_div_of_nonneg_right hpow hden.le
      _ = ENNReal.ofReal L * ∑ j : J, ENNReal.ofReal (m' j / den) := by
        rw [ENNReal.ofReal_mul (by dsimp [L]; positivity), ENNReal.ofReal_sum_of_nonneg (fun j _ => div_nonneg (hm' j) hden.le)]
      _ ≤ ENNReal.ofReal L * ∑ j : J, ENNReal.ofReal ((2 : ℝ) ^ s) * ∫⁻ u, H n j x u :=
        mul_le_mul' le_rfl (Finset.sum_le_sum fun j _ => hj j)
      _ = U n x := by
        show _ = ENNReal.ofReal (L * (2 : ℝ) ^ s) * ∑ j : J, ∫⁻ u, H n j x u
        rw [← Finset.mul_sum, ← mul_assoc, ENNReal.ofReal_mul (by dsimp [L]; positivity)]

  -- On the null set of infinite weighted integrals use a finite bound on the executed value itself.
  let mass (n : ℕ) (x : PrimitiveDraw M V n) := ∏ e, atomWeight (W n x e)
  have hmass (n : ℕ) (x : PrimitiveDraw M V n) : 0 < mass n x :=
    Finset.prod_pos fun e _ => div_pos (Real.exp_pos _) (by norm_num)
  let fallback (n : ℕ) (x : PrimitiveDraw M V n) := |A| / mass n x + (|mean n 0| + |B|)
  have hfallback (n : ℕ) (x : PrimitiveDraw M V n) (c : Fin d → ℝ) :
      |G n c x| ≤ fallback n x * base c ^ D := by
    let ν (e : Idx N n) := atomLaw (W n x e)
    have hν (e : Idx N n) : InClass (fun r => (r.factorial : ℝ) + 1) (ν e) := atomLaw_inClass _
    haveI := isProbabilityMeasure_prodLaw hν
    have hv := hA n () c ν hν [] (by simp)
    have hI : Integrable (fun U => |P.encoded.avg f c n U|) (prodLaw ν) := by
      simpa only [spd, scalarPartial, pow_one] using hv.1
    have hE : (∫ U, |P.encoded.avg f c n U| ∂prodLaw ν) ≤ |A| * base c ^ a := by
      have h := hv.2.trans (mul_le_mul_of_nonneg_right (le_abs_self A) (by positivity : 0 ≤ base c ^ a))
      simpa only [spd, scalarPartial, pow_one] using h
    have havg : |P.avg f c x| ≤ |A| / mass n x * base c ^ a := by
      rw [← congrFun (hcomp n x) c]
      let v := |P.encoded.avg f c n (W n x)|
      by_cases hv : v = 0
      · change v ≤ _
        rw [hv]
        exact mul_nonneg (div_nonneg (abs_nonneg _) (hmass n x).le)
          (pow_pos (zero_lt_one.trans_le (hbase c)) _).le
      have hv' : 0 < v := lt_of_le_of_ne (abs_nonneg _) (Ne.symm hv)
      have hsingle : ({W n x} : Set (Idx N n → ℝ)) ⊆ {Y | v ≤ |P.encoded.avg f c n Y|} := by
        intro Y hY
        have he : Y = W n x := Set.mem_singleton_iff.1 hY
        subst Y
        show v ≤ |P.encoded.avg f c n (W n x)|
        exact le_rfl
      have hM := (atom_product_mass (W n x)).trans ((measure_mono (μ := prodLaw ν) hsingle).trans
        (meas_ge_le_ofReal_integral hI (fun _ => abs_nonneg _) hv'))
      have hh := (ENNReal.ofReal_le_ofReal_iff
        (div_nonneg (integral_nonneg fun _ => abs_nonneg _) hv'.le)).1 hM
      have hle := ((le_div_iff₀ hv').1 hh).trans hE
      rw [div_mul_eq_mul_div]
      exact (le_div_iff₀ (hmass n x)).2 ((le_of_eq (mul_comm _ _)).trans hle)
    have hM : |mean n c| ≤ (|mean n 0| + |B|) * base c ^ (b + 1) := by
      have h := hB n c 0
      simp only [norm_zero, add_zero, sub_zero] at h
      calc
        _ ≤ |mean n c - mean n 0| + |mean n 0| := by simpa only [sub_add_cancel] using abs_add_le (mean n c - mean n 0) (mean n 0)
        _ ≤ |B| * base c ^ b * ‖c‖ + |mean n 0| :=
          add_le_add (h.trans (mul_le_mul_of_nonneg_right
            (mul_le_mul_of_nonneg_right (le_abs_self B) (pow_pos (zero_lt_one.trans_le (hbase _)) _).le)
              (norm_nonneg _))) le_rfl
        _ ≤ |B| * base c ^ (b + 1) + |mean n 0| * base c ^ (b + 1) := by
          refine add_le_add ?_ (le_mul_of_one_le_right (abs_nonneg _) (one_le_pow₀ (hbase _) ))
          rw [pow_succ, ← mul_assoc]
          exact mul_le_mul_of_nonneg_left (by dsimp [base]; linarith) (by positivity)
        _ = _ := by ring
    calc
      _ ≤ |P.avg f c x| + |mean n c| := abs_sub _ _
      _ ≤ |A| / mass n x * base c ^ D + (|mean n 0| + |B|) * base c ^ D := by
        refine add_le_add (havg.trans ?_) (hM.trans ?_)
        · exact mul_le_mul_of_nonneg_left
            (pow_le_pow_right₀ (hbase _) (le_trans (le_max_left _ _) (le_max_left _ _)))
            (div_nonneg (abs_nonneg _) (hmass n x).le)
        · exact mul_le_mul_of_nonneg_left
            (pow_le_pow_right₀ (hbase _) (le_trans (le_max_right _ _) (le_max_left _ _)))
            (add_nonneg (abs_nonneg _) (abs_nonneg _))
      _ = _ := by dsimp [fallback]; ring
  let Z (n : ℕ) (x : PrimitiveDraw M V n) :=
    if U n x = ⊤ then fallback n x else (U n x).toReal ^ (1 / (q : ℝ))
  have hZ (n : ℕ) : Measurable (Z n) := by
    have hm : Measurable (mass n) := Finset.measurable_fun_prod Finset.univ fun e _ =>
      (Real.continuous_exp.comp (continuous_neg.comp continuous_abs)).measurable.comp
        ((measurable_pi_apply e).comp (hW n)) |>.div_const 4
    have hroot : Measurable (fun x => (U n x).toReal ^ (1 / (q : ℝ))) :=
      (Real.continuous_rpow_const (by positivity : 0 ≤ 1 / (q : ℝ))).measurable.comp (hU n).ennreal_toReal
    exact Measurable.ite (measurableSet_eq_fun (hU n) measurable_const)
      ((measurable_const.div hm).add measurable_const) hroot
  have zpow (n : ℕ) (x : PrimitiveDraw M V n) (hx : U n x ≠ ⊤) :
      |Z n x| ^ q = (U n x).toReal := by
    show |(if U n x = ⊤ then fallback n x else (U n x).toReal ^ (1 / (q : ℝ)))| ^ q = _
    rw [if_neg hx, abs_of_nonneg (Real.rpow_nonneg ENNReal.toReal_nonneg _), ← Real.rpow_natCast,
      ← Real.rpow_mul ENNReal.toReal_nonneg]
    have hq' : (q : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hq.ne'
    rw [one_div_mul_cancel hq', Real.rpow_one]
  refine ⟨D, C, Z, hZ, fun n => ?_, fun n c x => ?_⟩
  · have hfin := (lt_of_le_of_lt (hmoment n) ENNReal.ofReal_lt_top).ne
    have hz : (∫⁻ x, ENNReal.ofReal (|Z n x| ^ q) ∂μ n) = ∫⁻ x, U n x ∂μ n := by
      apply lintegral_congr_ae
      filter_upwards [ae_lt_top (hU n) hfin] with x hx
      rw [zpow n x hx.ne, ENNReal.ofReal_toReal hx.ne]
    have hI : Integrable (fun x => |Z n x| ^ q) (μ n) := by
      refine ⟨((hZ n).abs.pow_const q).aestronglyMeasurable, ?_⟩
      rw [hasFiniteIntegral_iff_enorm, lintegral_enorm_of_nonneg (fun _ => by positivity), hz]
      exact lt_top_iff_ne_top.2 hfin
    refine ⟨hI, (ENNReal.ofReal_le_ofReal_iff (by positivity)).1 ?_⟩
    rw [ofReal_integral_eq_lintegral_ofReal hI (ae_of_all _ fun _ => by positivity), hz]
    exact hmoment n
  · by_cases hx : U n x = ⊤
    · have hnn : 0 ≤ fallback n x :=
        add_nonneg (div_nonneg (abs_nonneg _) (hmass n x).le) (add_nonneg (abs_nonneg _) (abs_nonneg _))
      simpa only [Z, if_pos hx, abs_of_nonneg hnn] using hfallback n x c
    · have hh := hlocal n x c
      rw [← ENNReal.ofReal_toReal hx] at hh
      have hr := (ENNReal.ofReal_le_ofReal_iff ENNReal.toReal_nonneg).1 hh
      have hpow : |G n c x| ^ q ≤ (|Z n x| * base c ^ D) ^ q := by
        rw [mul_pow, ← pow_mul, zpow n x hx]
        exact (div_le_iff₀ (pow_pos (zero_lt_one.trans_le (hbase c)) _)).1 hr
      exact (pow_le_pow_iff_left₀ (abs_nonneg _)
        (mul_nonneg (abs_nonneg _) (pow_pos (zero_lt_one.trans_le (hbase c)) _).le) hq.ne').1 hpow

/-- The sine truncation has bounded derivatives even as its range grows. -/
private def sineTrunc (t x : ℝ) : ℝ := Real.sin (t * x) / t

/-- The truncation leaves the linear term of the sine expansion unchanged. -/
private theorem sineTrunc_error {t : ℝ} (ht : 0 < t) (x : ℝ) :
    |x - sineTrunc t x| ≤ t ^ 2 / 6 * |x| ^ 3 := by
  have he : x - sineTrunc t x = (t * x - Real.sin (t * x)) / t := by
    unfold sineTrunc
    field_simp [ht.ne']
  rw [he, abs_div, abs_of_pos ht]
  calc
    _ ≤ (|t * x| ^ 3 / 6) / t := div_le_div_of_nonneg_right (Real.abs_sub_sin_le _) ht.le
    _ = _ := by
      rw [abs_mul, abs_of_pos ht, mul_pow]
      field_simp [ht.ne']
      <;> ring

/-- The first three derivative bounds are common to all truncation scales in (0, 1]. -/
private theorem sineTrunc_derivs {t : ℝ} (ht : 0 < t) (ht₁ : t ≤ 1) (x : ℝ) :
    |deriv (sineTrunc t) x| ≤ 1 ∧ |iteratedDeriv 2 (sineTrunc t) x| ≤ 1 ∧
      |iteratedDeriv 3 (sineTrunc t) x| ≤ 1 := by
  have hsin (y : ℝ) : HasDerivAt (fun z => Real.sin (t * z)) (Real.cos (t * y) * t) y :=
    by simpa only [id, mul_one, Function.comp_def] using
      (Real.hasDerivAt_sin (t * y)).comp y ((hasDerivAt_id y).const_mul t)
  have hcos (y : ℝ) : HasDerivAt (fun z => Real.cos (t * z)) (-Real.sin (t * y) * t) y :=
    by simpa only [id, mul_one, Function.comp_def] using
      (Real.hasDerivAt_cos (t * y)).comp y ((hasDerivAt_id y).const_mul t)
  have h₁ : deriv (sineTrunc t) = fun y => Real.cos (t * y) := by
    funext y
    change deriv (fun z => Real.sin (t * z) / t) y = _
    rw [((hsin y).div_const t).deriv, mul_div_cancel_right₀ _ ht.ne']
  have h₂ : iteratedDeriv 2 (sineTrunc t) = fun y => -Real.sin (t * y) * t := by
    rw [iteratedDeriv_succ, iteratedDeriv_one, h₁]
    funext y
    exact (hcos y).deriv
  have h₃ : iteratedDeriv 3 (sineTrunc t) = fun y => -(Real.cos (t * y) * t) * t := by
    rw [iteratedDeriv_succ, h₂]
    funext y
    exact ((hsin y).neg.mul_const t).deriv
  rw [h₁, h₂, h₃]
  refine ⟨Real.abs_cos_le_one _, ?_, ?_⟩
  · rw [abs_mul, abs_neg, abs_of_pos ht]
    nlinarith [mul_le_mul_of_nonneg_right (Real.abs_sin_le_one (t * x)) ht.le]
  · rw [abs_mul, abs_neg, abs_mul, abs_of_pos ht]
    calc |Real.cos (t * x)| * t * t ≤ 1 * t * t :=
           mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right (Real.abs_cos_le_one _) ht.le) ht.le
         _ ≤ 1 := by nlinarith [mul_le_mul_of_nonneg_right ht₁ ht.le]

/-- A bounded continuous multiplier preserves a moment estimate up to its sup norm. -/
private theorem bounded_mul_moment {N n q : ℕ} {μ : Measure (Idx N n → ℝ)}
    {a g : (Idx N n → ℝ) → ℝ} {A B : ℝ} (ha : Continuous a) (hg : Continuous g)
    (hab : ∀ W, |a W| ≤ A) (hm : MomLe μ g q B) :
    MomLe μ (fun W => a W * g W) q (A ^ q * B) := by
  have hA : 0 ≤ A := (abs_nonneg _).trans (hab 0)
  refine MomLe.of_le (ha.mul hg) (hm.1.const_mul (A ^ q)) (fun W => ?_) ?_
  · rw [abs_mul, mul_pow]
    exact mul_le_mul_of_nonneg_right (pow_le_pow_left₀ (abs_nonneg _) (hab W) _) (by positivity)
  · rw [integral_const_mul]
    exact mul_le_mul_of_nonneg_left hm.2 (pow_nonneg hA _)

/-- The Gaussian entry family uses the primitive Gaussian law after decoding. -/
def gaussianEntries (M : ℕ) : EntryLaws M where
  law _ _ := gaussianReal 0 1
  std _ _ := std_gaussian
  moments := ⟨_, fun _ _ => inClass_of_std std_gaussian subG_gaussian.integrable_abs_pow⟩

/-- Setup 2.6.3's draw is the Gaussian instance of Setup 2.6.4's. -/
theorem drawLaw_gaussianEntries (M V n : ℕ) : drawLaw (gaussianEntries M) V n = primitiveLaw M V n :=
  rfl

/-- Decoding independent Gaussian blocks retains the prescribed vector and matrix law. -/
private theorem readDraw_gaussian (M V n : ℕ) :
    MeasurePreserving (readDraw (M := M) (V := V) (n := n))
      (matsLaw ((M + 1) + V) n) (primitiveLaw M V n) := by
  have he : encodedEntry (gaussianEntries M) V n = fun _ => gaussianReal 0 1 := by
    funext e
    unfold encodedEntry
    split_ifs <;> rfl
  have h := readDraw_preserving (gaussianEntries M) V n
  rw [he] at h
  exact h

/-- A fixed scalar tuple gives a measurable readout on the primitive draw. -/
private theorem primitive_avg_measurable (hf : Continuous f) (c : Fin d → ℝ) (n : ℕ) :
    Measurable (fun x : PrimitiveDraw M V n => P.avg f c x) := by
  have hrow := (OuterRate.measurable_primitive_rows P K n).comp
    (measurable_id.prodMk (measurable_const (a := c)))
  exact (Finset.measurable_fun_sum Finset.univ fun i _ =>
    hf.measurable.comp ((measurable_pi_apply i).comp hrow)).div_const (n : ℝ)

/-- The smooth scalar bias changes by O(1/√n) in the Lindeberg swap [TP4b:5484-5495]. -/
theorem mean_gaussian_comparison (hs : SmoothPrefix P.encoded K) (hf : PolySmooth f) (c₀ : Fin d → ℝ) :
    ∃ C : ℝ, ∀ n, 0 < n →
      |readoutMean P E f n c₀ - ∫ x, P.avg f c₀ x ∂primitiveLaw M V n| ≤ C / Real.sqrt n := by
  obtain ⟨m₀, hm₀⟩ := E.moments
  obtain ⟨m, hm, hγ⟩ := exists_inClass_gaussian m₀
  obtain ⟨hv, hd⟩ := readout_partials P.encoded hs hf (scalarInputs_coord m)
  let N := (M + 1) + V
  let G (n : ℕ) : (Idx N n → ℝ) → ℝ := P.encoded.avg f c₀ n
  let t (n : ℕ) : ℝ := ((n : ℝ) + 1)⁻¹
  let F (n : ℕ) (W : Idx N n → ℝ) := sineTrunc (t n) (G n W)
  have ht (n : ℕ) : 0 < t n := by dsimp [t]; positivity
  have ht₁ (n : ℕ) : t n ≤ 1 :=
    inv_le_one_of_one_le₀ (by linarith [(Nat.cast_nonneg n : (0 : ℝ) ≤ n)])
  have hG (n : ℕ) : ContDiff ℝ ∞ (G n) :=
    (hv.smooth n ()).comp (contDiff_const.prodMk contDiff_id)
  have htr (n : ℕ) : ContDiff ℝ ∞ (sineTrunc (t n)) := by
    unfold sineTrunc
    exact (Real.contDiff_sin.comp (contDiff_const.mul contDiff_id)).div_const _
  have hF (n : ℕ) : ContDiff ℝ ∞ (F n) := (htr n).comp (hG n)
  have hFb (n : ℕ) : ∃ B, ∀ W, |F n W| ≤ B := by
    refine ⟨1 / t n, fun W => ?_⟩
    show |sineTrunc (t n) (G n W)| ≤ 1 / t n
    rw [sineTrunc, abs_div, abs_of_pos (ht n)]
    exact div_le_div_of_nonneg_right (Real.abs_sin_le_one _) (ht n).le
  have hE (n : ℕ) (e : Idx N n) : InClass m (encodedEntry E V n e) ∧
      ∫ x, x ^ 2 ∂encodedEntry E V n e = 1 := by
    unfold encodedEntry
    split_ifs with he
    · exact ⟨hm _ (hm₀ _ _), (E.std _ _).var⟩
    · exact ⟨hγ, std_gaussian.var⟩
  have hmoment (q : ℕ) : ∃ B, ∀ n (ν : Idx N n → Measure ℝ), (∀ e, InClass m (ν e)) →
      ∀ (e : Idx N n) (es : List (Idx N n)), es.length ≤ 2 →
        MomLe (prodLaw ν) (fun W => (n : ℝ) * spd (e :: es) (G n) W) q B := by
    obtain ⟨B, D, hB⟩ := hd.moments [] 2 q
    refine ⟨B * (1 + ‖c₀‖) ^ D, fun n ν hν e es hes => ?_⟩
    have hd₁ := hB n e c₀ ν hν es hes
    change MomLe (prodLaw ν) (spd es (fun W => (n : ℝ) * dir e (G n) W)) q _ at hd₁
    rwa [spd_const_mul _ ((hG n).dir e) es] at hd₁
  obtain ⟨B₂, h₂⟩ := hmoment 2
  obtain ⟨B₄, h₄⟩ := hmoment 4
  obtain ⟨B₆, h₆⟩ := hmoment 6
  let C := 3 ^ (2 : ℕ) * (1 + (3 ^ (2 : ℕ) * (1 + (B₆ + 9 * ((B₄ + B₄) / 2))) + B₂))
  have hcubic (n : ℕ) (hn : 1 ≤ n) (ν : Idx N n → Measure ℝ) (hν : ∀ e, InClass m (ν e))
      (e : Idx N n) : MomLe (prodLaw ν) (spd [e, e, e] (F n)) 2 (C / (n : ℝ) ^ 2) := by
    haveI := isProbabilityMeasure_prodLaw hν
    have hn₁ : (1 : ℝ) ≤ n := Nat.one_le_cast.2 hn
    have hn₀ : (0 : ℝ) < n := zero_lt_one.trans_le hn₁
    let a (W : Idx N n → ℝ) := (n : ℝ) * dir e (G n) W
    let b (W : Idx N n → ℝ) := (n : ℝ) * dir e (dir e (G n)) W
    let c (W : Idx N n → ℝ) := (n : ℝ) * dir e (dir e (dir e (G n))) W
    have ha : Continuous a := continuous_const.mul ((hG n).dir e).continuous
    have hb : Continuous b := continuous_const.mul (((hG n).dir e).dir e).continuous
    have hc : Continuous c := continuous_const.mul ((((hG n).dir e).dir e).dir e).continuous
    have ma : MomLe (prodLaw ν) (fun W => a W ^ 3) 2 B₆ := by
      have h := h₆ n ν hν e [] (by simp)
      have heq : (fun W => |a W ^ 3| ^ 2) = fun W => |(n : ℝ) * spd [e] (G n) W| ^ 6 := by
        funext W
        rw [abs_pow, ← pow_mul]
        rfl
      show Integrable (fun W => |a W ^ 3| ^ 2) (prodLaw ν) ∧ ∫ W, |a W ^ 3| ^ 2 ∂prodLaw ν ≤ B₆
      rw [heq]
      exact h
    have mab : MomLe (prodLaw ν) (fun W => a W * b W) 2 ((B₄ + B₄) / 2) :=
      MomLe.mul ha hb (h₄ n ν hν e [] (by simp)) (h₄ n ν hν e [e] (by simp))
    have mc : MomLe (prodLaw ν) c 2 B₂ := h₂ n ν hν e [e, e] (by simp)
    let h := sineTrunc (t n)
    let u W := iteratedDeriv 3 h (G n W) / (n : ℝ) ^ 2
    let v W := 3 * iteratedDeriv 2 h (G n W) / (n : ℝ)
    let w W := deriv h (G n W)
    have hdif (j : ℕ) : Continuous (iteratedDeriv j h) := (htr n).continuous_iteratedDeriv j (by simp)
    have hu : Continuous u := ((hdif 3).comp (hG n).continuous).div_const _
    have hv' : Continuous v := (continuous_const.mul ((hdif 2).comp (hG n).continuous)).div_const _
    have hw : Continuous w := by
      have hc := (hdif 1).comp (hG n).continuous
      rw [iteratedDeriv_one] at hc
      exact hc
    have mu := bounded_mul_moment hu (ha.pow 3) (A := 1) (fun W => by
      simp only [u]
      rw [abs_div, abs_of_nonneg (by positivity : 0 ≤ (n : ℝ) ^ 2)]
      refine (div_le_div_of_nonneg_right (sineTrunc_derivs (ht n) (ht₁ n) _).2.2 (by positivity)).trans ?_
      exact (div_le_iff₀ (pow_pos hn₀ 2)).2 (by have := one_le_pow₀ (n := 2) hn₁; linarith)) ma
    have mv := bounded_mul_moment hv' (ha.mul hb) (A := 3) (fun W => by
      simp only [v]
      rw [abs_div, abs_mul, abs_of_nonneg hn₀.le, show |(3 : ℝ)| = 3 by norm_num]
      apply (div_le_iff₀ hn₀).2
      exact mul_le_mul_of_nonneg_left ((sineTrunc_derivs (ht n) (ht₁ n) _).2.1.trans hn₁) (by norm_num)) mab
    have mw := bounded_mul_moment hw hc (A := 1) (fun W => (sineTrunc_derivs (ht n) (ht₁ n) _).1) mc
    have hsum : MomLe (prodLaw ν) (fun W => (n : ℝ) * spd [e, e, e] (F n) W) 2 C := by
      have heq : (fun W => (n : ℝ) * spd [e, e, e] (F n) W) =
          fun W => (u W * a W ^ 3 + v W * (a W * b W)) + w W * c W := by
        funext W
        rw [congrFun (spd_cubic (htr n) (hG n) e) W]
        dsimp only [u, v, w, a, b, c, h]
        field_simp [hn₀.ne']
        <;> ring
      rw [heq]
      simp only [C, one_pow, one_mul, show (3 : ℝ) ^ (2 : ℕ) = 9 by norm_num]
      have hsum' := MomLe.add ((hu.mul (ha.pow 3)).add (hv'.mul (ha.mul hb))) (hw.mul hc)
        (MomLe.add (hu.mul (ha.pow 3)) (hv'.mul (ha.mul hb)) mu mv) mw
      simp only [one_pow, one_mul, show (3 : ℝ) ^ (2 : ℕ) = 9 by norm_num] at hsum'
      exact hsum'
    have hscale : (fun W => (n : ℝ)⁻¹ * ((n : ℝ) * spd [e, e, e] (F n) W)) =
        spd [e, e, e] (F n) := by
      funext W
      rw [← mul_assoc, inv_mul_cancel₀ hn₀.ne', one_mul]
    have hz : MomLe (prodLaw ν) (fun W => (n : ℝ)⁻¹ * ((n : ℝ) * spd [e, e, e] (F n) W)) 2
        (((n : ℝ)⁻¹) ^ 2 * C) :=
      MomLe.const_mul (C := (n : ℝ)⁻¹) (c := (n : ℝ)⁻¹)
        (by rw [abs_of_pos (inv_pos.2 hn₀)])
        (continuous_const.mul (((hF n).spd [e, e, e]).continuous)) hsum
    rw [hscale, inv_pow, inv_mul_eq_div] at hz
    exact hz
  obtain ⟨A, hA⟩ := lindeberg_of_cubic F hF hFb m hE hγ C hcubic
  obtain ⟨B, D, hB⟩ := hv.moments [] 0 3
  let H := |B| * (1 + ‖c₀‖) ^ D
  have herr (n : ℕ) (hn : 0 < n) (ν : Idx N n → Measure ℝ) (hν : ∀ e, InClass m (ν e)) :
      |(∫ W, G n W ∂prodLaw ν) - ∫ W, F n W ∂prodLaw ν| ≤ H / Real.sqrt n := by
    haveI := isProbabilityMeasure_prodLaw hν
    have hI : MomLe (prodLaw ν) (G n) 3 (B * (1 + ‖c₀‖) ^ D) := hB n () c₀ ν hν [] (by simp)
    have hFi : Integrable (F n) (prodLaw ν) := Integrable.of_bound (hF n).continuous.aestronglyMeasurable (1 / t n)
      (ae_of_all _ fun W => by
        rw [Real.norm_eq_abs]
        show |sineTrunc (t n) (G n W)| ≤ 1 / t n
        rw [sineTrunc, abs_div, abs_of_pos (ht n)]
        exact div_le_div_of_nonneg_right (Real.abs_sin_le_one _) (ht n).le)
    have hGi : Integrable (G n) (prodLaw ν) := by
      refine ((integrable_const (1 : ℝ)).add hI.1).mono' (hG n).continuous.aestronglyMeasurable ?_
      exact ae_of_all _ fun W => by
        rw [Real.norm_eq_abs]
        show |G n W| ≤ 1 + |G n W| ^ 3
        by_cases hx : |G n W| ≤ 1
        · linarith [pow_nonneg (abs_nonneg (G n W)) 3]
        · linarith [le_self_pow₀ (le_of_not_ge hx) (by norm_num : (3 : ℕ) ≠ 0)]
    have hrt : Real.sqrt n ≤ (n : ℝ) + 1 := by
      have hn₀ : (0 : ℝ) ≤ n := Nat.cast_nonneg _
      have h := Real.sqrt_le_sqrt (show (n : ℝ) ≤ ((n : ℝ) + 1) ^ 2 by nlinarith [sq_nonneg (n : ℝ)])
      simpa only [Real.sqrt_sq (by positivity : 0 ≤ (n : ℝ) + 1)] using h
    have htBound : t n ^ 2 / 6 ≤ 1 / Real.sqrt n := by
      calc
        _ ≤ t n := by nlinarith [ht n, mul_le_mul_of_nonneg_left (ht₁ n) (ht n).le]
        _ = 1 / ((n : ℝ) + 1) := (one_div _).symm
        _ ≤ _ := one_div_le_one_div_of_le (Real.sqrt_pos.2 (Nat.cast_pos.2 hn)) hrt
    rw [← integral_sub hGi hFi]
    calc
      _ ≤ ∫ W, |G n W - F n W| ∂prodLaw ν := abs_integral_le_integral_abs
      _ ≤ ∫ W, (t n ^ 2 / 6) * |G n W| ^ 3 ∂prodLaw ν :=
        integral_mono (hGi.sub hFi).abs (hI.1.const_mul _) fun W => sineTrunc_error (ht n) (G n W)
      _ ≤ H / Real.sqrt n := by
        rw [integral_const_mul]
        calc
          _ ≤ (1 / Real.sqrt n) * H := mul_le_mul htBound
            (hI.2.trans (mul_le_mul_of_nonneg_right (le_abs_self B) (by positivity)))
            (integral_nonneg fun _ => by positivity) (by positivity)
          _ = _ := one_div_mul_eq_div _ _
  refine ⟨H + A + H, fun n hn => ?_⟩
  have hleft : (∫ W, G n W ∂prodLaw (encodedEntry E V n)) = readoutMean P E f n c₀ := by
    have hd := readDraw_preserving E V n
    simp only [G, avg_readDraw, readoutMean, ← hd.map_eq]
    exact (integral_map hd.measurable.aemeasurable
      (primitive_avg_measurable P hf.1.continuous c₀ n).aestronglyMeasurable).symm
  have hright : (∫ W, G n W ∂matsLaw N n) = ∫ x, P.avg f c₀ x ∂primitiveLaw M V n := by
    have hd := readDraw_gaussian M V n
    simp only [G, avg_readDraw, ← hd.map_eq]
    exact (integral_map hd.measurable.aemeasurable
      (primitive_avg_measurable P hf.1.continuous c₀ n).aestronglyMeasurable).symm
  rw [← hleft, ← hright]
  have h₁ := herr n hn (encodedEntry E V n) (fun e => (hE n e).1)
  have h₂ := hA n hn
  have h₃ : |(∫ W, F n W ∂matsLaw N n) - ∫ W, G n W ∂matsLaw N n| ≤ H / Real.sqrt n := by
    rw [abs_sub_comm]
    exact herr n hn (fun _ => gaussianReal 0 1) (fun _ => hγ)
  refine (abs_sub_le _ (∫ W, F n W ∂prodLaw (encodedEntry E V n)) _).trans ?_
  refine (add_le_add h₁ ((abs_sub_le _ (∫ W, F n W ∂matsLaw N n) _).trans (add_le_add h₂ h₃))).trans_eq ?_
  ring

/-- Freeze the scalar tuple before applying the zero-input Gaussian rate. -/
private theorem frozen_gaussian_rate (hs : SmoothPrefix P.encoded K) (hf : PolySmooth f)
    (c₀ : Fin d → ℝ) : OuterRate.RootRate .summable (primitiveLaw M V)
      (fun n x => P.avg f c₀ x - P.encoded.ketAvg f c₀) := by
  let N := (M + 1) + V
  let Q : ScalarProgram N d := { P.encoded with
    kernel := fun _ => P.encoded.kernel c₀
    regular := fun j => by
      obtain ⟨L, p, hL⟩ := kernPL_at P.encoded c₀ j
      let proj : (Fin d → ℝ) × Slots j (P.encoded.order j) →+ Slots j (P.encoded.order j) :=
        { toFun := Prod.snd, map_zero' := rfl, map_add' := fun _ _ => rfl }
      exact ⟨|L|, p, Limits.PLn.comp_hom hL proj norm_snd_le⟩ }
  let pack (n : ℕ) (W : Idx N n → ℝ) : OuterRate.Input N d n := (W, 0)
  let μ (n : ℕ) := (matsLaw N n).map (pack n)
  have hpack (n : ℕ) : Measurable (pack n) := measurable_id.prodMk measurable_const
  letI (n : ℕ) : IsProbabilityMeasure (μ n) :=
    (Measure.isProbabilityMeasure_map_iff (hpack n).aemeasurable).2 inferInstance
  have hμ : OuterRate.GaussianInputs μ := fun n => by
    show ((matsLaw N n).map (pack n)).map Prod.fst = matsLaw N n
    rw [Measure.map_map measurable_fst (hpack n)]
    exact Measure.map_id
  have hzero : OuterRate.RootRate .summable μ (fun _ x => ‖x.2‖) := by
    apply (OuterRate.rootRate_map_iff pack hpack (fun _ => rfl) (fun _ => measurable_snd.norm)).2
    simpa only [pack, norm_zero] using OuterRate.rootRate_zero .summable (matsLaw N)
  obtain ⟨L, p, hL⟩ := polySmooth_pseudoLipschitz hf
  let test (y : (Fin d → ℝ) × (Fin (K + K) → ℝ)) := f y.2
  let proj : (Fin d → ℝ) × (Fin (K + K) → ℝ) →+ (Fin (K + K) → ℝ) :=
    { toFun := Prod.snd, map_zero' := rfl, map_add' := fun _ _ => rfl }
  have ht : Limits.PLn test |L| p := Limits.PLn.comp_hom hL proj norm_snd_le
  have hr := OuterRate.encoded_scalar_rate Q hμ hzero K ht
  change OuterRate.RootRate .summable μ (fun n x => P.encoded.avg f c₀ n x.1 - P.encoded.ketAvg f c₀) at hr
  have hG (n : ℕ) : Measurable (P.encoded.avg f c₀ n) :=
    (((readout_partials P.encoded hs hf (scalarInputs_coord (fun _ => 0))).1.smooth n ()).comp
      (contDiff_const.prodMk contDiff_id)).continuous.measurable
  have hmat := (OuterRate.rootRate_map_iff pack hpack (fun _ => rfl)
    (fun n => ((hG n).comp measurable_fst).sub_const (P.encoded.ketAvg f c₀))).1 hr
  apply (OuterRate.rootRate_map_iff (fun n => readDraw (M := M) (V := V) (n := n))
    (fun n => (readDraw_gaussian M V n).measurable) (fun n => (readDraw_gaussian M V n).map_eq)
    (fun n => (primitive_avg_measurable P hf.1.continuous c₀ n).sub_const (P.encoded.ketAvg f c₀))).2
  convert hmat using 2
  funext a
  simp only [Function.comp, pack, avg_readDraw]

/-- The Gaussian scalar comparison gives the deterministic centering error at a frozen input [TP4b:1219-1239]. -/
theorem mean_ket_bias (hs : SmoothPrefix P.encoded K) (hf : PolySmooth f) (c₀ : Fin d → ℝ) :
    ∀ ε : ℝ, 0 < ε → Tendsto (fun n : ℕ => (n : ℝ) ^ ((1 / 2 : ℝ) - ε) *
      (readoutMean P E f n c₀ - P.encoded.ketAvg f c₀)) atTop (𝓝 0) := by
  let μ := primitiveLaw M V
  let g (n : ℕ) := readoutMean P (gaussianEntries M) f n c₀
  let z := P.encoded.ketAvg f c₀
  have hg (n : ℕ) : g n = ∫ x, P.avg f c₀ x ∂μ n := rfl
  have hcenter : OuterRate.RootRate .summable μ (fun n x => P.avg f c₀ x - g n) := by
    apply OuterRate.rootRate_of_even_moments
    intro k hk
    obtain ⟨B, D, hB⟩ := centered_scalar_jets P (gaussianEntries M) hs hf [] k hk
    let C := |B| * (1 + ‖c₀‖) ^ D
    refine ⟨C, fun n hn => ?_⟩
    obtain ⟨hI, hle⟩ := hB n c₀
    change Integrable (fun x => |P.avg f c₀ x - g n| ^ (2 * k)) (μ n) at hI
    change (∫ x, |P.avg f c₀ x - g n| ^ (2 * k) ∂μ n) ≤ _ at hle
    refine ⟨hI, hle.trans ?_⟩
    refine (div_le_div_of_nonneg_right ?_ (by positivity)).trans
      (div_le_div_of_nonneg_left (by dsimp [C]; positivity) (by positivity) ?_)
    · exact mul_le_mul_of_nonneg_right (le_abs_self B) (by positivity)
    · exact pow_le_pow_left₀ (Nat.cast_nonneg _) (by linarith : (n : ℝ) ≤ (n : ℝ) + 1) _
  have hket := frozen_gaussian_rate P hs hf c₀
  intro ε hε
  let a := (1 / 2 : ℝ) - ε
  have hGaussian : Tendsto (fun n : ℕ => (n : ℝ) ^ a * (g n - z)) atTop (𝓝 0) := by
    suffices hh : Tendsto (fun m : ℕ => ((m + 1 : ℕ) : ℝ) ^ a * (g (m + 1) - z)) atTop (𝓝 0) by
      exact (tendsto_add_atTop_iff_nat 1).1 hh
    apply Metric.tendsto_nhds.2
    intro δ hδ
    let t (n : ℕ) := (δ / 2) * (n : ℝ) ^ (-a)
    let A (n : ℕ) : Set (PrimitiveDraw M V n) := {x | t n ≤ |P.avg f c₀ x - g n|}
    let B (n : ℕ) : Set (PrimitiveDraw M V n) := {x | t n ≤ |P.avg f c₀ x - z|}
    have he : -a = -(1 / 2 : ℝ) + ε := by dsimp [a]; ring
    have hA : Rate.SummableRate (fun m => μ (m + 1) (A (m + 1))) := by
      simpa only [A, t, he] using hcenter ε hε (δ / 2) (by positivity)
    have hB : Rate.SummableRate (fun m => μ (m + 1) (B (m + 1))) := by
      simpa only [B, t, he] using hket ε hε (δ / 2) (by positivity)
    have ha := (ENNReal.summable_toReal hA).tendsto_atTop_zero.eventually_lt_const (show (0 : ℝ) < 1 / 2 by norm_num)
    have hb := (ENNReal.summable_toReal hB).tendsto_atTop_zero.eventually_lt_const (show (0 : ℝ) < 1 / 2 by norm_num)
    filter_upwards [ha, hb] with m ham hbm
    let n := m + 1
    have hn : (0 : ℝ) < n := Nat.cast_pos.2 (Nat.succ_pos m)
    have hgood : ∃ x, x ∉ A n ∧ x ∉ B n := by
      by_contra! hbad
      have hu : (Set.univ : Set (PrimitiveDraw M V n)) ⊆ A n ∪ B n := fun x _ => by
        by_cases hx : x ∈ A n
        · exact Or.inl hx
        · exact Or.inr (hbad x hx)
      have hh := (measure_mono (μ := μ n) hu).trans (measure_union_le (μ := μ n) (A n) (B n))
      rw [measure_univ] at hh
      have hAt := (measure_lt_top (μ n) (A n)).ne
      have hBt := (measure_lt_top (μ n) (B n)).ne
      have hh' := ENNReal.toReal_mono (ENNReal.add_ne_top.2 ⟨hAt, hBt⟩) hh
      rw [ENNReal.toReal_one, ENNReal.toReal_add hAt hBt] at hh'
      linarith only [hh', ham, hbm]
    obtain ⟨x, hx, hy⟩ := hgood
    have hx' : |P.avg f c₀ x - g n| < t n := lt_of_not_ge hx
    have hy' : |P.avg f c₀ x - z| < t n := lt_of_not_ge hy
    have hgap : |g n - z| < δ * (n : ℝ) ^ (-a) := by
      have hx'' : |g n - P.avg f c₀ x| < t n := by rwa [abs_sub_comm]
      have hh := (abs_sub_le (g n) (P.avg f c₀ x) z).trans_lt
        (add_lt_add hx'' hy')
      simpa only [t, ← add_mul, add_halves] using hh
    change dist ((n : ℝ) ^ a * (g n - z)) 0 < δ
    rw [Real.dist_eq, sub_zero, abs_mul, abs_of_nonneg (Real.rpow_nonneg hn.le _)]
    calc
      _ < (n : ℝ) ^ a * (δ * (n : ℝ) ^ (-a)) := mul_lt_mul_of_pos_left hgap (Real.rpow_pos_of_pos hn _)
      _ = δ := by rw [mul_left_comm, ← Real.rpow_add hn, add_neg_cancel, Real.rpow_zero, mul_one]
  obtain ⟨C, hC⟩ := mean_gaussian_comparison P E hs hf c₀
  have hswap : Tendsto (fun n : ℕ => (n : ℝ) ^ a * (readoutMean P E f n c₀ - g n)) atTop (𝓝 0) := by
    have hdecay : Tendsto (fun n : ℕ => |C| * (n : ℝ) ^ (-ε)) atTop (𝓝 0) := by
      have h := (tendsto_rpow_neg_atTop hε).comp (tendsto_natCast_atTop_atTop (R := ℝ))
      have h2 := h.const_mul |C|
      rw [mul_zero] at h2
      exact h2
    refine squeeze_zero_norm' ?_ hdecay
    filter_upwards [eventually_ge_atTop (1 : ℕ)] with n hn
    have hn₀ : (0 : ℝ) < n := Nat.cast_pos.2 hn
    rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (Real.rpow_nonneg hn₀.le _)]
    calc
      _ ≤ (n : ℝ) ^ a * (|C| / Real.sqrt n) := by
        apply mul_le_mul_of_nonneg_left _ (Real.rpow_nonneg hn₀.le _)
        rw [hg]
        exact (hC n hn).trans (div_le_div_of_nonneg_right (le_abs_self _) (Real.sqrt_nonneg _))
      _ = _ := by
        rw [Real.sqrt_eq_rpow, div_eq_mul_inv, mul_left_comm, ← Real.rpow_neg hn₀.le, ← Real.rpow_add hn₀]
        have he : a + -(1 / 2 : ℝ) = -ε := by dsimp [a]; ring
        rw [he]
  have ht := hswap.add hGaussian
  rw [add_zero] at ht
  apply ht.congr
  intro n
  dsimp only [a, z]
  ring

end TensorEngine.Programs.OuterNG
