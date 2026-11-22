import Mathlib.Analysis.Calculus.FDeriv.Symmetric
import Mathlib.Analysis.Calculus.ParametricIntegral
import Mathlib.Analysis.Convex.Integral
import Mathlib.Analysis.Convex.Mul
import Mathlib.Analysis.SpecialFunctions.Pow.Deriv
import TensorEngine.Proofs.Programs.OuterNG.Partials
import TensorEngine.Proofs.Programs.OuterRate.Primitive
import TensorEngine.Proofs.Programs.Univ.Lindeberg.Entry

open MeasureTheory Filter Topology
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
      simpa only [Real.norm_eq_abs, abs_mul, abs_pow, hp] using mixed_pow_bound (f w) (g w) i j)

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
    have hscale : Integrable (fun w => |(|t| + 1) * |D w| | ^ (i + 1 + j)) μ := by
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
      _ ≤ _ := add_le_add_left (mul_le_mul_of_nonneg_right habsu (abs_nonneg _)) _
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
    simpa only [ENNReal.toReal_ofReal ha0.le, Real.norm_of_nonneg (hf0 _), hfa] using hx
  have hg : MemLp g (ENNReal.ofReal (k : ℝ)) μ := by
    have hk0 : 0 < (k : ℝ) := by positivity
    apply (integrable_norm_rpow_iff (p := ENNReal.ofReal (k : ℝ))
      (hD.abs.pow_const 2).aestronglyMeasurable
      (ENNReal.ofReal_pos.2 hk0).ne' ENNReal.ofReal_ne_top).1
    simpa only [ENNReal.toReal_ofReal hk0.le, Real.norm_of_nonneg (hg0 _), hgb] using hd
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
    simpa only [abs_mul, mul_pow] using hd.const_mul (|t| ^ p)
  have hp1 : p - 1 + 1 = p := by omega
  have hp2 : p - 2 + 1 = p - 1 := by omega
  have hpcast : ((p - 1 : ℕ) : ℝ) = (p : ℝ) - 1 := Nat.cast_sub (by omega)
  have hpcast₁ : ((p - 1 : ℕ) : ℝ) + 1 = p := by rw [hpcast, sub_add_cancel]
  have hpcast₂ : ((p - 2 : ℕ) : ℝ) + 1 = (p : ℝ) - 1 := by
    rw [← Nat.cast_one, ← Nat.cast_add, hp2, hpcast]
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
        rw [ht.deriv, mul_one, ← (hv t).deriv]
        exact sub_nonpos.mpr (hv_le t)
    have hvt (t : ℝ) (ht : 0 ≤ t) : v t ≤ L * t := by
      have hh := hvdec ht
      dsimp only at hh
      linarith
    have hφsub (t : ℝ) : HasDerivAt (fun x => φ x - L / 2 * x ^ 2) (v t - L * t) t := by
      convert (hφ t).sub (((hasDerivAt_id t).pow 2).const_mul (L / 2)) using 1
      norm_num <;> ring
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
  simpa only [sub_eq_add_neg] using
    integrable_abs_pow_add hf hg.neg hi (by simpa only [abs_neg] using hj)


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
      (f := fun y => |F (x, y)|) (ae_of_all _ fun y => abs_nonneg _) (by simpa using hx.norm) hxp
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
        simp [mean, r, hp.ne', Real.zero_rpow (by positivity : 1 / (k : ℝ) ≠ 0)]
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
            rw [← integral_sub hz (by simpa only [T, Function.comp_apply, hcomm] using hz')]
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
            _ = 0 := integral_zero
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
    (hF.fderiv_right (m := 1) (by simp)).differentiableAt (by norm_num)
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
  let λ₁ := (volume : Measure ℝ).restrict (Set.Ioc 0 1)
  haveI : IsProbabilityMeasure λ₁ := ⟨by simp [λ₁, Real.volume_Ioc]⟩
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
      ⟨(contDiff_scaleAt e t).continuous.measurable, map_scaleAt ν e t⟩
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
        (ae_of_all _ fun X => by simpa only [Real.norm_eq_abs, abs_of_nonneg (pow_nonneg (abs_nonneg _) _)] using hdom X)
    refine ⟨hiH, ?_⟩
    calc
      _ ≤ ∫ X : W, (|X e| ^ (2 * p) + |J (scaleAt e t X)| ^ (2 * p)) ∂μ :=
        integral_mono hiH (hX.add hi) hdom
      _ ≤ m (2 * p) + A * (1 + ‖c‖) ^ D := by
        rw [integral_add hX hi]
        exact add_le_add hXb hb
      _ ≤ U := by
        dsimp only [U, R]
        rw [add_mul]
        exact add_le_add ((le_abs_self _).trans (le_mul_of_one_le_right (abs_nonneg _) hU1))
          (mul_le_mul_of_nonneg_right (le_abs_self _) (by positivity))
  have htime : ∀ᵐ t ∂λ₁, t ∈ Set.Icc (0 : ℝ) 1 :=
    (ae_restrict_mem (μ := (volume : Measure ℝ)) measurableSet_Ioc).mono
      fun _ ht => ⟨ht.1.le, ht.2⟩
  have hsecAE := htime.mono fun t ht => hsec t ht
  have hHp : Measurable (fun z : ℝ × W => |H z| ^ p) := (hH.abs.pow p).measurable
  have houter : Integrable (fun t => ∫ X : W, |H (t, X)| ^ p ∂μ) λ₁ :=
    (integrable_const U).mono' (hHp.stronglyMeasurable.integral_prod_right' (ν := μ)).aestronglyMeasurable
      (hsecAE.mono fun t ht => by
        rw [Real.norm_eq_abs, abs_of_nonneg (integral_nonneg fun _ => by positivity)]
        exact ht.2)
  have hnorm (z : ℝ × W) : ‖|H z| ^ p‖ = |H z| ^ p :=
    Real.norm_of_nonneg (pow_nonneg (abs_nonneg _) _)
  have hiH : Integrable (fun z : ℝ × W => |H z| ^ p) (λ₁.prod μ) :=
    (integrable_prod_iff hHp.aestronglyMeasurable).2
      ⟨hsecAE.mono (fun _ h => h.1), by simpa only [hnorm] using houter⟩
  have hiHb : ∫ z : ℝ × W, |H z| ^ p ∂λ₁.prod μ ≤ U := by
    rw [integral_prod _ hiH]
    simpa using integral_mono_ae houter (integrable_const U) (hsecAE.mono fun _ h => h.2)
  have hAvg := average_abs_pow (hH.measurable.comp measurable_swap) hp hiH.swap
  let Z (X : W) := G X - G (Function.update X e 0)
  have hz (X : W) : Z X = (∫ t, H (t, X) ∂λ₁) / N := by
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
  have hzpow (X : W) : |Z X| ^ p = |∫ t, H (t, X) ∂λ₁| ^ p / (n : ℝ) ^ (3 * k) := by
    rw [hz, abs_div, abs_of_pos hN, div_pow, hwidth]
  have hiZ : Integrable (fun X : W => |Z X| ^ p) μ := by
    simpa only [hzpow, div_eq_mul_inv, mul_comm] using hAvg.1.const_mul (((n : ℝ) ^ (3 * k))⁻¹)
  have hZb : ∫ X : W, |Z X| ^ p ∂μ ≤ U / (n : ℝ) ^ (3 * k) := by
    simp_rw [hzpow]
    rw [integral_div]
    apply div_le_div_of_nonneg_right _ (by positivity)
    exact hAvg.2.trans ((integral_preserved
      (Measure.measurePreserving_swap (μ := μ) (ν := λ₁)) hiH).le.trans hiHb)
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
      simpa only [sub_eq_add_neg, abs_neg] using add_abs_pow_bound p (Z z.1) (-Z (Function.update z.1 e z.2))
    _ = (2 : ℝ) ^ p * ((∫ X : W, |Z X| ^ p ∂μ) + ∫ X : W, |Z X| ^ p ∂μ) := by
      rw [integral_const_mul, integral_add h1 h2, integral_preserved hfst hiZ, integral_preserved hup hiZ]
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

/-- Finite-width expectation commutes with scalar differentiation and has uniform polynomial slope. -/
theorem mean_scalar_stability (hs : SmoothPrefix P.encoded K) (hf : PolySmooth f) :
    (∀ n, ContDiff ℝ ∞ (readoutMean P E f n)) ∧
    (∀ n (l : List (Fin d)) c, scalarPartial l (readoutMean P E f n) c =
      ∫ x, scalarPartial l (fun u => P.avg f u x) c ∂drawLaw E V n) ∧
    ∃ (B : ℝ) (D : ℕ), ∀ n c c',
      |readoutMean P E f n c - readoutMean P E f n c'| ≤ B * (1 + ‖c‖ + ‖c'‖) ^ D * ‖c - c'‖ := by
  sorry

/-- Mixed scalar derivatives of the centered readout have Gaussian-order even moments. -/
theorem centered_scalar_jets (hs : SmoothPrefix P.encoded K) (hf : PolySmooth f)
    (l : List (Fin d)) (k : ℕ) (hk : 0 < k) :
    ∃ (C : ℝ) (D : ℕ), ∀ n c,
      Integrable (fun x => |scalarPartial l (fun u => P.avg f u x - readoutMean P E f n u) c| ^ (2 * k))
        (drawLaw E V n) ∧
      ∫ x, |scalarPartial l (fun u => P.avg f u x - readoutMean P E f n u) c| ^ (2 * k)
        ∂drawLaw E V n ≤ C * (1 + ‖c‖) ^ D / ((n : ℝ) + 1) ^ k := by
  sorry

/-- Iterated one-dimensional FTC bounds a cube supremum by integrals of its mixed partials. -/
theorem unit_cube_jet_bound {d : ℕ} (F : (Fin d → ℝ) → ℝ) (hF : ContDiff ℝ ∞ F)
    (b x : Fin d → ℝ) (hx : x ∈ Set.Icc b (b + 1)) :
    |F x| ≤ ∑ r ∈ Finset.range (d + 1), ∑ t : Fin r → Fin d,
      ∫ u in Set.Icc b (b + 1), |scalarPartial (List.ofFn t) F u| := by
  sorry

/-- One envelope controls the centered field at all scalar parameters, including draw-dependent ones. -/
theorem uniform_fluctuations (hs : SmoothPrefix P.encoded K) (hf : PolySmooth f)
    (k : ℕ) (hk : 0 < k) :
    ∃ (D : ℕ) (C : ℝ) (Z : (n : ℕ) → PrimitiveDraw M V n → ℝ),
      (∀ n, Measurable (Z n)) ∧
      (∀ n, Integrable (fun x => |Z n x| ^ (2 * k)) (drawLaw E V n) ∧
        ∫ x, |Z n x| ^ (2 * k) ∂drawLaw E V n ≤ C / ((n : ℝ) + 1) ^ k) ∧
      ∀ n c x, |P.avg f c x - readoutMean P E f n c| ≤ |Z n x| * (1 + ‖c‖) ^ D := by
  sorry

/-- The smooth scalar bias changes by O(1/√n) in the Lindeberg swap [TP4b:lemma:dc_bound]. -/
theorem mean_gaussian_comparison (hs : SmoothPrefix P.encoded K) (hf : PolySmooth f) (c₀ : Fin d → ℝ) :
    ∃ C : ℝ, ∀ n, 0 < n →
      |readoutMean P E f n c₀ - ∫ x, P.avg f c₀ x ∂primitiveLaw M V n| ≤ C / Real.sqrt n := by
  sorry

/-- The Gaussian scalar comparison gives the deterministic centering error at a frozen input [TP4b:1219-1239]. -/
theorem mean_ket_bias (hs : SmoothPrefix P.encoded K) (hf : PolySmooth f) (c₀ : Fin d → ℝ) :
    ∀ ε : ℝ, 0 < ε → Tendsto (fun n : ℕ => (n : ℝ) ^ ((1 / 2 : ℝ) - ε) *
      (readoutMean P E f n c₀ - P.encoded.ketAvg f c₀)) atTop (𝓝 0) := by
  sorry

end TensorEngine.Programs.OuterNG
