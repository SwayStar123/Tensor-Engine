import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.Real.Sqrt

/- Derivatives and quantitative bounds for finite log-sum-exp expressions. -/
import TensorEngine.Proofs.SinkhornSensitivity.Defs
import TensorEngine.OpsReal.SinkhornFacts

namespace TensorEngine.SinkhornSensitivity

open scoped BigOperators

variable {ι : Type*} [Fintype ι]

/-- The probability weights associated with a weighted log-sum-exp. -/
noncomputable def lseWeights (w u : ι → ℝ) (l : ι) : ℝ :=
  w l * Real.exp (u l) / ∑ m, w m * Real.exp (u m)

private lemma lse_sum_pos (w u : ι → ℝ) (hw : ∀ l, 0 ≤ w l)
    (hpos : ∃ l, 0 < w l) : 0 < ∑ l, w l * Real.exp (u l) := by
  obtain ⟨l, hl⟩ := hpos
  exact Finset.sum_pos' (fun k _ => mul_nonneg (hw k) (Real.exp_pos _).le)
    ⟨l, Finset.mem_univ _, mul_pos hl (Real.exp_pos _)⟩

/-- Log-sum-exp weights form a probability vector. -/
theorem lseWeights_prob (w u : ι → ℝ) (hw : ∀ l, 0 ≤ w l)
    (hpos : ∃ l, 0 < w l) :
    (∀ l, 0 ≤ lseWeights w u l) ∧ ∑ l, lseWeights w u l = 1 := by
  have hS := lse_sum_pos w u hw hpos
  constructor
  · intro l
    exact div_nonneg (mul_nonneg (hw l) (Real.exp_pos _).le) hS.le
  · simp only [lseWeights, ← Finset.sum_div]
    exact div_self hS.ne'

/-- The derivative of a weighted log-sum-exp is its weighted mean derivative. -/
theorem lse_hasDerivAt (w : ι → ℝ) (hw : ∀ l, 0 ≤ w l)
    (hpos : ∃ l, 0 < w l) (u u' : ι → ℝ → ℝ) (t : ℝ)
    (hu : ∀ l, HasDerivAt (u l) (u' l t) t) :
    HasDerivAt (fun s => Real.log (∑ l, w l * Real.exp (u l s)))
      (∑ l, lseWeights w (fun l => u l t) l * u' l t) t := by
  have hS := lse_sum_pos w (fun l => u l t) hw hpos
  have hs : HasDerivAt (fun s => ∑ l, w l * Real.exp (u l s))
      (∑ l, w l * Real.exp (u l t) * u' l t) t := by
    convert HasDerivAt.sum
      (fun l (_ : l ∈ Finset.univ) => (hu l).exp.const_mul (w l)) using 1
    · ext s
      simp only [Finset.sum_apply]
    · apply Finset.sum_congr rfl
      intro l _
      ring
  convert hs.log hS.ne' using 1
  simp only [lseWeights, Finset.sum_div]
  field_simp

/-- Differentiating the log-sum-exp mean gives mean acceleration plus variance. -/
theorem lse_mean_hasDerivAt (w : ι → ℝ) (hw : ∀ l, 0 ≤ w l)
    (hpos : ∃ l, 0 < w l) (u u' u'' : ι → ℝ → ℝ) (t : ℝ)
    (hu : ∀ l, HasDerivAt (u l) (u' l t) t)
    (hu' : ∀ l, HasDerivAt (u' l) (u'' l t) t) :
    let p := lseWeights w (fun l => u l t)
    HasDerivAt (fun s => ∑ l, lseWeights w (fun l => u l s) l * u' l s)
      (∑ l, p l * u'' l t +
        (∑ l, p l * u' l t ^ 2 - (∑ l, p l * u' l t) ^ 2)) t := by
  dsimp only
  let S : ℝ := ∑ l, w l * Real.exp (u l t)
  let N : ℝ := ∑ l, w l * Real.exp (u l t) * u' l t
  have hS : 0 < S := lse_sum_pos w (fun l => u l t) hw hpos
  have hs : HasDerivAt (fun s => ∑ l, w l * Real.exp (u l s)) N t := by
    convert HasDerivAt.sum
      (fun l (_ : l ∈ Finset.univ) => (hu l).exp.const_mul (w l)) using 1
    · ext s
      simp only [Finset.sum_apply]
    · dsimp [N]
      apply Finset.sum_congr rfl
      intro l _
      ring
  have hn : HasDerivAt (fun s => ∑ l, w l * Real.exp (u l s) * u' l s)
      (∑ l, w l * Real.exp (u l t) * (u' l t ^ 2 + u'' l t)) t := by
    convert HasDerivAt.sum
      (fun l (_ : l ∈ Finset.univ) => ((hu l).exp.const_mul (w l)).mul (hu' l)) using 1
    · ext s
      simp only [Finset.sum_apply, Pi.mul_apply]
    · apply Finset.sum_congr rfl
      intro l _
      ring
  have hquot := hn.div hs hS.ne'
  convert hquot using 1
  · funext s
    simp only [lseWeights, div_eq_mul_inv]
    change (∑ x, w x * Real.exp (u x s) * _⁻¹ * u' x s) = _
    rw [show (∑ x, w x * Real.exp (u x s) * _⁻¹ * u' x s) =
        (∑ x, w x * Real.exp (u x s) * u' x s) * _⁻¹ by
      rw [Finset.sum_mul]
      apply Finset.sum_congr rfl
      intro l _
      ring]
    rfl
  · simp only [lseWeights, div_eq_mul_inv]
    dsimp [S, N] at hS ⊢
    have hmove (f : ι → ℝ) :
        (∑ x, (w x * Real.exp (u x t) * (∑ x, w x * Real.exp (u x t))⁻¹) * f x) =
          (∑ x, w x * Real.exp (u x t) * f x) *
            (∑ x, w x * Real.exp (u x t))⁻¹ := by
      rw [Finset.sum_mul]
      apply Finset.sum_congr rfl
      intro l _
      ring
    rw [hmove, hmove, hmove]
    field_simp [hS.ne']
    simp only [Finset.mul_sum, Finset.sum_mul]
    rw [Finset.sum_comm]
    have hdist (f g : ι → ι → ℝ) :
        (∑ x, ∑ y, (f x y + g x y)) = (∑ x, ∑ y, f x y) + ∑ x, ∑ y, g x y := by
      simp only [Finset.sum_add_distrib]
    have hsplit :
        (∑ x, ∑ i, w i * Real.exp (u i t) *
          (w x * Real.exp (u x t) * (u' x t ^ 2 + u'' x t))) =
        (∑ x, ∑ i, w i * Real.exp (u i t) *
          (w x * Real.exp (u x t) * u' x t ^ 2)) +
        ∑ x, ∑ i, w i * Real.exp (u i t) * (w x * Real.exp (u x t) * u'' x t) := by
      rw [← hdist]
      apply Finset.sum_congr rfl
      intro x _
      apply Finset.sum_congr rfl
      intro i _
      ring
    rw [hsplit]
    have hucomm :
        (∑ x, ∑ y, w x * Real.exp (u x t) * u'' x t * (w y * Real.exp (u y t))) =
        ∑ x, ∑ y, w y * Real.exp (u y t) * (w x * Real.exp (u x t) * u'' x t) := by
      apply Finset.sum_congr rfl
      intro x _
      apply Finset.sum_congr rfl
      intro y _
      ring
    rw [hucomm]
    ring

/-- A finite probability distribution has variance at most one quarter of its squared oscillation. -/
theorem variance_le_osc_sq (p a : ι → ℝ) (d : ℝ) (hp0 : ∀ l, 0 ≤ p l)
    (hp1 : ∑ l, p l = 1) (ha : ∀ l m, |a l - a m| ≤ d) :
    0 ≤ ∑ l, p l * a l ^ 2 - (∑ l, p l * a l) ^ 2 ∧
      ∑ l, p l * a l ^ 2 - (∑ l, p l * a l) ^ 2 ≤ d ^ 2 / 4 := by
  classical
  have hne : (Finset.univ : Finset ι).Nonempty := by
    by_contra h
    rw [Finset.not_nonempty_iff_eq_empty.mp h] at hp1
    norm_num at hp1
  obtain ⟨lo, -, hlo⟩ := Finset.exists_min_image Finset.univ a hne
  obtain ⟨hi, -, hhi⟩ := Finset.exists_max_image Finset.univ a hne
  have hlo' (l : ι) : a lo ≤ a l := hlo l (Finset.mem_univ l)
  have hhi' (l : ι) : a l ≤ a hi := hhi l (Finset.mem_univ l)
  have hrange : a hi - a lo ≤ d := by
    have := ha hi lo
    rw [abs_of_nonneg (sub_nonneg.mpr (hlo' hi))] at this
    exact this
  have hd : 0 ≤ d := le_trans (sub_nonneg.mpr (hlo' hi)) hrange
  constructor
  · have hcs := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ
        (fun l => Real.sqrt (p l)) (fun l => Real.sqrt (p l) * a l)
    have e1 : ∑ l, Real.sqrt (p l) * (Real.sqrt (p l) * a l) = ∑ l, p l * a l := by
      apply Finset.sum_congr rfl
      intro l _
      rw [← mul_assoc, Real.mul_self_sqrt (hp0 l)]
    have e2 : ∑ l, Real.sqrt (p l) ^ 2 = ∑ l, p l := by
      apply Finset.sum_congr rfl
      intro l _
      exact Real.sq_sqrt (hp0 l)
    have e3 : ∑ l, (Real.sqrt (p l) * a l) ^ 2 = ∑ l, p l * a l ^ 2 := by
      apply Finset.sum_congr rfl
      intro l _
      rw [mul_pow, Real.sq_sqrt (hp0 l)]
    rw [e1, e2, e3, hp1, one_mul] at hcs
    linarith
  · let c := (a lo + a hi) / 2
    have hcenter (l : ι) : |a l - c| ≤ d / 2 := by
      rw [abs_le]
      constructor <;> dsimp [c] <;> linarith [hlo' l, hhi' l, hrange]
    have hsquares : ∑ l, p l * (a l - c) ^ 2 ≤ d ^ 2 / 4 := by
      calc
        _ ≤ ∑ l, p l * (d / 2) ^ 2 := Finset.sum_le_sum fun l _ => by
          exact mul_le_mul_of_nonneg_left
            (sq_le_sq.mpr (by rw [abs_of_nonneg (div_nonneg hd (by norm_num))]; exact hcenter l))
            (hp0 l)
        _ = d ^ 2 / 4 := by rw [← Finset.sum_mul, hp1]; ring
    have hid : ∑ l, p l * a l ^ 2 - (∑ l, p l * a l) ^ 2 =
        (∑ l, p l * (a l - c) ^ 2) - (∑ l, p l * a l - c) ^ 2 := by
      rw [show (∑ l, p l * (a l - c) ^ 2) =
          ∑ l, (p l * a l ^ 2 - 2 * c * (p l * a l) + c ^ 2 * p l) by
        apply Finset.sum_congr rfl
        intro l _
        ring]
      rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum,
        ← Finset.mul_sum, hp1]
      ring
    rw [hid]
    exact (sub_le_self _ (sq_nonneg _)).trans hsquares

/-- A weighted mean differs from every entry by at most the oscillation. -/
theorem mean_sub_le_osc (p a : ι → ℝ) (d : ℝ) (hp0 : ∀ l, 0 ≤ p l)
    (hp1 : ∑ l, p l = 1) (ha : ∀ l m, |a l - a m| ≤ d) :
    ∀ m, |∑ l, p l * a l - a m| ≤ d := by
  intro m
  have hid : ∑ l, p l * a l - a m = ∑ l, p l * (a l - a m) := by
    rw [show (∑ l, p l * (a l - a m)) = ∑ l, (p l * a l - p l * a m) by
      apply Finset.sum_congr rfl
      intro l _
      ring]
    rw [Finset.sum_sub_distrib, ← Finset.sum_mul, hp1]
    ring
  rw [hid]
  calc
    |∑ l, p l * (a l - a m)| ≤ ∑ l, |p l * (a l - a m)| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ l, p l * d := Finset.sum_le_sum fun l _ => by
      rw [abs_mul, abs_of_nonneg (hp0 l)]
      exact mul_le_mul_of_nonneg_left (ha l m) (hp0 l)
    _ = d := by rw [← Finset.sum_mul, hp1, one_mul]

/-- Along an affine line, every log softmax-plus-floor entry has controlled first two derivatives. -/
theorem logInput_line {n : ℕ} (ε e : ℝ) (hε : 0 ≤ ε)
    (Z E : Fin n → Fin n → ℝ) (hE : ∀ i j, |E i j| ≤ e) (i j : Fin n) :
    ∃ b1 b2 : ℝ → ℝ, ∀ t,
      HasDerivAt (fun s => logInput ε (fun a b => Z a b + s * E a b) i j) (b1 t) t ∧
      HasDerivAt b1 (b2 t) t ∧ |b1 t| ≤ 2 * e ∧ |b2 t| ≤ 2 * e ^ 2 := by
  classical
  let wn : Fin n → ℝ := fun l => if l = j then 1 + ε else ε
  let wd : Fin n → ℝ := fun _ => 1
  let u : Fin n → ℝ → ℝ := fun l t => Z i l + t * E i l
  let v : Fin n → ℝ → ℝ := fun l _ => E i l
  let z : Fin n → ℝ → ℝ := fun _ _ => 0
  let pn : ℝ → Fin n → ℝ := fun t => lseWeights wn (fun l => u l t)
  let pd : ℝ → Fin n → ℝ := fun t => lseWeights wd (fun l => u l t)
  let b1 : ℝ → ℝ := fun t => (∑ l, pn t l * E i l) - ∑ l, pd t l * E i l
  let b2 : ℝ → ℝ := fun t =>
    ((∑ l, pn t l * E i l ^ 2) - (∑ l, pn t l * E i l) ^ 2) -
    ((∑ l, pd t l * E i l ^ 2) - (∑ l, pd t l * E i l) ^ 2)
  refine ⟨b1, b2, fun t => ?_⟩
  have hwn : ∀ l, 0 ≤ wn l := by
    intro l
    dsimp [wn]
    split <;> linarith
  have hwd : ∀ l, 0 ≤ wd l := fun _ => by simp [wd]
  have hwnpos : ∃ l, 0 < wn l := ⟨j, by simp [wn]; linarith⟩
  have hwdpos : ∃ l, 0 < wd l := ⟨j, by simp [wd]⟩
  have hu : ∀ l, HasDerivAt (u l) (v l t) t := by
    intro l
    convert (hasDerivAt_const t (Z i l)).add ((hasDerivAt_id t).mul_const (E i l)) using 1
    · ext x
      rfl
    · simp [v]
  have hv : ∀ l, HasDerivAt (v l) (z l t) t := by
    intro l
    simpa [v, z] using hasDerivAt_const t (E i l)
  have hn1 := lse_hasDerivAt wn hwn hwnpos u v t hu
  have hd1 := lse_hasDerivAt wd hwd hwdpos u v t hu
  have hn2 := lse_mean_hasDerivAt wn hwn hwnpos u v z t hu hv
  have hd2 := lse_mean_hasDerivAt wd hwd hwdpos u v z t hu hv
  have hformula (s : ℝ) :
      logInput ε (fun a b => Z a b + s * E a b) i j =
        Real.log (∑ l, wn l * Real.exp (u l s)) -
          Real.log (∑ l, wd l * Real.exp (u l s)) := by
    let S := ∑ l, Real.exp (u l s)
    have hS : 0 < S := Finset.sum_pos (fun l _ => Real.exp_pos _)
      ⟨j, Finset.mem_univ j⟩
    have hshift : Real.exp (u j s - Ops.maxFin n (u · s)) /
        (∑ l, Real.exp (u l s - Ops.maxFin n (u · s))) = Real.exp (u j s) / S := by
      simp_rw [Real.exp_sub]
      rw [← Finset.sum_div]
      dsimp [S]
      field_simp
    have hnum : ∑ l, wn l * Real.exp (u l s) = Real.exp (u j s) + ε * S := by
      dsimp [wn]
      rw [show (∑ l, (if l = j then 1 + ε else ε) * Real.exp (u l s)) =
          ∑ l, (ε * Real.exp (u l s) + if l = j then Real.exp (u l s) else 0) by
        apply Finset.sum_congr rfl
        intro l _
        split <;> ring]
      rw [Finset.sum_add_distrib, ← Finset.mul_sum]
      simp only [Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
      dsimp [S]
      ring
    have hnumpos : 0 < ∑ l, wn l * Real.exp (u l s) := lse_sum_pos wn _ hwn hwnpos
    simp only [logInput, Ops.sinkhornSoftmax, Ops.softmaxRow, Ops.sumFin_eq_sum]
    change Real.log (Real.exp (u j s - Ops.maxFin n (u · s)) /
      (∑ l, Real.exp (u l s - Ops.maxFin n (u · s))) + ε) = _
    rw [hshift, show Real.exp (u j s) / S + ε =
      (Real.exp (u j s) + ε * S) / S by field_simp, ← hnum,
      Real.log_div hnumpos.ne' hS.ne']
    simp [wd, S]
  have hfirst : HasDerivAt
      (fun s => logInput ε (fun a b => Z a b + s * E a b) i j) (b1 t) t := by
    convert hn1.sub hd1 using 1
    · ext s
      exact hformula s
  have hsecond : HasDerivAt b1 (b2 t) t := by
    convert hn2.sub hd2 using 1
    simp [b2, pn, pd, v, z]
  have hpN := lseWeights_prob wn (fun l => u l t) hwn hwnpos
  have hpD := lseWeights_prob wd (fun l => u l t) hwd hwdpos
  have he0 : 0 ≤ e := le_trans (abs_nonneg (E i j)) (hE i j)
  have hmean (p : Fin n → ℝ) (hp0 : ∀ l, 0 ≤ p l) (hp1 : ∑ l, p l = 1) :
      |∑ l, p l * E i l| ≤ e := by
    calc
      _ ≤ ∑ l, |p l * E i l| := Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ l, p l * e := Finset.sum_le_sum fun l _ => by
        rw [abs_mul, abs_of_nonneg (hp0 l)]
        exact mul_le_mul_of_nonneg_left (hE i l) (hp0 l)
      _ = e := by rw [← Finset.sum_mul, hp1, one_mul]
  have hosc : ∀ l m, |E i l - E i m| ≤ 2 * e := by
    intro l m
    calc
      |E i l - E i m| ≤ |E i l| + |E i m| := abs_sub _ _
      _ ≤ 2 * e := by linarith [hE i l, hE i m]
  have hvN := variance_le_osc_sq (pn t) (E i) (2 * e) hpN.1 hpN.2 hosc
  have hvD := variance_le_osc_sq (pd t) (E i) (2 * e) hpD.1 hpD.2 hosc
  refine ⟨hfirst, hsecond, ?_, ?_⟩
  · dsimp [b1]
    exact (abs_sub _ _).trans (by linarith [hmean _ hpN.1 hpN.2, hmean _ hpD.1 hpD.2])
  · dsimp [b2]
    have hbound : (2 * e) ^ 2 / 4 = e ^ 2 := by ring
    rw [hbound] at hvN hvD
    rw [abs_le]
    constructor <;> nlinarith

#print axioms lseWeights_prob
#print axioms lse_hasDerivAt
#print axioms lse_mean_hasDerivAt
#print axioms variance_le_osc_sq
#print axioms mean_sub_le_osc
#print axioms logInput_line

end TensorEngine.SinkhornSensitivity

