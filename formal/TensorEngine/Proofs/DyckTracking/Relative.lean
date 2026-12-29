/- A common frame keeps the weights of the declared reads in a comparison of
   two different frozen recursions. The Gaussian factors need not be close. -/
import TensorEngine.Proofs.DyckTracking.CovCompare
import TensorEngine.Proofs.DyckTracking.PairFrame
import TensorEngine.Proofs.DyckTracking.PopDirections

open MeasureTheory Finset
open scoped Matrix Classical

noncomputable section

namespace TensorEngine.DyckTracking.AllRoots

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward PathJet

variable {C ι : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k L : ℕ}
  {U : Usage C M 0} {N : ι → PosProfile C} {fl : ι → C → ℝ} {a z : ι → Entries k}
  {B : Table L} {P Z : ι → Knobs L} {E D A : ℝ} {m : PosProfile C}
  {W V : ι → Row k ≃L[ℝ] Row k} {δ : ι → ℝ}

def budget (U : Usage C M 0) (N : ι → PosProfile C) (fl : ι → C → ℝ) (i : ι) (j r : ℕ) :=
  U.refocusSum (N i) j r + fl i (U.skeleton.outputClass j)

def allowance (U : Usage C M 0) (N : ι → PosProfile C) (fl : ι → C → ℝ) (k : ℕ) (i : ι) (j : Fin k) :=
  incoming U (N i) k j + k * fl i (U.skeleton.inputClass k)

/-- The Gaussian score of the input of instruction k after solving the
frozen triangular recursion, in a direction on the fixed support. -/
def responseAt (U : Usage C M 0) (R : Row k →L[ℝ] Row k) (W : Row k ≃L[ℝ] Row k)
    (a : Entries k) (d : Row k) :=
  ∫ x, predicted U R W a x * (W.symm d ⬝ᵥ x) ∂stdPi k

omit [Fintype C] [DecidableEq C] [Nonempty C] in
lemma allowance_nonneg (hfl : ∀ i c, 0 ≤ fl i c) (i) (t : Fin k) : 0 ≤ allowance U N fl k i t :=
  add_nonneg (incoming_nonneg _ _) (mul_nonneg (Nat.cast_nonneg _) (hfl _ _))

omit [Fintype C] [Nonempty C] in
lemma advance_box (ha : ∀ i j r, |entry (a i) j r| ≤ D) (hz : ∀ i j r, |entry (z i) j r| ≤ D)
    (hd : ∀ i, δ i ∈ Set.Icc (0:ℝ) 1) (i j r) : |entry (advance a z δ i) j r| ≤ 2*D := by
  have he : entry (advance a z δ i) j r = entry (a i) j r + δ i * entry (z i) j r := by
    unfold entry
    split_ifs <;> simp [advance]
  rw [he, two_mul]
  refine (abs_add_le _ _).trans (add_le_add (ha i j r) ?_)
  rw [abs_mul, abs_of_nonneg (hd i).1]
  exact (mul_le_of_le_one_left (abs_nonneg _) (hd i).2).trans (hz i j r)

variable (h : FreeReusable U K) (hk : k < K)
include h hk

theorem relative_fixed (hfl : ∀ i c, 0 ≤ fl i c) (hδ : ∀ i, δ i ∈ Set.Ioc (0:ℝ) 1)
    (hc : CovClose W V δ) (hw : Envelope W A) (hv : Envelope V A)
    (hp : Adapted U (budget U N fl) a (project U m k) B P E)
    (hz : Adapted U (budget U N fl) z (project U m k) B Z E)
    (ha : ∀ i, PolyBounded (predicted U (project U m k) (W i) (a i)))
    (hb : ∀ i, PolyBounded (predicted U (project U m k) (V i) (advance a z δ i)))
    (d : Row k) (hd : project U m k d = d) :
    ∃ c : ℝ, 0 ≤ c ∧ ∀ i,
      |responseAt U (project U m k) (V i) (advance a z δ i) d -
        responseAt U (project U m k) (W i) (a i) d| ≤ c * δ i * charge (allowance U N fl k i) d := by
  have hf := prefix_free h hk
  have hE := hp.pos
  have hq := hp.advance hz (δ := δ) (fun i => ⟨(hδ i).1.le, (hδ i).2⟩)
  obtain ⟨c, h0, hbound⟩ := hc.labelled_change hw hv (fun i => (hδ i).1) (hp.comp d hd)
    (reads_xg hf) (regular_xg hf _) (polynomial_xg hf _) hq.pos.le
  refine ⟨c, h0, fun i => ?_⟩
  let w (l) := max |(P i).2 l| |(Z i).2 l| / E
  have hw0 (l) : 0 ≤ w l := div_nonneg (le_max_of_le_left (abs_nonneg _)) hE.le
  have hw1 (l) : w l ≤ 1 := (div_le_one hE).mpr (max_le
    ((norm_le_pi_norm _ l).trans ((norm_snd_le _).trans (hp.box i)))
    ((norm_le_pi_norm _ l).trans ((norm_snd_le _).trans (hz.box i))))
  have hlink (l : Fin L) (j : Fin k) (r) (hr : r ∈ U.partners j) (hn : B l j r ≠ 0) :
      w l ≤ budget U N fl i j r :=
    (div_le_iff₀ hE).mpr ((max_le (hp.active i l j r hr hn) (hz.active i l j r hr hn)).trans_eq (mul_comm _ _))
  have hpath (ls) (hs : Path U B d k ls) : price w ls ≤ charge (allowance U N fl k i) d := by
    obtain ⟨t, hdt, he⟩ := price_path_floor (n := N i) (hfl i) hw0 hw1 hlink hs
    let T (t) := if d t ≠ 0 then allowance U N fl k i t else 0
    exact he.trans ((show allowance U N fl k i t = T t from (ite_eq_left hdt).symm).trans_le
      (single_le_sum (f := T) (fun j _ => ite_nonneg (allowance_nonneg hfl i j) le_rfl) (mem_univ t)))
  have he (l) : E * w l = max |(P i).2 l| |(Z i).2 l| := mul_div_cancel₀ _ hE.ne'
  have ht (l) : E * w l ≤ 2 * E * w l := by
    rw [mul_assoc]
    exact le_mul_of_one_le_left (mul_nonneg hE.le (hw0 _)) (by norm_num)
  have hc' (l) : |δ i * (Z i).2 l| ≤ δ i * (E * w l) := by
    rw [abs_mul, abs_of_pos (hδ i).1, he]
    exact mul_le_mul_of_nonneg_left (le_max_right _ _) (hδ i).1.le
  have hx := hp.source_moment h hk (W i) i ((W i).symm d) (ha i)
  have hy := hq.source_moment h hk (V i) i ((V i).symm d) (hb i)
  rw [ContinuousLinearEquiv.apply_symm_apply, hd] at hx hy
  rw [responseAt, responseAt, ← hy, ← hx]
  refine hbound i w hw0 hw1 _ _ (by simpa only [hp.base, abs_zero] using hq.pos.le)
    ((hq.base i).trans (hp.base i).symm)
    (fun l => (le_max_left _ _).trans ((he l).symm.trans_le (ht l))) ?_ ?_ _
    (sum_nonneg fun j _ => ite_nonneg (allowance_nonneg hfl i j) le_rfl) hpath
  · intro l
    simp only [Prod.snd_add, Pi.add_apply, Prod.smul_snd, Pi.smul_apply, smul_eq_mul]
    rw [two_mul, add_mul]
    exact (abs_add_le _ _).trans (add_le_add ((le_max_left _ _).trans_eq (he l).symm)
      ((hc' l).trans (mul_le_of_le_one_left (mul_nonneg hE.le (hw0 _)) (hδ i).2)))
  · intro l
    simp only [Prod.snd_add, Pi.add_apply, Prod.smul_snd, Pi.smul_apply, smul_eq_mul, add_sub_cancel_left]
    rw [mul_right_comm, mul_comm _ (δ i)]
    exact (hc' l).trans (mul_le_mul_of_nonneg_left (ht l) (hδ i).1.le)

omit h hk [Fintype C] [DecidableEq C] [Nonempty C] in
private lemma projected_dual (R : Row k →L[ℝ] Row k) (f : Row k → ℝ)
    (hf : ∀ d, f d = ∑ j : Fin k, d j * f (Pi.single j 1))
    (hw : Row k) (hh : ∀ j, 0 ≤ hw j)
    (hb : ∀ d, f d ≤ ∑ j, hw j * |R d j|) :
    ∃ b : Row k, (∀ j, |b j| ≤ hw j) ∧ ∀ d, f d = b ⬝ᵥ (R d) := by
  let L (j t : Fin k) := R (Pi.single t 1) j
  have he (j) (d : Row k) : R d j = L j ⬝ᵥ d := by
    conv_lhs => rw [pi_eq_sum_univ' d, map_sum, Finset.sum_apply]
    exact sum_congr rfl fun t _ => by rw [map_smul, Pi.smul_apply, smul_eq_mul, mul_comm]
  let y (j : Fin k) := f (Pi.single j 1)
  have hy (d) : f d = y ⬝ᵥ d := (hf d).trans (dotProduct_comm d y)
  obtain ⟨b, h, ha⟩ := ShiftBox.represent L hw y hh (fun d => by
    rw [← hy]
    exact (hb d).trans_eq (sum_congr rfl fun j _ => by rw [he]))
  exact ⟨b, h, fun d => (hy d).trans ((ha d).trans (sum_congr rfl fun j _ => by rw [← he]))⟩

/-- Uniform in *all* directions. The difference admits a single linear
representative, paying the incoming weight and the input floor at each slot. -/
theorem relative_coefficients (hfl : ∀ i c, 0 ≤ fl i c) (hδ : ∀ i, δ i ∈ Set.Ioc (0:ℝ) 1)
    (hc : CovClose W V δ) (hw : Envelope W A) (hv : Envelope V A) (hD : 0 < D)
    (ha : Controlled U (project U m k) a (budget U N fl) D)
    (hz : Controlled U (project U m k) z (budget U N fl) D) :
    ∃ c : ℝ, 0 ≤ c ∧ ∀ i, ∃ b : Row k, (∀ j, |b j| ≤ c * δ i * allowance U N fl k i j) ∧
      ∀ d, project U m k d = d →
        responseAt U (project U m k) (V i) (advance a z δ i) d -
          responseAt U (project U m k) (W i) (a i) d = b ⬝ᵥ d := by
  let R := project U m k
  let a' := advance a z δ
  obtain ⟨L, B, P, Z, E, hp, hx⟩ := paired_frame h hk m hD ha hz
  obtain ⟨X, _, p, hX⟩ := predict_growth h hk ha.box hw R
  obtain ⟨Y, _, q, hY⟩ := predict_growth h hk
    (advance_box ha.box hz.box (δ := δ) (fun i => ⟨(hδ i).1.le, (hδ i).2⟩)) hv R
  have hP (i) : PolyBounded (predicted U R (W i) (a i)) := ⟨X, p, hX i⟩
  have hQ (i) : PolyBounded (predicted U R (V i) (a' i)) := ⟨Y, q, hY i⟩
  choose u hu using fun i => ShiftBox.moments (predicted_meas h hk R (W i) (a i)) (hP i)
  choose v hv' using fun i => ShiftBox.moments (predicted_meas h hk R (V i) (a' i)) (hQ i)
  let f (i) (d : Row k) := (v i ⬝ᵥ (V i).symm (R d) - u i ⬝ᵥ (W i).symm (R d)) / δ i
  have hf (i) (d : Row k) : f i d = ∑ j : Fin k, d j * f i (Pi.single j 1) := by
    conv_lhs => rw [pi_eq_sum_univ' d]
    simp only [f, map_sum, map_smul, dotProduct_sum, dotProduct_smul, smul_eq_mul,
      ← sum_sub_distrib, Finset.sum_div]
    exact sum_congr rfl fun _ _ => by ring
  let y (i : ι) (j : Fin k) := f i (Pi.single j 1)
  have hy (i d) : f i d = y i ⬝ᵥ d := (hf i d).trans (dotProduct_comm d (y i))
  have he (i d) : f i d =
      (responseAt U R (V i) (a' i) (R d) - responseAt U R (W i) (a i) (R d)) / δ i := by
    unfold f
    rw [hu, hv']
    rfl
  have hall (i j) : 0 ≤ allowance U N fl k i j := allowance_nonneg hfl i j
  have fixed (d) (hd : R d = d) : ∃ c : ℝ, 0 ≤ c ∧ ∀ i t, R t = d →
      |y i ⬝ᵥ t| ≤ c * charge (allowance U N fl k i) d := by
    obtain ⟨c, h0, hb⟩ := relative_fixed h hk hfl hδ hc hw hv hp hx hP hQ d hd
    refine ⟨c, h0, fun i t ht => ?_⟩
    rw [← hy, he, ht, abs_div, abs_of_pos (hδ i).1, div_le_iff₀ (hδ i).1, mul_right_comm]
    exact hb i
  obtain ⟨c, h0, hb⟩ := uniform_directions (R := R)
    (W := fun _ => ContinuousLinearEquiv.refl ℝ _) (project_proj h hk.le) hall fixed
  refine ⟨c, h0, fun i => ?_⟩
  obtain ⟨b, hle, hfit⟩ := projected_dual R (f i) (hf i) (fun j => c * allowance U N fl k i j)
    (fun _ => mul_nonneg h0 (hall _ _)) (fun d => (hy i d).trans_le (hb i d))
  refine ⟨δ i • b, fun j => ?_, fun d hd => ?_⟩
  · rw [Pi.smul_apply, smul_eq_mul, abs_mul, abs_of_pos (hδ i).1, mul_comm c, mul_assoc]
    exact mul_le_mul_of_nonneg_left (hle j) (hδ i).1.le
  · have hh := hfit d
    rw [he, show R d = d from hd, div_eq_iff (hδ i).1.ne', mul_comm] at hh
    rw [smul_dotProduct, smul_eq_mul]
    exact hh

end TensorEngine.DyckTracking.AllRoots
