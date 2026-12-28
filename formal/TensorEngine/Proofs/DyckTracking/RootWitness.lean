/- A dependent row with a constant gate, expressed as the difference of two nonconstant gates.
   Keeping only independent columns gives two nonzero coefficients with opposite signs. -/
import TensorEngine.Proofs.DyckTracking.RetainedRoots
import TensorEngine.Proofs.DyckTracking.ReuseLeast
import TensorEngine.Proofs.DyckTracking.Witness

open MeasureTheory ProbabilityTheory Finset Filter Real
open scoped Classical Topology

noncomputable section

namespace TensorEngine.DyckTracking.AllRoots

open BorelFeedback (Row)
open BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

/-- A is rectangular and B acts within its wide class. The inputs of the three B uses
are z₀, 1 + z₀, 1. The first Bᵀ reads only the third B, the last reads the first two. -/
def cancelProgram : Program (Fin 2) 2 0 where
  mat k := if k = 0 ∨ k = 5 then 0 else 1
  tr k := decide (4 ≤ k)
  source m := if m = 0 then 0 else 1
  target _ := 1
  time := Fin.elim0
  ordered j := j.elim0
  scalar j := j.elim0
  φ k x := match k with
    | 1 => eg x.1 0
    | 2 => 1 + eg x.1 0
    | 4 => eg x.1 3
    | 5 => eg x.1 4
    | 6 => eg x.1 1 + eg x.1 2
    | _ => 1
  momentClass := Fin.elim0

def cancelUsage : Usage (Fin 2) 2 0 where
  skeleton := cancelProgram
  reads k := match k with
    | 1 | 2 => {0}
    | 4 => {3}
    | 5 => {4}
    | 6 => {1,2}
    | _ => ∅
  causal := by
    intro k j hj
    match k with
    | 1 | 2 | 4 | 5 | 6 =>
      simp only [mem_insert, mem_singleton] at hj
      first
      | subst j
        exact ⟨by decide, rfl⟩
      | rcases hj with rfl | rfl <;> exact ⟨by decide, rfl⟩
    | 0 | _+7 => simp at hj

local notation "V" => cancelUsage

private lemma lip_proj {k : ℕ} (j : Fin k) : PolyLip (fun x : Row k => x j) := by
  refine ⟨1, 1, zero_le_one, fun x => ?_, fun x y => ?_⟩
  · simpa using (norm_le_pi_norm x j).trans (le_add_of_nonneg_left zero_le_one)
  · have hh : |x j - y j| ≤ ‖x - y‖ := norm_le_pi_norm (x-y) j
    exact hh.trans (le_mul_of_one_le_left (norm_nonneg _) (by
      simp only [pow_one, one_mul]
      linarith [norm_nonneg x, norm_nonneg y]))

private lemma lip_add {k : ℕ} {f g : Row k → ℝ} (hf : PolyLip f) (hg : PolyLip g) :
    PolyLip (fun x => f x + g x) := by
  obtain ⟨A, d, hA, ha, hda⟩ := hf
  obtain ⟨B, p, hB, hb, hdb⟩ := hg
  refine ⟨A+B, d+p, by positivity, fun x => ?_, fun x y => ?_⟩
  · rw [add_mul]
    exact (abs_add_le _ _).trans (add_le_add
      ((ha x).trans (mul_le_mul_of_nonneg_left (pow_le_pow_right₀ (one_le_one_add_norm x) (by omega)) hA))
      ((hb x).trans (mul_le_mul_of_nonneg_left (pow_le_pow_right₀ (one_le_one_add_norm x) (by omega)) hB)))
  · have h1 : 1 ≤ 1 + ‖x‖ + ‖y‖ := by linarith [norm_nonneg x, norm_nonneg y]
    rw [add_sub_add_comm, add_mul, add_mul]
    refine (abs_add_le _ _).trans (add_le_add ((hda x y).trans ?_) ((hdb x y).trans ?_)) <;> gcongr <;> omega

private lemma lip_one {k : ℕ} : PolyLip (fun _ : Row k => 1) :=
  ⟨1, 0, zero_le_one, fun _ => by simp, fun _ _ => by simp⟩

lemma cancel_lip : ∀ j < 7, PolyLip (gate₀ V j) := by
  intro j hj
  interval_cases j
  · exact lip_one
  · exact lip_proj 0
  · exact lip_add lip_one (lip_proj 0)
  · exact lip_one
  · exact lip_proj 3
  · exact lip_proj 4
  · exact lip_add (lip_proj 1) (lip_proj 2)

lemma cancel_free : FreeReusable V 7 := by
  refine FreeReusable.of_moment_free ⟨fun k hk => ?_, fun k hk => ?_⟩ fun k hk u v h => ?_
  · interval_cases k
    · exact measurable_const
    · exact measurable_pi_apply (0 : Fin 1)
    · exact measurable_const.add (measurable_pi_apply (0 : Fin 2))
    · exact measurable_const
    · exact measurable_pi_apply (3 : Fin 4)
    · exact measurable_pi_apply (4 : Fin 5)
    · exact (measurable_pi_apply (1 : Fin 6)).add (measurable_pi_apply (2 : Fin 6))
  · obtain ⟨A,d,-,ha,-⟩ := cancel_lip k hk
    exact ⟨A,d,ha⟩
  · interval_cases k
    · rfl
    · exact h 0 (by decide)
    · exact congrArg (1 + ·) (h 0 (by decide))
    · rfl
    · exact h 3 (by decide)
    · exact h 4 (by decide)
    · exact congrArg₂ (· + ·) (h 1 (by decide)) (h 2 (by decide))

local notation "cl" => cls cancelUsage.skeleton.mat cancelUsage.skeleton.tr

private lemma first_indep : GateIndep V 3 := by
  intro k hk s hs hc b he a ha
  have ha3 := (hs a ha).trans_lt hk
  by_cases ha0 : a = 0
  · subst a
    have hh : s = {0} := eq_singleton_iff_unique_mem.mpr ⟨ha, fun j hj => by
      have := (hs j hj).trans_lt hk
      have heq := hc j hj 0 ha
      interval_cases j <;> first | rfl | exact absurd heq (by decide)⟩
    obtain ⟨u, hu⟩ := he.exists
    have h0 : xg V k 0 u = 1 := by
      rw [xg, dite_eq_left (Nat.zero_le k)]
      rfl
    simpa [hh, h0] using hu
  have hsub : s ⊆ {1,2} := by
    intro j hj
    have hjk := (hs j hj).trans_lt hk
    have hne : j ≠ 0 := by
      rintro rfl
      have := hc 0 hj a ha
      interval_cases a <;> contradiction
    simp only [mem_insert, mem_singleton]
    omega
  have hka := hs a ha
  let i : Fin k := ⟨0, by omega⟩
  let p := if 1 ∈ s then b 1 else 0
  let q := if 2 ∈ s then b 2 else 0
  have hlin : (fun x : Row k => p * x i + q * (1 + x i)) =ᵐ[volume] fun _ => 0 := by
    rw [actLeb_univ_eq] at he
    filter_upwards [he] with x hx
    have h1 : xg V k 1 x = x i := by
      rw [xg, dite_eq_left (by omega : 1 ≤ k)]
      rfl
    have h2 (h : 2 ∈ s) : xg V k 2 x = 1 + x i := by
      rw [xg, dite_eq_left (hs 2 h)]
      rfl
    have hh : ∑ j ∈ s, b j * xg V k j x =
        ∑ j ∈ ({1,2} : Finset ℕ), if j ∈ s then b j * xg V k j x else 0 := by
      rw [← sum_filter, filter_mem_eq_inter, inter_eq_right.mpr hsub]
    rw [hh, sum_pair (by decide : (1:ℕ) ≠ 2)] at hx
    by_cases h : 2 ∈ s
    · simpa [p,q,h,h2 h,h1,ite_mul] using hx
    · simpa [p,q,h,h1,ite_mul] using hx
  have hh := Measure.eq_of_ae_eq hlin (by fun_prop) continuous_const
  have hq : q = 0 := by simpa using congrFun hh 0
  have hp : p = 0 := by simpa [hq] using congrFun hh (fun _ => 1)
  rcases (by simpa using hsub ha : a = 1 ∨ a = 2) with rfl | rfl
  · simpa [p,ha] using hp
  · simpa [q,ha] using hq

lemma cancel_pivots (n : PosProfile (Fin 2)) :
    (∀ j < 3, 0 < pivot V n j) ∧ pivot V n 3 = 0 := by
  have h3 : FreeReusable V 3 := by
    refine FreeReusable.of_moment_free ⟨fun k hk => cancel_free.gate_meas (by omega : k < 7) 0,
      fun k hk => ?_⟩ (fun k hk => cancel_free.reads k (by omega) 0)
    obtain ⟨A,d,-,ha,-⟩ := cancel_lip k (by omega)
    exact ⟨A,d,ha⟩
  have hs : ∀ a ∈ ({1,2} : Finset ℕ), a < 3 ∧ cl a = cl 3 := by
    simp only [mem_insert, mem_singleton]
    rintro a (rfl | rfl) <;> decide
  refine ⟨pivot_pos_all_of_gateIndep h3 first_indep n,
    le_antisymm ?_ (integral_nonneg fun _ => sq_nonneg _)⟩
  refine (pivot_le_integral_sq (n := n) cancel_free (by decide) {1,2} hs
    (fun j => if j = 1 then -1 else 1)).trans_eq (integral_eq_zero_of_ae (ae_of_all _ fun u => ?_))
  beta_reduce
  rw [sum_pair (by decide : (1:ℕ) ≠ 2)]
  simp only [inpAt_eq_xg, xg, show (1:ℕ) ≤ 3 by decide, show (2:ℕ) ≤ 3 by decide, le_refl, dite_true]
  change ((1:ℝ) - (-1 * u 0 + 1 * (1 + u 0))) ^ 2 = 0
  ring

private lemma cancel_basis (n : PosProfile (Fin 2)) : basisAt V n 4 = {1,2} := by
  have hp := cancel_pivots n
  ext j
  rw [basisAt, mem_keep_iff_positive cancel_free.borel (cancel_free.growth n) (by decide : 4 < 7)]
  by_cases hj : j < 4
  · interval_cases j
    · simp [show cl 0 ≠ oppClass cancelUsage.skeleton.mat cancelUsage.skeleton.tr 4 by decide]
    · exact iff_of_true ⟨by decide, rfl, hp.1 _ (by decide)⟩ (by decide)
    · exact iff_of_true ⟨by decide, rfl, hp.1 _ (by decide)⟩ (by decide)
    · have h0 : cancelUsage.skeleton.pivot (moving V n) 3 = 0 := hp.2
      simp [h0]
  · simp [hj, show j ≠ 1 by omega, show j ≠ 2 by omega]

private lemma cancel_partners : cancelUsage.partners 4 = {1,2,3} := by
  ext j
  rw [cancelUsage.mem_partners]
  by_cases hj : j < 4
  · unfold Usage.Opp
    interval_cases j <;> decide
  · simp [Usage.Opp, hj, show j ≠ 1 by omega, show j ≠ 2 by omega, show j ≠ 3 by omega]

private lemma cancel_edge (n : PosProfile (Fin 2)) : cancelUsage.edgeRatio 4 n = 1 := by
  change √((n.1 1 : ℝ) / n.1 1) = 1
  rw [div_self (Nat.cast_pos.mpr (n.2 _)).ne', sqrt_one]

private lemma cancel_normal (n : PosProfile (Fin 2)) : Normal V n 7 4 (fun t => if t = 3 then 1 else 0) := by
  have hh (ξ) : xAt V n 7 4 ξ = hatAt V n 7 3 ξ := by
    have hr : cancelUsage.partners 3 = ∅ := by
      refine eq_empty_of_forall_notMem fun t ht => ?_
      have ho := cancelUsage.mem_partners.mp ht
      have h := ho.1
      interval_cases t <;> exact absurd ho.2 (by decide)
    obtain ⟨b, hb, -⟩ := row_normal cancel_free (n := n) le_rfl (by decide : 3 < 7)
    have : IsEmpty (oppIdx cancelUsage.skeleton.mat cancelUsage.skeleton.tr 3) :=
      ⟨fun t => by
        have hmem : t.1.val ∈ cancelUsage.partners 3 := cancelUsage.mem_partners.mpr ⟨t.1.isLt,t.2⟩
        simp [hr] at hmem⟩
    rw [show xAt V n 7 4 ξ = gate₀ V 4 (GenX.restrRow (by decide : 4 ≤ 7) (rowAt V n 7 ξ)) from
      inpAt_eq _ _]
    change rowAt V n 7 ξ ⟨3,by decide⟩ = _
    rw [hb]
    simp
  intro t ht
  have ht4 := cancelUsage.mem_partners.mp ht
  have ht7 := ht4.1.trans (by decide : 4 < 7)
  rw [cancel_edge, one_mul]
  have h3 : 3 ∈ cancelUsage.partners 4 := by simp [cancel_partners]
  simp only [ite_mul, one_mul, zero_mul, sum_ite_eq', h3, ite_true, hh]
  have hc := hatCov_eq (n := n) cancel_free le_rfl (i := ⟨t,ht7⟩) (j := (⟨3,by decide⟩ : Fin 7)) ht4.2
  exact hc.symm.trans (integral_mv_mul (hatMat V n 7) ⟨t,ht7⟩ ⟨3,by decide⟩).symm

/-- Only the discarded member is read. In the retained basis the two links have magnitude one. -/
theorem cancel_links (n : PosProfile (Fin 2)) :
    retainedLink V n 7 4 1 = -1 ∧ retainedLink V n 7 4 2 = 1 := by
  let c : ℕ → ℝ := fun t => if t = 1 then -1 else 1
  have hc (i) (_hi : i ∈ basisAt V n 4) :
      ∑ j ∈ basisAt V n 4, gramAt V n 4 i j * c j =
        ∑ r ∈ cancelUsage.partners 4, (if r = 3 then 1 else 0) * gramAt V n 4 i r := by
    have hG : gramAt V n 4 i 3 = gramAt V n 4 i 2 - gramAt V n 4 i 1 := by
      have hL := population_inp_memLp cancel_free.borel (cancel_free.growth n) (by decide : 4 < 7)
      unfold gramAt popGram
      have hi (j : ℕ) : Integrable (fun u => inpAt V n 4 i u * inpAt V n 4 j u) (lawAt V n 4) :=
        (hL i).integrable_mul (hL j)
      rw [← integral_sub (hi 2) (hi 1)]
      refine integral_congr_ae (ae_of_all _ fun u => ?_)
      beta_reduce
      rw [← mul_sub]
      refine congrArg _ ?_
      change inpAt V n 4 3 u = inpAt V n 4 2 u - inpAt V n 4 1 u
      rw [inpAt_eq (by decide : 3 ≤ 4), inpAt_eq (by decide : 2 ≤ 4), inpAt_eq (by decide : 1 ≤ 4)]
      change (1:ℝ) = 1 + u 0 - u 0
      ring
    simp [cancel_basis, cancel_partners, c, hG]
    ring
  have h (t) (ht : t ∈ basisAt V n 4) := (cancel_normal n).reduce cancel_free (by decide : 4 < 7) hc ht
  exact ⟨h (t := 1) (by simp [cancel_basis]), h (t := 2) (by simp [cancel_basis])⟩

private lemma deriv_leaf {k r : ℕ} (d : Derivation V k r) (hk : k < 7) :
    r ∈ cancelUsage.reads k ∧ d.right = [] := by
  induction d with
  | leaf hr => exact ⟨hr, rfl⟩
  | @node k r s t hs ho d₁ d₂ ih₁ ih₂ =>
    have hsk := (cancelUsage.causal k s hs).1
    have hts := ho.1
    have ht := (ih₁ (by omega)).1
    have hr := (ih₂ (by omega)).1
    have hsmall : s ≤ 4 := by
      interval_cases k <;> simp [cancelUsage] at hs <;> omega
    interval_cases s
    · omega
    · interval_cases t
      exact absurd ho.2 (by decide)
    · interval_cases t <;> exact absurd ho.2 (by decide)
    · simp [cancelUsage] at ht
    · obtain rfl : t = 3 := by simpa [cancelUsage] using ht
      simp [cancelUsage] at hr

lemma cancel_region (n : PosProfile (Fin 2)) : n ∈ DyckRegion V 7 1 := by
  intro k hk r T
  have ho := T.root
  have hrk := ho.1
  obtain ⟨hr,hd⟩ := deriv_leaf T.derive hk
  have he : k = 4 ∨ k = 6 := by
    interval_cases k <;> simp [cancelUsage] at hr
    · subst r
      exact absurd ho.2 (by decide)
    · subst r
      exact absurd ho.2 (by decide)
    · exact Or.inl rfl
    · subst r
      exact absurd ho.2 (by decide)
    · exact Or.inr rfl
  have hγ : cancelUsage.edgeRatio k n = 1 := by
    rcases he with rfl | rfl <;> exact cancel_edge n
  simp [T.monomial_eq, hγ, Derivation.weight, hd]

private lemma absent (n : PosProfile (Fin 2)) (t : ℕ) (ht : t ≠ 3) : cancelUsage.refocusSum n 4 t = 0 := by
  refine sum_eq_zero fun T _ => ?_
  have hm := (deriv_leaf T.derive (by decide : 4 < 7)).1
  exact absurd (by simpa [cancelUsage] using hm : t = 3) ht

/-- The divergent ratio multiplies a zero coefficient, even after re-rooting. -/
theorem cancel_fifth (n : PosProfile (Fin 2)) (t : ℕ) : retainedLink V n 7 5 t = 0 := by
  obtain ⟨B, -, hb⟩ := reuse_zero_region cancel_free cancel_lip 1
  have he (r : ℕ) : cancelUsage.refocusSum n 5 r = 0 := by
    refine sum_eq_zero fun T _ => ?_
    have hm := (deriv_leaf T.derive (by decide : 5 < 7)).1
    obtain rfl : r = 4 := by simpa [cancelUsage] using hm
    exact absurd T.root.2 (by decide)
  have hn : n ∈ DyckRegion V 7 ((1 : ℝ) : WithTop ℝ) := by simpa using cancel_region n
  have h := (hb n hn 5 (by decide)).2 t
  simpa [he] using h

/-- A nonstructural zero step with both its retained members read; the next step has two
nonzero retained Yang coefficients. A later edge ratio diverges inside the region. -/
theorem cancel_witness : FreeReusable V 7 ∧ (∀ j < 7, PolyLip (gate₀ V j)) ∧
    cancelUsage.reads 3 = ∅ ∧ cancelUsage.reads 4 = {3} ∧ cancelUsage.reads 6 = {1,2} ∧
    (∀ n : PosProfile (Fin 2), n ∈ DyckRegion V 7 1 ∧ (∀ j < 3, 0 < pivot V n j) ∧
      pivot V n 3 = 0 ∧ basisAt V n 4 = {1,2} ∧ cancelUsage.refocusSum n 4 1 = 0 ∧
      cancelUsage.refocusSum n 4 2 = 0 ∧ (retainedLink V n 7 4 1 = -1 ∧ retainedLink V n 7 4 2 = 1) ∧
      ∀ t, retainedLink V n 7 5 t = 0) ∧
    Tendsto (fun j => cancelUsage.edgeRatio 5 (wideProfile j)) atTop atTop := by
  refine ⟨cancel_free, cancel_lip, rfl, rfl, rfl, fun n =>
    ⟨cancel_region n, (cancel_pivots n).1, (cancel_pivots n).2, cancel_basis n,
      absent n 1 (by decide), absent n 2 (by decide), cancel_links n, cancel_fifth n⟩, ?_⟩
  exact example_y_witness.2.2.2.2

end TensorEngine.DyckTracking.AllRoots
