import TensorEngine.Proofs.VardimRate.BorelTails.RayCalibration

open Filter MeasureTheory
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.VardimReal.BorelTails

open Programs Programs.Measurable Forward VardimRate

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C]

variable {P : Observable C} {β B L : ℝ} {d : ℕ → ℝ} {k : ℕ}

def ProfileEstimate (P : Observable C) (hp : MeasProgram P.spec P.D) (β : ℝ)
    (d : ℕ → ℝ) (B L : ℝ) (k : ℕ) (K a : ℝ) (z : PosProfile C) : Prop :=
  ∀ t : ℝ, 0 < t → t ≤ 1 → ∀ (o : C) f, Measurable f → (ownDesign P hp z).Adm o f →
    RowBound d B L f → Limits.weightLaw (outerWidth z.1) k (devEvent (ownDesign P hp z) k z o f t) ≤
      ENNReal.ofReal (K*Real.exp (-(a*twoScale β (minDim z.1) t)))

/-- The ratio cover is independent of the test and tolerance, since calibration used the whole ray. -/
lemma joint_cover (hp : MeasProgram P.spec P.D)
    (hφ : ∀ j, PolyBounded (rowGate P.spec P.D j)) (hβ : (TailScale.power β).Valid)
    (hd : ∀ j, 1 ≤ d j) (hL : 0 < L)
    (hl : ∀ (r : C → ℝ) (hr : ∀ c, 0 < r c),
      ∃ Z, JointTests (localDesign P hp r hr) β d B k Z) (R : ℝ) :
    ∃ K > (0:ℝ), ∃ a > (0:ℝ), ∀ z : PosProfile C, z.1 ∈ box R →
      ProfileEstimate P hp β d B L k K a z := by
  classical
  let F (b : C) : Set (C → ℝ) := {v | v b = 1}
  let S : Set (C → ℝ) := Set.Icc (fun _ => 1) (fun _ => R) ∩ ⋃ b, F b
  have hS : IsCompact S := isCompact_Icc.inter_right
    (isClosed_iUnion_of_finite fun b => isClosed_eq (continuous_apply b) continuous_const)
  have hlocal (r : S) :
      ∃ O : Set (C → ℝ), IsOpen O ∧ r.val ∈ O ∧
      ∃ K > (0 : ℝ), ∃ a > (0 : ℝ), ∀ z : PosProfile C, minimumRatios z.1 ∈ O →
        ProfileEstimate P hp β d B L k K a z := by
    have hr (c) := zero_lt_one.trans_le (r.property.1.1 c)
    obtain ⟨Z,hZ⟩ := hl r hr
    obtain ⟨K,hK,a,ha,hev⟩ := local_joint hp hr hφ hβ hd hZ hL
    obtain ⟨U,hU,hbound⟩ := mem_comap.1 hev
    exact ⟨interior U,isOpen_interior,mem_interior_iff_mem_nhds.2 hU,K,hK,a,ha,
      fun z hz => @hbound z (show minimumRatios z.1 ∈ U from interior_subset hz)⟩
  choose O hO hrO K hK a ha hbound using hlocal
  have hcover : S ⊆ ⋃ r : S, O r := fun r hr => Set.mem_iUnion.2 ⟨⟨r, hr⟩, hrO ⟨r, hr⟩⟩
  obtain ⟨t, ht⟩ := hS.elim_finite_subcover O hO hcover
  let K' : ℝ := 1 + ∑ r ∈ t, K r
  let b : ℝ := 1 + ∑ r ∈ t, (a r)⁻¹
  have hK' : 0 < K' := add_pos_of_pos_of_nonneg one_pos (Finset.sum_nonneg fun r _ => (hK r).le)
  have hb : 0 < b := add_pos_of_pos_of_nonneg one_pos (Finset.sum_nonneg fun r _ => (inv_pos.2 (ha r)).le)
  refine ⟨K',hK',b⁻¹,inv_pos.2 hb,fun z hz => ?_⟩
  have hn : Balanced z.1 R (minDim z.1) := hz
  have hm : minimumRatios z.1 ∈ S := by
    obtain ⟨h1,h2⟩ := minimumRatios_normal z.2
    have hv : (0 : ℝ) < minDim z.1 := zero_lt_one.trans_le hn.one_le
    exact ⟨⟨h1,fun c => (div_le_iff₀ hv).2 (hn.upper c)⟩,Set.mem_iUnion (s := F).2 h2⟩
  obtain ⟨r,hr,hnr⟩ := Set.mem_iUnion₂.1 (ht hm)
  have hKle : K r ≤ K' := (Finset.single_le_sum (fun r _ => (hK r).le) hr).trans
    (le_add_of_nonneg_left zero_le_one)
  have hale : b⁻¹ ≤ a r := by
    have hinv : (a r)⁻¹ ≤ b :=
      (Finset.single_le_sum (fun r _ => (inv_pos.2 (ha r)).le) hr).trans (le_add_of_nonneg_left zero_le_one)
    simpa only [inv_inv] using (inv_le_inv₀ hb (inv_pos.2 (ha r))).2 hinv
  intro δ hδ hu o f hf had hfL
  refine (hbound r z hnr δ hδ hu o f hf had hfL).trans (ENNReal.ofReal_le_ofReal ?_)
  exact mul_le_mul hKle (Real.exp_le_exp.2 (neg_le_neg
    (mul_le_mul_of_nonneg_right hale (twoScale_nonneg (Nat.cast_nonneg _) hδ.le)))) (Real.exp_pos _).le hK'.le

end TensorEngine.VardimReal.BorelTails
