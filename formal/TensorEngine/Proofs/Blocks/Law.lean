/- The weight laws: the dense weights are the restriction of the embedded weight family (a marginal of an iid
   Gaussian family), the executed dense program is a measurable function of the dense weights. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Blocks.Meas
import TensorEngine.Proofs.Programs.General.X.MRowBase

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Blocks

open Programs Programs.GenX

variable {D : ℕ} (S : Spec D)

lemma kap_injective {m : ℕ} : Function.Injective (kap S (m := m)) := by
  rintro ⟨w, p, q⟩ ⟨w', p', q'⟩ h
  simp only [kap, Prod.mk.injEq] at h
  obtain ⟨hl, hj, hj'⟩ := h
  obtain ⟨hw, ha, hb⟩ := S.lab_inj w w' _ _ _ _ (finProdFinEquiv.symm p).2.isLt (finProdFinEquiv.symm q).2.isLt
    (finProdFinEquiv.symm p').2.isLt (finProdFinEquiv.symm q').2.isLt hl
  subst hw
  have ha' := Fin.castLE_injective (S.hO w) ha
  have hb' := Fin.castLE_injective (S.hI w) hb
  have hp : p = p' := by
    apply finProdFinEquiv.symm.injective
    exact Prod.ext hj ha'
  have hq : q = q' := by
    apply finProdFinEquiv.symm.injective
    exact Prod.ext hj' hb'
  subst hp hq
  rfl

/-- A marginal of an iid Gaussian family along an injective index map is the iid Gaussian family. -/
lemma pi_map_comp_inj {I I' : Type*} [Fintype I] [Fintype I'] [DecidableEq I'] (κ : I → I')
    (hκ : Function.Injective κ) :
    (Measure.pi (fun _ : I' => gaussianReal 0 1)).map (fun (W : I' → ℝ) (i : I) => W (κ i))
      = Measure.pi (fun _ : I => gaussianReal 0 1) := by
  symm
  apply Measure.pi_eq
  intro s hs
  have hmeas : Measurable (fun (W : I' → ℝ) (i : I) => W (κ i)) :=
    measurable_pi_iff.2 fun i => measurable_pi_apply _
  rw [Measure.map_apply hmeas (MeasurableSet.univ_pi hs)]
  classical
  let s' : I' → Set ℝ := fun i' => if h : ∃ i, κ i = i' then s h.choose else Set.univ
  have hs' : ∀ i, s' (κ i) = s i := by
    intro i
    have h : ∃ i0, κ i0 = κ i := ⟨i, rfl⟩
    simp only [s', dif_pos h]
    rw [hκ h.choose_spec]
  have hpre : (fun (W : I' → ℝ) (i : I) => W (κ i)) ⁻¹' Set.univ.pi s = Set.univ.pi s' := by
    ext W
    simp only [Set.mem_preimage, Set.mem_pi, Set.mem_univ, true_implies]
    constructor
    · intro hW i'
      by_cases h : ∃ i, κ i = i'
      · obtain ⟨i, rfl⟩ := h
        rw [hs']
        exact hW i
      · simp only [s', dif_neg h]
        exact Set.mem_univ _
    · intro hW i
      have := hW (κ i)
      rwa [hs'] at this
  rw [hpre, Measure.pi_pi]
  have : ∏ i', gaussianReal 0 1 (s' i') = ∏ i, gaussianReal 0 1 (s i) := by
    rw [← Finset.prod_subset (Finset.subset_univ (Finset.univ.image κ))]
    · rw [Finset.prod_image (fun x _ y _ h => hκ h)]
      exact Finset.prod_congr rfl fun i _ => by rw [hs']
    · intro i' _ hi'
      have h : ¬ ∃ i, κ i = i' := fun ⟨i, hi⟩ => hi' (Finset.mem_image.2 ⟨i, Finset.mem_univ _, hi⟩)
      simp only [s', dif_neg h]
      simp
  exact this

/-- The dense weights are the restriction of the embedded family. -/
lemma restrictW_law (m : ℕ) :
    (matsLaw S.Mp m).map (restrictW S) = denseLaw S m :=
  pi_map_comp_inj (kap S) (kap_injective S)


open Classical in
/-- A right inverse of `restrictW` (extension by 0 outside the dense entries). -/
def extW {m : ℕ} (Wd : DIdx S m → ℝ) : Idx S.Mp m → ℝ := fun i' =>
  if h : ∃ x, kap S x = i' then Wd h.choose else 0

lemma restrictW_extW {m : ℕ} (Wd : DIdx S m → ℝ) : restrictW S (extW S Wd) = Wd := by
  funext x
  have h : ∃ y, kap S y = kap S x := ⟨x, rfl⟩
  simp only [restrictW, extW, dif_pos h]
  rw [kap_injective S h.choose_spec]

lemma measurable_extW {m : ℕ} : Measurable (extW S (m := m)) := by
  classical
  refine measurable_pi_iff.2 fun i' => ?_
  by_cases h : ∃ x, kap S x = i'
  · simp only [extW, dif_pos h]
    exact measurable_pi_apply _
  · simp only [extW, dif_neg h]
    exact measurable_const

lemma measurable_asmArr {m N : ℕ} (k : ℕ) : Measurable (fun G : Fin m → Fin N → ℝ => asmArr (D := D) G k) :=
  measurable_pi_iff.2 fun j => measurable_pi_iff.2 fun t =>
    (measurable_asmRow (D := D) t).comp (measurable_pi_apply j)

/-- The executed dense block program is a measurable function of the dense weights. -/
lemma measurable_bvars (hX : Meas (xM (eσ S) (eφ S) (eψ S))) (m k : ℕ) :
    Measurable (fun Wd : DIdx S m → ℝ => bvars S m Wd k) := by
  have e : (fun Wd : DIdx S m → ℝ => bvars S m Wd k)
      = (fun Ws => asmArr (emb S m Ws k) k) ∘ extW S := by
    funext Wd
    simp only [Function.comp]
    rw [emb_eq_dense, restrictW_extW]
  rw [e]
  exact (measurable_asmArr k).comp
    ((measurable_gvarsTM (eMat S) (eTr S) (eσ S) hX (n := m) (k * (D * D))).comp (measurable_extW S))

end TensorEngine.Blocks
