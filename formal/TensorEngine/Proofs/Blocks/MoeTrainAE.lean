/- The top-k MoE step is differentiable almost surely (round 4, T10).

   Under the dense Gaussian law of `mtSpec` at every width m > 0, almost surely no two step-0 logits of a group tie and
   no executed pre-activation is 0 (`mt_noTie_ae`, `mt_preact_ae`): each is the zero set of a function affine in one
   weight entry with slope ∝ x_p0 (the router or W_up entry of row a, column p0), and x_p0 ≠ 0 a.s. (affine in one
   entry of W_0). So `mxStep_grad` applies a.s.: the executed step is gradient descent on the loss for almost every
   initialisation (`moe_step_grad_ae`), for every activation differentiable away from 0 (ReLU, GELU, ...). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Blocks.MoeTrainGrad

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Blocks

open Programs Programs.GenX.NonSmooth

/-! ### Fubini over one coordinate of a product Gaussian on any finite index set -/

theorem pi_null_of_sections {ι : Type*} [Fintype ι] [DecidableEq ι] (i0 : ι) {S : Set (ι → ℝ)}
    (hS : MeasurableSet S) (h : ∀ ξ : ι → ℝ, volume {x : ℝ | Function.update ξ i0 x ∈ S} = 0) :
    Measure.pi (fun _ : ι => gaussianReal 0 1) S = 0 := by
  have hmp := measurePreserving_piCongrLeft (fun _ : ι => gaussianReal 0 1) (Fintype.equivFin ι).symm
  rw [← hmp.measure_preimage hS.nullMeasurableSet]
  have hΦ : ∀ ξ : Fin (Fintype.card ι) → ℝ, MeasurableEquiv.piCongrLeft (fun _ : ι => ℝ) (Fintype.equivFin ι).symm ξ
      = fun i => ξ (Fintype.equivFin ι i) := by
    intro ξ
    funext i
    rw [MeasurableEquiv.coe_piCongrLeft]
    simp [Equiv.piCongrLeft_apply_eq_cast]
  refine stdPi_null_of_sections (Fintype.equivFin ι i0)
    ((MeasurableEquiv.piCongrLeft (fun _ : ι => ℝ) (Fintype.equivFin ι).symm).measurable hS) fun ξ => ?_
  have hset : {x : ℝ | Function.update ξ (Fintype.equivFin ι i0) x
      ∈ (MeasurableEquiv.piCongrLeft (fun _ : ι => ℝ) (Fintype.equivFin ι).symm) ⁻¹' S}
      = {x : ℝ | Function.update (fun i => ξ (Fintype.equivFin ι i)) i0 x ∈ S} := by
    ext x
    simp only [Set.mem_preimage, Set.mem_setOf_eq, hΦ]
    congr! 1
    funext i
    by_cases hi : i = i0
    · subst hi
      simp
    · simp [hi, (Fintype.equivFin ι).apply_eq_iff_eq]
  rw [hset]
  exact h _

theorem pi_null_of_affine {ι : Type*} [Fintype ι] [DecidableEq ι] (i0 : ι) {S : Set (ι → ℝ)} (hS : MeasurableSet S)
    (h : ∀ ξ : ι → ℝ, ∃ a b : ℝ, a ≠ 0 ∧ ∀ x, Function.update ξ i0 x ∈ S → a * x + b = 0) :
    Measure.pi (fun _ : ι => gaussianReal 0 1) S = 0 := by
  refine pi_null_of_sections i0 hS fun ξ => ?_
  obtain ⟨a, b, ha, hab⟩ := h ξ
  refine measure_mono_null (t := {-b / a}) (fun x hx => ?_) Real.volume_singleton
  have := hab x hx
  simp only [Set.mem_singleton_iff]
  field_simp
  linarith

/-- Updating one entry inside an injectively indexed row. -/
lemma sum_update_inj {ι κ : Type*} [Fintype κ] [DecidableEq ι] (g : κ → ι) (hg : Function.Injective g)
    (ξ : ι → ℝ) (k0 : κ) (v : ℝ) (c : κ → ℝ) :
    ∑ k, Function.update ξ (g k0) v (g k) * c k = ∑ k, ξ (g k) * c k + (v - ξ (g k0)) * c k0 := by
  classical
  have e : ∀ k, Function.update ξ (g k0) v (g k) * c k
      = ξ (g k) * c k + if k = k0 then (v - ξ (g k0)) * c k0 else 0 := by
    intro k
    by_cases hk : k = k0
    · subst hk
      simp only [Function.update_self, if_true]
      ring
    · have : g k ≠ g k0 := fun h => hk (hg h)
      simp [Function.update_of_ne this, hk]
  simp only [e, Finset.sum_add_distrib, Finset.sum_ite_eq', Finset.mem_univ, if_true]

/-! ### The executed network of `mtSpec` -/

section Exec

variable {ds df N : ℕ} (hds : 0 < ds) {m : ℕ}

/-- Entries of W_0, the router R and W_up. -/
def ix0 (p : Fin (m * ds)) (l : Fin (m * 1)) : DIdx (mtSpec ds df N hds) m := ⟨⟨0, by rw [mt_M]; norm_num⟩, (p, l)⟩
def ix1 (a : Fin (m * N)) (i : Fin (m * ds)) : DIdx (mtSpec ds df N hds) m := ⟨⟨1, by rw [mt_M]; norm_num⟩, (a, i)⟩
def ix2 (q : Fin (m * (N * df))) (i : Fin (m * ds)) : DIdx (mtSpec ds df N hds) m := ⟨⟨2, by rw [mt_M]; norm_num⟩, (q, i)⟩

lemma ix0_inj (p : Fin (m * ds)) : Function.Injective (ix0 (df := df) (N := N) hds p) := by
  intro q q' h
  simp only [ix0, Sigma.mk.inj_iff, heq_eq_eq, true_and] at h
  exact (Prod.ext_iff.1 h).2

lemma ix1_inj (a : Fin (m * N)) : Function.Injective (ix1 (df := df) hds a) := by
  intro q q' h
  simp only [ix1, Sigma.mk.inj_iff, heq_eq_eq, true_and] at h
  exact (Prod.ext_iff.1 h).2

lemma ix2_inj (a : Fin (m * (N * df))) : Function.Injective (ix2 hds a) := by
  intro q q' h
  simp only [ix2, Sigma.mk.inj_iff, heq_eq_eq, true_and] at h
  exact (Prod.ext_iff.1 h).2

lemma ix1_ne_row {a a' : Fin (m * N)} (hne : a ≠ a') (i i' : Fin (m * ds)) :
    ix1 (df := df) hds a i ≠ ix1 hds a' i' := by
  intro h
  simp only [ix1, Sigma.mk.inj_iff, heq_eq_eq, true_and] at h
  exact hne (Prod.ext_iff.1 h).1

lemma ix0_ne_ix1 (p l a i) : ix0 (df := df) (N := N) (m := m) hds p l ≠ ix1 hds a i := by
  intro h
  have := congrArg (fun s : DIdx (mtSpec ds df N hds) m => s.1.val) h
  simp [ix0, ix1] at this

lemma ix0_ne_ix2 (p l a i) : ix0 (df := df) (N := N) (m := m) hds p l ≠ ix2 hds a i := by
  intro h
  have := congrArg (fun s : DIdx (mtSpec ds df N hds) m => s.1.val) h
  simp [ix0, ix2] at this

lemma mtX_apply (W : DIdx (mtSpec ds df N hds) m → ℝ) (p : Fin (m * ds)) :
    mtX hds W p = (∑ l : Fin (m * 1), W (ix0 hds p l) * 1) * cs m 1 := by
  exact Ops.linear_apply _ _ _ _

lemma mxR_apply (x : Fin (m * ds) → ℝ) (W : DIdx (mtSpec ds df N hds) m → ℝ) (a : Fin (m * N)) :
    mxR x (mtW0 hds W) a = (∑ i : Fin (m * ds), W (ix1 hds a i) * x i) * cs m ds := by
  exact Ops.linear_apply _ _ _ _

lemma mxU_apply (x : Fin (m * ds) → ℝ) (W : DIdx (mtSpec ds df N hds) m → ℝ) (q : Fin (m * (N * df))) :
    mxU x (mtW0 hds W) q = (∑ i : Fin (m * ds), W (ix2 hds q i) * x i) * cs m ds := by
  exact Ops.linear_apply _ _ _ _

lemma mtX_update1 (W : DIdx (mtSpec ds df N hds) m → ℝ) (a i) (v : ℝ) :
    mtX hds (Function.update W (ix1 hds a i) v) = mtX hds W := by
  funext p'
  rw [mtX_apply, mtX_apply]
  congr 1

lemma mtX_update2 (W : DIdx (mtSpec ds df N hds) m → ℝ) (a i) (v : ℝ) :
    mtX hds (Function.update W (ix2 hds a i) v) = mtX hds W := by
  funext p'
  rw [mtX_apply, mtX_apply]
  congr 1

lemma measurable_mtX (p : Fin (m * ds)) : Measurable fun W : DIdx (mtSpec ds df N hds) m → ℝ => mtX hds W p := by
  simp only [mtX_apply]
  fun_prop

lemma measurable_mxR (a : Fin (m * N)) :
    Measurable fun W : DIdx (mtSpec ds df N hds) m → ℝ => mxR (mtX hds W) (mtW0 hds W) a := by
  simp only [mxR_apply, mtX_apply]
  fun_prop

lemma measurable_mxU (q : Fin (m * (N * df))) :
    Measurable fun W : DIdx (mtSpec ds df N hds) m → ℝ => mxU (mtX hds W) (mtW0 hds W) q := by
  simp only [mxU_apply, mtX_apply]
  fun_prop

lemma cs_ne {a b : ℕ} (h : 0 < a * b) : cs a b ≠ 0 := by
  have : (0 : ℝ) < ((a * b : ℕ) : ℝ) := by exact_mod_cast h
  simp only [cs]
  exact one_div_ne_zero (Real.sqrt_pos.2 this).ne'

/-- The stream coordinate x_p is a.s. nonzero. -/
lemma mtX_ne_ae (hm : 0 < m) (p : Fin (m * ds)) :
    denseLaw (mtSpec ds df N hds) m {W | mtX hds W p = 0} = 0 := by
  have l0 : 0 < m * 1 := by omega
  refine pi_null_of_affine (ix0 hds p ⟨0, l0⟩)
    (measurable_mtX hds p (measurableSet_singleton 0)) fun ξ => ?_
  refine ⟨cs m 1, (∑ l : Fin (m * 1), ξ (ix0 hds p l) * 1) * cs m 1
    - ξ (ix0 hds p ⟨0, l0⟩) * cs m 1, cs_ne l0, fun v hv => ?_⟩
  simp only [Set.mem_setOf_eq, mtX_apply] at hv
  rw [sum_update_inj _ (ix0_inj hds p)] at hv
  linear_combination hv

/-- **No ties among the step-0 logits of a group, almost surely** (every width m > 0). -/
theorem mt_tie_null (hm : 0 < m) (j : Fin m) {e e' : Fin N} (hee : e ≠ e') :
    denseLaw (mtSpec ds df N hds) m
      {W | mxRB (mtX hds W) (mtW0 hds W) j e = mxRB (mtX hds W) (mtW0 hds W) j e'} = 0 := by
  have p0l : 0 < m * ds := Nat.mul_pos hm hds
  set p0 : Fin (m * ds) := ⟨0, p0l⟩
  refine measure_mono_null (t := {W | mtX hds W p0 = 0} ∪
    {W | mtX hds W p0 ≠ 0 ∧ mxRB (mtX hds W) (mtW0 hds W) j e = mxRB (mtX hds W) (mtW0 hds W) j e'})
    (fun W hW => by
      by_cases h0 : mtX hds W p0 = 0
      · exact Or.inl h0
      · exact Or.inr ⟨h0, hW⟩) (measure_union_null (mtX_ne_ae hds hm p0) ?_)
  have hae : finProdFinEquiv (j, e) ≠ finProdFinEquiv (j, e') := by
    intro h
    exact hee (by simpa using h)
  refine pi_null_of_affine (ix1 hds (finProdFinEquiv (j, e)) p0)
    (((measurable_mtX hds p0) (measurableSet_singleton 0)).compl.inter
      (measurableSet_eq_fun (measurable_mxR hds _) (measurable_mxR hds _))) fun ξ => ?_
  by_cases hx : mtX hds ξ p0 = 0
  · refine ⟨1, 0, one_ne_zero, fun v hv => ?_⟩
    exfalso
    have := hv.1
    rw [mtX_update1] at this
    exact this hx
  refine ⟨mtX hds ξ p0 * cs m ds, mxRB (mtX hds ξ) (mtW0 hds ξ) j e - mxRB (mtX hds ξ) (mtW0 hds ξ) j e'
    - ξ (ix1 hds (finProdFinEquiv (j, e)) p0) * mtX hds ξ p0 * cs m ds,
    mul_ne_zero hx (cs_ne p0l), fun v hv => ?_⟩
  have hv2 := hv.2
  simp only [mxRB] at hv2 ⊢
  rw [mtX_update1, mxR_apply, mxR_apply] at hv2
  rw [mxR_apply, mxR_apply]
  rw [sum_update_inj _ (ix1_inj hds _)] at hv2
  have hrow : ∀ i, Function.update ξ (ix1 hds (finProdFinEquiv (j, e)) p0) v
      (ix1 hds (finProdFinEquiv (j, e')) i) = ξ (ix1 hds (finProdFinEquiv (j, e')) i) :=
    fun i => Function.update_of_ne (ix1_ne_row hds (Ne.symm hae) _ _) _ _
  simp only [hrow] at hv2
  linear_combination hv2

/-- **No executed pre-activation is 0, almost surely.** -/
theorem mt_preact_null (hm : 0 < m) (q : Fin (m * (N * df))) :
    denseLaw (mtSpec ds df N hds) m {W | mxU (mtX hds W) (mtW0 hds W) q = 0} = 0 := by
  have p0l : 0 < m * ds := Nat.mul_pos hm hds
  set p0 : Fin (m * ds) := ⟨0, p0l⟩
  refine measure_mono_null (t := {W | mtX hds W p0 = 0} ∪
    {W | mtX hds W p0 ≠ 0 ∧ mxU (mtX hds W) (mtW0 hds W) q = 0})
    (fun W hW => by
      by_cases h0 : mtX hds W p0 = 0
      · exact Or.inl h0
      · exact Or.inr ⟨h0, hW⟩) (measure_union_null (mtX_ne_ae hds hm p0) ?_)
  refine pi_null_of_affine (ix2 hds q p0)
    (((measurable_mtX hds p0) (measurableSet_singleton 0)).compl.inter
      ((measurable_mxU hds q) (measurableSet_singleton 0))) fun ξ => ?_
  by_cases hx : mtX hds ξ p0 = 0
  · refine ⟨1, 0, one_ne_zero, fun v hv => ?_⟩
    exfalso
    have := hv.1
    rw [mtX_update2] at this
    exact this hx
  refine ⟨mtX hds ξ p0 * cs m ds, mxU (mtX hds ξ) (mtW0 hds ξ) q
    - ξ (ix2 hds q p0) * mtX hds ξ p0 * cs m ds, mul_ne_zero hx (cs_ne p0l), fun v hv => ?_⟩
  have hv2 : mxU (mtX hds (Function.update ξ (ix2 hds q p0) v))
      (mtW0 hds (Function.update ξ (ix2 hds q p0) v)) q = 0 := hv.2
  rw [mtX_update2, mxU_apply, sum_update_inj _ (ix2_inj hds _)] at hv2
  rw [mxU_apply]
  linear_combination hv2

variable (kk : ℕ) (ys : ℝ) {act act' : ℝ → ℝ}

/-- **The executed top-k MoE step is gradient descent on the loss for almost every initialisation** (every width
    m > 0): a.s. the step-0 selection is locally constant and every pre-activation is nonzero, so for an activation
    with derivative act' away from 0 (ReLU, GELU, SiLU, tanh, ...) `mxStep_grad` applies along every direction. -/
theorem moe_step_grad_ae (hm : 0 < m) (hact : ∀ u, u ≠ 0 → HasDerivAt act (act' u) u) :
    ∀ᵐ W ∂(denseLaw (mtSpec ds df N hds) m), ∀ D : MW m ds df N,
      HasDerivAt (fun t => lossM kk ys act (mtX hds W) ((mtW0 hds W).line D t))
        ((mxGrad kk ys act act' (mtX hds W) (mtW0 hds W)).dot D) 0 := by
  have hT : ∀ᵐ W ∂(denseLaw (mtSpec ds df N hds) m), ∀ j e e', e ≠ e' →
      mxRB (mtX hds W) (mtW0 hds W) j e ≠ mxRB (mtX hds W) (mtW0 hds W) j e' := by
    simp only [ae_all_iff]
    intro j e e' hee
    rw [ae_iff]
    exact measure_mono_null (fun W hW => not_not.1 hW) (mt_tie_null hds hm j hee)
  have hU : ∀ᵐ W ∂(denseLaw (mtSpec ds df N hds) m), ∀ q, mxU (mtX hds W) (mtW0 hds W) q ≠ 0 := by
    simp only [ae_all_iff]
    intro q
    rw [ae_iff]
    exact measure_mono_null (fun W hW => not_not.1 hW) (mt_preact_null hds hm q)
  filter_upwards [hT, hU] with W hW hW' D
  exact mxStep_grad kk ys act act' (mtX hds W) D hW fun q => hact _ (hW' q)

end Exec

end TensorEngine.Blocks
