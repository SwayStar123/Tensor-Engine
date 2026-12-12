import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.Geometry
import TensorEngine.Proofs.Programs.OuterNG.General.Reduce

open MeasureTheory Filter
open scoped Matrix ENNReal

noncomputable section

namespace TensorEngine.Programs.OuterNG.Transcript

open TensorEngine.Gaussian.AdaptiveQueries

open OuterAS OuterRate
variable {M V d n K : ℕ}

lemma spanProjection_restrict {k : ℕ} (A : Matrix (Fin n) (Fin k) ℝ)
    (active : Fin k → Prop) [DecidablePred active] (h0 : ∀ j i, ¬active j → A i j = 0) :
    columnProjection (Matrix.of (fun (i : Fin n) (j : Fin (Fintype.card {j // active j})) =>
      A i ((Fintype.equivFin {j // active j}).symm j).val)) = columnProjection A := by
  let e := Fintype.equivFin {j // active j}
  let B := Matrix.of (fun (i : Fin n) j => A i (e.symm j).val)
  let P := columnProjection A
  let Q := columnProjection B
  have hs := columnProjection_spec A
  have ht := columnProjection_spec B
  have hker (v : Fin n → ℝ) : P.mulVec v = 0 ↔ Q.mulVec v = 0 := by
    rw [hs.2.2,ht.2.2]
    constructor
    · intro h j
      exact h (e.symm j).val
    · intro h j
      by_cases hj : active j
      · simpa only [B, Matrix.of_apply,e.symm_apply_apply] using h (e ⟨j,hj⟩)
      · have he : (fun i : Fin n => A i j) = 0 := funext fun i => h0 j i hj
        change dotProduct (fun i : Fin n => A i j) v = 0
        rw [he,zero_dotProduct]
  have hmul : P*Q=P := by
    apply Matrix.mulVec_injective
    funext v
    have h0 : Q.mulVec (v-Q.mulVec v) = 0 := by
      rw [Matrix.mulVec_sub,Matrix.mulVec_mulVec,ht.2.1,sub_self]
    have h1 := (hker _).2 h0
    rw [Matrix.mulVec_sub,Matrix.mulVec_mulVec,sub_eq_zero] at h1
    exact h1.symm
  have hmul' : Q*P=Q := by
    apply Matrix.mulVec_injective
    funext v
    have h0 : P.mulVec (v-P.mulVec v) = 0 := by
      rw [Matrix.mulVec_sub,Matrix.mulVec_mulVec,hs.2.1,sub_self]
    have h1 := (hker _).1 h0
    rw [Matrix.mulVec_sub,Matrix.mulVec_mulVec,sub_eq_zero] at h1
    exact h1.symm
  have hsymm := congrArg Matrix.transpose hmul
  rw [Matrix.transpose_mul,hs.1,ht.1,hmul'] at hsymm
  exact hsymm

def momentGram {m : ℕ} (g : Fin m → (Fin K → ℝ) → ℝ) : Matrix (Fin m) (Fin m) ℝ :=
  fun i j => ∫ ξ, g i ξ * g j ξ ∂stdPi K

lemma momentGram_form {m : ℕ} {g : Fin m → (Fin K → ℝ) → ℝ}
    (hg : ∀ i, MemLp (g i) 2 (stdPi K)) (u : Fin m → ℝ) :
    dotProduct u ((momentGram g).mulVec u) = ∫ ξ, (∑ i, u i * g i ξ)^2 ∂stdPi K := by
  have : ENNReal.HolderTriple 2 2 1 := ⟨by simp [ENNReal.inv_two_add_inv_two]⟩
  have hint (i j : Fin m) : Integrable (fun ξ => (u i * g i ξ)*(u j * g j ξ)) (stdPi K) :=
    ((hg i).const_smul (u i)).integrable_mul ((hg j).const_smul (u j))
  change (∑ i, u i * ∑ j, (∫ ξ, g i ξ * g j ξ ∂stdPi K)*u j) = _
  simp_rw [Finset.mul_sum,← integral_mul_const,← integral_const_mul]
  have he (i j) : (fun ξ => u i * (g i ξ * g j ξ * u j)) = fun ξ => (u i*g i ξ)*(u j*g j ξ) := by
    funext ξ
    ring
  simp_rw [he, ← integral_finsetSum _ (fun j _ => hint _ j)]
  rw [← integral_finsetSum _ (fun i _ => integrable_finsetSum _ (fun j _ => hint i j))]
  apply integral_congr_ae
  filter_upwards with ξ
  simp only [pow_two,Finset.sum_mul_sum]

lemma momentGram_lower {m : ℕ} {g : Fin m → (Fin K → ℝ) → ℝ}
    (hg : ∀ i, MemLp (g i) 2 (stdPi K))
    (hind : ∀ u : Fin m → ℝ, (∫ ξ, (∑ i, u i * g i ξ)^2 ∂stdPi K) = 0 → u = 0) :
    ∃ lam : ℝ, 0 < lam ∧ ∀ u : Fin m → ℝ, lam * dotProduct u u ≤ dotProduct u ((momentGram g).mulVec u) := by
  let E := EuclideanSpace ℝ (Fin m)
  let S := Metric.sphere (0 : E) 1
  let Q := momentGram g
  let f : E → ℝ := fun u => dotProduct (WithLp.ofLp u) (Q.mulVec (WithLp.ofLp u))
  have hc : Continuous f := by
    have hLp : Continuous (fun u : E => WithLp.ofLp u) := PiLp.continuous_ofLp 2 (fun _ : Fin m => ℝ)
    have hu (i : Fin m) : Continuous (fun u : E => WithLp.ofLp u i) :=
      (continuous_apply i).comp hLp
    unfold f dotProduct Matrix.mulVec
    exact continuous_finset_sum _ fun i _ => (hu i).mul
      (continuous_finset_sum _ fun j _ => continuous_const.mul (hu j))
  have hform (v : E) : f v = ∫ ξ, (∑ i, v i * g i ξ)^2 ∂stdPi K :=
    momentGram_form hg (WithLp.ofLp v)
  have hpos (u : E) (hu : u ∈ S) : 0 < f u := by
    have hn : ‖u‖ = 1 := by simpa [S,Metric.mem_sphere,dist_zero_right] using hu
    rw [hform]
    apply lt_of_le_of_ne (integral_nonneg (fun _ => sq_nonneg _))
    intro hz
    have he := hind (WithLp.ofLp u) hz.symm
    have hu0 : u = 0 := by
      apply WithLp.ofLp_injective
      exact he
    simp [hu0] at hn
  by_cases hS : S.Nonempty
  · obtain ⟨q,hq,hmin⟩ := (isCompact_sphere (0 : E) 1).exists_isMinOn hS hc.continuousOn
    refine ⟨f q,hpos q hq,fun u => ?_⟩
    by_cases h0 : u = 0
    · simp [h0]
    let v : E := WithLp.toLp 2 u
    let r := ‖v‖
    have hr : 0 < r := norm_pos_iff.2 (by
      intro hv
      apply h0
      exact congrArg WithLp.ofLp hv)
    have hv : r⁻¹ • v ∈ S := by
      rw [show S = Metric.sphere 0 1 from rfl,Metric.mem_sphere,dist_zero_right,norm_smul,
        Real.norm_of_nonneg (inv_nonneg.2 hr.le)]
      exact inv_mul_cancel₀ hr.ne'
    have hmin' : f q ≤ f (r⁻¹ • v) := hmin hv
    have hfactor : f (r⁻¹ • v) = r⁻¹^2 * dotProduct u (Q.mulVec u) := by
      change dotProduct (r⁻¹ • u) (Q.mulVec (r⁻¹ • u)) = _
      rw [Matrix.mulVec_smul,smul_dotProduct,dotProduct_smul,smul_eq_mul,smul_eq_mul]
      ring
    rw [hfactor] at hmin'
    have hr2 : r^2 = dotProduct u u := by
      rw [show r = ‖v‖ from rfl,EuclideanSpace.norm_sq_eq]
      simp [dotProduct,v,Real.norm_eq_abs,sq_abs,pow_two]
    rw [← hr2]
    apply (le_div_iff₀ (sq_pos_of_pos hr)).1
    calc
      _ ≤ r⁻¹^2 * dotProduct u (Q.mulVec u) := hmin'
      _ = _ := by rw [inv_pow, div_eq_mul_inv, mul_comm]
  · refine ⟨1,zero_lt_one,fun u => ?_⟩
    suffices h0 : u = 0 by simp [h0]
    by_contra hu
    let v : E := WithLp.toLp 2 u
    have hv : 0 < ‖v‖ := norm_pos_iff.2 fun hv => hu (congrArg WithLp.ofLp hv)
    apply hS
    refine ⟨‖v‖⁻¹ • v,?_⟩
    rw [show S = Metric.sphere 0 1 from rfl,Metric.mem_sphere,dist_zero_right,norm_smul,
      Real.norm_of_nonneg (inv_nonneg.2 hv.le),inv_mul_cancel₀ hv.ne']

open scoped Classical in
abbrev activeIndex (P : PrimitiveProgram M V d) (K : ℕ) (w : Fin M) (t : Bool) :=
  {k : Fin K // ∃ s, P.step k = .matMul w t s}

open scoped Classical in
noncomputable def activeEquiv (P : PrimitiveProgram M V d) (K : ℕ) (w : Fin M) (t : Bool) :
    activeIndex P K w t ≃ Fin (Fintype.card (activeIndex P K w t)) :=
  Fintype.equivFin _

lemma memLp_ketIn (P : PrimitiveProgram M V d) (c : Fin d → ℝ) (j : Fin K) :
    MemLp (fun ξ => P.encoded.ketIn c ξ j) 2 (stdPi K) := by
  have hφ : Outer.CoordPL (P.encoded.ketRow c K K) :=
    (Outer.frRows_good (kernPL_at P.encoded c) le_rfl).1
  let f := fun ξ => P.encoded.ketRow c K K ξ (Fin.natAdd K j)
  have hc : Continuous f := (continuous_apply _).comp hφ.continuous
  have hl : MemLp f 2 (stdPi K) := by
    refine (memLp_two_iff_integrable_sq hc.aestronglyMeasurable).2 ((hφ.integrable_pow 2).mono'
      (hc.pow 2).aestronglyMeasurable (ae_of_all _ fun ξ => ?_))
    have h := norm_le_pi_norm (P.encoded.ketRow c K K ξ) (Fin.natAdd K j)
    rw [Real.norm_eq_abs,abs_of_nonneg (sq_nonneg _),←sq_abs]
    exact pow_le_pow_left₀ (abs_nonneg _) (by simpa [f,Real.norm_eq_abs] using h.trans (by linarith)) _
  exact hl.const_smul (P.encoded.scale j)

open scoped Classical in
lemma restrictedGram_lower (P : PrimitiveProgram M V d) (c : Fin d → ℝ)
    (hnd : NonDegenerateKets P K c) (w : Fin M) (t : Bool) :
    let e := activeEquiv P K w t
    let A := momentGram (fun j ξ => P.encoded.ketIn c ξ (e.symm j).val)
    ∃ lam : ℝ, 0 < lam ∧ ∀ u, lam * dotProduct u u ≤ dotProduct u (A.mulVec u) := by
  let e := activeEquiv P K w t
  refine momentGram_lower (fun j => memLp_ketIn P c (e.symm j).val) ?_
  intro u hu
  let v : Fin K → ℝ := fun k => if hk : ∃ s, P.step k = .matMul w t s then
    u (e ⟨k,hk⟩) else 0
  have hv : ∀ k : Fin K, v k ≠ 0 → ∃ s, P.step k = .matMul w t s := by
    intro k hk
    by_contra hf
    exact hk (dif_neg hf)
  have heq (ξ : Fin K → ℝ) :
      (∑ k : Fin K, v k * P.encoded.ketIn c ξ k) =
        ∑ j, u j * P.encoded.ketIn c ξ (e.symm j).val := by
    calc
      _ = ∑ k ∈ (Finset.univ : Finset (Fin K)).filter (fun k : Fin K => ∃ s, P.step k = .matMul w t s),
          v k * P.encoded.ketIn c ξ k := by
        symm
        apply Finset.sum_subset (Finset.filter_subset _ _)
        intro k _ hk
        have hk' : ¬∃ s, P.step k = .matMul w t s := fun hs => hk (Finset.mem_filter.2 ⟨Finset.mem_univ _,hs⟩)
        simp [v,hk']
      _ = ∑ k : activeIndex P K w t, v k.val * P.encoded.ketIn c ξ k.val := by
        simpa only [Finset.subtype_univ] using
          (Finset.sum_subtype_eq_sum_filter (s := Finset.univ)
            (p := fun k : Fin K => ∃ s, P.step k = .matMul w t s)
            (fun k => v k * P.encoded.ketIn c ξ k)).symm
      _ = ∑ k : activeIndex P K w t, u (e k) * P.encoded.ketIn c ξ k.val := by
        refine Finset.sum_congr rfl fun k _ => ?_
        dsimp [v]
        rw [dif_pos k.property]
      _ = _ := by rw [← e.sum_comp]; simp
  have hv0 : v = 0 := hnd w t v hv (by simpa only [heq] using hu)
  funext j
  have hh := congrFun hv0 (e.symm j).val
  change u j = 0
  simpa only [v,dite_eq_left (e.symm j).property,e.apply_symm_apply,Pi.zero_apply] using hh

lemma quad_error {m : ℕ} (A B : Matrix (Fin m) (Fin m) ℝ) {c : ℝ}
    (hc : 0 ≤ c) (h : ∀ i j, |A i j-B i j| ≤ c) (u : Fin m → ℝ) :
    |dotProduct u (A.mulVec u) - dotProduct u (B.mulVec u)| ≤ c * m * dotProduct u u := by
  have hs (D : Matrix (Fin m) (Fin m) ℝ) :
      dotProduct u (D.mulVec u) = ∑ i, ∑ j, u i * (D i j * u j) := by
    simp [dotProduct, Matrix.mulVec, Finset.mul_sum]
  rw [hs,hs,←Finset.sum_sub_distrib]
  simp_rw [←Finset.sum_sub_distrib, ←mul_sub, ←sub_mul]
  calc
    _ ≤ ∑ i, ∑ j, |u i| * c * |u j| := by
      refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun i _ => ?_)
      refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun j _ => ?_)
      rw [abs_mul,abs_mul]
      nlinarith [mul_le_mul_of_nonneg_left (h i j) (mul_nonneg (abs_nonneg (u i)) (abs_nonneg (u j)))]
    _ = c * ((∑ i, |u i|)^2) := by
      rw [pow_two,Finset.sum_mul]
      simp_rw [Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro i _
      apply Finset.sum_congr rfl
      intro j _
      ring
    _ ≤ _ := by
      rw [mul_assoc c]
      refine mul_le_mul_of_nonneg_left ?_ hc
      have hCS := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun _ : Fin m => (1:ℝ)) (fun i => |u i|)
      simp only [one_mul,one_pow,Finset.sum_const,Finset.card_univ,Fintype.card_fin,nsmul_eq_mul,
        mul_one,sq_abs] at hCS
      simpa only [dotProduct,pow_two] using hCS

end TensorEngine.Programs.OuterNG.Transcript
