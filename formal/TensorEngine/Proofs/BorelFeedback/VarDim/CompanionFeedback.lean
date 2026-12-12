import TensorEngine.Proofs.BorelFeedback.G4
import TensorEngine.Proofs.BorelFeedback.VarDim.Companion
import TensorEngine.Proofs.BorelFeedback.VarDim.RectangularFeedback

open Set Finset Filter MeasureTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

set_option maxHeartbeats 800000

open Programs Programs.Measurable VardimReal VardimReal.Forward

private lemma zero_sigma : (0 : Fin 1 → ℝ) ∈ sigmaBox rectWitness 3 2 := by
  let n (j : ℕ) : PosProfile (Fin 2) := ⟨![j+1,1],fun i => by fin_cases i <;> simp⟩
  have hn (j : ℕ) : n j ∈ directedBox (conventionIEdges rectWitness 3) 2 := by
    intro e he
    have he' : e = (1,0) := by
      rcases he with ⟨m,_,rfl⟩ | ⟨i,hi,k,hk,hik,_,ht,_⟩
      · rfl
      · have : i = 2 := of_decide_eq_true ht
        omega
    rw [he']
    change ((1 : ℕ) : ℝ) ≤ 2*((j+1 : ℕ) : ℝ)
    push_cast
    linarith [Nat.cast_nonneg (α := ℝ) j]
  have hlim : Tendsto (fun j => transposeScales rectWitness 3 (n j)) atTop (𝓝 0) := by
    apply tendsto_pi_nhds.2
    intro m
    have ht : m ∈ transposed rectWitness 3 :=
      Finset.mem_filter.2 ⟨Finset.mem_univ _,2,by decide,Subsingleton.elim _ _,rfl⟩
    simp only [transposeScales,ht,ite_true]
    change Tendsto (fun j : ℕ => √(((1 : ℕ) : ℝ) / ((j+1 : ℕ) : ℝ))) atTop (𝓝 0)
    simpa only [Real.sqrt_zero,Function.comp_apply] using
      ((tendsto_const_div_atTop_nhds_zero_nat ((1 : ℕ) : ℝ)).comp (tendsto_add_atTop_nat 1)).sqrt
  exact mem_closure_of_tendsto hlim (Eventually.of_forall fun j => ⟨n j,hn j,rfl⟩)

set_option maxHeartbeats 1400000 in
private lemma companion_admission {σ : Fin 1 → ℝ} (hs : σ ∈ sigmaBox rectWitness 3 2) :
    CompanionHyp rectWitness 0 rectTest σ ∧
    CompanionHyp rectWitness 0 (energyRead (2 : Fin 3)) σ ∧
    1 ≤ (companionCenter rectWitness 0 (energyRead (2 : Fin 3)) σ).2 := by
  let Q := (augmentedCompanion rectWitness σ).seeded (companionSeed σ)
  let p := companionScales rectWitness σ σ
  have h2 : 0 < p.σ 2 := (companion_weight_limits rectWitness hs).positive 2 (by decide)
  have hc : ClassScales Q p := by
    refine ⟨fun w => if w.val = 1 then p.σ 2 else 1,fun w => ?_,?_⟩
    · change (if w.val = 1 then p.σ 2 else 1) ≠ 0
      split
      · exact h2.ne'
      · exact one_ne_zero
    · funext k
      change p.σ k = if (cls rectWitness.mat rectWitness.tr k).val = 1 then p.σ 2 else 1
      by_cases hk : k = 2
      · subst k
        exact (ite_eq_left (by rfl)).symm
      · simp [p,companionScales,sourceScales,cls,rectWitness,BorelFeedback.c1,hk]
  have hB : Q.jointBorel 3 := by
    refine ⟨⟨?_,?_⟩,?_⟩
    · intro k hk
      interval_cases k
      · exact measurable_const
      · exact measurable_const
      · change Measurable (fun x : Row 2 × Row 2 => (1+x.2 1)*x.1 0)
        fun_prop
    · intro j
      fin_cases j
      · trivial
      · change Measurable (fun x : Row 1 × Row 2 => x.1 0)
        fun_prop
    · intro j
      fin_cases j
      · exact measurable_const
      · trivial
  have ht : (Q.pop p 2).θ 1 = 0 := by
    rw [windowPopulation_earlier_slot p _ (show Q.time 1 ≤ 1 from le_rfl)]
    refine (windowPopulation_instruction (P := Q) p 1 (k := 1) rfl).trans ?_
    change (∫ u : Row 1, u 0 ∂(Q.pop p 1).law) = 0
    rw [first_unit_integral Q p (fun _ => rfl) rfl (measurable_pi_apply 0)]
    exact ProbabilityTheory.integral_id_gaussianReal
  have hf (u : Row 2) : Q.freeze p 2 u = u 0 := by
    change (1+(Q.pop p 2).θ 1)*u 0 = _
    rw [ht,add_zero,one_mul]
  have hg (j : ℕ) (hj : j < 3) : PolyBounded (Q.freeze p j) := by
    interval_cases j
    · exact PolyBounded.const 1
    · exact PolyBounded.const 1
    · rw [show Q.freeze p 2 = fun u => u 0 from funext hf]
      exact polyBounded_eg 0
  have : IsProbabilityMeasure (Q.pop p 1).law := population_probability hB (by decide : 1 ≤ 3)
  have : IsProbabilityMeasure (Q.pop p 2).law := population_probability hB (by decide : 2 ≤ 3)
  have : IsProbabilityMeasure (Q.pop p 3).law := population_probability hB le_rfl
  obtain ⟨hp0,_,hk,hcoef⟩ := repeat_unit Q p rfl rfl rfl (fun _ => rfl) (fun _ => rfl)
  have hp2 : 0 < Q.pivot p 2 := by
    apply positive_third Q p hB (by decide : 2 ≤ 3) (fun _ => rfl) rfl h2 _ one_pos
    · exact ae_of_all _ fun u => (hf u).trans (one_mul _).symm
    · apply Finset.eq_empty_of_forall_notMem
      intro j hj
      obtain ⟨hlt,hcls,_⟩ := mem_retained_iff.1 hj
      have hh := ((cls_eq_iff Q.mat Q.tr).1 hcls).2
      interval_cases j <;> exact Bool.false_ne_true hh
  have hconst : ConstantHyp Q p 3 := by
    refine ⟨hc.prefix _,⟨?_,?_⟩,⟨?_,?_⟩,?_⟩
    · intro j
      fin_cases j
      · exact Nat.zero_le _
      · exact (by decide : 1 ≤ 3)
    · intro j
      fin_cases j
      · exact ⟨measurable_const,continuousAt_const⟩
      · trivial
    · intro j hj
      interval_cases j
      · exact h1_const _ _ 1
      · exact h1_const _ _ 1
      · let μ := (Q.pop p 2).law
        let θ := (Q.pop p 2).θ
        have hpar : H1 μ θ (fun x => 1+x.2 1) := by
          simpa only [one_mul] using h1_linear (h1_const μ θ 1) (h1_parameter_coord μ θ 1) 1 1
        exact h1_product (polynomial_population hB hg (by decide : 2 ≤ 3)) hpar
          (hcont_coord μ θ 0 (le_refl 1)).h1
    · intro j
      fin_cases j
      · trivial
      · exact (hcont_coord (Q.pop p 1).law (Q.pop p 1).θ 0 (le_refl 1)).h1
    · intro j hj hz
      have he : j = 1 := by
        interval_cases j
        · exact (hp0.ne' hz).elim
        · rfl
        · exact (hp2.ne' hz).elim
      subst j
      refine ⟨1,one_pos,∅,MeasurableSet.empty,measure_empty,?_⟩
      intro u _ t _
      rw [hk,Finset.sum_singleton,hcoef,one_mul]
      rfl
  let μ := (Q.pop p 3).law
  let θ := (Q.pop p 3).θ
  have he : Q.classTest 0 (companionTest rectWitness rectTest σ) =
      fun x : Row 3 × Row 2 => if σ 0 = 0 then x.2 0 * x.1 2 else x.1 2 := by
    funext x
    change (if true = true ∧ σ 0 = 0 then x.2 0 * x.1 2 else x.1 2) = _
    simp
  let f := Q.classTest 0 (companionTest rectWitness rectTest σ)
  have hlin : H1 μ θ f := by
    unfold f
    rw [he]
    have hx := (hcont_coord μ θ 2 (le_refl 1)).h1
    by_cases h : σ 0 = 0
    · simp only [h,ite_true]
      exact h1_product (polynomial_population hB hg le_rfl) (h1_parameter_coord μ θ 0) hx
    · simp only [h,ite_false]
      exact hx
  let E := energyRead (L := 1) (2 : Fin 3)
  have hpoly := polynomial_population hB hg le_rfl
  have hE : H1 μ θ (Q.classTest 0 (companionTest rectWitness E σ)) := by
    change H1 μ θ (fun x => 1 + f x ^ 2)
    simpa only [one_mul,sq] using h1_linear (h1_const μ θ 1) (h1_product hpoly hlin hlin) 1 1
  refine ⟨Or.inl (constant_to_exact hconst hlin),Or.inl (constant_to_exact hconst hE),?_⟩
  rw [← companion_frozen rectWitness 0 E σ]
  let g := Q.classTest 0 (companionTest rectWitness E σ)
  change 1 ≤ ∫ u, g (u,θ) ∂μ
  have hi : Integrable (fun u => g (u,θ)) μ := by
    obtain ⟨hm,r,hr,A,d,hd⟩ := hE.1
    exact hpoly.integrable (hm.comp (measurable_id.prodMk measurable_const)).aestronglyMeasurable
      ⟨A,d,fun u => hd u θ (by simpa using hr.le)⟩
  have : IsProbabilityMeasure μ := population_probability hB le_rfl
  simpa using integral_mono (integrable_const (1 : ℝ)) hi
    (fun u => show 1 ≤ 1 + f (u,θ)^2 from le_add_of_nonneg_right (sq_nonneg _))

/-- The directed companion of a forward/transpose pair has an actual vanishing-variance boundary. -/
lemma instance_companion :
    (∀ σ ∈ sigmaBox rectWitness 3 2, CompanionHyp rectWitness 0 rectTest σ ∧
      CompanionHyp rectWitness 0 (energyRead (2 : Fin 3)) σ ∧
      1 ≤ (companionCenter rectWitness 0 (energyRead (2 : Fin 3)) σ).2) ∧
    ((0 : Fin 1 → ℝ) ∈ sigmaBox rectWitness 3 2) :=
  ⟨fun _ => companion_admission,zero_sigma⟩

end TensorEngine.BorelFeedback.VarDim
