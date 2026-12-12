import TensorEngine.Proofs.BorelFeedback.C1Feedback
import TensorEngine.Proofs.BorelFeedback.VarDim.RectangularFeedback

open Set Finset Filter MeasureTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

set_option maxHeartbeats 800000

open Programs Programs.Measurable VardimReal VardimReal.Forward VardimRate

/-- Reuse C1b's scalar block, with a dead reuse followed by a fresh rectangular read. -/
def deadFamily (g : ℝ → ℝ) : Program (Fin 2) 2 1 where
  toProgram := {BorelFeedback.c1b with
    mat := fun k => if k < 2 then 0 else 1
    φ := fun k x => if h : 1 ≤ k then
      if k = 1 then 1 + g (x.2 ⟨0,h⟩) * eg x.1 0 else eg x.1 0 + eg x.1 1
      else BorelFeedback.c1b.φ k x}
  source _ := 0
  target m := if m = 0 then 0 else 1
  momentClass _ := 0

abbrev rectDeadWitness := deadFamily id

private lemma hcont_sum (μ : Measure (Row 2)) (hμ : PolyMoments μ) (θ : Row 1) :
    HCont 1 μ θ (fun x => x.1 0 + x.1 1) := by
  have hb (u : Row 2) (i : Fin 2) : |u i| ≤ ‖u‖ := by
    simpa only [Real.norm_eq_abs] using norm_le_pi_norm u i
  apply hcont_weighted hμ (by fun_prop) (by norm_num : (0 : ℝ) ≤ 2)
  · intro u _ _
    rw [pow_one]
    exact (abs_add_le _ _).trans (by linarith [hb u 0,hb u 1])
  · intro r hr _ u v _ hv _
    rw [show v 0 + v 1 - (u 0 + u 1) = (v-u) 0 + (v-u) 1 by
      simp only [Pi.sub_apply]
      ring,pow_one]
    exact (abs_add_le _ _).trans (by nlinarith [hb (v-u) 0,hb (v-u) 1,norm_nonneg u])

/-- Feedback vanishing at zero repeats the first column in population only. -/
lemma dead_admission {g : ℝ → ℝ} (hm : Measurable g) (h0 : g 0 = 0)
    (hl : ∀ x y, |g x - g y| ≤ |x-y|) {r : Fin 2 → ℝ} (hr : r ∈ ratioBox 2) :
    let P := deadFamily g
    let p := P.balanced r
    0 < P.pivot p 0 ∧ P.pivot p 1 = 0 ∧ 0 < P.pivot p 2 ∧
      P.keep p 1 (cls P.mat P.tr 1) = {0} ∧
      ∀ dead : Set ℕ, 1 ∈ dead →
        P.integrands (fun _ => P.osc p dead (fun j _ => P.coef p j)) 3 ∧
        P.osc p dead (fun j _ => P.coef p j) (P.classTest 1 rectTest) ∧
        P.osc p dead (fun j _ => P.coef p j) (P.classTest 0 (fun x : Row 3 × Row 1 => x.1 0)) := by
  intro P p
  have hs : √(r 0 / r 0) = 1 := by
    rw [div_self (zero_lt_one.trans_le (hr.1 0).1).ne',Real.sqrt_one]
  have hB : P.jointBorel 3 := by
    refine ⟨⟨?_,?_⟩,fun _ => trivial⟩
    · intro k hk
      interval_cases k
      · exact measurable_const
      · change Measurable (fun x : Row 1 × Row 1 => 1 + g (x.2 0) * x.1 0)
        fun_prop
      · change Measurable (fun x : Row 2 × Row 1 => x.1 0 + x.1 1)
        fun_prop
    · intro j
      change Measurable (fun x : Row 1 × Row 1 => x.1 0)
      fun_prop
  have ht : (P.pop p 1).θ 0 = 0 := by
    refine (windowPopulation_instruction (P := P) p 0 (k := 1) rfl).trans ?_
    change (∫ u : Row 1, u 0 ∂(P.pop p 1).law) = 0
    rw [first_unit_integral P p (fun _ => rfl) hs (measurable_pi_apply 0)]
    exact ProbabilityTheory.integral_id_gaussianReal
  have hf (u : Row 1) : P.freeze p 1 u = 1 := by
    change 1 + g ((P.pop p 1).θ 0) * u 0 = 1
    rw [ht,h0,zero_mul,add_zero]
  have hg (j : ℕ) (hj : j < 3) : PolyBounded (P.freeze p j) := by
    interval_cases j
    · exact PolyBounded.const 1
    · rw [show P.freeze p 1 = fun _ => 1 from funext hf]
      exact PolyBounded.const 1
    · exact (polyBounded_eg 0).add (polyBounded_eg 1)
  have : IsProbabilityMeasure (P.pop p 1).law := population_probability hB (by decide : 1 ≤ 3)
  have : IsProbabilityMeasure (P.pop p 3).law := population_probability hB le_rfl
  obtain ⟨hp0,hp1,hk,hc⟩ := repeat_unit P p rfl hs hs (fun _ => rfl) hf
  have hp2 : 0 < P.pivot p 2 := by
    have hempty : P.keep p 2 (cls P.mat P.tr 2) = ∅ := by
      apply Finset.eq_empty_of_forall_notMem
      intro i hi
      obtain ⟨hi,hcls,_⟩ := mem_retained_iff.1 hi
      have hh := ((cls_eq_iff P.mat P.tr).1 hcls).1
      interval_cases i <;> exact (by decide : (0 : Fin 2) ≠ 1) hh
    apply positive_third P p hB (by decide : 2 ≤ 3) (fun _ => rfl) hs
      (show 0 < p.σ 2 by
        rw [show p.σ 2 = 1 from hs]
        exact one_pos) hempty two_pos
    have hn : (1 : Fin 2) ∉ P.pos p 2 := by simp [Program.pos,positiveSlots,hp1]
    have hd : (1 : Fin 2) ∉ P.deadAt p ∅ 2 := by simp [Program.deadAt,zeroSlots]
    have hm : (0 : Fin 2) ∈ P.pos p 2 := Finset.mem_filter.2 ⟨Finset.mem_univ _,hp0⟩
    filter_upwards [scaled_population_frozen_ae hB hg (by decide : 2 ≤ 3)] with u hu
    change P.frozenEmbed p 2 (pick (P.pos p 2) u) = u at hu
    have he := congrFun hu (1 : Fin 2)
    simp only [Program.frozenEmbed,Program.embed,rebuildRow,hn,hd,ite_false,
      show (1 : Fin 2).val = 1 by rfl,hk,Finset.sum_singleton,hc,one_mul] at he
    have he' : u 0 = u 1 := (picked_pick_of_mem _ u _ hm).symm.trans he
    change u 0 + u 1 = 2*u 0
    rw [two_mul,he']
  refine ⟨hp0,hp1,hp2,hk,fun dead hd => ?_⟩
  have hz (j : ℕ) (hj : j < 3) (he : P.pivot p j = 0) : j ∈ dead := by
    interval_cases j
    · exact (hp0.ne' he).elim
    · exact hd
    · exact (hp2.ne' he).elim
  have hi (k : ℕ) (hk : k < 3) :
      HCont 1 (P.pop p k).law (P.pop p k).θ (fun x => P.gate k x.1 x.2) := by
    interval_cases k
    · exact hcont_const _ _ 1 _
    · apply hcont_affine_coord (polynomial_population hB hg (by decide : 1 ≤ 3)) _ 1 0
        (g := fun t => g (t 0)) (hm.comp (measurable_pi_apply 0))
      intro t
      apply (hl _ _).trans
      simpa only [Pi.sub_apply,Real.norm_eq_abs] using norm_le_pi_norm (t-(P.pop p 1).θ) 0
    · exact hcont_sum _ (polynomial_population hB hg (by decide : 2 ≤ 3)) _
  have hx {k : ℕ} (hk : k ≤ 3) [IsProbabilityMeasure (P.pop p k).law] (i : Fin k) :
      P.osc p dead (fun j _ => P.coef p j) (fun x : Row k × Row 1 => x.1 i) :=
    (hcont_coord (P.pop p k).law (P.pop p k).θ i le_rfl).osc hB hg hk
      (fun j hj => hz j (hj.trans_le hk))
  exact ⟨⟨fun k hk => (hi k hk).osc hB hg hk.le (fun j hj => hz j (hj.trans hk)),
    fun _ => hx (by decide : 1 ≤ 3) 0⟩, hx le_rfl 2, hx le_rfl 0⟩

set_option maxHeartbeats 1500000 in
/-- A zero pivot precedes a fresh rectangular read with positive expected energy. -/
lemma instance_dead_hybrid :
    ∀ r ∈ ratioBox 2,
    let p := rectDeadWitness.balanced r
    ∃ b, ExactCore rectDeadWitness p 3 {1} b ∧
      rectDeadWitness.integrands (fun _ => rectDeadWitness.osc p {1} b) 3 ∧
      rectDeadWitness.osc p {1} b (rectDeadWitness.classTest 1 (energyRead 2 : Row 3 × Row 1 → ℝ)) ∧
      1 ≤ rectDeadWitness.realLimit p 1 (energyRead (2 : Fin 3)) ∧
      rectDeadWitness.pivot p 1 = 0 ∧ 0 < rectDeadWitness.pivot p 2 := by
  intro r hr p
  obtain ⟨hp0,hp1,hp2,_,h⟩ := dead_admission (g := id) measurable_id rfl (fun _ _ => le_rfl) hr
  obtain ⟨hi,ht,_⟩ := h {1} (Set.mem_singleton _)
  let b := fun j (_ : Row 1) => rectDeadWitness.coef p j
  suffices he : ExactCore rectDeadWitness p 3 {1} b by
    have hv : Valid rectDeadWitness p (.hybrid {1} b) 3 := ⟨he,hi⟩
    exact ⟨b,he,hi,energy_osc (i := 2) (valid_reduced_moments hv le_rfl) ht,
      energy_limit hv rfl,hp1,hp2⟩
  refine ⟨⟨fun _ => (by decide : 1 ≤ 3),fun _ => trivial⟩,fun _ _ _ _ _ => rfl,
    fun _ _ _ => measurable_const,?_,?_,?_⟩
  · rintro k (hk : k = 1)
    subst k
    exact ⟨by decide,hp1⟩
  · rintro k (hk : k = 1) j hj hkj
    have he : j = 2 := by omega
    subst k j
    decide
  · intro k hk hz hn
    interval_cases k
    · exact (hp0.ne' hz).elim
    · exact (hn (Set.mem_singleton _)).elim
    · exact (hp2.ne' hz).elim

end TensorEngine.BorelFeedback.VarDim
