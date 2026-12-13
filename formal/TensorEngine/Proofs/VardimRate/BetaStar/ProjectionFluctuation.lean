import TensorEngine.Proofs.Programs.Measurable.CondLaw
import TensorEngine.Proofs.VardimRate.BetaStar.InnovationSupport
import TensorEngine.Proofs.VardimRate.BetaStar.ResidualProgram

open MeasureTheory ProbabilityTheory Finset
open scoped ENNReal NNReal InnerProductSpace

noncomputable section

namespace TensorEngine.VardimReal.BetaStar

/-- Scalar Gaussian tails for a variance bounded by one, including the zero direction. -/
theorem gaussian_abs_le {v : ℝ≥0} (hv : (v:ℝ) ≤ 1) (s : ℝ) (hs : 0 ≤ s) :
    gaussianReal 0 v {x | s ≤ |x|} ≤ ENNReal.ofReal (2*Real.exp (-(s^2/2))) := by
  let μ := gaussianReal 0 v
  have hOne : μ {x | s ≤ x} ≤ ENNReal.ofReal (Real.exp (-(s^2/2))) := by
    simpa only [neg_div] using Programs.Stab.gaussian_tail hv hs
  have hSym : μ {x | x ≤ -s} = μ {x | s ≤ x} := by
    have hn : MeasurePreserving (fun x : ℝ => -x) μ μ := ⟨measurable_neg,by simp [μ,gaussianReal_map_neg]⟩
    have hS : MeasurableSet {x : ℝ | s ≤ x} :=
      measurableSet_le measurable_const measurable_id
    have hPre : (fun x : ℝ => -x) ⁻¹' {x : ℝ | s ≤ x} = {x | x ≤ -s} := by
      ext x
      change (s ≤ -x) ↔ (x ≤ -s)
      constructor <;> intro h <;> linarith only [h]
    rw [← hPre]
    exact hn.measure_preimage hS.nullMeasurableSet
  refine (measure_mono (show {x : ℝ | s ≤ |x|} ⊆ {x | s ≤ x} ∪ {x | x ≤ -s} from
    fun x hx => by
      change s ≤ |x| at hx
      rcases le_abs.mp hx with h|h
      · exact Or.inl h
      · exact Or.inr (le_neg.mp h))).trans ((measure_union_le _ _).trans ?_)
  rw [hSym,show 2*Real.exp (-(s^2/2)) = Real.exp (-(s^2/2))+Real.exp (-(s^2/2)) by ring,
    ENNReal.ofReal_add (Real.exp_pos _).le (Real.exp_pos _).le]
  exact add_le_add hOne hOne

/-- Pairing a fresh standard row with any measurable vector of norm at most one has a uniform tail. -/
theorem projection_product_tail {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
    {N : ℕ} (w : Ω → Fin N → ℝ) (hw : Measurable w) (hn : ∀ x, ∑ i, w x i^2 ≤ 1)
    (s : ℝ) (hs : 0 ≤ s) :
    (μ.prod (Programs.stdPi N)) {x | s ≤ |Programs.Measurable.unitFun w x|} ≤
      ENNReal.ofReal (2*Real.exp (-(s^2/2))) := by
  have hEvent : MeasurableSet {x | s ≤ |Programs.Measurable.unitFun w x|} :=
    measurableSet_le measurable_const (Programs.Measurable.measurable_unitFun hw).abs
  rw [Measure.prod_apply hEvent]
  refine (lintegral_mono (g := fun _ => ENNReal.ofReal (2*Real.exp (-(s^2/2)))) fun x => ?_).trans_eq
    (by simp)
  have h : (Programs.stdPi N).map (fun z : Fin N → ℝ => ∑ i, z i*w x i) =
      gaussianReal 0 (∑ k, w x k ^ 2).toNNReal := Programs.Stab.map_sum_gaussian (w x)
  have hW : Measurable fun z : Fin N → ℝ => ∑ i, z i*w x i := by fun_prop
  change (Programs.stdPi N) ((fun z : Fin N → ℝ => ∑ i, z i*w x i) ⁻¹' {u | s ≤ |u|}) ≤ _
  rw [← Measure.map_apply hW (measurableSet_le measurable_const continuous_abs.measurable),h]
  exact gaussian_abs_le (by simpa only [Real.coe_toNNReal _ (sum_nonneg fun _ _ => sq_nonneg _)] using hn x) s hs

namespace Program
variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (P : Program C)

/-- A projection onto an earlier observed unit has the fixed Gaussian tail bound. -/
theorem innovation_projection_tail (n : C → ℕ) (p q : ℕ) (hp : P.Valid p q)
    (hn : ∀ c, 0 < n c) (r t : Fin P.T) (hrt : r < t) (s : ℝ) (hs : 0 ≤ s) :
    P.sampleLaw n {x | s ≤ |⟪(P.queries n).unit (P.inputs n x.1) r, P.G n x t⟫_ℝ|} ≤
      ENNReal.ofReal (2*Real.exp (-(s^2/2))) := by
  let O := Fin t.val → Vec (Coord n) × Vec (Coord n)
  let c := P.spec.outputClass t
  let Q := P.queries n
  let H (o : O) (j : ℕ) := if hj : j < t.val then
    P.transcriptInput n (fun l : Fin j => o (Fin.castLE hj.le l)) else 0
  let w (o : O) (i : Fin (n c)) := (Q.unit (H o) r).ofLp ⟨c,i⟩
  let obs (x : P.Sample n) := P.observations n x.1 (P.noise n x) t
  let G (x : P.Sample n) (i : Fin (n c)) := (P.G n x t).ofLp ⟨c,i⟩
  have hH (j : ℕ) : Measurable fun o => H o j := by
    unfold H
    split
    · rename_i hj
      exact (P.transcriptInput_measurable n p q hp (hj.trans t.isLt)).comp
        (Measurable.of_eval fun l => measurable_pi_apply _)
    · exact measurable_const
  have hw : Measurable w := by
    refine Measurable.of_eval fun i => ?_
    exact ((measurable_pi_apply _).comp (WithLp.measurable_ofLp 2 _)).comp (Q.measurable_unit H hH r)
  have hnorm (o : O) : ∑ i, w o i^2 ≤ 1 := by
    let u := Q.unit (H o) r
    have hu : ‖u‖ ≤ 1 := by
      by_cases h : u = 0
      · simp [h]
      · exact (Q.norm_unit_of_ne_zero (H o) r h).le
    have hh := pow_le_pow_left₀ (norm_nonneg _) hu 2
    rw [PiLp.norm_sq_eq_of_L2,Fintype.sum_sigma,one_pow] at hh
    simp only [Real.norm_eq_abs, sq_abs] at hh
    change (∑ i : Fin (n c), u.ofLp ⟨c,i⟩^2) ≤ _
    exact (single_le_sum (fun _ _ => sum_nonneg fun _ _ => sq_nonneg _) (mem_univ c)).trans hh
  have hAc (x : P.Sample n) : Q.unit (H (obs x)) r = Q.unit (P.inputs n x.1) r := by
    refine Q.unit_congr _ _ fun j hj => ?_
    simp only [H,dif_pos (hj.trans_lt hrt)]
    have he : (fun l : Fin j => obs x (Fin.castLE (hj.trans_lt hrt).le l)) =
        P.observations n x.1 (P.noise n x) j := rfl
    rw [he,P.transcriptInput_observations]
  have hDot (x : P.Sample n) : ⟪Q.unit (P.inputs n x.1) r,P.G n x t⟫_ℝ =
      Programs.Measurable.unitFun w (obs x,G x) := by
    simp only [PiLp.inner_apply,RCLike.inner_apply,conj_trivial,Programs.Measurable.unitFun,
      Fintype.sum_sigma,w,hAc]
    apply sum_eq_single c
    · intro j _ hj
      refine sum_eq_zero fun i _ => ?_
      rw [P.innovation_supported n x t ⟨j,i⟩ hj]
      simp
    · exact fun h => (h (mem_univ c)).elim
  let μ := P.sampleLaw n
  haveI : IsProbabilityMeasure μ := by
    unfold μ Program.sampleLaw
    infer_instance
  have h := P.innovation_law n p q hp hn t
  have ho : Measurable obs := P.observations_measurable n p q hp t.isLt.le
  have hmap : μ.map (fun x => (obs x,G x)) = (μ.map obs).prod (Programs.stdPi (n c)) := by
    have hgmap : μ.map G = Programs.stdPi (n c) := h.2.1
    rw [← hgmap]
    exact (indepFun_iff_map_prod_eq_prod_map_map ho.aemeasurable
      h.1.aemeasurable).mp h.2.2.symm
  haveI : IsProbabilityMeasure (μ.map obs) := (Measure.isProbabilityMeasure_map_iff ho.aemeasurable).2 inferInstance
  rw [show {x | s ≤ |⟪Q.unit (P.inputs n x.1) r,P.G n x t⟫_ℝ|} =
    (fun x => (obs x,G x)) ⁻¹' {x | s ≤ |Programs.Measurable.unitFun w x|} by
      ext x
      simp only [Set.mem_setOf_eq,
        Set.mem_preimage,hDot], ← Measure.map_apply (ho.prodMk h.1)
      (measurableSet_le measurable_const (Programs.Measurable.measurable_unitFun hw).abs),hmap]
  exact projection_product_tail (μ.map obs) w hw hnorm s hs

end Program
end TensorEngine.VardimReal.BetaStar
