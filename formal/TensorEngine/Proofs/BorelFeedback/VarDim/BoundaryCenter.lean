import TensorEngine.Proofs.BorelFeedback.VarDim.BoundaryExecution
import TensorEngine.Proofs.BorelFeedback.VarDim.ReturnPopulation

open Set Filter MeasureTheory ProbabilityTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward VardimRate

def boundaryRatio (r : Fin 2 → ℝ) := r 1 / r 0

lemma boundary_ratio_bounds {r : Fin 2 → ℝ} (hr : r ∈ ratioBox 2) :
    1/2 ≤ boundaryRatio r ∧ 0 < boundaryRatio r := by
  have hp := zero_lt_one.trans_le (hr.1 0).1
  have hh : 1/2 ≤ boundaryRatio r :=
    (le_div_iff₀ hp).2 (by linarith [(hr.1 1).1,(hr.1 0).2])
  exact ⟨hh,lt_of_lt_of_le (by norm_num) hh⟩

lemma boundary_scales {Φ : Row 3 → ℝ} {r : Fin 2 → ℝ} (hr : r ∈ ratioBox 2) :
    let p := (program6A Φ).balanced r
    p.σ 0 = 1 ∧ p.σ 1 = √(boundaryRatio r) ∧ p.γ 1 = √(boundaryRatio r) ∧
    p.σ 2 = √(boundaryRatio r) ∧ p.σ 3 = 1 ∧ p.σ 4 = 1 ∧ p.σ 5 = 1 := by
  have h : √(r 0/r 0) = 1 := by
    rw [div_self (zero_lt_one.trans_le (hr.1 0).1).ne',Real.sqrt_one]
  exact ⟨h,rfl,rfl,rfl,h,h,h⟩

def decoderInput6A (t : Row 3) : Row 3 := fun i => eg t i.val

lemma decoderInput6A_eq (t : Row 3) : decoderInput6A t = t := by
  funext i
  simp [decoderInput6A,eg,i.isLt]

lemma boundary_growth (Φ : Row 3 → ℝ) (p : Scales) (j : ℕ) (hj : j < 6) :
    PolyBounded ((program6A Φ).freeze p j) := by
  let P := program6A Φ
  interval_cases j
  · exact PolyBounded.const 1
  · exact polyBounded_eg 0
  · exact PolyBounded.const 1
  · exact PolyBounded.const 1
  · let m := (P.pop p 4).θ 0
    exact ((PolyBounded.const 1).add
      ((PolyBounded.const (max (1/2-m) 0)).mul (polyBounded_eg 1))).add
        ((PolyBounded.const (max (m-1/2) 0)).mul (polyBounded_eg 2))
  · exact (PolyBounded.const (1+(P.pop p 5).θ 3)).mul (polyBounded_eg 1)

lemma boundary_borel {Φ : Row 3 → ℝ} (hΦ : Measurable (Φ ∘ decoderInput6A)) :
    (program6A Φ).jointBorel 6 := by
  refine ⟨⟨?_,?_⟩,?_⟩
  · intro j hj
    interval_cases j
    · exact measurable_const
    · exact (measurable_pi_apply 0).comp measurable_fst
    · exact measurable_const
    · exact measurable_const
    · change Measurable (fun x : Row 4 × Row 4 =>
        1 + max (1/2-x.2 0) 0 * x.1 1 + max (x.2 0-1/2) 0 * x.1 2)
      fun_prop
    · change Measurable (fun x : Row 5 × Row 4 => (1+x.2 3)*x.1 1)
      fun_prop
  · intro j
    fin_cases j
    · exact (measurable_pi_apply (1 : Fin 2)).comp measurable_fst
    · exact code_borel.comp ((measurable_pi_apply (3 : Fin 5)).comp measurable_fst)
    · exact code_borel.comp ((measurable_pi_apply (4 : Fin 5)).comp measurable_fst)
    · trivial
  · intro j
    fin_cases j
    · trivial
    · trivial
    · trivial
    · exact hΦ

lemma boundary_first {Φ : Row 3 → ℝ} {r : Fin 2 → ℝ} (hr : r ∈ ratioBox 2)
    (hB : (program6A Φ).jointBorel 6) :
    let P := program6A Φ
    let p := P.balanced r
    0 < P.pivot p 0 ∧ P.pivot p 1 = boundaryRatio r ∧
      ∀ k ≥ 2, (P.pop p k).θ 0 = boundaryRatio r := by
  intro P p
  obtain ⟨hs,ht,hg,_⟩ := boundary_scales (Φ := Φ) hr
  obtain ⟨h0,h1,_,hm⟩ := unit_return hB (boundary_growth Φ p) (by decide : 1 < 6) rfl
    (fun _ => rfl) (fun _ => rfl) (boundary_ratio_bounds hr).2 hs ht hg
  refine ⟨h0,h1,fun k hk => ?_⟩
  rw [windowPopulation_slot_preserved p hk 0 (show P.time 0 ≤ 2 from le_rfl)]
  refine (windowPopulation_instruction (P := P) p 0 (k := 2) rfl).trans ?_
  exact hm

/-- P446's multiset decoder and selector produce a Borel map flat at the population scalar locus. -/
lemma boundary_c3_decoder :
    ∃ (q : ℕ ≃ ℚ) (Φ : Row 3 → ℝ),
      Measurable Φ ∧ (∀ t, |Φ t| ≤ 1/2) ∧
      (∀ r ∈ ratioBox (C := Fin 2) 2,
        (program6A Φ).scalarRegular ((program6A Φ).balanced r) 6 ∧
          ((program6A Φ).pop ((program6A Φ).balanced r) 6).θ 3 = 0) ∧
      ∀ᶠ j in atTop, let n := profile6A j
        (1/3 : ℝ≥0∞) ≤ matsLaw 3 (Width n)
          {W | 1 ≤ |(program6A Φ).average .source n 1 (test6A q) W|} := by
  obtain ⟨q,F,hF,hb,hfinite⟩ := boundary_dilation
  let Φ := steer6A F
  let P := program6A Φ
  have hm : Measurable Φ := by
    apply hF.comp
    refine measurable_pi_iff.2 fun i => ?_
    fin_cases i
    · change Measurable (fun t : Row 3 => max (1/2 - t 0) 0)
      fun_prop
    · exact measurable_pi_apply 1
    · exact measurable_pi_apply 2
  have hB : Measurable (Φ ∘ decoderInput6A) := by
    simpa only [show decoderInput6A = id from funext decoderInput6A_eq,Function.comp_id] using hm
  have hbound (t : Row 3) : |Φ t| ≤ delta6A (t 0) ∧ |Φ t| ≤ 1/2 := by
    have hh := hb ![delta6A (t 0),t 1,t 2]
    change |Φ t| ≤ min |delta6A (t 0)| (1/2) at hh
    rw [abs_of_nonneg (show 0 ≤ delta6A (t 0) from le_max_right _ _),le_min_iff] at hh
    exact hh
  refine ⟨q,Φ,hm,fun t => (hbound t).2,?_,hfinite⟩
  intro r hr
  let p := P.balanced r
  let t : Row 3 := prior (3 : Fin 4) (P.pop p 5).θ
  have ht : 1/2 ≤ t 0 := (boundary_ratio_bounds hr).1.trans_eq
    ((boundary_first hr (boundary_borel hB)).2.2 5 (by decide)).symm
  have he : Φ t = 0 := by
    have hh := (hbound t).1
    rw [delta6A,max_eq_right (sub_nonpos.2 ht)] at hh
    exact abs_nonpos_iff.1 hh
  have hc : ContinuousAt (Φ ∘ decoderInput6A) t := by
    rw [show decoderInput6A = id from funext decoderInput6A_eq,Function.comp_id]
    change Tendsto Φ (𝓝 t) (𝓝 (Φ t))
    rw [he]
    have hcont : Continuous (fun x : Row 3 => delta6A (x 0)) := by
      unfold delta6A
      fun_prop
    have hl := hcont.tendsto t
    rw [show delta6A (t 0) = 0 from max_eq_right (sub_nonpos.2 ht)] at hl
    exact squeeze_zero_norm (fun u => (Real.norm_eq_abs _).trans_le (hbound u).1) hl
  refine ⟨⟨?_,?_⟩,?_⟩
  · intro j
    fin_cases j <;> simp [program6A]
  · intro j
    fin_cases j
    · trivial
    · trivial
    · trivial
    · exact ⟨hB,hc⟩
  · change (P.pop p 6).θ 3 = 0
    rw [windowPopulation_earlier_slot p _ (show P.time 3 ≤ 5 from le_rfl)]
    refine (windowPopulation_instruction (P := P) p 3 (k := 5) rfl).trans ?_
    change Φ (decoderInput6A t) = 0
    rw [decoderInput6A_eq,he]

#print axioms boundary_c3_decoder

end TensorEngine.BorelFeedback.VarDim
