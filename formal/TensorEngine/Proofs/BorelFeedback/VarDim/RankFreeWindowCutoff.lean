import TensorEngine.Proofs.BorelFeedback.VarDim.HybridWindowEnvelope

open Set Finset Filter MeasureTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs.Measurable
variable {C : Type} [Fintype C] [Nonempty C] {L d l : ℕ} {D₀ : WindowFamily C L}
  {ν : Measure (Row d)} {θ : Row l} {S : Sample D₀.Index d l} {R good : ∀ z, Set (S.Ω z)}

/-- A quadratic-growth observable needs only the mean squared row displacement;
    using a generic higher moment of the displacement would defeat rank-free coupling. -/
lemma quadratic_displacement_estimate {F : Row d × Row l → ℝ} {A r η : ℝ}
    (hA : 0 ≤ A) (hr : 0 < r) (hη : 0 < η)
    (u w : Row d) (t : Row l) {E : ℝ}
    (hE : 0 ≤ E)
    (hG : ∀ v, |F (v,t)| ≤ A*(1+‖v‖)^2)
    (hG₀ : |F (u,θ)| ≤ A*(1+‖u‖)^2)
    (hLoc : ‖w-u‖ ≤ r → |F (w,t)-F (u,θ)| ≤ E) :
    |F (w,t)-F (u,θ)| ≤ E + (3*A)*η*(1+‖u‖)^4 +
      (2*A+(3*A)/(r^2*η))*‖w-u‖^2 := by
  let W := 1+‖u‖
  let e := ‖w-u‖
  have hW : 0 ≤ W := by dsimp [W]; positivity
  have he : 0 ≤ e := norm_nonneg _
  have hK : 0 ≤ 2*A+(3*A)/(r^2*η) := by positivity
  by_cases ht' : e ≤ r
  · refine (hLoc ht').trans ?_
    linarith [mul_nonneg (mul_nonneg (by positivity : 0 ≤ 3*A) hη.le) (pow_nonneg hW 4),
      mul_nonneg hK (pow_nonneg he 2)]
  · have htriangle : 1+‖w‖ ≤ W+e := by
      have h := norm_add_le (w-u) u
      rw [sub_add_cancel] at h
      dsimp only [W,e]
      linarith
    have hCoarse : |F (w,t)-F (u,θ)| ≤ (3*A)*W^2+2*A*e^2 := by
      have h := mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) htriangle 2) hA
      have h' : A*(W+e)^2 ≤ 2*A*W^2+2*A*e^2 := by
        nlinarith [mul_nonneg hA (sq_nonneg (W-e))]
      exact (abs_sub _ _).trans ((add_le_add ((hG w).trans (h.trans h')) hG₀).trans_eq (by dsimp [W]; ring))
    have heR : 1 ≤ e/r := (one_le_div hr).2 (le_of_not_ge ht')
    have hYoung : W^2 ≤ η*W^4+e^2/(r^2*η) := by
      have h₁ := le_mul_of_one_le_right (sq_nonneg W) heR
      have h₂ := mul_le_young (sq_nonneg W) (div_nonneg he hr.le) hη
      refine h₁.trans (h₂.trans_eq ?_)
      rw [div_pow]
      field_simp [hr.ne',hη.ne'] <;> ring
    refine hCoarse.trans ?_
    have h := mul_le_mul_of_nonneg_left hYoung (by positivity : 0 ≤ 3*A)
    have hc : (3*A)*(η*W^4+e^2/(r^2*η))+2*A*e^2 =
        3*A*η*W^4+(2*A+(3*A)/(r^2*η))*e^2 := by ring
    calc
      _ ≤ (3*A)*(η*W^4+e^2/(r^2*η))+2*A*e^2 := by linarith
      _ = 3*A*η*W^4+(2*A+(3*A)/(r^2*η))*e^2 := hc
      _ ≤ _ := by dsimp only [W,e]; linarith

/-- The displacement cutoff uses quadratic output growth. Its oscillation
    envelope may have any fixed polynomial majorant. -/
def QuadraticHCont {d l : ℕ} (ν : Measure (Row d)) (θ : Row l) (F : Row d × Row l → ℝ) : Prop :=
  Measurable F ∧ ∃ r₀ > (0 : ℝ), ∃ A : ℝ, ∃ D,
    Envelope ν r₀ D ∧ (∀ u t, ‖t-θ‖ ≤ r₀ → |F (u,t)| ≤ A*(1+‖u‖)^2) ∧
    ∃ N : Set (Row d), MeasurableSet N ∧ ν N = 0 ∧
      ∀ r, 0 < r → r ≤ r₀ → ∀ u ∉ N, ∀ v t, ‖v-u‖ ≤ r → ‖t-θ‖ ≤ r →
        |F (v,t)-F (u,θ)| ≤ D r u

/-- Abstract active-window transfer for quadratic H-cont tests with an L² row coupling. -/
lemma rankfree_quadratic_transfer (hD : WindowRateAlgebra D₀)
    (hFrozen : ∀ g : Row d → ℝ, Measurable g → PolyBounded g → ∀ δ > (0 : ℝ),
      D₀.rate fun z => S.P z (R z ∩ {w | δ ≤
        |avg (fun i => g (S.row z i w)) - ∫ u, g u ∂ν|}))
    (hNull : ∀ N : Set (Row d), MeasurableSet N → ν N = 0 →
      D₀.rate fun z => S.P z (R z ∩ ⋃ i : Fin (S.size z), (S.row z i) ⁻¹' N))
    (hscalar : ∀ δ > (0 : ℝ), D₀.rate fun z => S.P z (R z ∩ {w | δ < ‖S.param z w-θ‖}))
    (V : ∀ z, Fin (S.size z) → S.Ω z → Row d)
    (hV : ∀ ε > (0 : ℝ), D₀.rate fun z => S.P z (R z ∩ {w |
      ε ≤ avg (fun i => ‖V z i w-S.row z i w‖^2)}))
    {F : Row d × Row l → ℝ} (hF : QuadraticHCont ν θ F) {ε : ℝ} (hε : 0 < ε) :
    D₀.rate fun z => S.P z (R z ∩ {w | ε ≤ avg fun i =>
      |F (V z i w,S.param z w)-F (S.row z i w,θ)|}) := by
  obtain ⟨_,r₀,hr₀,A,D,hEnv,hG,N,hNm,hN,hO⟩ := hF
  have hA : 0 ≤ A := (abs_nonneg _).trans (by simpa using hG 0 θ (by simpa using hEnv.positive.le))
  obtain ⟨B,p,hD'⟩ := hEnv.bound
  have hpos : ∀ᶠ r : ℝ in 𝓝[Set.Ioi 0] 0, 0 < r := self_mem_nhdsWithin
  have hle : ∀ᶠ r : ℝ in 𝓝[Set.Ioi 0] 0, r ≤ r₀ := nhdsWithin_le_nhds (Iic_mem_nhds hEnv.positive)
  obtain ⟨r,⟨hr,hrr⟩,hm⟩ := ((hpos.and hle).and
    ((tendsto_order.1 hEnv.vanishes).2 (ε/8) (by positivity))).exists
  let H (u : Row d) := (1+‖u‖)^4
  let B₀ := 1+|∫ u, H u ∂ν|
  let η := ε/(8*(1+3*A)*B₀)
  have hB₀ : 0 < B₀ := by dsimp [B₀]; positivity
  have hη : 0 < η := by dsimp [η]; positivity
  let K₀ := 2*A+(3*A)/(r^2*η)
  have hK₀ : 0 ≤ K₀ := by dsimp [K₀]; positivity
  let τ := ε/(8*(1+K₀))
  have hτ : 0 < τ := by dsimp [τ]; positivity
  let A₁ z := R z ∩ {w | r < ‖S.param z w-θ‖}
  let A₂ z := R z ∩ {w | ε/8 ≤ |avg (fun i => D r (S.row z i w)) - ∫ u, D r u ∂ν|}
  let A₃ z := R z ∩ {w | 1 ≤ |avg (fun i => H (S.row z i w)) - ∫ u, H u ∂ν|}
  let A₄ z := R z ∩ {w | τ ≤ avg (fun i => ‖V z i w-S.row z i w‖^2)}
  let Z z := R z ∩ ⋃ i : Fin (S.size z), (S.row z i) ⁻¹' N
  have hZ : D₀.rate (fun z => S.P z (Z z)) := hNull N hNm hN
  have hDP : PolyBounded (D r) := ⟨B,p,fun u => by
    rw [abs_of_nonneg ((hD' r hr hrr).2 u).1]
    exact ((hD' r hr hrr).2 u).2⟩
  have hHP : PolyBounded H := ⟨1,4,fun u => by
    rw [one_mul, abs_of_nonneg (by dsimp [H]; positivity)]⟩
  have hHm : Measurable H := by fun_prop
  apply hD.mono _ (hD.add (hD.add (hD.add (hD.add (hscalar r hr)
    (hFrozen (D r) (hD' r hr hrr).1 hDP (ε/8) (by positivity)))
    (hFrozen H hHm hHP 1 one_pos)) (hV τ hτ)) hZ)
  intro z
  have hSub : R z ∩ {w | ε ≤ avg fun i => |F (V z i w,S.param z w)-F (S.row z i w,θ)|} ⊆
      ((((A₁ z ∪ A₂ z) ∪ A₃ z) ∪ A₄ z) ∪ Z z) := by
    rintro w ⟨hw,hBig⟩
    by_contra hno
    have ht : ‖S.param z w-θ‖ ≤ r := le_of_not_gt fun hn =>
      hno (Or.inl (Or.inl (Or.inl (Or.inl ⟨hw,hn⟩))))
    have hu (i : Fin (S.size z)) : S.row z i w ∉ N := fun hn =>
      hno (Or.inr ⟨hw,Set.mem_iUnion.2 ⟨i,hn⟩⟩)
    have hDsmall : avg (fun i => D r (S.row z i w)) < ε/4 := by
      have hh : |avg (fun i => D r (S.row z i w)) - ∫ u, D r u ∂ν| < ε/8 :=
        lt_of_not_ge fun hn => hno (Or.inl (Or.inl (Or.inl (Or.inr ⟨hw,hn⟩))))
      linarith [le_abs_self (avg (fun i => D r (S.row z i w)) - ∫ u, D r u ∂ν)]
    have hHsmall : avg (fun i => H (S.row z i w)) ≤ B₀ := by
      have hh : |avg (fun i => H (S.row z i w)) - ∫ u, H u ∂ν| < 1 :=
        lt_of_not_ge fun hn => hno (Or.inl (Or.inl (Or.inr ⟨hw,hn⟩)))
      dsimp only [B₀]
      linarith [le_abs_self (avg (fun i => H (S.row z i w)) - ∫ u, H u ∂ν),le_abs_self (∫ u, H u ∂ν)]
    have hVsmall : avg (fun i => ‖V z i w-S.row z i w‖^2) ≤ τ :=
      le_of_lt (lt_of_not_ge fun hn => hno (Or.inl (Or.inr ⟨hw,hn⟩)))
    have hp (i : Fin (S.size z)) : |F (V z i w,S.param z w)-F (S.row z i w,θ)| ≤
        D r (S.row z i w)+(3*A)*η*H (S.row z i w)+K₀*‖V z i w-S.row z i w‖^2 :=
      quadratic_displacement_estimate hA hr hη _ _ _ ((hD' r hr hrr).2 _).1
        (fun v => hG v _ (ht.trans hrr)) (hG _ θ (by simpa using hEnv.positive.le))
        (fun hi => hO r hr hrr _ (hu i) _ _ hi ht)
    have hAv : avg (fun i => |F (V z i w,S.param z w)-F (S.row z i w,θ)|) ≤
        avg (fun i => D r (S.row z i w))+(3*A)*η*avg (fun i => H (S.row z i w))+
          K₀*avg (fun i => ‖V z i w-S.row z i w‖^2) := by
      unfold avg
      rw [← winAvg_const_mul_window,← winAvg_const_mul_window,← winAvg_add_window,← winAvg_add_window]
      exact winAvg_mono _ fun i _ => hp i
    have he : (3*A)*η*avg (fun i => H (S.row z i w)) ≤ ε/8 := by
      refine (mul_le_mul_of_nonneg_left hHsmall (by positivity)).trans ?_
      dsimp only [η]
      field_simp [(show 0 < 1+3*A by positivity).ne',hB₀.ne']
      nlinarith
    have hτ' : K₀*avg (fun i => ‖V z i w-S.row z i w‖^2) ≤ ε/8 := by
      refine (mul_le_mul_of_nonneg_left hVsmall hK₀).trans ?_
      dsimp only [τ]
      field_simp [(show 0 < 1+K₀ by positivity).ne']
      nlinarith
    exact (not_lt_of_ge hBig) (hAv.trans_lt (by linarith))
  exact (measure_mono hSub).trans ((measure_union_le (μ := S.P z) _ _).trans
    (add_le_add ((measure_union_le (μ := S.P z) _ _).trans (add_le_add
      ((measure_union_le (μ := S.P z) _ _).trans
        (add_le_add (measure_union_le (μ := S.P z) _ _) le_rfl)) le_rfl)) le_rfl))

end TensorEngine.BorelFeedback.VarDim
