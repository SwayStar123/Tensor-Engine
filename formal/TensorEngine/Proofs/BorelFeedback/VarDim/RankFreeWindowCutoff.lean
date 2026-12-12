import TensorEngine.Proofs.BorelFeedback.VarDim.HybridWindowEnvelope
import TensorEngine.Proofs.BorelFeedback.EnvelopeAlgebra

open Set Finset Filter MeasureTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs.Measurable
variable {C : Type} [Fintype C] [Nonempty C] {L d l : ℕ} {D₀ : WindowFamily C L}
  {ν : Measure (Row d)} {θ : Row l} {S : Sample D₀.Index d l} {R good : ∀ z, Set (S.Ω z)}

/-- The displacement cutoff uses quadratic output growth. Its oscillation
    envelope may have any fixed polynomial majorant. -/
def WindowHCont {d l : ℕ} (degree : ℕ) (ν : Measure (Row d)) (θ : Row l) (F : Row d × Row l → ℝ) : Prop :=
  Measurable F ∧ ∃ r₀ > (0 : ℝ), ∃ A : ℝ, ∃ D,
    Envelope ν r₀ D ∧ (∀ u t, ‖t-θ‖ ≤ r₀ → |F (u,t)| ≤ A*(1+‖u‖)^degree) ∧
    ∃ N : Set (Row d), MeasurableSet N ∧ ν N = 0 ∧
      ∀ r, 0 < r → r ≤ r₀ → ∀ u ∉ N, ∀ v t, ‖v-u‖ ≤ r → ‖t-θ‖ ≤ r →
        |F (v,t)-F (u,θ)| ≤ D r u

abbrev QuadraticHCont {d l : ℕ} := WindowHCont (d := d) (l := l) 2

/-- Absolute errors of quadratic tests and squared errors of linear gates
    have the same coarse two-term growth. Their near-diagonal envelopes may differ. -/
def QuadraticIncrement {d l : ℕ} (ν : Measure (Row d)) (θ : Row l)
    (g : Row d → Row d → Row l → ℝ) : Prop :=
  ∃ r₀ A : ℝ, 0 ≤ A ∧ ∃ D, Envelope ν r₀ D ∧
    (∀ u w t, ‖t-θ‖ ≤ r₀ → g w u t ≤ A*(1+‖u‖)^2+A*‖w-u‖^2) ∧
    ∃ N : Set (Row d), MeasurableSet N ∧ ν N = 0 ∧
      ∀ r, 0 < r → r ≤ r₀ → ∀ u ∉ N, ∀ w t, ‖w-u‖ ≤ r → ‖t-θ‖ ≤ r →
        g w u t ≤ D r u

private lemma quadratic_increment_estimate {A r η E Y : ℝ}
    (hA : 0 ≤ A) (hr : 0 < r) (hη : 0 < η) (u w : Row d) (hE : 0 ≤ E)
    (hG : Y ≤ A*(1+‖u‖)^2+A*‖w-u‖^2) (hLoc : ‖w-u‖ ≤ r → Y ≤ E) :
    Y ≤ E+A*η*(1+‖u‖)^4+(A+A/(r^2*η))*‖w-u‖^2 := by
  let W := 1+‖u‖
  let e := ‖w-u‖
  have hW : 0 ≤ W := by dsimp only [W]; positivity
  have he : 0 ≤ e := norm_nonneg _
  have hK : 0 ≤ A+A/(r^2*η) := by positivity
  by_cases h : e ≤ r
  · have h₁ := mul_nonneg (mul_nonneg hA hη.le) (pow_nonneg hW 4)
    have h₂ := mul_nonneg hK (pow_nonneg he 2)
    exact (hLoc h).trans (by change E ≤ E+A*η*W^4+(A+A/(r^2*η))*e^2; linarith)
  · have her : 1 ≤ e/r := (one_le_div hr).2 (le_of_not_ge h)
    have hYoung : W^2 ≤ η*W^4+e^2/(r^2*η) := by
      refine (le_mul_of_one_le_right (sq_nonneg W) her).trans
        ((mul_le_young (sq_nonneg W) (div_nonneg he hr.le) hη).trans_eq ?_)
      rw [div_pow]
      field_simp [hr.ne',hη.ne'] <;> ring
    have hsub := mul_le_mul_of_nonneg_left hYoung hA
    change Y ≤ E+A*η*W^4+(A+A/(r^2*η))*e^2
    change Y ≤ A*W^2+A*e^2 at hG
    calc
      _ ≤ A*(η*W^4+e^2/(r^2*η))+A*e^2 := hG.trans (add_le_add hsub le_rfl)
      _ = A*η*W^4+(A+A/(r^2*η))*e^2 := by ring
      _ ≤ _ := by linarith

lemma quadratic_abs_increment {F : Row d × Row l → ℝ} (hF : QuadraticHCont ν θ F) :
    QuadraticIncrement ν θ (fun w u t => |F (w,t)-F (u,θ)|) := by
  obtain ⟨_,r,hr,A,D,hD,hB,N,hNm,hN,hO⟩ := hF
  have hA : 0 ≤ A := (abs_nonneg _).trans (by simpa using hB 0 θ (by simpa using hr.le))
  refine ⟨r,3*A,by positivity,D,hD,?_,N,hNm,hN,hO⟩
  intro u w t ht
  have htri : 1+‖w‖ ≤ (1+‖u‖)+‖w-u‖ := by
    have h := norm_add_le (w-u) u
    rw [sub_add_cancel] at h
    linarith
  have hW := pow_le_pow_left₀ (by positivity) htri 2
  have h' := mul_le_mul_of_nonneg_left hW hA
  have hu := hB u θ (by simpa using hr.le)
  have hcoarse := (abs_sub (F (w,t)) (F (u,θ))).trans (add_le_add (hB w t ht) hu)
  nlinarith [mul_nonneg hA (sq_nonneg ((1+‖u‖)-‖w-u‖)),mul_nonneg hA (sq_nonneg ‖w-u‖)]

lemma quadratic_squared_increment {F : Row d × Row l → ℝ}
    (hμ : PolyMoments ν) (hF : WindowHCont 1 ν θ F) :
    QuadraticIncrement ν θ (fun w u t => |F (w,t)-F (u,θ)|^2) := by
  obtain ⟨_,r,hr,A,D,hD,hB,N,hNm,hN,hO⟩ := hF
  have hA : 0 ≤ A := (abs_nonneg _).trans (by simpa using hB 0 θ (by simpa using hr.le))
  have hSq : Envelope ν r (fun δ u => (D δ u)^2) := by
    obtain ⟨B,p,hBound⟩ := hD.bound
    refine ⟨hr,⟨B^2,p*2,?_⟩,?_,?_⟩
    · intro δ hδ hδr
      obtain ⟨hDm,hP⟩ := hBound δ hδ hδr
      refine ⟨hDm.pow_const _,fun u => ⟨sq_nonneg _,?_⟩⟩
      have hh := pow_le_pow_left₀ (hP u).1 (hP u).2 2
      simpa only [mul_pow,← pow_mul] using hh
    · intro δ hδ hδr
      obtain ⟨hDm,hP⟩ := hBound δ hδ hδr
      refine ((hμ (p*2)).const_mul (B^2)).mono' (hDm.pow_const 2).aestronglyMeasurable
        (ae_of_all _ fun u => ?_)
      rw [Real.norm_of_nonneg (sq_nonneg _)]
      simpa only [mul_pow,← pow_mul] using pow_le_pow_left₀ (hP u).1 (hP u).2 2
    · simpa only [Real.rpow_two] using envelope_rpow hμ hD 2 (by norm_num)
  refine ⟨r,6*A^2,by positivity,fun δ u => (D δ u)^2,hSq,?_,N,hNm,hN,?_⟩
  · intro u w t ht
    have h₀ := (abs_sub (F (w,t)) (F (u,θ))).trans (add_le_add (hB w t ht) (hB u θ (by simpa using hr.le)))
    have ht' : ‖w‖ ≤ ‖u‖+‖w-u‖ := by
      have h := norm_add_le (w-u) u
      rwa [sub_add_cancel,add_comm] at h
    have hb : |F (w,t)-F (u,θ)| ≤ A*(2*(1+‖u‖)+‖w-u‖) := by
      have h := mul_le_mul_of_nonneg_left ht' hA
      nlinarith
    refine (pow_le_pow_left₀ (abs_nonneg _) hb 2).trans ?_
    nlinarith [mul_nonneg (sq_nonneg A) (sq_nonneg ((1+‖u‖)-‖w-u‖)),
      mul_nonneg (sq_nonneg A) (sq_nonneg ‖w-u‖)]
  · intro δ hδ hδr u hu w t hw ht
    exact pow_le_pow_left₀ (abs_nonneg _) (hO δ hδ hδr u hu w t hw ht) 2

/-- Abstract active-window transfer for quadratic H-cont tests with an L² row coupling. -/
lemma rankfree_increment_transfer (hD : WindowRateAlgebra D₀)
    (hFrozen : ∀ g : Row d → ℝ, Measurable g → PolyBounded g → ∀ δ > (0 : ℝ),
      D₀.rate fun z => S.P z (R z ∩ {w | δ ≤
        |avg (fun i => g (S.row z i w)) - ∫ u, g u ∂ν|}))
    (hNull : ∀ N : Set (Row d), MeasurableSet N → ν N = 0 →
      D₀.rate fun z => S.P z (R z ∩ ⋃ i : Fin (S.size z), (S.row z i) ⁻¹' N))
    (hscalar : ∀ δ > (0 : ℝ), D₀.rate fun z => S.P z (R z ∩ {w | δ < ‖S.param z w-θ‖}))
    (V : ∀ z, Fin (S.size z) → S.Ω z → Row d)
    (hV : ∀ ε > (0 : ℝ), D₀.rate fun z => S.P z (R z ∩ {w |
      ε ≤ avg (fun i => ‖V z i w-S.row z i w‖^2)}))
    {Δ : Row d → Row d → Row l → ℝ} (hΔ : QuadraticIncrement ν θ Δ) {ε : ℝ} (hε : 0 < ε) :
    D₀.rate fun z => S.P z (R z ∩ {w | ε ≤ avg fun i =>
      Δ (V z i w) (S.row z i w) (S.param z w)}) := by
  obtain ⟨r₀,A,hA,D,hEnv,hG,N,hNm,hN,hO⟩ := hΔ
  obtain ⟨B,p,hD'⟩ := hEnv.bound
  have hpos : ∀ᶠ r : ℝ in 𝓝[Set.Ioi 0] 0, 0 < r := self_mem_nhdsWithin
  have hle : ∀ᶠ r : ℝ in 𝓝[Set.Ioi 0] 0, r ≤ r₀ := nhdsWithin_le_nhds (Iic_mem_nhds hEnv.positive)
  obtain ⟨r,⟨hr,hrr⟩,hm⟩ := ((hpos.and hle).and
    ((tendsto_order.1 hEnv.vanishes).2 (ε/8) (by positivity))).exists
  let H (u : Row d) := (1+‖u‖)^4
  let B₀ := 1+|∫ u, H u ∂ν|
  let η := ε/(8*(1+A)*B₀)
  have hB₀ : 0 < B₀ := by dsimp [B₀]; positivity
  have hη : 0 < η := by dsimp [η]; positivity
  let K₀ := A+A/(r^2*η)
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
  have hSub : R z ∩ {w | ε ≤ avg fun i => Δ (V z i w) (S.row z i w) (S.param z w)} ⊆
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
    have hp (i : Fin (S.size z)) : Δ (V z i w) (S.row z i w) (S.param z w) ≤
        D r (S.row z i w)+(A)*η*H (S.row z i w)+K₀*‖V z i w-S.row z i w‖^2 :=
      quadratic_increment_estimate hA hr hη _ _ ((hD' r hr hrr).2 _).1
        (hG _ _ _ (ht.trans hrr)) (fun hi => hO r hr hrr _ (hu i) _ _ hi ht)
    have hAv : avg (fun i => Δ (V z i w) (S.row z i w) (S.param z w)) ≤
        avg (fun i => D r (S.row z i w))+(A)*η*avg (fun i => H (S.row z i w))+
          K₀*avg (fun i => ‖V z i w-S.row z i w‖^2) := by
      unfold avg
      rw [← winAvg_const_mul_window,← winAvg_const_mul_window,← winAvg_add_window,← winAvg_add_window]
      exact winAvg_mono _ fun i _ => hp i
    have he : (A)*η*avg (fun i => H (S.row z i w)) ≤ ε/8 := by
      refine (mul_le_mul_of_nonneg_left hHsmall (by positivity)).trans ?_
      dsimp only [η]
      field_simp [(show 0 < 1+A by positivity).ne',hB₀.ne']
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

/-- Quadratic H-cont tests use the common displacement transfer. -/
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
      |F (V z i w,S.param z w)-F (S.row z i w,θ)|}) :=
  rankfree_increment_transfer hD hFrozen hNull hscalar V hV (quadratic_abs_increment hF) hε

end TensorEngine.BorelFeedback.VarDim
