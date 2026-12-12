import TensorEngine.Proofs.BorelFeedback.VarDim.WindowEnvelope
import TensorEngine.Proofs.BorelFeedback.VarDim.ActiveWindow
import TensorEngine.Proofs.BorelFeedback.HybridTailEstimate

open Set Finset Filter MeasureTheory
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs.Measurable

variable {C : Type} [Fintype C] [Nonempty C] {L d e l : ℕ} {D₀ : WindowFamily C L}
  {ν : Measure (Row d)} {θ : Row l} {S : Sample D₀.Index d l} {R good : ∀ z, Set (S.Ω z)}

/-- The same transfer certificate for either the fixed or uniform profile rates. -/
structure FamilyTransferReady (T : (Row d → ℝ) → Prop) (S : Sample D₀.Index d l)
    (ν : Measure (Row d)) (θ : Row l) (R good : ∀ z, Set (S.Ω z)) : Prop where
  bad : D₀.rate fun z => S.P z (R z \ good z)
  ac : ∀ z, RestrictedAC (S.P z) ν (good z) (S.row z)
  frozen : ∀ g : Row d → ℝ, Measurable g → T g → ∀ η > 0,
    D₀.rate fun z => S.P z (R z ∩ {w | η ≤ |avg (fun i => g (S.row z i w)) - ∫ u, g u ∂ν|})

private lemma winAvg_add_family {n : ℕ} (r : ℕ) (g h : Fin n → ℝ) :
    winAvg r (fun i => g i + h i) = winAvg r g + winAvg r h := by
  simp only [winAvg,← mul_add,← sum_add_distrib]
  exact congrArg _ (sum_congr rfl fun i _ => by split_ifs <;> simp)

private lemma winAvg_const_mul_family {n : ℕ} (r : ℕ) (a : ℝ) (g : Fin n → ℝ) :
    winAvg r (fun i => a*g i) = a*winAvg r g := by
  simpa only [mul_comm a] using winAvg_mul_const r g a

/-- The singular block needs only vanishing averaged residual moments on the active window. -/
def DeadWindowRates (A : Row d →L[ℝ] Row e)
    (V : ∀ z, Fin (S.size z) → S.Ω z → Row e) : Prop :=
  ∀ q : ℕ, 0 < q → ∀ ε > (0 : ℝ), D₀.rate fun z => S.P z
    (R z ∩ {w | ε ≤ avg (fun i => ‖V z i w - A (S.row z i w)‖ ^ (2*q))})

/-- A common empirical H2(b) cutoff; restricted and dead branches can supply different residual bounds. -/
lemma hybrid_window_transfer_local (hD₀ : WindowRateAlgebra D₀)
    (h : FamilyTransferReady (D₀ := D₀) PolyBounded S ν θ R good)
    {A : Row d →L[ℝ] Row e} {V : ∀ z, Fin (S.size z) → S.Ω z → Row e}
    (hV : DeadWindowRates (D₀ := D₀) (S := S) (R := R) A V)
    {F : (Row d × Row e) × Row l → ℝ} (hF : H2b ν A θ F) {ε : ℝ} (hε : 0 < ε) :
    ∃ r > (0 : ℝ), D₀.rate fun z => S.P z (R z ∩ {w | ‖S.param z w - θ‖ ≤ r ∧ ε ≤
      |avg (fun i => F ((S.row z i w,V z i w),S.param z w)) -
        ∫ u, F ((u,A u),θ) ∂ν|}) := by
  obtain ⟨r₀,C,p,N,D,hOsc⟩ := hF
  have hC : 0 ≤ C := by
    have h := hOsc.growth 0 0 θ (by simpa using hOsc.envelope.positive.le)
    exact (abs_nonneg _).trans (by simpa using h)
  let g (u : Row d) := F ((u,A u),θ)
  let H (u : Row d) := (1+‖u‖)^(2*p)
  let B := 2*C*(2*(1+‖A‖))^p
  let q := p+1
  have hB : 0 ≤ B := by dsimp [B]; positivity
  have hgm : Measurable g :=
    hOsc.measurable.comp ((measurable_id.prodMk A.continuous.measurable).prodMk measurable_const)
  have hg : PolyBounded g := by
    refine ⟨C*(1+‖A‖)^p,p,fun u => (hOsc.growth u (A u) θ
      (by simpa using hOsc.envelope.positive.le)).trans ?_⟩
    have hu : 1+‖u‖+‖A u‖ ≤ (1+‖A‖)*(1+‖u‖) := by nlinarith [A.le_opNorm u,norm_nonneg A]
    exact (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) hu _) hC).trans_eq
      (by rw [mul_pow,mul_assoc])
  have hHm : Measurable H := (measurable_const.add measurable_id.norm).pow_const _
  have hH : PolyBounded H := ⟨1,2*p,fun u => by
    rw [one_mul]
    exact abs_of_nonneg (pow_nonneg (by positivity) _) |>.le⟩
  obtain ⟨A₀,p₀,hD⟩ := hOsc.envelope.bound
  obtain ⟨r,⟨hr,hrr⟩,hmean⟩ : ∃ r : ℝ, (0 < r ∧ r ≤ r₀) ∧ (∫ u, D r u ∂ν) < ε/8 := by
    have hp : ∀ᶠ r : ℝ in 𝓝[Set.Ioi 0] 0, 0 < r := self_mem_nhdsWithin
    have hle : ∀ᶠ r : ℝ in 𝓝[Set.Ioi 0] 0, r ≤ r₀ :=
      nhdsWithin_le_nhds (Iic_mem_nhds hOsc.envelope.positive)
    have hsmall := (tendsto_order.1 hOsc.envelope.vanishes).2 (ε/8) (by positivity)
    exact ((hp.and hle).and hsmall).exists
  have hDm := (hD r hr hrr).1
  have hDp : PolyBounded (D r) :=
    ⟨A₀,p₀,fun u => by rw [abs_of_nonneg ((hD r hr hrr).2 u).1]; exact ((hD r hr hrr).2 u).2⟩
  let η := ε / (8 * (1+B) * (1+|∫ u, H u ∂ν|))
  have hη : 0 < η := by dsimp [η]; positivity
  let U := B*(1+(r^(2*q))⁻¹+(r^(2*q)*η)⁻¹)
  have hU : 0 ≤ U := by dsimp [U]; positivity
  let τ := ε / (8*(1+U))
  have hτ : 0 < τ := by dsimp [τ]; positivity
  let S₀ z := R z \ good z
  let S₂ z := R z ∩ {w | ε/8 ≤ |avg (fun i => D r (S.row z i w)) - ∫ u, D r u ∂ν|}
  let S₃ z := R z ∩ {w | 1 ≤ |avg (fun i => H (S.row z i w)) - ∫ u, H u ∂ν|}
  let S₄ z := R z ∩ {w | τ ≤ avg (fun i => ‖V z i w - A (S.row z i w)‖^(2*q))}
  let S₅ z := R z ∩ {w | ε/2 ≤ |avg (fun i => g (S.row z i w)) - ∫ u, g u ∂ν|}
  let Z z := ⋃ i : Fin (S.size z), good z ∩ S.row z i ⁻¹' N
  have hZ (z : D₀.Index) : S.P z (Z z) = 0 :=
    measure_iUnion_null fun i => h.ac z N hOsc.nullMeas hOsc.null i
  refine ⟨r,hr,?_⟩
  apply hD₀.mono _ (hD₀.add (hD₀.add (hD₀.add (hD₀.add h.bad
      (h.frozen (D r) hDm hDp (ε/8) (by positivity)))
      (h.frozen H hHm hH 1 one_pos)) (hV q (Nat.succ_pos _) τ hτ))
      (h.frozen g hgm hg (ε/2) (by positivity)))
  intro z
  have hSub : R z ∩ {w | ‖S.param z w - θ‖ ≤ r ∧
      ε ≤ |avg (fun i => F ((S.row z i w,V z i w),S.param z w)) - ∫ u, g u ∂ν|}
      ⊆ ((((S₀ z ∪ S₂ z) ∪ S₃ z) ∪ S₄ z) ∪ S₅ z) ∪ Z z := by
    rintro w ⟨hwR,ht,hw⟩
    by_contra H'
    have hGood : w ∈ good z := by
      by_contra hno
      exact H' (Or.inl (Or.inl (Or.inl (Or.inl (Or.inl ⟨hwR,hno⟩)))))
    have hNull (i : Fin (S.size z)) : S.row z i w ∉ N := fun hno =>
      H' (Or.inr (mem_iUnion.2 ⟨i,hGood,hno⟩))
    have h₁ : |avg (fun i => D r (S.row z i w)) - ∫ u, D r u ∂ν| < ε/8 :=
      lt_of_not_ge fun hno => H' (Or.inl (Or.inl (Or.inl (Or.inl (Or.inr ⟨hwR,hno⟩)))))
    have h₂ : |avg (fun i => H (S.row z i w)) - ∫ u, H u ∂ν| < 1 :=
      lt_of_not_ge fun hno => H' (Or.inl (Or.inl (Or.inl (Or.inr ⟨hwR,hno⟩))))
    have h₃ : avg (fun i => ‖V z i w - A (S.row z i w)‖^(2*q)) < τ :=
      lt_of_not_ge fun hno => H' (Or.inl (Or.inl (Or.inr ⟨hwR,hno⟩)))
    have h₄ : |avg (fun i => g (S.row z i w)) - ∫ u, g u ∂ν| < ε/2 :=
      lt_of_not_ge fun hno => H' (Or.inl (Or.inr ⟨hwR,hno⟩))
    have hDsmall : avg (fun i => D r (S.row z i w)) < ε/4 := by
      linarith [le_abs_self (avg (fun i => D r (S.row z i w)) - ∫ u, D r u ∂ν)]
    have hHsmall : avg (fun i => H (S.row z i w)) ≤ 1+|∫ u, H u ∂ν| := by
      linarith [le_abs_self (avg (fun i => H (S.row z i w)) - ∫ u, H u ∂ν),le_abs_self (∫ u, H u ∂ν)]
    have hηsmall : B*η*avg (fun i => H (S.row z i w)) ≤ ε/8 := by
      refine (mul_le_mul_of_nonneg_left hHsmall (mul_nonneg hB hη.le)).trans ?_
      dsimp only [η]
      have hd : 0 < 1+|∫ u, H u ∂ν| := by positivity
      field_simp [hd.ne', (show 0 < 1+B by positivity).ne']
      nlinarith
    have hτsmall : U*avg (fun i => ‖V z i w - A (S.row z i w)‖^(2*q)) ≤ ε/8 := by
      refine (mul_le_mul_of_nonneg_left h₃.le hU).trans ?_
      dsimp only [τ]
      field_simp [(show 0 < 1+U by positivity).ne']
      nlinarith
    have hAv : |avg (fun i => F ((S.row z i w,V z i w),S.param z w)) -
        avg (fun i => g (S.row z i w))| ≤
        avg (fun i => D r (S.row z i w)) + B*η*avg (fun i => H (S.row z i w)) +
          U*avg (fun i => ‖V z i w - A (S.row z i w)‖^(2*q)) := by
      unfold avg
      rw [← winAvg_sub, ← winAvg_const_mul_family, ← winAvg_const_mul_family, ← winAvg_add_family, ← winAvg_add_family]
      exact (abs_winAvg_le _ _).trans (winAvg_mono _ fun i _ =>
        hybrid_tail_oscillation hOsc hC hr hrr hη _ (hNull i) _ _ ht)
    have hBig : ε ≤ |avg (fun i => F ((S.row z i w,V z i w),S.param z w)) - ∫ u, g u ∂ν| := hw
    linarith [abs_sub_le (avg (fun i => F ((S.row z i w,V z i w),S.param z w)))
      (avg (fun i => g (S.row z i w))) (∫ u, g u ∂ν)]
  calc
    _ ≤ S.P z (((((S₀ z ∪ S₂ z) ∪ S₃ z) ∪ S₄ z) ∪ S₅ z) ∪ Z z) := measure_mono hSub
    _ ≤ S.P z ((((S₀ z ∪ S₂ z) ∪ S₃ z) ∪ S₄ z) ∪ S₅ z) := by
      simpa only [hZ z,add_zero] using measure_union_le (μ := S.P z) ((((S₀ z ∪ S₂ z) ∪ S₃ z) ∪ S₄ z) ∪ S₅ z) (Z z)
    _ ≤ _ := (measure_union_le (μ := S.P z) _ _).trans (add_le_add ((measure_union_le (μ := S.P z) _ _).trans
      (add_le_add ((measure_union_le (μ := S.P z) _ _).trans (add_le_add (measure_union_le (μ := S.P z) _ _) le_rfl)) le_rfl)) le_rfl)

/-- Global transfer adds only the probability of missing the scalar cutoff. -/
lemma hybrid_window_transfer (hD₀ : WindowRateAlgebra D₀)
    (h : FamilyTransferReady (D₀ := D₀) PolyBounded S ν θ R good)
    (hscalar : ∀ δ > 0, D₀.rate fun z => S.P z (R z ∩ {w | δ < ‖S.param z w - θ‖}))
    {A : Row d →L[ℝ] Row e} {V : ∀ z, Fin (S.size z) → S.Ω z → Row e}
    (hV : DeadWindowRates (D₀ := D₀) (S := S) (R := R) A V)
    {F : (Row d × Row e) × Row l → ℝ} (hF : H2b ν A θ F) {ε : ℝ} (hε : 0 < ε) :
    D₀.rate fun z => S.P z (R z ∩ {w | ε ≤
      |avg (fun i => F ((S.row z i w,V z i w),S.param z w)) -
        ∫ u, F ((u,A u),θ) ∂ν|}) := by
  obtain ⟨r,hr,h⟩ := hybrid_window_transfer_local hD₀ h hV hF hε
  apply hD₀.mono _ (hD₀.add h (hscalar r hr))
  intro z
  refine (measure_mono ?_).trans (measure_union_le (μ := S.P z) _ _)
  rintro w ⟨hw,he⟩
  by_cases hh : ‖S.param z w - θ‖ ≤ r
  · exact Or.inl ⟨hw,hh,he⟩
  · exact Or.inr ⟨hw,lt_of_not_ge hh⟩

end TensorEngine.BorelFeedback.VarDim
