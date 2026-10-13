/- The hypotheses of the scaled one-step bound hold with probability -> 1 at the program's Gaussian arrays: the operator-norm
   event (failure <= L (81 e^-8)^n) and the embedding's scale nrm u >= m for every m < |s0| (`preInit_ms_limit` at l = 0:
   ms(u) -> s0²). So the condition `rho + 8 S A |gamma| <= nrm u` of `oneStep_uniform_embed` is not vacuous: it holds with
   probability -> 1 whenever s0 > rho + 8 S A |gamma|, jointly with the operator-norm event. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.PreNormLimit.InitLimit
import TensorEngine.Proofs.PreNormLimit.OneStepScaled
import TensorEngine.Proofs.PreNormLimit.Witness

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs.PreNorm

open TensorEngine.Programs TensorEngine.Programs.GenX

/-- The embedding vector u = g^0 of the program's arrays has root mean square >= m with probability -> 1 for every
    0 <= m < |s0| (act Lipschitz, ε > 0, L >= 1; the T = 0 init program). -/
theorem embed_scale_tendsto (act : ℝ → ℝ) (c γ s0 σv ε : ℝ) (L : ℕ) (hε : 0 < ε) (ha : Lip act) (hL : 0 < L)
    {m : ℝ} (hm0 : 0 ≤ m) (hm : m < |s0|) :
    Tendsto (fun n => matsLaw (L + 3) n {Ws | ResNet.nrm
        (rState act (fun _ => (0 : ℝ)) (fun _ => (0 : ℝ)) (NormNet.sN ε) ε c 0 0 0 γ s0 σv L 0 Ws 0).1 < m}) atTop (𝓝 0) := by
  have hζ : 0 < s0 ^ 2 - m ^ 2 := by
    have : m ^ 2 < s0 ^ 2 := by
      rw [← sq_abs s0]
      exact pow_lt_pow_left₀ hm hm0 (by norm_num)
    linarith
  have h := preInit_ms_limit act c γ s0 σv ε L hε ha hL (s0 ^ 2 - m ^ 2) hζ
  have hp : preQ act ε γ s0 c 0 = s0 ^ 2 := rfl
  rw [hp] at h
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds h (fun _ => zero_le) (fun n => ?_)
  refine measure_mono fun Ws hWs => ?_
  simp only [Set.mem_setOf_eq] at hWs ⊢
  have hnrm : ResNet.nrm (rState act (fun _ => (0 : ℝ)) (fun _ => (0 : ℝ)) (NormNet.sN ε) ε c 0 0 0 γ s0 σv L 0 Ws 0).1
      = Real.sqrt (Ops.meanSquare n (netX act ε γ c
        (rState act (fun _ => (0 : ℝ)) (fun _ => (0 : ℝ)) (NormNet.sN ε) ε c 0 0 0 γ s0 σv L 0 Ws 0).2.1
        (rState act (fun _ => (0 : ℝ)) (fun _ => (0 : ℝ)) (NormNet.sN ε) ε c 0 0 0 γ s0 σv L 0 Ws 0).1 0)) := by
    unfold ResNet.nrm
    rw [Ops.meanSquare_eq]
    rfl
  rw [hnrm] at hWs
  set ms := Ops.meanSquare n (netX act ε γ c
        (rState act (fun _ => (0 : ℝ)) (fun _ => (0 : ℝ)) (NormNet.sN ε) ε c 0 0 0 γ s0 σv L 0 Ws 0).2.1
        (rState act (fun _ => (0 : ℝ)) (fun _ => (0 : ℝ)) (NormNet.sN ε) ε c 0 0 0 γ s0 σv L 0 Ws 0).1 0) with hms
  have h0 : 0 ≤ ms := by
    rw [hms, Ops.meanSquare_eq]
    exact div_nonneg (Finset.sum_nonneg fun i _ => sq_nonneg _) (Nat.cast_nonneg n)
  have hlt : ms < m ^ 2 := by
    have := (Real.sqrt_lt' (by
      rcases hm0.eq_or_lt with h | h
      · subst h
        exact absurd hWs (not_lt.2 (Real.sqrt_nonneg _))
      · exact h)).1 hWs
    exact this
  rw [le_abs]
  right
  linarith

/-- **The scaled one-step hypotheses hold with probability -> 1**: for L >= 1, ε > 0, act Lipschitz and 0 <= m < |s0|, the
    program's arrays have ‖W_l/√n‖ <= 8 for all l < L and nrm u >= m except with probability -> 0. -/
theorem scaled_event_tendsto (act : ℝ → ℝ) (c γ s0 σv ε : ℝ) (L : ℕ) (hε : 0 < ε) (ha : Lip act) (hL : 0 < L)
    {m : ℝ} (hm0 : 0 ≤ m) (hm : m < |s0|) :
    Tendsto (fun n => matsLaw (L + 3) n {Ws | ¬ ((∀ l, l < L → Stab.OpNormLe
        (fun i j => rW0 L Ws l i j / Real.sqrt n) 8) ∧ m ≤ ResNet.nrm
        (rState act (fun _ => (0 : ℝ)) (fun _ => (0 : ℝ)) (NormNet.sN ε) ε c 0 0 0 γ s0 σv L 0 Ws 0).1)}) atTop (𝓝 0) := by
  have h1 := blocks_opNorm_tendsto L
  have h2 := embed_scale_tendsto act c γ s0 σv ε L hε ha hL hm0 hm
  have h3 := h1.add h2
  rw [add_zero] at h3
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds h3 (fun _ => zero_le) (fun n => ?_)
  refine (measure_mono fun Ws hWs => ?_).trans (measure_union_le _ _)
  simp only [Set.mem_setOf_eq, not_and_or, not_forall, not_le] at hWs ⊢
  rcases hWs with h | h
  · left
    obtain ⟨l, hl, hbad⟩ := h
    exact ⟨l, hl, hbad⟩
  · right
    exact h

/-- **The hypothesis-form condition holds with probability -> 1 at fixed depth.** For act Lipschitz, ε > 0 and every
    0 <= ρ < |s0|: with probability -> 1 as n -> ∞ the program's arrays have ‖W_l/√n‖ <= 8 and nrm (x^0_l) >= ρ for ALL l < L
    (ms(x_l) -> q_l >= s0², `preInit_ms_limit`, `sq_le_preQ`; any depth L, any c, γ). -/
theorem base_scale_tendsto (act : ℝ → ℝ) (c γ s0 σv ε : ℝ) (L : ℕ) (hε : 0 < ε) (ha : Lip act)
    {ρ : ℝ} (hρ0 : 0 ≤ ρ) (hρ : ρ < |s0|) :
    Tendsto (fun n => matsLaw (L + 3) n {Ws | ¬ ((∀ l, l < L → Stab.OpNormLe
        (fun i j => rW0 L Ws l i j / Real.sqrt n) 8) ∧ ∀ l, l < L → ρ ≤ ResNet.nrm
        (netX act ε γ c (rState act (fun _ => (0 : ℝ)) (fun _ => (0 : ℝ)) (NormNet.sN ε) ε c 0 0 0 γ s0 σv L 0 Ws 0).2.1
          (rState act (fun _ => (0 : ℝ)) (fun _ => (0 : ℝ)) (NormNet.sN ε) ε c 0 0 0 γ s0 σv L 0 Ws 0).1 l))}) atTop
      (𝓝 0) := by
  have hζ : 0 < s0 ^ 2 - ρ ^ 2 := by
    have : ρ ^ 2 < s0 ^ 2 := by
      rw [← sq_abs s0]
      exact pow_lt_pow_left₀ hρ hρ0 (by norm_num)
    linarith
  have hl : ∀ l : Fin L, Tendsto (fun n => matsLaw (L + 3) n {Ws | ResNet.nrm
      (netX act ε γ c (rState act (fun _ => (0 : ℝ)) (fun _ => (0 : ℝ)) (NormNet.sN ε) ε c 0 0 0 γ s0 σv L 0 Ws 0).2.1
        (rState act (fun _ => (0 : ℝ)) (fun _ => (0 : ℝ)) (NormNet.sN ε) ε c 0 0 0 γ s0 σv L 0 Ws 0).1 l) < ρ})
      atTop (𝓝 0) := by
    intro l
    have h := preInit_ms_limit act c γ s0 σv ε L hε ha l.isLt (s0 ^ 2 - ρ ^ 2) hζ
    refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds h (fun _ => zero_le) (fun n => ?_)
    refine measure_mono fun Ws hWs => ?_
    simp only [Set.mem_setOf_eq] at hWs ⊢
    set x := netX act ε γ c (rState act (fun _ => (0 : ℝ)) (fun _ => (0 : ℝ)) (NormNet.sN ε) ε c 0 0 0 γ s0 σv L 0 Ws 0).2.1
        (rState act (fun _ => (0 : ℝ)) (fun _ => (0 : ℝ)) (NormNet.sN ε) ε c 0 0 0 γ s0 σv L 0 Ws 0).1 l with hx
    have hnrm : ResNet.nrm x = Real.sqrt (Ops.meanSquare n x) := by
      unfold ResNet.nrm
      rw [Ops.meanSquare_eq]
      rfl
    rw [hnrm] at hWs
    have hlt : Ops.meanSquare n x < ρ ^ 2 := by
      have hρpos : 0 < ρ := by
        rcases hρ0.eq_or_lt with h0 | h0
        · subst h0
          exact absurd hWs (not_lt.2 (Real.sqrt_nonneg _))
        · exact h0
      exact (Real.sqrt_lt' hρpos).1 hWs
    have hq := sq_le_preQ act ε γ s0 c l
    rw [le_abs]
    right
    linarith
  have hsum := tendsto_finset_sum (Finset.univ : Finset (Fin L)) (fun l _ => hl l)
  simp only [Finset.sum_const_zero] at hsum
  have h3 := (blocks_opNorm_tendsto L).add hsum
  rw [add_zero] at h3
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds h3 (fun _ => zero_le) (fun n => ?_)
  refine (measure_mono fun Ws hWs => ?_).trans ((measure_union_le _ _).trans (add_le_add le_rfl
    (measure_iUnion_fintype_le _ _)))
  simp only [Set.mem_setOf_eq, not_and_or, not_forall, not_le, Set.mem_union, Set.mem_iUnion] at hWs ⊢
  rcases hWs with h | h
  · left
    obtain ⟨l, hl', hbad⟩ := h
    exact ⟨l, hl', hbad⟩
  · right
    obtain ⟨l, hl', hbad⟩ := h
    exact ⟨⟨l, hl'⟩, hbad⟩

end TensorEngine.Programs.PreNorm
