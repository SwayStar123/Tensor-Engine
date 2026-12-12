import TensorEngine.Proofs.BorelFeedback.VarDim.RankLaw
import TensorEngine.Proofs.BorelFeedback.VarDim.WindowTransfer

open Filter MeasureTheory
open scoped Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim.RankPath

open Programs Programs.Measurable

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ}
    {P : Program C M L} {I : Type} [TopologicalSpace I] {T : RankPath P K I} {a : I}

private lemma new_slot (hk : k ≤ K) (hr : LawSweep (T.law a k) a)
    (hc : T.PriorCoefficients a k) (j : Fin L) (hj : P.time j = k)
    (ih : ∀ i < j, ContinuousAt (fun b => (P.pop (T.scale b) k).θ i) a) :
    ContinuousAt (fun b => (P.pop (T.scale b) k).θ j) a := by
  subst k
  let θ (b : I) := (P.pop (T.scale b) (P.time j)).θ
  have he (b : I) := windowPopulation_instruction (P := P) (T.scale b) j rfl
  have hmap := (T.hyp a).1.2 j
  have hm := (T.hyp a).2.2 j
  cases hstep : P.scalar j with
  | map Φ =>
    rw [hstep] at hmap
    have hφ : ContinuousAt Φ (prior j (θ a)) := hmap.2
    have hc' : ContinuousAt (fun b => prior j (θ b)) a :=
      continuousAt_pi.2 fun i => ih (Fin.castLT i (i.isLt.trans j.isLt)) i.isLt
    have h (b : I) : θ b j = Φ (prior j (θ b)) := by simpa only [hstep] using he b
    change ContinuousAt (fun b => θ b j) a
    simp_rw [h]
    exact hφ.tendsto.comp hc'.tendsto
  | moment ψ =>
    rw [hstep] at hm
    let f := P.classTest (P.momentClass j) (momentTest j ψ)
    have hf : P.zeroOsc (T.scale a) f := hm
    let t (b : I) := scalarBefore j (θ b) (θ a)
    have ht : ContinuousAt t a := by
      refine continuousAt_pi.2 fun i => ?_
      by_cases hi : i < j
      · simpa only [t,scalarBefore,if_pos hi] using ih i hi
      · simp only [t,scalarBefore,if_neg hi]
        exact continuousAt_const
    have ht₀ : t a = θ a := by ext i; simp [t,scalarBefore]
    have h (b : I) : θ b j = ∫ u, f (u,t b) ∂(P.pop (T.scale b) (P.time j)).law := by
      have hb := he b
      rw [hstep] at hb
      simp only [f,Program.classTest,momentTest,t,prior_scalarBefore]
      exact hb
    change ContinuousAt (fun b => θ b j) a
    simp_rw [h]
    exact T.moving_integral a hk hr (fun b => hf.1.comp (measurable_id.prodMk measurable_const))
      (T.observable a hk hc ht ht₀ hf)

/-- The deterministic population recursion propagates continuity through every scalar block. -/
lemma ready (T : RankPath P K I) (a : I) (hk : k ≤ K) : T.Ready a k := by
  induction k with
  | zero =>
    exact ⟨⟨T.moments a hk,fun g _ _ => continuousAt_const⟩,
      fun j hj => (Nat.not_lt_zero _ hj).elim,continuousAt_const⟩
  | succ k ih =>
    have h := ih (Nat.le_of_succ_le hk)
    have hr := h.next_law hk
    have hc : T.PriorCoefficients a (k+1) := by
      intro j hj
      rcases Nat.lt_succ_iff_lt_or_eq.1 hj with hj | rfl
      · exact h.coeff j hj
      · exact h.coef hk
    refine ⟨hr,hc,continuousAt_pi.2 fun j => ?_⟩
    induction j using WellFoundedLT.induction with
    | ind j ih =>
      rcases lt_trichotomy (P.time j) (k+1) with hj | hj | hj
      · simp_rw [fun b => windowPopulation_earlier_slot (P := P) (T.scale b) j (Nat.le_of_lt_succ hj)]
        exact continuousAt_pi.1 h.theta j
      · exact new_slot hk hr hc j hj ih
      · simp_rw [fun b => windowPopulation_future_zero (P := P) (T.scale b) j hj]
        exact continuousAt_const

lemma limit (T : RankPath P K I) (a : I) (c : C) (f : Row K × Row L → ℝ)
    (hf : P.zeroOsc (T.scale a) (P.classTest c f)) :
    ContinuousAt (fun b => P.realLimit (T.scale b) c f) a := by
  have h := T.ready a (le_refl K)
  exact T.moving_integral a le_rfl h.rows
    (f := fun b u => P.classTest c f (u,(P.pop (T.scale b) K).θ))
    (fun b => hf.1.comp (measurable_id.prodMk measurable_const))
    (T.observable a le_rfl h.coeff h.theta rfl hf)

end TensorEngine.BorelFeedback.VarDim.RankPath
