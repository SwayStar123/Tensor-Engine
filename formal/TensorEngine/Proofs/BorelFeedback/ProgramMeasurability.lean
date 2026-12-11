-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.Program

open MeasureTheory

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Programs.Measurable (measurable_winAvg)

variable {M L K : ℕ} {P : Program M L}

/-- A finite fold of jointly measurable updates is measurable in the experiment. -/
private lemma measurable_fin_fold {Ω α : Type*} [MeasurableSpace Ω] [MeasurableSpace α] (n : ℕ) :
    ∀ f : Fin n → Ω → α → α,
      (∀ i (x : Ω → α), Measurable x → Measurable (fun ω => f i ω (x ω))) →
        ∀ x : Ω → α, Measurable x → Measurable (fun ω => Fin.foldl n (fun s i => f i ω s) (x ω)) := by
  induction n with
  | zero =>
    intro f hf x hx
    simpa using hx
  | succ n ih =>
    intro f hf x hx
    simpa only [Fin.foldl_succ] using ih (fun i => f i.succ)
      (fun i => hf i.succ) (fun ω => f 0 ω (x ω)) (hf 0 x hx)

/-- The empirical scalar program is a finite Borel fold, including at a zero input width. -/
lemma measurable_evalScalars (h : Standing P K) (n k : ℕ) :
    Measurable (P.evalScalars (n := n) (k := k)) := by
  unfold Program.evalScalars
  apply measurable_fin_fold
  · intro j x hx
    split_ifs with hj
    · have hprior : Measurable (fun G => prior j (x G)) :=
        measurable_pi_iff.2 fun i => (measurable_pi_apply _).comp hx
      have hvalue : Measurable fun G =>
          match P.scalar j with
          | .map Φ => Φ (prior j (x G))
          | .moment ψ => avg fun i => ψ (GenX.restrRow hj (G i), prior j (x G)) := by
        have hs := h.scalar j
        generalize heq : P.scalar j = instr at hs ⊢
        cases instr with
        | map Φ => exact hs.1.comp hprior
        | moment ψ =>
          apply measurable_winAvg n
          intro i
          have hr : Measurable fun G : Fin n → Row k => GenX.restrRow hj (G i) :=
            measurable_pi_iff.2 fun a => (measurable_pi_apply _).comp (measurable_pi_apply i)
          exact hs.1.comp (hr.prodMk hprior)
      refine measurable_pi_iff.2 fun i => ?_
      by_cases hi : i = j
      · subst i
        simp only [Function.update_self]
        exact hvalue
      · simp only [Function.update_of_ne hi]
        exact (measurable_pi_apply i).comp hx
    · exact hx
  · exact measurable_const

/-- Each executed input line is Borel as a function of the whole row prefix. -/
lemma measurable_feedback_input (h : Standing P K) (n k : ℕ) (hk : k < K) :
    Measurable (P.X (n := n) k) := by
  refine measurable_pi_iff.2 fun i => (h.input k hk).comp ?_
  exact (measurable_pi_apply i).prodMk
    (measurable_pi_iff.2 fun j => (measurable_pi_apply j.val).comp (measurable_evalScalars h n k))

/-- Extend the finite executed program by zero inputs so GenX's global measurability API applies. -/
def clippedInput (P : Program M L) (K : ℕ) : GenX.InMap :=
  fun k G => if k < K then P.X k G else 0

lemma measurable_clippedInput (h : Standing P K) : GenX.Meas (clippedInput P K) := by
  intro n k
  change Measurable fun G : Fin n → Row k => if k < K then P.X k G else 0
  by_cases hk : k < K
  · simp only [hk, ite_true]
    exact measurable_feedback_input h n k hk
  · simp only [hk, ite_false]
    exact measurable_const

/-- Truncating instructions beyond the requested prefix does not change execution at that prefix. -/
lemma run_clippedInput (P : Program M L) (K n k : ℕ) (hk : k ≤ K) :
    GenX.gvarsT P.mat P.tr (clippedInput P K) n k = P.run n k := by
  unfold Program.run
  induction k with
  | zero => rfl
  | succ k ih =>
    have hk' : k < K := hk
    simp only [GenX.gvarsT, ih (Nat.le_of_lt hk'), GenX.xin, dite_eq_left le_rfl, clippedInput, hk', ite_true]

end TensorEngine.BorelFeedback
