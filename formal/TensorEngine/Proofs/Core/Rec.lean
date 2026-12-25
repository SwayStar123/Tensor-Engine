/- A recurrence's whole run keeps what its init and one step keep.

   `states_graded` is the lemma the Degree recurrence case applies: `recur_states_sound` (`docs/research/
   multistate_rec.lean` on `origin/cl-design-multistate-rec`) is `states_graded` then `congrFun`
   (`states_graded_apply`), its `h0`, `hs`, `hx` discharged by that file's `recur_init`, `recur_step`, `recur_streams`. A state or stream with no degree is
   unconstrained, which is why the two runs take their own `x`, `x'`. `adam_graded` shows the hypotheses met by a real
   two-state step, `adam_misgraded` that a wrong grading fails, `adam_output_graded` the output case. `0 < c` is
   needed only there (`c` cancels in `m / √v`); integer degrees hold for every real `c`. Nothing applies the `_equivariant` forms yet.

   Shipped engine: verifies nothing today (a `recur` node evaluates to zero, `Core/TermEval.lean:363`). Python deleted
   by this file: 0. -/
import TensorEngine.Core.Rec
import Mathlib.Analysis.SpecialFunctions.Pow.Real

namespace TensorEngine.Core.Rec

/-- The induction: two runs stay related when their inits are, their inputs are, and one step keeps the relation. -/
theorem states_related {σ σ' ι ι' : Type} (R : σ → σ' → Prop) (Q : ι → ι' → Prop)
    (init : σ) (init' : σ') (step : ℕ → σ → ι → σ) (step' : ℕ → σ' → ι' → σ') (x : ℕ → ι) (x' : ℕ → ι')
    (h0 : R init init')
    (hs : ∀ t s s' u u', R s s' → Q u u' → R (step t s u) (step' t s' u'))
    (hx : ∀ t, Q (x t) (x' t)) :
    ∀ t, R (states init step x t) (states init' step' x' t) := by
  intro t
  induction t with
  | zero => exact h0
  | succ t ih =>
    show R (step t (states init step x t) (x t)) (step' t (states init' step' x' t) (x' t))
    exact hs t _ _ _ _ ih (hx t)

/-- The run commutes with an action when the init and one step do (`step'`, `init'`: the adjusted program). -/
theorem states_equivariant {σ ι : Type} (act : σ → σ) (actIn : ι → ι) (init init' : σ)
    (step step' : ℕ → σ → ι → σ) (x : ℕ → ι)
    (h0 : init = act init')
    (hs : ∀ t s u, step t (act s) (actIn u) = act (step' t s u)) :
    ∀ t, states init step (fun k => actIn (x k)) t = act (states init' step' x t) :=
  states_related (fun s s' => s = act s') (fun u u' => u = actIn u') init init' step step'
    (fun k => actIn (x k)) x h0
    (fun t s s' u u' hss hu => by
      subst hss hu
      exact hs t s' u')
    (fun _ => rfl)

/-- The output commutes with an action when the init, one step and one output do. -/
theorem output_equivariant {σ ι ο : Type} (act : σ → σ) (actIn : ι → ι) (actOut : ο → ο) (init init' : σ)
    (step step' : ℕ → σ → ι → σ) (out out' : ℕ → σ → ι → ο) (x : ℕ → ι)
    (h0 : init = act init')
    (hs : ∀ t s u, step t (act s) (actIn u) = act (step' t s u))
    (ho : ∀ t s u, out t (act s) (actIn u) = actOut (out' t s u)) :
    ∀ t, output init step out (fun k => actIn (x k)) t = actOut (output init' step' out' x t) := by
  intro t
  show out t (states init step (fun k => actIn (x k)) t) (actIn (x t)) = _
  rw [states_equivariant act actIn init init' step step' x h0 hs t]
  exact ho t _ _

/-- Each state with a degree `γ s` scales by `c ^ γ s` when the init, one step and the graded streams do. -/
theorem states_graded {S I V : Type} [SMul ℝ V] (γ : S → Option ℚ) (ω : I → Option ℚ) (c : ℝ)
    (init init' : S → V) (step step' : ℕ → (S → V) → (I → V) → S → V) (x x' : ℕ → I → V)
    (h0 : ∀ s d, γ s = some d → init s = c ^ (d : ℝ) • init' s)
    (hs : ∀ t (σ σ' : S → V) (u u' : I → V),
      (∀ s d, γ s = some d → σ s = c ^ (d : ℝ) • σ' s) →
      (∀ j d, ω j = some d → u j = c ^ (d : ℝ) • u' j) →
      ∀ s d, γ s = some d → step t σ u s = c ^ (d : ℝ) • step' t σ' u' s)
    (hx : ∀ t j d, ω j = some d → x t j = c ^ (d : ℝ) • x' t j) :
    ∀ t s d, γ s = some d → states init step x t s = c ^ (d : ℝ) • states init' step' x' t s :=
  states_related (fun (σ σ' : S → V) => ∀ s d, γ s = some d → σ s = c ^ (d : ℝ) • σ' s)
    (fun (u u' : I → V) => ∀ j d, ω j = some d → u j = c ^ (d : ℝ) • u' j) init init' step step' x x' h0 hs hx

/-- The graded output, of degree `δ` when one output step is. -/
theorem output_graded {S I V O : Type} [SMul ℝ V] [SMul ℝ O] (γ : S → Option ℚ) (ω : I → Option ℚ) (c : ℝ) (δ : ℚ)
    (init init' : S → V) (step step' : ℕ → (S → V) → (I → V) → S → V)
    (out out' : ℕ → (S → V) → (I → V) → O) (x x' : ℕ → I → V)
    (h0 : ∀ s d, γ s = some d → init s = c ^ (d : ℝ) • init' s)
    (hs : ∀ t (σ σ' : S → V) (u u' : I → V),
      (∀ s d, γ s = some d → σ s = c ^ (d : ℝ) • σ' s) →
      (∀ j d, ω j = some d → u j = c ^ (d : ℝ) • u' j) →
      ∀ s d, γ s = some d → step t σ u s = c ^ (d : ℝ) • step' t σ' u' s)
    (hx : ∀ t j d, ω j = some d → x t j = c ^ (d : ℝ) • x' t j)
    (ho : ∀ t (σ σ' : S → V) (u u' : I → V),
      (∀ s d, γ s = some d → σ s = c ^ (d : ℝ) • σ' s) →
      (∀ j d, ω j = some d → u j = c ^ (d : ℝ) • u' j) →
      out t σ u = c ^ (δ : ℝ) • out' t σ' u') :
    ∀ t, output init step out x t = c ^ (δ : ℝ) • output init' step' out' x' t := by
  intro t
  show out t (states init step x t) (x t) = c ^ (δ : ℝ) • out' t (states init' step' x' t) (x' t)
  exact ho t _ _ _ _ (states_graded γ ω c init init' step step' x x' h0 hs hx t) (hx t)

/-- `states_graded` on tensors (`V := P → ℝ`), pointwise: the shape `recur_states_sound` applies. -/
theorem states_graded_apply {S I P : Type} (γ : S → Option ℚ) (ω : I → Option ℚ) (c : ℝ)
    (init init' : S → P → ℝ) (step step' : ℕ → (S → P → ℝ) → (I → P → ℝ) → S → P → ℝ) (x x' : ℕ → I → P → ℝ)
    (h0 : ∀ s d, γ s = some d → init s = c ^ (d : ℝ) • init' s)
    (hs : ∀ t (σ σ' : S → P → ℝ) (u u' : I → P → ℝ),
      (∀ s d, γ s = some d → σ s = c ^ (d : ℝ) • σ' s) →
      (∀ j d, ω j = some d → u j = c ^ (d : ℝ) • u' j) →
      ∀ s d, γ s = some d → step t σ u s = c ^ (d : ℝ) • step' t σ' u' s)
    (hx : ∀ t j d, ω j = some d → x t j = c ^ (d : ℝ) • x' t j) :
    ∀ t s d, γ s = some d → ∀ p, states init step x t s p = c ^ (d : ℝ) * states init' step' x' t s p :=
  fun t s d hd p => congrFun (states_graded γ ω c init init' step step' x x' h0 hs hx t s d hd) p

/-- `output_graded` on tensors, pointwise. -/
theorem output_graded_apply {S I P Q : Type} (γ : S → Option ℚ) (ω : I → Option ℚ) (c : ℝ) (δ : ℚ)
    (init init' : S → P → ℝ) (step step' : ℕ → (S → P → ℝ) → (I → P → ℝ) → S → P → ℝ)
    (out out' : ℕ → (S → P → ℝ) → (I → P → ℝ) → Q → ℝ) (x x' : ℕ → I → P → ℝ)
    (h0 : ∀ s d, γ s = some d → init s = c ^ (d : ℝ) • init' s)
    (hs : ∀ t (σ σ' : S → P → ℝ) (u u' : I → P → ℝ),
      (∀ s d, γ s = some d → σ s = c ^ (d : ℝ) • σ' s) →
      (∀ j d, ω j = some d → u j = c ^ (d : ℝ) • u' j) →
      ∀ s d, γ s = some d → step t σ u s = c ^ (d : ℝ) • step' t σ' u' s)
    (hx : ∀ t j d, ω j = some d → x t j = c ^ (d : ℝ) • x' t j)
    (ho : ∀ t (σ σ' : S → P → ℝ) (u u' : I → P → ℝ),
      (∀ s d, γ s = some d → σ s = c ^ (d : ℝ) • σ' s) →
      (∀ j d, ω j = some d → u j = c ^ (d : ℝ) • u' j) →
      out t σ u = c ^ (δ : ℝ) • out' t σ' u') :
    ∀ t q, output init step out x t q = c ^ (δ : ℝ) * output init' step' out' x' t q :=
  fun t q => congrFun (output_graded γ ω c δ init init' step step' out out' x x' h0 hs hx ho t) q

/-- The two moments of an Adam-like step. -/
inductive AdamSlot
  | m
  | v

/-- `m' = β₁ m + (1-β₁) g`, `v' = β₂ v + (1-β₂) g²`, on the single stream `g`. -/
def adamStep {P : Type} (β₁ β₂ : ℝ) (_ : ℕ) (σ : AdamSlot → P → ℝ) (u : Unit → P → ℝ) : AdamSlot → P → ℝ
  | .m => fun p => β₁ * σ .m p + (1 - β₁) * u () p
  | .v => fun p => β₂ * σ .v p + (1 - β₂) * u () p ^ 2

/-- `m` has degree 1, `v` degree 2. -/
def adamGrade : AdamSlot → Option ℚ
  | .m => some 1
  | .v => some 2

/-- Witness: scaling the gradient by any real `c` scales `m` by `c` and `v` by `c ^ 2`, at every step. -/
theorem adam_graded {P : Type} (β₁ β₂ c : ℝ) (g : ℕ → P → ℝ) :
    ∀ t s d, adamGrade s = some d → ∀ p,
      states 0 (adamStep β₁ β₂) (fun t _ p => c * g t p) t s p =
        c ^ (d : ℝ) * states 0 (adamStep β₁ β₂) (fun t _ => g t) t s p := by
  refine states_graded_apply adamGrade (fun _ => some 1) c 0 0 _ _ _ _ ?_ ?_ ?_
  · intro s d _
    funext p
    simp
  · intro t σ σ' u u' hσ hu s d hd
    have hm := congrFun (hσ .m 1 rfl)
    have hv := congrFun (hσ .v 2 rfl)
    have hg := congrFun (hu () 1 rfl)
    cases s <;> cases hd <;> funext p <;>
      simp only [adamStep, Pi.smul_apply, smul_eq_mul, hm p, hv p, hg p] <;>
      norm_num <;> ring
  · intro t j d hd
    cases hd
    funext p
    simp

/-- Negative control: grading `v` at degree 1 fails (`c = 2`, `g = 1`, one step) unless `β₂ = 1`. -/
theorem adam_misgraded {β₁ β₂ : ℝ} (hβ : β₂ ≠ 1) :
    states (0 : AdamSlot → Unit → ℝ) (adamStep β₁ β₂) (fun _ _ _ => 2 * 1) 1 .v () ≠
      (2 : ℝ) ^ ((1 : ℚ) : ℝ) * states 0 (adamStep β₁ β₂) (fun _ _ _ => 1) 1 .v () := by
  have h : 1 - β₂ ≠ 0 := sub_ne_zero.mpr (Ne.symm hβ)
  simp only [states_succ, states_zero, adamStep, Pi.zero_apply]
  norm_num
  intro hc
  exact h (by linarith)

/-- Output witness: Adam's direction `m / √v` has degree 0 for every `c > 0`. -/
theorem adam_output_graded {P : Type} (β₁ β₂ : ℝ) {c : ℝ} (hc : 0 < c) (g : ℕ → P → ℝ) :
    ∀ t p, output 0 (adamStep β₁ β₂) (fun _ σ _ p => σ .m p / Real.sqrt (σ .v p)) (fun t _ p => c * g t p) t p =
      c ^ ((0 : ℚ) : ℝ) * output 0 (adamStep β₁ β₂) (fun _ σ _ p => σ .m p / Real.sqrt (σ .v p)) (fun t _ => g t) t p := by
  refine output_graded_apply adamGrade (fun _ => some 1) c 0 0 0 _ _ _ _ _ _ ?_ ?_ ?_ ?_
  · intro s d _
    funext p
    simp
  · intro t σ σ' u u' hσ hu s d hd
    have hm := congrFun (hσ .m 1 rfl)
    have hv := congrFun (hσ .v 2 rfl)
    have hg := congrFun (hu () 1 rfl)
    cases s <;> cases hd <;> funext p <;>
      simp only [adamStep, Pi.smul_apply, smul_eq_mul, hm p, hv p, hg p] <;>
      norm_num <;> ring
  · intro t j d hd
    cases hd
    funext p
    simp
  · intro t σ σ' u u' hσ _
    funext p
    have hm := congrFun (hσ .m 1 rfl) p
    have hv := congrFun (hσ .v 2 rfl) p
    simp only [Pi.smul_apply, smul_eq_mul] at hm hv
    rw [hm, hv, Real.sqrt_mul (by positivity), Real.sqrt_eq_iff_mul_self_eq_of_pos hc |>.mpr (by norm_num; ring)]
    norm_num
    rw [mul_div_mul_left _ _ hc.ne']

end TensorEngine.Core.Rec
