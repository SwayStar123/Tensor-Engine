/- The gradient of a sum of per-token losses below a certified cut.
   Independent randomness and the pre-cut environment are in θ, never in a
   function chosen after seeing W. No gradient independence is assumed. -/
import TensorEngine.Proofs.Core.Token
import TensorEngine.Proofs.Core.TokenBand
import TensorEngine.Proofs.TransposeBounds
import Mathlib.Analysis.Calculus.Deriv.Add

namespace TensorEngine.Core.Token

open Term MeasureTheory Cert.Spectral
noncomputable section

abbrev Panel (Q m : ℕ) := Fin Q → Fin m → ℝ

/-- At fixed exogenous data: values before the use, all other parameters
    and buffers, the token layout, the representation of one product row
    in the graph and the per-entry losses (targets included). -/
structure Model (Q m : ℕ) where
  pre : Values
  env : Op → Env ℝ
  token : Fin Q → Slot
  idx : Slot → Fin Q
  layout : Function.LeftInverse idx token
  read : (Fin m → ℝ) → List ℕ → ℝ
  cost : Op → Fin Q → (List ℕ → ℝ) → ℝ

variable {Q m n : ℕ} (a : Model Q m)

def Model.insert (s : Op) (z : Panel Q m) : Values :=
  Function.update a.pre s.out fun
    | b :: p :: ks => a.read (z (a.idx (b,p))) ks
    | _ => 0

def Model.term (s : Op) (tail : List Op) (z : Panel Q m) (q : Fin Q) : ℝ :=
  let v := run a.env tail (a.insert s z)
  (((s :: tail).filter (·.loss)).map fun o =>
    a.cost o q fun ks => v o.out ((a.token q).1 :: (a.token q).2 :: ks)).sum

def Model.total (s : Op) (tail : List Op) (z : Panel Q m) : ℝ :=
  ∑ q, a.term s tail z q

def shift (z : Panel Q m) (q : Fin Q) (i : Fin m) (u : ℝ) : Panel Q m :=
  fun k j => if k = q ∧ j = i then z k j + u else z k j

/-- The actual partial derivative with respect to entry (q,i) of the
    matrix output, not a purported function of just that row. -/
def Model.signal (s : Op) (tail : List Op) (z : Panel Q m) (q : Fin Q) (i : Fin m) : ℝ :=
  deriv (fun u => a.total s tail (shift z q i u)) 0

private lemma term_eq (s : Op) {tail : List Op} (ht : ∀ o ∈ tail, localOp o = true)
    {z z' : Panel Q m} {q : Fin Q} (he : z q = z' q) :
    a.term s tail z q = a.term s tail z' q := by
  have hh : Here (a.token q) (a.insert s z) (a.insert s z') := by
    intro x ks
    by_cases h : x = s.out
    · subst x
      simp only [Model.insert, Function.update_self, Prod.mk.eta, a.layout q, he]
    simp only [Model.insert, Function.update_of_ne h]
  have hv := run_here ht hh a.env
  exact congrArg List.sum (List.map_congr_left fun o _ => congrArg (a.cost o q) (funext fun ks => hv o.out ks))

/-- The other terms, including any number of residual branches, contribute
    only a constant to the univariate loss under a perturbation at q. -/
theorem signal_local (s : Op) {tail : List Op} (ht : ∀ o ∈ tail, localOp o = true)
    {z z' : Panel Q m} {q : Fin Q} (he : z q = z' q) :
    a.signal s tail z q = a.signal s tail z' q := by
  funext i
  let c := ∑ k, (a.term s tail z k - a.term s tail z' k)
  have heq : (fun u => a.total s tail (shift z q i u)) =
      (fun u => a.total s tail (shift z' q i u) + c) := by
    funext u
    apply sub_eq_iff_eq_add'.mp
    unfold Model.total
    rw [← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl
    intro k _
    by_cases hk : k = q
    · subst k
      have hq : shift z q i u q = shift z' q i u q := by funext j; simp [shift, he]
      rw [term_eq a s ht hq, term_eq a s ht he]
      simp
    rw [term_eq a s ht (show shift z q i u k = z k by funext j; simp [shift, hk]),
      term_eq a s ht (show shift z' q i u k = z' k by funext j; simp [shift, hk])]
  unfold Model.signal
  rw [heq, deriv_add_const]

variable {Θ : Type} [MeasurableSpace Θ] (ν : Measure Θ) [IsProbabilityMeasure ν]
    (h : Fin Q → Θ → Fin n → ℝ) (P : Θ → Model Q m) (s : Op) (tail : List Op)

def productRows (w : Fin m → Fin n → ℝ) (θ : Θ) : Panel Q m :=
  fun q i => ∑ j, w i j * h q θ j

def PullMeasurable : Prop :=
  Measurable (fun x : Panel Q m × Θ => (P x.2).signal s tail x.1)

def bad (ε : ℝ) : Set ((Fin m → Fin n → ℝ) × Θ) :=
  {p | ∃ q, let g := (P p.2).signal s tail (productRows h p.1 p.2) q
    ¬ ((1 - ε) * n * ∑ i, g i ^ 2 ≤ ∑ j, (∑ i, p.1 i j * g i) ^ 2 ∧
       ∑ j, (∑ i, p.1 i j * g i) ^ 2 ≤ (1 + ε + (1 + ε) * (m / (n:ℝ))) * n * ∑ i, g i ^ 2)}

omit [MeasurableSpace Θ] in
/-- Translate the good event to the scaled transpose actually used. The
    middle reference equals k² times fan-out times the signal mean square;
    k absorbs both the gain and the entry standard deviation. -/
theorem linearT_scale {ε : ℝ} {w : Fin m → Fin n → ℝ} {θ : Θ}
    (good : (w,θ) ∉ bad h P s tail ε) (q : Fin Q) (k : ℝ) :
    let g := (P θ).signal s tail (productRows h w θ) q
    (1 - ε) * n * (k^2 * ∑ i, g i ^ 2) ≤ ∑ j, Ops.linearT k w g j ^ 2 ∧
    ∑ j, Ops.linearT k w g j ^ 2 ≤ (1 + ε + (1 + ε) * (m / (n:ℝ))) * n * (k^2 * ∑ i, g i ^ 2) := by
  intro g
  simp only [bad, Set.mem_ofPred_eq, not_exists, not_not] at good
  obtain ⟨hl,hu⟩ := good q
  have he : ∑ j, Ops.linearT k w g j ^ 2 = (∑ j, (∑ i, w i j * g i) ^ 2) * k^2 := by
    simp_rw [Ops.linearT_apply, mul_pow, ← Finset.sum_mul]
    congr 1
    exact Finset.sum_congr rfl fun j _ => by simp [mul_comm]
  rw [he]
  constructor
  · exact le_trans (le_of_eq (by unfold g; ring)) (mul_le_mul_of_nonneg_right hl (sq_nonneg k))
  · exact le_trans (mul_le_mul_of_nonneg_right hu (sq_nonneg k)) (le_of_eq (by unfold g; ring))

/-- Instantiate the any-token theorem on the loss gradient of the suffix.
    Replicating one row supplies a measurable F even if the tokens of the
    original panel have arbitrarily dependent inputs. -/
theorem signal_band (ht : ∀ o ∈ tail, localOp o = true)
    (hh : ∀ q, Measurable (h q)) (hm : PullMeasurable P s tail) {u ε : ℝ}
    (hw : Window n m u ε) :
    ((Limits.weightLaw m n).prod ν) (bad h P s tail ε) ≤ ENNReal.ofReal (3 * Q * Real.exp (-u)) := by
  let F := fun (q : Fin Q) (v : Fin m → ℝ) (θ : Θ) => (P θ).signal s tail (fun _ => v) q
  have hF (q : Fin Q) : Measurable (Function.uncurry (F q)) := by
    have hc : Measurable (fun x : (Fin m → ℝ) × Θ => ((fun _ : Fin Q => x.1), x.2)) :=
      (Measurable.of_eval (fun _ => measurable_fst)).prodMk measurable_snd
    exact (measurable_pi_apply q).comp ((show Measurable _ from hm).comp hc)
  have he (θ : Θ) (w : Fin m → Fin n → ℝ) (q : Fin Q) :
      (P θ).signal s tail (productRows h w θ) q = F q (fun i => ∑ j, w i j * h q θ j) θ :=
    signal_local (P θ) s ht (z' := fun _ => productRows h w θ q) rfl
  unfold bad
  simp only [he]
  exact per_token_step0_backward_any_token_count_holds ν h hh F hF hw.pos hw.low hw.high hw.out

end
end TensorEngine.Core.Token
