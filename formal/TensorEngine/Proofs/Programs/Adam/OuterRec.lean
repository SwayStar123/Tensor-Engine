/- Limit outer functions by recursion over an event index: a family indexed by events (o, t), encoded by an
   index `ev` with a decode `dec`, defined entry by entry from a form Φ of the family whose earlier events are
   already defined (`EventRec.star`). It is a fixed point of Φ when Φ is causal (`star_fix`) and Lipschitz when Φ
   preserves Lipschitz families (`star_pl`). The pair (F, G) of the Adam programs is the instance with events 2t,
   2t + 1 (`AdamMlp.recF`, `recG`); used by `AdamMlp`, `NormAdamExec` and `AttentionAdam`. -/
import TensorEngine.Proofs.Programs.Adam.IdealPL

noncomputable section

namespace TensorEngine.Programs.EventRec

open Limits

/-- Families of event functions: event (o, t) reads a history in ℝ^(n t). -/
abbrev Fam (ι : Type) (n : ℕ → ℕ) : Type := ι → (t : ℕ) → (Fin (n t) → ℝ) → ℝ

/-- Extend a history by zeros. -/
def extV {m : ℕ} (a : Fin m → ℝ) : ℕ → ℝ := fun k => if h : k < m then a ⟨k, h⟩ else 0

lemma extV_apply {m : ℕ} (a : Fin m → ℝ) : (fun k : Fin m => extV a k) = a := by
  funext k
  simp [extV, k.isLt]

variable {ι : Type} (n : ℕ → ℕ) (ev : ι → ℕ → ℕ) (dec : ℕ → Option (ι × ℕ)) (Φ : Fam ι n → Fam ι n)

/-- Read a family from a sequence over the event indices. -/
def famOf (O : ℕ → (ℕ → ℝ) → ℝ) : Fam ι n := fun o t a => O (ev o t) (extV a)

/-- The recursion: event e from Φ of the family whose earlier events are already defined. -/
def evRec (e : ℕ) (h : ℕ → ℝ) : ℝ :=
  match dec e with
  | some (o, t) => Φ (famOf n ev fun e' => if _he : e' < e then evRec e' else fun _ => 0) o t (fun k => h k)
  | none => 0
termination_by e
decreasing_by exact _he

/-- The truncation of the recursion below e. -/
def trunc (e : ℕ) : ℕ → (ℕ → ℝ) → ℝ := fun e' => if e' < e then evRec n ev dec Φ e' else fun _ => 0

/-- The constructed family. -/
def star : Fam ι n := famOf n ev (evRec n ev dec Φ)

lemma famOf_trunc (e : ℕ) (o : ι) (t : ℕ) :
    famOf n ev (trunc n ev dec Φ e) o t = if ev o t < e then star n ev dec Φ o t else fun _ => 0 := by
  funext a
  unfold star famOf trunc
  split_ifs <;> rfl

variable (hdec : ∀ o t, dec (ev o t) = some (o, t))
include hdec

lemma star_eq (o : ι) (t : ℕ) : star n ev dec Φ o t = Φ (famOf n ev (trunc n ev dec Φ (ev o t))) o t := by
  funext a
  show evRec n ev dec Φ (ev o t) (extV a) = _
  rw [evRec]
  simp only [hdec, dite_eq_ite, extV_apply]
  rfl

/-- **The constructed family is a fixed point of a causal form.** -/
theorem star_fix (hΦ : ∀ F F' o t, (∀ o' t', ev o' t' < ev o t → F o' t' = F' o' t') → Φ F o t = Φ F' o t)
    (o : ι) (t : ℕ) : star n ev dec Φ o t = Φ (star n ev dec Φ) o t := by
  rw [star_eq n ev dec Φ hdec]
  exact hΦ _ _ o t fun o' t' h => by rw [famOf_trunc]; simp only [h, ↓reduceIte]

/-- **The constructed family is Lipschitz** when the form of a Lipschitz family is. -/
theorem star_pl (hΦ : ∀ F : Fam ι n, (∀ o t, ∃ L, PseudoLipschitz (F o t) L 0) →
      ∀ o t, ∃ L, PseudoLipschitz (Φ F o t) L 0) (o : ι) (t : ℕ) :
    ∃ L, PseudoLipschitz (star n ev dec Φ o t) L 0 := by
  suffices key : ∀ e o t, ev o t = e → ∃ L, PseudoLipschitz (star n ev dec Φ o t) L 0 from key _ o t rfl
  intro e
  induction e using Nat.strong_induction_on with
  | _ e ih =>
  intro o t he
  rw [star_eq n ev dec Φ hdec, he]
  refine hΦ _ (fun o' t' => ?_) o t
  rw [famOf_trunc]
  split_ifs with h'
  · exact ih _ h' o' t' rfl
  · exact ⟨0, fun u u' => by simp⟩

end TensorEngine.Programs.EventRec

namespace TensorEngine.Programs.AdamMlp

open Limits EventRec

/-- The events of a pair (F, G): (true, t) is F t at index 2t, (false, t) is G t at index 2t + 1. -/
def pairEv (b : Bool) (t : ℕ) : ℕ := 2 * t + bif b then 0 else 1
def pairDec (q : ℕ) : Option (Bool × ℕ) := some (decide (q % 2 = 0), q / 2)

lemma pairDec_ev (b : Bool) (t : ℕ) : pairDec (pairEv b t) = some (b, t) := by
  cases b
  · show some (decide ((2 * t + 1) % 2 = 0), (2 * t + 1) / 2) = some (false, t)
    rw [decide_eq_false (by omega : ¬ (2 * t + 1) % 2 = 0), show (2 * t + 1) / 2 = t by omega]
  · show some (decide ((2 * t + 0) % 2 = 0), (2 * t + 0) / 2) = some (true, t)
    rw [decide_eq_true (by omega : (2 * t + 0) % 2 = 0), show (2 * t + 0) / 2 = t by omega]

variable (FF GG : OuterFns → OuterFns → OuterFns)

/-- The forms of a pair as one form of the event family. -/
def pairForm (F : Fam Bool fun t => t) : Fam Bool fun t => t :=
  fun b => bif b then FF (F true) (F false) else GG (F true) (F false)

def recF : OuterFns := star (fun t => t) pairEv pairDec (pairForm FF GG) true
def recG : OuterFns := star (fun t => t) pairEv pairDec (pairForm FF GG) false

/-- **The recursion is consistent** when the forms are causal: FF F G t reads F, G below t, GG F G t reads F up
    to t and G below t. -/
theorem rec_consistent
    (hFF : ∀ t (F G F' G' : OuterFns), (∀ t' < t, F t' = F' t') → (∀ t' < t, G t' = G' t') →
      FF F G t = FF F' G' t)
    (hGG : ∀ t (F G F' G' : OuterFns), (∀ t' ≤ t, F t' = F' t') → (∀ t' < t, G t' = G' t') →
      GG F G t = GG F' G' t) :
    (∀ t, recF FF GG t = FF (recF FF GG) (recG FF GG) t) ∧ (∀ t, recG FF GG t = GG (recF FF GG) (recG FF GG) t) := by
  have hfix := star_fix (fun t => t) pairEv pairDec (pairForm FF GG) pairDec_ev fun F F' b t h => by
    cases b
    · exact hGG t _ _ _ _ (fun t' ht => h true t' (by simp only [pairEv, Bool.cond_true, Bool.cond_false]; omega))
        (fun t' ht => h false t' (by simp only [pairEv, Bool.cond_false]; omega))
    · exact hFF t _ _ _ _ (fun t' ht => h true t' (by simp only [pairEv, Bool.cond_true]; omega))
        (fun t' ht => h false t' (by simp only [pairEv, Bool.cond_true, Bool.cond_false]; omega))
  exact ⟨hfix true, hfix false⟩

/-- **The recursion is Lipschitz** when the forms of a Lipschitz pair are. -/
theorem rec_outerPL (hFF : ∀ F G, OuterPL F → OuterPL G → OuterPL (FF F G))
    (hGG : ∀ F G, OuterPL F → OuterPL G → OuterPL (GG F G)) : OuterPL (recF FF GG) ∧ OuterPL (recG FF GG) := by
  have h := star_pl (fun t => t) pairEv pairDec (pairForm FF GG) pairDec_ev fun F hF b => by
    cases b
    · exact hGG _ _ (hF true) (hF false)
    · exact hFF _ _ (hF true) (hF false)
  exact ⟨h true, h false⟩

end TensorEngine.Programs.AdamMlp
