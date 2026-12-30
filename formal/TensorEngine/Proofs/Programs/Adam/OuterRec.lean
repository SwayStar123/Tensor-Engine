/- Limit outer functions by recursion over an event index: a family indexed by events (o, t), encoded by an
   index `ev` with a decode `dec`, defined entry by entry from a form Φ of the family whose earlier events are
   already defined (`EventRec.star`). It is a fixed point of Φ when Φ is causal (`star_fix`) and Lipschitz when Φ
   preserves Lipschitz families (`star_pl`). The limit outer functions of every `AdamNet.Net` are the instance over its
   slot index (`AdamNet.Net.Ostar`). -/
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
