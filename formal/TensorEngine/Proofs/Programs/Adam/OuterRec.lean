/- A consistent pair of limit outer functions by recursion over the events, for any program whose forward and
   transposed limit forms FF, GG (`OuterFns → OuterFns → OuterFns`) are causal: FF F G t reads F, G below t, GG F G t
   reads F up to t and G below t. Entry 2t of the recursion is F t, entry 2t + 1 is G t (`recF`, `recG`); each is
   the form of the pair whose earlier entries are already defined. Used by `AdamMlp` and `NormAdamExec`. -/
import TensorEngine.Proofs.Programs.Adam.IdealPL

noncomputable section

namespace TensorEngine.Programs.AdamMlp

open Limits

/-- Extend a history by zeros. -/
def extV {t : ℕ} (a : Fin t → ℝ) : ℕ → ℝ := fun r => if h : r < t then a ⟨r, h⟩ else 0

/-- Read a pair from a sequence O of outer functions (index 2t: F t, index 2t + 1: G t). -/
def pairF (O : ℕ → (ℕ → ℝ) → ℝ) : OuterFns := fun t a => O (2 * t) (extV a)
def pairG (O : ℕ → (ℕ → ℝ) → ℝ) : OuterFns := fun t b => O (2 * t + 1) (extV b)

lemma extV_apply {t : ℕ} (a : Fin t → ℝ) : (fun r : Fin t => extV a r) = a := by
  funext r; unfold extV; rw [dif_pos r.isLt]

lemma zero_pl {t : ℕ} : ∃ L, PseudoLipschitz (fun _ : Fin t → ℝ => (0 : ℝ)) L 0 := ⟨0, fun u u' => by simp⟩

variable (FF GG : OuterFns → OuterFns → OuterFns)

/-- The recursion: entry q from the forms of the pair whose entries below q are already defined. -/
def recPair (q : ℕ) (h : ℕ → ℝ) : ℝ :=
  if q % 2 = 0 then
    FF (pairF fun q' => if _hq : q' < q then recPair q' else fun _ => 0)
      (pairG fun q' => if _hq : q' < q then recPair q' else fun _ => 0) (q / 2) (fun r => h r)
  else
    GG (pairF fun q' => if _hq : q' < q then recPair q' else fun _ => 0)
      (pairG fun q' => if _hq : q' < q then recPair q' else fun _ => 0) (q / 2) (fun r => h r)
termination_by q
decreasing_by all_goals exact _hq

/-- The truncation of the recursion below q. -/
def recTrunc (q : ℕ) : ℕ → (ℕ → ℝ) → ℝ := fun q' => if q' < q then recPair FF GG q' else fun _ => 0

def recF : OuterFns := pairF (recPair FF GG)
def recG : OuterFns := pairG (recPair FF GG)

lemma recPair_eq (q : ℕ) (h : ℕ → ℝ) :
    recPair FF GG q h = if q % 2 = 0 then
      FF (pairF (recTrunc FF GG q)) (pairG (recTrunc FF GG q)) (q / 2) (fun r => h r)
    else GG (pairF (recTrunc FF GG q)) (pairG (recTrunc FF GG q)) (q / 2) (fun r => h r) := by
  rw [recPair]
  simp only [dite_eq_ite]
  rfl

lemma recF_eq (t : ℕ) : recF FF GG t = FF (pairF (recTrunc FF GG (2 * t))) (pairG (recTrunc FF GG (2 * t))) t := by
  funext a
  show recPair FF GG (2 * t) (extV a) = _
  rw [recPair_eq, if_pos (by omega), show 2 * t / 2 = t by omega, extV_apply]

lemma recG_eq (t : ℕ) :
    recG FF GG t = GG (pairF (recTrunc FF GG (2 * t + 1))) (pairG (recTrunc FF GG (2 * t + 1))) t := by
  funext b
  show recPair FF GG (2 * t + 1) (extV b) = _
  rw [recPair_eq, if_neg (by omega), show (2 * t + 1) / 2 = t by omega, extV_apply]

lemma pairF_recTrunc (q t : ℕ) : pairF (recTrunc FF GG q) t = if 2 * t < q then recF FF GG t else fun _ => 0 := by
  funext a
  unfold pairF recTrunc
  split_ifs <;> rfl

lemma pairG_recTrunc (q t : ℕ) :
    pairG (recTrunc FF GG q) t = if 2 * t + 1 < q then recG FF GG t else fun _ => 0 := by
  funext b
  unfold pairG recTrunc
  split_ifs <;> rfl

/-- **The recursion is consistent** when the forms are causal. -/
theorem rec_consistent
    (hFF : ∀ t (F G F' G' : OuterFns), (∀ t' < t, F t' = F' t') → (∀ t' < t, G t' = G' t') →
      FF F G t = FF F' G' t)
    (hGG : ∀ t (F G F' G' : OuterFns), (∀ t' ≤ t, F t' = F' t') → (∀ t' < t, G t' = G' t') →
      GG F G t = GG F' G' t) :
    (∀ t, recF FF GG t = FF (recF FF GG) (recG FF GG) t) ∧ (∀ t, recG FF GG t = GG (recF FF GG) (recG FF GG) t) := by
  refine ⟨fun t => ?_, fun t => ?_⟩
  · rw [recF_eq]
    exact hFF t _ _ _ _ (fun t' ht => by rw [pairF_recTrunc, if_pos (by omega)])
      (fun t' ht => by rw [pairG_recTrunc, if_pos (by omega)])
  · rw [recG_eq]
    exact hGG t _ _ _ _ (fun t' ht => by rw [pairF_recTrunc, if_pos (by omega)])
      (fun t' ht => by rw [pairG_recTrunc, if_pos (by omega)])

/-- **The recursion is Lipschitz** when the forms of a Lipschitz pair are. -/
theorem rec_outerPL (hFF : ∀ F G, OuterPL F → OuterPL G → OuterPL (FF F G))
    (hGG : ∀ F G, OuterPL F → OuterPL G → OuterPL (GG F G)) : OuterPL (recF FF GG) ∧ OuterPL (recG FF GG) := by
  have key : ∀ t, (∃ L, PseudoLipschitz (recF FF GG t) L 0) ∧ (∃ L, PseudoLipschitz (recG FF GG t) L 0) := by
    intro t
    induction t using Nat.strong_induction_on with
    | _ t ih =>
    have hF : OuterPL (pairF (recTrunc FF GG (2 * t))) := fun t' => by
      rw [pairF_recTrunc]
      split_ifs with h
      · exact (ih t' (by omega)).1
      · exact zero_pl
    have hG : OuterPL (pairG (recTrunc FF GG (2 * t))) := fun t' => by
      rw [pairG_recTrunc]
      split_ifs with h
      · exact (ih t' (by omega)).2
      · exact zero_pl
    have hFt : ∃ L, PseudoLipschitz (recF FF GG t) L 0 := by
      rw [recF_eq]; exact hFF _ _ hF hG t
    refine ⟨hFt, ?_⟩
    have hF' : OuterPL (pairF (recTrunc FF GG (2 * t + 1))) := fun t' => by
      rw [pairF_recTrunc]
      split_ifs with h
      · rcases (show t' < t ∨ t' = t by omega) with h' | rfl
        · exact (ih t' h').1
        · exact hFt
      · exact zero_pl
    have hG' : OuterPL (pairG (recTrunc FF GG (2 * t + 1))) := fun t' => by
      rw [pairG_recTrunc]
      split_ifs with h
      · exact (ih t' (by omega)).2
      · exact zero_pl
    rw [recG_eq]; exact hGG _ _ hF' hG' t
  exact ⟨fun t => (key t).1, fun t => (key t).2⟩

end TensorEngine.Programs.AdamMlp
