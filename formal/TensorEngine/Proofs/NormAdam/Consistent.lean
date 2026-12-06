/- The limit outer functions of the NormAdam program: consistency and existence (the construction of
   `AdamMlp.Consistent` on the normalised rows).

   For a pair (Fs, Gs), the ideal program has limit parameters `thStar`, limit G-var row `uStar ξ`, stored limit
   moments `mStar` (among them μ*_t, f*_t, τ*_t), limit events `zStar ξ` and limit rows `PhiF t ξ`, `PhiG t ξ`. The
   pair is CONSISTENT when Fs t a = E QF(a, PhiF t) and Gs t b = E QG(b, PhiG t). A consistent Lipschitz pair exists
   (`Exist.lean`: `outerPL_star`; `consistent_star`): it is defined by recursion over the events (`AdamMlp.recF`,
   `recG`). -/
import TensorEngine.Proofs.NormAdam.Outer
import TensorEngine.Proofs.Programs.Adam.Consistent

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.NormAdamExec

open GenX Limits AdamMlp

/-! ### The limit of the ideal program of a pair -/

section Pair

variable (c : Cfg) [AdamMlp.Plan c.adam] (T : ℕ) (Fs Gs : OuterFns)

def thStar : GenX.ParG (K T) :=
  GenX.thetaStarG (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) (K T) (K T)

def uStar (ξ : Fin (K T) → ℝ) : ℕ → ℝ :=
  eg (GenX.zG (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) (K T) (thStar c T Fs Gs) ξ)

def mStar : ℕ → ℝ := fun b => GenX.pg (thStar c T Fs Gs) 4 b b

def zStar (ξ : Fin (K T) → ℝ) : ℕ → ℝ := idealZ c Fs Gs (uStar c T Fs Gs ξ) (mStar c T Fs Gs)

def PhiF (t : ℕ) (ξ : Fin (K T) → ℝ) : Fin (t + t + 1) → ℝ := rowF c t (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ)
def PhiG (t : ℕ) (ξ : Fin (K T) → ℝ) : Fin (t + t + 1) → ℝ := rowG c t (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ)

/-- The limit of the forward outer average: E[Uf(a ⊙ X1_(<t)) X1_t]. -/
def Fform (t : ℕ) (a : Fin t → ℝ) : ℝ :=
  Outer.outerLim (stdPi (K T)) (PhiF c T Fs Gs t) (QF c.adam t) (embA t a)

/-- The limit of the transposed outer average: E[Uf(Δ_(<t) ⊙ b) Δ_t]. -/
def Gform (t : ℕ) (b : Fin t → ℝ) : ℝ :=
  Outer.outerLim (stdPi (K T)) (PhiG c T Fs Gs t) (QG c.adam t) (embB t b)

def Consistent : Prop := (∀ t a, Fs t a = Fform c T Fs Gs t a) ∧ (∀ t b, Gs t b = Gform c T Fs Gs t b)

end Pair

/-! ### Two pairs that agree on the events below E -/

/-- (Fs, Gs) and (Fs', Gs') agree on the events below E (Fs t is event 5t + 1, Gs t is event 5t + 3). -/
def PairAgree (E : ℕ) (Fs Gs Fs' Gs' : OuterFns) : Prop :=
  (∀ t, 5 * t + 1 < E → Fs t = Fs' t) ∧ (∀ t, 5 * t + 3 < E → Gs t = Gs' t)

section Agree

variable {c : Cfg} [AdamMlp.Plan c.adam] {E : ℕ} {Fs Gs Fs' Gs' : OuterFns} (h : PairAgree E Fs Gs Fs' Gs')
include h

lemma idealZ_pair (u m : ℕ → ℝ) : ∀ e < E, idealZ c Fs Gs u m e = idealZ c Fs' Gs' u m e := by
  intro e
  induction e using Nat.strong_induction_on with
  | _ e ih =>
  intro he
  rw [idealZ_eq, idealZ_eq]
  unfold evIdeal
  have := Nat.div_mul_le_self e 5
  have := Nat.mod_add_div e 5
  by_cases h0 : e % 5 = 0
  · rw [ite_eq_left h0, ite_eq_left h0]
  rw [ite_eq_right h0, ite_eq_right h0]
  by_cases h1 : e % 5 = 1
  · rw [ite_eq_left h1, ite_eq_left h1, h.1 (e / 5) (by omega)]
    congr 1
    funext r
    have := r.isLt
    exact dd_congr _ _ _ _ _ (fun _ _ => rfl) fun e' he' => ih e' (by omega) (by omega)
  rw [ite_eq_right h1, ite_eq_right h1]
  by_cases h2 : e % 5 = 2
  · rw [ite_eq_left h2, ite_eq_left h2]
  rw [ite_eq_right h2, ite_eq_right h2]
  by_cases h3 : e % 5 = 3
  · rw [ite_eq_left h3, ite_eq_left h3, h.2 (e / 5) (by omega)]
    congr 1
    funext r
    have := r.isLt
    exact x1_congr _ _ _ _ _ (fun _ _ => rfl) fun e' he' => ih e' (by omega) (by omega)
  rw [ite_eq_right h3, ite_eq_right h3]

lemma idealPhi_agree : ∀ j < E + 3, idealPhi c Fs Gs j = idealPhi c Fs' Gs' j := by
  intro j hj
  funext m u
  unfold idealPhi
  exact phiRow_congr j _ _ _ _ (fun _ _ => rfl) fun e he => idealZ_pair h _ _ e (by omega)

lemma idealPsi_agree : ∀ j < E + 3, idealPsi c Fs Gs j = idealPsi c Fs' Gs' j := by
  intro j hj
  funext m u
  unfold idealPsi
  exact psiRow_congr j _ _ _ _ (fun _ _ => rfl) fun e he => idealZ_pair h _ _ e (by omega)

variable (T : ℕ)

lemma thStar_agree (s t : Fin (K T)) (hs : (s : ℕ) < min (E + 3) (K T)) (ht : (t : ℕ) < min (E + 3) (K T)) :
    thStar c T Fs Gs s t = thStar c T Fs' Gs' s t := by
  set k := min (E + 3) (K T)
  have hk : k ≤ K T := min_le_right _ _
  have hkE : k ≤ E + 3 := min_le_left _ _
  funext q
  have hpg : ∀ θ : GenX.ParG (K T), GenX.pg θ q s t = θ s t q := fun θ => by
    unfold GenX.pg
    rw [dite_eq_left s.isLt, dite_eq_left t.isLt]
  rw [← hpg (thStar c T Fs Gs), ← hpg (thStar c T Fs' Gs')]
  unfold thStar
  rw [pg_thetaStarGM_stage (aMat T) aTr _ _ _ hk q hs ht, pg_thetaStarGM_stage (aMat T) aTr _ _ _ hk q hs ht,
    GenX.thetaStarG_congr (aMat T) aTr (fun _ => 1) (K T) k (fun j hj => idealPhi_agree h j (by omega))
      (fun j hj => idealPsi_agree h j (by omega))]

lemma star_agree (ξ : Fin (K T) → ℝ) :
    (∀ b < E + 3, uStar c T Fs Gs ξ b = uStar c T Fs' Gs' ξ b) ∧
      (∀ b < E + 3, mStar c T Fs Gs b = mStar c T Fs' Gs' b) ∧
      (∀ e < E, zStar c T Fs Gs ξ e = zStar c T Fs' Gs' ξ e) := by
  have hu : ∀ b < E + 3, uStar c T Fs Gs ξ b = uStar c T Fs' Gs' ξ b := by
    intro b hb
    unfold uStar eg
    by_cases hK : b < K T
    · rw [dite_eq_left hK, dite_eq_left hK]
      exact zG_lt_congr (aMat T) aTr _ (min_le_right _ _) (fun j hj => idealPhi_agree h j (by omega)) _ _
        (fun s t hs ht => thStar_agree h T s t hs ht) ξ ⟨b, hK⟩ (lt_min hb hK)
    · rw [dite_eq_right hK, dite_eq_right hK]
  have hm : ∀ b < E + 3, mStar c T Fs Gs b = mStar c T Fs' Gs' b := by
    intro b hb
    unfold mStar GenX.pg
    by_cases hK : b < K T
    · rw [dite_eq_left hK, dite_eq_left hK, dite_eq_left hK, dite_eq_left hK,
        thStar_agree h T ⟨b, hK⟩ ⟨b, hK⟩ (lt_min hb hK) (lt_min hb hK)]
    · rw [dite_eq_right hK, dite_eq_right hK]
  refine ⟨hu, hm, fun e he => ?_⟩
  unfold zStar
  rw [idealZ_congr Fs Gs _ (uStar c T Fs' Gs' ξ) _ (mStar c T Fs' Gs') e (fun b hb => hu b (by omega))
    (fun b hb => hm b (by omega))]
  exact idealZ_pair h _ _ e he

end Agree

lemma PhiF_agree {c : Cfg} [AdamMlp.Plan c.adam] (T t : ℕ) {Fs Gs Fs' Gs' : OuterFns} (h : PairAgree (5 * t + 1) Fs Gs Fs' Gs') :
    PhiF c T Fs Gs t = PhiF c T Fs' Gs' t := by
  funext ξ d
  obtain ⟨hu, -, hz⟩ := star_agree (c := c) h T ξ
  unfold PhiF rowF
  split_ifs with h1 h2
  · exact dd_congr _ _ _ _ _ (fun b hb => hu b (by unfold oI at hb; omega)) fun e he => hz e (by omega)
  · exact x1_congr _ _ _ _ _ (fun b hb => hu b (by unfold muI at hb; omega)) fun e he => hz e (by omega)
  · exact x1_congr _ _ _ _ _ (fun b hb => hu b (by unfold muI at hb; omega)) fun e he => hz e (by omega)

lemma PhiG_agree {c : Cfg} [AdamMlp.Plan c.adam] (T t : ℕ) {Fs Gs Fs' Gs' : OuterFns} (h : PairAgree (5 * t + 3) Fs Gs Fs' Gs') :
    PhiG c T Fs Gs t = PhiG c T Fs' Gs' t := by
  funext ξ d
  obtain ⟨hu, -, hz⟩ := star_agree (c := c) h T ξ
  unfold PhiG rowG
  split_ifs with h1 h2
  · exact dd_congr _ _ _ _ _ (fun b hb => hu b (by unfold oI at hb; omega)) fun e he => hz e (by omega)
  · exact x1_congr _ _ _ _ _ (fun b hb => hu b (by unfold muI at hb; omega)) fun e he => hz e (by omega)
  · exact dd_congr _ _ _ _ _ (fun b hb => hu b (by unfold oI at hb; omega)) fun e he => hz e (by omega)

/-! ### Construction by recursion over the events (`AdamMlp.OuterRec`) -/

section Construct

variable (c : Cfg) [AdamMlp.Plan c.adam] (T : ℕ)

lemma Fform_causal (t : ℕ) (F G F' G' : OuterFns) (hF : ∀ t' < t, F t' = F' t') (hG : ∀ t' < t, G t' = G' t') :
    Fform c T F G t = Fform c T F' G' t := by
  unfold Fform
  rw [PhiF_agree T t ⟨fun t' h => hF t' (by omega), fun t' h => hG t' (by omega)⟩]

lemma Gform_causal (t : ℕ) (F G F' G' : OuterFns) (hF : ∀ t' ≤ t, F t' = F' t') (hG : ∀ t' < t, G t' = G' t') :
    Gform c T F G t = Gform c T F' G' t := by
  unfold Gform
  rw [PhiG_agree T t ⟨fun t' h => hF t' (by omega), fun t' h => hG t' (by omega)⟩]

/-- The constructed pair. -/
def Fstar : OuterFns := recF (Fform c T) (Gform c T)
def Gstar : OuterFns := recG (Fform c T) (Gform c T)

/-- **The constructed pair is consistent.** -/
theorem consistent_star : Consistent c T (Fstar c T) (Gstar c T) :=
  have h := rec_consistent (Fform c T) (Gform c T) (Fform_causal c T) (Gform_causal c T)
  ⟨fun t a => congrFun (h.1 t) a, fun t b => congrFun (h.2 t) b⟩

end Construct

end TensorEngine.Programs.NormAdamExec
