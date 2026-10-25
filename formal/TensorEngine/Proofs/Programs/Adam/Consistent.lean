/- The limit outer functions of the Adam MLP program: consistency and existence.

   For a pair (Fs, Gs) of outer functions, the ideal program (`idealPhi`, `idealPsi`) has the NETSOR⊤+ limit
   parameters `thStar`, limit G-var row `uStar ξ` (ξ ~ N(0, I_K)), stored limit moments `mStar`, limit events
   `zStar ξ` and limit rows `PhiF t ξ`, `PhiG t ξ`. The pair is CONSISTENT when Fs t, Gs t are the limits of the
   outer averages under this limit law: Fs t a = E QF(a, PhiF t) and Gs t b = E QG(b, PhiG t) (`Outer.outerLim`,
   `Fform`, `Gform`). A consistent pair with Lipschitz components exists (`exists_consistent`): Fs t and Gs t are
   defined by recursion over the events (`AdamMlp.recF`, `recG`), each from the limit of the program whose earlier outer
   functions are already defined, using that the limit of the instructions an event reads depends only on the
   earlier outer functions (`star_agree`, from `GenX.thetaStarG_congr`, `GenX.zG_lt_congr`). -/
import TensorEngine.Proofs.Programs.Adam.OuterDefs
import TensorEngine.Proofs.Programs.Adam.OuterRec
import TensorEngine.Proofs.Programs.Adam.ThetaCongr

open MeasureTheory Finset

set_option linter.deprecated false

noncomputable section

namespace TensorEngine.Programs.AdamMlp

open GenX Limits

/-! ### The limit of the ideal program of a pair -/

section Pair

variable (c : Cfg) (T : ℕ) (Fs Gs : OuterFns)

/-- The limit parameters of the ideal program. -/
def thStar : GenX.ParG (K T) :=
  GenX.thetaStarG (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) (K T) (K T)

/-- The limit G-var row (by index) at the Gaussian row ξ. -/
def uStar (ξ : Fin (K T) → ℝ) : ℕ → ℝ :=
  eg (GenX.zG (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) (K T) (thStar c T Fs Gs) ξ)

/-- The stored limit moments (by index). -/
def mStar : ℕ → ℝ := fun b => GenX.pg (thStar c T Fs Gs) 4 b b

/-- The limit events at ξ. -/
def zStar (ξ : Fin (K T) → ℝ) : ℕ → ℝ := idealZ c Fs Gs (uStar c T Fs Gs ξ) (mStar c T Fs Gs)

/-- The limit forward / transposed rows of step t. -/
def PhiF (t : ℕ) (ξ : Fin (K T) → ℝ) : Fin (t + t + 1) → ℝ := rowF c t (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ)
def PhiG (t : ℕ) (ξ : Fin (K T) → ℝ) : Fin (t + t + 1) → ℝ := rowG c t (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ)

/-- Embeddings of a history into the outer row coordinates read by QF (first block) and QG (middle block). -/
def embA (t : ℕ) (a : Fin t → ℝ) : Fin (t + t + 1) → ℝ := fun d => if h : (d : ℕ) < t then a ⟨d, h⟩ else 0
def embB (t : ℕ) (b : Fin t → ℝ) : Fin (t + t + 1) → ℝ := fun d =>
  if h : t ≤ (d : ℕ) ∧ (d : ℕ) < t + t then b ⟨d - t, by omega⟩ else 0

/-- The limit of the forward outer average: E[Uf(a ⊙ X1_(<t)) X1_t]. -/
def Fform (t : ℕ) (a : Fin t → ℝ) : ℝ := Outer.outerLim (stdPi (K T)) (PhiF c T Fs Gs t) (QF c t) (embA t a)

/-- The limit of the transposed outer average: E[Uf(Δ_(<t) ⊙ b) Δ_t]. -/
def Gform (t : ℕ) (b : Fin t → ℝ) : ℝ := Outer.outerLim (stdPi (K T)) (PhiG c T Fs Gs t) (QG c t) (embB t b)

/-- The pair is consistent: each outer function is the limit of its outer average under the limit law of the
    ideal program it defines. -/
def Consistent : Prop := (∀ t a, Fs t a = Fform c T Fs Gs t a) ∧ (∀ t b, Gs t b = Gform c T Fs Gs t b)

end Pair

lemma embA_iA (t : ℕ) (a : Fin t → ℝ) (s : Fin t) : embA t a (iA t s) = a s := by
  unfold embA iA; simp [s.isLt]

lemma embB_iB (t : ℕ) (b : Fin t → ℝ) (s : Fin t) : embB t b (iB t s) = b s := by
  unfold embB iB; simp

/-! ### Two pairs that agree on the events below E -/

/-- (Fs, Gs) and (Fs', Gs') agree on the events below E. -/
def PairAgree (E : ℕ) (Fs Gs Fs' Gs' : OuterFns) : Prop :=
  (∀ t, 3 * t < E → Fs t = Fs' t) ∧ (∀ t, 3 * t + 2 < E → Gs t = Gs' t)

section Agree

variable {c : Cfg} {E : ℕ} {Fs Gs Fs' Gs' : OuterFns} (h : PairAgree E Fs Gs Fs' Gs')
include h

lemma idealZ_pair (u m : ℕ → ℝ) : ∀ e < E, idealZ c Fs Gs u m e = idealZ c Fs' Gs' u m e := by
  intro e
  induction e using Nat.strong_induction_on with
  | _ e ih =>
  intro he
  rw [idealZ_eq, idealZ_eq]
  unfold evIdeal
  have := Nat.div_mul_le_self e 3
  have := Nat.mod_add_div e 3
  by_cases h0 : e % 3 = 0
  · rw [if_pos h0, if_pos h0, h.1 (e / 3) (by omega)]
    congr 1
    funext r
    have := r.isLt
    exact dd_congr _ _ _ _ _ (fun _ _ => rfl) fun e' he' => ih e' (by omega) (by omega)
  rw [if_neg h0, if_neg h0]
  by_cases h1 : e % 3 = 1
  · rw [if_pos h1, if_pos h1]
  rw [if_neg h1, if_neg h1, h.2 (e / 3) (by omega)]
  congr 1
  funext r
  have := r.isLt
  exact x1_congr _ _ _ _ _ (fun _ _ => rfl) fun e' he' => ih e' (by omega) (by omega)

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
    unfold GenX.pg; rw [dif_pos s.isLt, dif_pos t.isLt]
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
    · rw [dif_pos hK, dif_pos hK]
      exact zG_lt_congr (aMat T) aTr _ (min_le_right _ _) (fun j hj => idealPhi_agree h j (by omega)) _ _
        (fun s t hs ht => thStar_agree h T s t hs ht) ξ ⟨b, hK⟩ (lt_min hb hK)
    · rw [dif_neg hK, dif_neg hK]
  have hm : ∀ b < E + 3, mStar c T Fs Gs b = mStar c T Fs' Gs' b := by
    intro b hb
    unfold mStar GenX.pg
    by_cases hK : b < K T
    · rw [dif_pos hK, dif_pos hK, dif_pos hK, dif_pos hK, thStar_agree h T ⟨b, hK⟩ ⟨b, hK⟩ (lt_min hb hK) (lt_min hb hK)]
    · rw [dif_neg hK, dif_neg hK]
  refine ⟨hu, hm, fun e he => ?_⟩
  unfold zStar
  rw [idealZ_congr Fs Gs _ (uStar c T Fs' Gs' ξ) _ (mStar c T Fs' Gs') e (fun b hb => hu b (by omega))
    (fun b hb => hm b (by omega))]
  exact idealZ_pair h _ _ e he

end Agree

lemma PhiF_agree {c : Cfg} (T t : ℕ) {Fs Gs Fs' Gs' : OuterFns} (h : PairAgree (3 * t) Fs Gs Fs' Gs') :
    PhiF c T Fs Gs t = PhiF c T Fs' Gs' t := by
  funext ξ d
  obtain ⟨hu, -, hz⟩ := star_agree h T ξ
  unfold PhiF rowF
  split_ifs with h1 h2
  · exact dd_congr _ _ _ _ _ (fun b hb => hu b (by unfold oI at hb; omega)) fun e he => hz e (by omega)
  · exact x1_congr _ _ _ _ _ (fun b hb => hu b (by unfold fI at hb; omega)) fun e he => hz e (by omega)
  · exact x1_congr _ _ _ _ _ (fun b hb => hu b (by unfold fI at hb; omega)) fun e he => hz e (by omega)

lemma PhiG_agree {c : Cfg} (T t : ℕ) {Fs Gs Fs' Gs' : OuterFns} (h : PairAgree (3 * t + 2) Fs Gs Fs' Gs') :
    PhiG c T Fs Gs t = PhiG c T Fs' Gs' t := by
  funext ξ d
  obtain ⟨hu, -, hz⟩ := star_agree h T ξ
  unfold PhiG rowG
  split_ifs with h1 h2
  · exact dd_congr _ _ _ _ _ (fun b hb => hu b (by unfold oI at hb; omega)) fun e he => hz e (by omega)
  · exact x1_congr _ _ _ _ _ (fun b hb => hu b (by unfold fI at hb; omega)) fun e he => hz e (by omega)
  · exact dd_congr _ _ _ _ _ (fun b hb => hu b (by unfold oI at hb; omega)) fun e he => hz e (by omega)

/-! ### Regularity of the limit rows and of the limit outer functions -/

lemma embA_pl (t : ℕ) (d : Fin (t + t + 1)) : PseudoLipschitz (fun a : Fin t → ℝ => embA t a d) 1 0 := by
  unfold embA
  by_cases hd : (d : ℕ) < t
  · simp only [dif_pos hd]; exact Programs.pseudoLipschitz_coord _
  · simp only [dif_neg hd]; intro u u'; simp

lemma embB_pl (t : ℕ) (d : Fin (t + t + 1)) : PseudoLipschitz (fun b : Fin t → ℝ => embB t b d) 1 0 := by
  unfold embB
  by_cases hd : t ≤ (d : ℕ) ∧ (d : ℕ) < t + t
  · simp only [dif_pos hd]; exact Programs.pseudoLipschitz_coord _
  · simp only [dif_neg hd]; intro u u'; simp

section Reg

variable {c : Cfg} (hc : Reg c) (T : ℕ) {Fs Gs : OuterFns} (hF : OuterPL Fs) (hG : OuterPL Gs)
include hc hF hG

lemma plx_uStar (b : ℕ) : Plx fun ξ => uStar c T Fs Gs ξ b := by
  unfold uStar eg
  by_cases hK : b < K T
  · simp only [dif_pos hK]
    obtain ⟨L, p, hpl⟩ := LocPL.pl_at (locPL_comp_zGM (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs)
      (jointPL_idealPhi hc hF hG) (thStar c T Fs Gs) (Programs.pseudoLipschitz_coord ⟨b, hK⟩))
    exact LocPL.of_pl hpl
  · simp only [dif_neg hK]
    exact plx_const 0

lemma plx_zStar (e : ℕ) : Plx fun ξ => zStar c T Fs Gs ξ e :=
  plx_idealZ hc hF hG (U := uStar c T Fs Gs) (M := fun _ => mStar c T Fs Gs) (plx_uStar hc T hF hG)
    (fun b => plx_const _) e

lemma PhiF_pl (t : ℕ) (d : Fin (t + t + 1)) : ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (fun ξ => PhiF c T Fs Gs t ξ d) L p :=
  (plx_rowF hc (plx_uStar hc T hF hG) (plx_zStar hc T hF hG) t d).pl

lemma PhiG_pl (t : ℕ) (d : Fin (t + t + 1)) : ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (fun ξ => PhiG c T Fs Gs t ξ d) L p :=
  (plx_rowG hc (plx_uStar hc T hF hG) (plx_zStar hc T hF hG) t d).pl

lemma Fform_pl (t : ℕ) : ∃ L, PseudoLipschitz (Fform c T Fs Gs t) L 0 := by
  obtain ⟨hcont, hmom⟩ := gauss_row_regular _ (PhiF_pl hc T hF hG t)
  obtain ⟨B, L, -, hQ⟩ := regular_QF hc t
  have h1 := Outer.outerLim_pl (stdPi (K T)) (PhiF c T Fs Gs t) hcont.measurable.aemeasurable hmom hQ
  exact ⟨_, Outer.pl_comp_lip h1 (embA_pl t)⟩

lemma Gform_pl (t : ℕ) : ∃ L, PseudoLipschitz (Gform c T Fs Gs t) L 0 := by
  obtain ⟨hcont, hmom⟩ := gauss_row_regular _ (PhiG_pl hc T hF hG t)
  obtain ⟨B, L, -, hQ⟩ := regular_QG hc t
  have h1 := Outer.outerLim_pl (stdPi (K T)) (PhiG c T Fs Gs t) hcont.measurable.aemeasurable hmom hQ
  exact ⟨_, Outer.pl_comp_lip h1 (embB_pl t)⟩

end Reg

/-! ### Construction by recursion over the events (`OuterRec`) -/

section Construct

variable (c : Cfg) (T : ℕ)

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

variable {c}

/-- **The constructed outer functions are Lipschitz.** -/
theorem outerPL_star (hc : Reg c) : OuterPL (Fstar c T) ∧ OuterPL (Gstar c T) :=
  rec_outerPL _ _ (fun _ _ hF hG => Fform_pl hc T hF hG) (fun _ _ hF hG => Gform_pl hc T hF hG)

/-- **A consistent pair of Lipschitz limit outer functions exists.** -/
theorem exists_consistent (hc : Reg c) : ∃ Fs Gs, OuterPL Fs ∧ OuterPL Gs ∧ Consistent c T Fs Gs :=
  ⟨Fstar c T, Gstar c T, (outerPL_star T hc).1, (outerPL_star T hc).2, consistent_star c T⟩

end Construct

end TensorEngine.Programs.AdamMlp
