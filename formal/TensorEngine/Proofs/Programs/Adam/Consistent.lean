/- The limit outer functions of the Adam MLP program: consistency and existence.

   For a pair (Fs, Gs) of outer functions, the ideal program (`idealPhi`, `idealPsi`) has the NETSOR⊤+ limit
   parameters `thStar`, limit G-var row `uStar ξ` (ξ ~ N(0, I_K)), stored limit moments `mStar`, limit events
   `zStar ξ` and limit rows `PhiF t ξ`, `PhiG t ξ`. The pair is CONSISTENT when Fs t, Gs t are the limits of the
   outer averages under this limit law: Fs t a = E QF(a, PhiF t) and Gs t b = E QG(b, PhiG t) (`Outer.outerLim`,
   `Fform`, `Gform`). A consistent pair with Lipschitz components exists (`exists_consistent`): Fs t and Gs t are
   defined by recursion over the events (`outerRec`), each from the limit of the program whose earlier outer
   functions are already defined, using that the limit of the instructions an event reads depends only on the
   earlier outer functions (`star_agree`, from `GenX.thetaStarG_congr`, `GenX.zG_lt_congr`). -/
import TensorEngine.Proofs.Programs.Adam.OuterDefs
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

/-! ### Construction by recursion over the events -/

section Construct

variable (c : Cfg) (T : ℕ)

/-- Extend a history by zeros. -/
def extV {t : ℕ} (a : Fin t → ℝ) : ℕ → ℝ := fun r => if h : r < t then a ⟨r, h⟩ else 0

/-- Read a pair from a sequence O of outer functions (index 2t: Fs t, index 2t + 1: Gs t). -/
def pairF (O : ℕ → (ℕ → ℝ) → ℝ) : OuterFns := fun t a => O (2 * t) (extV a)
def pairG (O : ℕ → (ℕ → ℝ) → ℝ) : OuterFns := fun t b => O (2 * t + 1) (extV b)

/-- The recursion: entry q from the limit of the program whose entries below q are already defined. -/
def outerRec (q : ℕ) (h : ℕ → ℝ) : ℝ :=
  if q % 2 = 0 then
    Fform c T (pairF fun q' => if hq : q' < q then outerRec q' else fun _ => 0)
      (pairG fun q' => if hq : q' < q then outerRec q' else fun _ => 0) (q / 2) (fun r => h r)
  else
    Gform c T (pairF fun q' => if hq : q' < q then outerRec q' else fun _ => 0)
      (pairG fun q' => if hq : q' < q then outerRec q' else fun _ => 0) (q / 2) (fun r => h r)
termination_by q
decreasing_by all_goals exact hq

/-- The truncation of the recursion below q. -/
def trunc (q : ℕ) : ℕ → (ℕ → ℝ) → ℝ := fun q' => if q' < q then outerRec c T q' else fun _ => 0

/-- The constructed pair. -/
def Fstar : OuterFns := pairF (outerRec c T)
def Gstar : OuterFns := pairG (outerRec c T)

lemma outerRec_eq (q : ℕ) (h : ℕ → ℝ) :
    outerRec c T q h = if q % 2 = 0 then
      Fform c T (pairF (trunc c T q)) (pairG (trunc c T q)) (q / 2) (fun r => h r)
    else Gform c T (pairF (trunc c T q)) (pairG (trunc c T q)) (q / 2) (fun r => h r) := by
  rw [outerRec]
  simp only [dite_eq_ite]
  rfl

lemma extV_apply {t : ℕ} (a : Fin t → ℝ) : (fun r : Fin t => extV a r) = a := by
  funext r; unfold extV; rw [dif_pos r.isLt]

lemma Fstar_eq (t : ℕ) : Fstar c T t = Fform c T (pairF (trunc c T (2 * t))) (pairG (trunc c T (2 * t))) t := by
  funext a
  show outerRec c T (2 * t) (extV a) = _
  rw [outerRec_eq, if_pos (by omega), show 2 * t / 2 = t by omega, extV_apply]

lemma Gstar_eq (t : ℕ) :
    Gstar c T t = Gform c T (pairF (trunc c T (2 * t + 1))) (pairG (trunc c T (2 * t + 1))) t := by
  funext b
  show outerRec c T (2 * t + 1) (extV b) = _
  rw [outerRec_eq, if_neg (by omega), show (2 * t + 1) / 2 = t by omega, extV_apply]

lemma pairF_trunc (q t : ℕ) : pairF (trunc c T q) t = if 2 * t < q then Fstar c T t else fun _ => 0 := by
  funext a
  unfold pairF trunc
  split_ifs <;> rfl

lemma pairG_trunc (q t : ℕ) : pairG (trunc c T q) t = if 2 * t + 1 < q then Gstar c T t else fun _ => 0 := by
  funext b
  unfold pairG trunc
  split_ifs <;> rfl

lemma agree_F (t : ℕ) : PairAgree (3 * t) (pairF (trunc c T (2 * t))) (pairG (trunc c T (2 * t)))
    (Fstar c T) (Gstar c T) :=
  ⟨fun t' ht => by rw [pairF_trunc, if_pos (by omega)], fun t' ht => by rw [pairG_trunc, if_pos (by omega)]⟩

lemma agree_G (t : ℕ) : PairAgree (3 * t + 2) (pairF (trunc c T (2 * t + 1))) (pairG (trunc c T (2 * t + 1)))
    (Fstar c T) (Gstar c T) :=
  ⟨fun t' ht => by rw [pairF_trunc, if_pos (by omega)], fun t' ht => by rw [pairG_trunc, if_pos (by omega)]⟩

/-- **The constructed pair is consistent.** -/
theorem consistent_star : Consistent c T (Fstar c T) (Gstar c T) := by
  refine ⟨fun t a => ?_, fun t b => ?_⟩
  · rw [Fstar_eq]
    unfold Fform
    rw [PhiF_agree T t (agree_F c T t)]
  · rw [Gstar_eq]
    unfold Gform
    rw [PhiG_agree T t (agree_G c T t)]

variable {c}

lemma zero_pl {t : ℕ} : ∃ L, PseudoLipschitz (fun _ : Fin t → ℝ => (0 : ℝ)) L 0 := ⟨0, fun u u' => by simp⟩

/-- **The constructed outer functions are Lipschitz.** -/
theorem outerPL_star (hc : Reg c) : OuterPL (Fstar c T) ∧ OuterPL (Gstar c T) := by
  have key : ∀ t, (∃ L, PseudoLipschitz (Fstar c T t) L 0) ∧ (∃ L, PseudoLipschitz (Gstar c T t) L 0) := by
    intro t
    induction t using Nat.strong_induction_on with
    | _ t ih =>
    have hF : OuterPL (pairF (trunc c T (2 * t))) := fun t' => by
      rw [pairF_trunc]
      split_ifs with h
      · exact (ih t' (by omega)).1
      · exact zero_pl
    have hG : OuterPL (pairG (trunc c T (2 * t))) := fun t' => by
      rw [pairG_trunc]
      split_ifs with h
      · exact (ih t' (by omega)).2
      · exact zero_pl
    have hFt : ∃ L, PseudoLipschitz (Fstar c T t) L 0 := by
      rw [Fstar_eq]; exact Fform_pl hc T hF hG t
    refine ⟨hFt, ?_⟩
    have hF' : OuterPL (pairF (trunc c T (2 * t + 1))) := fun t' => by
      rw [pairF_trunc]
      split_ifs with h
      · rcases (show t' < t ∨ t' = t by omega) with h' | rfl
        · exact (ih t' h').1
        · exact hFt
      · exact zero_pl
    have hG' : OuterPL (pairG (trunc c T (2 * t + 1))) := fun t' => by
      rw [pairG_trunc]
      split_ifs with h
      · exact (ih t' (by omega)).2
      · exact zero_pl
    rw [Gstar_eq]; exact Gform_pl hc T hF' hG' t
  exact ⟨fun t => (key t).1, fun t => (key t).2⟩

/-- **A consistent pair of Lipschitz limit outer functions exists.** -/
theorem exists_consistent (hc : Reg c) : ∃ Fs Gs, OuterPL Fs ∧ OuterPL Gs ∧ Consistent c T Fs Gs :=
  ⟨Fstar c T, Gstar c T, (outerPL_star T hc).1, (outerPL_star T hc).2, consistent_star c T⟩

end Construct

end TensorEngine.Programs.AdamMlp
