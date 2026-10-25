/- The limit outer functions of the attention Adam program: consistency and existence.

   For a family Of of outer functions, the ideal program (`idealPhi`, `idealPsi`) has the NETSOR⊤+ limit
   parameters `thStar`, limit G-var row `uStar ξ` (ξ ~ N(0, I_K)), stored limit moments `mStar`, limit events
   `zStar ξ` and limit outer rows `PhiRow o t p ξ`. The family is CONSISTENT when every Of o t p is the limit of its
   outer average under this limit law: Of o t p a = E Q_t(a, PhiRow o t p) (`Form`). A consistent family of
   Lipschitz outer functions exists (`exists_consistent`): Of o t p is defined by recursion over the event index of
   its slot (`outerRec`), each from the limit of the program whose earlier outer functions are already defined
   (`star_agree`, from `GenX.thetaStarG_congr`, `GenX.zG_lt_congr`). Mirrors `AdamMlp.Consistent`. -/
import TensorEngine.Proofs.AttentionAdam.OuterForms
import TensorEngine.Proofs.Programs.Adam.Consistent

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.AttentionAdam.Prog

open GenX Limits

variable {S d : ℕ}

/-! ### The limit of the ideal program of a family -/

section Family

variable (c : Cfg S d) (T : ℕ) (Of : OuterFns S)

/-- The limit parameters of the ideal program. -/
def thStar : GenX.ParG (K S d T) :=
  GenX.thetaStarG (aMat S d T) (aTr S d) (fun _ => 1) (idealPhi c Of) (idealPsi c Of) (K S d T) (K S d T)

/-- The limit G-var row (by index) at the Gaussian row ξ. -/
def uStar (ξ : Fin (K S d T) → ℝ) : ℕ → ℝ :=
  eg (GenX.zG (aMat S d T) (aTr S d) (fun _ => 1) (idealPhi c Of) (K S d T) (thStar c T Of) ξ)

/-- The stored limit moments (by index). -/
def mStar : ℕ → ℝ := fun b => GenX.pg (thStar c T Of) 4 b b

/-- The limit events at ξ. -/
def zStar (ξ : Fin (K S d T) → ℝ) : ℕ → ℝ := idealZ c Of (uStar c T Of ξ) (mStar c T Of)

/-- The limit row of outer event (o, t, p). -/
def PhiRow (o : Outer) (t : ℕ) (p : Fin S) (ξ : Fin (K S d T) → ℝ) : Fin (t * S + t * S + 1) → ℝ :=
  oRow c o t p (uStar c T Of ξ) (zStar c T Of ξ)

/-- A history in the outer-row coordinates read by Q. -/
def embA {t : ℕ} (a : Fin (t * S) → ℝ) : Fin (t * S + t * S + 1) → ℝ := fun k =>
  if h : (k : ℕ) < t * S then a ⟨k, h⟩ else 0

/-- The limit of the outer average of event (o, t, p): E Q_t(a, PhiRow o t p). -/
def Form (o : Outer) (t : ℕ) (p : Fin S) (a : Fin (t * S) → ℝ) : ℝ :=
  Outer.outerLim (stdPi (K S d T)) (PhiRow c T Of o t p) (Q c t) (embA a)

/-- The family is consistent: each outer function is the limit of its outer average under the limit law of the
    ideal program it defines. -/
def Consistent : Prop := ∀ o t p a, Of o t p a = Form c T Of o t p a

end Family

lemma embA_iA {t : ℕ} (a : Fin (t * S) → ℝ) (k : Fin (t * S)) : embA a (iA k) = a k := by
  simp [embA, iA, k.isLt]

/-! ### Two families that agree on the events below E -/

/-- Of and Of' agree on the outer events below E. -/
def FamAgree (E : ℕ) (Of Of' : OuterFns S) : Prop :=
  ∀ o t p, idx (oSlot o t p : Slot S d) < E → Of o t p = Of' o t p

section Agree

variable {c : Cfg S d} {E : ℕ} {Of Of' : OuterFns S} (h : FamAgree (d := d) E Of Of')
include h

lemma idealZ_fam (u m : ℕ → ℝ) : ∀ e < E, idealZ c Of u m e = idealZ c Of' u m e := by
  intro e
  induction e using Nat.strong_induction_on with
  | _ e ih =>
  intro he
  rw [idealZ_eq, idealZ_eq]
  unfold evIdeal
  rcases hd : dec (S := S) (d := d) e with _ | s
  · rfl
  · have hse := idx_of_dec hd
    have hb : base S d s.major ≤ e := hse ▸ base_le_idx s
    have hz : Agree (base S d s.major) (idealZ c Of u m) (idealZ c Of' u m) :=
      fun e' he' => ih e' (by omega) (by omega)
    cases s with
    | zf μ t p =>
        simp only [evIdealSlot]
        rw [h (.fwd μ) t p (by simp only [oSlot]; omega),
          oHist_congr _ t (fun _ _ => rfl) (hz.below (by major_tac))]
    | za t p =>
        simp only [evIdealSlot]
        rw [h .bwd t p (by simp only [oSlot]; omega), oHist_congr _ t (fun _ _ => rfl) (hz.below (by major_tac))]
    | _ => rfl

lemma idealPhi_fam : ∀ j ≤ E, idealPhi c Of j = idealPhi c Of' j := by
  intro j hj
  funext m u
  unfold idealPhi
  exact phiRow_congr c j (fun _ _ => rfl) fun e he => idealZ_fam h _ _ e (by omega)

lemma idealPsi_fam : ∀ j ≤ E, idealPsi c Of j = idealPsi c Of' j := by
  intro j hj
  funext m u
  unfold idealPsi
  exact psiRow_congr j (fun _ _ => rfl) fun e he => idealZ_fam h _ _ e (by omega)

variable (T : ℕ)

lemma thStar_fam (s t : Fin (K S d T)) (hs : (s : ℕ) < min (E + 1) (K S d T))
    (ht : (t : ℕ) < min (E + 1) (K S d T)) : thStar c T Of s t = thStar c T Of' s t := by
  set k := min (E + 1) (K S d T)
  have hk : k ≤ K S d T := min_le_right _ _
  funext q
  have hpg : ∀ θ : GenX.ParG (K S d T), GenX.pg θ q s t = θ s t q := fun θ => by
    unfold GenX.pg
    simp only [s.isLt, t.isLt, ↓reduceDIte]
  rw [← hpg (thStar c T Of), ← hpg (thStar c T Of')]
  unfold thStar
  rw [pg_thetaStarGM_stage (aMat S d T) (aTr S d) _ _ _ hk q hs ht,
    pg_thetaStarGM_stage (aMat S d T) (aTr S d) _ _ _ hk q hs ht,
    thetaStarG_congr (aMat S d T) (aTr S d) (fun _ => 1) (K S d T) k
      (fun j hj => idealPhi_fam h j (by omega)) (fun j hj => idealPsi_fam h j (by omega))]

lemma star_fam (ξ : Fin (K S d T) → ℝ) :
    Agree (E + 1) (uStar c T Of ξ) (uStar c T Of' ξ) ∧ Agree (E + 1) (mStar c T Of) (mStar c T Of') ∧
      Agree E (zStar c T Of ξ) (zStar c T Of' ξ) := by
  have hu : Agree (E + 1) (uStar c T Of ξ) (uStar c T Of' ξ) := by
    intro b hb
    unfold uStar eg
    by_cases hK : b < K S d T
    · simp only [hK, ↓reduceDIte]
      exact zG_lt_congr (aMat S d T) (aTr S d) _ (min_le_right _ _) (fun j hj => idealPhi_fam h j (by omega)) _ _
        (fun s t hs ht => thStar_fam h T s t hs ht) ξ ⟨b, hK⟩ (lt_min hb hK)
    · simp only [hK, ↓reduceDIte]
  have hm : Agree (E + 1) (mStar c T Of) (mStar c T Of') := by
    intro b hb
    unfold mStar GenX.pg
    by_cases hK : b < K S d T
    · simp only [hK, ↓reduceDIte]
      rw [thStar_fam h T ⟨b, hK⟩ ⟨b, hK⟩ (lt_min hb hK) (lt_min hb hK)]
    · simp only [hK, ↓reduceDIte]
  refine ⟨hu, hm, fun e he => ?_⟩
  unfold zStar
  rw [idealZ_congr Of e (u' := uStar c T Of' ξ) (m' := mStar c T Of') (hu.mono (by omega)) (hm.mono (by omega))]
  exact idealZ_fam h _ _ e he

end Agree

lemma PhiRow_fam {c : Cfg S d} (T : ℕ) (o : Outer) (t : ℕ) (p : Fin S) {Of Of' : OuterFns S}
    (h : FamAgree (d := d) (idx (oSlot o t p : Slot S d)) Of Of') : PhiRow c T Of o t p = PhiRow c T Of' o t p := by
  funext ξ
  obtain ⟨hu, -, hz⟩ := star_fam h T ξ
  have hb := base_le_idx (oSlot o t p : Slot S d)
  exact oRow_congr o t p (hu.mono (by omega)) (hz.mono hb)

/-! ### Regularity of the limit rows and of the limit outer functions -/

lemma embA_pl {t : ℕ} (k : Fin (t * S + t * S + 1)) :
    PseudoLipschitz (fun a : Fin (t * S) → ℝ => embA a k) 1 0 := by
  unfold embA
  by_cases hk : (k : ℕ) < t * S
  · simp only [hk, ↓reduceDIte]
    exact Programs.pseudoLipschitz_coord _
  · simp only [hk, ↓reduceDIte]
    intro u u'
    simp

section Reg

variable {c : Cfg S d} (hc : Reg c) (T : ℕ) {Of : OuterFns S} (hO : OuterPL Of)
include hc hO

lemma plx_uStar (b : ℕ) : Plx fun ξ => uStar c T Of ξ b := by
  unfold uStar eg
  by_cases hK : b < K S d T
  · simp only [hK, ↓reduceDIte]
    obtain ⟨L, p, hpl⟩ := LocPL.pl_at (locPL_comp_zGM (aMat S d T) (aTr S d) (fun _ => 1) (idealPhi c Of)
      (jointPL_idealPhi hc hO) (thStar c T Of) (Programs.pseudoLipschitz_coord ⟨b, hK⟩))
    exact LocPL.of_pl hpl
  · simp only [hK, ↓reduceDIte]
    exact plx_const 0

lemma plx_zStar (e : ℕ) : Plx fun ξ => zStar c T Of ξ e :=
  plx_idealZ hc hO (U := uStar c T Of) (M := fun _ => mStar c T Of) (plx_uStar hc T hO) (fun _ => plx_const _) e

lemma PhiRow_pl (o : Outer) (t : ℕ) (p : Fin S) (k : Fin (t * S + t * S + 1)) :
    ∃ (L : ℝ) (q : ℕ), PseudoLipschitz (fun ξ => PhiRow c T Of o t p ξ k) L q :=
  (plx_oRow hc (plx_uStar hc T hO) (E := idx (oSlot o t p : Slot S d) + 1) (fun e _ => plx_zStar hc T hO e)
    o t p ((base_le_idx _).trans (Nat.le_succ _)) k).pl

lemma Form_pl (o : Outer) (t : ℕ) (p : Fin S) : ∃ L, PseudoLipschitz (Form c T Of o t p) L 0 := by
  obtain ⟨hcont, hmom⟩ := AdamMlp.gauss_row_regular _ (PhiRow_pl hc T hO o t p)
  obtain ⟨B, L, -, hQ⟩ := regular_Q hc t
  have h1 := Outer.outerLim_pl (stdPi (K S d T)) (PhiRow c T Of o t p) hcont.measurable.aemeasurable hmom hQ
  exact ⟨_, Outer.pl_comp_lip h1 embA_pl⟩

end Reg

/-! ### Construction by recursion over the event index -/

section Construct

variable (c : Cfg S d) (T : ℕ)

/-- Extend a flat history by zeros. -/
def extV {t : ℕ} (a : Fin (t * S) → ℝ) : ℕ → ℝ := fun k => if h : k < t * S then a ⟨k, h⟩ else 0

/-- Read a family from a sequence O over the event indices. -/
def famOf (O : ℕ → (ℕ → ℝ) → ℝ) : OuterFns S := fun o t p a => O (idx (oSlot o t p : Slot S d)) (extV a)

/-- The recursion: the outer function at event e from the limit of the program whose earlier ones are defined. -/
def outerRec (e : ℕ) (h : ℕ → ℝ) : ℝ :=
  match dec (S := S) (d := d) e with
  | some (.zf μ t p) => Form c T (famOf (d := d) fun e' => if _he : e' < e then outerRec e' else fun _ => 0)
      (.fwd μ) t p (fun k => h k)
  | some (.za t p) => Form c T (famOf (d := d) fun e' => if _he : e' < e then outerRec e' else fun _ => 0)
      .bwd t p (fun k => h k)
  | _ => 0
termination_by e
decreasing_by all_goals exact _he

/-- The truncation of the recursion below e. -/
def trunc (e : ℕ) : ℕ → (ℕ → ℝ) → ℝ := fun e' => if e' < e then outerRec c T e' else fun _ => 0

/-- The constructed family. -/
def Ostar : OuterFns S := famOf (d := d) (outerRec c T)

lemma extV_apply {t : ℕ} (a : Fin (t * S) → ℝ) : (fun k : Fin (t * S) => extV a k) = a := by
  funext k
  simp [extV, k.isLt]

lemma outerRec_slot (o : Outer) (t : ℕ) (p : Fin S) (h : ℕ → ℝ) :
    outerRec c T (idx (oSlot o t p : Slot S d)) h =
      Form c T (famOf (d := d) (trunc c T (idx (oSlot o t p : Slot S d)))) o t p (fun k => h k) := by
  rw [outerRec]
  cases o <;> simp only [oSlot, dec_idx] <;> rfl

lemma Ostar_eq (o : Outer) (t : ℕ) (p : Fin S) :
    Ostar c T o t p = Form c T (famOf (d := d) (trunc c T (idx (oSlot o t p : Slot S d)))) o t p := by
  funext a
  show outerRec c T _ (extV a) = _
  rw [outerRec_slot, extV_apply]

lemma famOf_trunc (e : ℕ) (o : Outer) (t : ℕ) (p : Fin S) :
    famOf (d := d) (trunc c T e) o t p = if idx (oSlot o t p : Slot S d) < e then Ostar c T o t p else fun _ => 0 := by
  funext a
  unfold famOf trunc
  split_ifs <;> rfl

lemma agree_trunc (e : ℕ) : FamAgree (d := d) e (famOf (d := d) (trunc c T e)) (Ostar c T) := fun o t p he => by
  simp only [famOf_trunc, he, ↓reduceIte]

/-- **The constructed family is consistent.** -/
theorem consistent_star : Consistent c T (Ostar c T) := by
  intro o t p a
  rw [Ostar_eq]
  unfold Form
  rw [PhiRow_fam T o t p (agree_trunc c T _)]

variable {c}

/-- **The constructed outer functions are Lipschitz.** -/
theorem outerPL_star (hc : Reg c) : OuterPL (Ostar c T) := by
  have key : ∀ e, ∀ o t p, idx (oSlot o t p : Slot S d) = e → ∃ L, PseudoLipschitz (Ostar c T o t p) L 0 := by
    intro e
    induction e using Nat.strong_induction_on with
    | _ e ih =>
    intro o t p he
    have hO : OuterPL (famOf (d := d) (trunc c T e)) := fun o' t' p' => by
      rw [famOf_trunc]
      split_ifs with h'
      · exact ih _ h' o' t' p' rfl
      · exact ⟨0, fun u u' => by simp⟩
    rw [Ostar_eq, he]
    exact Form_pl hc T hO o t p
  exact fun o t p => key _ o t p rfl

/-- **A consistent family of Lipschitz limit outer functions exists.** -/
theorem exists_consistent (hc : Reg c) : ∃ Of : OuterFns S, OuterPL Of ∧ Consistent c T Of :=
  ⟨Ostar c T, outerPL_star T hc, consistent_star c T⟩

end Construct

end TensorEngine.Programs.AttentionAdam.Prog
