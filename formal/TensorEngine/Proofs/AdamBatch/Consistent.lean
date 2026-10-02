/- The limit outer functions of the batch Adam program: consistency and existence.

   For a pair (Fs, Gs) of outer functions, the ideal program (`idealPhi`, `idealPsi`) has the NETSOR⊤+ limit
   parameters `thStar`, limit G-var row `uStar ξ` (ξ ~ N(0, I_K)), stored limit moments `mStar`, limit events
   `zStar ξ` and limit rows `PhiF t b ξ`, `PhiG t b ξ`. The pair is CONSISTENT when Fs t b, Gs t b are the limits of
   the outer averages under this limit law: Fs t b a = E QF(a, PhiF t b) and Gs t b a = E QG(a, PhiG t b)
   (`Outer.outerLim`, `Fform`, `Gform`). A consistent pair with Lipschitz components exists (`exists_consistent`): the
   functions are defined by recursion over the events (`outerRec`), each from the limit of the program whose earlier
   outer functions are already defined, using that the limit of the instructions an event reads depends only on the
   earlier outer functions (`star_agree`, from `GenX.thetaStarG_congr`, `GenX.zG_lt_congr`). -/
import TensorEngine.Proofs.AdamBatch.OuterDefs
import TensorEngine.Proofs.Programs.Adam.ThetaCongr

open MeasureTheory Finset

set_option linter.deprecated false

noncomputable section

namespace TensorEngine.Programs.AdamBatch

open GenX Limits

variable {d : ℕ}

/-! ### The limit of the ideal program of a pair -/

section Pair

variable (c : Cfg d) (T : ℕ) (Fs Gs : OuterFns c.B)

/-- The limit parameters of the ideal program. -/
def thStar : GenX.ParG (K c.B d T) :=
  GenX.thetaStarG (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) (K c.B d T) (K c.B d T)

/-- The limit G-var row (by index) at the Gaussian row ξ. -/
def uStar (ξ : Fin (K c.B d T) → ℝ) : ℕ → ℝ :=
  eg (GenX.zG (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) (K c.B d T) (thStar c T Fs Gs) ξ)

/-- The stored limit moments (by index). -/
def mStar : ℕ → ℝ := fun b => GenX.pg (thStar c T Fs Gs) 4 b b

/-- The limit events at ξ. -/
def zStar (ξ : Fin (K c.B d T) → ℝ) : ℕ → ℝ := idealZ c Fs Gs (uStar c T Fs Gs ξ) (mStar c T Fs Gs)

/-- The limit forward / transposed rows of slot (t, b). -/
def PhiF (t b : ℕ) (ξ : Fin (K c.B d T) → ℝ) : Fin (t * c.B + t * c.B + 1) → ℝ :=
  rowF c t b (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ)
def PhiG (t b : ℕ) (ξ : Fin (K c.B d T) → ℝ) : Fin (t * c.B + t * c.B + 1) → ℝ :=
  rowG c t b (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ)

/-- Embeddings of a (flat) history into the outer row coordinates read by QF (first block) and QG (middle block). -/
def embA (t : ℕ) (a : Fin (t * c.B) → ℝ) : Fin (t * c.B + t * c.B + 1) → ℝ := fun e =>
  if h : (e : ℕ) < t * c.B then a ⟨e, h⟩ else 0
def embB (t : ℕ) (b : Fin (t * c.B) → ℝ) : Fin (t * c.B + t * c.B + 1) → ℝ := fun e =>
  if h : t * c.B ≤ (e : ℕ) ∧ (e : ℕ) < t * c.B + t * c.B then b ⟨e - t * c.B, by omega⟩ else 0

/-- The limit of the forward outer average: E[Uf(P(a, X1_(<t))) X1_(t,b)]. -/
def Fform (t b : ℕ) (a : Fin (t * c.B) → ℝ) : ℝ :=
  Outer.outerLim (stdPi (K c.B d T)) (PhiF c T Fs Gs t b) (QF c t) (embA c t a)

/-- The limit of the transposed outer average: E[Uf(P(Δ_(<t), b)) Δ_(t,b)]. -/
def Gform (t b : ℕ) (a : Fin (t * c.B) → ℝ) : ℝ :=
  Outer.outerLim (stdPi (K c.B d T)) (PhiG c T Fs Gs t b) (QG c t) (embB c t a)

/-- The pair is consistent: each outer function is the limit of its outer average under the limit law of the
    ideal program it defines. -/
def Consistent : Prop :=
  (∀ t b, b < c.B → ∀ a, Fs t b a = Fform c T Fs Gs t b a) ∧ (∀ t b, b < c.B → ∀ a, Gs t b a = Gform c T Fs Gs t b a)

end Pair

section Emb

variable {c : Cfg d}

lemma embA_iA (t : ℕ) (a : Fin (t * c.B) → ℝ) (s : Fin t) (b' : Fin c.B) :
    embA c t a (iA c.B t s b') = a ⟨s * c.B + b', by have := slot_lt (B := c.B) (r := s) (t := t) (b := b') s.isLt b'.isLt; omega⟩ := by
  have := slot_lt (B := c.B) (r := s) (t := t) (b := b') s.isLt b'.isLt
  unfold embA iA
  simp [this]

lemma embB_iB (t : ℕ) (a : Fin (t * c.B) → ℝ) (s : Fin t) (b' : Fin c.B) :
    embB c t a (iB c.B t s b') = a ⟨s * c.B + b', by have := slot_lt (B := c.B) (r := s) (t := t) (b := b') s.isLt b'.isLt; omega⟩ := by
  have := slot_lt (B := c.B) (r := s) (t := t) (b := b') s.isLt b'.isLt
  unfold embB iB
  have h1 : t * c.B ≤ t * c.B + (s * c.B + b') := by omega
  have h2 : t * c.B + (s * c.B + b') < t * c.B + t * c.B := by omega
  simp only [h1, h2, and_self, dif_pos]
  congr 2
  omega

end Emb

/-! ### Two pairs that agree on the events below E -/

/-- (Fs, Gs) and (Fs', Gs') agree on the events below E. -/
def PairAgree {B : ℕ} (E : ℕ) (Fs Gs Fs' Gs' : OuterFns B) : Prop :=
  (∀ t b, b < B → 3 * (t * B + b) < E → Fs t b = Fs' t b) ∧ (∀ t b, b < B → 3 * (t * B + b) + 2 < E → Gs t b = Gs' t b)

section Agree

variable {c : Cfg d} {E : ℕ} {Fs Gs Fs' Gs' : OuterFns c.B} (h : PairAgree E Fs Gs Fs' Gs')
include h

lemma idealZ_pair (u m : ℕ → ℝ) : ∀ e < E, idealZ c Fs Gs u m e = idealZ c Fs' Gs' u m e := by
  intro e
  induction e using Nat.strong_induction_on with
  | _ e ih =>
  intro he
  rw [idealZ_eq, idealZ_eq]
  unfold evIdeal
  have hdec := slot_decomp c.B (e / 3)
  have hle := tOf_mul_le c.B (e / 3)
  have hbB := bOf_lt c.Bpos (e / 3)
  by_cases h0 : e % 3 = 0
  · rw [if_pos h0, if_pos h0, h.1 _ _ hbB (by omega)]
    congr 1
    funext r
    have hrt := r.isLt
    have hr1 := tOf_lt (B := c.B) (p := r) hrt
    have hr2 := bOf_lt c.Bpos (r : ℕ)
    have hr3 := slot_decomp c.B (r : ℕ)
    unfold histD
    exact dd_congr _ _ _ _ _ _ (fun _ _ => rfl) fun e' he' =>
      ih e' (by unfold eO tOf bOf at *; omega) (by unfold eO tOf bOf at *; omega)
  rw [if_neg h0, if_neg h0]
  by_cases h1 : e % 3 = 1
  · rw [if_pos h1, if_pos h1]
  rw [if_neg h1, if_neg h1, h.2 _ _ hbB (by omega)]
  congr 1
  funext r
  have hrt := r.isLt
  have hr1 := tOf_lt (B := c.B) (p := r) hrt
  have hr3 := slot_decomp c.B (r : ℕ)
  unfold histX
  have := slot_succ_le (B := c.B) (s := tOf c.B r) (t := tOf c.B (e / 3)) hr1
  exact x1_congr _ _ _ _ _ _ (fun _ _ => rfl) fun e' he' =>
    ih e' (by unfold tOf at *; omega) (by unfold tOf at *; omega)

lemma idealPhi_agree : ∀ j ≤ E + (d + 1), idealPhi c Fs Gs j = idealPhi c Fs' Gs' j := by
  intro j hj
  funext m u
  unfold idealPhi
  exact phiRow_congr j _ _ _ _ (fun _ _ => rfl) fun e he => idealZ_pair h _ _ e (by omega)

lemma idealPsi_agree : ∀ j ≤ E + (d + 1), idealPsi c Fs Gs j = idealPsi c Fs' Gs' j := by
  intro j hj
  funext m u
  unfold idealPsi
  exact psiRow_congr j _ _ _ _ (fun _ _ => rfl) fun e he => idealZ_pair h _ _ e (by omega)

variable (T : ℕ)

lemma thStar_agree (s t : Fin (K c.B d T)) (hs : (s : ℕ) < min (E + (d + 1) + 1) (K c.B d T))
    (ht : (t : ℕ) < min (E + (d + 1) + 1) (K c.B d T)) :
    thStar c T Fs Gs s t = thStar c T Fs' Gs' s t := by
  set k := min (E + (d + 1) + 1) (K c.B d T)
  have hk : k ≤ K c.B d T := min_le_right _ _
  have hkE : k ≤ E + (d + 1) + 1 := min_le_left _ _
  funext q
  have hpg : ∀ θ : GenX.ParG (K c.B d T), GenX.pg θ q s t = θ s t q := fun θ => by
    unfold GenX.pg; rw [dif_pos s.isLt, dif_pos t.isLt]
  rw [← hpg (thStar c T Fs Gs), ← hpg (thStar c T Fs' Gs')]
  unfold thStar
  rw [pg_thetaStarGM_stage (aMat c.B d T) (aTr d) _ _ _ hk q hs ht,
    pg_thetaStarGM_stage (aMat c.B d T) (aTr d) _ _ _ hk q hs ht,
    GenX.thetaStarG_congr (aMat c.B d T) (aTr d) (fun _ => 1) (K c.B d T) k
      (fun j hj => idealPhi_agree h j (by omega)) (fun j hj => idealPsi_agree h j (by omega))]

lemma star_agree (ξ : Fin (K c.B d T) → ℝ) :
    (∀ b < E + (d + 1) + 1, uStar c T Fs Gs ξ b = uStar c T Fs' Gs' ξ b) ∧
      (∀ b < E + (d + 1) + 1, mStar c T Fs Gs b = mStar c T Fs' Gs' b) ∧
      (∀ e < E, zStar c T Fs Gs ξ e = zStar c T Fs' Gs' ξ e) := by
  have hu : ∀ b < E + (d + 1) + 1, uStar c T Fs Gs ξ b = uStar c T Fs' Gs' ξ b := by
    intro b hb
    unfold uStar eg
    by_cases hK : b < K c.B d T
    · rw [dif_pos hK, dif_pos hK]
      exact zG_lt_congr (aMat c.B d T) (aTr d) _ (min_le_right _ _) (fun j hj => idealPhi_agree h j (by omega)) _ _
        (fun s t hs ht => thStar_agree h T s t hs ht) ξ ⟨b, hK⟩ (lt_min hb hK)
    · rw [dif_neg hK, dif_neg hK]
  have hm : ∀ b < E + (d + 1) + 1, mStar c T Fs Gs b = mStar c T Fs' Gs' b := by
    intro b hb
    unfold mStar GenX.pg
    by_cases hK : b < K c.B d T
    · rw [dif_pos hK, dif_pos hK, dif_pos hK, dif_pos hK,
        thStar_agree h T ⟨b, hK⟩ ⟨b, hK⟩ (lt_min hb hK) (lt_min hb hK)]
    · rw [dif_neg hK, dif_neg hK]
  refine ⟨hu, hm, fun e he => ?_⟩
  unfold zStar
  rw [idealZ_congr Fs Gs _ (uStar c T Fs' Gs' ξ) _ (mStar c T Fs' Gs') e (fun b hb => hu b (by omega))
    (fun b hb => hm b (by omega))]
  exact idealZ_pair h _ _ e he

end Agree

lemma PhiF_agree {c : Cfg d} (T t b : ℕ) (hb : b < c.B) {Fs Gs Fs' Gs' : OuterFns c.B}
    (h : PairAgree (3 * (t * c.B + b)) Fs Gs Fs' Gs') : PhiF c T Fs Gs t b = PhiF c T Fs' Gs' t b := by
  funext ξ e
  obtain ⟨hu, -, hz⟩ := star_agree h T ξ
  unfold PhiF rowF
  have hbB := bOf_lt c.Bpos (e : ℕ)
  split_ifs with h1 h2
  · have hr1 : (e : ℕ) / c.B < t := tOf_lt (B := c.B) (p := e) h1
    have hr3 := slot_decomp c.B (e : ℕ)
    have hm := slot_succ_le (B := c.B) (s := (e : ℕ) / c.B) (t := t) hr1
    exact dd_congr _ _ _ _ _ _ (fun i hi => hu i (by unfold fI at hi; unfold tOf bOf at *; omega))
      fun e' he' => hz e' (by unfold eO at he'; unfold tOf bOf at *; omega)
  · have hr1 : ((e : ℕ) - t * c.B) / c.B < t := by
      have : (e : ℕ) - t * c.B < t * c.B := by omega
      exact tOf_lt (B := c.B) (p := (e : ℕ) - t * c.B) this
    have hm := slot_succ_le (B := c.B) (s := ((e : ℕ) - t * c.B) / c.B) (t := t) hr1
    have hm2 := slot_mono (B := c.B) (s := ((e : ℕ) - t * c.B) / c.B) (t := t) hr1.le
    exact x1_congr _ _ _ _ _ _ (fun i hi => hu i (by unfold sI at hi; omega))
      fun e' he' => hz e' (by omega)
  · exact x1_congr _ _ _ _ _ _ (fun i hi => hu i (by unfold sI at hi; omega)) fun e' he' => hz e' (by omega)

lemma PhiG_agree {c : Cfg d} (T t b : ℕ) (hb : b < c.B) {Fs Gs Fs' Gs' : OuterFns c.B}
    (h : PairAgree (3 * (t * c.B + b) + 2) Fs Gs Fs' Gs') : PhiG c T Fs Gs t b = PhiG c T Fs' Gs' t b := by
  funext ξ e
  obtain ⟨hu, -, hz⟩ := star_agree h T ξ
  unfold PhiG rowG
  have hbB := bOf_lt c.Bpos (e : ℕ)
  split_ifs with h1 h2
  · have hr1 : (e : ℕ) / c.B < t := tOf_lt (B := c.B) (p := e) h1
    have hr3 := slot_decomp c.B (e : ℕ)
    have hm := slot_succ_le (B := c.B) (s := (e : ℕ) / c.B) (t := t) hr1
    exact dd_congr _ _ _ _ _ _ (fun i hi => hu i (by unfold fI at hi; unfold tOf bOf at *; omega))
      fun e' he' => hz e' (by unfold eO at he'; unfold tOf bOf at *; omega)
  · have hr1 : ((e : ℕ) - t * c.B) / c.B < t := by
      have : (e : ℕ) - t * c.B < t * c.B := by omega
      exact tOf_lt (B := c.B) (p := (e : ℕ) - t * c.B) this
    have hm := slot_succ_le (B := c.B) (s := ((e : ℕ) - t * c.B) / c.B) (t := t) hr1
    have hm2 := slot_mono (B := c.B) (s := ((e : ℕ) - t * c.B) / c.B) (t := t) hr1.le
    exact x1_congr _ _ _ _ _ _ (fun i hi => hu i (by unfold sI at hi; omega))
      fun e' he' => hz e' (by omega)
  · exact dd_congr _ _ _ _ _ _ (fun i hi => hu i (by unfold fI at hi; omega))
      fun e' he' => hz e' (by unfold eO at he'; omega)

/-! ### Regularity of the limit rows and of the limit outer functions -/

lemma embA_pl {c : Cfg d} (t : ℕ) (e : Fin (t * c.B + t * c.B + 1)) :
    PseudoLipschitz (fun a : Fin (t * c.B) → ℝ => embA c t a e) 1 0 := by
  unfold embA
  by_cases hd : (e : ℕ) < t * c.B
  · simp only [dif_pos hd]; exact Programs.pseudoLipschitz_coord _
  · simp only [dif_neg hd]; intro u u'; simp

lemma embB_pl {c : Cfg d} (t : ℕ) (e : Fin (t * c.B + t * c.B + 1)) :
    PseudoLipschitz (fun a : Fin (t * c.B) → ℝ => embB c t a e) 1 0 := by
  unfold embB
  by_cases hd : t * c.B ≤ (e : ℕ) ∧ (e : ℕ) < t * c.B + t * c.B
  · simp only [dif_pos hd]; exact Programs.pseudoLipschitz_coord _
  · simp only [dif_neg hd]; intro u u'; simp

section Reg

variable {c : Cfg d} (hc : Reg c) (T : ℕ) {Fs Gs : OuterFns c.B} (hF : OuterPL Fs) (hG : OuterPL Gs)
include hc hF hG

lemma plx_uStar (b : ℕ) : Plx fun ξ => uStar c T Fs Gs ξ b := by
  unfold uStar eg
  by_cases hK : b < K c.B d T
  · simp only [dif_pos hK]
    obtain ⟨L, p, hpl⟩ := LocPL.pl_at (locPL_comp_zGM (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs)
      (jointPL_idealPhi hc hF hG) (thStar c T Fs Gs) (Programs.pseudoLipschitz_coord ⟨b, hK⟩))
    exact LocPL.of_pl hpl
  · simp only [dif_neg hK]
    exact plx_const 0

lemma plx_zStar (e : ℕ) : Plx fun ξ => zStar c T Fs Gs ξ e :=
  plx_idealZ hc hF hG (U := uStar c T Fs Gs) (M := fun _ => mStar c T Fs Gs) (plx_uStar hc T hF hG)
    (fun b => plx_const _) e

lemma PhiF_pl (t b : ℕ) (e : Fin (t * c.B + t * c.B + 1)) :
    ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (fun ξ => PhiF c T Fs Gs t b ξ e) L p :=
  (plx_rowF hc (plx_uStar hc T hF hG) (plx_zStar hc T hF hG) t b e).pl

lemma PhiG_pl (t b : ℕ) (hb : b < c.B) (e : Fin (t * c.B + t * c.B + 1)) :
    ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (fun ξ => PhiG c T Fs Gs t b ξ e) L p :=
  (plx_rowG hc (plx_uStar hc T hF hG) (plx_zStar hc T hF hG) t b hb e).pl

lemma Fform_pl (t b : ℕ) : ∃ L, PseudoLipschitz (Fform c T Fs Gs t b) L 0 := by
  obtain ⟨hcont, hmom⟩ := AdamMlp.gauss_row_regular _ (PhiF_pl hc T hF hG t b)
  obtain ⟨B, L, -, hQ⟩ := regular_QF hc t
  have h1 := Outer.outerLim_pl (stdPi (K c.B d T)) (PhiF c T Fs Gs t b) hcont.measurable.aemeasurable hmom hQ
  exact ⟨_, Outer.pl_comp_lip h1 (embA_pl t)⟩

lemma Gform_pl (t b : ℕ) (hb : b < c.B) : ∃ L, PseudoLipschitz (Gform c T Fs Gs t b) L 0 := by
  obtain ⟨hcont, hmom⟩ := AdamMlp.gauss_row_regular _ (PhiG_pl hc T hF hG t b hb)
  obtain ⟨B, L, -, hQ⟩ := regular_QG hc t
  have h1 := Outer.outerLim_pl (stdPi (K c.B d T)) (PhiG c T Fs Gs t b) hcont.measurable.aemeasurable hmom hQ
  exact ⟨_, Outer.pl_comp_lip h1 (embB_pl t)⟩

end Reg

/-! ### Construction by recursion over the events -/

section Construct

variable (c : Cfg d) (T : ℕ)

/-- Extend a flat history by zeros. -/
def extV {t : ℕ} (a : Fin (t * c.B) → ℝ) : ℕ → ℝ := fun r => if h : r < t * c.B then a ⟨r, h⟩ else 0

/-- Read a pair from a sequence O of outer functions indexed by event (3(tB + b): Fs t b, 3(tB + b) + 2: Gs t b). -/
def pairF (O : ℕ → (ℕ → ℝ) → ℝ) : OuterFns c.B := fun t b a => O (3 * (t * c.B + b)) (extV c a)
def pairG (O : ℕ → (ℕ → ℝ) → ℝ) : OuterFns c.B := fun t b a => O (3 * (t * c.B + b) + 2) (extV c a)

/-- The recursion: entry q from the limit of the program whose entries below q are already defined. -/
def outerRec (q : ℕ) (h : ℕ → ℝ) : ℝ :=
  if q % 3 = 0 then
    Fform c T (pairF c fun q' => if hq : q' < q then outerRec q' else fun _ => 0)
      (pairG c fun q' => if hq : q' < q then outerRec q' else fun _ => 0) (tOf c.B (q / 3)) (bOf c.B (q / 3))
      (fun r => h r)
  else if q % 3 = 2 then
    Gform c T (pairF c fun q' => if hq : q' < q then outerRec q' else fun _ => 0)
      (pairG c fun q' => if hq : q' < q then outerRec q' else fun _ => 0) (tOf c.B (q / 3)) (bOf c.B (q / 3))
      (fun r => h r)
  else 0
termination_by q
decreasing_by all_goals exact hq

/-- The truncation of the recursion below q. -/
def trunc (q : ℕ) : ℕ → (ℕ → ℝ) → ℝ := fun q' => if q' < q then outerRec c T q' else fun _ => 0

/-- The constructed pair. -/
def Fstar : OuterFns c.B := pairF c (outerRec c T)
def Gstar : OuterFns c.B := pairG c (outerRec c T)

lemma outerRec_eq (q : ℕ) (h : ℕ → ℝ) :
    outerRec c T q h = if q % 3 = 0 then
      Fform c T (pairF c (trunc c T q)) (pairG c (trunc c T q)) (tOf c.B (q / 3)) (bOf c.B (q / 3)) (fun r => h r)
    else if q % 3 = 2 then
      Gform c T (pairF c (trunc c T q)) (pairG c (trunc c T q)) (tOf c.B (q / 3)) (bOf c.B (q / 3)) (fun r => h r)
    else 0 := by
  rw [outerRec]
  simp only [dite_eq_ite]
  rfl

lemma extV_apply {t : ℕ} (a : Fin (t * c.B) → ℝ) : (fun r : Fin (t * c.B) => extV c a r) = a := by
  funext r; unfold extV; rw [dif_pos r.isLt]

lemma Fstar_eq (t b : ℕ) (hb : b < c.B) :
    Fstar c T t b = Fform c T (pairF c (trunc c T (3 * (t * c.B + b)))) (pairG c (trunc c T (3 * (t * c.B + b)))) t b := by
  funext a
  show outerRec c T (3 * (t * c.B + b)) (extV c a) = _
  rw [outerRec_eq, if_pos (by omega), show 3 * (t * c.B + b) / 3 = t * c.B + b by omega, tOf_slot hb, bOf_slot hb,
    extV_apply]

lemma Gstar_eq (t b : ℕ) (hb : b < c.B) :
    Gstar c T t b = Gform c T (pairF c (trunc c T (3 * (t * c.B + b) + 2))) (pairG c (trunc c T (3 * (t * c.B + b) + 2)))
      t b := by
  funext a
  show outerRec c T (3 * (t * c.B + b) + 2) (extV c a) = _
  rw [outerRec_eq, if_neg (by omega), if_pos (by omega), show (3 * (t * c.B + b) + 2) / 3 = t * c.B + b by omega,
    tOf_slot hb, bOf_slot hb, extV_apply]

lemma pairF_trunc (q t b : ℕ) :
    pairF c (trunc c T q) t b = if 3 * (t * c.B + b) < q then Fstar c T t b else fun _ => 0 := by
  funext a
  unfold pairF trunc
  split_ifs <;> rfl

lemma pairG_trunc (q t b : ℕ) :
    pairG c (trunc c T q) t b = if 3 * (t * c.B + b) + 2 < q then Gstar c T t b else fun _ => 0 := by
  funext a
  unfold pairG trunc
  split_ifs <;> rfl

lemma agree_F (t b : ℕ) : PairAgree (3 * (t * c.B + b)) (pairF c (trunc c T (3 * (t * c.B + b))))
    (pairG c (trunc c T (3 * (t * c.B + b)))) (Fstar c T) (Gstar c T) :=
  ⟨fun t' b' _ ht => by rw [pairF_trunc, if_pos ht], fun t' b' _ ht => by rw [pairG_trunc, if_pos (by omega)]⟩

lemma agree_G (t b : ℕ) : PairAgree (3 * (t * c.B + b) + 2) (pairF c (trunc c T (3 * (t * c.B + b) + 2)))
    (pairG c (trunc c T (3 * (t * c.B + b) + 2))) (Fstar c T) (Gstar c T) :=
  ⟨fun t' b' _ ht => by rw [pairF_trunc, if_pos (by omega)], fun t' b' _ ht => by rw [pairG_trunc, if_pos ht]⟩

/-- **The constructed pair is consistent.** -/
theorem consistent_star : Consistent c T (Fstar c T) (Gstar c T) := by
  refine ⟨fun t b hb a => ?_, fun t b hb a => ?_⟩
  · rw [Fstar_eq c T t b hb]
    unfold Fform
    rw [PhiF_agree T t b hb (agree_F c T t b)]
  · rw [Gstar_eq c T t b hb]
    unfold Gform
    rw [PhiG_agree T t b hb (agree_G c T t b)]

variable {c}

lemma zero_pl {m : ℕ} : ∃ L, PseudoLipschitz (fun _ : Fin m → ℝ => (0 : ℝ)) L 0 := ⟨0, fun u u' => by simp⟩

/-- **The constructed outer functions are Lipschitz.** -/
theorem outerPL_star (hc : Reg c) : OuterPL (Fstar c T) ∧ OuterPL (Gstar c T) := by
  have key : ∀ q, ∀ t b, b < c.B →
      (3 * (t * c.B + b) = q → ∃ L, PseudoLipschitz (Fstar c T t b) L 0) ∧
      (3 * (t * c.B + b) + 2 = q → ∃ L, PseudoLipschitz (Gstar c T t b) L 0) := by
    intro q
    induction q using Nat.strong_induction_on with
    | _ q ih =>
    intro t b hb
    constructor
    · intro hq
      have hF : OuterPL (pairF c (trunc c T q)) := fun t' b' hb' => by
        rw [pairF_trunc]
        split_ifs with h
        · exact (ih _ h t' b' hb').1 rfl
        · exact zero_pl
      have hG : OuterPL (pairG c (trunc c T q)) := fun t' b' hb' => by
        rw [pairG_trunc]
        split_ifs with h
        · exact (ih _ h t' b' hb').2 rfl
        · exact zero_pl
      rw [Fstar_eq c T t b hb, hq]
      exact Fform_pl hc T hF hG t b
    · intro hq
      have hF : OuterPL (pairF c (trunc c T q)) := fun t' b' hb' => by
        rw [pairF_trunc]
        split_ifs with h
        · exact (ih _ (by omega) t' b' hb').1 rfl
        · exact zero_pl
      have hG : OuterPL (pairG c (trunc c T q)) := fun t' b' hb' => by
        rw [pairG_trunc]
        split_ifs with h
        · exact (ih _ h t' b' hb').2 rfl
        · exact zero_pl
      rw [Gstar_eq c T t b hb, hq]
      exact Gform_pl hc T hF hG t b hb
  exact ⟨fun t b hb => (key _ t b hb).1 rfl, fun t b hb => (key _ t b hb).2 rfl⟩

/-- **A consistent pair of Lipschitz limit outer functions exists.** -/
theorem exists_consistent (hc : Reg c) : ∃ Fs Gs, OuterPL Fs ∧ OuterPL Gs ∧ Consistent c T Fs Gs :=
  ⟨Fstar c T, Gstar c T, (outerPL_star T hc).1, (outerPL_star T hc).2, consistent_star c T⟩

end Construct

end TensorEngine.Programs.AdamBatch
