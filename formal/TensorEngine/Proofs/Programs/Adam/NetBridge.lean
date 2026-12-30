/- The limit rows of the Adam MLP are those of the batch MLP at B = d = 1. The batch program has one more instruction
   (the transposed use of the last step, unread by the MLP), so the limits agree below the MLP's horizon
   (`limit_horizon`). The MLP's limit outer functions are the batch MLP's (`Fstar`, `Gstar`): consistent at the steps
   t ≤ T the program reads (`consistent_star`) and Lipschitz (`outerPL_star`). -/
import TensorEngine.Proofs.AdamBatch.NetRun
import TensorEngine.Proofs.AdamNet.Horizon
import TensorEngine.Proofs.Programs.Adam.BatchRows
import TensorEngine.Proofs.Programs.Adam.Consistent

open Finset MeasureTheory

noncomputable section

namespace TensorEngine.Programs.AdamMlp

open GenX
open Limits (PseudoLipschitz)

variable (T : ℕ)

lemma K_batch : AdamBatch.K 1 1 T = K T + 1 := by unfold AdamBatch.K K; ring

lemma K_le_batch : K T ≤ AdamBatch.K 1 1 T := by unfold AdamBatch.K K; omega

lemma aTr_b : AdamBatch.aTr 1 = aTr := by
  funext k
  simp [AdamBatch.aTr, aTr]

lemma isW_b (k : ℕ) : AdamBatch.IsW 1 k ↔ IsW k := Iff.rfl

lemma matAgree_b : MatAgree (aMat T) aTr (fun _ => 1) (AdamBatch.aMat 1 1 T) aTr (fun _ => 1) (K T) := fun s hs => by
  unfold aMat AdamBatch.aMat
  by_cases h : IsW s
  · simp [h, isW_b]
  · simp [h, isW_b]
    unfold K at hs
    rw [K_batch]
    unfold K
    omega

/-- Instruction 3T + 2 (the last forward W use) is the only one whose flag differs, and its direction is unread. -/
lemma quiet_b : Quiet (AdamBatch.aMat 1 1 T) (AdamBatch.aTr 1) (· = 3 * T + 2) (K T) := by
  rintro _ rfl j h1 h2
  unfold K at h2
  have hj : j = 3 * T + 3 := by omega
  subst hj
  have hW : IsW (3 * T + 2) := by unfold IsW; omega
  have hN : ¬ IsW (3 * T + 3) := by unfold IsW; omega
  unfold cls oppClass
  simp [AdamBatch.aMat, hW, hN, isW_b, Fin.ext_iff, AdamBatch.aTr, bClass]
  rw [K_batch]
  unfold K
  omega

/-- Matrices below the horizon are used again exactly as with one more instruction, except by instruction 3T + 2. -/
lemma flags_b : ∀ j < K T, j ≠ 3 * T + 2 →
    (usedLater (AdamBatch.aMat 1 1 T) (K T) j ↔ usedLater (AdamBatch.aMat 1 1 T) (AdamBatch.K 1 1 T) j) := by
  intro j hj hne
  have hKb := K_batch T
  unfold usedLater
  refine ⟨fun ⟨m, hm, h⟩ => ⟨m, by simp only [Finset.mem_Ioo] at hm ⊢; omega, h⟩, fun ⟨m, hm, h⟩ => ?_⟩
  simp only [Finset.mem_Ioo] at hm
  by_cases hmK : m < K T
  · exact ⟨m, by simp only [Finset.mem_Ioo]; omega, h⟩
  have hm' : m = K T := by omega
  subst hm'
  have hWm : IsW (K T) := by unfold IsW K; omega
  have h0 : (AdamBatch.aMat 1 1 T (K T) : ℕ) = 0 := by
    unfold AdamBatch.aMat
    simp [isW_b, hWm]
  have hWj : IsW j := by
    by_contra hn
    have := congrArg Fin.val h
    simp only [AdamBatch.aMat, isW_b, hn, hWm, ↓reduceIte, Fin.val_zero] at this
    omega
  have hjk : j < 3 * T + 2 := by
    unfold IsW at hWj
    unfold K at hj
    omega
  refine ⟨3 * T + 2, by simp only [Finset.mem_Ioo]; unfold K; omega, ?_⟩
  have hW2 : IsW (3 * T + 2) := by unfold IsW; omega
  simp [AdamBatch.aMat, isW_b, hW2, hWj]

section Star

variable {T} (c : Cfg) (Fs Gs : AdamBatch.OuterFns 1)

/-- A batch Gaussian row read on the MLP's first K coordinates. -/
abbrev rs (ξ : Fin (AdamBatch.K 1 1 T) → ℝ) : Fin (K T) → ℝ := fun i => ξ (Fin.castLE (K_le_batch T) i)

lemma idealPhi_b : AdamBatch.idealPhi (toBatch c) Fs Gs = idealPhi c (ofB Fs) (ofB Gs) :=
  funext fun k => idealPhi_toBatch c Fs Gs k

lemma idealPsi_b : AdamBatch.idealPsi (toBatch c) Fs Gs = idealPsi c (ofB Fs) (ofB Gs) :=
  funext fun k => idealPsi_toBatch c Fs Gs k

/-- **The limit G-vars and moments of the MLP are the batch MLP's at B = d = 1** (below the MLP's horizon). -/
lemma star_b (ξ : Fin (AdamBatch.K 1 1 T) → ℝ) :
    (∀ b < K T, uStar c T (ofB Fs) (ofB Gs) (rs ξ) b = AdamBatch.uStar (toBatch c) T Fs Gs ξ b) ∧
      ∀ b < K T, mStar c T (ofB Fs) (ofB Gs) b = AdamBatch.mStar (toBatch c) T Fs Gs b := by
  have h := limit_horizon (tr := aTr) (σ := fun _ => 1) (φ := idealPhi c (ofB Fs) (ofB Gs)) (ψ := idealPsi c (ofB Fs) (ofB Gs))
    (mat := aMat T) (mat' := AdamBatch.aMat 1 1 T) (K_batch T) (K_le_batch T) (matAgree_b T)
    (by simpa only [aTr_b] using quiet_b T) (flags_b T) ξ
  refine ⟨fun b hb => ?_, fun b hb => ?_⟩
  · simp only [uStar, AdamBatch.uStar, thStar, AdamBatch.thStar, idealPhi_b, idealPsi_b, aTr_b]
    exact h.1 b hb
  · simp only [mStar, AdamBatch.mStar, thStar, AdamBatch.thStar, idealPhi_b, idealPsi_b, aTr_b]
    exact h.2 b hb

end Star

section Outer

variable (c : Cfg)

/-- A batch row of length t * 1 + t * 1 + 1 as an MLP row. -/
def cv {t : ℕ} (x : Fin (t * 1 + t * 1 + 1) → ℝ) : Fin (t + t + 1) → ℝ := fun i => x (Fin.cast (by omega) i)

lemma QF_b (t : ℕ) (u w : Fin (t * 1 + t * 1 + 1) → ℝ) :
    AdamBatch.QF (toBatch c) t u w = QF c t (cv u) (cv w) := by
  unfold AdamBatch.QF QF AdamBatch.pairP
  have hU : Uf (toBatch c).ad t = Uf c t := rfl
  rw [hU]
  simp only [Fin.sum_univ_one, toBatch_B, Nat.cast_one, div_one]
  refine congrArg₂ (· * ·) (congrArg (Uf c t) (funext fun s => ?_)) ?_
  · simp only [cv]
    congr 2 <;> exact Fin.ext (by simp [AdamBatch.iA, AdamBatch.iB, iA, iB])
  · simp only [cv]
    congr 1
    exact Fin.ext (by simp [AdamBatch.iC, iC])

lemma QG_b (t : ℕ) (u w : Fin (t * 1 + t * 1 + 1) → ℝ) :
    AdamBatch.QG (toBatch c) t u w = QG c t (cv u) (cv w) := by
  unfold AdamBatch.QG QG AdamBatch.pairP
  have hU : Uf (toBatch c).ad t = Uf c t := rfl
  rw [hU]
  simp only [Fin.sum_univ_one, toBatch_B, Nat.cast_one, div_one]
  refine congrArg₂ (· * ·) (congrArg (Uf c t) (funext fun s => ?_)) ?_
  · simp only [cv]
    rw [mul_comm]
    congr 2 <;> exact Fin.ext (by simp [AdamBatch.iA, AdamBatch.iB, iA, iB])
  · simp only [cv]
    congr 1
    exact Fin.ext (by simp [AdamBatch.iC, iC])

lemma rowF_b (t : ℕ) (u z : ℕ → ℝ) : cv (AdamBatch.rowF (toBatch c) t 0 u z) = rowF c t u z := by
  funext i
  simp only [cv, AdamBatch.rowF, rowF, toBatch_B, Nat.mul_one, Nat.div_one, Nat.mod_one, Fin.val_cast]
  split_ifs
  · exact dd_toBatch c u z _
  · exact x1_toBatch c u z _
  · exact x1_toBatch c u z _

lemma rowG_b (t : ℕ) (u z : ℕ → ℝ) : cv (AdamBatch.rowG (toBatch c) t 0 u z) = rowG c t u z := by
  funext i
  simp only [cv, AdamBatch.rowG, rowG, toBatch_B, Nat.mul_one, Nat.div_one, Nat.mod_one, Fin.val_cast]
  split_ifs
  · exact dd_toBatch c u z _
  · exact x1_toBatch c u z _
  · exact dd_toBatch c u z _

/-- A flat batch history as an MLP history. -/
def ca {t : ℕ} (a : Fin (t * 1) → ℝ) : Fin t → ℝ := fun i => a (Fin.cast (by omega) i)

lemma embA_b (t : ℕ) (a : Fin (t * 1) → ℝ) : cv (AdamBatch.embA (toBatch c) t a) = embA t (ca a) := by
  funext i
  simp only [cv, AdamBatch.embA, embA, ca, toBatch_B, Nat.mul_one, Fin.val_cast]
  rfl

lemma embB_b (t : ℕ) (a : Fin (t * 1) → ℝ) : cv (AdamBatch.embB (toBatch c) t a) = embB t (ca a) := by
  funext i
  simp only [cv, AdamBatch.embB, embB, ca, toBatch_B, Nat.mul_one, Fin.val_cast]
  rfl

end Outer

section Forms

variable {T} (c : Cfg) (Fs Gs : AdamBatch.OuterFns 1)

/-- The limit events below 3T + 2 are the batch MLP's. -/
lemma zStar_b (ξ : Fin (AdamBatch.K 1 1 T) → ℝ) {e : ℕ} (he : e < 3 * T + 2) :
    zStar c T (ofB Fs) (ofB Gs) (rs ξ) e = AdamBatch.zStar (toBatch c) T Fs Gs ξ e := by
  obtain ⟨hu, hm⟩ := star_b c Fs Gs ξ
  have hK : K T = 3 * T + 4 := rfl
  unfold zStar AdamBatch.zStar
  rw [idealZ_toBatch]
  exact idealZ_congr _ _ _ _ _ _ e (fun b hb => hu b (by omega)) (fun b hb => hm b (by omega))

lemma rowF_congr (c : Cfg) (t : ℕ) (u u' z z' : ℕ → ℝ) (hu : ∀ i < 3 * t + 3, u i = u' i)
    (hz : ∀ e < 3 * t + 2, z e = z' e) : rowF c t u z = rowF c t u' z' := by
  funext d
  have := d.isLt
  unfold rowF
  split_ifs with h1 h2
  · exact dd_congr _ _ _ _ _ (fun i hi => hu i (by unfold oI at hi; omega)) fun e he => hz e (by omega)
  · exact x1_congr _ _ _ _ _ (fun i hi => hu i (by unfold fI at hi; omega)) fun e he => hz e (by omega)
  · exact x1_congr _ _ _ _ _ (fun i hi => hu i (by unfold fI at hi; omega)) fun e he => hz e (by omega)

lemma rowG_congr (c : Cfg) (t : ℕ) (u u' z z' : ℕ → ℝ) (hu : ∀ i < 3 * t + 3, u i = u' i)
    (hz : ∀ e < 3 * t + 2, z e = z' e) : rowG c t u z = rowG c t u' z' := by
  funext d
  have := d.isLt
  unfold rowG
  split_ifs with h1 h2
  · exact dd_congr _ _ _ _ _ (fun i hi => hu i (by unfold oI at hi; omega)) fun e he => hz e (by omega)
  · exact x1_congr _ _ _ _ _ (fun i hi => hu i (by unfold fI at hi; omega)) fun e he => hz e (by omega)
  · exact dd_congr _ _ _ _ _ (fun i hi => hu i (by unfold oI at hi; omega)) fun e he => hz e (by omega)

lemma phiF_b (ξ : Fin (AdamBatch.K 1 1 T) → ℝ) {t : ℕ} (ht : t ≤ T) :
    cv (AdamBatch.PhiF (toBatch c) T Fs Gs t 0 ξ) = PhiF c T (ofB Fs) (ofB Gs) t (rs ξ) := by
  obtain ⟨hu, -⟩ := star_b c Fs Gs ξ
  have hK : K T = 3 * T + 4 := rfl
  unfold AdamBatch.PhiF PhiF
  rw [rowF_b]
  exact rowF_congr c t _ _ _ _ (fun i hi => (hu i (by omega)).symm) fun e he => (zStar_b c Fs Gs ξ (by omega)).symm

lemma phiG_b (ξ : Fin (AdamBatch.K 1 1 T) → ℝ) {t : ℕ} (ht : t ≤ T) :
    cv (AdamBatch.PhiG (toBatch c) T Fs Gs t 0 ξ) = PhiG c T (ofB Fs) (ofB Gs) t (rs ξ) := by
  obtain ⟨hu, -⟩ := star_b c Fs Gs ξ
  have hK : K T = 3 * T + 4 := rfl
  unfold AdamBatch.PhiG PhiG
  rw [rowG_b]
  exact rowG_congr c t _ _ _ _ (fun i hi => (hu i (by omega)).symm) fun e he => (zStar_b c Fs Gs ξ (by omega)).symm

/-- **The limit outer averages of the MLP are the batch MLP's at B = 1.** -/
lemma Fform_b {t : ℕ} (ht : t ≤ T) (a : Fin (t * 1) → ℝ) :
    AdamBatch.Fform (toBatch c) T Fs Gs t 0 a = Fform c T (ofB Fs) (ofB Gs) t (ca a) := by
  unfold AdamBatch.Fform Fform Outer.outerLim
  rw [← integral_stdPi_restrict (K_batch T) (K_le_batch T)]
  refine integral_congr_ae (Filter.Eventually.of_forall fun ξ => ?_)
  beta_reduce
  rw [QF_b, embA_b, phiF_b c Fs Gs ξ ht]

lemma Gform_b {t : ℕ} (ht : t ≤ T) (a : Fin (t * 1) → ℝ) :
    AdamBatch.Gform (toBatch c) T Fs Gs t 0 a = Gform c T (ofB Fs) (ofB Gs) t (ca a) := by
  unfold AdamBatch.Gform Gform Outer.outerLim
  rw [← integral_stdPi_restrict (K_batch T) (K_le_batch T)]
  refine integral_congr_ae (Filter.Eventually.of_forall fun ξ => ?_)
  beta_reduce
  rw [QG_b, embB_b, phiG_b c Fs Gs ξ ht]

/-- The MLP's history as a flat batch history. -/
def fl {t : ℕ} (a : Fin t → ℝ) : Fin (t * 1) → ℝ := fun r => a ⟨r, by omega⟩

lemma ca_fl {t : ℕ} (a : Fin t → ℝ) : ca (fl a) = a := rfl

end Forms

/-- The MLP's limit outer functions: the batch MLP's at B = 1. -/
def Fstar (c : Cfg) (T : ℕ) : OuterFns := ofB (AdamBatch.Fstar (toBatch c) T)
def Gstar (c : Cfg) (T : ℕ) : OuterFns := ofB (AdamBatch.Gstar (toBatch c) T)

/-- **The limit outer functions are consistent** at the steps t ≤ T the program reads. -/
theorem consistent_star (c : Cfg) (T : ℕ) : Consistent c T (Fstar c T) (Gstar c T) :=
  have hb := AdamBatch.AsNet.consistent_star (c := toBatch c) T
  ⟨fun t ht a => (hb.1 t 0 one_pos (fl a)).trans (Fform_b c _ _ ht (fl a)),
    fun t ht b => (hb.2 t 0 one_pos (fl b)).trans (Gform_b c _ _ ht (fl b))⟩

lemma regA_b {c : Cfg} (hc : RegA c) : AdamBatch.RegA (toBatch c) :=
  ⟨hc.act, fun _ _ => hc.dl, hc.β₂pos, hc.β₂lt, hc.εpos⟩

lemma ofB_pl {Fs : AdamBatch.OuterFns 1} {t : ℕ} {L : ℝ} (h : PseudoLipschitz (Fs t 0) L 0) :
    ∃ L', PseudoLipschitz (ofB Fs t) L' 0 :=
  ⟨_, Outer.pl_comp_lip (g := fun (x : Fin t → ℝ) (r : Fin (t * 1)) => x ⟨r, by have := r.isLt; omega⟩) h
    fun _ => Programs.pseudoLipschitz_coord _⟩

/-- **The limit outer functions are Lipschitz** for act' a well-formed piecewise expression e (act' may be unbounded
    or discontinuous): an instance of `AdamNet.Net.outerPL_star` on the batch net at B = 1. -/
theorem outerPL_star {c : Cfg} {e : NonSmooth.PExpr 1} (hc : RegA c) (he : e.WF) (hde : ∀ x, e.eval ![x] = c.dact x)
    (T : ℕ) : OuterPL (Fstar c T) ∧ OuterPL (Gstar c T) := by
  have hO := AdamNet.Net.outerPL_star T (AdamBatch.AsNet.net_reg (ker := fun _ => True) (regA_b hc) he trivial)
  rw [← AdamBatch.AsNet.ofPair_star hde T] at hO
  refine ⟨fun t => ?_, fun t => ?_⟩
  · obtain ⟨L, hL⟩ := hO (AdamBatch.AsNet.h2T (toBatch c) ⟨0, one_pos⟩) () t
    have hF : AdamBatch.Fstar (toBatch c) T t 0 = AdamBatch.AsNet.ofPair (e := e) (AdamBatch.Fstar (toBatch c) T)
        (AdamBatch.Gstar (toBatch c) T) (AdamBatch.AsNet.h2T (toBatch c) ⟨0, one_pos⟩) () t :=
      funext fun x => (AdamBatch.AsNet.ofPair_h2 (e := e) (AdamBatch.Fstar (toBatch c) T)
        (AdamBatch.Gstar (toBatch c) T) ⟨0, one_pos⟩ t x).symm
    refine ofB_pl (L := L) ?_
    rw [hF]
    exact hL
  · obtain ⟨L, hL⟩ := hO (AdamBatch.AsNet.d1T (toBatch c) ⟨0, one_pos⟩) () t
    have hG : AdamBatch.Gstar (toBatch c) T t 0 = AdamBatch.AsNet.ofPair (e := e) (AdamBatch.Fstar (toBatch c) T)
        (AdamBatch.Gstar (toBatch c) T) (AdamBatch.AsNet.d1T (toBatch c) ⟨0, one_pos⟩) () t :=
      funext fun x => by
        rw [AdamBatch.AsNet.ofPair_d1]
        simp
    refine ofB_pl (L := L) ?_
    rw [hG]
    exact hL

/-- `outerPL_star` for a Lipschitz act' (the step-free expression). -/
theorem Reg.outerPL_star {c : Cfg} (hc : Reg c) (T : ℕ) : OuterPL (Fstar c T) ∧ OuterPL (Gstar c T) :=
  AdamMlp.outerPL_star hc.regA (lipWF_fnE hc.dact).wf (fun _ => rfl) T

section Rows

variable {T} (c : Cfg)

/-- **The MLP's limit rows are the batch MLP's at B = 1**: G-vars below 3T + 3 and events below 3T + 2, read on
    the first K coordinates of the batch Gaussian row. -/
lemma rows_b (ξ : Fin (AdamBatch.K 1 1 T) → ℝ) :
    (∀ b < 3 * T + 3, uStar c T (Fstar c T) (Gstar c T) (rs ξ) b = AdamBatch.uStar (toBatch c) T
      (AdamBatch.Fstar (toBatch c) T) (AdamBatch.Gstar (toBatch c) T) ξ b) ∧
    ∀ e < 3 * T + 2, zStar c T (Fstar c T) (Gstar c T) (rs ξ) e = AdamBatch.zStar (toBatch c) T
      (AdamBatch.Fstar (toBatch c) T) (AdamBatch.Gstar (toBatch c) T) ξ e :=
  ⟨fun b hb => (star_b c _ _ ξ).1 b (by unfold K; omega), fun _ he => zStar_b c _ _ ξ he⟩

end Rows

end TensorEngine.Programs.AdamMlp
