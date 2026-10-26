/- The limit pivots of the transposed uses of W in the ideal batch Adam program, from the pivots of the forward uses
   (the argument of `Adam/Pivots.lean`, `piv_all`, second half, with the slots (t, b) in place of the steps t).

   The transposed use `bI t b` has the forward use `fI t b` of its own slot before it and after every earlier
   transposed use. If the forward pivot is nonzero, the row coordinate of `fI t b` can be moved to any value without
   changing the earlier coordinates (`piv_row_update_self`), which moves h2_(t,b) and nothing else that δh2_(t,b) reads
   (`piv_shift_fI`: v_t and the output event f_(t,b) are unchanged); δh2_(t,b) = ℓ_b'(f_(t,b)) v_t act'(h2_(t,b)) then
   depends on that coordinate (act' not constant, ℓ_b' ≠ 0, v_t ≠ 0 at a row with large v_0), so by the later-use pivot
   lemma (`GenX.pivot_ne_of_dep`) its pivot is nonzero given the earlier transposed pivots. -/
import Mathlib.Analysis.Real.Sqrt
import TensorEngine.Proofs.AdamBatch.IdealPL
import TensorEngine.Proofs.Programs.Adam.OuterDefs
import TensorEngine.Proofs.Programs.General.Algebra
import TensorEngine.Proofs.Programs.General.X.MPivot

open MeasureTheory Finset

set_option linter.deprecated false

noncomputable section

namespace TensorEngine.Programs.AdamBatch

open GenX

variable {d : ℕ}

/-! ### Rows of the limit at a stage -/

section Stage

variable (c : Cfg d) (T : ℕ) (Fs Gs : OuterFns c.B)

/-- The limit parameters at stage u. -/
abbrev pTh (u : ℕ) : GenX.ParG u :=
  GenX.thetaStarG (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) (K c.B d T) u

/-- The G-var row at stage u, by index. -/
abbrev pRow (u : ℕ) (ξ : Fin u → ℝ) : ℕ → ℝ :=
  eg fun i : Fin u => GenX.zG (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) u (pTh c T Fs Gs u) ξ i

/-- The stored limit moments at stage u, by index. -/
abbrev pMom (u : ℕ) : ℕ → ℝ := eg fun b : Fin u => GenX.pg (pTh c T Fs Gs u) 4 b b

/-- The limit output f*_(t,b), as the transposed use bI t b reads it. -/
abbrev fLim (t b : ℕ) : ℝ := pMom c T Fs Gs (bI c.B d t b) (oI c.B d t b)

/-- The pivot of instruction u at its own stage is nonzero. -/
abbrev pPiv (u : ℕ) : Prop :=
  cholRec (cls (aMat c.B d T) (aTr d)) (GenX.gramG (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) u
    (pTh c T Fs Gs u)) u u ≠ 0

lemma piv_inp (u : ℕ) (ξ : Fin u → ℝ) :
    GenX.inpM (fun _ => 1) (idealPhi c Fs Gs) (pTh c T Fs Gs u) u u
        (GenX.zG (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) u (pTh c T Fs Gs u) ξ)
      = phiRow c u (pRow c T Fs Gs u ξ) (idealZ c Fs Gs (pRow c T Fs Gs u ξ) (pMom c T Fs Gs u)) := by
  unfold GenX.inpM
  rw [dif_pos le_rfl, one_mul]
  rfl

lemma piv_phi_lt {k : ℕ} (hk : k < d + 1) (m u : Fin k → ℝ) : idealPhi c Fs Gs k m u = 1 := by
  unfold idealPhi phiRow
  rw [if_neg (fun h => by omega), if_neg (fun h => by omega)]

lemma piv_gram_one {k : ℕ} (hk : k < d + 1) :
    GenX.gramG (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) k (pTh c T Fs Gs k) k k = 1 := by
  unfold GenX.gramG GenX.inpM
  simp only [dif_pos le_rfl, piv_phi_lt c Fs Gs hk, mul_one]
  simp

lemma piv_first {k : ℕ} (hk : k < d + 1) : ∀ s < k, cls (aMat c.B d T) (aTr d) s ≠ cls (aMat c.B d T) (aTr d) k := by
  intro s hs hc
  obtain ⟨hm, -⟩ := (cls_eq_iff (aMat c.B d T) (aTr d)).1 hc
  have h1 : (aMat c.B d T s : ℕ) = s + 1 := by
    unfold aMat
    rw [if_neg (by unfold IsW; omega)]
    simp only
    unfold K
    omega
  have h2 : (aMat c.B d T k : ℕ) = k + 1 := by
    unfold aMat
    rw [if_neg (by unfold IsW; omega)]
    simp only
    unfold K
    omega
  have := congrArg Fin.val hm
  omega

/-- The first d + 1 G-vars (the columns of U_0 and v_0) are the Gaussian coordinates ξ_k at every later stage. -/
lemma piv_row_first {u k : ℕ} (hk : k < d + 1) (hu : k < u) (ξ : Fin u → ℝ) :
    pRow c T Fs Gs u ξ k = ξ ⟨k, hu⟩ := by
  simp only [eg, dif_pos hu]
  have hfirst : ∀ s < k, aMat c.B d T s ≠ aMat c.B d T k := fun s hs hm =>
    piv_first c T hk s hs ((cls_eq_iff _ _).2 ⟨hm, by unfold aTr; simp only [decide_eq_decide]; omega⟩)
  rw [show (⟨k, hu⟩ : Fin u) = ⟨k, Nat.succ_le_of_lt hu⟩ from rfl,
    GenX.zG_first_use (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) hfirst u (Nat.succ_le_of_lt hu),
    GenX.pivotStar_first _ _ _ _ _ hu (piv_first c T hk), piv_gram_one c T Fs Gs hk, Real.sqrt_one, one_mul]

end Stage

/-! ### Shifting one G-var of an ideal row -/

section Shift

variable {c : Cfg d} {Fs Gs : OuterFns c.B}

/-- Shifting the G-var of the forward use of slot (t, b) (the earlier G-vars kept) shifts h2_(t,b) by δ and keeps v_t
    and the output event f_(t,b). -/
lemma piv_shift_fI (u u' m : ℕ → ℝ) (t b : ℕ) (δ : ℝ) (hu : ∀ i < fI c.B d t b, u i = u' i)
    (hj : u' (fI c.B d t b) = u (fI c.B d t b) + δ) :
    h2 c u' (idealZ c Fs Gs u' m) t b = h2 c u (idealZ c Fs Gs u m) t b + δ ∧
    vv c u' (idealZ c Fs Gs u' m) t = vv c u (idealZ c Fs Gs u m) t ∧
    idealZ c Fs Gs u' m (eO c.B t b) = idealZ c Fs Gs u m (eO c.B t b) := by
  have hz : ∀ e < eF c.B t b + 1, idealZ c Fs Gs u m e = idealZ c Fs Gs u' m e := fun e he =>
    idealZ_congr Fs Gs _ _ _ _ e (fun b' hb' => hu b' (by unfold fI eF at *; omega)) (fun _ _ => rfl)
  have hs := sI_le_fI (B := c.B) (d := d) t b
  refine ⟨?_, ?_, ?_⟩
  · unfold h2
    rw [hj, ← hz (eF c.B t b) (by omega)]
    ring
  · exact (vv_congr _ _ _ _ t (fun i hi => hu i (by omega))
      fun e he => hz e (by unfold eF at *; omega)).symm
  · rw [idealZ_eq, idealZ_eq]
    unfold evIdeal
    simp only [if_neg (show ¬ (eO c.B t b % 3 = 0) by unfold eO; omega),
      if_pos (show eO c.B t b % 3 = 1 by unfold eO; omega)]

/-- The output event of slot (t, b) is the stored moment f_(t,b). -/
lemma idealZ_eO (u m : ℕ → ℝ) {t b : ℕ} (hb : b < c.B) :
    idealZ c Fs Gs u m (eO c.B t b) = m (oI c.B d t b) := by
  have hq : eO c.B t b / 3 = t * c.B + b := by unfold eO; omega
  have ht : (t * c.B + b) / c.B = t := by
    rw [show t * c.B + b = b + c.B * t by ring, Nat.add_mul_div_left _ _ c.Bpos, Nat.div_eq_of_lt hb, zero_add]
  have hb' : (t * c.B + b) % c.B = b := by
    rw [show t * c.B + b = b + c.B * t by ring, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hb]
  rw [idealZ_eq]
  unfold evIdeal
  simp only [if_neg (show ¬ (eO c.B t b % 3 = 0) by unfold eO; omega),
    if_pos (show eO c.B t b % 3 = 1 by unfold eO; omega), hq, tOf, bOf, ht, hb']

end Shift

/-! ### The pivots of the transposed uses -/

section Piv

variable {c : Cfg d} {T : ℕ} {Fs Gs : OuterFns c.B}

lemma piv_stage (hφ : JointPL (idealPhi c Fs Gs)) {s u : ℕ} (hsu : s < u) :
    cholRec (cls (aMat c.B d T) (aTr d)) (GenX.gramG (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) u
        (pTh c T Fs Gs u)) s s
      = cholRec (cls (aMat c.B d T) (aTr d)) (GenX.gramG (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) s
        (pTh c T Fs Gs s)) s s :=
  cholRec_congr (cls (aMat c.B d T) (aTr d)) s
    (fun _ _ hc hd => gramGM_stage (aMat c.B d T) (aTr d) (fun _ => 1) hφ hsu.le hc hd) s

lemma piv_slope_ne (hφ : JointPL (idealPhi c Fs Gs)) {j u : ℕ} (hju : j < u) (hp : pPiv c T Fs Gs j) :
    GenX.pg (pTh c T Fs Gs u) 0 j j ≠ 0 := by
  rw [pg_star_chol (aMat c.B d T) (aTr d) (fun _ => 1) (idealPsi c Fs Gs) hφ hju le_rfl, piv_stage hφ hju]
  exact hp

lemma piv_row_update_lt {u : ℕ} (ξ : Fin u → ℝ) (j : Fin u) (x : ℝ) {i : ℕ} (hi : i < j) :
    pRow c T Fs Gs u (Function.update ξ j x) i = pRow c T Fs Gs u ξ i := by
  have hiu : i < u := hi.trans j.isLt
  simp only [eg, dif_pos hiu]
  exact stG_update_lt _ _ _ _ _ ξ j x ⟨i, hiu⟩ hi 0

lemma piv_row_update_self {u : ℕ} (ξ : Fin u → ℝ) (j : Fin u) (x : ℝ) :
    pRow c T Fs Gs u (Function.update ξ j x) j
      = pRow c T Fs Gs u ξ j + GenX.pg (pTh c T Fs Gs u) 0 j j * (x - ξ j) := by
  simp only [eg, dif_pos j.isLt]
  exact zG_update_self _ _ _ _ _ ξ j x

/-- A transposed instruction (of the form `bI t b`) of the program, with its slot. -/
lemma tr_decomp {u : ℕ} (hu : u < K c.B d T) (htr : aTr d u = true) :
    ∃ t b, t ≤ T ∧ b < c.B ∧ u = bI c.B d t b := by
  have hu2 : d + 1 ≤ u ∧ (u - (d + 1)) % 3 = 2 := by
    unfold aTr at htr; simpa using htr
  have hdec := slot_decomp c.B ((u - (d + 1)) / 3)
  have hle := tOf_mul_le c.B ((u - (d + 1)) / 3)
  have hbB := bOf_lt c.Bpos ((u - (d + 1)) / 3)
  refine ⟨tOf c.B ((u - (d + 1)) / 3), bOf c.B ((u - (d + 1)) / 3), ?_, hbB, ?_⟩
  · unfold K at hu
    by_contra hcon
    have : (T + 1) * c.B ≤ tOf c.B ((u - (d + 1)) / 3) * c.B := Nat.mul_le_mul_right c.B (by omega)
    omega
  · unfold bI; omega

variable (hc : Reg c) (hF : OuterPL Fs) (hG : OuterPL Gs)
  (hdact2 : ∃ y1 y2, c.dact y1 ≠ c.dact y2) (hdl : ∀ t ≤ T, ∀ b < c.B, c.dl b (fLim c T Fs Gs t b) ≠ 0)
include hc hF hG hdact2 hdl

/-- **One slot of the transposed pivots**: if the pivot of the forward use of slot (t, b) and those of the earlier
    transposed uses are nonzero, so is that of its transposed use. Hypotheses: Reg c; act' not constant; ℓ_b' nonzero
    at the limit outputs f*_(t,b). -/
theorem pivot_bI_step {t b : ℕ} (htT : t ≤ T) (hbB : b < c.B) (hf : pPiv c T Fs Gs (fI c.B d t b))
    (hprevT : ∀ t' ≤ T, ∀ b' < c.B, t' * c.B + b' < t * c.B + b → pPiv c T Fs Gs (bI c.B d t' b')) :
    pPiv c T Fs Gs (bI c.B d t b) := by
  have hφ := jointPL_idealPhi hc hF hG
  have hBK : bI c.B d t b < K c.B d T := bI_lt_K htT hbB
  have hFK : fI c.B d t b < K c.B d T := fI_lt_K htT hbB
  have hj : fI c.B d t b < bI c.B d t b := by unfold fI bI; omega
  -- the earlier transposed uses of the class
  have hcls : ∀ s < bI c.B d t b, cls (aMat c.B d T) (aTr d) s = cls (aMat c.B d T) (aTr d) (bI c.B d t b) →
      ∃ t' b', t' ≤ T ∧ b' < c.B ∧ s = bI c.B d t' b' ∧ t' * c.B + b' < t * c.B + b := by
    intro s hs hcl
    obtain ⟨-, htr⟩ := (cls_eq_iff (aMat c.B d T) (aTr d)).1 hcl
    rw [aTr_bI] at htr
    obtain ⟨t', b', ht', hb', hst⟩ := tr_decomp (hs.trans hBK) htr
    refine ⟨t', b', ht', hb', hst, ?_⟩
    unfold bI at hs hst
    omega
  have hprev : ∀ s < bI c.B d t b, cls (aMat c.B d T) (aTr d) s = cls (aMat c.B d T) (aTr d) (bI c.B d t b) →
      cholRec (cls (aMat c.B d T) (aTr d)) (GenX.gramG (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs)
        (bI c.B d t b) (pTh c T Fs Gs (bI c.B d t b))) s s ≠ 0 := by
    intro s hs hcl
    obtain ⟨t', b', ht', hb', hst, hlt⟩ := hcls s hs hcl
    rw [piv_stage hφ hs, hst]
    exact hprevT t' ht' b' hb' hlt
  have hjs : ∀ s < bI c.B d t b, cls (aMat c.B d T) (aTr d) s = cls (aMat c.B d T) (aTr d) (bI c.B d t b) →
      s < fI c.B d t b := by
    intro s hs hcl
    obtain ⟨t', b', ht', hb', hst, hlt⟩ := hcls s hs hcl
    unfold bI at hst
    unfold fI
    omega
  obtain ⟨B0, hB0, hB⟩ := AdamMlp.Uf_bound hc.ad t
  set u := bI c.B d t b with hu
  set mo := pMom c T Fs Gs u
  set R : ℝ := 1 + |c.η| * B0 with hR
  have hdu : d < u := by rw [hu]; unfold bI; omega
  set ξ0 : Fin u → ℝ := fun i => if (i : ℕ) = d then R else 0 with hξ0
  set L := GenX.pg (pTh c T Fs Gs u) 0 (fI c.B d t b) (fI c.B d t b) with hL
  have hLne : L ≠ 0 := piv_slope_ne hφ hj hf
  set r0 := pRow c T Fs Gs u ξ0
  set a := h2 c r0 (idealZ c Fs Gs r0 mo) t b with ha
  obtain ⟨y1, y2, hy⟩ := hdact2
  obtain ⟨y, hya⟩ : ∃ y, c.dact y ≠ c.dact a := by
    by_cases h1 : c.dact y1 = c.dact a
    · exact ⟨y2, fun h2 => hy (h1.trans h2.symm)⟩
    · exact ⟨y1, h1⟩
  have hone : r0 d = R := by
    show pRow c T Fs Gs u ξ0 d = R
    rw [piv_row_first c T Fs Gs (k := d) (by omega) hdu]
    simp [hξ0]
  have hv0 : vv c r0 (idealZ c Fs Gs r0 mo) t ≠ 0 := by
    have hvv : vv c r0 (idealZ c Fs Gs r0 mo) t
        = r0 d - c.η * AdamMlp.Uf c.ad t (fun r : Fin t => gV c r0 (idealZ c Fs Gs r0 mo) r) := rfl
    rw [hvv, hone]
    have hb : |c.η * AdamMlp.Uf c.ad t (fun r : Fin t => gV c r0 (idealZ c Fs Gs r0 mo) r)| ≤ |c.η| * B0 := by
      rw [abs_mul]
      exact mul_le_mul_of_nonneg_left (hB _) (abs_nonneg _)
    have := (abs_le.1 hb).2
    intro h0
    rw [hR] at h0
    linarith
  set ξ1 := Function.update ξ0 ⟨fI c.B d t b, hj⟩ (ξ0 ⟨fI c.B d t b, hj⟩ + (y - a) / L)
  have hagree : ∀ i < fI c.B d t b, r0 i = pRow c T Fs Gs u ξ1 i :=
    fun i hi => (piv_row_update_lt ξ0 ⟨fI c.B d t b, hj⟩ _ hi).symm
  have hsh := piv_shift_fI (c := c) (Fs := Fs) (Gs := Gs) r0 (pRow c T Fs Gs u ξ1) mo t b
    (L * (ξ0 ⟨fI c.B d t b, hj⟩ + (y - a) / L - ξ0 ⟨fI c.B d t b, hj⟩)) hagree
    (piv_row_update_self ξ0 ⟨fI c.B d t b, hj⟩ _)
  refine GenX.pivot_ne_of_dep (aMat c.B d T) (aTr d) (fun _ => 1) (idealPsi c Fs Gs) hφ hBK hj hprev hjs
    ⟨ξ0, ξ0 ⟨fI c.B d t b, hj⟩ + (y - a) / L, ?_⟩
  rw [piv_inp, piv_inp, phiRow_bI c hbB, phiRow_bI c hbB]
  unfold dd
  rw [hsh.1, hsh.2.1, hsh.2.2, ← ha]
  have hval : a + L * (ξ0 ⟨fI c.B d t b, hj⟩ + (y - a) / L - ξ0 ⟨fI c.B d t b, hj⟩) = y := by
    field_simp
    ring
  rw [hval]
  intro h
  have hl : c.dl b (idealZ c Fs Gs r0 mo (eO c.B t b)) ≠ 0 := by
    rw [idealZ_eO _ _ hbB]
    exact hdl t htT b hbB
  exact hya (mul_left_cancel₀ (mul_ne_zero hl hv0) h)

variable (hfwd : ∀ t ≤ T, ∀ b < c.B, pPiv c T Fs Gs (fI c.B d t b))
include hfwd

/-- **The pivots of the transposed uses of W are nonzero if those of the forward uses are**, for every slot
    (t ≤ T, b < B). Hypotheses: Reg c; act' not constant; ℓ_b' nonzero at the limit outputs f*_(t,b). -/
theorem pivot_bI_of_fwd : ∀ t ≤ T, ∀ b < c.B, pPiv c T Fs Gs (bI c.B d t b) := by
  have key : ∀ p t b, t * c.B + b = p → t ≤ T → b < c.B → pPiv c T Fs Gs (bI c.B d t b) := by
    intro p
    induction p using Nat.strong_induction_on with
    | _ p ih =>
    intro t b hp htT hbB
    exact pivot_bI_step hc hF hG hdact2 hdl htT hbB (hfwd t htT b hbB)
      (fun t' ht' b' hb' hlt => ih _ (hp ▸ hlt) t' b' rfl ht' hb')
  exact fun t htT b hbB => key _ t b rfl htT hbB

end Piv

end TensorEngine.Programs.AdamBatch
