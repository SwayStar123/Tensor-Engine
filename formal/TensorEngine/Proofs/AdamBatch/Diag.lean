/- The limit pivots of all uses of W in the ideal batch Adam program for DIAGONAL inputs (`DiagInputs`: x_b = λ_b e_(σ b),
   σ injective), for tanh-like activations (act injective, act' never 0 and not constant) and losses with ℓ'_b never 0.

   Forward uses (`pivot_fI_step`, the batch analogue of `Adam/Pivots.lean`'s forward half): the limit input
   x1_(t,b) = act(λ_b hh_t(σ b)) of the forward use of slot (t, b) depends on the Gaussian row coordinate of the transposed
   use bI (t − 1) b of the same sample (through the newest entry of Adam's gradient history, which separates g from −g
   when 0 ≤ β₁ < 1; its slope is the transposed pivot of that slot), or, at t = 0, on the coordinate σ b of U_0;
   the limit inputs of the EARLIER forward uses do not depend on it (they read the coordinates of their own sample
   only, `x1_diag_congr`; the other samples' coordinates enter with coefficient 0). The index order of the program
   does not put that coordinate after the earlier forward uses of the same step, so the later-use pivot lemma with input
   independence (`pivot_ne_of_dep'`) is used. Transposed uses: `pivot_bI_step`. The two are interleaved by induction over
   the slots (`diag_pivots`). -/
import TensorEngine.Proofs.AdamBatch.DiagDefs
import TensorEngine.Proofs.AdamBatch.PivotGen
import TensorEngine.Proofs.AdamBatch.Pivots
import TensorEngine.Proofs.Programs.Adam.IdealProg
import TensorEngine.Proofs.Programs.Adam.Pivots

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.AdamBatch

open GenX

variable {d : ℕ} {c : Cfg d} {T : ℕ} {Fs Gs : OuterFns c.B}

/-! ### Preliminaries -/

/-- A forward use of W: an instruction of the matrix 0 that is not transposed is `fI t' b'`. -/
lemma fw_decomp {s : ℕ} (hs : s < K c.B d T) (hm : aMat c.B d T s = 0) (htr : aTr d s = false) :
    ∃ t' b', t' ≤ T ∧ b' < c.B ∧ s = fI c.B d t' b' := by
  have hW : IsW d s := by
    by_contra hW
    unfold aMat at hm
    rw [ite_eq_right hW] at hm
    have h1 := congrArg Fin.val hm
    have h0 : ((0 : Fin (K c.B d T + 1)) : ℕ) = 0 := rfl
    rw [h0] at h1
    change min (s + 1) (K c.B d T) = 0 at h1
    unfold K at hs h1
    omega
  have h2 : ¬ (d + 1 ≤ s ∧ (s - (d + 1)) % 3 = 2) := by
    intro h; unfold aTr at htr; simp [h] at htr
  obtain ⟨hW1, hW2⟩ := hW
  have h3 : (s - (d + 1)) % 3 = 0 := by omega
  have hdec := slot_decomp c.B ((s - (d + 1)) / 3)
  have hle := tOf_mul_le c.B ((s - (d + 1)) / 3)
  have hbB := bOf_lt c.Bpos ((s - (d + 1)) / 3)
  refine ⟨tOf c.B ((s - (d + 1)) / 3), bOf c.B ((s - (d + 1)) / 3), ?_, hbB, ?_⟩
  · unfold K at hs
    by_contra hcon
    have : (T + 1) * c.B ≤ tOf c.B ((s - (d + 1)) / 3) * c.B := Nat.mul_le_mul_right c.B (by omega)
    omega
  · unfold fI; omega

/-- The limit input of the use s ≤ u at stage u is phiRow read from the stage-u row and events. -/
lemma inpM_eq_phiRow {s u : ℕ} (hs : s ≤ u) (ξ : Fin u → ℝ) :
    GenX.inpM (fun _ => 1) (idealPhi c Fs Gs) ((limP c T Fs Gs).star u) u s
        (GenX.zG (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) u ((limP c T Fs Gs).star u) ξ)
      = phiRow c s ((limP c T Fs Gs).pRow u ξ) (idealZ c Fs Gs ((limP c T Fs Gs).pRow u ξ) ((limP c T Fs Gs).pMom u)) := by
  unfold GenX.inpM
  rw [dite_eq_left hs, one_mul]
  unfold idealPhi
  have hu : ∀ i < s, eg (fun c' : Fin s => GenX.zG (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) u
      ((limP c T Fs Gs).star u) ξ (Fin.castLE hs c')) i = (limP c T Fs Gs).pRow u ξ i := fun i hi => by
    have := AdamMlp.eg_castLE' hs (GenX.zG (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) u
      ((limP c T Fs Gs).star u) ξ) hi
    rw [this]
  have hm : ∀ b < s, eg (fun b' : Fin s => GenX.pg ((limP c T Fs Gs).star u) 4 b' b') b = (limP c T Fs Gs).pMom u b := fun b hb => by
    simp only [eg, dite_eq_left hb, dite_eq_left (lt_of_lt_of_le hb hs)]
  refine phiRow_congr s _ _ _ _ hu fun e he => ?_
  exact idealZ_congr Fs Gs _ _ _ _ e (fun b hb => hu b (by omega)) (fun b hb => hm b (by omega))

lemma inp_fwd (hB : 0 < c.B) {t' b' u : ℕ} (hb' : b' < c.B) (hu : fI c.B d t' b' ≤ u) (ξ : Fin u → ℝ) :
    GenX.inpM (fun _ => 1) (idealPhi c Fs Gs) ((limP c T Fs Gs).star u) u (fI c.B d t' b')
        (GenX.zG (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) u ((limP c T Fs Gs).star u) ξ)
      = x1 c ((limP c T Fs Gs).pRow u ξ) (idealZ c Fs Gs ((limP c T Fs Gs).pRow u ξ) ((limP c T Fs Gs).pMom u)) t' b' := by
  rw [inpM_eq_phiRow hu, phiRow_fI c hb']

lemma slot_le_of_lt {B t' t b b' : ℕ} (hb : b < B) (h : t' * B + b' < t * B + b) : t' ≤ t := by
  by_contra hcon
  have : (t + 1) * B ≤ t' * B := Nat.mul_le_mul_right B (by omega)
  have h2 : (t + 1) * B = t * B + B := by ring
  omega

lemma slot_aux {B r t' t0 b b' : ℕ} (hb' : b' < B) (hr : r < t') (ht' : t' ≤ t0 + 1)
    (hs : t' * B + b' < (t0 + 1) * B + b) : r * B + b' < t0 * B + b := by
  rcases Nat.lt_or_ge t' (t0 + 1) with h | h
  · have := slot_lt (B := B) (r := r) (t := t0) (b := b') (by omega) hb'
    omega
  · have h' : t' = t0 + 1 := by omega
    subst h'
    have hbb : b' < b := by omega
    rcases Nat.lt_or_ge r t0 with h2 | h2
    · have := slot_lt (B := B) (r := r) (t := t0) (b := b') h2 hb'
      omega
    · have : r = t0 := by omega
      subst this
      omega

/-! ### The forward uses -/

section Fwd

variable {σ : ℕ → Fin d} {lam : ℕ → ℝ} (hD : DiagData c σ lam)
  (hc : Reg c) (hF : OuterPL Fs) (hG : OuterPL Gs) (hη : c.η ≠ 0) (hinj : Function.Injective c.act)
  (hdact : ∀ x, c.dact x ≠ 0) (hβ0 : 0 ≤ c.β₁) (hβ1 : c.β₁ < 1)
include hD hc hF hG hη hinj hdact hβ0 hβ1

/-- **One slot of the forward pivots** (diagonal inputs): if the pivots of the earlier forward uses and (for t ≥ 1)
    that of the transposed use of the previous step of the same sample are nonzero, so is that of the forward use. -/
theorem pivot_fI_step {t b : ℕ} (htT : t ≤ T) (hbB : b < c.B)
    (hprevF : ∀ t' ≤ T, ∀ b' < c.B, t' * c.B + b' < t * c.B + b → (limP c T Fs Gs).piv (fI c.B d t' b'))
    (hslope : ∀ t0, t = t0 + 1 → (limP c T Fs Gs).piv (bI c.B d t0 b)) : (limP c T Fs Gs).piv (fI c.B d t b) := by
  have hφ := jointPL_idealPhi hc hF hG
  have hFK : fI c.B d t b < K c.B d T := fI_lt_K htT hbB
  have hcls : ∀ s < fI c.B d t b, cls (aMat c.B d T) (aTr d) s = cls (aMat c.B d T) (aTr d) (fI c.B d t b) →
      ∃ t' b', t' ≤ T ∧ b' < c.B ∧ s = fI c.B d t' b' ∧ t' * c.B + b' < t * c.B + b := by
    intro s hs hcl
    obtain ⟨hm, htr⟩ := (cls_eq_iff (aMat c.B d T) (aTr d)).1 hcl
    rw [aMat_fI] at hm
    rw [aTr_fI] at htr
    obtain ⟨t', b', ht', hb', hst⟩ := fw_decomp (hs.trans hFK) hm htr
    refine ⟨t', b', ht', hb', hst, ?_⟩
    unfold fI at hs hst
    omega
  have hprev : ∀ s < fI c.B d t b, cls (aMat c.B d T) (aTr d) s = cls (aMat c.B d T) (aTr d) (fI c.B d t b) →
      cholRec (cls (aMat c.B d T) (aTr d)) (GenX.gramG (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs)
        (fI c.B d t b) ((limP c T Fs Gs).star (fI c.B d t b))) s s ≠ 0 := by
    intro s hs hcl
    obtain ⟨t', b', ht', hb', hst, hlt⟩ := hcls s hs hcl
    rw [chol_stage _ _ _ _ hφ hs, hst]
    exact hprevF t' ht' b' hb' hlt
  -- independence of the earlier forward inputs from a coordinate j
  have hind_gen : ∀ (j : ℕ) (hju : j < fI c.B d t b),
      (∀ t' b', t' ≤ T → b' < c.B → t' * c.B + b' < t * c.B + b → (∀ r < t', bI c.B d r b' < j) → j ≠ σ b' →
        ∀ (ξ : Fin (fI c.B d t b) → ℝ) (x : ℝ),
          GenX.inpM (fun _ => 1) (idealPhi c Fs Gs) ((limP c T Fs Gs).star (fI c.B d t b)) (fI c.B d t b) (fI c.B d t' b')
              (GenX.zG (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) (fI c.B d t b)
                ((limP c T Fs Gs).star (fI c.B d t b)) (Function.update ξ ⟨j, hju⟩ x))
            = GenX.inpM (fun _ => 1) (idealPhi c Fs Gs) ((limP c T Fs Gs).star (fI c.B d t b)) (fI c.B d t b)
              (fI c.B d t' b') (GenX.zG (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) (fI c.B d t b)
                ((limP c T Fs Gs).star (fI c.B d t b)) ξ)) := by
    intro j hju t' b' ht' hb' hlt hr hj ξ x
    have hle : fI c.B d t' b' ≤ fI c.B d t b := by unfold fI; omega
    rw [inp_fwd c.Bpos hb' hle, inp_fwd c.Bpos hb' hle]
    refine x1_diag_congr hD hb' _ _ _ _ t' (fun r hr' => ?_) (fun r hr' => ?_) ?_
    · exact ParamControlled.Spec.pRow_update_lt ξ ⟨j, hju⟩ x (hr r hr')
    · refine idealZ_congr Fs Gs _ _ _ _ _ (fun i hi => ?_) (fun _ _ => rfl)
      have hij : i < j := lt_of_lt_of_le hi (by
        have := hr r hr'
        unfold bI at this
        unfold eB
        omega)
      exact ParamControlled.Spec.pRow_update_lt ξ ⟨j, hju⟩ x hij
    · have hσ : σ b' < d + 1 := by have := (σ b').isLt; omega
      have hσu : σ b' < fI c.B d t b := by have := (σ b').isLt; unfold fI; omega
      rw [piv_row_first c T Fs Gs hσ hσu, piv_row_first c T Fs Gs hσ hσu]
      exact Function.update_of_ne (fun h => hj (by simpa using (congrArg Fin.val h).symm)) _ _
  rcases Nat.eq_zero_or_pos t with h0 | hpos
  · -- t = 0: the coordinate σ b of U_0
    subst h0
    have hσ : σ b < d + 1 := by have := (σ b).isLt; omega
    have hju : (σ b : ℕ) < fI c.B d 0 b := by have := (σ b).isLt; unfold fI; omega
    refine pivot_ne_of_dep' (aMat c.B d T) (aTr d) (fun _ => 1) hφ hFK hju hprev ?_ ?_
    · intro s hs hcl ξ x
      obtain ⟨t', b', ht', hb', hst, hlt⟩ := hcls s hs hcl
      subst hst
      have ht0 : t' = 0 := by
        by_contra hne
        have : 0 < t' := Nat.pos_of_ne_zero hne
        have := Nat.mul_le_mul_right c.B this
        omega
      subst ht0
      have hbb : b' < b := by omega
      refine hind_gen (σ b) hju 0 b' htT hb' hlt (fun r hr => absurd hr (Nat.not_lt_zero _)) ?_ ξ x
      intro h
      exact absurd (hD.inj b b' hbB hb' (Fin.ext h)) (by omega)
    · refine ⟨fun _ => 0, 1 / lam b, ?_⟩
      rw [inp_fwd c.Bpos hbB le_rfl, inp_fwd c.Bpos hbB le_rfl]
      unfold x1 h1
      rw [h1of_diag hD hbB, h1of_diag hD hbB, hh_zero, hh_zero,
        piv_row_first c T Fs Gs hσ (show (σ b : ℕ) < fI c.B d 0 b from hju),
        piv_row_first c T Fs Gs hσ (show (σ b : ℕ) < fI c.B d 0 b from hju)]
      intro h
      have h1 := hinj h
      simp only [Function.update_self] at h1
      have := hD.ne b hbB
      field_simp at h1
      simp at h1
  · -- t = t0 + 1: the coordinate of the transposed use bI t0 b
    obtain ⟨t0, rfl⟩ : ∃ t0, t = t0 + 1 := ⟨t - 1, by omega⟩
    have hmul : (t0 + 1) * c.B = t0 * c.B + c.B := Nat.succ_mul t0 c.B
    have hju : bI c.B d t0 b < fI c.B d (t0 + 1) b := by unfold bI fI; have := c.Bpos; omega
    have hpiv0 := hslope t0 rfl
    have hLne := slope_ne _ _ _ _ hφ hju hpiv0
    refine pivot_ne_of_dep' (aMat c.B d T) (aTr d) (fun _ => 1) hφ hFK hju hprev ?_ ?_
    · intro s hs hcl ξ x
      obtain ⟨t', b', ht', hb', hst, hlt⟩ := hcls s hs hcl
      subst hst
      refine hind_gen (bI c.B d t0 b) hju t' b' ht' hb' hlt (fun r hr => ?_) ?_ ξ x
      · have := slot_aux (B := c.B) (b := b) hb' hr (slot_le_of_lt hbB hlt) hlt
        unfold bI; omega
      · have := (σ b').isLt
        unfold bI; omega
    · set u := fI c.B d (t0 + 1) b with hu
      set j := bI c.B d t0 b with hjdef
      set L := GenX.pg ((limP c T Fs Gs).star u) 0 j j with hL
      set ξ0 : Fin u → ℝ := fun _ => 0 with hξ0
      set mo := (limP c T Fs Gs).pMom u with hmo
      set r0 := (limP c T Fs Gs).pRow u ξ0 with hr0
      set a0 := r0 j with ha0
      set Z := idealZ c Fs Gs r0 mo (eB c.B t0 b) with hZ
      set Dh := c.dact (lam b * hh c r0 (idealZ c Fs Gs r0 mo) t0 (σ b)) with hDhdef
      have hDh : Dh ≠ 0 := hdact _
      have hrow : ∀ y : ℝ,
          hh c ((limP c T Fs Gs).pRow u (Function.update ξ0 ⟨j, hju⟩ (ξ0 ⟨j, hju⟩ + (y - a0) / L)))
              (idealZ c Fs Gs ((limP c T Fs Gs).pRow u (Function.update ξ0 ⟨j, hju⟩ (ξ0 ⟨j, hju⟩ + (y - a0) / L))) mo)
              (t0 + 1) (σ b)
            = hh c r0 (idealZ c Fs Gs r0 mo) t0 (σ b) - c.η * adS c (fun r : Fin (t0 + 1) =>
                if (r : ℕ) = t0 then ((y - c.η * Z) * Dh * lam b) / c.B
                else (d1 c r0 (idealZ c Fs Gs r0 mo) r b * c.dact (lam b * hh c r0 (idealZ c Fs Gs r0 mo) r (σ b))
                  * lam b) / c.B) := by
        intro y
        rw [hh_diag_shift hD hbB r0 _ mo t0 (fun i hi => (ParamControlled.Spec.pRow_update_lt ξ0 ⟨j, hju⟩ _ hi).symm)]
        have hval : (limP c T Fs Gs).pRow u (Function.update ξ0 ⟨j, hju⟩ (ξ0 ⟨j, hju⟩ + (y - a0) / L)) (bI c.B d t0 b) = y := by
          have := ParamControlled.Spec.pRow_update_self (P := limP c T Fs Gs) ξ0 ⟨j, hju⟩
            (ξ0 ⟨j, hju⟩ + (y - a0) / L)
          simp only at this
          rw [this]
          show a0 + L * (ξ0 ⟨j, hju⟩ + (y - a0) / L - ξ0 ⟨j, hju⟩) = y
          field_simp
          ring
        rw [hval]
      refine ⟨Function.update ξ0 ⟨j, hju⟩ (ξ0 ⟨j, hju⟩ + (c.η * Z - 1 - a0) / L),
        ξ0 ⟨j, hju⟩ + (c.η * Z + 1 - a0) / L, ?_⟩
      rw [Function.update_idem, inp_fwd c.Bpos hbB le_rfl, inp_fwd c.Bpos hbB le_rfl]
      unfold x1 h1
      rw [h1of_diag hD hbB, h1of_diag hD hbB]
      intro h
      have h2 := mul_left_cancel₀ (hD.ne b hbB) (hinj h)
      rw [hrow (c.η * Z + 1), hrow (c.η * Z - 1)] at h2
      have h4 := mul_left_cancel₀ hη (sub_right_injective h2)
      have e1 : (fun r : Fin (t0 + 1) => if (r : ℕ) = t0 then ((c.η * Z + 1 - c.η * Z) * Dh * lam b) / c.B
          else (d1 c r0 (idealZ c Fs Gs r0 mo) r b * c.dact (lam b * hh c r0 (idealZ c Fs Gs r0 mo) r (σ b))
            * lam b) / c.B)
          = fun r : Fin (t0 + 1) => if (r : ℕ) = t0 then (Dh * lam b / c.B)
          else (d1 c r0 (idealZ c Fs Gs r0 mo) r b * c.dact (lam b * hh c r0 (idealZ c Fs Gs r0 mo) r (σ b))
            * lam b) / c.B := funext fun r => by split_ifs <;> ring
      have e2 : (fun r : Fin (t0 + 1) => if (r : ℕ) = t0 then ((c.η * Z - 1 - c.η * Z) * Dh * lam b) / c.B
          else (d1 c r0 (idealZ c Fs Gs r0 mo) r b * c.dact (lam b * hh c r0 (idealZ c Fs Gs r0 mo) r (σ b))
            * lam b) / c.B)
          = fun r : Fin (t0 + 1) => if (r : ℕ) = t0 then -(Dh * lam b / c.B)
          else (d1 c r0 (idealZ c Fs Gs r0 mo) r b * c.dact (lam b * hh c r0 (idealZ c Fs Gs r0 mo) r (σ b))
            * lam b) / c.B := funext fun r => by split_ifs <;> ring
      rw [e1, e2] at h4
      have ha : Dh * lam b / c.B ≠ 0 :=
        div_ne_zero (mul_ne_zero hDh (hD.ne b hbB)) (Nat.cast_ne_zero.2 c.Bpos.ne')
      exact AdamMlp.piv_adS_flip (c := c.ad) hc.regA.ad hβ0 hβ1 (fun r : Fin (t0 + 1) =>
        (d1 c r0 (idealZ c Fs Gs r0 mo) r b * c.dact (lam b * hh c r0 (idealZ c Fs Gs r0 mo) r (σ b)) * lam b) / c.B)
        ha h4

end Fwd

end TensorEngine.Programs.AdamBatch
