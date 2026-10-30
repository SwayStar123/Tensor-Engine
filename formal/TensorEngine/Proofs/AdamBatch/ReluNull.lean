/- No atom at 0 for the limit pre-activations h1*_(r,b) (r < T) and h2*_(t,b) (t ≤ T) of the relu batch Adam program
   under disjoint input supports.

   * `null_h2`: h2*_(t,b) = Z_(fI t b) − η Fs_(t,b)(…) is affine in the Gaussian coordinate ξ_(fI t b) with slope the
     (nonzero) forward pivot of the slot, the other terms reading earlier coordinates only (Fubini over one
     coordinate, `stdPi_zero_null_of_affine`);
   * `null_h1`: h1*_(0,b) = ⟨x_b, ξ_<d⟩ is a nonzero Gaussian linear form. For r = s + 1 the one-row recursion
     (`h1_rec_disj`) is a weighted Adam trajectory gated by relu': `traj_cover` writes {h1*_(s+1,b) = 0} as
     {h1*_(0,b) = 0} together with, for each r ≤ s, the zero set of the frozen-history level function
     h1*_(r,b) − η Σ_(k ∈ [r, s]) adSw(frz(g_<r; d1_(r,b)/B) k) on {h1*_(r,b) > 0}. Along the Gaussian coordinate
     ξ_(bI r b), h1*_(r,b) and the earlier entries are constant and d1_(r,b) is affine with slope the (nonzero)
     pivot of the transposed use, so each section is null by `frz_null_w` (identity theorem for analytic functions,
     or strict monotonicity); Fubini (`stdPi_null_of_sections`).
   Hypotheses: `ReluDisj` (disjoint supports are a proof device of unknown necessity). -/
import TensorEngine.Proofs.AdamBatch.Consistent
import TensorEngine.Proofs.AdamBatch.ReluPiv

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.AdamBatch

open GenX GenX.NonSmooth

variable {d : ℕ}

section Top

variable {c : Cfg d} {T : ℕ} {Fs Gs : OuterFns c.B}

lemma mStar_eq_pMom : mStar c T Fs Gs = pMom c T Fs Gs (K c.B d T) := by
  funext b
  unfold mStar pMom eg
  by_cases hb : b < K c.B d T
  · rw [dif_pos hb]
    rfl
  · rw [dif_neg hb]
    unfold GenX.pg
    rw [dif_neg hb]

lemma zStar_eq_top (ξ : Fin (K c.B d T) → ℝ) : zStar c T Fs Gs ξ = sEv c T Fs Gs (K c.B d T) ξ := by
  unfold zStar
  rw [mStar_eq_pMom]
  rfl

lemma uStar_eq_top (ξ : Fin (K c.B d T) → ℝ) : uStar c T Fs Gs ξ = pRow c T Fs Gs (K c.B d T) ξ := rfl

end Top

variable {c : Cfg d} {T : ℕ} {Fs Gs : OuterFns c.B}

/-! ### h2 -/

/-- **No atom at 0 for h2*_(t,b)** (t ≤ T), from the nonzero pivot of the forward use of the slot. -/
theorem null_h2 (H : PairHyp c (.step (.var 0)) Fs Gs) {t b : ℕ} (htT : t ≤ T) (hb : b < c.B)
    (hp : pPiv c T Fs Gs (fI c.B d t b)) :
    stdPi (K c.B d T) {ξ | h2 c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) t b = 0} = 0 := by
  have hjlt : fI c.B d t b < K c.B d T := fI_lt_K htT hb
  set j : Fin (K c.B d T) := ⟨fI c.B d t b, hjlt⟩ with hjdef
  have hL : GenX.pg (pTh c T Fs Gs (K c.B d T)) 0 (fI c.B d t b) (fI c.B d t b) ≠ 0 :=
    piv_slope_pw H.prog hjlt hp
  have e : {ξ : Fin (K c.B d T) → ℝ | h2 c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) t b = 0}
      = {ξ | (fun ξ : Fin (K c.B d T) → ℝ => h2 c (pRow c T Fs Gs (K c.B d T) ξ)
          (sEv c T Fs Gs (K c.B d T) ξ) t b) ξ = 0} := by
    ext ξ
    change h2 c _ _ t b = 0 ↔ h2 c _ _ t b = 0
    rw [zStar_eq_top, uStar_eq_top]
  rw [e]
  refine stdPi_zero_null_of_affine j (meas_sh2 H (K c.B d T) t b)
    fun ξ => ⟨GenX.pg (pTh c T Fs Gs (K c.B d T)) 0 (fI c.B d t b) (fI c.B d t b),
      h2 c (pRow c T Fs Gs (K c.B d T) ξ) (sEv c T Fs Gs (K c.B d T) ξ) t b
        - GenX.pg (pTh c T Fs Gs (K c.B d T)) 0 (fI c.B d t b) (fI c.B d t b) * ξ j, hL, fun x => ?_⟩
  have hsh := piv_shift_fI (c := c) (Fs := Fs) (Gs := Gs) (pRow c T Fs Gs (K c.B d T) ξ)
    (pRow c T Fs Gs (K c.B d T) (Function.update ξ j x)) (pMom c T Fs Gs (K c.B d T)) t b
    (GenX.pg (pTh c T Fs Gs (K c.B d T)) 0 (fI c.B d t b) (fI c.B d t b) * (x - ξ j))
    (fun i hi => (piv_row_update_lt ξ j x hi).symm) (piv_row_update_self ξ j x)
  rw [hsh.1]
  ring

/-! ### h1 -/

section H1

variable (c T Fs Gs) (b : ℕ) (K' : ℕ)

/-- The entries of the one-row gradient history of sample b at the stage-a driving row. -/
abbrev entH (a : ℕ) (ξ : Fin a → ℝ) : ℕ → ℝ :=
  AdamMlp.gEnt (fun r => sh1 c T Fs Gs a r b ξ) (fun r => sd1 c T Fs Gs a r b ξ / c.B)

/-- The frozen-history level function of sample b at r ≤ s. -/
def Fz (a r s : ℕ) (ξ : Fin a → ℝ) : ℝ :=
  sh1 c T Fs Gs a r b ξ - c.η * AdamMlp.frzSum (AdamMlp.adSw c.ad (c.xs b)) (entH c T Fs Gs b a ξ) r s
    (sd1 c T Fs Gs a r b ξ / c.B)

variable {c T Fs Gs b}

lemma sh1_rec (R : ReluDisj c) (hb : b < c.B) {a : ℕ} (ξ : Fin a → ℝ) (s : ℕ) :
    sh1 c T Fs Gs a (s + 1) b ξ = sh1 c T Fs Gs a s b ξ - c.η * AdamMlp.adSw c.ad (c.xs b)
      (fun i : Fin (s + 1) => entH c T Fs Gs b a ξ i) :=
  h1_rec_disj R.dact R.disj hb _ _ s

lemma meas_heav {a : ℕ} {f : (Fin a → ℝ) → ℝ} (hf : Measurable f) : Measurable fun ξ => heav (f ξ) := by
  unfold heav
  exact Measurable.ite (measurableSet_lt measurable_const hf) measurable_const measurable_const

section Meas

variable (H : PairHyp c (.step (.var 0)) Fs Gs) (a : ℕ)
include H

lemma meas_entH (i : ℕ) : Measurable fun ξ : Fin a → ℝ => entH c T Fs Gs b a ξ i :=
  ((meas_sd1 H a i b).div_const _).mul (meas_heav (meas_sh1 H a i b))

lemma meas_Fz (r s : ℕ) : Measurable (Fz c T Fs Gs b a r s) := by
  have hsum : Measurable fun ξ : Fin a → ℝ => AdamMlp.frzSum (AdamMlp.adSw c.ad (c.xs b)) (entH c T Fs Gs b a ξ) r s
      ((sd1 c T Fs Gs a r b ξ) / c.B) := by
    unfold AdamMlp.frzSum
    refine Finset.measurable_sum _ fun k _ => ?_
    refine (continuous_adSw (c.xs b) H.hc.ad (k + 1)).measurable.comp (measurable_pi_iff.2 fun i => ?_)
    unfold AdamMlp.frz
    split_ifs
    · exact meas_entH H a i
    · exact (meas_sd1 H a r b).div_const _
    · exact measurable_const
  exact (meas_sh1 H a r b).sub (measurable_const.mul hsum)

end Meas

variable (R : ReluDisj c) (H : PairHyp c (.step (.var 0)) Fs Gs) (hb : b < c.B)
include R H hb

/-- For r ≤ s < T, the set {h1*_(r,b) > 0, Fz r s = 0} is null (the transposed use at r has a nonzero pivot). -/
lemma null_Fz {r s : ℕ} (hrs : r ≤ s) (hsT : s < T) (hp : pPiv c T Fs Gs (bI c.B d r b)) :
    stdPi (K c.B d T) {ξ | 0 < sh1 c T Fs Gs (K c.B d T) r b ξ ∧ Fz c T Fs Gs b (K c.B d T) r s ξ = 0} = 0 := by
  have hjlt : bI c.B d r b < K c.B d T := bI_lt_K (by omega) hb
  set j : Fin (K c.B d T) := ⟨bI c.B d r b, hjlt⟩ with hjdef
  have hL : GenX.pg (pTh c T Fs Gs (K c.B d T)) 0 (bI c.B d r b) (bI c.B d r b) ≠ 0 :=
    piv_slope_pw H.prog hjlt hp
  have hBne : (c.B : ℝ) ≠ 0 := Nat.cast_ne_zero.2 c.Bpos.ne'
  have hmeas : MeasurableSet {ξ | 0 < sh1 c T Fs Gs (K c.B d T) r b ξ ∧
      Fz c T Fs Gs b (K c.B d T) r s ξ = 0} :=
    (measurableSet_lt measurable_const (meas_sh1 H _ r b)).inter (meas_Fz H _ r s (measurableSet_singleton 0))
  refine stdPi_null_of_sections j hmeas fun ξ => ?_
  have hsI : ∀ i ≤ r, sI c.B d i ≤ bI c.B d r b := fun i hi => by
    have := sI_mono (B := c.B) (d := d) hi
    have := sI_le_fI (B := c.B) (d := d) r b
    unfold fI bI at *
    omega
  have hkap : ∀ i ≤ r, ∀ x, sh1 c T Fs Gs (K c.B d T) i b (Function.update ξ j x)
      = sh1 c T Fs Gs (K c.B d T) i b ξ := fun i hi x => sh1_update_ge ξ j x i b (hsI i hi)
  by_cases hpos : 0 < sh1 c T Fs Gs (K c.B d T) r b ξ
  · set C := sh1 c T Fs Gs (K c.B d T) r b ξ
    set g := entH c T Fs Gs b (K c.B d T) ξ
    set L := GenX.pg (pTh c T Fs Gs (K c.B d T)) 0 (bI c.B d r b) (bI c.B d r b) with hLdef
    set α := sd1 c T Fs Gs (K c.B d T) r b ξ / c.B - L / c.B * ξ j with hαdef
    refine measure_mono_null (fun x hx => ?_) (AdamMlp.frz_null_w H.hc.ad R.β₁0 R.β₁lt R.η (c.xs b) (R.supp hb) g
      hrs C α (L / c.B) (div_ne_zero hL hBne))
    have h2 : Fz c T Fs Gs b (K c.B d T) r s (Function.update ξ j x) = 0 := hx.2
    unfold Fz at h2
    rw [hkap r le_rfl x, sd1_update_self ξ j x rfl] at h2
    rw [AdamMlp.frzSum_congr (AdamMlp.adSw c.ad (c.xs b)) (g' := g) (fun i hi => ?_)] at h2
    · have e : (sd1 c T Fs Gs (K c.B d T) r b ξ + L * (x - ξ j)) / c.B = α + L / c.B * x := by
        simp only [hαdef]
        field_simp
        ring
      rw [e] at h2
      exact h2
    · simp only [g, entH, AdamMlp.gEnt]
      rw [hkap i hi.le x, sd1_update_lt ξ j x (by
        show bI c.B d i b < bI c.B d r b
        have := slot_lt (B := c.B) (r := i) (t := r) (b := b) hi hb
        unfold bI
        omega)]
  · have : {x : ℝ | Function.update ξ j x ∈ {ξ | 0 < sh1 c T Fs Gs (K c.B d T) r b ξ ∧
        Fz c T Fs Gs b (K c.B d T) r s ξ = 0}} = ∅ := by
      ext x
      constructor
      · intro hx
        exact absurd (by rw [← hkap r le_rfl x]; exact hx.1) hpos
      · intro hx
        exact hx.elim
    rw [this]
    simp

/-- **No atom at 0 for h1*_(r,b)** (r < T). -/
theorem null_h1 {r : ℕ} (hr : r < T) :
    stdPi (K c.B d T) {ξ | h1 c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) r b = 0} = 0 := by
  have e : ∀ s, {ξ : Fin (K c.B d T) → ℝ | h1 c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) s b = 0}
      = {ξ | sh1 c T Fs Gs (K c.B d T) s b ξ = 0} := fun s => by
    ext ξ
    change h1 c _ _ s b = 0 ↔ h1 c _ _ s b = 0
    rw [zStar_eq_top, uStar_eq_top]
  have hnull0 : stdPi (K c.B d T) {ξ | sh1 c T Fs Gs (K c.B d T) 0 b ξ = 0} = 0 := by
    obtain ⟨j0, hj0⟩ := R.supp hb
    have hda : d ≤ K c.B d T := by unfold K; omega
    refine stdPi_zero_null_of_affine (⟨j0, lt_of_lt_of_le j0.isLt hda⟩ : Fin (K c.B d T))
      (meas_sh1 H _ 0 b) fun ξ => ?_
    obtain ⟨α, hα⟩ := sh1_zero_affine (T := T) (Fs := Fs) (Gs := Gs) b hda ξ j0
    exact ⟨c.xs b j0, α, hj0, fun x => by rw [hα x, add_comm]⟩
  rw [e]
  cases r with
  | zero => exact hnull0
  | succ s =>
      have hsT : s < T := by omega
      have hcover : {ξ | sh1 c T Fs Gs (K c.B d T) (s + 1) b ξ = 0} ⊆ {ξ | sh1 c T Fs Gs (K c.B d T) 0 b ξ = 0} ∪
          ⋃ r ∈ Finset.range (s + 1), {ξ | 0 < sh1 c T Fs Gs (K c.B d T) r b ξ ∧
            Fz c T Fs Gs b (K c.B d T) r s ξ = 0} := by
        intro ξ hξ
        rcases AdamMlp.traj_cover (A := AdamMlp.adSw c.ad (c.xs b)) (η := c.η)
            (y := fun r => sh1 c T Fs Gs (K c.B d T) r b ξ) (h := fun r => sh1 c T Fs Gs (K c.B d T) r b ξ)
            (d := fun r => sd1 c T Fs Gs (K c.B d T) r b ξ / c.B) (AdamMlp.adSw_zero_hist c.ad (c.xs b))
            (sh1_rec R hb ξ) s hξ with h0 | ⟨r, hrs, hr0, hz⟩
        · exact Or.inl h0
        · exact Or.inr (Set.mem_biUnion (Finset.mem_coe.2 (Finset.mem_range.2 (by omega))) ⟨hr0, hz⟩)
      refine measure_mono_null hcover (measure_union_null hnull0 ?_)
      refine (measure_biUnion_null_iff (Finset.range (s + 1)).countable_toSet).2 fun r hr0 => ?_
      have hrs : r ≤ s := Nat.lt_succ_iff.1 (Finset.mem_range.1 hr0)
      exact null_Fz R H hb hrs hsT (relu_piv_all R H r (by omega) b hb).2

end H1

end TensorEngine.Programs.AdamBatch
