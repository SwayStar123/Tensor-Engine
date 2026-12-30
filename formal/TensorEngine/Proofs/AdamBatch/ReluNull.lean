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

lemma mStar_eq_pMom : mStar c T Fs Gs = (limP c T Fs Gs).pMom (K c.B d T) := (eg_pg_diag _).symm

lemma zStar_eq_top (ξ : Fin (K c.B d T) → ℝ) : zStar c T Fs Gs ξ = sEv c T Fs Gs (K c.B d T) ξ := by
  unfold zStar
  rw [mStar_eq_pMom]
  rfl

lemma uStar_eq_top (ξ : Fin (K c.B d T) → ℝ) : uStar c T Fs Gs ξ = (limP c T Fs Gs).pRow (K c.B d T) ξ := rfl

end Top

variable {c : Cfg d} {T : ℕ} {Fs Gs : OuterFns c.B}

/-! ### h2 -/

/-- **No atom at 0 for h2*_(t,b)** (t ≤ T), from the nonzero pivot of the forward use of the slot. -/
theorem null_h2 (H : PairHyp c (.step (.var 0)) Fs Gs) {t b : ℕ} (htT : t ≤ T) (hb : b < c.B)
    (hp : (limP c T Fs Gs).piv (fI c.B d t b)) :
    stdPi (K c.B d T) {ξ | h2 c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) t b = 0} = 0 := by
  have hjlt : fI c.B d t b < K c.B d T := fI_lt_K htT hb
  set j : Fin (K c.B d T) := ⟨fI c.B d t b, hjlt⟩ with hjdef
  have hL : GenX.pg ((limP c T Fs Gs).star (K c.B d T)) 0 (fI c.B d t b) (fI c.B d t b) ≠ 0 :=
    piv_slope_pw H.prog hjlt hp
  have e : {ξ : Fin (K c.B d T) → ℝ | h2 c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) t b = 0}
      = {ξ | (fun ξ : Fin (K c.B d T) → ℝ => h2 c ((limP c T Fs Gs).pRow (K c.B d T) ξ)
          (sEv c T Fs Gs (K c.B d T) ξ) t b) ξ = 0} := by
    ext ξ
    change h2 c _ _ t b = 0 ↔ h2 c _ _ t b = 0
    rw [zStar_eq_top, uStar_eq_top]
  rw [e]
  refine stdPi_zero_null_of_affine j (meas_sh2 H (K c.B d T) t b)
    fun ξ => ⟨GenX.pg ((limP c T Fs Gs).star (K c.B d T)) 0 (fI c.B d t b) (fI c.B d t b),
      h2 c ((limP c T Fs Gs).pRow (K c.B d T) ξ) (sEv c T Fs Gs (K c.B d T) ξ) t b
        - GenX.pg ((limP c T Fs Gs).star (K c.B d T)) 0 (fI c.B d t b) (fI c.B d t b) * ξ j, hL, fun x => ?_⟩
  have hsh := piv_shift_fI (c := c) (Fs := Fs) (Gs := Gs) ((limP c T Fs Gs).pRow (K c.B d T) ξ)
    ((limP c T Fs Gs).pRow (K c.B d T) (Function.update ξ j x)) ((limP c T Fs Gs).pMom (K c.B d T)) t b
    (GenX.pg ((limP c T Fs Gs).star (K c.B d T)) 0 (fI c.B d t b) (fI c.B d t b) * (x - ξ j))
    (fun i hi => (ParamControlled.Spec.pRow_update_lt ξ j x hi).symm) (ParamControlled.Spec.pRow_update_self ξ j x)
  rw [hsh.1]
  ring

/-! ### h1 -/

section H1

variable {b : ℕ}

lemma sh1_rec (R : ReluDisj c) (hb : b < c.B) {a : ℕ} (ξ : Fin a → ℝ) (s : ℕ) :
    sh1 c T Fs Gs a (s + 1) b ξ = sh1 c T Fs Gs a s b ξ - c.η * AdamMlp.adSw c.ad (c.xs b)
      (fun i : Fin (s + 1) => AdamMlp.gEnt (fun r => sh1 c T Fs Gs a r b ξ)
        (fun r => sd1 c T Fs Gs a r b ξ / c.B) i) :=
  h1_rec_disj R.dact R.disj hb _ _ s

variable (R : ReluDisj c) (H : PairHyp c (.step (.var 0)) Fs Gs) (hb : b < c.B)
include R H hb

/-- For r ≤ s < T, the set {h1*_(r,b) > 0, level of the frozen history at r = 0} is null (the transposed use at r has
    a nonzero pivot). -/
lemma null_Fz {r s : ℕ} (hrs : r ≤ s) (hsT : s < T) (hp : (limP c T Fs Gs).piv (bI c.B d r b)) :
    stdPi (K c.B d T) {ξ | 0 < sh1 c T Fs Gs (K c.B d T) r b ξ ∧ sh1 c T Fs Gs (K c.B d T) r b ξ
      - c.η * AdamMlp.frzSum (AdamMlp.adSw c.ad (c.xs b))
        (AdamMlp.gEnt (fun i => sh1 c T Fs Gs (K c.B d T) i b ξ) (fun i => sd1 c T Fs Gs (K c.B d T) i b ξ / c.B))
        r s (sd1 c T Fs Gs (K c.B d T) r b ξ / c.B) = 0} = 0 := by
  have hjlt : bI c.B d r b < K c.B d T := bI_lt_K (by omega) hb
  have hL : GenX.pg ((limP c T Fs Gs).star (K c.B d T)) 0 (bI c.B d r b) (bI c.B d r b) ≠ 0 :=
    piv_slope_pw H.prog hjlt hp
  have hBne : (c.B : ℝ) ≠ 0 := Nat.cast_ne_zero.2 c.Bpos.ne'
  have hsI : ∀ i ≤ r, sI c.B d i ≤ bI c.B d r b := fun i hi => by
    have := sI_mono (B := c.B) (d := d) hi
    have := sI_le_fI (B := c.B) (d := d) r b
    unfold fI bI at *
    omega
  have hnull := AdamMlp.null_level (A := AdamMlp.adSw c.ad (c.xs b)) (η := c.η) (r := r) (s := s)
    (y := fun i => sh1 c T Fs Gs (K c.B d T) i b) (d := fun i ξ => sd1 c T Fs Gs (K c.B d T) i b ξ / c.B)
    (h := fun i => sh1 c T Fs Gs (K c.B d T) i b)
    (M := fun _ => GenX.pg ((limP c T Fs Gs).star (K c.B d T)) 0 (bI c.B d r b) (bI c.B d r b) / c.B) ⟨bI c.B d r b, hjlt⟩
    (fun g C α L hL => AdamMlp.frz_null_w H.hc.ad R.β₁0 R.β₁lt R.η (c.xs b) (R.supp hb) g hrs C α L hL)
    (fun t => (AdamMlp.continuous_adSw H.hc.ad (c.xs b) t).measurable) (meas_sh1 H _ · b)
    (fun i => (meas_sd1 H _ i b).div_const _) (meas_sh1 H _ · b) measurable_const
    (fun i hi ξ x => sh1_update_ge ξ ⟨bI c.B d r b, hjlt⟩ x i b (hsI i hi))
    (fun ξ x => sh1_update_ge ξ ⟨bI c.B d r b, hjlt⟩ x r b (hsI r le_rfl))
    (fun i hi ξ x => by
      beta_reduce
      rw [sd1_update_lt ξ ⟨bI c.B d r b, hjlt⟩ x]
      have := slot_lt (B := c.B) (r := i) (t := r) (b := b) hi hb
      show bI c.B d i b < bI c.B d r b
      unfold bI
      omega)
    (fun _ _ => rfl)
    (fun ξ x => by
      beta_reduce
      rw [sd1_update_self ξ ⟨bI c.B d r b, hjlt⟩ x rfl]
      ring)
  refine measure_mono_null (fun ξ hξ => ?_) hnull
  exact ⟨hξ.1, div_ne_zero hL hBne, hξ.2⟩

/-- **No atom at 0 for h1*_(r,b)** (r ≤ T), when ℓ'_b(f*_(t,b)) ≠ 0 at the limit outputs. -/
theorem null_h1 (hne : ∀ t < T, ∀ b < c.B, c.dl b (fLim c T Fs Gs t b) ≠ 0) {r : ℕ} (hr : r ≤ T) :
    stdPi (K c.B d T) {ξ | h1 c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) r b = 0} = 0 := by
  have e : ∀ s, {ξ : Fin (K c.B d T) → ℝ | h1 c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) s b = 0}
      = {ξ | sh1 c T Fs Gs (K c.B d T) s b ξ = 0} := fun s => by
    ext ξ
    change h1 c _ _ s b = 0 ↔ h1 c _ _ s b = 0
    rw [zStar_eq_top, uStar_eq_top]
  have hnull0 : stdPi (K c.B d T) {ξ | sh1 c T Fs Gs (K c.B d T) 0 b ξ = 0} = 0 := by
    obtain ⟨j0, hj0⟩ := R.supp hb
    have hda : d ≤ K c.B d T := by
      unfold K
      omega
    refine stdPi_zero_null_of_affine (⟨j0, lt_of_lt_of_le j0.isLt hda⟩ : Fin (K c.B d T))
      (meas_sh1 H _ 0 b) fun ξ => ?_
    obtain ⟨α, hα⟩ := sh1_zero_affine (T := T) (Fs := Fs) (Gs := Gs) b hda ξ j0
    exact ⟨c.xs b j0, α, hj0, fun x => by rw [hα x, add_comm]⟩
  rw [e]
  cases r with
  | zero => exact hnull0
  | succ s =>
      have hsT : s < T := by omega
      exact AdamMlp.null_of_traj (A := AdamMlp.adSw c.ad (c.xs b)) (η := c.η)
        (y := fun r => sh1 c T Fs Gs (K c.B d T) r b) (h := fun r => sh1 c T Fs Gs (K c.B d T) r b)
        (d := fun r ξ => sd1 c T Fs Gs (K c.B d T) r b ξ / c.B) (AdamMlp.adSw_zero_hist c.ad (c.xs b))
        (fun ξ s => sh1_rec R hb ξ s) hnull0 fun r hr0 =>
        null_Fz R H hb hr0 hsT ((relu_piv_all R H hne r (by omega) b hb).2 (by omega))

end H1

end TensorEngine.Programs.AdamBatch
