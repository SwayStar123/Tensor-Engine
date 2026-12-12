/- The closeness calculus of `RowCalc` for the row functionals of `net.scaleLr (lr z)`: on two programs whose rows
   read η (resp. η₀) as close random scalars (`LrScl`), they are close once the rows, moments and vector parameters
   they read are (`close_sfbR`, `close_svparR`, `close_sreR`). This lets one closeness induction compare the executed
   program at learning rates η_n with the frozen program at η₀ (`ContClose.lean`). -/
import TensorEngine.Proofs.AdamNet.RowCalc

open Finset

noncomputable section

namespace TensorEngine.Programs.AdamNet

open GenX GenX.NonSmooth AttentionAdam InProb
open Limits (PseudoLipschitz)

variable {Tag Mat Vec : Type} [Fintype Tag] [Fintype Vec] {net : Net Tag Mat Vec}

namespace Net

variable (net) in
/-- The direction of the own update of the vector parameters vs d at Adam step t + 1 of the scaled net, read at the rows
    rs d: Σ_d −lr_(vs d) adS(gradient history) · row_(t+1)(rs d), the own update divided by η. -/
def vdirQ {D : ℕ} (vs : Fin D → Vec) (rs : Fin D → RE Tag Vec) (t : ℕ) (η : ℝ) (u z : ℕ → ℝ) : ℝ :=
  ∑ d, -net.vlr (vs d) * AdamMlp.adS (net.acfg (net.veps (vs d)))
    (fun r : Fin (t + 1) => (net.scaleLr η).vOuterR u z (vs d) r) * (net.scaleLr η).reR u z (t + 1) (rs d)

/-! ### The learning rate read from the events: membership in a row class -/

section Gen

variable {C : RowFn → Prop} {Kk : PExpr 1 → RowFn → Prop} (hC : RowClass C Kk) (hev : ∀ e, C fun _ z => z e)
  {lr : (ℕ → ℝ) → ℝ} (hlr : C fun _ z => lr z) (hreg : net.RegPW)
include hC hev hlr hreg

/-- The adS step of a vector parameter's gradient history is in the class. -/
lemma sadS_c {t : ℕ} (hP : net.PrevSites Kk lr (t + 1)) (v : Vec) : C fun u z => AdamMlp.adS (net.acfg (net.veps v))
    (fun r : Fin (t + 1) => (net.scaleLr (lr z)).vOuterR u z v r) := by
  obtain ⟨L, hL⟩ := hreg.adS_pl (hreg.veps v) (t + 1)
  refine hC.vec (Q := fun (r : Fin (t + 1)) u z => (net.scaleLr (lr z)).vOuterR u z v r) (fun r => ?_) hL
  simp only [vOuterR_scaleLr]
  exact hC.fsum fun p => hC.mul
    (reR_all hC hev hlr hreg (hP.mono r.isLt.le) (hP r r.isLt).1 (hreg.vgrad v p).1 (((hP r r.isLt).2.2 v p).1))
    (reR_all hC hev hlr hreg (hP.mono r.isLt.le) (hP r r.isLt).1 (hreg.vgrad v p).2 (((hP r r.isLt).2.2 v p).2))

/-- The own-update direction of vector parameters is in the class. -/
theorem svdirQ_c {D : ℕ} (vs : Fin D → Vec) {rs : Fin D → RE Tag Vec} (hrs : ∀ d, (rs d).RegPW net.Bdd) (t : ℕ)
    (hP : net.PrevSites Kk lr (t + 1)) (hrow : net.RowSites Kk lr (t + 1) fun _ => True)
    (hsrs : ∀ d, (rs d).Sites (net.SiteAt Kk lr (t + 1))) : C fun u z => net.vdirQ vs rs t (lr z) u z :=
  hC.fsum fun d => hC.mul (hC.mul (hC.const _) (sadS_c hC hev hlr hreg hP (vs d)))
    (reR_all hC hev hlr hreg hP hrow (hrs d) (hsrs d))

omit hC hev hlr in
/-- A constant-init vector parameter stays bounded when the learning rate read is bounded. -/
theorem bdd_svparR {Λ : ℝ} (hΛ : ∀ z, |lr z| ≤ Λ) {v : Vec} (hv : net.Bdd v) (t : ℕ) :
    ∃ B, ∀ u z, |(net.scaleLr (lr z)).vparR u z v t| ≤ B := by
  obtain ⟨c, hc⟩ := Option.isSome_iff_exists.1 hv
  choose B hB0 hB using fun s : ℕ =>
    AdamMlp.adS_bound (c := net.acfg (net.veps v)) hreg.β₂pos hreg.β₂lt (hreg.veps v) (s + 1)
  refine ⟨|c| + Λ * |net.vlr v| * ∑ s : Fin t, B s, fun u z => ?_⟩
  have hinit : net.initR u v = c := by simp only [initR, hc]
  have hacc : |accUpd (net.acfg (net.veps v)) t ((net.scaleLr (lr z)).vOuterR u z v)| ≤ ∑ s : Fin t, B s :=
    (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun s _ => hB s _)
  rw [vparR_scaleLr, hinit]
  have hΛ0 : 0 ≤ Λ := (abs_nonneg _).trans (hΛ z)
  have h1 := mul_le_mul (mul_le_mul_of_nonneg_right (hΛ z) (abs_nonneg (net.vlr v))) hacc (abs_nonneg _)
    (mul_nonneg hΛ0 (abs_nonneg _))
  calc |c - lr z * net.vlr v * accUpd (net.acfg (net.veps v)) t ((net.scaleLr (lr z)).vOuterR u z v)|
      ≤ |c| + |lr z * net.vlr v * accUpd (net.acfg (net.veps v)) t ((net.scaleLr (lr z)).vOuterR u z v)| :=
        abs_sub _ _
    _ ≤ _ := by
      rw [abs_mul, abs_mul]
      linarith

end Gen

/-! ### Closeness: the learning rate read from the events is a close random scalar -/

section Close

variable {M K : ℕ} {A Z A' Z' : Rows M} {U Zs : (Fin K → ℝ) → ℕ → ℝ} {lr : (ℕ → ℝ) → ℝ}
  {C : RowFn → Prop} {Kk : PExpr 1 → RowFn → Prop}

/-- The learning rate read from the events of the two programs is a pair of close random scalars. -/
def LrScl (lr : (ℕ → ℝ) → ℝ) (Z Z' : Rows M) : Prop :=
  ∃ α α' : RV M, SCl α α' ∧ (∀ n Ws i, lr (Z n Ws i) = α n Ws) ∧ ∀ n Ws i, lr (Z' n Ws i) = α' n Ws

omit [Fintype Vec] in
/-- The learning rate read from the events, times c, is a pair of close random scalars on the two programs. -/
lemma LrScl.mul_const (h : LrScl lr Z Z') (c : ℝ) : ∃ α α' : RV M, SCl α α' ∧
    (∀ n Ws i, lr (Z n Ws i) * c = α n Ws) ∧ ∀ n Ws i, lr (Z' n Ws i) * c = α' n Ws := by
  obtain ⟨α, α', hα, hE, hI⟩ := h
  exact ⟨fun n Ws => α n Ws * c, fun n Ws => α' n Ws * c, hα.mul (SCl.const c), fun n Ws i => by rw [hE],
    fun n Ws i => by rw [hI]⟩

variable (hK : CloseCls C Kk A Z A' Z' U Zs) (hreg : net.RegPW) (hlr : C fun _ z => lr z) (hl : LrScl lr Z Z')
include hK hl

/-- A matrix-use output is close once its G-var and its event are. -/
theorem close_sfbR (t : ℕ) (b : Tag) (hcol : RowClose A Z A' Z' fun u _ => u (net.slot b t))
    (hev : RowClose A Z A' Z' fun _ z => z (net.slot b t)) :
    RowClose A Z A' Z' fun u z => (net.scaleLr (lr z)).fbR u z t b := by
  obtain ⟨α, α', hα, hE, hI⟩ := hl
  have hm := hK.lln.rowClose_mul_scl hev (hK.ev _) hα (σ := lr) hE hI
  simp only [fbR_scaleLr]
  unfold fbR
  split
  · exact rowClose_sub hcol (rowClose_const_mul hm _)
  · exact rowClose_sub hcol (rowClose_const_mul hm _)
  · exact rowClose_const 0

include hreg hlr

/-- **A vector parameter is close** once its init and the factors of its gradient history are, given the kernel
    sites of the steps before t. -/
theorem close_svparR (v : Vec) (t : ℕ) (hP : net.PrevSites Kk lr t)
    (hinit : RowClose A Z A' Z' fun u _ => net.initR u v)
    (hfac : ∀ r < t, ∀ p, RowClose A Z A' Z' (fun u z => (net.scaleLr (lr z)).reR u z r ((net.vgrad v).l p)) ∧
      RowClose A Z A' Z' (fun u z => (net.scaleLr (lr z)).reR u z r ((net.vgrad v).r p))) :
    RowClose A Z A' Z' fun u z => (net.scaleLr (lr z)).vparR u z v t := by
  obtain ⟨α, α', hα, hE, hI⟩ := hl.mul_const (net.vlr v)
  have hQ : ∀ r < t, ∀ p, C (fun u z => (net.scaleLr (lr z)).reR u z r ((net.vgrad v).l p)) ∧
      C (fun u z => (net.scaleLr (lr z)).reR u z r ((net.vgrad v).r p)) := fun r hr p =>
    ⟨reR_all hK.cls hK.ev hlr hreg (hP.mono hr.le) (hP r hr).1 (hreg.vgrad v p).1 ((hP r hr).2.2 v p).1,
      reR_all hK.cls hK.ev hlr hreg (hP.mono hr.le) (hP r hr).1 (hreg.vgrad v p).2 ((hP r hr).2.2 v p).2⟩
  have hr : ∀ (s : Fin t) (r : Fin (s + 1)), (r : ℕ) < t := fun s r => by
    have := r.isLt
    have := s.isLt
    omega
  simp only [vparR_scaleLr, accUpd, vOuterR_scaleLr]
  refine rowClose_sub hinit (hK.lln.rowClose_mul_scl (rowClose_sum fun s : Fin t => ?_) ?_ hα
    (σ := fun z => lr z * net.vlr v) hE hI)
  · obtain ⟨L, -, hL'⟩ := hreg.adS_lip (hreg.veps v) (s + 1)
    obtain ⟨B, -, hB⟩ := AdamMlp.adS_bound (c := net.acfg (net.veps v)) hreg.β₂pos hreg.β₂lt (hreg.veps v) (s + 1)
    exact hK.lln.rowClose_lip_sum_mul
      (q := fun (r : Fin (s + 1)) p u z => (net.scaleLr (lr z)).reR u z r ((net.vgrad v).l p))
      (r := fun (r : Fin (s + 1)) p u z => (net.scaleLr (lr z)).reR u z r ((net.vgrad v).r p))
      (fun r p => (hfac r (hr s r) p).1) (fun r p => (hfac r (hr s r) p).2) (fun r p => (hQ r (hr s r) p).1)
      (fun r p => (hQ r (hr s r) p).2) hB hL'
  · refine hK.cls.fsum fun s => ?_
    obtain ⟨L, hL'⟩ := hreg.adS_pl (hreg.veps v) (s + 1)
    refine hK.cls.vec (fun r => hK.cls.fsum fun p => hK.cls.mul ?_ ?_) hL'
    · exact (hQ r (hr s r) p).1
    · exact (hQ r (hr s r) p).2

omit hl in
/-- **Row expressions are close by induction on the expression**: given the matrix-use outputs and moments of rank
    below r and the vector parameters at step t, the kernel sites before step t and the row sites at t. -/
theorem close_sreR (hwf : net.WF) {Λ : ℝ} (hΛ : ∀ z, |lr z| ≤ Λ) (t : ℕ) {r : ℕ}
    (hP : net.PrevSites Kk lr t) (hrow : net.RowSites Kk lr t fun _ => True)
    (hfb : ∀ b, net.N.rk b < r → RowClose A Z A' Z' fun u z => (net.scaleLr (lr z)).fbR u z t b)
    (hmom : ∀ b, net.N.rk b < r → ∃ α α' : RV M, SCl α α' ∧ (∀ n Ws i, net.momR (Z n Ws i) t b = α n Ws) ∧
      ∀ n Ws i, net.momR (Z' n Ws i) t b = α' n Ws)
    (hw : ∀ v, RowClose A Z A' Z' fun u z => (net.scaleLr (lr z)).vparR u z v t) {e : RE Tag Vec}
    (he : e.RegPW net.Bdd) (hr : e.Reads fun b => net.N.rk b < r) (hse : e.Sites (net.SiteAt Kk lr t)) :
    RowClose A Z A' Z' fun u z => (net.scaleLr (lr z)).reR u z t e := by
  simp only [reR_scaleLr]
  have hwP := vpar_c hK.cls hK.ev hlr hreg t hP
  have hfbP := fb_c (net := net) hK.cls hK.ev hlr t
  refine close_eval (bdd := net.Bdd) (P := fun b => net.N.rk b < r) hK
    (ρ := fun u z => net.rowVal ((net.scaleLr (lr z)).fbR u z t) (net.momR z t)
      fun v => (net.scaleLr (lr z)).vparR u z v t)
    (μ := fun z => net.momR z t)
    (close_rowVal hK hreg hwf t hfbP (mom_c hK.cls hK.ev t) hwP (fun _ hv => bdd_svparR hreg hΛ hv t)
      (fun a e hI => hrow a e trivial hI) hfb hmom hw)
    (fun b => rowVal_c hK.cls hreg (P := fun _ => True) (fun _ _ _ _ => trivial) hfbP (mom_c hK.cls hK.ev t) hwP
      (fun a e _ hI => hrow a e trivial hI) b trivial)
    (mom_c hK.cls hK.ev t) hmom hw hwP (fun _ hv => bdd_svparR hreg hΛ hv t) e he hr ?_
  refine RE.Sites.mono ?_ e hse
  intro p e' h
  unfold SiteAt at h
  simpa only [reR_scaleLr] using h

omit hl in
/-- **The own-update direction of vector parameters is close** once the rows of its gradient histories (steps ≤ t) and
    its input rows (step t + 1) are, given the kernel sites up to step t and the row sites at step t + 1. -/
theorem close_svdirQ {D : ℕ} (vs : Fin D → Vec) {rs : Fin D → RE Tag Vec} (hrs : ∀ d, (rs d).RegPW net.Bdd) (t : ℕ)
    (hP : net.PrevSites Kk lr (t + 1)) (hrow : net.RowSites Kk lr (t + 1) fun _ => True)
    (hsrs : ∀ d, (rs d).Sites (net.SiteAt Kk lr (t + 1)))
    (hfac : ∀ r ≤ t, ∀ d p,
      RowClose A Z A' Z' (fun u z => (net.scaleLr (lr z)).reR u z r ((net.vgrad (vs d)).l p)) ∧
      RowClose A Z A' Z' (fun u z => (net.scaleLr (lr z)).reR u z r ((net.vgrad (vs d)).r p)))
    (hin : ∀ d, RowClose A Z A' Z' fun u z => (net.scaleLr (lr z)).reR u z (t + 1) (rs d)) :
    RowClose A Z A' Z' fun u z => net.vdirQ vs rs t (lr z) u z := by
  refine rowClose_sum fun d => ?_
  obtain ⟨L, -, hL'⟩ := hreg.adS_lip (hreg.veps (vs d)) (t + 1)
  obtain ⟨B, hB0, hB⟩ :=
    AdamMlp.adS_bound (c := net.acfg (net.veps (vs d))) hreg.β₂pos hreg.β₂lt (hreg.veps (vs d)) (t + 1)
  have hg : ∀ (r : Fin (t + 1)) p, C (fun u z => (net.scaleLr (lr z)).reR u z r ((net.vgrad (vs d)).l p)) ∧
      C (fun u z => (net.scaleLr (lr z)).reR u z r ((net.vgrad (vs d)).r p)) := fun r p => by
    have hrt : (r : ℕ) < t + 1 := r.isLt
    exact ⟨reR_all hK.cls hK.ev hlr hreg (hP.mono hrt.le) (hP r hrt).1 (hreg.vgrad (vs d) p).1
        ((hP r hrt).2.2 (vs d) p).1,
      reR_all hK.cls hK.ev hlr hreg (hP.mono hrt.le) (hP r hrt).1 (hreg.vgrad (vs d) p).2
        ((hP r hrt).2.2 (vs d) p).2⟩
  have hadS : RowClose A Z A' Z' fun u z => AdamMlp.adS (net.acfg (net.veps (vs d)))
      (fun r : Fin (t + 1) => (net.scaleLr (lr z)).vOuterR u z (vs d) r) := by
    simp only [vOuterR_scaleLr]
    exact hK.lln.rowClose_lip_sum_mul
      (q := fun (r : Fin (t + 1)) p u z => (net.scaleLr (lr z)).reR u z r ((net.vgrad (vs d)).l p))
      (r := fun (r : Fin (t + 1)) p u z => (net.scaleLr (lr z)).reR u z r ((net.vgrad (vs d)).r p))
      (fun r p => (hfac r (Nat.lt_succ_iff.1 r.isLt) d p).1) (fun r p => (hfac r (Nat.lt_succ_iff.1 r.isLt) d p).2)
      (fun r p => (hg r p).1) (fun r p => (hg r p).2) hB hL'
  have h := hK.lln.rowClose_mul_bdd (hin d) (rowClose_const_mul hadS (-net.vlr (vs d)))
    (reR_all hK.cls hK.ev hlr hreg hP hrow (hrs d) (hsrs d)) (mul_nonneg (abs_nonneg (net.vlr (vs d))) hB0)
    fun u z => by
      rw [abs_mul, abs_neg]
      exact mul_le_mul_of_nonneg_left (hB _) (abs_nonneg _)
  simpa only [mul_comm, mul_assoc] using h

end Close

end Net

end TensorEngine.Programs.AdamNet
