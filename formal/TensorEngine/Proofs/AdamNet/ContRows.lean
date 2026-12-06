/- The closeness calculus of `RowCalc` for the row functionals of `net.scaleLr (lr z)`: on two programs whose rows
   read η (resp. η₀) as close random scalars (`LrScl`), they are close once the rows, moments and vector parameters
   they read are (`close_sfbR`, `close_svparR`, `close_sreR`). This lets one closeness induction compare the executed
   program at learning rates η_n with the frozen program at η₀ (`ContClose.lean`). -/
import TensorEngine.Proofs.AdamNet.RowCalc

open Finset

noncomputable section

namespace TensorEngine.Programs.AdamNet

open GenX InProb
open Limits (PseudoLipschitz)

variable {Tag Mat Vec : Type} [Fintype Tag] [Fintype Vec] {net : Net Tag Mat Vec}

namespace Net

variable (net) in
/-- The direction of the own update of the vector parameters vs d at Adam step t + 1 of the scaled net, read at the rows
    rs d: Σ_d −lr_(vs d) adS(gradient history) · row_(t+1)(rs d), the own update divided by η. -/
def vdirQ {D : ℕ} (vs : Fin D → Vec) (rs : Fin D → RE Tag Vec) (t : ℕ) (η : ℝ) (u z : ℕ → ℝ) : ℝ :=
  ∑ d, -net.vlr (vs d) * AdamMlp.adS (net.acfg (net.veps (vs d)))
    (fun r : Fin (t + 1) => (net.scaleLr η).vOuterR u z (vs d) r) * (net.scaleLr η).reR u z (t + 1) (rs d)

/-! ### Pseudo-Lipschitz: the learning rate read from the events -/

section GenPL

variable (hreg : net.Reg) {lr : (ℕ → ℝ) → ℝ} (hlr : GenPL fun _ z => lr z)
include hlr hreg

/-- The adS step of a vector parameter's gradient history is pseudo-Lipschitz. -/
lemma genPL_sadS (v : Vec) (t : ℕ) : GenPL fun u z => AdamMlp.adS (net.acfg (net.veps v))
    (fun r : Fin (t + 1) => (net.scaleLr (lr z)).vOuterR u z v r) := by
  obtain ⟨L, hL⟩ := hreg.adS_pl (hreg.veps v) (t + 1)
  refine GenPL.vec (Q := fun (r : Fin (t + 1)) u z => (net.scaleLr (lr z)).vOuterR u z v r) (fun r => ?_) hL
  simp only [vOuterR_scaleLr]
  exact GenPL.fsum univ fun p _ =>
    genPL_mul (genPL_sreR hreg hlr r (hreg.vgrad v p).1) (genPL_sreR hreg hlr r (hreg.vgrad v p).2)

theorem genPL_svdirQ {D : ℕ} (vs : Fin D → Vec) {rs : Fin D → RE Tag Vec} (hrs : ∀ d, (rs d).Reg net.Bdd) (t : ℕ) :
    GenPL fun u z => net.vdirQ vs rs t (lr z) u z :=
  GenPL.fsum univ fun d _ => genPL_mul (genPL_mul (genPL_const _) (genPL_sadS hreg hlr (vs d) t))
    (genPL_sreR hreg hlr (t + 1) (hrs d))

end GenPL

section Entry

variable [plan : net.EntryPlan]

/-- At each finite step, constant-init vector entries stay bounded under bounded rates. -/
theorem bdd_svparR (hreg : net.EntryReg) {lr : (ℕ → ℝ) → ℝ} {Λ : ℝ} (hΛ : ∀ z, |lr z| ≤ Λ)
    {v : Vec} (hv : net.Bdd v) (t : ℕ) :
    ∃ B, ∀ u z, |(net.scaleLr (lr z)).vparR u z v t| ≤ B := by
  obtain ⟨c, hc⟩ := Option.isSome_iff_exists.1 hv
  obtain ⟨B, -, hB0, -, hB, -⟩ := (hreg.vector v).accumulate (plan.vector v).2.c t
  refine ⟨|net.vCarry v t c| + Λ * |net.vlr v| * B, fun u z => ?_⟩
  have hinit : net.initR u v = c := by simp only [initR, hc]
  have hacc : |net.vAcc v t ((net.scaleLr (lr z)).vOuterR u z v)| ≤ B := by
    simpa only [vAcc, entrySum, historyAccum,
      AdamMlp.carry_eq _ _ (fun h => plan.vector_keep h v)] using
      hB (fun r => (net.scaleLr (lr z)).vOuterR u z v r)
  rw [vparR_scaleLr, hinit]
  refine (abs_sub _ _).trans (add_le_add (le_refl _) ?_)
  rw [abs_mul, abs_mul]
  exact mul_le_mul (mul_le_mul_of_nonneg_right (hΛ z) (abs_nonneg _)) hacc
    (abs_nonneg _) (mul_nonneg ((abs_nonneg _).trans (hΛ z)) (abs_nonneg _))

/-! ### Closeness: the learning rate read from the events is a close random scalar -/

section Close

variable {M K : ℕ} {A Z A' Z' : Rows M} {U Zs : (Fin K → ℝ) → ℕ → ℝ} {lr : (ℕ → ℝ) → ℝ}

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

variable (hreg : net.EntryReg) (hL : RowsLLN GenPL A' Z' U Zs) (hlr : GenPL fun _ z => lr z) (hS : LrScl lr Z Z')
include hL hS

/-- A matrix-use output is close once its G-var and its event are. -/
theorem close_sfbR (t : ℕ) (b : Tag) (hcol : RowClose A Z A' Z' fun u _ => u (net.slot b t))
    (hev : RowClose A Z A' Z' fun _ z => z (net.slot b t)) :
    RowClose A Z A' Z' fun u z => (net.scaleLr (lr z)).fbR u z t b := by
  obtain ⟨α, α', hα, hE, hI⟩ := hS
  have hm := hL.rowClose_mul_scl hev (genPL_ev _) hα (σ := lr) hE hI
  simp only [fbR_scaleLr]
  unfold fbR
  split <;> try simp only [mCarry_eq]
  · exact rowClose_sub (rowClose_const_mul hcol _) (rowClose_const_mul hm _)
  · exact rowClose_sub (rowClose_const_mul hcol _) (rowClose_const_mul hm _)
  · exact rowClose_const 0

include hreg hlr

/-- **A vector parameter is close** once its init and the factors of its gradient history are. -/
theorem close_svparR (v : Vec) (t : ℕ) (hinit : RowClose A Z A' Z' fun u _ => net.initR u v)
    (hfac : ∀ r < t, ∀ p, RowClose A Z A' Z' (fun u z => (net.scaleLr (lr z)).reR u z r ((net.vgrad v).l p)) ∧
      RowClose A Z A' Z' (fun u z => (net.scaleLr (lr z)).reR u z r ((net.vgrad v).r p))) :
    RowClose A Z A' Z' fun u z => (net.scaleLr (lr z)).vparR u z v t := by
  obtain ⟨α, α', hα, hE, hI⟩ := hS.mul_const (net.vlr v)
  have hP : ∀ r p, GenPL (fun u z => (net.scaleLr (lr z)).reR u z r ((net.vgrad v).l p)) ∧
      GenPL (fun u z => (net.scaleLr (lr z)).reR u z r ((net.vgrad v).r p)) := fun r p =>
    ⟨genPL_sreR hreg hlr r (hreg.vgrad v p).1, genPL_sreR hreg hlr r (hreg.vgrad v p).2⟩
  simp only [vparR_scaleLr, vCarry_eq, vAcc, entrySum, vOuterR_scaleLr,
    AdamMlp.carry_eq _ _ (fun h => plan.vector_keep h v)]
  refine rowClose_sub (rowClose_const_mul hinit _) (hL.rowClose_mul_scl
    (rowClose_sum fun s : Fin t => rowClose_const_mul ?_ _) ?_ hα
    (σ := fun z => lr z * net.vlr v) hE hI)
  · obtain ⟨B, L, hB, hL'⟩ := hreg.vector v s
    have hr : ∀ (r : Fin (s + 1)), r.val < t := fun r => by
      have := r.isLt
      have := s.isLt
      omega
    exact hL.rowClose_lip_sum_mul
      (q := fun (r : Fin (s + 1)) p u z => (net.scaleLr (lr z)).reR u z r ((net.vgrad v).l p))
      (r := fun (r : Fin (s + 1)) p u z => (net.scaleLr (lr z)).reR u z r ((net.vgrad v).r p))
      (fun r p => (hfac r (hr r) p).1) (fun r p => (hfac r (hr r) p).2) (fun r p => (hP r p).1)
      (fun r p => (hP r p).2) hB hL'
  · refine GenPL.fsum univ fun s _ => ?_
    obtain ⟨L, hL'⟩ := AdamMlp.history_pl (hreg.vector v) s
    refine genPL_mul (genPL_const _) ?_
    exact GenPL.vec (fun r => GenPL.fsum univ fun p _ => genPL_mul (hP r p).1 (hP r p).2) hL'

omit hS in
/-- **Row expressions are close by induction on the expression**: given the matrix-use outputs and moments of rank
    below r and the vector parameters at step t. -/
theorem close_sreR (hwf : net.WF) {Λ : ℝ} (hΛ : ∀ z, |lr z| ≤ Λ) (t : ℕ) {r : ℕ}
    (hfb : ∀ b, net.N.rk b < r → RowClose A Z A' Z' fun u z => (net.scaleLr (lr z)).fbR u z t b)
    (hmom : ∀ b, net.N.rk b < r → ∃ α α' : RV M, SCl α α' ∧ (∀ n Ws i, net.momR (Z n Ws i) t b = α n Ws) ∧
      ∀ n Ws i, net.momR (Z' n Ws i) t b = α' n Ws)
    (hw : ∀ v, RowClose A Z A' Z' fun u z => (net.scaleLr (lr z)).vparR u z v t) {e : RE Tag Vec}
    (he : e.Reg net.Bdd) (hr : e.Reads fun b => net.N.rk b < r) :
    RowClose A Z A' Z' fun u z => (net.scaleLr (lr z)).reR u z t e := by
  simp only [reR_scaleLr]
  exact close_eval (bdd := net.Bdd) (P := fun b => net.N.rk b < r) hL
    (ρ := fun u z => net.rowVal ((net.scaleLr (lr z)).fbR u z t) (net.momR z t)
      fun v => (net.scaleLr (lr z)).vparR u z v t)
    (μ := fun z => net.momR z t)
    (close_rowVal hreg hwf hL t (genPL_sfbR hlr t) (genPL_svparR hreg hlr · t)
      (fun _ hv => bdd_svparR hreg hΛ hv t) hfb hmom hw)
    (genPL_rowVal hreg t (genPL_sfbR hlr t) (genPL_svparR hreg hlr · t)) (genPL_momR t) hmom hw
    (genPL_svparR hreg hlr · t) (fun _ hv => bdd_svparR hreg hΛ hv t) e he hr

end Close

end Entry

section Own

variable {M K : ℕ} {A Z A' Z' : Rows M} {U Zs : (Fin K → ℝ) → ℕ → ℝ} {lr : (ℕ → ℝ) → ℝ}
  (hreg : net.Reg) (hL : RowsLLN GenPL A' Z' U Zs) (hlr : GenPL fun _ z => lr z)
include hreg hL hlr

/-- **The own-update direction of vector parameters is close** once the rows of its gradient histories (steps ≤ t) and
    its input rows (step t + 1) are. -/
theorem close_svdirQ {D : ℕ} (vs : Fin D → Vec) {rs : Fin D → RE Tag Vec} (hrs : ∀ d, (rs d).Reg net.Bdd) (t : ℕ)
    (hfac : ∀ r ≤ t, ∀ d p,
      RowClose A Z A' Z' (fun u z => (net.scaleLr (lr z)).reR u z r ((net.vgrad (vs d)).l p)) ∧
      RowClose A Z A' Z' (fun u z => (net.scaleLr (lr z)).reR u z r ((net.vgrad (vs d)).r p)))
    (hin : ∀ d, RowClose A Z A' Z' fun u z => (net.scaleLr (lr z)).reR u z (t + 1) (rs d)) :
    RowClose A Z A' Z' fun u z => net.vdirQ vs rs t (lr z) u z := by
  refine rowClose_sum fun d => ?_
  obtain ⟨L, -, hL'⟩ := hreg.adS_lip (hreg.veps (vs d)) (t + 1)
  obtain ⟨B, hB0, hB⟩ :=
    AdamMlp.adS_bound (c := net.acfg (net.veps (vs d))) hreg.β₂pos hreg.β₂lt (hreg.veps (vs d)) (t + 1)
  have hadS : RowClose A Z A' Z' fun u z => AdamMlp.adS (net.acfg (net.veps (vs d)))
      (fun r : Fin (t + 1) => (net.scaleLr (lr z)).vOuterR u z (vs d) r) := by
    simp only [vOuterR_scaleLr]
    exact hL.rowClose_lip_sum_mul
      (q := fun (r : Fin (t + 1)) p u z => (net.scaleLr (lr z)).reR u z r ((net.vgrad (vs d)).l p))
      (r := fun (r : Fin (t + 1)) p u z => (net.scaleLr (lr z)).reR u z r ((net.vgrad (vs d)).r p))
      (fun r p => (hfac r (Nat.lt_succ_iff.1 r.isLt) d p).1) (fun r p => (hfac r (Nat.lt_succ_iff.1 r.isLt) d p).2)
      (fun r p => genPL_sreR hreg hlr r (hreg.vgrad (vs d) p).1)
      (fun r p => genPL_sreR hreg hlr r (hreg.vgrad (vs d) p).2) hB hL'
  have h := hL.rowClose_mul_bdd (hin d) (rowClose_const_mul hadS (-net.vlr (vs d)))
    (genPL_sreR hreg hlr (t + 1) (hrs d)) (mul_nonneg (abs_nonneg (net.vlr (vs d))) hB0) fun u z => by
      rw [abs_mul, abs_neg]
      exact mul_le_mul_of_nonneg_left (hB _) (abs_nonneg _)
  simpa only [mul_comm, mul_assoc] using h

end Own

end Net

end TensorEngine.Programs.AdamNet
