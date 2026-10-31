/- An AdamNet with every learning rate scaled by η (`Net.scaleLr`), and its row functionals with η read from the
   events (`lr z`): the calculus of `RowCalc` for these functionals.

   The row functionals of `net.scaleLr η` depend on η only through the matrix-use outputs (G-var minus η lr times the
   event) and the vector parameters (init minus η lr times the accumulated Adam update). With η = lr z a pseudo-Lipschitz
   bounded functional of the events, they are pseudo-Lipschitz (`genPL_sreR`, `genPL_svparR`, ...); on two programs
   whose rows read η (resp. η₀) as close random scalars (`LrScl`), they are close once the rows, moments and vector
   parameters they read are (`close_sfbR`, `close_svparR`, `close_sreR`). This lets one closeness induction compare
   the executed program at learning rates η_n with the frozen program at η₀ (`ContClose.lean`). -/
import TensorEngine.Proofs.AdamNet.RowCalc

open Finset

noncomputable section

namespace TensorEngine.Programs.AdamNet

open GenX InProb
open Limits (PseudoLipschitz)

variable {Tag Mat Vec : Type} [Fintype Tag] (net : Net Tag Mat Vec)

namespace Net

/-- Every learning rate scaled by η. -/
def scaleLr (η : ℝ) : Net Tag Mat Vec := { net with mlr := fun k => η * net.mlr k, vlr := fun v => η * net.vlr v }

variable {net}

lemma scaleLr_reg (hreg : net.Reg) (η : ℝ) : (net.scaleLr η).Reg :=
  ⟨hreg.β₂pos, hreg.β₂lt, hreg.meps, hreg.veps, hreg.ins, hreg.mgrad, hreg.vgrad⟩

lemma scaleLr_wf (hwf : net.WF) (η : ℝ) : (net.scaleLr η).WF := hwf

/-- The rows of a coordinate do not read the learning rates. -/
lemma rowVal_scaleLr (η : ℝ) : (net.scaleLr η).rowVal = net.rowVal := by
  funext fb m w a
  induction h : net.N.rk a using Nat.strong_induction_on generalizing a with
  | _ k ih =>
  rw [rowVal, rowVal]
  show (match net.ins a with
    | .row e => e.eval (fun b => if _h : net.N.rk b < net.N.rk a then (net.scaleLr η).rowVal fb m w b else 0) m w
    | .mom _ _ => 0
    | .fwd _ _ => fb a
    | .bwd _ _ => fb a) = _
  split
  · next e he =>
      simp only [he]
      congr 1
      funext b
      split_ifs with hb
      · exact ih _ (h ▸ hb) b rfl
      · rfl
  all_goals simp_all

variable [Fintype Vec]

/-! ### The row functions of the scaled net -/

section Scaled

variable (η : ℝ) (u z : ℕ → ℝ)

/-- A matrix-use output of the scaled net: the base net's on the events scaled by η. -/
lemma fbR_scaleLr (t : ℕ) (b : Tag) : (net.scaleLr η).fbR u z t b = net.fbR u (fun s => η * z s) t b := by
  have hs : (net.scaleLr η).slot = net.slot := rfl
  unfold fbR
  rw [hs]
  rcases hi : net.ins b with ⟨k, e⟩ | ⟨k, e⟩ | e | ⟨e, e'⟩
  all_goals
    simp only [scaleLr, hi]
  all_goals ring

lemma vparR_scaleLr (v : Vec) (t : ℕ) : (net.scaleLr η).vparR u z v t =
    net.initR u v - η * net.vlr v * accUpd (net.acfg (net.veps v)) t ((net.scaleLr η).vOuterR u z v) :=
  vparR_eq (net.scaleLr η) u z v t

lemma reR_scaleLr (t : ℕ) (e : RE Tag Vec) : (net.scaleLr η).reR u z t e =
    e.eval (net.rowVal ((net.scaleLr η).fbR u z t) (net.momR z t) fun v => (net.scaleLr η).vparR u z v t)
      (net.momR z t) fun v => (net.scaleLr η).vparR u z v t := by
  unfold reR ev
  rw [rowVal_scaleLr]
  rfl

lemma vOuterR_scaleLr (v : Vec) (r : ℕ) : (net.scaleLr η).vOuterR u z v r =
    ∑ p, (net.scaleLr η).reR u z r ((net.vgrad v).l p) * (net.scaleLr η).reR u z r ((net.vgrad v).r p) := rfl

section ORow

variable (k : Mat) (tr : Bool) (e : RE Tag Vec) (t : ℕ)

lemma oRow_scaleLr_own (c : Fin (t * net.oP k)) :
    (net.scaleLr η).oRow k tr e t u z (Fin.castAdd 1 (Fin.castAdd (t * net.oP k) c) :
      Fin (t * net.oP k + t * net.oP k + 1)) =
      (net.scaleLr η).reR u z (finProdFinEquiv.symm c).1
        (if !tr then (net.mgrad k).l (finProdFinEquiv.symm c).2 else (net.mgrad k).r (finProdFinEquiv.symm c).2) :=
  (Fin.append_left _ _ _).trans (Fin.append_left _ _ _)

lemma oRow_scaleLr_other (c : Fin (t * net.oP k)) :
    (net.scaleLr η).oRow k tr e t u z (Fin.castAdd 1 (Fin.natAdd (t * net.oP k) c) :
      Fin (t * net.oP k + t * net.oP k + 1)) =
      (net.scaleLr η).reR u z (finProdFinEquiv.symm c).1
        (if tr then (net.mgrad k).l (finProdFinEquiv.symm c).2 else (net.mgrad k).r (finProdFinEquiv.symm c).2) :=
  (Fin.append_left _ _ _).trans (Fin.append_right _ _ _)

lemma oRow_scaleLr_in (c : Fin 1) :
    (net.scaleLr η).oRow k tr e t u z (Fin.natAdd (t * net.oP k + t * net.oP k) c :
      Fin (t * net.oP k + t * net.oP k + 1)) = (net.scaleLr η).reR u z t e :=
  Fin.append_right _ _ _

end ORow

lemma phiR_scaleLr (j : ℕ) : (net.scaleLr η).phiR u z j =
    match net.lab j with
    | some (a, t) => match net.ins a with
      | .fwd _ e => (net.scaleLr η).reR u z t e
      | .bwd _ e => (net.scaleLr η).reR u z t e
      | _ => 1
    | none => 1 := rfl

lemma psiR_scaleLr (j : ℕ) : (net.scaleLr η).psiR u z j =
    match net.lab j with
    | some (a, t) => match net.ins a with
      | .mom e e' => (net.scaleLr η).reR u z t e * (net.scaleLr η).reR u z t e'
      | _ => 0
    | none => 0 := rfl

end Scaled

variable (net) in
/-- The direction of the own update of the vector parameters vs d at Adam step t + 1 of the scaled net, read at the rows
    rs d: Σ_d −lr_(vs d) adS(gradient history) · row_(t+1)(rs d), the own update divided by η. -/
def vdirQ {D : ℕ} (vs : Fin D → Vec) (rs : Fin D → RE Tag Vec) (t : ℕ) (η : ℝ) (u z : ℕ → ℝ) : ℝ :=
  ∑ d, -net.vlr (vs d) * AdamMlp.adS (net.acfg (net.veps (vs d)))
    (fun r : Fin (t + 1) => (net.scaleLr η).vOuterR u z (vs d) r) * (net.scaleLr η).reR u z (t + 1) (rs d)

/-! ### Rows of a coordinate for general matrix-use outputs and vector parameters -/

section RowVal

variable {fb : (ℕ → ℝ) → (ℕ → ℝ) → Tag → ℝ} {w : (ℕ → ℝ) → (ℕ → ℝ) → Vec → ℝ}

omit [Fintype Vec] in
lemma rowVal_use {a : Tag} {k : Mat} {e : RE Tag Vec} (h : net.ins a = .fwd k e ∨ net.ins a = .bwd k e)
    (fb m : Tag → ℝ) (w : Vec → ℝ) : net.rowVal fb m w a = fb a := by
  rw [rowVal]
  rcases h with h | h
  all_goals simp only [h]

omit [Fintype Vec] in
lemma rowVal_mom {a : Tag} {e e' : RE Tag Vec} (h : net.ins a = .mom e e') (fb m : Tag → ℝ) (w : Vec → ℝ) :
    net.rowVal fb m w a = 0 := by
  rw [rowVal]
  simp only [h]

omit [Fintype Vec] in
lemma rowVal_row_guard {a : Tag} {e : RE Tag Vec} (h : net.ins a = .row e) (fb m : Tag → ℝ) (w : Vec → ℝ) :
    net.rowVal fb m w a = e.eval (fun b => if _h : net.N.rk b < net.N.rk a then net.rowVal fb m w b else 0) m w := by
  rw [rowVal]
  simp only [h]

/-- The rows of a coordinate are pseudo-Lipschitz once the matrix-use outputs and vector parameters are. -/
lemma genPL_rowVal_gen (hreg : net.Reg) (t : ℕ) (hfb : ∀ b, GenPL fun u z => fb u z b)
    (hw : ∀ v, GenPL fun u z => w u z v) : ∀ a, GenPL fun u z => net.rowVal (fb u z) (net.momR z t) (w u z) a := by
  intro a
  induction h : net.N.rk a using Nat.strong_induction_on generalizing a with
  | _ k ih =>
  rcases hI : net.ins a with ⟨k', e⟩ | ⟨k', e⟩ | e | ⟨e, e'⟩
  · simp only [rowVal_use (Or.inl hI)]
    exact hfb a
  · simp only [rowVal_use (Or.inr hI)]
    exact hfb a
  · simp only [rowVal_row_guard hI]
    have he := hreg.ins a
    rw [hI] at he
    refine genPL_eval (bdd := net.Bdd) (fun b => ?_) (fun b => genPL_momR t b) hw e he
    by_cases hb : net.N.rk b < net.N.rk a
    · simp only [hb, ↓reduceDIte]
      exact ih _ (h ▸ hb) b rfl
    · simp only [hb, ↓reduceDIte]
      exact genPL_const 0
  · simp only [rowVal_mom hI]
    exact genPL_const 0

end RowVal

/-! ### Pseudo-Lipschitz: the learning rate read from the events -/

section GenPL

variable (hreg : net.Reg) {lr : (ℕ → ℝ) → ℝ} (hlr : GenPL fun _ z => lr z)
include hlr

lemma genPL_sfbR (t : ℕ) (b : Tag) : GenPL fun u z => (net.scaleLr (lr z)).fbR u z t b := by
  simp only [fbR_scaleLr]
  unfold fbR
  split
  · exact (genPL_col _).sub (genPL_mul (genPL_const _) (genPL_mul hlr (genPL_ev _)))
  · exact (genPL_col _).sub (genPL_mul (genPL_const _) (genPL_mul hlr (genPL_ev _)))
  · exact genPL_const 0

include hreg

lemma genPL_sreR_of (t : ℕ) (hw : ∀ v, GenPL fun u z => (net.scaleLr (lr z)).vparR u z v t) {e : RE Tag Vec}
    (he : e.Reg net.Bdd) : GenPL fun u z => (net.scaleLr (lr z)).reR u z t e := by
  simp only [reR_scaleLr]
  exact genPL_eval (bdd := net.Bdd) (genPL_rowVal_gen hreg t (genPL_sfbR hlr t) hw) (genPL_momR t) hw e he

theorem genPL_svparR (v : Vec) (t : ℕ) : GenPL fun u z => (net.scaleLr (lr z)).vparR u z v t := by
  induction t using Nat.strong_induction_on generalizing v with
  | _ t ih =>
  simp only [vparR_scaleLr]
  refine (genPL_initR v).sub (genPL_mul (genPL_mul hlr (genPL_const _))
    (genPL_accUpd (g := fun r u z => (net.scaleLr (lr z)).vOuterR u z v r) (adS_pl' hreg (hreg.veps v))
      fun r hr => ?_))
  show GenPL fun u z => (net.scaleLr (lr z)).vOuterR u z v r
  simp only [vOuterR_scaleLr]
  refine GenPL.fsum univ fun p _ => genPL_mul ?_ ?_
  · exact genPL_sreR_of hreg hlr r (fun v' => ih r hr v') (hreg.vgrad v p).1
  · exact genPL_sreR_of hreg hlr r (fun v' => ih r hr v') (hreg.vgrad v p).2

theorem genPL_sreR (t : ℕ) {e : RE Tag Vec} (he : e.Reg net.Bdd) :
    GenPL fun u z => (net.scaleLr (lr z)).reR u z t e :=
  genPL_sreR_of hreg hlr t (genPL_svparR hreg hlr · t) he

theorem genPL_sphiR (j : ℕ) : GenPL fun u z => (net.scaleLr (lr z)).phiR u z j := by
  simp only [phiR_scaleLr]
  rcases hl : net.lab j with _ | ⟨a, t⟩
  · exact genPL_const 1
  · have he := hreg.ins a
    rcases hI : net.ins a with ⟨k, e⟩ | ⟨k, e⟩ | e | ⟨e, e'⟩
    all_goals simp only [hI]
    · rw [hI] at he
      exact genPL_sreR hreg hlr t he
    · rw [hI] at he
      exact genPL_sreR hreg hlr t he
    · exact genPL_const 1
    · exact genPL_const 1

theorem genPL_spsiR (j : ℕ) : GenPL fun u z => (net.scaleLr (lr z)).psiR u z j := by
  simp only [psiR_scaleLr]
  rcases hl : net.lab j with _ | ⟨a, t⟩
  · exact genPL_const 0
  · have he := hreg.ins a
    rcases hI : net.ins a with ⟨k, e⟩ | ⟨k, e⟩ | e | ⟨e, e'⟩
    all_goals simp only [hI]
    · exact genPL_const 0
    · exact genPL_const 0
    · exact genPL_const 0
    · rw [hI] at he
      exact genPL_mul (genPL_sreR hreg hlr t he.1) (genPL_sreR hreg hlr t he.2)

theorem genPL_soRow (k : Mat) (tr : Bool) {e : RE Tag Vec} (he : e.Reg net.Bdd) (t : ℕ)
    (c : Fin (t * net.oP k + t * net.oP k + 1)) : GenPL fun u z => (net.scaleLr (lr z)).oRow k tr e t u z c := by
  have hfac : ∀ (left : Bool) (c : Fin (t * net.oP k)), GenPL fun u z => (net.scaleLr (lr z)).reR u z
      (finProdFinEquiv.symm c).1 (if left then (net.mgrad k).l (finProdFinEquiv.symm c).2
        else (net.mgrad k).r (finProdFinEquiv.symm c).2) := by
    intro left c
    cases left
    · exact genPL_sreR hreg hlr _ (hreg.mgrad k _).2
    · exact genPL_sreR hreg hlr _ (hreg.mgrad k _).1
  induction c using Fin.addCases with
  | left c =>
      induction c using Fin.addCases with
      | left c =>
          simp only [oRow_scaleLr_own]
          exact hfac _ c
      | right c =>
          simp only [oRow_scaleLr_other]
          exact hfac _ c
  | right c =>
      simp only [oRow_scaleLr_in]
      exact genPL_sreR hreg hlr t he

/-- The adS step of a vector parameter's gradient history is pseudo-Lipschitz. -/
lemma genPL_sadS (v : Vec) (t : ℕ) : GenPL fun u z => AdamMlp.adS (net.acfg (net.veps v))
    (fun r : Fin (t + 1) => (net.scaleLr (lr z)).vOuterR u z v r) := by
  obtain ⟨L, hL⟩ := adS_pl' hreg (hreg.veps v) (t + 1)
  refine GenPL.vec (Q := fun (r : Fin (t + 1)) u z => (net.scaleLr (lr z)).vOuterR u z v r) (fun r => ?_) hL
  simp only [vOuterR_scaleLr]
  exact GenPL.fsum univ fun p _ =>
    genPL_mul (genPL_sreR hreg hlr r (hreg.vgrad v p).1) (genPL_sreR hreg hlr r (hreg.vgrad v p).2)

theorem genPL_svdirQ {D : ℕ} (vs : Fin D → Vec) {rs : Fin D → RE Tag Vec} (hrs : ∀ d, (rs d).Reg net.Bdd) (t : ℕ) :
    GenPL fun u z => net.vdirQ vs rs t (lr z) u z :=
  GenPL.fsum univ fun d _ => genPL_mul (genPL_mul (genPL_const _) (genPL_sadS hreg hlr (vs d) t))
    (genPL_sreR hreg hlr (t + 1) (hrs d))

omit hlr in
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

end GenPL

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

/-- The rows of a coordinate are close once the matrix-use outputs, the moments and the vector parameters they read
    are. -/
lemma close_rowVal_gen (hreg : net.Reg) (hwf : net.WF) (hL : RowsLLN GenPL A' Z' U Zs) (t : ℕ) {r : ℕ}
    {fb : (ℕ → ℝ) → (ℕ → ℝ) → Tag → ℝ} {w : (ℕ → ℝ) → (ℕ → ℝ) → Vec → ℝ}
    (hfbP : ∀ b, GenPL fun u z => fb u z b) (hwP : ∀ v, GenPL fun u z => w u z v)
    (hwB : ∀ v, net.Bdd v → ∃ B, ∀ u z, |w u z v| ≤ B)
    (hfb : ∀ b, net.N.rk b < r → RowClose A Z A' Z' fun u z => fb u z b)
    (hmom : ∀ b, net.N.rk b < r → ∃ α α' : RV M, SCl α α' ∧ (∀ n Ws i, net.momR (Z n Ws i) t b = α n Ws) ∧
      ∀ n Ws i, net.momR (Z' n Ws i) t b = α' n Ws)
    (hw : ∀ v, RowClose A Z A' Z' fun u z => w u z v) :
    ∀ a, net.N.rk a < r → RowClose A Z A' Z' fun u z => net.rowVal (fb u z) (net.momR z t) (w u z) a := by
  intro a
  induction h : net.N.rk a using Nat.strong_induction_on generalizing a with
  | _ k ih =>
  intro ha'
  have ha : net.N.rk a < r := by omega
  rcases hI : net.ins a with ⟨k', e⟩ | ⟨k', e⟩ | e | ⟨e, e'⟩
  · simp only [rowVal_use (Or.inl hI)]
    exact hfb a ha
  · simp only [rowVal_use (Or.inr hI)]
    exact hfb a ha
  · simp only [rowVal_row_guard hI]
    have he := hreg.ins a
    have hR := hwf a
    rw [hI] at he hR
    refine close_eval (bdd := net.Bdd) (P := fun b => net.N.rk b < net.N.rk a) hL
      (ρ := fun u z b => if _h : net.N.rk b < net.N.rk a then net.rowVal (fb u z) (net.momR z t) (w u z) b else 0)
      (μ := fun z => net.momR z t) (fun b hb => ?_) (fun b => ?_) (genPL_momR t)
      (fun b hb => hmom b (hb.trans ha)) hw hwP hwB e he hR
    · simp only [hb, ↓reduceDIte]
      exact ih _ (h ▸ hb) b rfl (hb.trans ha)
    · by_cases hb : net.N.rk b < net.N.rk a
      · simp only [hb, ↓reduceDIte]
        exact genPL_rowVal_gen hreg t hfbP hwP b
      · simp only [hb, ↓reduceDIte]
        exact genPL_const 0
  · simp only [rowVal_mom hI]
    exact rowClose_const 0

variable (hreg : net.Reg) (hL : RowsLLN GenPL A' Z' U Zs) (hlr : GenPL fun _ z => lr z) (hS : LrScl lr Z Z')
include hL hS

/-- A matrix-use output is close once its G-var and its event are. -/
theorem close_sfbR (t : ℕ) (b : Tag) (hcol : RowClose A Z A' Z' fun u _ => u (net.slot b t))
    (hev : RowClose A Z A' Z' fun _ z => z (net.slot b t)) :
    RowClose A Z A' Z' fun u z => (net.scaleLr (lr z)).fbR u z t b := by
  obtain ⟨α, α', hα, hE, hI⟩ := hS
  have hm := hL.rowClose_mul_scl hev (genPL_ev _) hα (σ := lr) hE hI
  simp only [fbR_scaleLr]
  unfold fbR
  split
  · exact rowClose_sub hcol (rowClose_const_mul hm _)
  · exact rowClose_sub hcol (rowClose_const_mul hm _)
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
  simp only [vparR_scaleLr, accUpd, vOuterR_scaleLr]
  refine rowClose_sub hinit (hL.rowClose_mul_scl (rowClose_sum fun s : Fin t => ?_) ?_ hα
    (σ := fun z => lr z * net.vlr v) hE hI)
  · obtain ⟨L, -, hL'⟩ := adS_lip' hreg (hreg.veps v) (s + 1)
    obtain ⟨B, -, hB⟩ := AdamMlp.adS_bound (c := net.acfg (net.veps v)) hreg.β₂pos hreg.β₂lt (hreg.veps v) (s + 1)
    have hr : ∀ (r : Fin (s + 1)), r.val < t := fun r => by
      have := r.isLt
      have := s.isLt
      omega
    exact hL.rowClose_lip_sum_mul (q := fun (r : Fin (s + 1)) p u z => (net.scaleLr (lr z)).reR u z r ((net.vgrad v).l p))
      (r := fun (r : Fin (s + 1)) p u z => (net.scaleLr (lr z)).reR u z r ((net.vgrad v).r p))
      (fun r p => (hfac r (hr r) p).1) (fun r p => (hfac r (hr r) p).2) (fun r p => (hP r p).1)
      (fun r p => (hP r p).2) hB hL'
  · refine GenPL.fsum univ fun s _ => ?_
    obtain ⟨L, hL'⟩ := adS_pl' hreg (hreg.veps v) (s + 1)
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
    (close_rowVal_gen hreg hwf hL t (genPL_sfbR hlr t) (genPL_svparR hreg hlr · t)
      (fun _ hv => bdd_svparR hreg hΛ hv t) hfb hmom hw)
    (genPL_rowVal_gen hreg t (genPL_sfbR hlr t) (genPL_svparR hreg hlr · t)) (genPL_momR t) hmom hw
    (genPL_svparR hreg hlr · t) (fun _ hv => bdd_svparR hreg hΛ hv t) e he hr

omit hS in
/-- **The own-update direction of vector parameters is close** once the rows of its gradient histories (steps ≤ t) and
    its input rows (step t + 1) are. -/
theorem close_svdirQ {D : ℕ} (vs : Fin D → Vec) {rs : Fin D → RE Tag Vec} (hrs : ∀ d, (rs d).Reg net.Bdd) (t : ℕ)
    (hfac : ∀ r ≤ t, ∀ d p,
      RowClose A Z A' Z' (fun u z => (net.scaleLr (lr z)).reR u z r ((net.vgrad (vs d)).l p)) ∧
      RowClose A Z A' Z' (fun u z => (net.scaleLr (lr z)).reR u z r ((net.vgrad (vs d)).r p)))
    (hin : ∀ d, RowClose A Z A' Z' fun u z => (net.scaleLr (lr z)).reR u z (t + 1) (rs d)) :
    RowClose A Z A' Z' fun u z => net.vdirQ vs rs t (lr z) u z := by
  refine rowClose_sum fun d => ?_
  obtain ⟨L, -, hL'⟩ := adS_lip' hreg (hreg.veps (vs d)) (t + 1)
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
  have h := hL.rowClose_mul_bdd (hin d) (rowClose_const_mul hadS (-net.vlr (vs d))) (genPL_sreR hreg hlr (t + 1) (hrs d))
    (mul_nonneg (abs_nonneg (net.vlr (vs d))) hB0) fun u z => by
      rw [abs_mul, abs_neg]
      exact mul_le_mul_of_nonneg_left (hB _) (abs_nonneg _)
  simpa only [mul_comm, mul_assoc] using h

end Close

end Net

end TensorEngine.Programs.AdamNet
