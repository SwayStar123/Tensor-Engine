/- The row calculus of the AdamNet IR: every row expression of the program is a pseudo-Lipschitz row functional
   (`GenPL`, `Net.genPL_reR`) and is close on two programs (`RowClose`) once the rows, moments and vector parameters
   it reads are (`close_eval`, `Net.close_rowVal`). A moment-dependent scale σ is only pseudo-Lipschitz, so closeness
   of σ(moments) needs `SCl.vec_pl`.

   The row functionals of `net.scaleLr η` (every learning rate scaled by η) depend on η only through the matrix-use
   outputs and the vector parameters; with η = lr z a pseudo-Lipschitz functional of the events they are
   pseudo-Lipschitz (`genPL_sreR`, ...), and the unscaled net's are the case η = 1. The instances for closeness:
   `ContRows.lean`. -/
import TensorEngine.Proofs.AdamNet.Exec
import TensorEngine.Proofs.Programs.Adam.IdealPL
import TensorEngine.Proofs.Programs.Degenerate.FrozenClose

open Finset

noncomputable section

namespace TensorEngine.Programs.AdamNet

open GenX AttentionAdam InProb
open Limits (PseudoLipschitz)

variable {Tag Mat Vec : Type}

/-! ### Pseudo-Lipschitz row functionals -/

section PL

/-- A row expression of pseudo-Lipschitz rows, moments and vector parameters is pseudo-Lipschitz. -/
lemma genPL_eval {bdd : Vec → Prop} {ρ : (ℕ → ℝ) → (ℕ → ℝ) → Tag → ℝ} {μ : (ℕ → ℝ) → Tag → ℝ}
    {ω : (ℕ → ℝ) → (ℕ → ℝ) → Vec → ℝ} (hρ : ∀ b, GenPL fun u z => ρ u z b) (hμ : ∀ b, GenPL fun _ z => μ z b)
    (hω : ∀ v, GenPL fun u z => ω u z v) :
    ∀ e : RE Tag Vec, e.Reg bdd → GenPL fun u z => e.eval (ρ u z) (μ z) (ω u z) := by
  intro e
  induction e with
  | row a => exact fun _ => hρ a
  | vpar v => exact fun _ => hω v
  | cst c => exact fun _ => genPL_const c
  | sum es ih => exact fun he => GenPL.fsum univ fun i _ => ih i (he i)
  | scl σ ms e ih =>
      intro he
      obtain ⟨L, p, hσ⟩ := he.1
      exact genPL_mul (GenPL.vec (Q := fun j _ z => μ z (ms j)) (fun j => hμ (ms j)) hσ) (ih he.2)
  | lip g e ih => exact fun he => genPL_comp (ih he.2) he.1
  | bmul g e e' ih ih' => exact fun he => genPL_mul (genPL_comp (ih he.2.2.1) he.2.1) (ih' he.2.2.2)
  | vmul v e ih => exact fun he => genPL_mul (hω v) (ih he.2)

/-- Entry-form accumulation preserves pseudo-Lipschitz row histories. -/
lemma genPL_entrySum (d : ℝ) (keep : Bool) (U : (s : ℕ) → (Fin (s + 1) → ℝ) → ℝ) (hkeep : keep = true → d = 1)
    (hc : BddLip U) {t : ℕ} {g : ℕ → RowFn} (hg : ∀ r < t, GenPL (g r)) :
    GenPL fun u z => entrySum d keep U t fun r => g r u z := by
  simp only [entrySum, AdamMlp.carry_eq d keep hkeep]
  refine GenPL.fsum univ fun s _ => genPL_mul (genPL_const _) ?_
  obtain ⟨L, hL⟩ := AdamMlp.history_pl hc s
  exact GenPL.vec (Q := fun (r : Fin (s + 1)) => g r) (fun r => hg r (r.isLt.trans_le s.isLt)) hL

variable [Fintype Tag] {net : Net Tag Mat Vec}

lemma Net.Reg.adS_lip (hreg : net.Reg) {ε : ℝ} (hε : 0 < ε) (t : ℕ) :
    ∃ L, 0 ≤ L ∧ ∀ g g' : Fin t → ℝ, |AdamMlp.adS (net.acfg ε) g - AdamMlp.adS (net.acfg ε) g'| ≤ L * ‖g - g'‖ :=
  AdamMlp.adS_lip (c := net.acfg ε) hreg.β₂pos hreg.β₂lt hε t

lemma Net.Reg.adS_pl (hreg : net.Reg) {ε : ℝ} (hε : 0 < ε) (t : ℕ) :
    ∃ L, PseudoLipschitz (fun g : Fin t → ℝ => AdamMlp.adS (net.acfg ε) g) L 0 :=
  AdamMlp.adS_plip hreg.β₂pos hreg.β₂lt hε t

theorem Net.Reg.entry (hreg : net.Reg) : net.EntryReg :=
  ⟨fun k => AdamMlp.adS_bddLip (c := net.acfg (net.meps k)) hreg.β₂pos hreg.β₂lt (hreg.meps k),
    fun v => AdamMlp.adS_bddLip (c := net.acfg (net.veps v)) hreg.β₂pos hreg.β₂lt (hreg.veps v),
    hreg.ins, hreg.mgrad, hreg.vgrad⟩

instance : Coe net.Reg net.EntryReg := ⟨Net.Reg.entry⟩

namespace Net

variable (net) in
/-- Every learning rate scaled by η. -/
abbrev scaleLr (η : ℝ) : Net Tag Mat Vec :=
  { net with mlr := fun k => η * net.mlr k, vlr := fun v => η * net.vlr v }

lemma scaleLr_reg (hreg : net.Reg) (η : ℝ) : (net.scaleLr η).Reg :=
  ⟨hreg.β₁nonneg, hreg.β₁lt, hreg.β₂pos, hreg.β₂lt, hreg.meps, hreg.veps, hreg.ins, hreg.mgrad, hreg.vgrad⟩

lemma scaleLr_entry [plan : net.EntryPlan] (hreg : net.EntryReg) (η : ℝ) : (net.scaleLr η).EntryReg :=
  ⟨hreg.matrix, hreg.vector, hreg.ins, hreg.mgrad, hreg.vgrad⟩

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

lemma scaleLr_one : net.scaleLr 1 = net := by
  cases net
  simp [scaleLr]

variable [Fintype Vec] [plan : net.EntryPlan]

lemma genPL_momR (t : ℕ) (b : Tag) : GenPL fun _ z => net.momR z t b := by
  unfold momR
  split
  · exact genPL_ev _
  · exact genPL_const 0

lemma genPL_initR (v : Vec) : GenPL fun u _ => net.initR u v := by
  unfold initR
  split
  · exact genPL_const _
  · exact genPL_col _

/-- The rows of a coordinate are pseudo-Lipschitz once the matrix-use outputs and vector parameters are. -/
lemma genPL_rowVal {fb : (ℕ → ℝ) → (ℕ → ℝ) → Tag → ℝ} {w : (ℕ → ℝ) → (ℕ → ℝ) → Vec → ℝ} (hreg : net.EntryReg) (t : ℕ)
    (hfb : ∀ b, GenPL fun u z => fb u z b) (hw : ∀ v, GenPL fun u z => w u z v) :
    ∀ a, GenPL fun u z => net.rowVal (fb u z) (net.momR z t) (w u z) a := by
  intro a
  induction h : net.N.rk a using Nat.strong_induction_on generalizing a with
  | _ k ih =>
  rcases hI : net.ins a with ⟨k', e⟩ | ⟨k', e⟩ | e | ⟨e, e'⟩
  · simp only [rowVal_of_fwd hI]
    exact hfb a
  · simp only [rowVal_of_bwd hI]
    exact hfb a
  · simp only [rowVal_of_row hI]
    have he := hreg.ins a
    rw [hI] at he
    refine genPL_eval (bdd := net.Bdd) (fun b => ?_) (fun b => genPL_momR t b) hw e he
    by_cases hb : net.N.rk b < net.N.rk a
    · simp only [hb, ↓reduceDIte]
      exact ih _ (h ▸ hb) b rfl
    · simp only [hb, ↓reduceDIte]
      exact genPL_const 0
  · simp only [rowVal_of_mom hI]
    exact genPL_const 0

/-! ### The row functions of the scaled net -/

section Scaled

variable (η : ℝ) (u z : ℕ → ℝ)

/-- A matrix-use output of the scaled net: the base net's on the events scaled by η. -/
lemma fbR_scaleLr (t : ℕ) (b : Tag) : (net.scaleLr η).fbR u z t b = net.fbR u (fun s => η * z s) t b := by
  have hs : (net.scaleLr η).slot = net.slot := rfl
  unfold fbR
  rw [hs]
  rcases hi : net.ins b with ⟨k, e⟩ | ⟨k, e⟩ | e | ⟨e, e'⟩
  all_goals ring

lemma vparR_scaleLr (v : Vec) (t : ℕ) : (net.scaleLr η).vparR u z v t =
    net.vCarry v t (net.initR u v) - η * net.vlr v * net.vAcc v t ((net.scaleLr η).vOuterR u z v) :=
  vparR_eq (net.scaleLr η) u z v t

lemma reR_scaleLr (t : ℕ) (e : RE Tag Vec) : (net.scaleLr η).reR u z t e =
    e.eval (net.rowVal ((net.scaleLr η).fbR u z t) (net.momR z t) fun v => (net.scaleLr η).vparR u z v t)
      (net.momR z t) fun v => (net.scaleLr η).vparR u z v t := by
  unfold reR ev
  rw [rowVal_scaleLr]
  rfl

lemma vOuterR_scaleLr (v : Vec) (r : ℕ) : (net.scaleLr η).vOuterR u z v r =
    ∑ p, (net.scaleLr η).reR u z r ((net.vgrad v).l p) * (net.scaleLr η).reR u z r ((net.vgrad v).r p) := rfl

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

section GenPL

variable (hreg : net.EntryReg) {lr : (ℕ → ℝ) → ℝ} (hlr : GenPL fun _ z => lr z)
include hlr

lemma genPL_sfbR (t : ℕ) (b : Tag) : GenPL fun u z => (net.scaleLr (lr z)).fbR u z t b := by
  simp only [fbR_scaleLr]
  simp only [fbR, mCarry_eq]
  split
  · exact (genPL_mul (genPL_const _) (genPL_col _)).sub (genPL_mul (genPL_const _) (genPL_mul hlr (genPL_ev _)))
  · exact (genPL_mul (genPL_const _) (genPL_col _)).sub (genPL_mul (genPL_const _) (genPL_mul hlr (genPL_ev _)))
  · exact genPL_const 0

include hreg

lemma genPL_sreR_of (t : ℕ) (hw : ∀ v, GenPL fun u z => (net.scaleLr (lr z)).vparR u z v t) {e : RE Tag Vec}
    (he : e.Reg net.Bdd) : GenPL fun u z => (net.scaleLr (lr z)).reR u z t e := by
  simp only [reR_scaleLr]
  exact genPL_eval (bdd := net.Bdd) (genPL_rowVal hreg t (genPL_sfbR hlr t) hw) (genPL_momR t) hw e he

theorem genPL_svparR (v : Vec) (t : ℕ) : GenPL fun u z => (net.scaleLr (lr z)).vparR u z v t := by
  induction t using Nat.strong_induction_on generalizing v with
  | _ t ih =>
  simp only [vparR_scaleLr, vCarry_eq, vAcc]
  refine (genPL_mul (genPL_const _) (genPL_initR v)).sub (genPL_mul (genPL_mul hlr (genPL_const _))
    (genPL_entrySum _ _ _ (fun h => plan.vector_keep h v) (g := fun r u z => (net.scaleLr (lr z)).vOuterR u z v r) (hreg.vector v)
      fun r hr => ?_))
  show GenPL fun u z => (net.scaleLr (lr z)).vOuterR u z v r
  simp only [vOuterR_scaleLr]
  refine GenPL.fsum univ fun p _ => genPL_mul ?_ ?_
  · exact genPL_sreR_of hreg hlr r (fun v' => ih r hr v') (hreg.vgrad v p).1
  · exact genPL_sreR_of hreg hlr r (fun v' => ih r hr v') (hreg.vgrad v p).2

theorem genPL_sreR (t : ℕ) {e : RE Tag Vec} (he : e.Reg net.Bdd) :
    GenPL fun u z => (net.scaleLr (lr z)).reR u z t e :=
  genPL_sreR_of hreg hlr t (genPL_svparR hreg hlr · t) he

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
          simp only [oRow_own]
          exact hfac _ c
      | right c =>
          simp only [oRow_other]
          exact hfac _ c
  | right c =>
      simp only [oRow_in]
      exact genPL_sreR hreg hlr t he

end GenPL

lemma reR_scaleLr_one : (net.scaleLr 1).reR = net.reR := by
  exact congrArg₂ (fun (m : Mat → ℝ) (v : Vec → ℝ) => ({net with mlr := m, vlr := v}).reR)
    (funext fun k => one_mul (net.mlr k)) (funext fun v => one_mul (net.vlr v))

theorem genPL_reR (hreg : net.EntryReg) (t : ℕ) {e : RE Tag Vec} (he : e.Reg net.Bdd) :
    GenPL fun u z => net.reR u z t e := by
  simpa only [reR_scaleLr_one] using genPL_sreR hreg (lr := fun _ => 1) (genPL_const 1) t he

theorem genPL_phiR (hreg : net.EntryReg) (j : ℕ) : GenPL fun u z => net.phiR u z j := by
  unfold phiR
  rcases hl : net.lab j with _ | ⟨a, t⟩
  · exact genPL_const 1
  · have he := hreg.ins a
    rcases hI : net.ins a with ⟨k, e⟩ | ⟨k, e⟩ | e | ⟨e, e'⟩
    · rw [hI] at he
      simp only [hI]
      exact genPL_reR hreg t he
    · rw [hI] at he
      simp only [hI]
      exact genPL_reR hreg t he
    · simp only [hI]
      exact genPL_const 1
    · simp only [hI]
      exact genPL_const 1

theorem genPL_psiR (hreg : net.EntryReg) (j : ℕ) : GenPL fun u z => net.psiR u z j := by
  unfold psiR
  rcases hl : net.lab j with _ | ⟨a, t⟩
  · exact genPL_const 0
  · have he := hreg.ins a
    rcases hI : net.ins a with ⟨k, e⟩ | ⟨k, e⟩ | e | ⟨e, e'⟩
    · simp only [hI]
      exact genPL_const 0
    · simp only [hI]
      exact genPL_const 0
    · simp only [hI]
      exact genPL_const 0
    · rw [hI] at he
      simp only [hI]
      exact genPL_mul (genPL_reR hreg t he.1) (genPL_reR hreg t he.2)

theorem genPL_oRow (hreg : net.EntryReg) (k : Mat) (tr : Bool) {e : RE Tag Vec} (he : e.Reg net.Bdd) (t : ℕ)
    (c : Fin (t * net.oP k + t * net.oP k + 1)) : GenPL fun u z => net.oRow k tr e t u z c := by
  simpa only [oRow, reR_scaleLr_one] using genPL_soRow hreg (lr := fun _ => 1) (genPL_const 1) k tr he t c

end Net

end PL

/-! ### Closeness -/

section Close

variable {M K : ℕ} {A Z A' Z' : Rows M} {U Zs : (Fin K → ℝ) → ℕ → ℝ}

private lemma rowClose_mul_comm {q r : RowFn} (h : RowClose A Z A' Z' fun u z => q u z * r u z) :
    RowClose A Z A' Z' fun u z => r u z * q u z := by
  simpa only [mul_comm] using h

/-- **A row expression of close rows, moments and vector parameters is close** (the rows and moments it reads in P;
    the moments are close random scalars, the vector parameters of `vmul` bounded). -/
lemma close_eval (hL : RowsLLN GenPL A' Z' U Zs) {bdd : Vec → Prop} {P : Tag → Prop}
    {ρ : (ℕ → ℝ) → (ℕ → ℝ) → Tag → ℝ} {μ : (ℕ → ℝ) → Tag → ℝ} {ω : (ℕ → ℝ) → (ℕ → ℝ) → Vec → ℝ}
    (hρ : ∀ b, P b → RowClose A Z A' Z' fun u z => ρ u z b) (hρP : ∀ b, GenPL fun u z => ρ u z b)
    (hμP : ∀ b, GenPL fun _ z => μ z b)
    (hμ : ∀ b, P b → ∃ α α' : RV M, SCl α α' ∧ (∀ n Ws i, μ (Z n Ws i) b = α n Ws) ∧
      ∀ n Ws i, μ (Z' n Ws i) b = α' n Ws)
    (hω : ∀ v, RowClose A Z A' Z' fun u z => ω u z v) (hωP : ∀ v, GenPL fun u z => ω u z v)
    (hωB : ∀ v, bdd v → ∃ B, ∀ u z, |ω u z v| ≤ B) :
    ∀ e : RE Tag Vec, e.Reg bdd → e.Reads P → RowClose A Z A' Z' fun u z => e.eval (ρ u z) (μ z) (ω u z) := by
  intro e
  induction e with
  | row a => exact fun _ hr => hρ a hr
  | vpar v => exact fun _ _ => hω v
  | cst c => exact fun _ _ => rowClose_const c
  | sum es ih => exact fun he hr => rowClose_sum fun i => ih i (he i) (hr i)
  | scl σ ms e ih =>
      intro he hr
      obtain ⟨L, p, hσ⟩ := he.1
      choose α α' hα hE hI using fun j => hμ (ms j) (hr.1 j)
      exact hL.rowClose_mul_scl (ih he.2 hr.2) (genPL_eval hρP hμP hωP e he.2) (SCl.vec_pl hα hσ)
        (σ := fun z => σ fun j => μ z (ms j)) (fun n Ws i => by simp only [hE]) fun n Ws i => by simp only [hI]
  | lip g e ih => exact fun he hr => rowClose_comp (ih he.2 hr) he.1
  | bmul g e e' ih ih' =>
      intro he hr
      obtain ⟨B, hB⟩ := he.1
      exact rowClose_mul_comm (hL.rowClose_mul_bdd (ih' he.2.2.2 hr.2) (rowClose_comp (ih he.2.2.1 hr.1) he.2.1)
        (genPL_eval hρP hμP hωP e' he.2.2.2) ((abs_nonneg _).trans (hB 0)) fun u z => hB _)
  | vmul v e ih =>
      intro he hr
      obtain ⟨B, hB⟩ := hωB v he.1
      exact rowClose_mul_comm (hL.rowClose_mul_bdd (ih he.2 hr) (hω v) (genPL_eval hρP hμP hωP e he.2)
        ((abs_nonneg _).trans (hB (fun _ => 0) (fun _ => 0))) fun u z => hB u z)

variable [Fintype Tag] [Fintype Vec] {net : Net Tag Mat Vec} [plan : net.EntryPlan]

namespace Net

/-- The rows of a coordinate are close once the matrix-use outputs, the moments and the vector parameters they read
    are. -/
lemma close_rowVal (hreg : net.EntryReg) (hwf : net.WF) (hL : RowsLLN GenPL A' Z' U Zs) (t : ℕ) {r : ℕ}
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
  · simp only [rowVal_of_fwd hI]
    exact hfb a ha
  · simp only [rowVal_of_bwd hI]
    exact hfb a ha
  · simp only [rowVal_of_row hI]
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
        exact genPL_rowVal hreg t hfbP hwP b
      · simp only [hb, ↓reduceDIte]
        exact genPL_const 0
  · simp only [rowVal_of_mom hI]
    exact rowClose_const 0

end Net

end Close

end TensorEngine.Programs.AdamNet
