/- The row calculus of the AdamNet IR: every row expression of the program is a pseudo-Lipschitz row functional
   (`GenPL`, `Net.genPL_reR`) and is close on two programs (`RowClose`) once the rows, moments and vector parameters
   it reads are (`Net.close_reR`, `Net.close_vparR`).

   The new case against `AttentionAdam.CloseRows` is a vector parameter's update: the Adam map (bounded, Lipschitz)
   of a sum of products of two unbounded close rows (the gain gradient), `RowsLLN.rowClose_lip_sum_mul` (from
   `InProb.close_lip_bdd_mul`). A moment-dependent scale σ is only pseudo-Lipschitz, so closeness of σ(moments)
   needs `SCl.vec_pl`. -/
import TensorEngine.Proofs.AdamNet.Exec
import TensorEngine.Proofs.Programs.Adam.AdamMap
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

/-- The accumulated Adam update of pseudo-Lipschitz gradient histories is pseudo-Lipschitz. -/
lemma genPL_accUpd {c : AdamMlp.Cfg} (hc : ∀ t, ∃ L, PseudoLipschitz (fun g : Fin t → ℝ => AdamMlp.adS c g) L 0)
    {t : ℕ} {g : ℕ → RowFn} (hg : ∀ r < t, GenPL (g r)) : GenPL fun u z => accUpd c t fun r => g r u z := by
  unfold accUpd
  refine GenPL.fsum univ fun s _ => ?_
  obtain ⟨L, hL⟩ := hc (s + 1)
  exact GenPL.vec (Q := fun (r : Fin (s + 1)) => g r) (fun r => hg r (r.isLt.trans_le s.isLt)) hL

variable [Fintype Tag] {net : Net Tag Mat Vec}

lemma Net.Reg.adS_lip (hreg : net.Reg) {ε : ℝ} (hε : 0 < ε) (t : ℕ) :
    ∃ L, 0 ≤ L ∧ ∀ g g' : Fin t → ℝ, |AdamMlp.adS (net.acfg ε) g - AdamMlp.adS (net.acfg ε) g'| ≤ L * ‖g - g'‖ :=
  AdamMlp.adS_lip (c := net.acfg ε) hreg.β₂pos hreg.β₂lt hε t

lemma Net.Reg.adS_pl (hreg : net.Reg) {ε : ℝ} (hε : 0 < ε) (t : ℕ) :
    ∃ L, PseudoLipschitz (fun g : Fin t → ℝ => AdamMlp.adS (net.acfg ε) g) L 0 := by
  obtain ⟨L, -, hL⟩ := hreg.adS_lip hε t
  exact ⟨L, fun g g' => by simpa using hL g g'⟩

namespace Net

variable [Fintype Vec]

lemma genPL_fbR (t : ℕ) (b : Tag) : GenPL fun u z => net.fbR u z t b := by
  unfold fbR
  split
  · exact (genPL_col _).sub (genPL_mul (genPL_const _) (genPL_ev _))
  · exact (genPL_col _).sub (genPL_mul (genPL_const _) (genPL_ev _))
  · exact genPL_const 0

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
lemma genPL_rowVal {fb : (ℕ → ℝ) → (ℕ → ℝ) → Tag → ℝ} {w : (ℕ → ℝ) → (ℕ → ℝ) → Vec → ℝ} (hreg : net.Reg) (t : ℕ)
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

section Step

variable (hreg : net.Reg) (t : ℕ) (hw : ∀ v, GenPL fun u z => net.vparR u z v t)
include hreg hw

/-- Step t's row expressions are pseudo-Lipschitz once its vector parameters are. -/
lemma genPL_reR_of {e : RE Tag Vec} (he : e.Reg net.Bdd) : GenPL fun u z => net.reR u z t e :=
  genPL_eval (bdd := net.Bdd) (genPL_rowVal hreg t (genPL_fbR t) hw) (genPL_momR t) hw e he

end Step

theorem genPL_vparR (hreg : net.Reg) (v : Vec) (t : ℕ) : GenPL fun u z => net.vparR u z v t := by
  induction t using Nat.strong_induction_on generalizing v with
  | _ t ih =>
  simp only [vparR_eq]
  refine (genPL_initR v).sub (genPL_mul (genPL_const _) (genPL_accUpd (hreg.adS_pl (hreg.veps v)) fun r hr => ?_))
  refine GenPL.fsum univ fun p _ => genPL_mul ?_ ?_
  · exact genPL_reR_of hreg r (fun v' => ih r hr v') ((hreg.vgrad v p).1)
  · exact genPL_reR_of hreg r (fun v' => ih r hr v') ((hreg.vgrad v p).2)

theorem genPL_reR (hreg : net.Reg) (t : ℕ) {e : RE Tag Vec} (he : e.Reg net.Bdd) :
    GenPL fun u z => net.reR u z t e :=
  genPL_reR_of hreg t (genPL_vparR hreg · t) he

theorem genPL_phiR (hreg : net.Reg) (j : ℕ) : GenPL fun u z => net.phiR u z j := by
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

theorem genPL_psiR (hreg : net.Reg) (j : ℕ) : GenPL fun u z => net.psiR u z j := by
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

theorem genPL_oRow (hreg : net.Reg) (k : Mat) (tr : Bool) {e : RE Tag Vec} (he : e.Reg net.Bdd) (t : ℕ)
    (c : Fin (t * net.oP k + t * net.oP k + 1)) : GenPL fun u z => net.oRow k tr e t u z c := by
  have hfac : ∀ (left : Bool) (c : Fin (t * net.oP k)), GenPL fun u z => net.reR u z (finProdFinEquiv.symm c).1
      (if left then (net.mgrad k).l (finProdFinEquiv.symm c).2 else (net.mgrad k).r (finProdFinEquiv.symm c).2) := by
    intro left c
    cases left
    · exact genPL_reR hreg _ (hreg.mgrad k _).2
    · exact genPL_reR hreg _ (hreg.mgrad k _).1
  induction c using Fin.addCases with
  | left c =>
      induction c using Fin.addCases with
      | left c =>
          simp only [oRow, Fin.append_left]
          exact hfac _ c
      | right c =>
          simp only [oRow, Fin.append_left, Fin.append_right]
          exact hfac _ c
  | right c =>
      simp only [oRow, Fin.append_right]
      exact genPL_reR hreg t he

/-- A constant-init vector parameter stays bounded: its init and Adam's bounded updates. -/
theorem bdd_vparR (hreg : net.Reg) {v : Vec} (hv : net.Bdd v) (t : ℕ) : ∃ B, ∀ u z, |net.vparR u z v t| ≤ B := by
  obtain ⟨c, hc⟩ := Option.isSome_iff_exists.1 hv
  choose B hB0 hB using fun s : ℕ =>
    AdamMlp.adS_bound (c := net.acfg (net.veps v)) hreg.β₂pos hreg.β₂lt (hreg.veps v) (s + 1)
  refine ⟨|c| + |net.vlr v| * ∑ s : Fin t, B s, fun u z => ?_⟩
  have hinit : net.initR u v = c := by simp only [initR, hc]
  have hacc : |accUpd (net.acfg (net.veps v)) t (net.vOuterR u z v)| ≤ ∑ s : Fin t, B s :=
    (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun s _ => hB s _)
  rw [vparR_eq, hinit]
  calc |c - net.vlr v * accUpd (net.acfg (net.veps v)) t (net.vOuterR u z v)|
      ≤ |c| + |net.vlr v * accUpd (net.acfg (net.veps v)) t (net.vOuterR u z v)| := abs_sub _ _
    _ ≤ _ := by
      rw [abs_mul]
      have := mul_le_mul_of_nonneg_left hacc (abs_nonneg (net.vlr v))
      linarith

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

variable [Fintype Tag] [Fintype Vec] {net : Net Tag Mat Vec}

namespace Net

/-- **A vector parameter is close** once its init and the factors of its gradient history are (the Adam map of the
    sums of products, `RowsLLN.rowClose_lip_sum_mul`). -/
theorem close_vparR (hreg : net.Reg) (hL : RowsLLN GenPL A' Z' U Zs) (v : Vec) (t : ℕ)
    (hinit : RowClose A Z A' Z' fun u _ => net.initR u v)
    (hfac : ∀ r < t, ∀ p, RowClose A Z A' Z' (fun u z => net.reR u z r ((net.vgrad v).l p)) ∧
      RowClose A Z A' Z' (fun u z => net.reR u z r ((net.vgrad v).r p))) :
    RowClose A Z A' Z' fun u z => net.vparR u z v t := by
  simp only [vparR_eq, accUpd]
  refine rowClose_sub hinit (rowClose_const_mul (rowClose_sum fun s : Fin t => ?_) _)
  obtain ⟨L, -, hL'⟩ := hreg.adS_lip (hreg.veps v) (s + 1)
  obtain ⟨B, -, hB⟩ := AdamMlp.adS_bound (c := net.acfg (net.veps v)) hreg.β₂pos hreg.β₂lt (hreg.veps v) (s + 1)
  have hr : ∀ (r : Fin (s + 1)), r.val < t := fun r => by
    have := r.isLt
    have := s.isLt
    omega
  exact hL.rowClose_lip_sum_mul (q := fun (r : Fin (s + 1)) p u z => net.reR u z r ((net.vgrad v).l p))
    (r := fun (r : Fin (s + 1)) p u z => net.reR u z r ((net.vgrad v).r p)) (fun r p => (hfac r (hr r) p).1)
    (fun r p => (hfac r (hr r) p).2) (fun r p => genPL_reR hreg r (hreg.vgrad v p).1)
    (fun r p => genPL_reR hreg r (hreg.vgrad v p).2) hB hL'

/-- The rows of a coordinate are close once the matrix-use outputs, the moments and the vector parameters they read
    are. -/
lemma close_rowVal (hreg : net.Reg) (hwf : net.WF) (hL : RowsLLN GenPL A' Z' U Zs) (t : ℕ) {r : ℕ}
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

/-- **Row expressions are close by induction on the expression**: given the matrix-use outputs and moments of rank
    below r and the vector parameters at step t. -/
theorem close_reR (hreg : net.Reg) (hwf : net.WF) (hL : RowsLLN GenPL A' Z' U Zs) (t : ℕ) {r : ℕ}
    (hfb : ∀ b, net.N.rk b < r → RowClose A Z A' Z' fun u z => net.fbR u z t b)
    (hmom : ∀ b, net.N.rk b < r → ∃ α α' : RV M, SCl α α' ∧ (∀ n Ws i, net.momR (Z n Ws i) t b = α n Ws) ∧
      ∀ n Ws i, net.momR (Z' n Ws i) t b = α' n Ws)
    (hw : ∀ v, RowClose A Z A' Z' fun u z => net.vparR u z v t) {e : RE Tag Vec} (he : e.Reg net.Bdd)
    (hr : e.Reads fun b => net.N.rk b < r) : RowClose A Z A' Z' fun u z => net.reR u z t e :=
  close_eval (bdd := net.Bdd) (P := fun b => net.N.rk b < r) hL
    (ρ := fun u z => net.rowVal (net.fbR u z t) (net.momR z t) (fun v => net.vparR u z v t))
    (μ := fun z => net.momR z t)
    (close_rowVal hreg hwf hL t (genPL_fbR t) (genPL_vparR hreg · t) (fun _ hv => bdd_vparR hreg hv t) hfb hmom hw)
    (genPL_rowVal hreg t (genPL_fbR t) (genPL_vparR hreg · t)) (genPL_momR t) hmom hw (genPL_vparR hreg · t)
    (fun _ hv => bdd_vparR hreg hv t) e he hr

end Net

end Close

end TensorEngine.Programs.AdamNet
