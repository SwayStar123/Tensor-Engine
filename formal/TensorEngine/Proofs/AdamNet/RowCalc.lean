/- The row calculus of the AdamNet IR: every row expression of the program is a pseudo-Lipschitz row functional
   (`GenPL`, `Net.genPL_reR`) and is close on two programs (`RowClose`) once the rows, moments and vector parameters
   it reads are (`Net.close_reR`, `Net.close_vparR`).

   The new case against `AttentionAdam.CloseRows` is a vector parameter's update: the Adam map (bounded, Lipschitz)
   of a sum of products of two unbounded close rows (the gain gradient), `RowsLLN.rowClose_lip_sum_mul` (from
   `InProb.close_lip_bdd_mul`). A moment-dependent scale σ is only pseudo-Lipschitz, so closeness of σ(moments)
   needs `SCl.vec_pl`. -/
import TensorEngine.Proofs.AdamNet.Exec
import TensorEngine.Proofs.Programs.Adam.AdamMap
import TensorEngine.Proofs.Programs.Adam.IdealPL
import TensorEngine.Proofs.Programs.Degenerate.FrozenClose
import TensorEngine.Proofs.Programs.InProb.Trunc

open Finset

noncomputable section

namespace TensorEngine.Programs.InProb

open Stab
open Limits (PseudoLipschitz)

variable {M : ℕ}

/-- A pseudo-Lipschitz map of a vector of close scalars. -/
lemma SCl.vec_pl {k : ℕ} {α α' : Fin k → RV M} (h : ∀ r, SCl (α r) (α' r)) {g : (Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ}
    (hg : PseudoLipschitz g L p) :
    SCl (fun n Ws => g fun r => α r n Ws) (fun n Ws => g fun r => α' r n Ws) := by
  have hnorm : ∀ x : Fin k → ℝ, ‖x‖ ≤ ∑ r, |x r| := fun x =>
    (pi_norm_le_iff_of_nonneg (sum_nonneg fun r _ => abs_nonneg _)).2 fun r => by
      rw [Real.norm_eq_abs]
      exact single_le_sum (f := fun r => |x r|) (fun _ _ => abs_nonneg _) (mem_univ r)
  have hs : BddInProb (M := M) fun n Ws => ∑ r, |α r n Ws| := Tight.sum univ fun r _ => (h r).bdd
  have hs' : BddInProb (M := M) fun n Ws => ∑ r, |α' r n Ws| := Tight.sum univ fun r _ => (h r).2
  have hd : ToZero (M := M) fun n Ws => ∑ r, |α r n Ws - α' r n Ws| :=
    toZero_sum _ fun r _ => toZero_of_le (fun n Ws => le_of_eq (abs_abs _)) (h r).1
  have hpow : ∀ s : RV M, BddInProb s → (∀ n Ws, 0 ≤ s n Ws) → BddInProb fun n Ws => (1 + s n Ws) ^ p :=
    fun s hs hs0 => Tight.pow (Tight.add (tight_const 1) hs) (fun n Ws => by linarith [hs0 n Ws]) p
  refine ⟨?_, ?_⟩
  · refine toZero_of_le_mul (X := fun n Ws => ∑ r, |α r n Ws - α' r n Ws|)
      (Z := fun n Ws => |L| * (1 + (∑ r, |α r n Ws| + ∑ r, |α' r n Ws|)) ^ p) hd
      (Tight.const_mul (hpow _ (Tight.add hs hs') fun n Ws => add_nonneg (sum_nonneg fun r _ => abs_nonneg _)
        (sum_nonneg fun r _ => abs_nonneg _)) (abs_nonneg L)) fun n Ws => ?_
    have h0 : 0 ≤ ∑ r, |α r n Ws - α' r n Ws| := sum_nonneg fun r _ => abs_nonneg _
    have hA := hnorm fun r => α r n Ws
    have hA' := hnorm fun r => α' r n Ws
    have hD : ‖(fun r => α r n Ws) - fun r => α' r n Ws‖ ≤ ∑ r, |α r n Ws - α' r n Ws| := hnorm _
    have h1 := hg (fun r => α r n Ws) fun r => α' r n Ws
    have h2 : (1 + ‖fun r => α r n Ws‖ + ‖fun r => α' r n Ws‖) ^ p ≤
        (1 + (∑ r, |α r n Ws| + ∑ r, |α' r n Ws|)) ^ p :=
      pow_le_pow_left₀ (by positivity) (by linarith) p
    rw [abs_of_nonneg h0]
    refine h1.trans ?_
    calc L * (1 + ‖fun r => α r n Ws‖ + ‖fun r => α' r n Ws‖) ^ p * ‖(fun r => α r n Ws) - fun r => α' r n Ws‖
        ≤ |L| * (1 + (∑ r, |α r n Ws| + ∑ r, |α' r n Ws|)) ^ p * ∑ r, |α r n Ws - α' r n Ws| :=
          mul_le_mul (mul_le_mul (le_abs_self L) h2 (by positivity) (abs_nonneg L)) hD (norm_nonneg _)
            (by positivity)
      _ = _ := by ring
  · refine Tight.mono (.of_forall fun n Ws => ?_) (Tight.add (tight_const |g 0|)
      (Tight.const_mul (Tight.mul (hpow _ hs' fun n Ws => sum_nonneg fun r _ => abs_nonneg _) hs'
        fun n Ws => sum_nonneg fun r _ => abs_nonneg _) (abs_nonneg L)))
    have hA' := hnorm fun r => α' r n Ws
    have h1 := hg (fun r => α' r n Ws) 0
    have h2 : (1 + ‖fun r => α' r n Ws‖ + ‖(0 : Fin k → ℝ)‖) ^ p ≤ (1 + ∑ r, |α' r n Ws|) ^ p :=
      pow_le_pow_left₀ (by positivity) (by
        rw [norm_zero]
        linarith) p
    have h3 := abs_sub_abs_le_abs_sub (g fun r => α' r n Ws) (g 0)
    have h4 : |L| * (1 + ∑ r, |α' r n Ws|) ^ p * ∑ r, |α' r n Ws| ≥
        L * (1 + ‖fun r => α' r n Ws‖ + ‖(0 : Fin k → ℝ)‖) ^ p * ‖(fun r => α' r n Ws) - 0‖ :=
      mul_le_mul (mul_le_mul (le_abs_self L) h2 (by positivity) (abs_nonneg L)) (by simpa using hA')
        (norm_nonneg _) (by positivity)
    show |g fun r => α' r n Ws| ≤ |g 0| + |L| * ((1 + ∑ r, |α' r n Ws|) ^ p * ∑ r, |α' r n Ws|)
    rw [← mul_assoc]
    linarith

end TensorEngine.Programs.InProb

namespace TensorEngine.Programs.GenX

open InProb
open Limits (PseudoLipschitz)

namespace GenPL

lemma sub {q q' : RowFn} (hq : GenPL q) (hq' : GenPL q') : GenPL fun u z => q u z - q' u z :=
  fun _ _ _ hU hZ => (hq _ _ _ hU hZ).sub (hq' _ _ _ hU hZ)

lemma fsum {ι : Type*} (s : Finset ι) {Q : ι → RowFn} (h : ∀ i ∈ s, GenPL (Q i)) :
    GenPL fun u z => ∑ i ∈ s, Q i u z :=
  fun _ _ _ hU hZ => AdamMlp.Plx.sum s fun i hi => h i hi _ _ _ hU hZ

/-- A pseudo-Lipschitz map of row functionals. -/
lemma vec {t : ℕ} {Q : Fin t → RowFn} (h : ∀ r, GenPL (Q r)) {ψ : (Fin t → ℝ) → ℝ} {L : ℝ} {p : ℕ}
    (hψ : PseudoLipschitz ψ L p) : GenPL fun u z => ψ fun r => Q r u z :=
  fun _ _ _ hU hZ => AdamMlp.Plx.comp_vec hψ fun r => h r _ _ _ hU hZ

end GenPL

namespace RowsLLN

variable {M K : ℕ} {A Z A' Z' : Rows M} {U Zs : (Fin K → ℝ) → ℕ → ℝ}

/-- **A bounded Lipschitz map of sums of products of close row functionals is close**, no boundedness of the factors
    (the Adam map of a gradient Σ_p l_p r_p; the products of two unbounded close rows are not close in mean square,
    `InProb.close_lip_bdd_mul`). -/
theorem rowClose_lip_sum_mul (h : RowsLLN GenPL A' Z' U Zs) {t P : ℕ} {q r : Fin t → Fin P → RowFn}
    (hq : ∀ s p, RowClose A Z A' Z' (q s p)) (hr : ∀ s p, RowClose A Z A' Z' (r s p))
    (hqP : ∀ s p, GenPL (q s p)) (hrP : ∀ s p, GenPL (r s p)) {g : (Fin t → ℝ) → ℝ} {B L : ℝ}
    (hB : ∀ x, |g x| ≤ B) (hL : ∀ x y, |g x - g y| ≤ L * ‖x - y‖) :
    RowClose A Z A' Z' fun u z => g fun s => ∑ p, q s p u z * r s p u z := by
  let e : Fin t × Fin P ≃ Fin (t * P) := finProdFinEquiv
  let g' : (Fin (t * P) → ℝ) → ℝ := fun x => g fun s => ∑ p, x (e (s, p))
  have hL' : ∀ x y, |g' x - g' y| ≤ (|L| * P) * ‖x - y‖ := fun x y => by
    refine (hL _ _).trans ?_
    have hn : ‖(fun s => ∑ p, x (e (s, p))) - fun s => ∑ p, y (e (s, p))‖ ≤ P * ‖x - y‖ := by
      refine (pi_norm_le_iff_of_nonneg (by positivity)).2 fun s => ?_
      rw [Pi.sub_apply, ← sum_sub_distrib, Real.norm_eq_abs]
      refine (abs_sum_le_sum_abs _ _).trans ?_
      calc ∑ p, |x (e (s, p)) - y (e (s, p))| ≤ ∑ _p : Fin P, ‖x - y‖ :=
            sum_le_sum fun p _ => by simpa using norm_le_pi_norm (x - y) (e (s, p))
        _ = P * ‖x - y‖ := by simp
    calc L * ‖(fun s => ∑ p, x (e (s, p))) - fun s => ∑ p, y (e (s, p))‖
        ≤ |L| * (P * ‖x - y‖) := mul_le_mul (le_abs_self L) hn (norm_nonneg _) (abs_nonneg L)
      _ = _ := by ring
  have hc := close_lip_bdd_mul (g := g')
    (X := fun c => rowVal A Z (q (e.symm c).1 (e.symm c).2)) (X' := fun c => rowVal A' Z' (q (e.symm c).1 (e.symm c).2))
    (Y := fun c => rowVal A Z (r (e.symm c).1 (e.symm c).2)) (Y' := fun c => rowVal A' Z' (r (e.symm c).1 (e.symm c).2))
    (fun c => hq _ _) (fun c => hr _ _) (fun c => h.msBdd (hqP _ _)) (fun c => h.msBdd (hrP _ _)) (fun x => hB _) hL'
  refine close_of_eq ?_ ?_ hc
  · funext n Ws i
    simp only [rowVal, g', e, Equiv.symm_apply_apply]
  · funext n Ws i
    simp only [rowVal, g', e, Equiv.symm_apply_apply]

end RowsLLN

end TensorEngine.Programs.GenX

namespace TensorEngine.Programs.AdamNet

open GenX AttentionAdam InProb
open Limits (PseudoLipschitz)

variable {Tag Mat Vec : Type}

/-! ### Pseudo-Lipschitz row functionals -/

section PL

/-- A row expression of pseudo-Lipschitz rows, moments and vector parameters is pseudo-Lipschitz. -/
lemma genPL_eval {bdd : Vec → Prop} {ρ : (ℕ → ℝ) → (ℕ → ℝ) → Tag → ℝ} {μ : (ℕ → ℝ) → Tag → ℝ}
    {ω : (ℕ → ℝ) → (ℕ → ℝ) → Vec → ℝ} (hρ : ∀ b, GenPL fun u z => ρ u z b) (hμ : ∀ b, GenPL fun _ z => μ z b)
    (hω : ∀ v, GenPL fun u z => ω u z v) : ∀ e : RE Tag Vec, e.Reg bdd → GenPL fun u z => e.eval (ρ u z) (μ z) (ω u z) := by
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

lemma adS_lip' (hreg : net.Reg) {ε : ℝ} (hε : 0 < ε) (t : ℕ) :
    ∃ L, 0 ≤ L ∧ ∀ g g' : Fin t → ℝ, |AdamMlp.adS (net.acfg ε) g - AdamMlp.adS (net.acfg ε) g'| ≤ L * ‖g - g'‖ :=
  AdamMlp.adS_lip (c := net.acfg ε) hreg.β₂pos hreg.β₂lt hε t

lemma adS_pl' (hreg : net.Reg) {ε : ℝ} (hε : 0 < ε) (t : ℕ) :
    ∃ L, PseudoLipschitz (fun g : Fin t → ℝ => AdamMlp.adS (net.acfg ε) g) L 0 := by
  obtain ⟨L, -, hL⟩ := adS_lip' hreg hε t
  exact ⟨L, fun g g' => by simpa using hL g g'⟩

namespace Net

/-- A row instruction is its expression on the rows of smaller rank. -/
private lemma rowVal_of_row {a : Tag} {e : RE Tag Vec} (h : net.ins a = .row e) (fb m : Tag → ℝ) (w : Vec → ℝ) :
    net.rowVal fb m w a = e.eval (fun b => if _h : net.N.rk b < net.N.rk a then net.rowVal fb m w b else 0) m w := by
  rw [rowVal]
  simp only [h]

private lemma rowVal_of_mom {a : Tag} {e e' : RE Tag Vec} (h : net.ins a = .mom e e') (fb m : Tag → ℝ)
    (w : Vec → ℝ) : net.rowVal fb m w a = 0 := by
  rw [rowVal]
  simp only [h]

private lemma rowVal_of_fwd {a : Tag} {k : Mat} {e : RE Tag Vec} (h : net.ins a = .fwd k e) (fb m : Tag → ℝ)
    (w : Vec → ℝ) : net.rowVal fb m w a = fb a := by
  rw [rowVal]
  simp only [h]

private lemma rowVal_of_bwd {a : Tag} {k : Mat} {e : RE Tag Vec} (h : net.ins a = .bwd k e) (fb m : Tag → ℝ)
    (w : Vec → ℝ) : net.rowVal fb m w a = fb a := by
  rw [rowVal]
  simp only [h]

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

section Step

variable (hreg : net.Reg) (t : ℕ) (hw : ∀ v, GenPL fun u z => net.vparR u z v t)
include hreg hw

private lemma genPL_rowVal :
    ∀ a, GenPL fun u z => net.rowVal (net.fbR u z t) (net.momR z t) (fun v => net.vparR u z v t) a := by
  intro a
  induction h : net.N.rk a using Nat.strong_induction_on generalizing a with
  | _ k ih =>
  rcases hI : net.ins a with ⟨k', e⟩ | ⟨k', e⟩ | e | ⟨e, e'⟩
  · simp only [rowVal_of_fwd hI]
    exact genPL_fbR t a
  · simp only [rowVal_of_bwd hI]
    exact genPL_fbR t a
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

/-- Step t's row expressions are pseudo-Lipschitz once its vector parameters are. -/
lemma genPL_reR_of {e : RE Tag Vec} (he : e.Reg net.Bdd) : GenPL fun u z => net.reR u z t e :=
  genPL_eval (bdd := net.Bdd) (genPL_rowVal hreg t hw) (genPL_momR t) hw e he

end Step

theorem genPL_vparR (hreg : net.Reg) (v : Vec) (t : ℕ) : GenPL fun u z => net.vparR u z v t := by
  induction t using Nat.strong_induction_on generalizing v with
  | _ t ih =>
  simp only [vparR_eq]
  refine (genPL_initR v).sub (genPL_mul (genPL_const _) (genPL_accUpd (adS_pl' hreg (hreg.veps v)) fun r hr => ?_))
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
  obtain ⟨L, -, hL'⟩ := adS_lip' hreg (hreg.veps v) (s + 1)
  obtain ⟨B, -, hB⟩ := AdamMlp.adS_bound (c := net.acfg (net.veps v)) hreg.β₂pos hreg.β₂lt (hreg.veps v) (s + 1)
  have hr : ∀ (r : Fin (s + 1)), r.val < t := fun r => by
    have := r.isLt
    have := s.isLt
    omega
  exact hL.rowClose_lip_sum_mul (q := fun (r : Fin (s + 1)) p u z => net.reR u z r ((net.vgrad v).l p))
    (r := fun (r : Fin (s + 1)) p u z => net.reR u z r ((net.vgrad v).r p)) (fun r p => (hfac r (hr r) p).1)
    (fun r p => (hfac r (hr r) p).2) (fun r p => genPL_reR hreg r (hreg.vgrad v p).1)
    (fun r p => genPL_reR hreg r (hreg.vgrad v p).2) hB hL'

/-- The rows of rank below r are close, given the matrix-use outputs and moments below r and the vector parameters. -/
private lemma close_rowVal (hreg : net.Reg) (hwf : net.WF) (hL : RowsLLN GenPL A' Z' U Zs) (t : ℕ) {r : ℕ}
    (hfb : ∀ b, net.N.rk b < r → RowClose A Z A' Z' fun u z => net.fbR u z t b)
    (hmom : ∀ b, net.N.rk b < r → ∃ α α' : RV M, SCl α α' ∧ (∀ n Ws i, net.momR (Z n Ws i) t b = α n Ws) ∧
      ∀ n Ws i, net.momR (Z' n Ws i) t b = α' n Ws)
    (hw : ∀ v, RowClose A Z A' Z' fun u z => net.vparR u z v t) :
    ∀ a, net.N.rk a < r → RowClose A Z A' Z' fun u z =>
      net.rowVal (net.fbR u z t) (net.momR z t) (fun v => net.vparR u z v t) a := by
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
      (ρ := fun u z b => if _h : net.N.rk b < net.N.rk a then
        net.rowVal (net.fbR u z t) (net.momR z t) (fun v => net.vparR u z v t) b else 0)
      (μ := fun z => net.momR z t) (fun b hb => ?_) (fun b => ?_) (genPL_momR t)
      (fun b hb => hmom b (hb.trans ha)) hw (genPL_vparR hreg · t) (fun _ hv => bdd_vparR hreg hv t) e he hR
    · simp only [hb, ↓reduceDIte]
      exact ih _ (h ▸ hb) b rfl (hb.trans ha)
    · by_cases hb : net.N.rk b < net.N.rk a
      · simp only [hb, ↓reduceDIte]
        exact genPL_rowVal hreg t (genPL_vparR hreg · t) b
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
    (μ := fun z => net.momR z t) (close_rowVal hreg hwf hL t hfb hmom hw)
    (genPL_rowVal hreg t (genPL_vparR hreg · t)) (genPL_momR t) hmom hw (genPL_vparR hreg · t)
    (fun _ hv => bdd_vparR hreg hv t) e he hr

end Net

end Close

end TensorEngine.Programs.AdamNet
