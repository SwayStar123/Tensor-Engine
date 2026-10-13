/- Linear-coefficient programs: NETSOR⊤+ programs whose inputs and moments are LINEAR forms in the earlier G-vars with
   coefficients that are pseudo-Lipschitz functions of the earlier moments (the class of softmax attention: a softmax
   weight is a function of score MOMENTS, an attended value is a linear form in value G-vars).

   Instructions are labelled by the elements of a finite type `Tag` (`Numbering`: an injective numbering `idx` into
   0..K-1, K = |Tag|, and a rank `rk` such that rank order implies numbering order). A `Spec` gives, for each tag,
   whether the instruction is a use of one of W shared n x n matrices (and its orientation) or a placeholder
   (fresh matrix, constant input 1), the constant part and the linear input form, and the two linear forms whose
   product is the moment hosted at the tag. A linear form is a coefficient vector `Tag → ℝ` (the coefficient of the
   G-var of each tag), a function of the moment array `Tag → ℝ` (the moment hosted at each tag).

   `linprog_limit`: if every coefficient is pseudo-Lipschitz in the moments (`PlT`), the program is mean-square
   stable and `netsorGenM_master_frozen` applies: every degree-1 average and every moment converges in probability
   (no rank, pivot or nondegeneracy hypothesis). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.Degenerate.Frozen
import TensorEngine.Proofs.Programs.General.X.MlpNet

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.AttnNet

open GenX
open Limits (PseudoLipschitz)

/-! ### Numbering of the instructions -/

/-- An injective numbering of a finite set of instruction labels, compatible with a rank. -/
structure Numbering (Tag : Type) [Fintype Tag] where
  idx : Tag → ℕ
  rk : Tag → ℕ
  inj : Function.Injective idx
  lt_card : ∀ a, idx a < Fintype.card Tag
  mono : ∀ a b, rk a < rk b → idx a < idx b

variable {Tag : Type} [Fintype Tag]

/-- The label of instruction k (none beyond the numbered ones). -/
def Numbering.lab (N : Numbering Tag) (k : ℕ) : Option Tag :=
  open Classical in if h : ∃ a, N.idx a = k then some h.choose else none

lemma Numbering.lab_idx (N : Numbering Tag) (a : Tag) : N.lab (N.idx a) = some a := by
  classical
  unfold Numbering.lab
  have h : ∃ b, N.idx b = N.idx a := ⟨a, rfl⟩
  rw [dif_pos h]
  exact congrArg some (N.inj h.choose_spec)

lemma Numbering.lab_eq_some (N : Numbering Tag) {k : ℕ} {a : Tag} (h : N.lab k = some a) : N.idx a = k := by
  classical
  unfold Numbering.lab at h
  by_cases hk : ∃ b, N.idx b = k
  · rw [dif_pos hk] at h
    have := Option.some_injective _ h
    rw [← this]
    exact hk.choose_spec
  · rw [dif_neg hk] at h
    exact absurd h (by simp)

/-! ### Linear forms -/

variable (N : Numbering Tag)

/-- Evaluation of the linear form c (a coefficient on the G-var of each tag) on a row of G-vars. -/
def lev {k : ℕ} (c : Tag → ℝ) (u : Fin k → ℝ) : ℝ := ∑ a, c a * eg u (N.idx a)

/-- The moment array of a stage-k moment vector, by tag. -/
def mt {k : ℕ} (m : Fin k → ℝ) : Tag → ℝ := fun a => eg m (N.idx a)

/-- The data of a linear-coefficient program. -/
structure Spec (Tag : Type) (W : ℕ) where
  /-- Some (w, tr): a use of shared matrix w (transposed if tr); none: a placeholder. -/
  use : Tag → Option (Fin W × Bool)
  /-- The constant part of the input. -/
  cst : Tag → (Tag → ℝ) → ℝ
  /-- The linear form of the input. -/
  inp : Tag → (Tag → ℝ) → Tag → ℝ
  /-- The two linear forms whose product (averaged over the n coordinates) is the moment hosted at the tag. -/
  pa : Tag → (Tag → ℝ) → Tag → ℝ
  pb : Tag → (Tag → ℝ) → Tag → ℝ

variable {W : ℕ} (sp : Spec Tag W)

/-- Number of matrices: the shared ones, one fresh matrix per instruction, one spare. -/
abbrev nMat (N : Numbering Tag) (W : ℕ) : ℕ := W + Fintype.card Tag + 1

/-- The fresh matrix of instruction k. -/
def freshMat (W : ℕ) (k : ℕ) : Fin (nMat N W) := ⟨W + min k (Fintype.card Tag), by
  have := min_le_right k (Fintype.card Tag); unfold nMat; omega⟩

/-- The matrix of instruction k. -/
def pMat (k : ℕ) : Fin (nMat N W) :=
  match N.lab k with
  | some a => match sp.use a with
      | some (w, _) => ⟨w.val, by have := w.isLt; unfold nMat; omega⟩
      | none => freshMat N W k
  | none => freshMat N W k

/-- The orientation of instruction k. -/
def pTr (k : ℕ) : Bool :=
  match N.lab k with
  | some a => match sp.use a with
      | some (_, b) => b
      | none => false
  | none => false

/-- The input nonlinearity of instruction k (moments m, row u). -/
def pPhi : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ := fun k m u =>
  match N.lab k with
  | some a => sp.cst a (mt N m) + lev N (sp.inp a (mt N m)) u
  | none => 1

/-- The moment nonlinearity of instruction k. -/
def pPsi : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ := fun k m u =>
  match N.lab k with
  | some a => lev N (sp.pa a (mt N m)) u * lev N (sp.pb a (mt N m)) u
  | none => 0

/-! ### Pseudo-Lipschitz coefficients -/

/-- F is a pseudo-Lipschitz function of the moments of every stage. -/
def PlT (F : (Tag → ℝ) → ℝ) : Prop :=
  ∀ k : ℕ, Plx fun v : Fin (k + k) → ℝ => F fun a => eg (fun c : Fin k => v (Fin.castAdd k c)) (N.idx a)

lemma Plx.sum' {m : ℕ} {ι : Type*} (S : Finset ι) {f : ι → (Fin m → ℝ) → ℝ} (hf : ∀ i ∈ S, Plx (f i)) :
    Plx fun v => ∑ i ∈ S, f i v :=
  LocPL.finset_sum S (F := fun i _ v => f i v) hf

lemma Plx.comp_vec' {m t : ℕ} {ψ : (Fin t → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hψ : PseudoLipschitz ψ L p)
    {P : (Fin m → ℝ) → Fin t → ℝ} (hP : ∀ r, Plx fun v => P v r) : Plx fun v => ψ (P v) :=
  LocPL.comp_pl hψ (F := fun r _ v => P v r) hP

variable {N}

lemma plT_const (c : ℝ) : PlT N fun _ => c := fun _ => plx_const c

lemma plT_proj (a : Tag) : PlT N fun mt => mt a := fun _ => plx_eg_left _

lemma PlT.add {F G : (Tag → ℝ) → ℝ} (hF : PlT N F) (hG : PlT N G) : PlT N fun mt => F mt + G mt :=
  fun k => (hF k).add (hG k)

lemma PlT.sub {F G : (Tag → ℝ) → ℝ} (hF : PlT N F) (hG : PlT N G) : PlT N fun mt => F mt - G mt :=
  fun k => (hF k).sub (hG k)

lemma PlT.mul {F G : (Tag → ℝ) → ℝ} (hF : PlT N F) (hG : PlT N G) : PlT N fun mt => F mt * G mt :=
  fun k => (hF k).mul (hG k)

lemma PlT.sum {ι : Type*} (S : Finset ι) {F : ι → (Tag → ℝ) → ℝ} (hF : ∀ i ∈ S, PlT N (F i)) :
    PlT N fun mt => ∑ i ∈ S, F i mt :=
  fun k => Plx.sum' S fun i hi => hF i hi k

lemma PlT.comp {F : (Tag → ℝ) → ℝ} (hF : PlT N F) {g : ℝ → ℝ} (hg : Lip g) : PlT N fun mt => g (F mt) :=
  fun k => (hF k).comp hg

lemma PlT.congr {F G : (Tag → ℝ) → ℝ} (hF : PlT N F) (h : ∀ mt, F mt = G mt) : PlT N G := by
  have : F = G := funext h
  rw [← this]
  exact hF

/-- A pseudo-Lipschitz function applied to several pseudo-Lipschitz arguments. -/
lemma PlT.vec {t : ℕ} {ψ : (Fin t → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hψ : PseudoLipschitz ψ L p)
    {F : Fin t → (Tag → ℝ) → ℝ} (hF : ∀ r, PlT N (F r)) : PlT N fun mt => ψ fun r => F r mt :=
  fun k => Plx.comp_vec' hψ (P := fun v r => F r fun a => eg (fun c : Fin k => v (Fin.castAdd k c)) (N.idx a))
    fun r => hF r k

/-- A pseudo-Lipschitz function of the moments is continuous in a stage-k moment vector. -/
lemma PlT.continuous {F : (Tag → ℝ) → ℝ} (hF : PlT N F) (k : ℕ) :
    Continuous fun m : Fin k → ℝ => F (mt N m) := by
  have h1 := LocPL.continuous_at₀ (hF k)
  have h2 : Continuous fun m : Fin k → ℝ => (Fin.append m (0 : Fin k → ℝ) : Fin (k + k) → ℝ) := by
    refine continuous_pi fun i => ?_
    refine Fin.addCases (fun c => ?_) (fun c => ?_) i
    · simp only [Fin.append_left]
      exact continuous_apply c
    · simp only [Fin.append_right]
      exact continuous_const
  exact Continuous.congr (h1.comp h2) fun m => by simp only [Function.comp, Fin.append_left]; rfl

/-! ### Mean-square stability -/

section Stab

variable {a k : ℕ}

lemma eg_lip' (j : ℕ) (u v : Fin k → ℝ) : |eg u j - eg v j| ≤ 1 * ‖u - v‖ := by
  unfold eg
  split_ifs with h
  · rw [one_mul, ← Pi.sub_apply, ← Real.norm_eq_abs]
    exact norm_le_pi_norm (u - v) ⟨j, h⟩
  · simp

lemma msStab_eg' (j : ℕ) {m0 : Fin a → ℝ} : MsStab (fun (_ : Fin a → ℝ) (u : Fin k → ℝ) => eg u j) m0 :=
  msStab_lip (eg_lip' j)

include N

lemma msStab_lev {c : (Tag → ℝ) → Tag → ℝ} (hc : ∀ a, PlT N fun mt => c mt a) (m0 : Fin k → ℝ) :
    MsStab (fun (m : Fin k → ℝ) (u : Fin k → ℝ) => lev N (c (mt N m)) u) m0 := by
  unfold lev
  refine msStab_finset_sum univ fun a' _ => ?_
  exact msStab_smul (c := fun m : Fin k → ℝ => c (mt N m) a') (hc a' |>.continuous k).continuousAt
    (msStab_eg' (k := k) (a := k) (m0 := m0) (N.idx a'))

lemma msStab_phi (hc : ∀ a, PlT N (sp.cst a)) (hi : ∀ a a', PlT N fun mt => sp.inp a mt a') (m0 : Fin k → ℝ) :
    MsStab (pPhi N sp k) m0 := by
  unfold pPhi
  cases hl : N.lab k with
  | none => exact msStab_const 1
  | some a =>
      have h1 : MsStab (fun (m : Fin k → ℝ) (u : Fin k → ℝ) => sp.cst a (mt N m) * 1) m0 :=
        msStab_smul (c := fun m : Fin k → ℝ => sp.cst a (mt N m)) ((hc a).continuous k).continuousAt
          (msStab_const 1)
      exact msStab_congr (msStab_add (msStab_congr h1 fun m u => by simp) (msStab_lev (c := sp.inp a) (hi a) m0))
        fun m u => rfl

lemma avgStab_psi (ha : ∀ a a', PlT N fun mt => sp.pa a mt a') (hb : ∀ a a', PlT N fun mt => sp.pb a mt a')
    (m0 : Fin k → ℝ) : AvgStab (pPsi N sp k) m0 := by
  unfold pPsi
  cases hl : N.lab k with
  | none => exact avgStab_const_zero
  | some a => exact avgStab_mul (msStab_lev (c := sp.pa a) (ha a) m0) (msStab_lev (c := sp.pb a) (hb a) m0)

lemma plx_lev {c : (Tag → ℝ) → Tag → ℝ} (hc : ∀ a, PlT N fun mt => c mt a) (k : ℕ) :
    Plx fun v : Fin (k + k) → ℝ => lev N (c fun a => eg (fun b : Fin k => v (Fin.castAdd k b)) (N.idx a))
      (fun b : Fin k => v (Fin.natAdd k b)) := by
  unfold lev
  exact Plx.sum' univ fun a _ => (hc a k).mul (plx_eg_right _)

lemma jointPL_psi (ha : ∀ a a', PlT N fun mt => sp.pa a mt a') (hb : ∀ a a', PlT N fun mt => sp.pb a mt a') :
    JointPL (pPsi N sp) := by
  intro k
  apply Plx.pl
  unfold pPsi
  cases hl : N.lab k with
  | none => exact plx_const 0
  | some a => exact (plx_lev (c := sp.pa a) (ha a) k).mul (plx_lev (c := sp.pb a) (hb a) k)

end Stab

/-! ### The limit theorem -/

/-- The hypotheses: every coefficient of the spec is pseudo-Lipschitz in the moments. -/
structure Regular (sp : Spec Tag W) : Prop where
  cst : ∀ a, PlT N (sp.cst a)
  inp : ∀ a a', PlT N fun mt => sp.inp a mt a'
  pa : ∀ a a', PlT N fun mt => sp.pa a mt a'
  pb : ∀ a a', PlT N fun mt => sp.pb a mt a'

/-- The horizon: the number of instructions. -/
abbrev nIns (_N : Numbering Tag) : ℕ := Fintype.card Tag

/-- The G-vars of the program at width n. -/
abbrev pG (N : Numbering Tag) (sp : Spec Tag W) {n : ℕ} (Ws : Idx (nMat N W) n → ℝ) : Fin n → Fin (nIns N) → ℝ :=
  GenX.gvarsT (pMat N sp) (pTr N sp) (GenX.xM (fun _ => 1) (pPhi N sp) (pPsi N sp)) n (nIns N) Ws

/-- **Master theorem for linear-coefficient programs** (no rank or nondegeneracy hypothesis): degree-1 pseudo-Lipschitz
    averages of the G-vars and every moment converge in probability. -/
theorem linprog_limit (hR : Regular (N := N) sp) :
    (∀ (f : (Fin (nIns N) → ℝ) → ℝ) (L : ℝ), PseudoLipschitz f L 1 → ∀ ε : ℝ, 0 < ε →
      Tendsto (fun n => matsLaw (nMat N W) n {Ws | ε ≤ |(∑ i, f (pG N sp Ws i)) / n
          - ∫ ξ, f (GenX.zG (pMat N sp) (pTr N sp) (fun _ => 1) (pPhi N sp) (nIns N)
              (GenX.thetaStarG (pMat N sp) (pTr N sp) (fun _ => 1) (pPhi N sp) (pPsi N sp) (nIns N) (nIns N)) ξ)
            ∂(stdPi (nIns N))|}) atTop (𝓝 0)) ∧
    (∀ b ≤ nIns N, ∀ ε : ℝ, 0 < ε →
      Tendsto (fun n => matsLaw (nMat N W) n {Ws | ε ≤ |GenX.momF (pPsi N sp) (pG N sp Ws) b
          - GenX.momStar (pMat N sp) (pTr N sp) (fun _ => 1) (pPhi N sp) (pPsi N sp) (nIns N) b|}) atTop (𝓝 0)) := by
  have h := netsorGenM_master_frozen (pMat N sp) (pTr N sp) (fun _ => 1)
    (jointPL_psi (N := N) sp hR.pa hR.pb) (K := nIns N)
    (fun k _ => msStab_phi sp hR.cst hR.inp _)
    (fun b _ => avgStab_psi sp hR.pa hR.pb _)
  exact h

end TensorEngine.Programs.AttnNet
