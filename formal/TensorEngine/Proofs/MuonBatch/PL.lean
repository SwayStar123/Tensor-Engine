/- The batch Muon program is jointly pseudo-Lipschitz (`JointPL` of its inputs and moments) when act, act', ℓ' and the
   normalisation map nz are Lipschitz: the core R_w is a polynomial (`nsCore`, iterated) in the moments and
   nz(τ) C, τ = tr(Cᵀ P̂ C Q̂) a polynomial in the moments (round 3's `PlxM.coreIter`, any number of columns). -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.MuonBatch.Rows
import TensorEngine.Proofs.Programs.Muon.PL

set_option linter.deprecated false

open Finset Matrix

noncomputable section

namespace TensorEngine.Programs.GenX.MuonBatch

open SpanBatch

open TensorEngine.Programs.GenX.Muon (PlxM nzExec nzClip)

section PL

variable {C : Cfg} {μ : ℝ} {ks : ℕ} {nz : ℝ → ℝ} {act dact : ℝ → ℝ} {dl : ℕ → ℝ → ℝ} {η lam : ℝ}

/-- The core of step w, as a function of the moment half of the joint vector. -/
lemma plxM_coreB (hnz : Lip nz) {a : ℕ} (w : ℕ) :
    PlxM fun v : Fin (a + a) → ℝ => coreB C μ ks nz (eg fun b : Fin a => v (Fin.castAdd a b)) w := by
  unfold coreB
  refine TensorEngine.Programs.GenX.Muon.PlxM.coreIter ks hnz (fun r s => ?_) (fun r s => ?_) _
  · simp only [gdB, Matrix.of_apply]
    exact plx_eg_left _
  · simp only [gxB, Matrix.of_apply]
    exact plx_eg_left _

variable (ha : Lip act) (hd : Lip dact) (hl : ∀ b, Lip (dl b)) (hnz : Lip nz)
include ha hd hnz

lemma plx_h1B {a : ℕ} : ∀ p, Plx fun v : Fin (a + a) → ℝ =>
    h1B C μ ks nz act dact η lam (eg fun c : Fin a => v (Fin.natAdd a c)) (eg fun b : Fin a => v (Fin.castAdd a b)) p := by
  intro p
  induction p using Nat.strong_induction_on with
  | _ p ih =>
  have he : (fun v : Fin (a + a) → ℝ =>
      h1B C μ ks nz act dact η lam (eg fun c : Fin a => v (Fin.natAdd a c)) (eg fun b : Fin a => v (Fin.castAdd a b)) p)
      = fun v => (∑ k : Fin C.d, C.x (p % C.B) k * (eg fun c : Fin a => v (Fin.natAdd a c)) k)
        - η / C.B * ∑ w : Fin (p / C.B), ∑ a' : Fin C.B, C.ker a' (p % C.B) *
          (((eg fun c : Fin a => v (Fin.natAdd a c)) (C.lay.bIdx (w * C.B + a'))
            - lam * ∑ w' : Fin w, ∑ r : Fin ((w' + 1) * C.B),
              (∑ s : Fin ((w' + 1) * C.B), coreB C μ ks nz (eg fun b : Fin a => v (Fin.castAdd a b)) w' s r
                * (eg fun b : Fin a => v (Fin.castAdd a b)) (C.lay.qIdx s (w * C.B + a')))
                * act (h1B C μ ks nz act dact η lam (eg fun c : Fin a => v (Fin.natAdd a c))
                  (eg fun b : Fin a => v (Fin.castAdd a b)) r))
            * dact (h1B C μ ks nz act dact η lam (eg fun c : Fin a => v (Fin.natAdd a c))
              (eg fun b : Fin a => v (Fin.castAdd a b)) (w * C.B + a'))) :=
    funext fun v => by rw [h1B_eq]
  rw [he]
  refine (plx_sum _ fun k => (plx_const _).mul (plx_eg_right _)).sub
    ((plx_const _).mul (plx_sum _ fun w => plx_sum _ fun a' => (plx_const _).mul ?_))
  have hq : (w : ℕ) * C.B + a' < p := col_lt' w.isLt a'.isLt
  exact (((plx_eg_right _).sub ((plx_const lam).mul (plx_sum _ fun w' => plx_sum _ fun r =>
    (plx_sum _ fun s => (plxM_coreB hnz w' s r).mul (plx_eg_left _)).mul
      ((ih r (col_lt w.isLt w'.isLt r.isLt)).comp ha)))).mul ((ih _ hq).comp hd))

include hl in
lemma plx_h2B {a : ℕ} : ∀ p, Plx fun v : Fin (a + a) → ℝ =>
    h2B C μ ks nz act dact dl η lam (eg fun c : Fin a => v (Fin.natAdd a c))
      (eg fun b : Fin a => v (Fin.castAdd a b)) p := by
  intro p
  induction p using Nat.strong_induction_on with
  | _ p ih =>
  have he : (fun v : Fin (a + a) → ℝ => h2B C μ ks nz act dact dl η lam (eg fun c : Fin a => v (Fin.natAdd a c))
      (eg fun b : Fin a => v (Fin.castAdd a b)) p)
      = fun v => (eg fun c : Fin a => v (Fin.natAdd a c)) (C.lay.fIdx p) - lam * ∑ w : Fin (p / C.B),
        ∑ s : Fin ((w + 1) * C.B),
          (∑ r : Fin ((w + 1) * C.B), coreB C μ ks nz (eg fun b : Fin a => v (Fin.castAdd a b)) w s r
              * (eg fun b : Fin a => v (Fin.castAdd a b)) (C.lay.pIdx r p))
            * (dl ((s : ℕ) % C.B) ((eg fun b : Fin a => v (Fin.castAdd a b)) (C.lay.outIdx s))
              * ((eg fun c : Fin a => v (Fin.natAdd a c)) C.d - η / C.B * ∑ q : Fin ((s / C.B) * C.B),
                  dl ((q : ℕ) % C.B) ((eg fun b : Fin a => v (Fin.castAdd a b)) (C.lay.outIdx q))
                    * act (h2B C μ ks nz act dact dl η lam (eg fun c : Fin a => v (Fin.natAdd a c))
                      (eg fun b : Fin a => v (Fin.castAdd a b)) q))
              * dact (h2B C μ ks nz act dact dl η lam (eg fun c : Fin a => v (Fin.natAdd a c))
                (eg fun b : Fin a => v (Fin.castAdd a b)) s)) :=
    funext fun v => by rw [h2B_eq]
  rw [he]
  refine (plx_eg_right _).sub ((plx_const lam).mul (plx_sum _ fun w => plx_sum _ fun s => ?_))
  have hs : (s : ℕ) < p := col_lt''' w.isLt s.isLt
  exact (plx_sum _ fun r => (plxM_coreB hnz w s r).mul (plx_eg_left _)).mul
    ((((plx_eg_left _).comp (hl _)).mul ((plx_eg_right _).sub ((plx_const _).mul (plx_sum _ fun q =>
      ((plx_eg_left _).comp (hl _)).mul ((ih q (col_lt'' hs q.isLt)).comp ha))))).mul
        ((ih s hs).comp hd))

include hl in
lemma plx_vB {a : ℕ} (p : ℕ) : Plx fun v : Fin (a + a) → ℝ =>
    vB C μ ks nz act dact dl η lam (eg fun c : Fin a => v (Fin.natAdd a c))
      (eg fun b : Fin a => v (Fin.castAdd a b)) p := by
  unfold vB SpanBatch.readout
  exact (plx_eg_right _).sub ((plx_const _).mul (plx_sum _ fun q =>
    ((plx_eg_left _).comp (hl _)).mul ((plx_h2B ha hd hl hnz q).comp ha)))

include hl in
lemma plx_d2B {a : ℕ} (p : ℕ) : Plx fun v : Fin (a + a) → ℝ =>
    d2B C μ ks nz act dact dl η lam (eg fun c : Fin a => v (Fin.natAdd a c))
      (eg fun b : Fin a => v (Fin.castAdd a b)) p := by
  unfold d2B SpanBatch.delta
  exact (((plx_eg_left _).comp (hl _)).mul (plx_vB ha hd hl hnz p)).mul ((plx_h2B ha hd hl hnz p).comp hd)

include hl

lemma jointPL_muPhi : JointPL (muPhi C μ ks nz act dact dl η lam) := by
  intro a
  apply Plx.pl
  unfold muPhi
  by_cases h1 : C.lay.e ≤ a ∧ C.lay.posOf a = C.lay.S
  · simp only [if_pos h1]
    exact (plx_h1B ha hd hnz _).comp ha
  · by_cases h2 : C.lay.e ≤ a ∧ C.lay.posOf a = 2 * C.lay.S + 2 ∧ C.lay.stepOf a < C.lay.S
    · simp only [if_neg h1, if_pos h2]
      exact plx_d2B ha hd hl hnz _
    · simp only [if_neg h1, if_neg h2]
      exact plx_const 1

lemma jointPL_muPsi : JointPL (muPsi C μ ks nz act dact dl η lam) := by
  intro a
  apply Plx.pl
  unfold muPsi SpanBatch.psi
  by_cases h1 : C.lay.e ≤ a ∧ C.lay.posOf a < C.lay.S ∧ C.lay.posOf a ≤ C.lay.stepOf a
  · simp only [if_pos h1]
    exact ((plx_h1B ha hd hnz _).comp ha).mul ((plx_h1B ha hd hnz _).comp ha)
  · by_cases h2 : C.lay.e ≤ a ∧ C.lay.posOf a = C.lay.S + 1
    · simp only [if_neg h1, if_pos h2]
      exact (plx_vB ha hd hl hnz _).mul ((plx_h2B ha hd hl hnz _).comp ha)
    · by_cases h3 : C.lay.e ≤ a ∧ C.lay.S + 2 ≤ C.lay.posOf a ∧ C.lay.posOf a < 2 * C.lay.S + 2
          ∧ C.lay.posOf a - (C.lay.S + 2) ≤ C.lay.stepOf a
      · simp only [if_neg h1, if_neg h2, if_pos h3]
        exact (plx_d2B ha hd hl hnz _).mul (plx_d2B ha hd hl hnz _)
      · by_cases h4 : C.lay.e ≤ a ∧ 2 * C.lay.S + 3 ≤ C.lay.posOf a ∧ C.lay.posOf a < 3 * C.lay.S + 3
            ∧ C.lay.posOf a - (2 * C.lay.S + 3) ≤ C.lay.stepOf a
        · simp only [if_neg h1, if_neg h2, if_neg h3, if_pos h4]
          exact (plx_d2B ha hd hl hnz _).mul ((plx_h1B ha hd hnz _).comp ha)
        · by_cases h5 : C.lay.e ≤ a ∧ 3 * C.lay.S + 3 ≤ C.lay.posOf a ∧ C.lay.posOf a < 4 * C.lay.S + 3
              ∧ C.lay.posOf a - (3 * C.lay.S + 3) ≤ C.lay.stepOf a
          · simp only [if_neg h1, if_neg h2, if_neg h3, if_neg h4, if_pos h5]
            exact ((plx_h1B ha hd hnz _).comp ha).mul (plx_d2B ha hd hl hnz _)
          · simp only [if_neg h1, if_neg h2, if_neg h3, if_neg h4, if_neg h5]
            exact plx_const 0

end PL

end TensorEngine.Programs.GenX.MuonBatch
