/- The normalised MLP program (`Defs.lean`) has jointly pseudo-Lipschitz moment functions (`jointPL_psiN`): the hypothesis of
   the NETSOR⊤+ master theorems on the moments. Calculus: `Plx` (pseudo-Lipschitz in the row, constant parameter) of the
   `GenX` development; the norm's scale s(m) is a Lipschitz function of a moment coordinate. -/
import TensorEngine.Proofs.NormLimit.Defs
import TensorEngine.Proofs.Programs.Degenerate.FrozenMlpLimit

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.NormNet

open TensorEngine.Programs TensorEngine.Programs.GenX
open Limits (PseudoLipschitz)

lemma plx_congr {m : ℕ} {f g : (Fin m → ℝ) → ℝ} (hf : Plx f) (h : ∀ e, f e = g e) : Plx g := by
  have : f = g := funext h
  subst this
  exact hf

lemma plx_pow3 {m : ℕ} {f : (Fin m → ℝ) → ℝ} (hf : Plx f) : Plx fun e => f e ^ 3 :=
  plx_congr ((hf.mul hf).mul hf) fun e => by ring

section PL

variable {act dact dl : ℝ → ℝ} {s : ℝ → ℝ} {η γ : ℝ} {T : ℕ}

variable (ha : Lip act) (hd : Lip dact) (hl : Lip dl) (hs : Lip s)

include hs in
lemma plx_s {a : ℕ} (b : ℕ) : Plx fun v : Fin (a + a) → ℝ => s (eg (fun c : Fin a => v (Fin.castAdd a c)) b) :=
  (plx_eg_left b).comp hs

lemma h1N_succ' (u m : ℕ → ℝ) (t : ℕ) :
    h1N act dact s η γ T u m (t + 1) = h1N act dact s η γ T u m t - η * dact (h1N act dact s η γ T u m t) *
      (γ * (u (bI T t) - η * ∑ r : Fin t, m (qI T r t) * (γ * act (h1N act dact s η γ T u m r) * s (m (muI T r))))
          * s (m (muI T t))
        - act (h1N act dact s η γ T u m t) * m (tauI T t) * s (m (muI T t)) ^ 3) := by
  rw [h1N]

lemma plx_sum' {m r : ℕ} (f : Fin r → (Fin m → ℝ) → ℝ) (h : ∀ i, Plx (f i)) : Plx fun v => ∑ i, f i v :=
  plx_sum f h

include ha hd hs

lemma plx_h1N {a : ℕ} : ∀ t, Plx fun v : Fin (a + a) → ℝ =>
    h1N act dact s η γ T (eg fun c : Fin a => v (Fin.natAdd a c)) (eg fun b : Fin a => v (Fin.castAdd a b)) t := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  cases t with
  | zero =>
      simp only [h1N_zero]
      exact plx_eg_right 0
  | succ t =>
      simp only [h1N_succ']
      have hsum := plx_sum (fun (r : Fin t) (v : Fin (a + a) → ℝ) =>
          eg (fun b : Fin a => v (Fin.castAdd a b)) (qI T r t) * (γ * act (h1N act dact s η γ T
            (eg fun c : Fin a => v (Fin.natAdd a c)) (eg fun b : Fin a => v (Fin.castAdd a b)) r)
              * s (eg (fun b : Fin a => v (Fin.castAdd a b)) (muI T r))))
        fun r => (plx_eg_left _).mul (((plx_const γ).mul ((ih r (Nat.lt_succ_of_lt r.isLt)).comp ha)).mul
          (plx_s hs _))
      have hih := ih t (Nat.lt_succ_self t)
      exact hih.sub (((plx_const η).mul (hih.comp hd)).mul
        ((((plx_const γ).mul ((plx_eg_right _).sub ((plx_const η).mul hsum))).mul (plx_s hs _)).sub
          ((((hih.comp ha)).mul (plx_eg_left _)).mul (plx_pow3 (plx_s hs _)))))

lemma plx_x1N {a : ℕ} (t : ℕ) : Plx fun v : Fin (a + a) → ℝ =>
    x1N act dact s η γ T (eg fun c : Fin a => v (Fin.natAdd a c)) (eg fun b : Fin a => v (Fin.castAdd a b)) t :=
  ((plx_const γ).mul ((plx_h1N ha hd hs t).comp ha)).mul (plx_s hs _)

lemma plx_dxN {a : ℕ} (t : ℕ) : Plx fun v : Fin (a + a) → ℝ =>
    dxN act dact s η γ T (eg fun c : Fin a => v (Fin.natAdd a c)) (eg fun b : Fin a => v (Fin.castAdd a b)) t := by
  unfold dxN
  exact (plx_eg_right _).sub ((plx_const η).mul (plx_sum _ fun r => (plx_eg_left _).mul (plx_x1N ha hd hs _)))

lemma plx_dAN {a : ℕ} (t : ℕ) : Plx fun v : Fin (a + a) → ℝ =>
    dAN act dact s η γ T (eg fun c : Fin a => v (Fin.natAdd a c)) (eg fun b : Fin a => v (Fin.castAdd a b)) t := by
  unfold dAN
  exact (((plx_const γ).mul (plx_dxN ha hd hs t)).mul (plx_s hs _)).sub
    ((((plx_h1N ha hd hs t).comp ha).mul (plx_eg_left _)).mul (plx_pow3 (plx_s hs _)))

include hl

lemma plx_h2N {a : ℕ} : ∀ t, Plx fun v : Fin (a + a) → ℝ =>
    h2N act dact dl η T (eg fun c : Fin a => v (Fin.natAdd a c)) (eg fun b : Fin a => v (Fin.castAdd a b)) t := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  have he : (fun v : Fin (a + a) → ℝ =>
      h2N act dact dl η T (eg fun c : Fin a => v (Fin.natAdd a c)) (eg fun b : Fin a => v (Fin.castAdd a b)) t)
      = fun v => (eg fun c : Fin a => v (Fin.natAdd a c)) (fI T t) - η * ∑ r : Fin t,
          (eg fun b : Fin a => v (Fin.castAdd a b)) (pI T r t)
            * (dl ((eg fun b : Fin a => v (Fin.castAdd a b)) (oI T r))
              * ((eg fun c : Fin a => v (Fin.natAdd a c)) 1 - η * ∑ s : Fin r,
                  dl ((eg fun b : Fin a => v (Fin.castAdd a b)) (oI T s))
                    * act (h2N act dact dl η T (eg fun c : Fin a => v (Fin.natAdd a c))
                      (eg fun b : Fin a => v (Fin.castAdd a b)) s))
              * dact (h2N act dact dl η T (eg fun c : Fin a => v (Fin.natAdd a c))
                (eg fun b : Fin a => v (Fin.castAdd a b)) r)) :=
    funext fun v => by rw [h2N]
  rw [he]
  exact (plx_eg_right _).sub ((plx_const η).mul (plx_sum _ fun r => (plx_eg_left _).mul
    ((((plx_eg_left _).comp hl).mul ((plx_eg_right 1).sub ((plx_const η).mul (plx_sum _ fun s =>
      ((plx_eg_left _).comp hl).mul ((ih s (s.isLt.trans r.isLt)).comp ha))))).mul ((ih r r.isLt).comp hd))))

lemma plx_vN {a : ℕ} (t : ℕ) : Plx fun v : Fin (a + a) → ℝ =>
    vN act dact dl η T (eg fun c : Fin a => v (Fin.natAdd a c)) (eg fun b : Fin a => v (Fin.castAdd a b)) t := by
  unfold vN
  exact (plx_eg_right 1).sub ((plx_const η).mul (plx_sum _ fun s =>
    ((plx_eg_left _).comp hl).mul ((plx_h2N ha hd hl hs s).comp ha)))

lemma plx_d2N {a : ℕ} (t : ℕ) : Plx fun v : Fin (a + a) → ℝ =>
    d2N act dact dl η T (eg fun c : Fin a => v (Fin.natAdd a c)) (eg fun b : Fin a => v (Fin.castAdd a b)) t := by
  unfold d2N
  exact (((plx_eg_left _).comp hl).mul (plx_vN ha hd hl hs t)).mul ((plx_h2N ha hd hl hs t).comp hd)

lemma jointPL_phiN : JointPL (phiN act dact dl s η γ T) := by
  intro a
  apply Plx.pl
  unfold phiN
  by_cases h1 : 2 ≤ a ∧ poN T a = T + 1
  · simp only [if_pos h1]
    exact plx_x1N ha hd hs _
  · by_cases h2 : 2 ≤ a ∧ poN T a = 2 * T + 3
    · simp only [if_neg h1, if_pos h2]
      exact plx_d2N ha hd hl hs _
    · simp only [if_neg h1, if_neg h2]
      exact plx_const 1

lemma jointPL_psiN : JointPL (psiN act dact dl s η γ T) := by
  intro a
  apply Plx.pl
  unfold psiN
  by_cases h0 : 2 ≤ a ∧ poN T a = 0
  · simp only [if_pos h0]
    exact ((plx_h1N ha hd hs _).comp ha).mul ((plx_h1N ha hd hs _).comp ha)
  by_cases h1 : 2 ≤ a ∧ 1 ≤ poN T a ∧ poN T a ≤ T ∧ poN T a - 1 < stN T a
  · simp only [if_neg h0, if_pos h1]
    exact (plx_x1N ha hd hs _).mul (plx_x1N ha hd hs _)
  by_cases h2 : 2 ≤ a ∧ poN T a = T + 2
  · simp only [if_neg h0, if_neg h1, if_pos h2]
    exact (plx_vN ha hd hl hs _).mul ((plx_h2N ha hd hl hs _).comp ha)
  by_cases h3 : 2 ≤ a ∧ T + 3 ≤ poN T a ∧ poN T a ≤ 2 * T + 2 ∧ poN T a - (T + 3) < stN T a
  · simp only [if_neg h0, if_neg h1, if_neg h2, if_pos h3]
    exact (plx_d2N ha hd hl hs _).mul (plx_d2N ha hd hl hs _)
  by_cases h4 : 2 ≤ a ∧ poN T a = 2 * T + 4
  · simp only [if_neg h0, if_neg h1, if_neg h2, if_neg h3, if_pos h4]
    exact ((plx_const γ).mul (plx_dxN ha hd hs _)).mul ((plx_h1N ha hd hs _).comp ha)
  by_cases h5 : 2 ≤ a ∧ poN T a = 2 * T + 5
  · simp only [if_neg h0, if_neg h1, if_neg h2, if_neg h3, if_neg h4, if_pos h5]
    exact ((plx_const γ).mul (plx_dxN ha hd hs _)).mul ((plx_const γ).mul (plx_dxN ha hd hs _))
  by_cases h6 : 2 ≤ a ∧ poN T a = 2 * T + 6
  · simp only [if_neg h0, if_neg h1, if_neg h2, if_neg h3, if_neg h4, if_neg h5, if_pos h6]
    exact (plx_dAN ha hd hs _).mul (plx_dAN ha hd hs _)
  · simp only [if_neg h0, if_neg h1, if_neg h2, if_neg h3, if_neg h4, if_neg h5, if_neg h6]
    exact plx_const 0

end PL

end TensorEngine.Programs.NormNet
