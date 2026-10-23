/- Joint pseudo-Lipschitz regularity of the batch program's moments (`JointPL (c.tPsi)`), and the equations of the
   row functions. -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.BatchLimit.Defs
import TensorEngine.Proofs.Programs.General.X.MlpStep
import TensorEngine.Proofs.Programs.General.X.MlpTDefs

noncomputable section

namespace TensorEngine.BatchLimit

open TensorEngine.Programs
open TensorEngine.Programs.GenX (Lip Plx plx_const plx_eg_left plx_eg_right JointPL)

namespace Cfg

variable (c : Cfg)

lemma lt_of_cut {r s : ℕ} (h : r < c.cut s) : r < s := lt_of_lt_of_le h (c.cut_le s)

lemma lt_of_cut2 {q r s : ℕ} (hq : q < c.cut r) (hr : r < c.cut s) : q < s := by
  have := c.cut_le r
  have := c.cut_le s
  omega

lemma h1F_eq (u m : ℕ → ℝ) (s : ℕ) :
    c.h1F u m s = (∑ j : Fin c.d, c.X (c.ex s) j * u j)
      - c.η * ∑ r : Fin (c.cut s), c.wt (c.ex r) * (c.gram (c.ex r) (c.ex s) *
          ((u (c.bIdx r) - c.η * ∑ q : Fin (c.cut r), c.wt (c.ex q) * (m (c.qIdx q r) * c.act (c.h1F u m q)))
            * c.dact (c.h1F u m r))) := by
  rw [h1F]

lemma h2F_eq (u m : ℕ → ℝ) (s : ℕ) :
    c.h2F u m s = u (c.fIdx s) - c.η * ∑ r : Fin (c.cut s), c.wt (c.ex r) * (m (c.pIdx r s) * c.d2F u m r) := by
  rw [h2F]
  rfl

/-! ### Joint pseudo-Lipschitz regularity -/

section PL

open TensorEngine.Programs.GenX (JointPL)

lemma plx_sum' {m : ℕ} {ι : Type*} (S : Finset ι) (f : ι → (Fin m → ℝ) → ℝ) (h : ∀ i, Plx (f i)) :
    Plx fun v => ∑ i ∈ S, f i v :=
  LocPL.finset_sum (F := fun i _ v => f i v) S fun i _ => h i

/-- The G-vars (second block of v) and the moments (first block of v) of a joint argument. -/
abbrev uV {a : ℕ} (v : Fin (a + a) → ℝ) : ℕ → ℝ := eg fun j : Fin a => v (Fin.natAdd a j)
abbrev mV {a : ℕ} (v : Fin (a + a) → ℝ) : ℕ → ℝ := eg fun b : Fin a => v (Fin.castAdd a b)

variable {c} (ha : Lip c.act) (hd : Lip c.dact) (hl : ∀ b, Lip (c.dl b))
include ha hd

lemma plx_h1F {a : ℕ} : ∀ s, Plx fun v : Fin (a + a) → ℝ => c.h1F (uV v) (mV v) s := by
  intro s
  induction s using Nat.strong_induction_on with
  | _ s ih =>
  have hq : ∀ (r : Fin (c.cut s)) (q : Fin (c.cut r)), Plx fun v : Fin (a + a) → ℝ =>
      c.wt (c.ex q) * (mV v (c.qIdx q r) * c.act (c.h1F (uV v) (mV v) q)) := fun r q =>
    (plx_const _).mul ((plx_eg_left _).mul ((ih q (c.lt_of_cut2 q.isLt r.isLt)).comp ha))
  have hr : ∀ r : Fin (c.cut s), Plx fun v : Fin (a + a) → ℝ => c.wt (c.ex r) * (c.gram (c.ex r) (c.ex s) *
      ((uV v (c.bIdx r) - c.η * ∑ q : Fin (c.cut r), c.wt (c.ex q) * (mV v (c.qIdx q r)
          * c.act (c.h1F (uV v) (mV v) q))) * c.dact (c.h1F (uV v) (mV v) r))) := fun r =>
    (plx_const _).mul ((plx_const _).mul (((plx_eg_right _).sub ((plx_const _).mul
      (plx_sum' (Finset.univ : Finset (Fin (c.cut r))) _ (hq r)))).mul
        ((ih r (c.lt_of_cut r.isLt)).comp hd)))
  have he : (fun v : Fin (a + a) → ℝ => c.h1F (uV v) (mV v) s) = fun v => (∑ j : Fin c.d, c.X (c.ex s) j * uV v j)
      - c.η * ∑ r : Fin (c.cut s), c.wt (c.ex r) * (c.gram (c.ex r) (c.ex s) *
          ((uV v (c.bIdx r) - c.η * ∑ q : Fin (c.cut r), c.wt (c.ex q) * (mV v (c.qIdx q r)
              * c.act (c.h1F (uV v) (mV v) q))) * c.dact (c.h1F (uV v) (mV v) r))) :=
    funext fun v => c.h1F_eq _ _ s
  rw [he]
  exact (plx_sum' (Finset.univ : Finset (Fin c.d)) _ fun j => (plx_const _).mul (plx_eg_right _)).sub
    ((plx_const _).mul (plx_sum' (Finset.univ : Finset (Fin (c.cut s))) _ hr))

include hl

lemma plx_h2F {a : ℕ} : ∀ s, Plx fun v : Fin (a + a) → ℝ => c.h2F (uV v) (mV v) s := by
  intro s
  induction s using Nat.strong_induction_on with
  | _ s ih =>
  have hq : ∀ (r : Fin (c.cut s)) (q : Fin (c.cut r)), Plx fun v : Fin (a + a) → ℝ =>
      c.wt (c.ex q) * (c.dl (c.ex q) (mV v (c.outIdx q)) * c.act (c.h2F (uV v) (mV v) q)) := fun r q =>
    (plx_const _).mul (((plx_eg_left _).comp (hl _)).mul ((ih q (c.lt_of_cut2 q.isLt r.isLt)).comp ha))
  have hr : ∀ r : Fin (c.cut s), Plx fun v : Fin (a + a) → ℝ => c.wt (c.ex r) * (mV v (c.pIdx r s) *
      (c.dl (c.ex r) (mV v (c.outIdx r))
        * (uV v c.d - c.η * ∑ q : Fin (c.cut r), c.wt (c.ex q) * (c.dl (c.ex q) (mV v (c.outIdx q))
            * c.act (c.h2F (uV v) (mV v) q)))
        * c.dact (c.h2F (uV v) (mV v) r))) := fun r =>
    (plx_const _).mul ((plx_eg_left _).mul ((((plx_eg_left _).comp (hl _)).mul ((plx_eg_right _).sub
      ((plx_const _).mul (plx_sum' (Finset.univ : Finset (Fin (c.cut r))) _ (hq r))))).mul
        ((ih r (c.lt_of_cut r.isLt)).comp hd)))
  have he : (fun v : Fin (a + a) → ℝ => c.h2F (uV v) (mV v) s) = fun v => uV v (c.fIdx s)
      - c.η * ∑ r : Fin (c.cut s), c.wt (c.ex r) * (mV v (c.pIdx r s) *
          (c.dl (c.ex r) (mV v (c.outIdx r))
            * (uV v c.d - c.η * ∑ q : Fin (c.cut r), c.wt (c.ex q) * (c.dl (c.ex q) (mV v (c.outIdx q))
                * c.act (c.h2F (uV v) (mV v) q)))
            * c.dact (c.h2F (uV v) (mV v) r))) :=
    funext fun v => by rw [h2F]
  rw [he]
  exact (plx_eg_right _).sub ((plx_const _).mul (plx_sum' (Finset.univ : Finset (Fin (c.cut s))) _ hr))

lemma plx_vF {a : ℕ} (s : ℕ) : Plx fun v : Fin (a + a) → ℝ => c.vF (uV v) (mV v) s := by
  unfold vF
  exact (plx_eg_right _).sub ((plx_const _).mul (plx_sum' (Finset.univ : Finset (Fin (c.cut s))) _
    fun q => (plx_const _).mul (((plx_eg_left _).comp (hl _)).mul ((plx_h2F ha hd hl q).comp ha))))

lemma plx_d2F {a : ℕ} (s : ℕ) : Plx fun v : Fin (a + a) → ℝ => c.d2F (uV v) (mV v) s := by
  unfold d2F
  exact (((plx_eg_left _).comp (hl _)).mul (plx_vF ha hd hl s)).mul ((plx_h2F ha hd hl s).comp hd)

/-- The moments are jointly pseudo-Lipschitz (the hypothesis on ψ of the stable master theorem). -/
theorem jointPL_tPsi : JointPL c.tPsi := by
  intro a
  apply Plx.pl
  unfold tPsi
  by_cases h1 : c.o ≤ a ∧ c.posOf a < c.N ∧ c.posOf a < c.cut (c.stepOf a)
  · simp only [if_pos h1]
    exact ((plx_h1F ha hd _).comp ha).mul ((plx_h1F ha hd _).comp ha)
  · by_cases h2 : c.o ≤ a ∧ c.posOf a = c.N + 1
    · simp only [if_neg h1, if_pos h2]
      exact (plx_vF ha hd hl _).mul ((plx_h2F ha hd hl _).comp ha)
    · by_cases h3 : c.o ≤ a ∧ c.N + 2 ≤ c.posOf a ∧ c.posOf a < 2 * c.N + 2 ∧
          c.posOf a - (c.N + 2) < c.cut (c.stepOf a)
      · simp only [if_neg h1, if_neg h2, if_pos h3]
        exact (plx_d2F ha hd hl _).mul (plx_d2F ha hd hl _)
      · simp only [if_neg h1, if_neg h2, if_neg h3]
        exact plx_const 0

end PL

end Cfg

end TensorEngine.BatchLimit
