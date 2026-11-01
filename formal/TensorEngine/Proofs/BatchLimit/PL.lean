/- The equations of the batch program's row functions and the causality bounds of its cuts. -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.BatchLimit.Defs

noncomputable section

namespace TensorEngine.BatchLimit

open TensorEngine.Programs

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

end Cfg

end TensorEngine.BatchLimit
