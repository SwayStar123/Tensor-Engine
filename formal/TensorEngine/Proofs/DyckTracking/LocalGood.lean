/- The local sampling and leverage conditions of every prefix of a sample give the bounded local errors of the
   telescoping lemma. -/
import TensorEngine.Proofs.DyckTracking.Telescope

open Finset Real
open scoped Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K p : ℕ} {R : WithTop ℝ} {U : Usage C M 0} {rd : PosProfile C → ℝ}

/-- Every step of class `a` of the prefixes of a sample has leverage at most one half, a good local sampling event
for every parameter of the cube, and a leverage gap of at most `ε`. -/
def LocalGood (a : C) (tt : ℕ → ℕ) (G : ∀ j, Row j → Jet p) (thr ε : ℕ → ℝ) : ∀ {k}, Sample U K R k → Prop
  | 0, _ => True
  | k+1, x => (U.skeleton.outputClass k = a →
      (∀ j, proj x.prev (tt k) j j ≤ 1/2) ∧
      ¬ thr k ≤ ⨆ y : {y : Param p // inside y}, |emp x (U.skeleton.outputClass k) (fun u => G (k+1) u (base p) y) -
        predict x.prev (tt k) (fun u => G (k+1) u (base p) y)| ∧
      ∀ y, inside y → |predict x.prev (tt k) (fun u => G (k+1) u (base p) y) -
        common x.prev (tt k) (fun u => G (k+1) u (base p) y)| ≤ ε k) ∧ LocalGood a tt G thr ε x.prev

/-- Good local conditions at every prefix bound every local error by the floor plus the leverage gap. -/
theorem Bounded.of_good {a : C} {tt : ℕ → ℕ} {G : ∀ j, Row j → Jet p} {thr ε : ℕ → ℝ} {Ac : ℝ} {r : ℕ → ℕ}
    {n : ℕ} (hnK : n ≤ K) (ha : Admissible U K rd) (htt : ∀ j < K, Link U j (tt j))
    (hG : ∀ j ≤ n, PFam Ac (r j) (G j)) (hr : ∀ j ≤ n, ∀ a' y, inside y → Reads U a fun u => G j u a' y)
    (hη : ∀ j, 0 ≤ thr j + ε j) :
    ∀ {k} (x : Sample U K R k), k ≤ n → LocalGood a tt G thr ε x → Bounded a tt G (fun j => thr j + ε j) x
  | 0, _, _, _ => trivial
  | k+1, x, hk, hg => by
    refine ⟨fun z hz => ?_, Bounded.of_good hnK ha htt hG hr hη x.prev (Nat.le_of_succ_le hk) hg.2⟩
    have hkK : k < K := hk.trans_lt' (Nat.lt_succ_self k) |>.trans_le hnK
    by_cases hc : U.skeleton.outputClass k = a
    · obtain ⟨hlev, hbad, hgap⟩ := hg.1 hc
      subst hc
      have h := local_ok (htt k hkK) ha hkK (hG (k+1) hk) (hr (k+1) hk) hlev
        (z := lastCol x.e) (thr := thr k) (ε := ε k) (by rwa [push_prev]) hgap z hz
      rwa [push_prev] at h
    · rw [localErr_inactive (hr (k+1) hk _ _ hz) hc]
      simpa using hη k

end TensorEngine.DyckTracking
