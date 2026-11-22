import Mathlib.GroupTheory.Perm.Cycle.Type
import Mathlib.Logic.Equiv.Fin.Rotate
import TensorEngine.Proofs.TPCor.RMT.GaussianWords
import TensorEngine.Proofs.TPCor.RMT.MarchenkoPastur

noncomputable section

namespace TensorEngine.TPCor.RMT

/-- Mathlib's cycle type omits fixed points, which contribute first moments in the trace formula. -/
def cycleLengths {k : ℕ} (π : Equiv.Perm (Fin k)) : Multiset ℕ :=
  π.cycleType + Multiset.replicate (k - π.support.card) 1

private def betweenEnds (a b t : ℕ) : Prop := min a b < t ∧ t < max a b

/-- The positive occurrence in slot i is paired with the negative occurrence in slot π(i). -/
def NoncrossingPairs {k : ℕ} (π : Equiv.Perm (Fin k)) : Prop :=
  ∀ i j : Fin k, i ≠ j →
    (betweenEnds (2 * i.val + 1) (2 * (π i).val) (2 * j.val + 1) ↔
      betweenEnds (2 * i.val + 1) (2 * (π i).val) (2 * (π j).val))

theorem noncrossing_iff_cycle_count {k : ℕ} (hk : 0 < k) (π : Equiv.Perm (Fin k)) :
    NoncrossingPairs π ↔ (cycleLengths π).card + (cycleLengths (π⁻¹ * finRotate k)).card = k + 1 := by
  sorry

def noncrossingPerms (k : ℕ) : Finset (Equiv.Perm (Fin k)) := by
  classical
  exact Finset.univ.filter NoncrossingPairs

/-- Moments of a ⊠ MP(1) ⊠ b via noncrossing permutations and their Kreweras complements [J:46–57]. -/
def freeWishart (a b : ℕ → ℝ) (k : ℕ) : ℝ :=
  if k = 0 then 1 else
    ∑ π : Equiv.Perm (Fin k),
      let p := cycleLengths π
      let q := cycleLengths (π⁻¹ * finRotate k)
      if p.card + q.card = k + 1 then (p.map b).prod * (q.map a).prod else 0

/-- With both population laws δ₁, the free-product factor is exactly the MP(1) law of [J:79–81]. -/
theorem freeWishart_unit_mp (k : ℕ) :
    freeWishart (fun _ => 1) (fun _ => 1) k = moment (marchenkoPastur 1) k := by
  sorry

/-- Each hidden transition contributes its squared gate law and one unit-aspect MP factor. -/
def productMoments {s : ℕ} (g : Fin s → ℕ → ℝ) : ℕ → ℝ :=
  (List.ofFn g).foldr freeWishart (fun _ => 1)

def bodyWord (s : ℕ) : List (Letter s s) :=
  ((List.ofFn fun j : Fin s => [Letter.weight j false, Letter.external j]).reverse).flatten

private def adjoint {s : ℕ} : Letter s s → Letter s s
  | .weight j t => .weight j (!t)
  | .external j => .external j

def gramWord (s k : ℕ) : List (Letter s s) :=
  let v := bodyWord s
  (List.replicate k ((v.reverse.map adjoint) ++ v)).flatten

/-- The faces cut out by one colour contain either only gates or powers of the remaining Gram word. -/
theorem planar_gram_faces (s n k : ℕ) (hn : 0 < n) (hk : 0 < k) (d : Fin (s + 1) → Fin n → ℝ) :
    let a := fun r : ℕ => (∑ i, (d 0 i) ^ (2 * r)) / n
    let b := fun r => planarTrace (gramWord s r) (fun j => Matrix.diagonal (d j.succ))
    planarTrace (gramWord (s + 1) k) (fun j => Matrix.diagonal (d j)) =
      ∑ π ∈ noncrossingPerms k,
        ((cycleLengths π).map b).prod * ((cycleLengths (π⁻¹ * finRotate k)).map a).prod := by
  sorry

/-- Contraction of the outermost Gaussian colour separates the two population traces [J:46–57]. -/
theorem planar_gram_peel (s n k : ℕ) (hn : 0 < n) (d : Fin (s + 1) → Fin n → ℝ) :
    planarTrace (gramWord (s + 1) k) (fun j => Matrix.diagonal (d j)) =
      freeWishart (fun r => (∑ i, (d 0 i) ^ (2 * r)) / n)
        (fun r => planarTrace (gramWord s r) (fun j => Matrix.diagonal (d j.succ))) k := by
  sorry

/-- Exact planar evaluation only uses single-layer gate moments [J:52–57 corrected]. -/
theorem planar_gram_moments (s n k : ℕ) (hn : 0 < n) (d : Fin s → Fin n → ℝ) :
    planarTrace (gramWord s k) (fun j => Matrix.diagonal (d j)) =
      productMoments (fun j r => (∑ i, (d j i) ^ (2 * r)) / n) k := by
  sorry

end TensorEngine.TPCor.RMT
