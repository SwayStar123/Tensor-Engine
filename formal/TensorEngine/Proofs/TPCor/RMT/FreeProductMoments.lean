import Mathlib.GroupTheory.Perm.Cycle.Type
import Mathlib.Logic.Equiv.Fin.Rotate
import TensorEngine.Proofs.TPCor.RMT.GaussianWords
import TensorEngine.Proofs.TPCor.RMT.MarchenkoPastur

noncomputable section

namespace TensorEngine.TPCor.RMT

private def betweenEnds (a b t : ℕ) : Prop := min a b < t ∧ t < max a b

/-- The positive occurrence in slot i is paired with the negative occurrence in slot π(i). -/
def NoncrossingPairs {k : ℕ} (π : Equiv.Perm (Fin k)) : Prop :=
  ∀ i j : Fin k, i ≠ j →
    (betweenEnds (2 * i.val + 1) (2 * (π i).val) (2 * j.val + 1) ↔
      betweenEnds (2 * i.val + 1) (2 * (π i).val) (2 * (π j).val))

theorem noncrossing_iff_cycle_count {k : ℕ} (hk : 0 < k) (π : Equiv.Perm (Fin k)) :
    NoncrossingPairs π ↔ π.partition.parts.card + (π⁻¹ * finRotate k).partition.parts.card = k + 1 := by
  sorry

def noncrossingPerms (k : ℕ) : Finset (Equiv.Perm (Fin k)) := by
  classical
  exact Finset.univ.filter NoncrossingPairs

/-- Moments of a ⊠ MP(1) ⊠ b via noncrossing permutations and their Kreweras complements [J:46–57]. -/
def freeWishart (a b : ℕ → ℝ) (k : ℕ) : ℝ :=
  if k = 0 then 1 else
    ∑ π : Equiv.Perm (Fin k),
      let p := π.partition.parts
      let q := (π⁻¹ * finRotate k).partition.parts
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

/-- Embed the inner colours above the new colour zero. -/
private def succLetter {s : ℕ} : Letter s s → Letter (s + 1) (s + 1)
  | .weight j t => .weight j.succ t
  | .external j => .external j.succ

/-- The new input transition acts on the right of the inner body. -/
private theorem bodyWord_succ (s : ℕ) :
    bodyWord (s + 1) = (bodyWord s).map succLetter ++ [.weight 0 false, .external 0] := by
  simp [bodyWord, List.ofFn_succ, List.map_ofFn, Function.comp_def, succLetter]

/-- The two outer weights flank exactly one copy of the inner Gram word. -/
private theorem gramWord_succ_succ (s k : ℕ) :
    gramWord (s + 1) (k + 1) = .external 0 :: .weight 0 true ::
      ((gramWord s 1).map succLetter ++ .weight 0 false :: .external 0 :: gramWord (s + 1) k) := by
  have hcomm : adjoint ∘ succLetter (s := s) = succLetter ∘ adjoint := by
    funext x
    cases x <;> rfl
  have hinner : gramWord s 1 = (bodyWord s).reverse.map adjoint ++ bodyWord s := by
    simp [gramWord]
  change (((bodyWord (s + 1)).reverse.map adjoint ++ bodyWord (s + 1)) ++
    gramWord (s + 1) k) = _
  simp [bodyWord_succ, hinner, List.append_assoc, hcomm, adjoint]

/-- Shifting every colour preserves the cuts and their accumulated matrix products. -/
private theorem planar_succLetter {s n : ℕ} (B : Fin (s + 1) → Square n) (t : ℕ)
    (A : Square n) (v : List (Letter s s)) :
    planar B t A (v.map succLetter) = planar (fun i => B i.succ) t A v := by
  induction t generalizing A v with
  | zero => cases v <;> rfl
  | succ t ih =>
    cases v with
    | nil => rfl
    | cons x v =>
      cases x with
      | external i => exact ih (A * B i.succ) v
      | weight w tr =>
        simp only [List.map_cons, succLetter, planar]
        let e : Fin (v.map succLetter).length ≃ Fin v.length := finCongr (by simp)
        refine Fintype.sum_equiv e _ _ ?_
        intro j
        have hj : (v.map succLetter).get j = succLetter (v.get (e j)) := by
          simp [e, List.get_eq_getElem, finCongr]
        rw [hj, ← List.map_take, ← List.map_drop, ih, ih]
        apply congrArg (fun b : Bool => if b then
          planar (fun i => B i.succ) t 1 (v.take j.val) *
            planar (fun i => B i.succ) t A (v.drop (j.val + 1)) else 0)
        cases v.get (e j) with
        | external _ => rfl
        | weight i tag =>
          change decide (w.succ = i.succ ∧ tr ≠ tag) = decide (w = i ∧ tr ≠ tag)
          simp only [Fin.succ_inj]

/-- The faces cut out by one colour contain either only gates or powers of the remaining Gram word. -/
theorem planar_gram_faces (s n k : ℕ) (hn : 0 < n) (hk : 0 < k) (d : Fin (s + 1) → Fin n → ℝ) :
    let a := fun r : ℕ => (∑ i, (d 0 i) ^ (2 * r)) / n
    let b := fun r => planarTrace (gramWord s r) (fun j => Matrix.diagonal (d j.succ))
    planarTrace (gramWord (s + 1) k) (fun j => Matrix.diagonal (d j)) =
      ∑ π ∈ noncrossingPerms k,
        (π.partition.parts.map b).prod * ((π⁻¹ * finRotate k).partition.parts.map a).prod := by
  dsimp only
  have hgate (r : ℕ) : normalizedTrace ((Matrix.diagonal (d 0)) ^ (2 * r)) =
      (∑ i, (d 0 i) ^ (2 * r)) / n := by
    simp only [normalizedTrace, Matrix.diagonal_pow, Matrix.trace_diagonal, Pi.pow_apply]
  have hinner (r : ℕ) :
      planarTrace (List.replicate r ((gramWord s 1).map succLetter)).flatten
          (fun j => Matrix.diagonal (d j)) =
        planarTrace (gramWord s r) (fun j => Matrix.diagonal (d j.succ)) := by
    have hword : (gramWord s r).map succLetter =
        (List.replicate r ((gramWord s 1).map succLetter)).flatten := by
      simp [gramWord]
    rw [← hword]
    simp only [planarTrace, List.length_map, planar_succLetter]
  simp_rw [← hgate, ← hinner]
  cases k with
  | zero => exact (Nat.lt_irrefl 0 hk).elim
  | succ k =>
    rw [gramWord_succ_succ]
    conv_lhs => simp only [planarTrace, List.length_cons, planar, one_mul]
    sorry

/-- At positive width the empty boundary carries unit mass. -/
private theorem normalizedTrace_one_of_pos {n : ℕ} (hn : 0 < n) :
    normalizedTrace (1 : Square n) = 1 := by
  rw [normalizedTrace, Matrix.trace_one, Fintype.card_fin]
  exact div_self (Nat.cast_ne_zero.mpr hn.ne')

/-- Contraction of the outermost Gaussian colour separates the two population traces [J:46–57]. -/
theorem planar_gram_peel (s n k : ℕ) (hn : 0 < n) (d : Fin (s + 1) → Fin n → ℝ) :
    planarTrace (gramWord (s + 1) k) (fun j => Matrix.diagonal (d j)) =
      freeWishart (fun r => (∑ i, (d 0 i) ^ (2 * r)) / n)
        (fun r => planarTrace (gramWord s r) (fun j => Matrix.diagonal (d j.succ))) k := by
  classical
  by_cases hk : k = 0
  · subst k
    exact normalizedTrace_one_of_pos hn
  · have hpos := Nat.pos_of_ne_zero hk
    simpa only [noncrossingPerms, Finset.sum_filter, noncrossing_iff_cycle_count hpos,
      freeWishart, if_neg hk] using planar_gram_faces s n k hn hpos d

/-- Exact planar evaluation only uses single-layer gate moments [J:52–57 corrected]. -/
theorem planar_gram_moments (s n k : ℕ) (hn : 0 < n) (d : Fin s → Fin n → ℝ) :
    planarTrace (gramWord s k) (fun j => Matrix.diagonal (d j)) =
      productMoments (fun j r => (∑ i, (d j i) ^ (2 * r)) / n) k := by
  induction s generalizing k with
  | zero =>
    have hword : gramWord 0 k = [] := by simp [gramWord, bodyWord]
    rw [hword]
    exact normalizedTrace_one_of_pos hn
  | succ s ih =>
    rw [planar_gram_peel s n k hn d]
    have htail :
        (fun r => planarTrace (gramWord s r) (fun j => Matrix.diagonal (d j.succ))) =
          productMoments (fun (j : Fin s) r => (∑ i, (d j.succ i) ^ (2 * r)) / n) := by
      funext r
      exact ih r (fun j => d j.succ)
    simpa only [productMoments, List.ofFn_succ, List.foldr_cons] using
      congrArg (fun b => freeWishart (fun r => (∑ i, (d 0 i) ^ (2 * r)) / n) b k) htail

end TensorEngine.TPCor.RMT
