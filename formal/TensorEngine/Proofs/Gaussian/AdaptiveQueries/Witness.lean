import TensorEngine.Proofs.Gaussian.AdaptiveQueries.Matrix

open MeasureTheory ProbabilityTheory
open scoped TensorEngine.Gaussian.AdaptiveQueries Matrix

noncomputable section

namespace TensorEngine.Gaussian.AdaptiveQueries.Witness

private abbrev I := Fin 4
private abbrev History (k : ℕ) := Fin (k * matrixWidth I I) → ℝ

private def slot {k : ℕ} (i : Fin k) (j : I ⊕ I) : Fin (k * matrixWidth I I) :=
  finProdFinEquiv (i, Fintype.equivFin (I ⊕ I) j)

private def e (i : I) : I → ℝ := Pi.single i 1

private def read (i : ℕ) (j : I ⊕ I) {k : ℕ} (s : History k) : ℝ :=
  if hi : i < k then s (slot ⟨i,hi⟩ j) else 0

private lemma measurable_read (i : ℕ) (j : I ⊕ I) (k : ℕ) :
    Measurable (read i j : History k → ℝ) := by
  by_cases hi : i < k
  · have he : (read i j : History k → ℝ) = fun s => s (slot ⟨i,hi⟩ j) :=
      funext fun _ => dite_eq_left hi
    rw [he]
    exact measurable_pi_apply _
  · have he : (read i j : History k → ℝ) = fun _ => 0 :=
      funext fun _ => dite_eq_right hi
    rw [he]
    exact measurable_const

private def queries : MatrixQueries I I Unit where
  forward k p := if k = 0 then True else if k = 2 then 0 < read 0 (.inl 0) p.2 else False
  measurable_forward k := by
    by_cases h0 : k = 0
    · simp [h0]
    by_cases h2 : k = 2
    · simp only [ite_eq_right h0, ite_eq_left h2]
      exact measurableSet_lt measurable_const ((measurable_read 0 (.inl 0) k).comp measurable_snd)
    · simp [h0, h2]
  rightInput k p := if k = 0 then e 0 else e 1 + read 1 (.inr 2) p.2 • e 2
  leftInput k p := if k = 1 then e 0 + read 0 (.inl 0) p.2 • e 1 else e 2
  measurable_rightInput k := by
    by_cases h : k = 0
    · simp only [ite_eq_left h]
      exact measurable_const
    · simp only [ite_eq_right h]
      exact measurable_const.add (((measurable_read 1 (.inr 2) k).comp measurable_snd).smul measurable_const)
  measurable_leftInput k := by
    by_cases h : k = 1
    · simp only [ite_eq_left h]
      exact measurable_const.add (((measurable_read 0 (.inl 0) k).comp measurable_snd).smul measurable_const)
    · simp only [ite_eq_right h]
      exact measurable_const

private lemma first (W : Matrix I I ℝ) (j : I) :
    queries.transcript () 3 W (slot 0 (.inl j)) = Ops.linear 1 W (e 0) j := by
  simpa [slot, queries, MatrixQueries.u] using queries.transcript_apply_ops () 3 W 0 (.inl j)

private lemma second (W : Matrix I I ℝ) (j : I) :
    queries.transcript () 3 W (slot 1 (.inr j)) =
      Ops.linearT 1 W (e 0 + Ops.linear 1 W (e 0) 0 • e 1) j := by
  have hy : read 0 (.inl 0) (MatrixQueries.past (queries.transcript () 3 W) 1) =
      Ops.linear 1 W (e 0) 0 := first W 0
  have hv (p : History 1) : queries.v 1 ((),p) = e 0 + read 0 (.inl 0) p • e 1 := by
    simp [queries, MatrixQueries.v]
  rw [slot, queries.transcript_apply_ops]
  change Ops.linearT 1 W (queries.v 1 ((), MatrixQueries.past (queries.transcript () 3 W) 1)) j = _
  rw [hv, hy]

/-- The third block takes either orientation using the realised earlier products. -/
theorem interleaved_posterior :
    (∀ (W : Matrix I I ℝ) (j : I),
      queries.transcript () 3 W (slot 0 (.inl j)) = Ops.linear 1 W (e 0) j ∧
      queries.transcript () 3 W (slot 1 (.inr j)) =
        Ops.linearT 1 W (e 0 + Ops.linear 1 W (e 0) 0 • e 1) j) ∧
    (∀ (W : Matrix I I ℝ) (j : I ⊕ I),
      let y := Ops.linear 1 W (e 0)
      let z := Ops.linearT 1 W (e 0 + y 0 • e 1)
      let s := queries.transcript () 3 W
      s (slot 2 j) = if 0 < y 0 then
        Sum.elim (Ops.linear 1 W (e 1 + z 2 • e 2)) 0 j
      else Sum.elim 0 (Ops.linearT 1 W (e 2)) j) ∧
    (∀ᵐ h ∂(matrixLaw I I).map (queries.transcript () 3),
      condDistrib id (queries.transcript () 3) (matrixLaw I I) h =
        (matrixLaw I I).map fun Z => queries.knownPart () h +
          (1 - queries.outputProjection () h) * Z * (1 - queries.inputProjection () h)) := by
  refine ⟨fun W j => ⟨first W j, second W j⟩, ?_, adaptive_matrix_gaussian queries () 3⟩
  intro W j
  dsimp only
  have hy : read 0 (.inl 0) (MatrixQueries.past (queries.transcript () 3 W) 2) =
      Ops.linear 1 W (e 0) 0 := first W 0
  have hz : read 1 (.inr 2) (MatrixQueries.past (queries.transcript () 3 W) 2) =
      Ops.linearT 1 W (e 0 + Ops.linear 1 W (e 0) 0 • e 1) 2 := second W 2
  have hzeroU : Ops.linear 1 W (0 : I → ℝ) = 0 := by
    funext i
    have he := Ops.linear_apply (1 : ℝ) (fun a b => W a b) (0 : I → ℝ) i
    exact he.trans (by simp)
  have hzeroV : Ops.linearT 1 W (0 : I → ℝ) = 0 := by
    funext j
    have he := Ops.linearT_apply (1 : ℝ) (fun a b => W a b) (0 : I → ℝ) j
    exact he.trans (by simp)
  have hu (p : History 2) : queries.u 2 ((),p) =
      if 0 < read 0 (.inl 0) p then e 1 + read 1 (.inr 2) p • e 2 else 0 := by
    simp [queries, MatrixQueries.u]
  have hv (p : History 2) : queries.v 2 ((),p) =
      if 0 < read 0 (.inl 0) p then 0 else e 2 := by
    simp [queries, MatrixQueries.v]
  rw [slot, queries.transcript_apply_ops]
  let p : History 2 := MatrixQueries.past (queries.transcript () 3 W) 2
  let w : I → I → ℝ := fun i j => W i j
  let y := Ops.linear 1 w (e 0)
  let z := Ops.linearT 1 w (e 0 + y 0 • e 1)
  change Sum.elim (Ops.linear 1 w (queries.u 2 ((),p))) (Ops.linearT 1 w (queries.v 2 ((),p))) j =
    if 0 < y 0 then Sum.elim (Ops.linear 1 w (e 1 + z 2 • e 2)) 0 j
    else Sum.elim 0 (Ops.linearT 1 w (e 2)) j
  change read 0 (.inl 0) p = y 0 at hy
  change read 1 (.inr 2) p = z 2 at hz
  change Ops.linear 1 w (0 : I → ℝ) = 0 at hzeroU
  change Ops.linearT 1 w (0 : I → ℝ) = 0 at hzeroV
  rw [hu p, hv p, hy, hz]
  split_ifs <;> cases j <;> simp [hzeroU, hzeroV]


end TensorEngine.Gaussian.AdaptiveQueries.Witness
