/- The square moment-free NETSOR⊤ program `Programs.gvarsT` is the one-class VarDim program `VardimReal.execute` of
   `uSpec` at width n: `toIdx` carries the seed law onto `matsLaw` (`toIdx_measurePreserving`) and the executed
   histories onto the rows (`history_execute`). Through it the program inherits the VarDim L^r theorem
   (`netsor_master_vardim_real_pl`) and the evaluator's coordinate equivariance (`execute_permute`). -/
import TensorEngine.Proofs.VardimReal.Coupled
import TensorEngine.Proofs.Programs.Transpose.ResampleTLaw

open MeasureTheory ProbabilityTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.ProgramsModes

open VardimReal Programs

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ)

/-- The square program as a one-class spec (moments unused). -/
def uSpec : Spec Unit where
  M := M
  source := fun _ => ()
  target := fun _ => ()
  mat := mat
  tr := tr
  σ := σ
  φ := fun k _ u => φ k u
  ψ := fun _ _ _ => 0
  momentClass := fun _ => ()

/-- The constant width profile. -/
abbrev wd (n : ℕ) : Unit → ℕ := fun _ => n

/-- The seed of the one-class spec, read as M square matrices. -/
def toIdx (n : ℕ) (W : WIdx (uSpec mat tr σ φ) (wd n) → ℝ) : Idx M n → ℝ := fun x => W ⟨x.1, x.2.1, x.2.2⟩

/-- The index equivalence behind `toIdx`. -/
def idxEquiv (n : ℕ) : WIdx (uSpec mat tr σ φ) (wd n) ≃ Idx M n where
  toFun x := (x.1, x.2.1, x.2.2)
  invFun x := ⟨x.1, x.2.1, x.2.2⟩
  left_inv := fun _ => rfl
  right_inv := fun _ => rfl

theorem toIdx_eq (n : ℕ) : (MeasurableEquiv.piCongrLeft (fun _ : Idx M n => ℝ) (idxEquiv mat tr σ φ n) :
    (WIdx (uSpec mat tr σ φ) (wd n) → ℝ) → (Idx M n → ℝ)) = toIdx mat tr σ φ n := by
  funext W x
  have h := MeasurableEquiv.piCongrLeft_apply_apply
    (β := fun _ : Idx M n => ℝ) (idxEquiv mat tr σ φ n) W ((idxEquiv mat tr σ φ n).symm x)
  rw [Equiv.apply_symm_apply] at h
  exact h

theorem toIdx_measurableEmbedding (n : ℕ) : MeasurableEmbedding (toIdx mat tr σ φ n) :=
  toIdx_eq mat tr σ φ n ▸ MeasurableEquiv.measurableEmbedding _

theorem toIdx_measurePreserving (n : ℕ) :
    MeasurePreserving (toIdx mat tr σ φ n) (law (uSpec mat tr σ φ) (wd n)) (matsLaw M n) := by
  simpa only [toIdx_eq, law, matsLaw] using
    measurePreserving_piCongrLeft (fun _ : Idx M n => gaussianReal 0 1) (idxEquiv mat tr σ φ n)

/-- The executed coordinates are the program's. -/
theorem execute_eq (n : ℕ) (W : WIdx (uSpec mat tr σ φ) (wd n) → ℝ) :
    ∀ k (t : Fin k) (i : Fin n), execute (uSpec mat tr σ φ) (wd n) W k t i =
      gvarsT mat tr σ φ n k (toIdx mat tr σ φ n W) i t := by
  intro k
  induction k with
  | zero => exact fun t => t.elim0
  | succ k ih =>
    intro t i
    refine Fin.lastCases ?_ (fun s => ?_) t
    · simp only [execute, Fin.snoc_last, next, gvarsT]
      have hin : ∀ j : Fin n, input (uSpec mat tr σ φ) (wd n) (execute (uSpec mat tr σ φ) (wd n) W k) j
          = σ k * φ k (gvarsT mat tr σ φ n k (toIdx mat tr σ φ n W) j) := by
        intro j
        have hj : history (uSpec mat tr σ φ) ((uSpec mat tr σ φ).inputClass k)
            (execute (uSpec mat tr σ φ) (wd n) W k) j = gvarsT mat tr σ φ n k (toIdx mat tr σ φ n W) j := by
          funext s
          simp only [history, ite_true, ih]
        simp only [input, hj]
        rfl
      by_cases htr : tr k
      · have : (uSpec mat tr σ φ).tr k = true := htr
        simp only [this, ite_true, htr, Programs.eg, i.isLt, dite_true, Ops.linearT_apply]
        simp only [Fin.eta, matrix, blk, toIdx]
        simp_rw [hin]
        rw [Finset.sum_mul, Finset.sum_mul]
        refine Finset.sum_congr rfl fun j _ => ?_
        change σ k * φ k _ * W ⟨mat k, j, i⟩ * (1 / √↑n) = _
        ring
      · have : (uSpec mat tr σ φ).tr k = false := by
          show tr k = false
          simpa using htr
        simp only [this, Bool.false_eq_true, ite_false, htr, Programs.eg, i.isLt, dite_true, Ops.linear_apply]
        simp only [Fin.eta, matrix, blk, toIdx]
        simp_rw [hin]
        rw [Finset.sum_mul, Finset.sum_mul]
        refine Finset.sum_congr rfl fun j _ => ?_
        change W ⟨mat k, i, j⟩ * (σ k * φ k _) * (1 / √↑n) = _
        ring
    · simp only [execute, Fin.snoc_castSucc, gvarsT, ih]

/-- Row i of the program is the executed history at coordinate i. -/
theorem history_execute (n K : ℕ) (W : WIdx (uSpec mat tr σ φ) (wd n) → ℝ) (i : Fin n) :
    history (uSpec mat tr σ φ) () (execute (uSpec mat tr σ φ) (wd n) W K) i =
      gvarsT mat tr σ φ n K (toIdx mat tr σ φ n W) i := by
  funext t
  simp only [history, ite_true, execute_eq]

/-- The class average of the one-class execution is the program's average. -/
theorem empiricalAverage_eq (n K : ℕ) (W : WIdx (uSpec mat tr σ φ) (wd n) → ℝ) (ψ : (Fin K → ℝ) → ℝ) :
    empiricalAverage (uSpec mat tr σ φ) (wd n) (execute (uSpec mat tr σ φ) (wd n) W K) () ψ =
      (∑ i, ψ (gvarsT mat tr σ φ n K (toIdx mat tr σ φ n W) i)) / n := by
  simp only [empiricalAverage, history_execute]

/-- Coordinate permutations act on the rows. -/
def permIdx {n : ℕ} (π : Equiv.Perm (Fin n)) (Ws : Idx M n → ℝ) : Idx M n → ℝ :=
  fun x => Ws (x.1, π x.2.1, π x.2.2)

/-- **Row equivariance**: permuting the coordinates of every matrix permutes the rows. -/
theorem gvarsT_permIdx {n : ℕ} (π : Equiv.Perm (Fin n)) (Ws : Idx M n → ℝ) (K : ℕ) (i : Fin n) :
    gvarsT mat tr σ φ n K (permIdx π Ws) i = gvarsT mat tr σ φ n K Ws (π i) := by
  set e := idxEquiv mat tr σ φ n
  set W : WIdx (uSpec mat tr σ φ) (wd n) → ℝ := fun x => Ws (e x)
  have hW : toIdx mat tr σ φ n W = Ws := rfl
  have hP : toIdx mat tr σ φ n (permuteWeights (uSpec mat tr σ φ) (fun _ => π) W) = permIdx π Ws := rfl
  rw [← hP, ← history_execute, execute_permute, ← hW, ← history_execute]
  funext t
  simp [history, permuteHistory, coordinateMap]

/-- **Row exchangeability**: the law of the rows is invariant under coordinate permutations. -/
theorem rows_exchangeable (hφ : ∀ k, Measurable (φ k)) {n : ℕ} (π : Equiv.Perm (Fin n)) (K : ℕ) :
    (matsLaw M n).map (fun Ws i => gvarsT mat tr σ φ n K Ws (π i)) =
      (matsLaw M n).map (gvarsT mat tr σ φ n K) := by
  have hp : MeasurePreserving (permIdx (M := M) π) (matsLaw M n) (matsLaw M n) := by
    have he : (MeasurableEquiv.piCongrLeft (fun _ : Idx M n => ℝ)
        ((Equiv.refl (Fin M)).prodCongr ((π.prodCongr π))).symm : (Idx M n → ℝ) → (Idx M n → ℝ)) =
        permIdx π := by
      funext Ws x
      have h := MeasurableEquiv.piCongrLeft_apply_apply (β := fun _ : Idx M n => ℝ)
        ((Equiv.refl (Fin M)).prodCongr ((π.prodCongr π))).symm Ws
          (((Equiv.refl (Fin M)).prodCongr ((π.prodCongr π))) x)
      rw [Equiv.symm_apply_apply] at h
      exact h
    simpa only [he, matsLaw] using measurePreserving_piCongrLeft (fun _ : Idx M n => gaussianReal 0 1)
      ((Equiv.refl (Fin M)).prodCongr ((π.prodCongr π))).symm
  have hm := measurable_gvarsT (mat := mat) (tr := tr) (σ := σ) hφ (n := n) K
  have he : (fun Ws i => gvarsT mat tr σ φ n K Ws (π i)) = gvarsT mat tr σ φ n K ∘ permIdx π := by
    funext Ws i
    exact (gvarsT_permIdx mat tr σ φ π Ws K i).symm
  rw [he, ← Measure.map_map hm hp.measurable, hp.map_eq]

end TensorEngine.ProgramsModes
