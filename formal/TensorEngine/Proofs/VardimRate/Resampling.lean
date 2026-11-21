import TensorEngine.Proofs.Programs.General.X.LawG
import TensorEngine.Proofs.VardimPL.Defs
import TensorEngine.Proofs.VardimRate.Defs
import TensorEngine.Proofs.VardimReal.RealRecursion

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.VardimReal.Forward

open Programs

variable {C : Type} [Fintype C]

def outerWidth (n : C → ℕ) : ℕ := univ.sup n

def rowIndex (n : C → ℕ) (c : C) (i : Fin (n c)) : Fin (outerWidth n) :=
  Fin.castLE (Finset.le_sup (Finset.mem_univ c)) i

abbrev Seeds (n : C → ℕ) (T : ℕ) := Fin (outerWidth n) → Fin T → ℝ

variable (S : Spec C)

/-- Extract the actual rectangular arrays from independent square Gaussian matrices. -/
def cropWeights (n : C → ℕ) (W : Idx S.M (outerWidth n) → ℝ) : WIdx S n → ℝ :=
  crop S (N := fun _ => outerWidth n) (fun c => Finset.le_sup (mem_univ c)) (fun a => W (a.1, a.2))

theorem cropWeights_law (n : C → ℕ) :
    (matsLaw S.M (outerWidth n)).map (cropWeights S n) = law S n := by
  sorry

variable [DecidableEq C]

/-- Discard the auxiliary coordinates before exposing any history to the rectangular program. -/
def cropHistory (n : C → ℕ) {k : ℕ} (G : Seeds n k) (t : Fin k) (i : ℕ) : ℝ :=
  if hi : i < n (S.outputClass t) then G (rowIndex n _ ⟨i, hi⟩) t else 0

/-- The ordinary forward input on an unmasked square row, extended by zero after the horizon. -/
def rowGate (T k : ℕ) (u : Fin k → ℝ) : ℝ :=
  if k < T then S.rowInput u k else 0

/-- Padding the query preserves its source-normalized inner products within each matrix. -/
def paddedInput (T : ℕ) (n : C → ℕ) : GenX.InMap :=
  fun {q} k G i => if i.val < n (S.inputClass k) then
    (Real.sqrt q / Real.sqrt (n (S.inputClass k))) * rowGate S T k (G i) else 0

private theorem xin_paddedInput {T k : ℕ} {L : ℝ} {p : ℕ} (P : PLProgram S T L p)
    (hk : k < T) (n : C → ℕ) (G : Seeds n k) (j : Fin (outerWidth n)) :
    GenX.xin (paddedInput S T n) G k j =
      if j.val < n (S.inputClass k) then
        scale (n (S.inputClass k)) (outerWidth n) * input S n (cropHistory S n G) j else 0 := by
  simp only [GenX.xin, dite_eq_left le_rfl, Fin.castLE_refl, paddedInput]
  by_cases hj : j.val < n (S.inputClass k)
  · simp only [if_pos hj, rowGate, if_pos hk, scale, Real.sqrt_div (Nat.cast_nonneg _),
      input, Spec.rowInput]
    -- Moment freedom lets the rectangular query use the square query's zero moment vector.
    rw [P.momentFree k hk (fun b => moments S n (cropHistory S n G) b) 0]
    apply congrArg (fun u => (Real.sqrt (outerWidth n) / Real.sqrt (n (S.inputClass k))) *
      (S.σ k * S.φ k 0 u))
    funext t
    rw [dif_pos t.isLt]
    -- A matching history column contains row j because its width is the input width.
    by_cases hc : S.outputClass t = S.inputClass k
    · have ht : j.val < n (S.outputClass t) := by simpa only [hc] using hj
      simp only [history, if_pos hc, cropHistory, dif_pos ht, rowIndex]
    · simp only [history, if_neg hc]
  · simp only [if_neg hj]

private theorem crop_linear {T k : ℕ} {L : ℝ} {p : ℕ} (P : PLProgram S T L p)
    (hk : k < T) (htr : S.tr k = false) (n : C → ℕ) (hn : ∀ c, 0 < n c)
    (W : Idx S.M (outerWidth n) → ℝ) (G : Seeds n k) (i : Fin (n (S.target (S.mat k)))) :
    Ops.linear (1 / Real.sqrt (outerWidth n)) (blk W (S.mat k))
        (GenX.xin (paddedInput S T n) G k) (rowIndex n (S.target (S.mat k)) i) =
      Ops.linear (factor S n (S.mat k)) (matrix S (cropWeights S n W) (S.mat k))
        (fun j => input S n (cropHistory S n G) j) i := by
  let c := S.source (S.mat k)
  let q := outerWidth n
  let a := blk W (S.mat k) (rowIndex n (S.target (S.mat k)) i)
  let x := input S n (cropHistory S n G)
  have hc : S.inputClass k = c := by simp [Spec.inputClass, htr, c]
  have hle : n c ≤ q := Finset.le_sup (mem_univ c)
  have hscale : scale (n c) q * (1 / Real.sqrt q) = factor S n (S.mat k) :=
    (factor_ratio (small := n c) ((hn c).trans_le hle)).symm
  -- Only the source columns survive, and their weights are the entries of the cropped matrix.
  simp only [Ops.linear_apply, xin_paddedInput S P hk n G, hc, mul_ite, mul_zero]
  change (∑ j : Fin q, if j.val < n c then a j * (scale (n c) q * x j) else 0) *
      (1 / Real.sqrt q) = (∑ j : Fin (n c), a (Fin.castLE hle j) * x j) * factor S n (S.mat k)
  rw [sum_pad hle (fun j => a j * (scale (n c) q * x j))]
  -- Pull the common multiplier out of the sum and cancel the square normalization.
  calc
    _ = (scale (n c) q * ∑ j : Fin (n c), a (Fin.castLE hle j) * x j) * (1 / Real.sqrt q) := by
      rw [Finset.mul_sum]
      apply congrArg (fun z : ℝ => z * (1 / Real.sqrt q))
      exact Finset.sum_congr rfl fun j _ => mul_left_comm _ _ _
    _ = _ := by
      rw [← hscale]
      ring

theorem crop_execution {T k : ℕ} {L : ℝ} {p : ℕ} (P : PLProgram S T L p)
    (hf : S.Forward T) (hk : k ≤ T) (n : C → ℕ) (hn : ∀ c, 0 < n c)
    (W : Idx S.M (outerWidth n) → ℝ) :
    cropHistory S n (GenX.gvarsT S.mat (fun _ => false) (paddedInput S T n) (outerWidth n) k W) =
      execute S n (cropWeights S n W) k := by
  induction k with
  | zero => exact funext fun t => t.elim0
  | succ k ih =>
    have hlt : k < T := hk
    have htr := hf k hlt
    let G := GenX.gvarsT S.mat (fun _ => false) (paddedInput S T n) (outerWidth n) k W
    have hG : cropHistory S n G = execute S n (cropWeights S n W) k := ih (Nat.le_of_succ_le hk)
    funext t
    refine Fin.lastCases ?_ (fun s => ?_) t
    · rw [execute, Fin.snoc_last, ← hG]
      let y := Ops.linear (1 / Real.sqrt (outerWidth n)) (blk W (S.mat k))
        (GenX.xin (paddedInput S T n) G k)
      have hout : S.outputClass k = S.target (S.mat k) := by simp [Spec.outputClass, htr]
      -- Both histories extend the new target vector by zero on natural coordinates.
      calc
        _ = eg (fun i : Fin (n (S.outputClass k)) => y (rowIndex n (S.outputClass k) i)) := by
          funext i
          by_cases hi : i < n (S.outputClass k)
          · simp only [cropHistory, Fin.val_last, eg, dif_pos hi, GenX.gvarsT, Fin.snoc_last,
              Bool.false_eq_true, ite_false, y, G]
          · simp only [cropHistory, Fin.val_last, eg, dif_neg hi]
        _ = _ := by
          rw [hout]
          simp only [next, htr, Bool.false_eq_true, ite_false]
          apply congrArg (fun v : Fin (n (S.target (S.mat k))) → ℝ => eg v)
          exact funext fun i => crop_linear S P hlt htr n hn W G i
    · rw [execute, Fin.snoc_castSucc]
      refine Eq.trans ?_ (congrFun hG s)
      funext i
      by_cases hi : i < n (S.outputClass s)
      · simp only [cropHistory, Fin.val_castSucc, dif_pos hi, GenX.gvarsT, Fin.snoc_castSucc, G]
      · simp only [cropHistory, Fin.val_castSucc, dif_neg hi]

#print axioms crop_execution

/-- The first k innovation columns of a single experiment at horizon T. -/
def prefixRows {T : ℕ} (k : ℕ) {n : C → ℕ} (E : Seeds n T) : Seeds n k :=
  fun i t => eg (E i) t

def resampled (n : C → ℕ) (T k : ℕ) (E : Seeds n T) : Seeds n k :=
  GenX.resGen S.mat (fun _ => false) (paddedInput S T n) k (prefixRows (n := n) k E)

/-- P72 Lemma 6, (21) specialized to forward queries, including singular empirical histories. -/
theorem resampled_law {T k : ℕ} {L : ℝ} {p : ℕ} (P : PLProgram S T L p)
    (hf : S.Forward T) (hk : k ≤ T) (n : C → ℕ) (hn : ∀ c, 0 < n c) :
    (law S n).map (fun W => execute S n W k) =
      (Limits.weightLaw (outerWidth n) T).map (fun E => cropHistory S n (resampled S n T k E)) := by
  sorry

def sampleGram (n : C → ℕ) (T k : ℕ) (E : Seeds n T) : ℕ → ℕ → ℝ :=
  GenX.empGram (paddedInput S T n) (resampled S n T k E)

def sampleFactor (n : C → ℕ) (T k : ℕ) (E : Seeds n T) (a b : Fin k) : ℝ :=
  cholRec S.mat (sampleGram S n T k E) a b

/-- P72 (22) in orthogonal innovation coordinates, before cropping the output class. -/
theorem resampled_row (n : C → ℕ) {T k : ℕ} (hk : k ≤ T) (E : Seeds n T)
    (i : Fin (outerWidth n)) :
    resampled S n T k E i = mv (sampleFactor S n T k E) (prefixRows (n := n) k E i) := by
  sorry

/-- Cholesky coordinates for the ratio-free reference Gaussian. -/
abbrev refFactor (T k : ℕ) := limStage S.mat (fun _ => 1) (rowGate S T) k

abbrev refGram (T k : ℕ) := limGram (fun _ => 1) (rowGate S T) (refFactor S T k)

def classTest {k : ℕ} (c : C) (ψ : (Fin k → ℝ) → ℝ) (u : Fin k → ℝ) : ℝ :=
  ψ (fun t => if S.outputClass t = c then u t else 0)

def referenceMean {T : ℕ} (c : C) (ψ : (Fin T → ℝ) → ℝ) : ℝ :=
  ∫ ξ, classTest S c ψ (mv (refFactor S T T) ξ) ∂stdPi T

end TensorEngine.VardimReal.Forward
