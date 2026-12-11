-- owner: S-G5rf
import TensorEngine.Proofs.RankFree.AdmissionDefs

open MeasureTheory
open scoped ENNReal Classical

noncomputable section

namespace TensorEngine.Programs.RankFree

open StableDeg (mom)

variable {M K L : ℕ} (P : Program M K L)

/-- Prefix execution on the independent innovation array. -/
abbrev Program.resRows (k n : ℕ) (E : Fin n → Row k) :=
  GenX.resGen P.mat P.tr P.input k E

/-- Masked answer on the resampled space. -/
abbrev Program.resAnswer {k n : ℕ} (E : Fin n → Row k) (t : ℕ) :=
  GenX.colOf (GenX.ansS P.mat P.tr P.input k E) t

/-- Normalized empirical residual direction in the resampled execution. -/
abbrev Program.resDir {k n : ℕ} (E : Fin n → Row k) (t : ℕ) :=
  gsDir (cls P.mat P.tr) (GenX.xin P.input (P.resRows k n E)) t

/-- Empirical pivot at a resampled use. -/
abbrev Program.resPivot {k n : ℕ} (E : Fin n → Row k) (t : ℕ) :=
  gsNrm (cls P.mat P.tr) (GenX.xin P.input (P.resRows k n E)) t

/-- The part of G_t left after subtracting its own innovation. -/
def Program.checkColumn {k n : ℕ} (t : ℕ) (E : Fin n → Row k) : Row n :=
  GenX.colOf (P.resRows k n E) t - P.resPivot E t • P.resAnswer E t

/-- The gate evaluated on a row with the innovation at t removed; only read scalars matter. -/
def Program.checkInput {k n : ℕ} {t : ℕ} (ht : t < k) (E : Fin n → Row k) : Row n :=
  fun i => P.φ k (Function.update (P.resRows k n E i) ⟨t, ht⟩ (P.checkColumn t E i),
    fun l => if reads (P.φ k) l true then P.emp (P.resRows k n E) l else 0)

/-- Borel function of the array with column t deleted, expressed by invariance under its replacement. -/
def OmitsColumn {k n : ℕ} {α : Type*} [MeasurableSpace α] (t : ℕ) (f : (Fin n → Row k) → α) : Prop :=
  Measurable f ∧ ∀ E E' : Fin n → Row k, (∀ (i : Fin n) (j : Fin k), (j : ℕ) ≠ t → E i j = E' i j) → f E = f E'

/-- A fixed ceiling on the resampled space. -/
def ResBdd {k : ℕ} (Y : ∀ n, (Fin n → Row k) → ℝ) : Prop :=
  ∃ T : ℝ, Rate.FastRate fun n => Limits.weightLaw n k {E | T < Y n E}

end TensorEngine.Programs.RankFree
