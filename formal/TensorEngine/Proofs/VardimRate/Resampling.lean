import TensorEngine.Proofs.Programs.ClipMom.Seed
import TensorEngine.Proofs.StableDegree.Moments.GVar
import TensorEngine.Proofs.VardimRate.Defs
import TensorEngine.Proofs.VardimReal.RealRowLip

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
  let N : C → ℕ := fun _ => outerWidth n
  -- At constant width, only the packaging of the matrix indices changes.
  let e : Idx S.M (outerWidth n) ≃ WIdx S N := (Equiv.sigmaEquivProd _ _).symm
  have he : (MeasurableEquiv.piCongrLeft (fun _ : WIdx S N => ℝ) e :
      (Idx S.M (outerWidth n) → ℝ) → WIdx S N → ℝ) = fun W a => W (a.1, a.2) := by
    funext W a
    obtain ⟨w, ij⟩ := a
    exact MeasurableEquiv.piCongrLeft_apply_apply (β := fun _ : WIdx S N => ℝ) e W (w, ij)
  have hreindex := measurePreserving_piCongrLeft
    (fun _ : WIdx S N => ProbabilityTheory.gaussianReal 0 1) e
  rw [he] at hreindex
  -- Restrict each relabelled square block to its target and source widths.
  have hN : ∀ c, n c ≤ N c := fun c => Finset.le_sup (mem_univ c)
  exact ((crop_measurePreserving S (n := n) (N := N) hN).comp hreindex).map_eq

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

theorem crop_execution {T k : ℕ} {L : ℝ} {p : ℕ} (P : PLProgram S T L p)
    (hf : S.Forward T) (hk : k ≤ T) (n : C → ℕ) (hn : ∀ c, 0 < n c)
    (W : Idx S.M (outerWidth n) → ℝ) :
    cropHistory S n (GenX.gvarsT S.mat (fun _ => false) (paddedInput S T n) (outerWidth n) k W) =
      execute S n (cropWeights S n W) k := by
  sorry

/-- The first k innovation columns of a single experiment at horizon T. -/
def prefixRows {T : ℕ} (k : ℕ) {n : C → ℕ} (E : Seeds n T) : Seeds n k :=
  fun i t => eg (E i) t

def resampled (n : C → ℕ) (T k : ℕ) (E : Seeds n T) : Seeds n k :=
  GenX.resGen S.mat (fun _ => false) (paddedInput S T n) k (prefixRows (n := n) k E)

private lemma measurable_paddedInput {T : ℕ} {L : ℝ} {p : ℕ} (P : PLProgram S T L p)
    (n : C → ℕ) : GenX.Meas (paddedInput S T n) := by
  intro q a
  -- The horizon cutoff makes every row gate measurable, including those after the program.
  have hgate : Measurable (rowGate S T a) := by
    unfold rowGate
    by_cases ha : a < T
    · simpa only [if_pos ha] using (S.rowInput_pseudoLipschitz P ha a).continuous.measurable
    · simp only [if_neg ha]
      exact measurable_const
  refine measurable_pi_iff.2 fun i => ?_
  by_cases hi : i.val < n (S.inputClass a)
  · simp only [paddedInput, if_pos hi]
    exact (hgate.comp (measurable_pi_apply i)).const_mul _
  · simp only [paddedInput, if_neg hi]
    exact measurable_const

/-- P72 Lemma 6, (21) specialized to forward queries, including singular empirical histories. -/
theorem resampled_law {T k : ℕ} {L : ℝ} {p : ℕ} (P : PLProgram S T L p)
    (hf : S.Forward T) (hk : k ≤ T) (n : C → ℕ) (hn : ∀ c, 0 < n c) :
    (law S n).map (fun W => execute S n W k) =
      (Limits.weightLaw (outerWidth n) T).map (fun E => cropHistory S n (resampled S n T k E)) := by
  let q := outerWidth n
  let X : GenX.InMap := paddedInput S T n
  let g := GenX.gvarsT S.mat (fun _ => false) X q k
  let r := GenX.resGen S.mat (fun _ => false) X (n := q) k
  have hX : GenX.Meas X := measurable_paddedInput S P n
  have hg : Measurable g := ClipMom.measurable_gvarsT (mat := S.mat) (tr := fun _ => false) hX k
  have hr : Measurable r := GenX.measurable_resGen S.mat (fun _ => false) X hX k
  have hw : Measurable (cropWeights S n) := measurable_pi_iff.2 fun _ => measurable_pi_apply _
  have hexec : Measurable (fun W => execute S n W k) :=
    measurable_pi_iff.2 fun t => measurable_pi_iff.2 fun i =>
      (continuous_execute S n P.momentFree (fun a ha => (P.pl a ha).continuous) k hk t i).measurable
  have hc : Measurable (cropHistory S n (k := k)) := by
    refine measurable_pi_iff.2 fun t => measurable_pi_iff.2 fun i => ?_
    by_cases hi : i < n (S.outputClass t)
    · simp only [cropHistory, dif_pos hi]
      exact (measurable_pi_apply t).comp (measurable_pi_apply (rowIndex n (S.outputClass t) ⟨i, hi⟩))
    · simp only [cropHistory, dif_neg hi]
      exact measurable_const
  -- Every requested innovation column lies inside the horizon, so eg reads that column.
  have hprefix : prefixRows (T := T) (n := n) k = StableDeg.firstCols (n := q) hk := by
    funext E i t
    exact eg_of_lt (E i) (Fin.castLE hk t)
  change (law S n).map (fun W => execute S n W k) =
    (Limits.weightLaw q T).map ((cropHistory S n ∘ r) ∘ prefixRows (n := n) k)
  calc
    _ = (matsLaw S.M q).map ((fun W => execute S n W k) ∘ cropWeights S n) := by
      rw [← cropWeights_law S n, Measure.map_map hexec hw]
    -- Cropping commutes with executing the forward prefix on each square seed.
    _ = ((matsLaw S.M q).map g).map (cropHistory S n) := by
      rw [Measure.map_map hc hg]
      exact congrArg (fun f => (matsLaw S.M q).map f)
        (funext fun W => (crop_execution S P hf hk n hn W).symm)
    -- Apply exact square resampling before discarding the padded history coordinates.
    _ = ((Limits.weightLaw q k).map r).map (cropHistory S n) :=
      congrArg (Measure.map (cropHistory S n (k := k)))
        (GenX.resampleGen_law S.mat (fun _ => false) X hX (n := q) k)
    _ = (Limits.weightLaw q k).map (cropHistory S n ∘ r) := Measure.map_map hc hr
    -- The first k columns of the horizon-T array have exactly the width-q, length-k law.
    _ = _ := by
      rw [hprefix, ← Measure.map_map (hc.comp hr) (StableDeg.measurable_firstCols hk),
        StableDeg.weightLaw_map_firstCols]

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
