import TensorEngine.Proofs.Programs.OuterRate.Projection
import TensorEngine.Proofs.Programs.Univ.Witnesses

open MeasureTheory ProbabilityTheory
open scoped ContDiff

noncomputable section

namespace TensorEngine.Programs.OuterNG

open OuterAS

/-- Each standardized entry may have its own law, including across widths [TP4b:1073-1090]. -/
structure EntryLaws (M : ℕ) where
  law : (n : ℕ) → Idx M n → Measure ℝ
  std : ∀ n e, Univ.Std (law n e)
  moments : ∃ m : ℕ → ℝ, ∀ n e, Univ.InClass m (law n e)

/-- Independent random signs give an admissible non-Gaussian draw at every positive width. -/
def rademacherEntries (M : ℕ) : EntryLaws M where
  law _ _ := Univ.rademacher
  std _ _ := Univ.std_subG_rademacher.1
  moments := ⟨_, fun _ _ => Univ.inClass_of_std Univ.std_subG_rademacher.1
    Univ.std_subG_rademacher.2.integrable_abs_pow⟩

/-- Only the matrix factor changes in the primitive draw of Setup 2.6.4. -/
def drawLaw {M : ℕ} (E : EntryLaws M) (V n : ℕ) : Measure (PrimitiveDraw M V n) :=
  (Measure.pi fun _ : Fin n => stdPi V).prod (Univ.prodLaw (E.law n))

instance {M : ℕ} (E : EntryLaws M) (V n : ℕ) : IsProbabilityMeasure (drawLaw E V n) := by
  letI : ∀ e, IsProbabilityMeasure (E.law n e) := fun e => (E.std n e).prob
  unfold drawLaw
  infer_instance

/-- The fresh blocks encoding initial vectors have Gaussian entries even in a hybrid draw. -/
def encodedEntry {M : ℕ} (E : EntryLaws M) (V n : ℕ) (e : Idx ((M + 1) + V) n) : Measure ℝ :=
  if h : e.1.val < M then E.law n (⟨e.1.val, h⟩, e.2) else gaussianReal 0 1

abbrev readDraw {M V n : ℕ} (W : Idx ((M + 1) + V) n → ℝ) : PrimitiveDraw M V n :=
  (OuterRate.decodeVectorInput (M := M) (V := V) (d := 0) (W, 0)).1

/-- The orthonormal row read gives the initial-vector law and discards the dummy matrix. -/
private lemma gaussian_vector_read_preserving (V n : ℕ) :
    MeasurePreserving (IV.xiOf (M := 1) (d := V) (n := n)) (matsLaw (1 + V) n)
      (Measure.pi fun _ : Fin n => stdPi V) := by
  let lin := IV.splitLin (M := 1) (d := V) (n := n)
  have hlin : MeasurePreserving lin (matsLaw (1 + V) n) (stdG ((Fin n × Fin V) ⊕ Idx 1 n)) := by
    refine ⟨(LinearMap.continuous_of_finiteDimensional lin).measurable, ?_⟩
    rw [← stdG_idx]
    exact map_linear_orthonormal lin (IV.splitLin_orthonormal (M := 1) (d := V) (n := n))
  have hsplit : MeasurePreserving (IV.splitE (M := 1) (d := V) (n := n))
      (stdG ((Fin n × Fin V) ⊕ Idx 1 n)) (primitiveLaw 1 V n) :=
    ⟨IV.measurable_splitE, IV.map_splitE⟩
  exact (measurePreserving_fst (μ := Measure.pi fun _ : Fin n => stdPi V)
    (ν := matsLaw 1 n)).comp (hsplit.comp hlin)

theorem readDraw_preserving {M : ℕ} (E : EntryLaws M) (V n : ℕ) :
    MeasurePreserving (readDraw (M := M) (V := V) (n := n))
      (Univ.prodLaw (encodedEntry E V n)) (drawLaw E V n) := by
  letI : ∀ a, IsProbabilityMeasure (E.law n a) := fun a => (E.std n a).prob
  letI : ∀ a, IsProbabilityMeasure (encodedEntry E V n a) := by
    intro a
    unfold encodedEntry
    split <;> infer_instance
  let labels : Fin M ⊕ Fin (1 + V) ≃ Fin ((M + 1) + V) :=
    finSumFinEquiv.trans (finCongr (Nat.add_assoc M 1 V).symm)
  let e : Idx M n ⊕ Idx (1 + V) n ≃ Idx ((M + 1) + V) n :=
    (Equiv.sumProdDistrib _ _ _).symm.trans (labels.prodCongr (Equiv.refl _))
  have horig (a : Idx M n) : e (.inl a) = (Fin.castAdd V a.1.castSucc, a.2) :=
    Prod.ext (Fin.ext rfl) rfl
  have hvector (v : Fin V) (ij : Fin n × Fin n) :
      e (.inr (Fin.natAdd 1 v, ij)) = (Fin.natAdd (M + 1) v, ij) :=
    Prod.ext (Fin.ext (Nat.add_assoc M 1 v.val).symm) rfl
  have hleft : (fun a : Idx M n => encodedEntry E V n (e (.inl a))) = E.law n := by
    funext a
    rw [horig, encodedEntry]
    exact dif_pos a.1.isLt
  have hright : (fun a : Idx (1 + V) n => encodedEntry E V n (e (.inr a))) =
      (fun _ => gaussianReal 0 1) := by
    funext a
    have h : ¬ (e (.inr a)).1.val < M := by
      change ¬ M + a.1.val < M
      omega
    rw [encodedEntry, dif_neg h]
  let reindex := MeasurableEquiv.piCongrLeft (fun _ : Idx ((M + 1) + V) n => ℝ) e
  let splitBlocks := MeasurableEquiv.sumPiEquivProdPi (fun _ : Idx M n ⊕ Idx (1 + V) n => ℝ)
  have hreindex : MeasurePreserving reindex
      (Measure.pi fun a => encodedEntry E V n (e a)) (Univ.prodLaw (encodedEntry E V n)) :=
    measurePreserving_piCongrLeft (encodedEntry E V n) e
  have hsplit : MeasurePreserving splitBlocks (Measure.pi fun a => encodedEntry E V n (e a))
      ((Univ.prodLaw (E.law n)).prod (matsLaw (1 + V) n)) := by
    change MeasurePreserving splitBlocks _ ((Measure.pi (E.law n)).prod
      (Measure.pi fun _ : Idx (1 + V) n => gaussianReal 0 1))
    rw [← hleft, ← hright]
    exact measurePreserving_sumPiEquivProdPi
      (X := fun _ : Idx M n ⊕ Idx (1 + V) n => ℝ) (fun a => encodedEntry E V n (e a))
  let decode (p : (Idx M n → ℝ) × (Idx (1 + V) n → ℝ)) : PrimitiveDraw M V n :=
    (IV.xiOf (M := 1) p.2, p.1)
  have hdecode : MeasurePreserving decode ((Univ.prodLaw (E.law n)).prod (matsLaw (1 + V) n))
      (drawLaw E V n) :=
    (Measure.measurePreserving_swap (μ := Univ.prodLaw (E.law n))
      (ν := Measure.pi fun _ : Fin n => stdPi V)).comp
      ((MeasurePreserving.id (Univ.prodLaw (E.law n))).prod (gaussian_vector_read_preserving V n))
  have hcoord (W : Idx ((M + 1) + V) n → ℝ) (a : Idx M n ⊕ Idx (1 + V) n) :
      reindex.symm W a = W (e a) := rfl
  have hread : readDraw (M := M) (V := V) (n := n) = decode ∘ splitBlocks ∘ reindex.symm := by
    funext W
    apply Prod.ext
    · funext i v
      change IV.xiOf (M := M + 1) W i v =
        IV.xiOf (M := 1) (fun a => reindex.symm W (.inr a)) i v
      simp only [IV.xiOf, Ops.linear_apply, blk, hcoord, hvector]
    · funext a
      change W (Fin.castAdd V a.1.castSucc, a.2) = reindex.symm W (.inl a)
      rw [hcoord, horig]
  rw [hread]
  exact hdecode.comp (hsplit.comp (MeasurePreserving.symm reindex hreindex))

theorem avg_readDraw {M V d K n : ℕ} (P : PrimitiveProgram M V d) (f : (Fin (K + K) → ℝ) → ℝ)
    (c : Fin d → ℝ) (W : Idx ((M + 1) + V) n → ℝ) :
    P.encoded.avg f c n W = P.avg f c (readDraw W) :=
  avg_of_completion P ⟨fun _ => rfl, rfl⟩ f c

/-- Flatten scalar, anchor and inner slots only at the interface to Univ.PolySmooth. -/
abbrev KernelIndex (d k r : ℕ) := Fin d ⊕ ((Option (Fin r)) × Fin (k + k))

/-- Split a flattened kernel argument into the scalars, the anchor row and the summed rows. -/
def unflatten {d k r : ℕ} (x : Fin (Fintype.card (KernelIndex d k r)) → ℝ) : (Fin d → ℝ) × Slots k r :=
  let v := fun a : KernelIndex d k r => x (Fintype.equivFin _ a)
  (fun i => v (.inl i), fun j => v (.inr (none, j)), fun t j => v (.inr (some t, j)))

def flatKernel {d : ℕ} (P : ScalarKernels d) (k : ℕ)
    (x : Fin (Fintype.card (KernelIndex d k (P.order k))) → ℝ) : ℝ :=
  P.kernel (unflatten x).1 k (unflatten x).2.1 (unflatten x).2.2

/-- The primitive syntax also requires a PL proof for these polynomially smooth encoded lines. -/
def SmoothPrefix {M d : ℕ} (P : ScalarProgram M d) (K : ℕ) : Prop :=
  ∀ k < K, Univ.PolySmooth (flatKernel P.toScalarKernels k)

/-- All orders have a width-uniform bound, with a separate constant for each order. -/
def ScalarMoments {d : ℕ} {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    (μ : ∀ n, Measure (Ω n)) (θ : ∀ n, Ω n → Fin d → ℝ) : Prop :=
  ∀ k : ℕ, ∃ C : ℝ, ∀ n, 0 < n → Integrable (fun w => ‖θ n w‖ ^ k) (μ n) ∧
    ∫ w, ‖θ n w‖ ^ k ∂μ n ≤ C

end TensorEngine.Programs.OuterNG
