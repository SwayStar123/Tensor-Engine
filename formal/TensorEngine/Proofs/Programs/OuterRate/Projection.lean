import TensorEngine.Proofs.Programs.OuterAS.Completion
import TensorEngine.Proofs.Programs.OuterRate.Program

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.OuterRate

open OuterAS

abbrev VectorInput (M V d n : ℕ) := PrimitiveDraw M V n × (Fin d → ℝ)

variable {M V d n : ℕ}

/-- Recover the original coordinates from the single PrimitiveProgram encoding. -/
def decodeVectorInput (x : Input ((M + 1) + V) d n) : VectorInput M V d n :=
  ((IV.xiOf (M := M + 1) x.1, fun e => x.1 (Fin.castAdd V e.1.castSucc, e.2)), x.2)

lemma measurable_decodeVectorInput :
    Measurable (decodeVectorInput (M := M) (V := V) (d := d) (n := n)) := by
  have hs := IV.measurable_splitE.comp
    (LinearMap.continuous_of_finiteDimensional (IV.splitLin (M := M + 1) (d := V) (n := n))).measurable
  -- Each original matrix entry reads the same row and column in the encoded matrix block.
  have hm : Measurable (fun x : Input ((M + 1) + V) d n => fun e : Idx M n =>
      x.1 (Fin.castAdd V e.1.castSucc, e.2)) := by
    apply measurable_pi_iff.2
    intro e
    exact (measurable_pi_apply (Fin.castAdd V e.1.castSucc, e.2)).comp measurable_fst
  exact ((hs.fst.comp measurable_fst).prodMk hm).prodMk measurable_snd

private lemma decodes {W : Idx ((M + 1) + V) n → ℝ} {x : PrimitiveDraw M V n}
    (h : Completes W x) (c : Fin d → ℝ) : decodeVectorInput (W, c) = (x, c) :=
  Prod.ext (Prod.ext h.vectors (funext h.matrices)) rfl

/-- The per-width matrix law decodes to the whole original joint law, including its scalars. -/
lemma nexort_gaussian_vector_projection (ν : Measure (VectorInput M V d n))
    (hν : ν.map Prod.fst = primitiveLaw M V n) :
    ∃ μ : Measure (Input ((M + 1) + V) d n), μ.map Prod.fst = matsLaw ((M + 1) + V) n ∧
      μ.map decodeVectorInput = ν := by
  obtain ⟨W, hW, hmatch⟩ := lift_gaussian_vector_inputs (show
    MeasurePreserving Prod.fst ν (primitiveLaw M V n) from ⟨measurable_fst, hν⟩)
  let pack (z : VectorInput M V d n × Residual V n) : Input ((M + 1) + V) d n := (W z, z.1.2)
  have hm : Measurable pack := hW.measurable.prodMk (measurable_snd.comp measurable_fst)
  let ρ := ν.prod (matsLaw (V + 1) n)
  refine ⟨ρ.map pack, (Measure.map_map measurable_fst hm).trans hW.map_eq, ?_⟩
  rw [Measure.map_map measurable_decodeVectorInput hm,
    show decodeVectorInput ∘ pack = Prod.fst from funext fun z => decodes (hmatch z) z.1.2]
  exact measurePreserving_fst.map_eq

lemma rows_decode (P : PrimitiveProgram M V d) (K : ℕ) (x : Input ((M + 1) + V) d n) :
    inputRows P.encoded K n x = P.rows K x.2 (decodeVectorInput x).1 :=
  rows_of_completion P ⟨fun _ => rfl, rfl⟩ K x.2

lemma measurable_primitive_rows (P : PrimitiveProgram M V d) (K n : ℕ) :
    Measurable (fun x : VectorInput M V d n => P.rows K x.2 x.1) := by
  obtain ⟨lift, hlaw, hmatch⟩ := gaussian_completion M V n
  let pack (x : VectorInput M V d n) : Input ((M + 1) + V) d n := (lift (x.1, 0), x.2)
  have hm : Measurable pack := (hlaw.measurable.comp (measurable_fst.prodMk measurable_const)).prodMk
    measurable_snd
  have he : inputRows P.encoded K n ∘ pack = fun x => P.rows K x.2 x.1 :=
    funext fun x => rows_of_completion P (hmatch x.1 0) K x.2
  rw [← he]
  exact (measurable_inputRows P.encoded K n).comp hm

end TensorEngine.Programs.OuterRate
