import TensorEngine.Proofs.Programs.OuterRate.Master
import TensorEngine.Proofs.Programs.OuterRate.VectorProgram

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.OuterRate

namespace VectorProgram

variable {M v d : ℕ} (P : VectorProgram M v d)

/-- Skip the v constant registers used to generate the Gaussian inputs. -/
def column (v k : ℕ) : Fin (v + k + k) → Fin ((v + k) + (v + k)) :=
  Fin.append (fun j : Fin (v + k) => Fin.castAdd (v + k) j) (fun j : Fin k => Fin.natAdd (v + k) (Fin.natAdd v j))

def projectRow (v k : ℕ) (u : Fin ((v + k) + (v + k)) → ℝ) : Fin (v + k + k) → ℝ :=
  fun j => u (column v k j)

def encodedOrder (a : ℕ) : ℕ := if a < v then 0 else P.order (a - v)

/-- The fresh prefix acts on ones, and each later kernel reads only original columns. -/
def encodedKernel (t : Fin d → ℝ) : Outer.Kern P.encodedOrder := fun a u w =>
  if h : a < v then 1 else
    let project := fun row : Fin (a + a) → ℝ =>
      projectRow v (a - v) (fun j => row (Fin.cast (by omega) j))
    P.kernel t (a - v) (project u)
      (fun l => project (w (Fin.cast (by simp [encodedOrder, h]) l)))

theorem encodedKernel_pl (a : ℕ) : ∃ (L : ℝ) (p : ℕ), Limits.PLn
    (fun q : (Fin d → ℝ) × ((Fin (a + a) → ℝ) × Rows (P.encodedOrder a) (a + a)) =>
      P.encodedKernel q.1 a q.2.1 q.2.2) L p := by
  by_cases h : a < v
  · refine ⟨0, 0, ?_⟩
    intro x y
    simp [encodedKernel, h]
  · obtain ⟨L, p, hk⟩ := P.kernel_pl (a - v)
    -- The anchor and every summed row read the same original columns.
    let col (c : Fin (v + (a - v) + (a - v))) : Fin (a + a) :=
      Fin.cast (by omega) (column v (a - v) c)
    let slot (l : Fin (P.order (a - v))) : Fin (P.encodedOrder a) :=
      Fin.cast (by simp [encodedOrder, h]) l
    let A : ((Fin d → ℝ) × ((Fin (a + a) → ℝ) × Rows (P.encodedOrder a) (a + a))) →+
        ((Fin d → ℝ) × ((Fin (v + (a - v) + (a - v)) → ℝ) ×
          Rows (P.order (a - v)) (v + (a - v) + (a - v)))) :=
      { toFun := fun x => (x.1, (fun c => x.2.1 (col c)), fun l c => x.2.2 (slot l) (col c))
        map_zero' := rfl
        map_add' := fun _ _ => rfl }
    refine ⟨|L|, p, ?_⟩
    simp only [encodedKernel, dif_neg h]
    apply hk.comp_hom A
    intro x
    -- Coordinate restriction contracts each factor of the product sup norm.
    change max ‖x.1‖ (max ‖fun c => x.2.1 (col c)‖ ‖fun l c => x.2.2 (slot l) (col c)‖) ≤ ‖x‖
    refine max_le (norm_fst_le x) (max_le ?_ ?_)
    · refine (pi_norm_le_iff_of_nonneg (norm_nonneg x)).2 fun c => ?_
      exact (norm_le_pi_norm x.2.1 (col c)).trans ((norm_fst_le x.2).trans (norm_snd_le x))
    · refine (pi_norm_le_iff_of_nonneg (norm_nonneg x)).2 fun l => ?_
      refine (pi_norm_le_iff_of_nonneg (norm_nonneg x)).2 fun c => ?_
      exact (norm_le_pi_norm (x.2.2 (slot l)) (col c)).trans
        ((norm_le_pi_norm x.2.2 (slot l)).trans ((norm_snd_le x.2).trans (norm_snd_le x)))

/-- The matrix blocks are the original matrices, the v fresh matrices, and one padding matrix. -/
def encoded : ScalarProgram (M + v + 1) d where
  mat a := if h : a < v then (Fin.natAdd M (⟨a, h⟩ : Fin v)).castSucc else
    match P.mat (a - v) with
    | some m => (Fin.castAdd v m).castSucc
    | none => Fin.last (M + v)
  tr := IV.encTr P.tr v
  σ := IV.encSig P.scale v
  order := P.encodedOrder
  kernel := P.encodedKernel
  kernel_pl := P.encodedKernel_pl

/-- Equality for every realized scalar and matrix, including every transposed or repeated use. -/
theorem project_executedRows (k n : ℕ) (x : Input (M + v + 1) d n) :
    (fun i => projectRow v k (P.encoded.executedRows (v + k) n x i)) =
      P.executedRows (decodeVectorInput 1 x) k := by
  sorry

/-- The fresh innovations supply the native Gaussian input kets on the same latent row. -/
theorem project_ketRow (k : ℕ) (ξ : Fin (v + k) → ℝ) :
    projectRow v k (P.encoded.ketRow (v + k) (v + k) ξ) = P.ketRow k ξ := by
  sorry

def projectTest {k : ℕ} (f : (Fin d → ℝ) × (Fin (v + k + k) → ℝ) → ℝ)
    (q : (Fin d → ℝ) × (Fin ((v + k) + (v + k)) → ℝ)) : ℝ :=
  f (q.1, projectRow v k q.2)

/-- Restricting coordinates in the sup norm preserves the readout's PL degree. -/
theorem projectTest_pl {k p : ℕ} {L : ℝ} {f : (Fin d → ℝ) × (Fin (v + k + k) → ℝ) → ℝ}
    (hf : Limits.PLn f L p) : Limits.PLn (projectTest (v := v) (k := k) f) |L| p := by
  let A : ((Fin d → ℝ) × (Fin ((v + k) + (v + k)) → ℝ)) →+ ((Fin d → ℝ) × (Fin (v + k + k) → ℝ)) :=
    { toFun := fun q => (q.1, projectRow v k q.2)
      map_zero' := rfl
      map_add' := fun _ _ => rfl }
  change Limits.PLn (fun x => f (A x)) |L| p
  apply hf.comp_hom A
  intro x
  change max ‖x.1‖ ‖projectRow v k x.2‖ ≤ ‖x‖
  refine max_le (norm_fst_le x) ((pi_norm_le_iff_of_nonneg (norm_nonneg x)).2 ?_)
  intro j
  exact (norm_le_pi_norm x.2 (column v k j)).trans (norm_snd_le x)

theorem project_scalarReadout (k n : ℕ) (f : (Fin d → ℝ) × (Fin (v + k + k) → ℝ) → ℝ)
    (x : Input (M + v + 1) d n) :
    P.encoded.scalarReadout (v + k) (projectTest f) n x = P.scalarReadout k f (decodeVectorInput 1 x) := by
  unfold ScalarProgram.scalarReadout scalarReadout projectTest
  apply congrArg (fun a : ℝ => a / n)
  exact Finset.sum_congr rfl fun i _ => congrArg (fun r => f (x.2, r)) (congrFun (P.project_executedRows k n x) i)

end VectorProgram

open VectorProgram (projectRow projectTest)

/-- Lift a whole native input process while keeping the original vectors and scalars together at every width. -/
theorem lift_gaussian_vector_process {Ω : Type*} [MeasurableSpace Ω] {M v d : ℕ}
    (ρ : Measure Ω) [IsProbabilityMeasure ρ] (X : ∀ n, Ω → VectorInput M v d n)
    (hm : ∀ n, Measurable (X n))
    (hν : ∀ n, (ρ.map (X n)).map Prod.fst = (Limits.weightLaw n v).prod (matsLaw M n)) :
    ∃ Q : Measure (Ω × (∀ n, Input (M + v + 1) d n)), Q.map Prod.fst = ρ ∧
      GaussianInputs (fun n => Q.map (fun z => z.2 n)) ∧
      ∀ᵐ z ∂Q, ∀ n, decodeVectorInput 1 (z.2 n) = X n z.1 := by
  choose μ hmat hdecode using fun n => lift_gaussian_vector_inputs (ρ.map (X n)) (hν n) 1
  let D := fun n => decodeVectorInput (M := M) (v := v) (d := d) (n := n) 1
  have hD (n : ℕ) : Measurable (D n) := by
    -- Drop the padding matrix before applying the finite-dimensional Gaussian input split.
    have hw : Measurable (fun x : Input (M + v + 1) d n =>
        IV.restr (M := M + v) (d := 1) x.1) :=
      measurable_pi_iff.2 fun c => (measurable_pi_apply (Fin.castAdd 1 c.1, c.2)).comp measurable_fst
    have hs : Measurable (IV.splitLin (M := M) (d := v) (n := n)) :=
      (LinearMap.continuous_of_finiteDimensional _).measurable
    exact ((IV.measurable_splitE.comp hs).comp hw).prodMk measurable_snd
  let graph := fun n (x : Input (M + v + 1) d n) => (D n x, x)
  have hg (n : ℕ) : Measurable (graph n) := (hD n).prodMk measurable_id
  obtain ⟨Q, hQ, hpair⟩ := extend_width_couplings ρ X hm (fun n => (μ n).map (graph n)) (fun n =>
    (Measure.map_map measurable_fst (hg n)).trans (hdecode n))
  let pair := fun n (z : Ω × (∀ n, Input (M + v + 1) d n)) => (X n z.1, z.2 n)
  have hp (n : ℕ) : Measurable (pair n) :=
    ((hm n).comp measurable_fst).prodMk ((measurable_pi_apply n).comp measurable_snd)
  refine ⟨Q, hQ, fun n => ?_, ae_all_iff.2 fun n => ?_⟩
  · have h : Q.map (Prod.snd ∘ pair n) = μ n := by
      -- The second projection of the decoding graph is the identity on encoded inputs.
      calc
        _ = (Q.map (pair n)).map Prod.snd := (Measure.map_map measurable_snd (hp n)).symm
        _ = ((μ n).map (graph n)).map Prod.snd := congrArg (Measure.map Prod.snd) (hpair n)
        _ = (μ n).map (Prod.snd ∘ graph n) := Measure.map_map measurable_snd (hg n)
        _ = μ n := Measure.map_id
    exact (congrArg (Measure.map Prod.fst) h).trans (hmat n)
  · have he : ∀ᵐ p ∂((μ n).map (graph n)), D n p.2 = p.1 :=
      (ae_map_iff (hg n).aemeasurable (measurableSet_eq_fun ((hD n).comp measurable_snd) measurable_fst)).2
        (Filter.Eventually.of_forall fun _ => rfl)
    -- Pull graph membership back along the realized pair at this width.
    apply ae_of_ae_map (p := fun p => D n p.2 = p.1) (hp n).aemeasurable
    exact (hpair n).symm ▸ he

/-- TP4b Def 2.6.1 [TP4b:1020-1046], the original joint inputs, columns, Avg and one-row ket law. -/
theorem nexort_gaussian_vector_projection {M v d n : ℕ} (P : VectorProgram M v d)
    (ν : Measure (VectorInput M v d n)) [IsProbabilityMeasure ν]
    (hν : ν.map Prod.fst = (Limits.weightLaw n v).prod (matsLaw M n)) (k : ℕ)
    (f : (Fin d → ℝ) × (Fin (v + k + k) → ℝ) → ℝ) :
    ∃ μ : Measure (Input (M + v + 1) d n), μ.map Prod.fst = matsLaw (M + v + 1) n ∧
      μ.map (decodeVectorInput (M := M) (v := v) 1) = ν ∧
      (∀ x, (fun i => projectRow v k (P.encoded.executedRows (v + k) n x i)) =
        P.executedRows (decodeVectorInput 1 x) k) ∧
      (∀ x, P.encoded.scalarReadout (v + k) (projectTest f) n x =
        P.scalarReadout k f (decodeVectorInput 1 x)) ∧
      (P.encoded.ketLaw (v + k)).map (projectRow v k) = (stdPi (v + k)).map (P.ketRow k) := by
  obtain ⟨μ, hmat, hlaw⟩ := lift_gaussian_vector_inputs ν hν 1
  refine ⟨μ, hmat, hlaw, P.project_executedRows k n, P.project_scalarReadout k n f, ?_⟩
  have hm : Measurable (projectRow v k) := measurable_pi_iff.2 fun j => measurable_pi_apply _
  have hk : Measurable (P.encoded.ketRow (v + k) (v + k)) := by
    refine measurable_pi_iff.2 fun j => ?_
    obtain ⟨L, p, hj⟩ := (Outer.frRows_good (mat := P.encoded.mat) (tr := P.encoded.tr)
      (σ := P.encoded.σ) P.encoded.zeroKernPL (K := v + k) le_rfl).1 j
    exact hj.continuous.measurable
  unfold ScalarProgram.ketLaw
  rw [Measure.map_map hm hk]
  exact congrArg (fun g => (stdPi (v + k)).map g) (funext (P.project_ketRow k))

end TensorEngine.Programs.OuterRate
