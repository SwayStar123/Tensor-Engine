/- TP4 Setup 7.2 fixes the law of the matrices and the law of the initial-vector rows but not their joint law;
   Def 7.3 (ZHat: Ẑ^(Wᵀv) independent of Ẑ^v = Z^v) presumes independence. The initial vector v = W 1/√n has iid
   N(0, 1) rows and W has iid N(0, 1) entries, yet the average of Wᵀ v/√n is (1/n) Σ_α v_α² → 1, while Def 7.3
   (Lean's `Program.limit`) gives E Ẑ = 0. -/
import TensorEngine.Proofs.NoRank.Initial.Identify

set_option linter.deprecated false

open MeasureTheory Filter Topology Matrix
open scoped MatrixOrder

noncomputable section

namespace TensorEngine.Programs.NoRank.Initial

/-- **Setup 7.2 needs independent initial vectors.** One transposed use g = Wᵀ v/√n of a square matrix W read on an
    initial vector v = W 1/√n: v has the iid N(0, 1) rows Setup 7.2 asks for, but the average of g tends to 1 in
    probability while Def 7.3's limit is 0. -/
theorem master_initial_dependent_witness :
    let P : Program 1 1 0 :=
      { mat := fun _ => some 0, tr := fun _ => true, σ := fun _ => 1, φ := fun k _ u => u (Fin.castAdd k 0),
        ψ := fun _ _ _ => 0 }
    let o : Readout 0 1 1 := .test fun _ u => u (Fin.natAdd 1 0)
    let Q : ∀ n, (Idx 1 n → ℝ) → Draw 1 1 n := fun _ W => (IV.vOf (M := 0) 0 1 W, W)
    (∀ k < 1, Joint (P.input k)) ∧ (∀ b ≤ 1, Joint (P.ψ b)) ∧ o.Regular ∧
      (∀ n, (matsLaw 1 n).map (fun W => (Q n W).1) = Measure.pi fun _ => IV.ivRow 0 1) ∧
      P.limit 0 1 o Fin.elim0 = 0 ∧
      CvP (fun n => matsLaw 1 n) (fun n W => P.eval o Fin.elim0 (Q n W)) 1 := by
  intro P o Q
  have hφ : ∀ k < 1, Joint (P.input k) := fun k hk => by
    obtain rfl : k = 0 := by omega
    exact ⟨1, 0, pseudoLipschitz_coord _⟩
  have hψ : ∀ b ≤ 1, Joint (P.ψ b) := fun _ _ => ⟨0, 0, fun _ _ => by simp [P]⟩
  have hrow : IV.ivRow (0 : Fin 1 → ℝ) 1 = stdPi 1 := by
    rw [IV.ivRow_eq, CFC.sqrt_one]
    simp only [zero_add, one_mulVec, Measure.map_id']
  have hlaw : ∀ n, (matsLaw 1 n).map (fun W => (Q n W).1) = Measure.pi fun _ => IV.ivRow 0 1 := fun n => by
    have h := congrArg (Measure.map Prod.fst) (IV.map_encSplit (M := 0) (d := 1) (n := n) 0 1)
    rw [Measure.map_map measurable_fst (IV.measurable_encSplit 0 1), Measure.map_fst_prod, measure_univ,
      one_smul] at h
    rw [hrow]
    refine h.trans ?_
    simp only [zero_add, one_mulVec, Measure.map_id']
  have hv : ∀ n (W : Idx 1 n → ℝ) j, (Q n W).1 j 0 = (∑ l, W (0, j, l)) * (1 / Real.sqrt n) := fun n W j => by
    simp [Q, IV.vOf, IV.xiOf, blk]
  have hrows : ∀ n (W : Idx 1 n → ℝ) i, P.rows 1 Fin.elim0 (Q n W) i 0
      = (∑ j, (Q n W).1 j 0 * W (0, j, i)) * (1 / Real.sqrt n) := fun n W i => by
    simp [P, Program.rows, IV.gvarsV, IV.inpV, fixed, Program.input, Program.matIndex, zeroExtend, blk]
    rfl
  have heval : ∀ n (W : Idx 1 n → ℝ),
      P.eval o Fin.elim0 (Q n W) = (∑ j, (Q n W).1 j 0 * (Q n W).1 j 0) / n := fun n W => by
    show (∑ i, Fin.append ((Q n W).1 i) (P.rows 1 Fin.elim0 (Q n W) i) (Fin.natAdd 1 0)) / n = _
    simp only [Fin.append_right]
    rw [Finset.sum_congr rfl fun i _ => hrows n W i, ← Finset.sum_mul, Finset.sum_comm, Finset.sum_mul]
    congr 1
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [← Finset.mul_sum, mul_assoc, ← hv n W j]
  refine ⟨hφ, fun b hb => hψ b hb, ⟨1, 0, pseudoLipschitz_coord _⟩, hlaw, ?_, ?_⟩
  · obtain ⟨-, -, -, -, L, -, -, hk⟩ :=
      master_initial_identification P 0 1 hφ (fun b hb => Or.inl (hψ b hb)) Fin.elim0
    have hz := (hk 0 one_pos).2.2.2.1 0 fun t ht => absurd ht (Nat.not_lt_zero t)
    show ∫ ξ, P.limitRow 0 1 1 Fin.elim0 ξ (Fin.natAdd 1 0) ∂(stdPi (1 + 1)) = 0
    have hz' : ∀ ξ, P.limitRow 0 1 1 Fin.elim0 ξ (Fin.natAdd 1 0) = ∑ s, L 0 s * ξ s := fun ξ => by
      simpa using hz ξ
    simp only [hz']
    rw [integral_finsetSum _ fun s _ => (integrable_stdPi_of_growth
      (pseudoLipschitz_coord s).continuous.aestronglyMeasurable fun ξ => (pseudoLipschitz_coord s).growth ξ).const_mul _]
    simp [integral_const_mul, integral_coord]
  · intro ε hε
    have hf : Limits.PseudoLipschitz (fun e : Fin 1 → ℝ => e 0 * e 0) _ _ :=
      ((GenX.plx_coord 0).mul (GenX.plx_coord 0)).pl.choose_spec.choose_spec
    have hl := lln_rows hf ε hε
    rw [integral_coord_mul, if_pos rfl] at hl
    refine hl.congr fun n => ?_
    have hE : MeasurableSet {V : Fin n → Fin 1 → ℝ | ε ≤ |(∑ j, V j 0 * V j 0) / n - 1|} :=
      measurableSet_le measurable_const (by fun_prop)
    have hQ : Measurable fun W : Idx 1 n → ℝ => (Q n W).1 :=
      (IV.measurable_encSplit (M := 0) (d := 1) (n := n) 0 1).fst
    beta_reduce
    rw [weightLaw_eq_pi, ← hrow, ← hlaw n, Measure.map_apply hQ hE]
    congr 1
    ext W
    simp only [Set.mem_preimage, Set.mem_setOf_eq, heval]

end TensorEngine.Programs.NoRank.Initial
