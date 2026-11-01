/- A nonlinear, non-Gaussian universality witness: a d*m by m Rademacher matrix U,
   used forward on 1 and transposed on the executed SiLU of its output.
   Every intrinsic regularity and entry-law hypothesis is discharged; the actual
   input-class output average converges to d/2 by the identified CDC master theorem. -/
import TensorEngine.Proofs.Blocks.CDCMaster
import TensorEngine.Proofs.Blocks.CDCNonlinearWitnessRegularity
import TensorEngine.Proofs.Blocks.ClassExp
import TensorEngine.Proofs.Programs.Univ.Witnesses

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Blocks.CDC

open Programs Programs.GenX Programs.Univ

/-- The two classes have dimensions m and d*m. The second multiplication reuses
    the first matrix transposed, with the engine's SiLU applied to its output. -/
def siluExpansion (d : ℕ) (hd : 0 < d) : Spec Bool d where
  M := 1
  size c := if c then d else 1
  source _ := false
  target _ := true
  mat _ := 0
  tr k := decide (k = 1)
  σ _ := 1
  φ k _ u := if k = 1 then (if h : 0 < k then Ops.silu (u ⟨0, h⟩) else 0)
    else if k = 0 then 1 else 0
  ψ _ _ _ := 0
  momentClass _ := false
  hD := hd
  size_pos c := by cases c <;> simp [hd]
  size_le c := by cases c <;> simp only [Bool.false_eq_true, ite_false, ite_true] <;> omega

lemma siluExpansion_input (d : ℕ) (hd : 0 < d) :
    (siluExpansion d hd).input = (expActSpec d hd Ops.silu).Φ := by
  funext k μ u b
  by_cases h1 : k = 1
  · subst k
    simp [Spec.input, Spec.history, Spec.inputClass, Spec.outputClass, siluExpansion, rdc]
  · simp [Spec.input, siluExpansion, h1]

/-- This typed CDC program is exactly the dense forward/activation/transpose evaluator. -/
theorem siluExpansion_blocks (d : ℕ) (hd : 0 < d) :
    (siluExpansion d hd).blocks = expActSpec d hd Ops.silu := by
  have hψ : (siluExpansion d hd).moment = (expActSpec d hd Ops.silu).Ψ := by
    funext k μ u
    simp [Spec.moment, siluExpansion]
  unfold Spec.blocks
  rw [siluExpansion_input, hψ]
  rfl

/-- At finite width, the statistic is the actual rectangular matrix calculation
    Uᵀ SiLU(U 1 / √m) / √m, with the same U reused in both multiplications. -/
theorem siluExpansion_output (d : ℕ) (hd : 0 < d) (m : ℕ) (hm : 0 < m)
    (W : DIdx (siluExpansion d hd).blocks m → ℝ) (j : Fin m) :
    classRows (siluExpansion d hd) m 2 false W (finProdFinEquiv (j, (0 : Fin 1))) 1 =
      (∑ p : Fin (m * d),
        Ops.silu ((∑ i : Fin m, W ⟨⟨0, Nat.zero_lt_one⟩, p, finProdFinEquiv (i, (0 : Fin 1))⟩) / Real.sqrt m) *
          W ⟨⟨0, Nat.zero_lt_one⟩, p, finProdFinEquiv (j, (0 : Fin 1))⟩) / Real.sqrt m := by
  simp only [classRows, flatHistory, Equiv.symm_apply_apply, Spec.history]
  change bvars (siluExpansion d hd).blocks m W 2 j (1 : Fin 2) ⟨0, hd⟩ = _
  have he : bvars (siluExpansion d hd).blocks = bvars (expActSpec d hd Ops.silu) := by
    have hψ : (siluExpansion d hd).moment = (expActSpec d hd Ops.silu).Ψ := by
      funext k μ u
      simp [Spec.moment, siluExpansion]
    unfold Spec.blocks
    rw [siluExpansion_input, hψ]
    rfl
  rw [he]
  change DIdx (expActSpec d hd Ops.silu) m → ℝ at W
  have ho := ea_bvars1 d hd Ops.silu m W j
  simp_rw [eaG1_eq d hd Ops.silu m hm] at ho
  simp only [Nat.mul_one, eaW, div_eq_mul_inv, one_mul] at ho ⊢
  convert ho using 1 <;> rfl

lemma siluExpansion_jointPL (d : ℕ) (hd : 0 < d) :
    JointPL (siluExpansion d hd).φ ∧ JointPL (siluExpansion d hd).ψ := by
  constructor
  · intro k
    by_cases h1 : k = 1
    · subst k
      simpa [siluExpansion] using polySmooth_pseudoLipschitz (polySmooth_silu_coord (1 : Fin 2))
    · by_cases h0 : k = 0
      · exact ⟨0, 0, by simpa [siluExpansion, h1, h0] using pl_const (n := k + k) 1⟩
      · exact ⟨0, 0, by simpa [siluExpansion, h1, h0] using pl_const (n := k + k) 0⟩
  · intro k
    exact ⟨0, 0, pl_const 0⟩

lemma siluExpansion_momentFree (d : ℕ) (hd : 0 < d) : MomentFree (siluExpansion d hd).φ := by
  intro k μ μ' u
  rfl

lemma siluExpansion_polySmooth (d : ℕ) (hd : 0 < d) (k : ℕ) :
    PolySmooth (fun u => (siluExpansion d hd).φ k 0 u) := by
  by_cases h1 : k = 1
  · subst k
    simpa only [siluExpansion, ite_true, dite_eq_left Nat.zero_lt_one]
      using polySmooth_silu_coord (⟨0, Nat.zero_lt_one⟩ : Fin 1)
  · by_cases h0 : k = 0
    · simpa only [siluExpansion, ite_eq_right h1, ite_eq_left h0] using polySmooth_const (k := k) 1
    · simpa only [siluExpansion, ite_eq_right h1, ite_eq_right h0] using polySmooth_const (k := k) 0

/-- The transpose correction survives the nonlinearity, with exactly half the linear coefficient. -/
theorem siluExpansion_classLimit (d : ℕ) (hd : 0 < d) :
    classLimit (siluExpansion d hd) 2 false (fun u => u 1) = (d : ℝ) / 2 := by
  have ht : classTest (siluExpansion d hd) false (fun u : Fin 2 → ℝ => u 1) =
      zLeft (S := expActSpec d hd Ops.silu) 0 1 (by norm_num) (by norm_num) := by
    funext u
    simp only [classTest, siluExpansion, Bool.false_eq_true, ite_false]
    rw [sum_fin_pad 1 hd]
    simp [Spec.history, Spec.outputClass, zLeft, inpRows, expActSpec, Blocks.Spec.mk']
  unfold classLimit
  rw [siluExpansion_blocks, ht, class_exp_zdot d hd Ops.silu (3 / 2) (by norm_num) silu_lipschitz,
    integral_silu_mul_gaussian]
  ring

/-- The entry law is strictly different from the Gaussian law used by the limiting recursion. -/
lemma rademacher_ne_gaussian : rademacher ≠ gaussianReal 0 1 := by
  intro h
  have : NullSingletonClass (gaussianReal 0 1) := nullSingletonClass_gaussianReal (by norm_num)
  have hs := congrArg (fun ν : Measure ℝ => ν {1}) h
  norm_num [rademacher, Pi.single_apply, measure_singleton] at hs

/-- An explicit non-Gaussian law: every entry is an independent fair sign. -/
theorem siluExpansion_rademacher_master (d : ℕ) (hd : 0 < d) :
    CvP (fun m => (denseIidLaw (siluExpansion d hd).blocks rademacher m).map
      (classRows (siluExpansion d hd) m 2 false))
      (fun m x => (∑ q : Fin (m * (siluExpansion d hd).size false), x q 1) /
        (m * (siluExpansion d hd).size false : ℕ)) ((d : ℝ) / 2) := by
  have h := netsor_master_vardim_commensurate_univ (siluExpansion d hd)
    std_subG_rademacher.1 std_subG_rademacher.2.integrable_abs_pow
    (siluExpansion_jointPL d hd).1 (siluExpansion_jointPL d hd).2
    (siluExpansion_momentFree d hd) (siluExpansion_polySmooth d hd)
    2 false (fun u => u 1) (PLx.coord 1)
  rw [← classLimit_eq_canonical (siluExpansion d hd)
    (blockPL_of_jointPL (siluExpansion_jointPL d hd).1 (siluExpansion_jointPL d hd).2)
    (momentFree_blocks (siluExpansion_momentFree d hd)) 2 false (fun u => u 1) (PLx.coord 1),
    siluExpansion_classLimit] at h
  exact h

lemma siluExpansion_limit_pos (d : ℕ) (hd : 0 < d) : 0 < (d : ℝ) / 2 := by positivity

#print axioms siluExpansion_output
#print axioms rademacher_ne_gaussian
#print axioms siluExpansion_blocks
#print axioms siluExpansion_jointPL
#print axioms siluExpansion_polySmooth
#print axioms siluExpansion_classLimit
#print axioms siluExpansion_rademacher_master

end TensorEngine.Blocks.CDC
