import Mathlib.Algebra.FreeAlgebra
import Mathlib.Probability.Independence.Integration
import TensorEngine.OpsReal
import TensorEngine.Proofs.Programs.Initial.Defs
import TensorEngine.Proofs.Programs.Measurable.Master
import TensorEngine.Proofs.Programs.Rate.Ideal
import TensorEngine.Proofs.ProgramsAS.Coupling
import TensorEngine.Proofs.TPCor.RMT.GaussianWords

open Filter MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.TPCor.RMT

/-- Each polynomial uses one Gaussian and its transpose, or finitely many external generators [F:10–27]. -/
inductive Block (M D : ℕ) where
  | weight (w : Fin M) (p : FreeAlgebra ℝ Bool)
  | external (p : FreeAlgebra ℝ (Fin D))

def Block.color {M D : ℕ} : Block M D → Option (Fin M)
  | .weight w _ => some w
  | .external _ => none

def Block.eval {M D n : ℕ} (W : Fin M → Square n) (B : Fin D → Square n) :
    Block M D → Square n
  | .weight w p => (FreeAlgebra.lift ℝ (fun t : Bool => if t then (W w).conjTranspose else W w)) p
  | .external p => (FreeAlgebra.lift ℝ B) p

def center {n : ℕ} (A : Square n) : Square n := A - normalizedTrace A • (1 : Square n)

/-- The first listed factor acts first, as in [F:25]. -/
def centeredTrace {n : ℕ} (factors : List (Square n)) : ℝ :=
  normalizedTrace ((factors.map center).reverse.prod)

/-- Fresh independent probes implement the Moment centering at each program step [FP:210–225, eq:MixedMomentConverges]. -/
theorem centered_trace_probes {n t : ℕ} (A : Fin t → Square n) :
    centeredTrace (List.ofFn A) =
      ∫ u : Fin t → Fin n → ℝ, ∫ v : Fin n → ℝ,
        let out := (List.finRange t).foldl (fun z j =>
          let a := (∑ i, u j i * ((A j).mulVec (u j)) i) / n
          fun i => ((A j).mulVec z) i - a * z i) v
        (∑ i, v i * out i) / n ∂(Programs.stdPi n) ∂(Measure.pi fun _ => Programs.stdPi n) := by
  sorry

variable {Ω : Type*} [MeasurableSpace Ω] {M D : ℕ} {P : Measure Ω} [IsProbabilityMeasure P]

/-- The fixed-length alternating trace test of [F:20–25] for a family of coloured factors. -/
def CenteredWordsVanish {β ι : Type*} (P : Measure Ω) (color : β → ι)
    (A : (n : ℕ) → Ω → β → Square (n + 1)) (k : ℕ) : Prop :=
  ∀ v : List β, v.length = k → v.IsChain (fun a b => color a ≠ color b) →
    ASLimit P (fun n ω => centeredTrace (v.map (A n ω))) 0

def AsymptoticallyFree (P : Measure Ω) (W : (n : ℕ) → Ω → Fin M → Square (n + 1))
    (B : (n : ℕ) → Ω → Fin D → Square (n + 1)) : Prop :=
  ∀ k, 0 < k → CenteredWordsVanish P (Block.color (M := M) (D := D))
    (fun n ω => Block.eval (W n ω) (B n ω)) k

def Letter.color {M D : ℕ} : Letter M D → Option (Fin M)
  | .weight w _ => some w
  | .external _ => none

/-- Expand the product of centered monomials using the planar trace for each scalar coefficient. -/
def centeredPlanar {n : ℕ} (B : Fin D → Square n) (prefixWord : List (Letter M D)) :
    List (List (Letter M D)) → ℝ
  | [] => planarTrace prefixWord B
  | w :: ws => centeredPlanar B (prefixWord ++ w) ws - planarTrace w B * centeredPlanar B prefixWord ws

theorem alternating_planar_zero {n : ℕ} (hn : 0 < n) (B : Fin D → Square n)
    (v : List (Option (Fin M) × List (Letter M D))) (hv : v ≠ [])
    (hc : v.IsChain (fun a b => a.1 ≠ b.1))
    (hl : ∀ pair ∈ v, ∀ a ∈ pair.2, a.color = pair.1) :
    centeredPlanar B [] (v.map Prod.snd) = 0 := by
  sorry

/-- Each weight's fixed initialization scale can be substituted into its two polynomial generators. -/
theorem free_of_planar {W : (n : ℕ) → Ω → Fin M → Square (n + 1)}
    {B : (n : ℕ) → Ω → Fin D → Square (n + 1)} (h : PlanarAS P W B)
    (R : ℝ) (hB : ∀ n ω d, Programs.Stab.OpNormLe (B n ω d) R) (σ : Fin M → ℝ) :
    AsymptoticallyFree P (fun n ω w => σ w • W n ω w) B := by
  sorry

/-- The deterministic-matrix specialization uses one external algebra and the centering of [F:10–27]. -/
theorem gaussian_deterministic_free (X : SquareDraw P M) (B : (n : ℕ) → Fin D → Square (n + 1))
    (R : ℝ) (hB : ∀ n d, Programs.Stab.OpNormLe (B n d) R) (σ : Fin M → ℝ) :
    AsymptoticallyFree P (fun n ω w => σ w • X.weight n ω w) (fun n _ => B n) :=
  free_of_planar (deterministic_planarAS X B R hB) R (fun n _ d => hB n d) σ

theorem diagonal_opNormLe {n : ℕ} (a : Fin n → ℝ) (R : ℝ) (h : ∀ i, |a i| ≤ R) :
    Programs.Stab.OpNormLe (Matrix.diagonal a) R := by
  intro v
  change (∑ i, ((Matrix.diagonal a).mulVec v i) ^ 2) ≤ R ^ 2 * ∑ i, v i ^ 2
  rw [Finset.mul_sum]
  apply Finset.sum_le_sum
  intro i _
  rw [Matrix.mulVec_diagonal, mul_pow]
  have hs : a i ^ 2 ≤ R ^ 2 := by
    calc
      a i ^ 2 = |a i| ^ 2 := (sq_abs _).symm
      _ ≤ R ^ 2 := pow_le_pow_left₀ (abs_nonneg _) (h i) 2
  exact mul_le_mul_of_nonneg_right hs (sq_nonneg (v i))

/-- All bounded diagonal images share one colour in TP3 [F:37–47, thm:FreeIndependencePrinciple]. -/
theorem gaussian_diagonal_free (X : SquareDraw P M) (b : (n : ℕ) → Ω → Fin D → Fin (n + 1) → ℝ)
    (R : ℝ) (hb : ∀ n ω d i, |b n ω d i| ≤ R) (σ : Fin M → ℝ) :
    AsymptoticallyFree P (fun n ω w => σ w • X.weight n ω w)
      (fun n ω d => Matrix.diagonal (b n ω d)) := by
  exact free_of_planar (diagonal_planarAS X b R hb) R
    (fun n ω d => diagonal_opNormLe _ R (hb n ω d)) σ

/-- The square NETSOR⊤ free independence principle [F:37–47, thm:FreeIndependencePrinciple]. -/
theorem netsor_asymptotically_free {I : ℕ} (X : SquareDraw P M)
    (V : (n : ℕ) → Ω → Fin (n + 1) → Fin I → ℝ)
    (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : Fin M → ℝ)
    (φ : (k : ℕ) → (Fin (I + k) → ℝ) → ℝ) (K : ℕ)
    (ψ : Fin D → (Fin (I + K) → ℝ) → ℝ) (R : ℝ) (hb : ∀ d u, |ψ d u| ≤ R) :
    AsymptoticallyFree P (fun n ω w => σ w • X.weight n ω w) (fun n ω d =>
      let rows := Programs.IV.gvarsV mat tr (fun k => σ (mat k)) (fun k _ => φ k)
        (fun _ _ _ => 0) (n + 1) (V n ω) K (X.raw n ω)
      Matrix.diagonal fun i => ψ d (Fin.append (V n ω i) (rows i))) :=
  gaussian_diagonal_free X _ R (fun n ω d i => hb d _) σ

def signGate (x : ℝ) : ℝ := if 0 ≤ x then 1 else -1

/-- Four inputs 2eⱼ to the same linear first layer give the four NETSOR input vectors [N:60–63]. -/
def signInput {n : ℕ} (G : Fin n → Fin 4 → ℝ) (w : Fin 4) : Fin n → ℝ :=
  Limits.pre 4 n 1 id (Pi.single w 2) 0 ((), G)

theorem sign_input_joint_law (n : ℕ) :
    MeasurePreserving (fun (G : Fin n → Fin 4 → ℝ) i w => signInput G w i)
      (Limits.weightLaw n 4) (Measure.pi fun _ : Fin n => Programs.stdPi 4) := by
  have h : (fun (G : Fin n → Fin 4 → ℝ) i w => signInput G w i) = id := by
    funext G i w
    change Ops.dot 4 (G i) (Pi.single w 2) * (1 / Real.sqrt (4 : ℝ)) = G i w
    have hd : Ops.dot 4 (G i) (Pi.single w 2) = G i w * 2 := by
      rw [Ops.dot_eq]
      exact dotProduct_single (G i) 2 w
    have hs : Real.sqrt (4 : ℝ) = 2 := by
      rw [show (4 : ℝ) = 2 ^ 2 by norm_num, Real.sqrt_sq (by norm_num : (0 : ℝ) ≤ 2)]
    rw [hd, hs]
    ring
  rw [h]
  exact MeasurePreserving.id (Limits.weightLaw n 4)

/- [J:67–69, cor:NNFreeIndependence]
Furthermore, for any mutually independent partition $\mathcal{X}_{1},\ldots,\mathcal{X}_{k}$ of $\{Z^{x}:x\in\pi\}$, the random diagonal matrix collections
$\mathcal D(\{x: Z^{x}\in\mathcal{X}_{1}\}),\ldots,\mathcal D(\{x:Z^{x}\in\mathcal{X}_{k}\})$
are asymptotically free.
The program consists of the four first-layer vectors in [N:63], with singleton partition and no Nonlin.
Their entire row array has the product law above. Sign is a bounded image [F:44]. The projection
polynomials use colours 1,0,1,0 from right to left. Both the family and word have size four [F:11–25]. -/
theorem independent_sign_diagonals_counterexample
    (G : (n : ℕ) → Ω → Fin (n + 1) → Fin 4 → ℝ)
    (hG : ∀ n, MeasurePreserving (G n) P (Limits.weightLaw (n + 1) 4)) :
    let A := fun n ω (w : Fin 4) => Matrix.diagonal fun i => signGate (signInput (G n ω) w i)
    let word : List (Fin 4) := [1, 0, 1, 0]
    ASLimit P (fun n ω => centeredTrace (word.map (A n ω))) 1 ∧
      ¬ CenteredWordsVanish P id A 4 := by
  sorry

/-- Products of diagonal matrices reduce to coordinatewise products under the trace. -/
private theorem normalizedTrace_diagonal_prod {n : ℕ} (a : Fin D → Fin n → ℝ) (v : List (Fin D)) :
    normalizedTrace ((v.map fun d => Matrix.diagonal (a d)).prod) =
      (∑ i, (v.map fun d => a d i).prod) / n := by
  have hd : (v.map fun d => Matrix.diagonal (a d)).prod =
      Matrix.diagonal (fun i => (v.map fun d => a d i).prod) := by
    induction v with
    | nil => exact Matrix.diagonal_one.symm
    | cons d v ih =>
      simp only [List.map_cons, List.prod_cons, ih, Matrix.diagonal_mul_diagonal]
  rw [normalizedTrace, hd, Matrix.trace_diagonal]

/-- The true joint diagonal law is the ordinary joint row law [N:186–200, J:67–69 corrected]. -/
theorem diagonal_joint_moments (X : SquareDraw P M)
    (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
    (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) (K : ℕ)
    (hφm : ∀ k, Measurable (φ k)) (hφ : ∀ k, Programs.Measurable.PolyBounded (φ k))
    (ψ : Fin D → (Fin K → ℝ) → ℝ) (hψ : ∀ d, Measurable (ψ d))
    (hψb : ∀ d, Programs.Measurable.PolyBounded (ψ d)) (v : List (Fin D)) :
    let μ := Programs.Measurable.limLaw mat tr σ φ K
    let T := fun n ω => normalizedTrace ((v.map fun d => Matrix.diagonal fun i =>
      ψ d (Programs.gvarsT mat tr σ φ (n + 1) K (X.raw n ω) i)).prod)
    ASLimit P T (∫ u, (v.map fun d => ψ d u).prod ∂μ) ∧
      (ProbabilityTheory.iIndepFun ψ μ →
        ASLimit P T (∏ d, ∫ u, (ψ d u) ^ v.count d ∂μ)) := by
  dsimp only
  simp only [normalizedTrace_diagonal_prod]
  let μ := Programs.Measurable.limLaw mat tr σ φ K
  let f : (Fin K → ℝ) → ℝ := fun u => (v.map fun d => ψ d u).prod
  have htest (w : List (Fin D)) : Measurable (fun u => (w.map fun d => ψ d u).prod) ∧
      Programs.Measurable.PolyBounded (fun u => (w.map fun d => ψ d u).prod) := by
    induction w with
    | nil => exact ⟨measurable_const, Programs.Measurable.PolyBounded.const 1⟩
    | cons d w ih =>
      simpa only [List.map_cons, List.prod_cons] using
        And.intro ((hψ d).mul ih.1) ((hψb d).mul ih.2)
  have hfm : Measurable f := (htest v).1
  have hfb : Programs.Measurable.PolyBounded f := (htest v).2
  let avg (n : ℕ) (G : Programs.Idx M n → ℝ) : ℝ :=
    (∑ i, f (Programs.gvarsT mat tr σ φ n K G i)) / n
  let c : ℝ := ∫ u, f u ∂μ
  have hlim : ASLimit P (fun n ω => avg (n + 1) (X.raw n ω)) c := by
    refine ProgramsAS.ae_tendsto_of_summable (μ := fun n => Programs.matsLaw M (n + 1))
      (X := fun n => avg (n + 1)) (c := c) ?_ P X.raw
      (fun n => (X.law n).measurable) (fun n => (X.law n).map_eq)
    intro ε hε
    let bad (n : ℕ) := Programs.matsLaw M n {G | ε ≤ |avg n G - c|}
    change (∑' n, bad (n + 1)) ≠ ∞
    have hrate : Rate.InvSqRate bad :=
      Programs.Measurable.netsor_measurable_master_rate (mat := mat) (tr := tr) (σ := σ)
        hφm hφ hfm hfb hε
    exact ne_top_of_le_ne_top (Rate.invSq_summable (fun _ => prob_le_one) hrate)
      (ENNReal.tsum_comp_le_tsum_of_injective Nat.succ_injective bad)
  refine ⟨hlim, ?_⟩
  intro hi
  have hprod : f = fun u => ∏ d, (ψ d u) ^ v.count d := by
    funext u
    calc
      (v.map fun d => ψ d u).prod = ∏ d ∈ v.toFinset, (ψ d u) ^ v.count d :=
        Finset.prod_list_map_count v (fun d => ψ d u)
      _ = ∏ d, (ψ d u) ^ v.count d := by
        refine Finset.prod_subset (Finset.subset_univ _) ?_
        intro d _ hd
        rw [List.mem_toFinset] at hd
        rw [List.count_eq_zero_of_not_mem hd, pow_zero]
  have hfactor : c = ∏ d, ∫ u, (ψ d u) ^ v.count d ∂μ := by
    change (∫ u, f u ∂μ) = _
    rw [hprod]
    exact hi.integral_fun_prod_comp (f := fun d (x : ℝ) => x ^ v.count d)
      (fun d => (hψ d).aemeasurable)
      (fun d => (measurable_id.pow_const (v.count d)).aestronglyMeasurable)
  rw [hfactor] at hlim
  exact hlim

end TensorEngine.TPCor.RMT
