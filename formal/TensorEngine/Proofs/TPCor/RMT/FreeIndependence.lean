import Mathlib.Algebra.FreeAlgebra
import Mathlib.Probability.Independence.Integration
import TensorEngine.Proofs.Programs.Initial.Defs
import TensorEngine.Proofs.Programs.Measurable.Master
import TensorEngine.Proofs.Programs.Rate.Fourth
import TensorEngine.Proofs.Programs.Rate.Ideal
import TensorEngine.Proofs.ProgramsAS.Coupling
import TensorEngine.Proofs.TPCor.RMT.GaussianWords

open Filter MeasureTheory ProbabilityTheory
open scoped ENNReal Topology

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
  sorry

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
  sorry

/-- The sign gate is a Borel two-valued function. -/
private theorem measurable_signGate : Measurable signGate := by
  unfold signGate
  exact Measurable.ite (measurableSet_le measurable_const measurable_id)
    measurable_const measurable_const

/-- Every sign value has unit magnitude. -/
private theorem signGate_cases (x : ℝ) : signGate x = 1 ∨ signGate x = -1 := by
  unfold signGate
  split <;> simp

/-- Gaussian reflection pairs the two signs off the null set at zero. -/
private theorem integral_signGate_gaussian :
    ∫ x, signGate x ∂gaussianReal 0 1 = 0 := by
  have hzero : gaussianReal 0 1 ({0} : Set ℝ) = 0 :=
    gaussianReal_absolutelyContinuous 0 one_ne_zero Real.volume_singleton
  have hodd : (fun x : ℝ => signGate (-x)) =ᵐ[gaussianReal 0 1] fun x => -signGate x := by
    filter_upwards [measure_eq_zero_iff_ae_notMem.1 hzero] with x hx
    have hx' : x ≠ 0 := fun h => hx (Set.mem_singleton_iff.2 h)
    rcases lt_or_gt_of_ne hx' with h | h
    · simp only [signGate, if_neg h.not_ge, if_pos (show 0 ≤ -x by linarith), neg_neg]
    · simp only [signGate, if_pos h.le, if_neg (show ¬ 0 ≤ -x by linarith)]
  have h := integral_map (μ := gaussianReal 0 1) (φ := fun x : ℝ => -x) (f := signGate)
    measurable_neg.aemeasurable measurable_signGate.aestronglyMeasurable
  rw [gaussianReal_map_neg, neg_zero, integral_congr_ae hodd, integral_neg] at h
  linarith

/-- The fourth-moment rate makes each empirical sign mean vanish under any width coupling. -/
private theorem sign_input_mean_as
    (G : (n : ℕ) → Ω → Fin (n + 1) → Fin 4 → ℝ)
    (hG : ∀ n, MeasurePreserving (G n) P (Limits.weightLaw (n + 1) 4)) (w : Fin 4) :
    ASLimit P (fun n ω => (∑ i, signGate (signInput (G n ω) w i)) / ((n + 1 : ℕ) : ℝ)) 0 := by
  let ψ : (Fin 4 → ℝ) → ℝ := fun u => signGate (u w)
  have hψ : Measurable ψ := measurable_signGate.comp (measurable_pi_apply w)
  have hLp : MemLp ψ 4 (Programs.stdPi 4) :=
    MemLp.of_bound hψ.aestronglyMeasurable 1 (Eventually.of_forall fun u => by
      rcases signGate_cases (u w) with h | h <;> simp [ψ, h])
  have hmean : ∫ u, ψ u ∂Programs.stdPi 4 = 0 := by
    have heval : MeasurePreserving (fun u : Fin 4 → ℝ => u w)
        (Programs.stdPi 4) (gaussianReal 0 1) := measurePreserving_eval _ w
    have h := integral_map (μ := Programs.stdPi 4) (φ := fun u : Fin 4 → ℝ => u w)
      (f := signGate) heval.measurable.aemeasurable measurable_signGate.aestronglyMeasurable
    rw [heval.map_eq, integral_signGate_gaussian] at h
    exact h.symm
  let rows (n : ℕ) (ω : Ω) (i : Fin (n + 1)) (j : Fin 4) := signInput (G n ω) j i
  have hrows (n : ℕ) : MeasurePreserving (rows n) P
      (Measure.pi fun _ : Fin (n + 1) => Programs.stdPi 4) :=
    (sign_input_joint_law (n + 1)).comp (hG n)
  refine ProgramsAS.ae_tendsto_of_summable
    (X := fun n (u : Fin (n + 1) → Fin 4 → ℝ) =>
      (∑ i, ψ (u i)) / ((n + 1 : ℕ) : ℝ)) (c := 0)
    (fun ε hε => ?_) P rows (fun n => (hrows n).measurable) (fun n => (hrows n).map_eq)
  obtain ⟨C, hC, hbound⟩ := Rate.lln_pi_fourth_le (Programs.stdPi 4) hLp hε
  refine Rate.rateIdeal_summableRate.ofReal_inv_sq (fun _ => prob_le_one) (C := C) ?_
  intro n hn
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  calc
    _ ≤ ENNReal.ofReal (C / (((n + 1 : ℕ) : ℝ) ^ 2)) := by
      simpa only [hmean] using hbound (n + 1) (Nat.succ_pos n)
    _ ≤ ENNReal.ofReal (C / (n : ℝ) ^ 2) := by
      apply ENNReal.ofReal_le_ofReal
      refine div_le_div_of_nonneg_left hC (by positivity) (pow_le_pow_left₀ hn'.le ?_ 2)
      exact_mod_cast Nat.le_succ n

/-- The alternating centered trace is the row average of four scalar factors. -/
private theorem centered_sign_word {n : ℕ} (a b : Fin n → ℝ) :
    centeredTrace [Matrix.diagonal b, Matrix.diagonal a, Matrix.diagonal b, Matrix.diagonal a] =
      let x := (∑ i, a i) / (n : ℝ)
      let y := (∑ i, b i) / (n : ℝ)
      (∑ i, (a i - x) * ((b i - y) * ((a i - x) * (b i - y)))) / (n : ℝ) := by
  have hcenter (v : Fin n → ℝ) :
      center (Matrix.diagonal v) = Matrix.diagonal (fun i => v i - (∑ j, v j) / (n : ℝ)) := by
    simp only [center, normalizedTrace, Matrix.trace_diagonal]
    rw [← Matrix.diagonal_one', ← Matrix.diagonal_smul, ← Matrix.diagonal_sub]
    simp only [Pi.sub_apply, Pi.smul_def, Pi.one_apply, smul_eq_mul, mul_one]
  change normalizedTrace (center (Matrix.diagonal a) * (center (Matrix.diagonal b) *
    (center (Matrix.diagonal a) * (center (Matrix.diagonal b) * 1)))) = _
  simp only [mul_one, hcenter, Matrix.diagonal_mul_diagonal, normalizedTrace,
    Matrix.trace_diagonal]

/-- Two sign diagonals with vanishing empirical means have alternating centered trace tending to one. -/
private theorem centered_sign_word_tendsto (a b : (n : ℕ) → Fin (n + 1) → ℝ)
    (ha : ∀ n i, a n i = 1 ∨ a n i = -1) (hb : ∀ n i, b n i = 1 ∨ b n i = -1)
    (hx : Tendsto (fun n => (∑ i, a n i) / ((n + 1 : ℕ) : ℝ)) atTop (𝓝 0))
    (hy : Tendsto (fun n => (∑ i, b n i) / ((n + 1 : ℕ) : ℝ)) atTop (𝓝 0)) :
    Tendsto (fun n => centeredTrace
      [Matrix.diagonal (b n), Matrix.diagonal (a n), Matrix.diagonal (b n), Matrix.diagonal (a n)])
      atTop (𝓝 1) := by
  let x (n : ℕ) := (∑ i, a n i) / ((n + 1 : ℕ) : ℝ)
  let y (n : ℕ) := (∑ i, b n i) / ((n + 1 : ℕ) : ℝ)
  let f (s t : ℝ) (n : ℕ) := (s - x n) * ((t - y n) * ((s - x n) * (t - y n)))
  apply Metric.tendsto_nhds.2
  intro ε hε
  have hclose (s t : ℝ) (hst : s * (t * (s * t)) = 1) :
      ∀ᶠ n in atTop, dist (f s t n) 1 < ε / 2 := by
    have hs : Tendsto (fun n => s - x n) atTop (𝓝 s) := by
      have hc : Tendsto (fun _ : ℕ => s) atTop (𝓝 s) := tendsto_const_nhds
      simpa only [sub_zero] using hc.sub hx
    have ht : Tendsto (fun n => t - y n) atTop (𝓝 t) := by
      have hc : Tendsto (fun _ : ℕ => t) atTop (𝓝 t) := tendsto_const_nhds
      simpa only [sub_zero] using hc.sub hy
    have hf : Tendsto (f s t) atTop (𝓝 1) := by
      simpa only [f, hst] using hs.mul (ht.mul (hs.mul ht))
    exact Metric.tendsto_nhds.1 hf (ε / 2) (by linarith)
  filter_upwards [hclose 1 1 (by norm_num), hclose 1 (-1) (by norm_num),
    hclose (-1) 1 (by norm_num), hclose (-1) (-1) (by norm_num)] with n hpp hpn hnp hnn
  have hi (i : Fin (n + 1)) : |f (a n i) (b n i) n - 1| < ε / 2 := by
    rw [← Real.dist_eq]
    rcases ha n i with h | h <;> rcases hb n i with h' | h' <;> rw [h, h']
    · exact hpp
    · exact hpn
    · exact hnp
    · exact hnn
  have hn : (0 : ℝ) < ((n + 1 : ℕ) : ℝ) := by positivity
  have hlo : 1 - ε / 2 ≤ (∑ i, f (a n i) (b n i) n) / ((n + 1 : ℕ) : ℝ) := by
    apply (le_div_iff₀ hn).2
    have h := Finset.sum_le_sum (s := Finset.univ) fun i _ =>
      (show 1 - ε / 2 ≤ f (a n i) (b n i) n by linarith [(abs_lt.mp (hi i)).1])
    simpa [nsmul_eq_mul, mul_comm] using h
  have hhi : (∑ i, f (a n i) (b n i) n) / ((n + 1 : ℕ) : ℝ) ≤ 1 + ε / 2 := by
    apply (div_le_iff₀ hn).2
    have h := Finset.sum_le_sum (s := Finset.univ) fun i _ =>
      (show f (a n i) (b n i) n ≤ 1 + ε / 2 by linarith [(abs_lt.mp (hi i)).2])
    simpa [nsmul_eq_mul, mul_comm] using h
  rw [centered_sign_word, Real.dist_eq, abs_lt]
  change -ε < (∑ i, f (a n i) (b n i) n) / ((n + 1 : ℕ) : ℝ) - 1 ∧
    (∑ i, f (a n i) (b n i) n) / ((n + 1 : ℕ) : ℝ) - 1 < ε
  constructor <;> linarith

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
  intro A word
  have htrace : ASLimit P (fun n ω => centeredTrace (word.map (A n ω))) 1 := by
    unfold ASLimit
    filter_upwards [sign_input_mean_as G hG 0, sign_input_mean_as G hG 1] with ω h₀ h₁
    exact centered_sign_word_tendsto
      (fun n i => signGate (signInput (G n ω) 0 i))
      (fun n i => signGate (signInput (G n ω) 1 i))
      (fun n i => signGate_cases _) (fun n i => signGate_cases _) h₀ h₁
  refine ⟨htrace, ?_⟩
  intro hfree
  have hchain : ([1, 0, 1, 0] : List (Fin 4)).IsChain (fun a b => a ≠ b) := by decide
  have hzero : ASLimit P (fun n ω => centeredTrace (word.map (A n ω))) 0 :=
    hfree word rfl hchain
  unfold ASLimit at htrace hzero
  obtain ⟨ω, h₁, h₀⟩ := (htrace.and hzero).exists
  exact one_ne_zero (tendsto_nhds_unique h₁ h₀)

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
  sorry

end TensorEngine.TPCor.RMT
