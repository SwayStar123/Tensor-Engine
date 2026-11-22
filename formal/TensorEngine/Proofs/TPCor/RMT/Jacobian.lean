import Mathlib.Analysis.Calculus.Deriv.Comp
import Mathlib.Analysis.Calculus.FDeriv.Prod
import Mathlib.Analysis.Matrix.PosDef
import Mathlib.Data.List.OfFn
import Mathlib.Topology.Algebra.Module.FiniteDimension
import TensorEngine.OpsReal
import TensorEngine.Proofs.CLT.GaussianMeanDerivative
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.TangentCone.Real
import TensorEngine.Proofs.Limits.Defs
import TensorEngine.Proofs.ProgramsAS.Cor
import TensorEngine.Proofs.Rates.MeasMs
import Mathlib.MeasureTheory.Integral.RieszMarkovKakutani.Real
import Mathlib.MeasureTheory.Measure.LevyProkhorovMetric
import Mathlib.MeasureTheory.Measure.Prokhorov
import Mathlib.Topology.Order.ProjIcc
import TensorEngine.Proofs.BlockDepthTwo.HalfIntervals
import TensorEngine.Proofs.Programs.OuterAS.Concentration
import TensorEngine.Proofs.TPCor.RMT.FreeProductMoments
import TensorEngine.Proofs.VardimRate.Witnesses

open MeasureTheory ProbabilityTheory Filter
open scoped Topology

noncomputable section

namespace TensorEngine.TPCor.RMT

variable {d n : ℕ}

/-- The square weights start after the fixed-fan-in input layer of Limits.pre [J:27–39]. -/
def bodyRaw (d n : ℕ) : (s : ℕ) → Limits.Space d n (s + 1) → Fin s → Square n
  | 0, _ => Fin.elim0
  | s + 1, p => Fin.snoc (α := fun _ => Square n) (bodyRaw d n s p.1) (Matrix.of p.2)

def gates (φ g : ℝ → ℝ) (x : Fin d → ℝ) :
    (s : ℕ) → Limits.Space d n (s + 1) → Fin s → Fin n → ℝ
  | 0, _ => Fin.elim0
  | s + 1, p => Fin.snoc (α := fun _ => Fin n → ℝ) (gates φ g x s p.1)
      (fun i => g (Limits.pre d n 1 φ x s p.1 i))

theorem gates_apply (φ g : ℝ → ℝ) (x : Fin d → ℝ) (s : ℕ) (p : Limits.Space d n (s + 1))
    (j : Fin s) (i : Fin n) : gates φ g x s p j i = g (gates φ id x s p j i) := by
  induction s with
  | zero => exact Fin.elim0 j
  | succ s ih =>
    refine Fin.lastCases ?_ (fun k => ?_) j
    · simp only [gates, Fin.snoc_last, id_eq]
    · simpa only [gates, Fin.snoc_castSucc] using ih p.1 k

/-- The ordered body product uses the supplied gate at each executed preactivation. -/
def bodyGateProduct (φ g : ℝ → ℝ) (x : Fin d → ℝ) (s : ℕ) (p : Limits.Space d n (s + 1)) :
    Square n :=
  ((List.ofFn fun j : Fin s => ((Real.sqrt n)⁻¹ • bodyRaw d n s p j) *
    Matrix.diagonal (gates φ g x s p j)).reverse).prod

def bodyGram (φ g : ℝ → ℝ) (x : Fin d → ℝ) (s : ℕ) (p : Limits.Space d n (s + 1)) : Square n :=
  let J := bodyGateProduct φ g x s p
  J.conjTranspose * J

theorem bodyGram_hermitian (φ g : ℝ → ℝ) (x : Fin d → ℝ) (s : ℕ) (p : Limits.Space d n (s + 1)) :
    (bodyGram φ g x s p).IsHermitian := Matrix.isHermitian_conjTranspose_mul_self _

def bodyMap (φ : ℝ → ℝ) : (s : ℕ) → Limits.Space d n (s + 1) → (Fin n → ℝ) → Fin n → ℝ
  | 0, _ => id
  | s + 1, p => fun h => Ops.linear ((Real.sqrt n)⁻¹) p.2 (fun i => φ (bodyMap φ s p.1 h i))

def firstPre (φ : ℝ → ℝ) (x : Fin d → ℝ) : (s : ℕ) → Limits.Space d n (s + 1) → Fin n → ℝ
  | 0, p => Limits.pre d n 1 φ x 0 p
  | s + 1, p => firstPre φ x s p.1

def derivativeMatrix (φ : ℝ → ℝ) (x : Fin d → ℝ) (s : ℕ) (p : Limits.Space d n (s + 1)) : Square n :=
  Matrix.of fun i j => (fderiv ℝ (bodyMap φ s p) (firstPre φ x s p)) (Pi.single j 1) i

/-- Evaluating the body at the first preactivation recovers the executed forward pass. -/
private theorem bodyMap_firstPre (φ : ℝ → ℝ) (x : Fin d → ℝ) (s : ℕ)
    (p : Limits.Space d n (s + 1)) :
    bodyMap φ s p (firstPre φ x s p) = Limits.pre d n 1 φ x s p := by
  induction s with
  | zero => rfl
  | succ s ih =>
    change Ops.linear ((Real.sqrt n)⁻¹) p.2
        (fun i => φ (bodyMap φ s p.1 (firstPre φ x s p.1) i)) =
      Ops.linear (1 / Real.sqrt n) p.2 (fun i => φ (Limits.pre d n 1 φ x s p.1 i))
    rw [ih p.1, one_div]

/-- The final layer acts on the left of the preceding product. -/
private theorem bodyGateProduct_succ (φ g : ℝ → ℝ) (x : Fin d → ℝ) (s : ℕ)
    (p : Limits.Space d n (s + 2)) :
    bodyGateProduct φ g x (s + 1) p =
      (((Real.sqrt n)⁻¹ • (Matrix.of p.2 : Square n)) * Matrix.diagonal (gates φ g x (s + 1) p (Fin.last s))) *
        bodyGateProduct φ g x s p.1 := by
  simp only [bodyGateProduct, List.ofFn_succ', List.concat_eq_append, List.reverse_append,
    List.reverse_singleton, List.singleton_append, List.prod_cons, bodyRaw, gates,
    Fin.snoc_castSucc, Fin.snoc_last]

/-- At differentiable executed preactivations the matrix product is the derivative of the body [J:27–36]. -/
theorem bodyGateProduct_derivative (φ g : ℝ → ℝ) (x : Fin d → ℝ) (s : ℕ) (p : Limits.Space d n (s + 1))
    (hg : ∀ j i, HasDerivAt φ (g (gates φ id x s p j i)) (gates φ id x s p j i)) :
    ∃ L : (Fin n → ℝ) →L[ℝ] (Fin n → ℝ), HasFDerivAt (bodyMap φ s p) L (firstPre φ x s p) ∧
      ∀ v, L v = (bodyGateProduct φ g x s p).mulVec v := by
  induction s with
  | zero =>
    refine ⟨ContinuousLinearMap.id ℝ (Fin n → ℝ), (ContinuousLinearMap.id ℝ _).hasFDerivAt, ?_⟩
    intro v
    change v = (bodyGateProduct φ g x 0 p).mulVec v
    simp only [bodyGateProduct, List.ofFn_zero, List.reverse_nil, List.prod_nil, Matrix.one_mulVec]
  | succ s ih =>
    obtain ⟨L, hL, hLv⟩ := ih p.1 (fun j i => by
      simpa only [gates, Fin.snoc_castSucc] using hg j.castSucc i)
    let h := firstPre φ x s p.1
    let z := Limits.pre d n 1 φ x s p.1
    let b := gates φ g x (s + 1) p (Fin.last s)
    let D : (Fin n → ℝ) →L[ℝ] (Fin n → ℝ) :=
      ContinuousLinearMap.pi fun i => b i • (ContinuousLinearMap.proj i : (Fin n → ℝ) →L[ℝ] ℝ)
    have hb (i : Fin n) : HasDerivAt φ (b i) (z i) := by
      simpa only [b, z, gates, Fin.snoc_last, id_eq] using hg (Fin.last s) i
    have hAct : HasFDerivAt (fun (v : Fin n → ℝ) i => φ (v i)) D (bodyMap φ s p.1 h) := by
      rw [show bodyMap φ s p.1 h = z from bodyMap_firstPre φ x s p.1]
      exact hasFDerivAt_pi.2 fun i => (hb i).comp_hasFDerivAt z (hasFDerivAt_apply i z)
    have hDv (v : Fin n → ℝ) : D v = (Matrix.diagonal b).mulVec v := by
      funext i
      change b i * v i = (Matrix.diagonal b).mulVec v i
      exact (Matrix.mulVec_diagonal b v i).symm
    let A : Square n := (Real.sqrt n)⁻¹ • Matrix.of p.2
    let W : (Fin n → ℝ) →L[ℝ] (Fin n → ℝ) := LinearMap.toContinuousLinearMap (Matrix.toLin' A)
    have hWv (v : Fin n → ℝ) : W v = A.mulVec v := Matrix.toLin'_apply A v
    have hW : Ops.linear ((Real.sqrt n)⁻¹) p.2 = W := by
      funext v i
      refine Eq.trans ?_ (congrFun (hWv v) i).symm
      change Ops.linear ((Real.sqrt n)⁻¹) p.2 v i =
        (((Real.sqrt n)⁻¹ • Matrix.of p.2 : Square n).mulVec v) i
      simp only [Ops.linear_apply, Matrix.mulVec, dotProduct, Matrix.smul_apply,
        Matrix.of_apply, smul_eq_mul, Finset.sum_mul]
      exact Finset.sum_congr rfl fun j _ => by ring
    refine ⟨W.comp (D.comp L), ?_, ?_⟩
    · change HasFDerivAt (fun v => Ops.linear ((Real.sqrt n)⁻¹) p.2
        (fun i => φ (bodyMap φ s p.1 v i))) _ h
      rw [hW]
      exact W.hasFDerivAt.comp h (hAct.comp h hL)
    · intro v
      change W (D (L v)) = (bodyGateProduct φ g x (s + 1) p).mulVec v
      rw [hWv, hDv, hLv, bodyGateProduct_succ]
      exact (Matrix.mulVec_mulVec _ A (Matrix.diagonal b)).trans
        (Matrix.mulVec_mulVec v (A * Matrix.diagonal b) (bodyGateProduct φ g x s p.1))

def gateMoment (φ g : ℝ → ℝ) (x : Fin d → ℝ) (j k : ℕ) : ℝ :=
  let q := Limits.kernel 1 φ ((∑ i, x i ^ 2) / d) j
  Limits.gaussAvg (fun z => g z ^ (2 * k)) q.toNNReal

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [probP : IsProbabilityMeasure P]

structure MLPDraw (P : Measure Ω) (d s : ℕ) where
  raw : (n : ℕ) → Ω → Limits.Space d (n + 1) (s + 1)
  law : ∀ n, MeasurePreserving (raw n) P (Limits.law d (n + 1) (s + 1))

/-- Flattening the square layers preserves the Gaussian mass of every coordinate rectangle. -/
private theorem bodyRaw_measurePreserving (d n s : ℕ) :
    MeasurePreserving (fun (p : Limits.Space d n (s + 1)) (a : Programs.Idx s n) =>
      bodyRaw d n s p a.1 a.2.1 a.2.2) (Limits.law d n (s + 1)) (Programs.matsLaw s n) := by
  induction s with
  | zero =>
    letI : IsProbabilityMeasure (Limits.law d n 1) := by
      change IsProbabilityMeasure ((Measure.dirac ()).prod (Limits.weightLaw n d))
      unfold Limits.weightLaw
      infer_instance
    let emptySample : Programs.Idx 0 n → ℝ := fun a => Fin.elim0 a.1
    have hsample : (fun (p : Limits.Space d n 1) (a : Programs.Idx 0 n) =>
        bodyRaw d n 0 p a.1 a.2.1 a.2.2) = fun _ => emptySample := by
      funext p a
      exact Fin.elim0 a.1
    rw [hsample, Programs.matsLaw, Measure.pi_of_empty _ emptySample]
    exact ⟨measurable_const, by rw [Measure.map_const, measure_univ, one_smul]⟩
  | succ s ih =>
    let sample := fun (p : Limits.Space d n (s + 2)) (a : Programs.Idx (s + 1) n) =>
      bodyRaw d n (s + 1) p a.1 a.2.1 a.2.2
    have hfst : Measurable (fun p : Limits.Space d n (s + 2) => p.1) := measurable_fst
    have hsnd : Measurable (fun p : Limits.Space d n (s + 2) => p.2) := measurable_snd
    have hm : Measurable sample := by
      refine measurable_pi_iff.2 ?_
      rintro ⟨k, i, j⟩
      refine Fin.lastCases ?_ (fun l => ?_) k
      · simp only [sample, bodyRaw, Fin.snoc_last, Matrix.of_apply]
        exact (measurable_pi_apply j).comp ((measurable_pi_apply i).comp hsnd)
      · simpa only [sample, bodyRaw, Fin.snoc_castSucc, Function.comp_def] using
          (measurable_pi_apply ((l, i, j) : Programs.Idx s n)).comp (ih.measurable.comp hfst)
    haveI : IsProbabilityMeasure (Limits.weightLaw n (Limits.fanIn d n (s + 1))) := by
      unfold Limits.weightLaw
      infer_instance
    change MeasurePreserving sample (Limits.law d n (s + 2))
      (Measure.pi fun _ : Programs.Idx (s + 1) n => gaussianReal 0 1)
    refine ⟨hm, ?_⟩
    symm
    apply Measure.pi_eq
    intro t ht
    let earlier : Programs.Idx s n → Set ℝ := fun a => t (a.1.castSucc, a.2)
    let last : Fin n → Set (Fin (Limits.fanIn d n (s + 1)) → ℝ) :=
      fun i => Set.univ.pi (fun j => t (Fin.last s, i, j))
    let earlierSample := fun (p : Limits.Space d n (s + 1)) (a : Programs.Idx s n) =>
      bodyRaw d n s p a.1 a.2.1 a.2.2
    have hbox :
        sample ⁻¹' Set.univ.pi t = (earlierSample ⁻¹' Set.univ.pi earlier) ×ˢ Set.univ.pi last := by
      ext p
      simp only [Set.mem_preimage, Set.mem_prod, earlier, last, Set.mem_univ_pi]
      constructor
      · intro hp
        refine ⟨fun a _ => ?_, fun i _ j _ => ?_⟩
        · simpa only [sample, earlierSample, bodyRaw, Fin.snoc_castSucc] using hp (a.1.castSucc, a.2)
        · have h := hp (Fin.last s, i, j)
          simp only [sample, bodyRaw, Fin.snoc_last] at h
          exact h
      · rintro ⟨hp, hw⟩ ⟨k, i, j⟩
        refine Fin.lastCases ?_ (fun l => ?_) k
        · simp only [sample, bodyRaw, Fin.snoc_last]
          exact hw i trivial j trivial
        · simpa only [sample, earlierSample, bodyRaw, Fin.snoc_castSucc] using hp (l, i, j) trivial
    have he : MeasurableSet (Set.univ.pi earlier) := MeasurableSet.univ_pi fun a => ht (a.1.castSucc, a.2)
    rw [Measure.map_apply hm (MeasurableSet.univ_pi ht), hbox]
    have hpp := Measure.prod_prod (μ := Limits.law d n (s + 1))
      (ν := Limits.weightLaw n (Limits.fanIn d n (s + 1))) (earlierSample ⁻¹' Set.univ.pi earlier)
      (Set.univ.pi last)
    refine hpp.trans ?_
    rw [← Measure.map_apply (f := earlierSample) ih.measurable he, ih.map_eq]
    simp only [Programs.matsLaw, Limits.weightLaw, earlier, last]
    simp_rw [Measure.pi_pi, Fintype.prod_prod_type]
    rw [Fin.prod_univ_castSucc]
    rfl

/-- A marginal of the executed product law supplies exactly the independent body matrices [J:39]. -/
theorem body_weight_law {s : ℕ} (X : MLPDraw P d s) (n : ℕ) :
    MeasurePreserving (fun ω (a : Programs.Idx s (n + 1)) =>
      bodyRaw d (n + 1) s (X.raw n ω) a.1 a.2.1 a.2.2) P (Programs.matsLaw s (n + 1)) := by
  exact (bodyRaw_measurePreserving d (n + 1) s).comp (X.law n)

/-- The gate may be a bounded Borel version of a weak derivative, including a specified value at an atom. -/
structure GateData (φ g : ℝ → ℝ) : Prop where
  activation_measurable : Measurable φ
  activation_growth : ∃ C : ℝ, ∃ p : ℕ, ∀ x, |φ x| ≤ C * (1 + |x|) ^ p
  gate_measurable : Measurable g
  gate_bound : ∃ R : ℝ, ∀ x, |g x| ≤ R

section Forward

open Limits Rate
open scoped ENNReal

/-- At a variance atom the empirical variance must eventually equal zero exactly. -/
private def varianceNhds (q : ℝ) : Filter ℝ := if q = 0 then pure q else 𝓝 q

/-- The input energy concentrates in every relevant neighborhood of the population variance. -/
private def inputEnergyRate (φ : ℝ → ℝ) (x : Fin d → ℝ) (l : ℕ) (q : ℝ) : Prop :=
  ∀ U ∈ varianceNhds q, InvSqRate fun n => law d (n + 1) l
    {p | Ops.meanSquare _ (post d (n + 1) 1 φ x l p) ∉ U}

/-- Integrate a conditional iid row bound against the executed prefix law. -/
private lemma pre_event_rate {φ : ℝ → ℝ} (hφ : Measurable φ) {x : Fin d → ℝ} {l : ℕ}
    {q : ℝ} (hQ : inputEnergyRate φ x l q) (B : (m : ℕ) → Set (Fin m → ℝ))
    (hB : ∀ m, MeasurableSet (B m)) {C : ℝ≥0∞} (hC : C ≠ ⊤)
    (h : ∀ᶠ v in varianceNhds q, ∀ m : ℕ, 0 < m →
      (Measure.pi fun _ : Fin m => gaussianReal 0 v.toNNReal) (B m) ≤ C / (m : ℝ≥0∞) ^ 2) :
    InvSqRate fun n => law d (n + 1) (l + 1) (pre d (n + 1) 1 φ x l ⁻¹' B (n + 1)) := by
  let U : Set ℝ := {v | ∀ m : ℕ, 0 < m →
    (Measure.pi fun _ : Fin m => gaussianReal 0 v.toNNReal) (B m) ≤ C / (m : ℝ≥0∞) ^ 2}
  refine rateIdeal_invSqRate.mono ?_ (rateIdeal_invSqRate.add (hQ U h)
    (rateIdeal_invSqRate.inv_sq C hC))
  intro n
  let m := n + 1
  let μ := law d m l
  let a := post d m 1 φ x l
  let bad : Set (Space d m l) := {p | Ops.meanSquare _ (a p) ∉ U}
  let E := toMeasurable μ bad
  let b := C / (m : ℝ≥0∞) ^ 2
  have hpre := Rates.measurable_pre d m 1 hφ x l
  have hmap (p : Space d m l) : MeasurePreserving (fun W => pre d m 1 φ x l (p, W))
      (weightLaw m (fanIn d m l)) (Measure.pi fun _ : Fin m =>
        gaussianReal 0 (Ops.meanSquare _ (a p)).toNNReal) := by
    refine ⟨hpre.comp measurable_prodMk_left, ?_⟩
    simpa only [pre, factor_sq_sum, one_pow, one_mul, a] using
      (map_linear_gaussian (m := m) (1 / Real.sqrt (fanIn d m l)) (a p))
  let pre' : Space d m l × (Fin m → Fin (fanIn d m l) → ℝ) → Fin m → ℝ := pre d m 1 φ x l
  change (μ.prod (weightLaw m (fanIn d m l))) (pre' ⁻¹' B m) ≤
    μ bad + C / ((n : ℝ≥0∞) + 1) ^ 2
  rw [show (n : ℝ≥0∞) + 1 = (m : ℝ≥0∞) by simp [m]]
  have hpa := Measure.prod_apply (μ := μ) (ν := weightLaw m (fanIn d m l))
    (s := pre' ⁻¹' B m) (hpre (hB m))
  refine hpa.trans_le ?_
  calc
    _ ≤ ∫⁻ p, E.indicator 1 p + b ∂μ := by
      apply lintegral_mono
      intro p
      beta_reduce
      by_cases hp : p ∈ E
      · rw [Set.indicator_of_mem hp]
        exact prob_le_one.trans (le_add_of_nonneg_right zero_le)
      · rw [Set.indicator_of_notMem hp, zero_add]
        have hu : Ops.meanSquare _ (a p) ∈ U := by
          by_contra hb
          exact hp (subset_toMeasurable μ bad hb)
        change (weightLaw m _) ((fun W => pre d m 1 φ x l (p, W)) ⁻¹' B m) ≤ b
        rw [(hmap p).measure_preimage (hB m).nullMeasurableSet]
        exact hu m (Nat.zero_lt_succ n)
    _ = μ bad + b := by
      rw [lintegral_add_right _ measurable_const, lintegral_indicator_one (measurableSet_toMeasurable μ bad),
        lintegral_const, measure_univ, mul_one, measure_toMeasurable]

/-- Borel Gaussian averages vary continuously at positive variance and are evaluated exactly at the atom. -/
private lemma gaussAvg_variance_tendsto {f : ℝ → ℝ} (hm : Measurable f) {C : ℝ} {p : ℕ}
    (hf : ∀ z, |f z| ≤ C * (1 + |z| ^ p)) {q : ℝ} (hq : 0 ≤ q) :
    Tendsto (fun v : ℝ => gaussAvg f v.toNNReal) (varianceNhds q) (𝓝 (gaussAvg f q.toNNReal)) := by
  by_cases hz : q = 0
  · rw [varianceNhds, if_pos hz]
    exact tendsto_pure_nhds _ _
  · rw [varianceNhds, if_neg hz]
    exact (CLT.gaussAvg_hasDerivAt hm hf (lt_of_le_of_ne hq (Ne.symm hz))).continuousAt

/-- The conditional fourth-moment bound gives summable tails for a fixed Borel forward test. -/
private lemma pre_test_rate {φ f : ℝ → ℝ} (hφ : Measurable φ) {x : Fin d → ℝ} {l : ℕ}
    {q : ℝ} (hq : 0 ≤ q) (hQ : inputEnergyRate φ x l q) (hm : Measurable f) {C : ℝ} {p : ℕ}
    (hf : ∀ z, |f z| ≤ C * (1 + |z| ^ p)) (ε : ℝ) (hε : 0 < ε) :
    InvSqRate fun n => law d (n + 1) (l + 1)
      {u | ε ≤ |(∑ i, f (pre d (n + 1) 1 φ x l u i)) / (n + 1 : ℕ) - gaussAvg f q.toNNReal|} := by
  let G := fun v : ℝ => gaussAvg f v.toNNReal
  let F := fun z : ℝ => (f z ^ 2) ^ 2
  let H := fun v : ℝ => gaussAvg F v.toNNReal
  have hmF : Measurable F := (hm.pow_const 2).pow_const 2
  have hfF := growth_sq (growth_sq hf)
  have hG : Tendsto G (varianceNhds q) (𝓝 (G q)) := gaussAvg_variance_tendsto hm hf hq
  have hH : Tendsto H (varianceNhds q) (𝓝 (H q)) := gaussAvg_variance_tendsto hmF hfF hq
  let K := 8 ^ 4 * (H q + 1) / (ε / 2) ^ 4
  let B := fun m : ℕ => {y : Fin m → ℝ | ε ≤ |(∑ i, f (y i)) / m - G q|}
  refine pre_event_rate hφ hQ B (fun m => measurableSet_le measurable_const
    (((Finset.measurable_sum _ fun i _ => hm.comp (measurable_pi_apply i)).div_const _).sub_const _).abs)
    (C := ENNReal.ofReal K) ENNReal.ofReal_ne_top ?_
  filter_upwards [(Metric.tendsto_nhds.mp hG) _ (half_pos hε),
    hH.eventually (Iio_mem_nhds (by linarith : H q < H q + 1))] with v hmean hfour
  have hmean' : |G v - G q| < ε / 2 := by simpa only [Real.dist_eq] using hmean
  intro m hmpos
  let ν := gaussianReal 0 v.toNNReal
  have he (z : ℝ) : |f z| ^ 4 = F z := by
    change |f z| ^ 4 = (f z ^ 2) ^ 2
    rw [show (4 : ℕ) = 2 * 2 from rfl, pow_mul, sq_abs]
  have hint : Integrable F ν := integrable_of_growth hmF hfF _
  have hL : MemLp f 4 ν := by
    refine (integrable_norm_rpow_iff hm.aestronglyMeasurable (by norm_num) (by norm_num)).1 ?_
    have hp : (4 : ENNReal).toReal = ((4 : ℕ) : ℝ) := by norm_num
    simpa only [hp, Real.rpow_natCast, Real.norm_eq_abs, he] using hint
  have htail := VardimReal.Forward.iid_average_tail_even ν f (s := 2) (by norm_num) hm
    (by convert hL using 1 <;> norm_num) (half_pos hε) hmpos
  rw [show 4 * ((2 : ℕ) : ℝ) = 8 by norm_num] at htail
  have hsub : B m ⊆ {y : Fin m → ℝ | ε / 2 ≤ |(∑ i, f (y i)) / m - G v|} := by
    intro y hy
    change ε ≤ |(∑ i, f (y i)) / m - G q| at hy
    change ε / 2 ≤ _
    linarith only [hy, hmean', abs_sub_le ((∑ i, f (y i)) / m) (G v) (G q)]
  rw [← ofReal_div_sq K hmpos.ne']
  refine (measure_mono hsub).trans (htail.trans (ENNReal.ofReal_le_ofReal ?_))
  change 8 ^ 4 * (∫ z, |f z| ^ 4 ∂ν) / ((ε / 2) ^ 4 * (m : ℝ) ^ 2) ≤ K / (m : ℝ) ^ 2
  simp_rw [he]
  rw [← div_div]
  exact div_le_div_of_nonneg_right (div_le_div_of_nonneg_right
    (mul_le_mul_of_nonneg_left (le_of_lt (show H v < H q + 1 from hfour)) (by norm_num))
    (by positivity)) (sq_nonneg _)

/-- With matching variance type, all finite rows avoid any fixed null set of the limit law. -/
private lemma pre_null_rate {φ : ℝ → ℝ} (hφ : Measurable φ) {x : Fin d → ℝ} {l : ℕ}
    {q : ℝ} (hq : 0 ≤ q) (hQ : inputEnergyRate φ x l q) {B : Set ℝ}
    (hB : MeasurableSet B) (hnull : gaussianReal 0 q.toNNReal B = 0) :
    InvSqRate fun n => law d (n + 1) (l + 1)
      {p | ∃ i, pre d (n + 1) 1 φ x l p i ∈ B} := by
  let hits := fun m : ℕ => {y : Fin m → ℝ | ∃ i, y i ∈ B}
  have eh (m : ℕ) : hits m = ⋃ i : Fin m, (fun y : Fin m → ℝ => y i) ⁻¹' B := by
    ext y
    simp [hits]
  have hm (m : ℕ) : MeasurableSet (hits m) := by
    rw [eh]
    exact MeasurableSet.iUnion fun i => (measurable_pi_apply i) hB
  refine pre_event_rate hφ hQ hits hm (C := 0) (by simp) ?_
  have hv : ∀ᶠ v in varianceNhds q, gaussianReal 0 v.toNNReal B = 0 := by
    by_cases hz : q = 0
    · simpa only [varianceNhds, if_pos hz, eventually_pure] using hnull
    · have hpos := lt_of_le_of_ne hq (Ne.symm hz)
      have hvol := gaussianReal_absolutelyContinuous' 0 (Real.toNNReal_pos.mpr hpos).ne' hnull
      rw [varianceNhds, if_neg hz]
      filter_upwards [Ioi_mem_nhds hpos] with v hv
      exact gaussianReal_absolutelyContinuous 0 (Real.toNNReal_pos.mpr hv).ne' hvol
  filter_upwards [hv] with v hv
  intro m _
  rw [eh, measure_iUnion_null (fun i => Measure.pi_eval_preimage_null (μ := fun _ : Fin m =>
    gaussianReal 0 v.toNNReal) (i := i) hv)]
  exact zero_le

/-- The forward variance recursion propagates concentration, including exact collapse at a zero kernel. -/
private lemma post_energy_rate {φ g : ℝ → ℝ} (hg : GateData φ g) (x : Fin d → ℝ) (l : ℕ) :
    inputEnergyRate φ x l (kernel 1 φ (Ops.meanSquare d x) l) := by
  obtain ⟨C, p, hφ⟩ := hg.activation_growth
  have hC : 0 ≤ C := by simpa using (abs_nonneg _).trans (hφ 0)
  have hpoly (z : ℝ) : |φ z| ≤ (C * 2 ^ p) * (1 + |z| ^ p) := by
    refine (hφ z).trans ?_
    rw [mul_assoc]
    exact mul_le_mul_of_nonneg_left (by simpa using one_add_pow_le |z| (abs_nonneg z) p) hC
  induction l with
  | zero =>
    intro U hU
    have hx : Ops.meanSquare d x ∈ U := by
      simp only [kernel, one_pow, one_mul, varianceNhds] at hU
      split at hU
      · exact hU
      · exact mem_of_mem_nhds hU
    refine ⟨0, by simp, fun n _ => ?_⟩
    simp [post, fanIn, hx]
  | succ l ih =>
    let q := kernel 1 φ (Ops.meanSquare d x) l
    let Q := gaussAvg (fun z => φ z ^ 2) q.toNNReal
    have hq : 0 ≤ q := kernel_nonneg 1 φ (Ops.meanSquare_nonneg d x) l
    have eQ : kernel 1 φ (Ops.meanSquare d x) (l + 1) = Q := by simp [kernel, Q, q]
    rw [eQ]
    intro U hU
    by_cases hz : Q = 0
    · have h0 : (0 : ℝ) ∈ U := by simpa [varianceNhds, hz] using hU
      have hvan : ∀ᵐ z ∂gaussianReal 0 q.toNNReal, φ z ^ 2 = 0 :=
        (integral_eq_zero_iff_of_nonneg (fun z => sq_nonneg (φ z))
          (integrable_of_growth (hg.activation_measurable.pow_const 2) (growth_sq hpoly) _)).1 hz
      have hn := pre_null_rate hg.activation_measurable hq ih
        (B := {z | φ z ^ 2 ≠ 0}) (measurableSet_eq_fun (hg.activation_measurable.pow_const 2) measurable_const).compl
        (measure_eq_zero_iff_ae_notMem.2 (hvan.mono fun _ h hn => hn h))
      refine rateIdeal_invSqRate.mono (fun n => measure_mono ?_) hn
      intro u hu
      by_contra h
      have hrow (i : Fin (n + 1)) : φ (pre d (n + 1) 1 φ x l u i) ^ 2 = 0 := by
        by_contra hi
        exact h ⟨i, hi⟩
      apply hu
      rw [Ops.meanSquare_eq]
      change (∑ i, φ (pre d (n + 1) 1 φ x l u i) ^ 2) / (n + 1 : ℕ) ∈ U
      simpa only [hrow, Finset.sum_const_zero, zero_div] using h0
    · have hN : U ∈ 𝓝 Q := by simpa [varianceNhds, hz] using hU
      obtain ⟨ε, hε, hball⟩ := Metric.mem_nhds_iff.mp hN
      have ht := pre_test_rate hg.activation_measurable hq ih (hg.activation_measurable.pow_const 2)
        (growth_sq hpoly) ε hε
      refine rateIdeal_invSqRate.mono (fun n => measure_mono ?_) ht
      intro u hu
      rw [Set.mem_setOf_eq]
      apply le_of_not_gt
      intro h
      apply hu
      rw [Ops.meanSquare_eq]
      apply hball
      rw [Metric.mem_ball, Real.dist_eq]
      exact h

/-- Each gate reads a prefix draw with the original product law. -/
private lemma gate_prefix_draw {s : ℕ} (X : MLPDraw P d s) (φ g : ℝ → ℝ) (x : Fin d → ℝ)
    (j : Fin s) : ∃ Y : MLPDraw P d j.val, ∀ n ω i,
      gates φ g x s (X.raw n ω) j i = g (pre d (n + 1) 1 φ x j (Y.raw n ω) i) := by
  induction s with
  | zero => exact j.elim0
  | succ s ih =>
    let Z : MLPDraw P d s := ⟨fun n ω => (X.raw n ω).1, fun n => by
      haveI : IsProbabilityMeasure (weightLaw (n + 1) (fanIn d (n + 1) (s + 1))) := by
        unfold weightLaw
        infer_instance
      have h1 := measurePreserving_fst (μ := law d (n + 1) (s + 1))
        (ν := weightLaw (n + 1) (fanIn d (n + 1) (s + 1)))
      exact h1.comp (X.law n)⟩
    refine Fin.lastCases ?_ (fun a => ?_) j
    · exact ⟨Z, fun n ω i => by simp [gates, Z, Fin.snoc_last]⟩
    · obtain ⟨Y, hY⟩ := ih Z a
      refine ⟨Y, fun n ω i => ?_⟩
      rw [show gates φ g x (s + 1) (X.raw n ω) a.castSucc i = gates φ g x s (X.raw n ω).1 a i by
        simp only [gates, Fin.snoc_castSucc]]
      exact hY n ω i

end Forward

/-- Gaussian layers avoid derivative exceptions except at zero-variance inputs [N:60–71, J:73–76]. -/
theorem bodyGateProduct_eq_derivative_as {s : ℕ} (X : MLPDraw P d s) (hd : 0 < d) {φ g : ℝ → ℝ}
    (hg : GateData φ g) (x : Fin d → ℝ) (hder : ∀ᵐ z ∂volume, HasDerivAt φ (g z) z)
    (hzero : ∀ j : Fin s, 0 < Limits.kernel 1 φ ((∑ i, x i ^ 2) / d) j ∨ HasDerivAt φ (g 0) 0) :
    ∀ᵐ ω ∂P, ∀ᶠ n in atTop,
      let p := X.raw n ω
      DifferentiableAt ℝ (bodyMap φ s p) (firstPre φ x s p) ∧
        derivativeMatrix φ x s p = bodyGateProduct φ g x s p := by
  classical
  have hgate (j : Fin s) : ∀ᵐ ω ∂P, ∀ᶠ n in atTop, ∀ i,
      HasDerivAt φ (g (gates φ id x s (X.raw n ω) j i)) (gates φ id x s (X.raw n ω) j i) := by
    obtain ⟨Y, hY⟩ := gate_prefix_draw X φ id x j
    let q := Limits.kernel 1 φ (Ops.meanSquare d x) j
    have hq : 0 ≤ q := Limits.kernel_nonneg 1 φ (Ops.meanSquare_nonneg d x) j
    have hgood : ∀ᵐ z ∂gaussianReal 0 q.toNNReal, HasDerivAt φ (g z) z := by
      by_cases hpos : 0 < q
      · exact (gaussianReal_absolutelyContinuous 0 (Real.toNNReal_pos.mpr hpos).ne').ae_le hder
      · have heq : q = 0 := le_antisymm (le_of_not_gt hpos) hq
        rw [heq, Real.toNNReal_zero, gaussianReal_zero_var, ae_dirac_eq]
        exact (hzero j).resolve_left (by simpa only [q, Ops.meanSquare_eq] using hpos)
    obtain ⟨B, hsub, hB, hnull⟩ := exists_measurable_superset_of_null (ae_iff.mp hgood)
    let bad := fun n => {p | ∃ i, Limits.pre d (n + 1) 1 φ x j p i ∈ B}
    have hr : Rate.InvSqRate (fun n => Limits.law d (n + 1) (j.val + 1) (bad n)) :=
      pre_null_rate hg.activation_measurable hq (post_energy_rate hg x j) hB hnull
    have ha := ProgramsAS.ae_eventually_of_summable (A := bad)
      (Rate.invSq_summable (fun _ => prob_le_one) hr) P Y.raw
      (fun n => (Y.law n).measurable) (fun n => (Y.law n).map_eq)
    filter_upwards [ha] with ω hω
    filter_upwards [hω] with n hn
    intro i
    rw [hY n ω i]
    by_contra h
    exact hn ⟨i, hsub h⟩
  filter_upwards [ae_all_iff.2 hgate] with ω hω
  filter_upwards [eventually_all.2 hω] with n hn
  obtain ⟨L, hL, hv⟩ := bodyGateProduct_derivative φ g x s (X.raw n ω) hn
  refine ⟨hL.differentiableAt, ?_⟩
  ext i j
  change (fderiv ℝ (bodyMap φ s (X.raw n ω)) (firstPre φ x s (X.raw n ω)) (Pi.single j 1)) i = _
  rw [hL.fderiv, hv, Matrix.mulVec_single_one]
  rfl

/-- The Borel forward master theorem gives each squared-gate marginal, including zero variances [N:60–71, J:58]. -/
theorem mlp_gate_moments {s : ℕ} (X : MLPDraw P d s) (hd : 0 < d) {φ g : ℝ → ℝ}
    (hg : GateData φ g) (x : Fin d → ℝ) (j : Fin s) (k : ℕ) :
    ASLimit P (fun n ω => (∑ i, gates φ g x s (X.raw n ω) j i ^ (2 * k)) / (n + 1 : ℕ))
      (gateMoment φ g x j k) := by
  obtain ⟨Y, hY⟩ := gate_prefix_draw X φ g x j
  obtain ⟨R, hR⟩ := hg.gate_bound
  let f := fun z => g z ^ (2 * k)
  have hf (z : ℝ) : |f z| ≤ R ^ (2 * k) * (1 + |z| ^ 0) := by
    have hR0 : 0 ≤ R := (abs_nonneg _).trans (hR 0)
    rw [show |f z| = |g z| ^ (2 * k) from abs_pow _ _, pow_zero]
    linarith [pow_le_pow_left₀ (abs_nonneg _) (hR z) (2 * k), pow_nonneg hR0 (2 * k)]
  have h := ProgramsAS.ae_tendsto_of_invSq
    (X := fun n u => (∑ i, f (Limits.pre d (n + 1) 1 φ x j u i)) / (n + 1 : ℕ))
    (fun ε hε => pre_test_rate hg.activation_measurable
      (Limits.kernel_nonneg 1 φ (Ops.meanSquare_nonneg d x) j) (post_energy_rate hg x j)
      (hg.gate_measurable.pow_const (2 * k)) hf ε hε) P Y.raw
    (fun n => (Y.law n).measurable) (fun n => (Y.law n).map_eq)
  simpa only [ASLimit, gateMoment, Ops.meanSquare_eq, hY, f] using h

/-- The normalized body Gram power is the matrix word to which the joint planar law applies [J:32–36]. -/
theorem bodyGram_word (φ g : ℝ → ℝ) (x : Fin d → ℝ) (s k : ℕ) (p : Limits.Space d n (s + 1)) :
    normalizedTrace (bodyGram φ g x s p ^ k) =
      wordTrace (gramWord s k) (fun j => (Real.sqrt n)⁻¹ • bodyRaw d n s p j)
        (fun j => Matrix.diagonal (gates φ g x s p j)) := by
  let W := fun j => (Real.sqrt n)⁻¹ • bodyRaw d n s p j
  let ev := Letter.eval W (fun j => Matrix.diagonal (gates φ g x s p j))
  have hbody : ((bodyWord s).map ev).prod = bodyGateProduct φ g x s p := by
    simp only [bodyWord, bodyGateProduct, List.map_flatten, List.prod_flatten, List.map_reverse,
      List.map_ofFn, Function.comp_def, List.map_cons, List.map_nil, List.prod_cons,
      List.prod_nil, ev, W, Letter.eval, mul_one, Bool.false_eq_true, if_false]
  have hadj (f : Letter s s → Letter s s) (hf : ∀ l, ev (f l) = (ev l).conjTranspose) :
      (((bodyWord s).reverse.map f).map ev).prod = (bodyGateProduct φ g x s p).conjTranspose := by
    rw [← hbody, Matrix.conjTranspose_list_prod]
    simp only [List.map_reverse, List.map_map, Function.comp_def, hf]
  change normalizedTrace _ = normalizedTrace (((gramWord s k).map ev).prod)
  apply congrArg normalizedTrace
  simp only [bodyGram, gramWord, List.map_flatten, List.prod_flatten, List.map_replicate,
    List.prod_replicate, List.map_append, List.prod_append]
  rw [hadj, hbody]
  intro l
  cases l with
  | weight j tr =>
    cases tr with
    | false => rfl
    | true =>
      change W j = (W j).conjTranspose.conjTranspose
      exact (Matrix.conjTranspose_conjTranspose _).symm
  | external j =>
    change Matrix.diagonal (gates φ g x s p j) = (Matrix.diagonal (gates φ g x s p j)).conjTranspose
    rw [Matrix.conjTranspose_eq_transpose_of_trivial, Matrix.diagonal_transpose]

/-- Each permutation contributes a finite product of marginal moments over its cycles. -/
private theorem tendsto_freeWishart {u v : ℕ → ℕ → ℝ} {a b : ℕ → ℝ}
    (hu : ∀ r, Tendsto (fun n => u n r) atTop (𝓝 (a r)))
    (hv : ∀ r, Tendsto (fun n => v n r) atTop (𝓝 (b r))) (k : ℕ) :
    Tendsto (fun n => freeWishart (u n) (v n) k) atTop (𝓝 (freeWishart a b k)) := by
  classical
  by_cases hk : k = 0
  · simpa only [freeWishart, if_pos hk] using
      (tendsto_const_nhds : Tendsto (fun _ : ℕ => (1 : ℝ)) atTop (𝓝 1))
  simp only [freeWishart, if_neg hk]
  refine tendsto_finsetSum Finset.univ fun π _ => ?_
  by_cases hπ : π.partition.parts.card + (π⁻¹ * finRotate k).partition.parts.card = k + 1
  · simp only [if_pos hπ]
    exact (tendsto_multiset_prod π.partition.parts (fun r _ => hv r)).mul
      (tendsto_multiset_prod (π⁻¹ * finRotate k).partition.parts (fun r _ => hu r))
  · simp only [if_neg hπ]
    exact tendsto_const_nhds

/-- Pointwise convergence of the layer moments passes through the finite depth recursion. -/
private theorem tendsto_productMoments {s : ℕ} :
    ∀ {u : ℕ → Fin s → ℕ → ℝ} {a : Fin s → ℕ → ℝ},
      (∀ j r, Tendsto (fun n => u n j r) atTop (𝓝 (a j r))) →
      ∀ k, Tendsto (fun n => productMoments (u n) k) atTop (𝓝 (productMoments a k)) := by
  induction s with
  | zero =>
    intro u a hu k
    simpa only [productMoments, List.ofFn_zero, List.foldr_nil] using
      (tendsto_const_nhds : Tendsto (fun _ : ℕ => (1 : ℝ)) atTop (𝓝 1))
  | succ s ih =>
    intro u a hu k
    have htail := ih (u := fun n j => u n j.succ) (a := fun j => a j.succ)
      (fun j r => hu j.succ r)
    simpa only [productMoments, List.ofFn_succ, List.foldr_cons] using
      tendsto_freeWishart (fun r => hu 0 r) htail k

/-- The finite Gram moment polynomial preserves almost-sure convergence of the separate gate moments [J:46–57]. -/
theorem gram_word_limit {s : ℕ} {W : (n : ℕ) → Ω → Fin s → Square (n + 1)}
    {b : (n : ℕ) → Ω → Fin s → Fin (n + 1) → ℝ} {a : Fin s → ℕ → ℝ}
    (h : PlanarAS P W (fun n ω j => Matrix.diagonal (b n ω j)))
    (hm : ∀ j k, ASLimit P (fun n ω => (∑ i, b n ω j i ^ (2 * k)) / (n + 1 : ℕ)) (a j k))
    (k : ℕ) : ASLimit P (fun n ω => wordTrace (gramWord s k) (W n ω)
      (fun j => Matrix.diagonal (b n ω j))) (productMoments a k) := by
  have hall : ∀ᵐ ω ∂P, ∀ j r, Tendsto
      (fun n => (∑ i, b n ω j i ^ (2 * r)) / (n + 1 : ℕ)) atTop (𝓝 (a j r)) :=
    ae_all_iff.mpr fun j => ae_all_iff.mpr fun r => hm j r
  filter_upwards [h (gramWord s k), hall] with ω herror hω
  have hp : Tendsto (fun n => planarTrace (gramWord s k) (fun j => Matrix.diagonal (b n ω j)))
      atTop (𝓝 (productMoments a k)) := by
    have heval (n : ℕ) := planar_gram_moments s (n + 1) k (Nat.zero_lt_succ n) (b n ω)
    simp only [heval]
    exact tendsto_productMoments hω k
  simpa only [sub_add_cancel, zero_add] using herror.add hp

/-- The squared singular moments of the body follow from its gate marginals and circular weights [J:46–57]. -/
theorem bodyGram_trace_moments {s : ℕ} (X : MLPDraw P d s) (hd : 0 < d) {φ g : ℝ → ℝ}
    (hg : GateData φ g) (x : Fin d → ℝ) (k : ℕ) :
    ASLimit P (fun n ω => normalizedTrace (bodyGram φ g x s (X.raw n ω) ^ k))
      (productMoments (fun j : Fin s => gateMoment φ g x j) k) := by
  let Y : SquareDraw P s :=
    ⟨fun n ω a => bodyRaw d (n + 1) s (X.raw n ω) a.1 a.2.1 a.2.2, body_weight_law X⟩
  let b := fun n ω => gates φ g x s (X.raw n ω)
  obtain ⟨R, hR⟩ := hg.gate_bound
  have hb (n ω j i) : |b n ω j i| ≤ R := by
    change |gates φ g x s (X.raw n ω) j i| ≤ R
    rw [gates_apply φ g x s (X.raw n ω) j i]
    exact hR _
  have h := gram_word_limit (diagonal_planarAS Y b R hb) (mlp_gate_moments X hd hg x) k
  simp only [bodyGram_word]
  exact h

open scoped Matrix.Norms.L2Operator in
/-- Pull the summable Gaussian operator tail back along the executed body weights. -/
private theorem body_weights_eventually_bounded {s : ℕ} (X : MLPDraw P d s) :
    ∀ᵐ ω ∂P, ∀ᶠ n in atTop, ∀ j : Fin s,
      ‖(Real.sqrt (n + 1 : ℕ))⁻¹ • bodyRaw d (n + 1) s (X.raw n ω) j‖ ≤ 8 := by
  let raw (n : ℕ) (ω : Ω) (a : Programs.Idx s (n + 1)) :=
    bodyRaw d (n + 1) s (X.raw n ω) a.1 a.2.1 a.2.2
  let bad (n : ℕ) := Programs.NoRank.opBad s n
  have hsum : Rate.SummableRate (fun n => Programs.matsLaw s n (bad n)) :=
    Rate.invSq_summable (fun _ => prob_le_one) (Programs.OuterAS.opBad_invSq s)
  have htail : Rate.SummableRate (fun n => Programs.matsLaw s (n + 1) (bad (n + 1))) :=
    ne_top_of_le_ne_top hsum (ENNReal.tsum_comp_le_tsum_of_injective Nat.succ_injective
      (fun n => Programs.matsLaw s n (bad n)))
  have hraw : Rate.SummableRate (fun n => P (raw n ⁻¹' bad (n + 1))) :=
    Rate.rateIdeal_summableRate.mono (fun n => (body_weight_law X n).measure_preimage_le _) htail
  filter_upwards [ae_eventually_notMem (s := fun n => raw n ⁻¹' bad (n + 1)) hraw] with ω hω
  filter_upwards [hω] with n hn
  intro j
  let W := bodyRaw d (n + 1) s (X.raw n ω) j
  have hj := Programs.NoRank.opOk (W := raw n ω) hn j
  change Programs.Stab.OpNormLe (fun i k => W i k / Real.sqrt (n + 1 : ℕ)) 8 at hj
  rw [Matrix.cstar_norm_def]
  apply BlockDepthTwo.matOp_norm_le (A := (Real.sqrt (n + 1 : ℕ))⁻¹ • W) (by norm_num)
  change Programs.Stab.OpNormLe (fun i k => (Real.sqrt (n + 1 : ℕ))⁻¹ * W i k) 8
  simpa only [div_eq_mul_inv, mul_comm] using hj

open scoped Matrix.Norms.L2Operator in
/-- Submultiplicativity bounds an ordered product, including the empty product. -/
private theorem norm_prod_le_pow_length (l : List (Square (n + 1))) {C : ℝ} (hC : 0 ≤ C)
    (hl : ∀ A ∈ l, ‖A‖ ≤ C) : ‖l.prod‖ ≤ C ^ l.length := by
  induction l with
  | nil => simp
  | cons A l ih =>
    rw [List.prod_cons, List.length_cons, pow_succ']
    exact (norm_mul_le A l.prod).trans (mul_le_mul (hl A (by simp))
      (ih (fun B hB => hl B (List.mem_cons_of_mem _ hB))) (norm_nonneg _) hC)

open scoped Matrix.Norms.L2Operator in
/-- Uniformly bounded gates and the Gaussian operator tail bound the eventual Gram spectra [X:73–77]. -/
theorem bodyGram_spectral_bound {s : ℕ} (X : MLPDraw P d s) {φ g : ℝ → ℝ}
    (hg : ∃ R : ℝ, ∀ z, |g z| ≤ R)
    (x : Fin d → ℝ) : ∃ R : ℝ, ∀ᵐ ω ∂P, ∀ᶠ n in atTop, ∀ i,
      (bodyGram_hermitian φ g x s (X.raw n ω)).eigenvalues i ∈ Set.Icc 0 R := by
  obtain ⟨R, hR⟩ := hg
  have hR₀ : 0 ≤ R := (abs_nonneg (g 0)).trans (hR 0)
  refine ⟨((8 * R) ^ s) ^ 2, ?_⟩
  filter_upwards [body_weights_eventually_bounded X] with ω hω
  filter_upwards [hω] with n hn
  let p := X.raw n ω
  let W (j : Fin s) := (Real.sqrt (n + 1 : ℕ))⁻¹ • bodyRaw d (n + 1) s p j
  let F (j : Fin s) := W j * Matrix.diagonal (gates φ g x s p j)
  have hF (j : Fin s) : ‖F j‖ ≤ 8 * R := by
    apply (norm_mul_le (W j) _).trans
    apply mul_le_mul (hn j) _ (norm_nonneg _) (by norm_num)
    rw [Matrix.l2_opNorm_diagonal, pi_norm_le_iff_of_nonneg hR₀]
    intro i
    rw [Real.norm_eq_abs, gates_apply φ g x s p j i]
    exact hR _
  have hJ : ‖bodyGateProduct φ g x s p‖ ≤ (8 * R) ^ s := by
    have hl : ∀ A ∈ (List.ofFn F).reverse, ‖A‖ ≤ 8 * R := by
      intro A hA
      have hmem : A ∈ List.ofFn F := by simpa using hA
      obtain ⟨j, rfl⟩ := (List.mem_ofFn' F A).mp hmem
      exact hF j
    have h := norm_prod_le_pow_length (List.ofFn F).reverse (mul_nonneg (by norm_num) hR₀) hl
    rw [List.length_reverse, List.length_ofFn] at h
    exact h
  intro i
  refine ⟨Matrix.eigenvalues_conjTranspose_mul_self_nonneg _ i, ?_⟩
  calc
    _ ≤ ‖bodyGram φ g x s p‖ := (Real.le_norm_self _).trans
      (spectrum.norm_le_norm_of_mem ((bodyGram_hermitian φ g x s p).eigenvalues_mem_spectrum_real i))
    _ = ‖bodyGateProduct φ g x s p‖ ^ 2 := by
      rw [bodyGram, Matrix.l2_opNorm_conjTranspose_mul_self, pow_two]
    _ ≤ ((8 * R) ^ s) ^ 2 := (sq_le_sq₀ (norm_nonneg _) (by positivity)).2 hJ

/-- At width n + 1 the normalization exactly cancels the number of eigenvalues. -/
private theorem esd_isProbability {A : Square (n + 1)} (hA : A.IsHermitian) :
    IsProbabilityMeasure (esd hA) := by
  constructor
  rw [esd, Measure.smul_apply, Measure.finsetSum_apply, smul_eq_mul]
  simp only [measure_univ, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
    nsmul_eq_mul, mul_one]
  exact ENNReal.inv_mul_cancel (by positivity) (by finiteness)

include probP in
/-- Compact Gram spectra and convergent moments give a unique compactly supported positive law [R:21–37]. -/
theorem existsUnique_gram_law {A : (n : ℕ) → Ω → Square (n + 1)}
    (hA : ∀ n ω, (A n ω).IsHermitian) {a : ℕ → ℝ}
    (hb : ∃ R : ℝ, ∀ᵐ ω ∂P, ∀ᶠ n in atTop, ∀ i, (hA n ω).eigenvalues i ∈ Set.Icc 0 R)
    (hm : ∀ k, ASLimit P (fun n ω => normalizedTrace (A n ω ^ k)) (a k)) :
    ∃! ν : Measure ℝ, CompactLaw ν ∧ (∀ᵐ x ∂ν, 0 ≤ x) ∧ ∀ k, moment ν k = a k := by
  obtain ⟨R, hR⟩ := hb
  have hall : ∀ᵐ ω ∂P, ∀ k, Tendsto (fun n => normalizedTrace (A n ω ^ k)) atTop (𝓝 (a k)) :=
    ae_all_iff.2 hm
  obtain ⟨ω, hbound, hlim⟩ := (hR.and hall).exists
  let B := max R 0
  let I := Set.Icc (0 : ℝ) B
  let clip : ℝ → I := Set.projIcc 0 B (le_max_right R 0)
  have hclip : Continuous clip := continuous_projIcc
  let μ (n : ℕ) : ProbabilityMeasure ℝ := ⟨esd (hA n ω), esd_isProbability (hA n ω)⟩
  let ρ (n : ℕ) : ProbabilityMeasure I := (μ n).map clip
  obtain ⟨L, σ, hσ, hL⟩ := CompactSpace.tendsto_subseq ρ
  let ν : Measure ℝ := (L : Measure I).map Subtype.val
  have hI : ∀ᵐ z ∂ν, z ∈ I :=
    (ae_map_iff (μ := (L : Measure I)) (p := fun z => z ∈ I)
      measurable_subtype_coe.aemeasurable isClosed_Icc.measurableSet).2
      (ae_of_all _ fun z : I => z.property)
  have hν : CompactLaw ν := ⟨inferInstance, B, hI.mono fun z hz => by
    rw [abs_of_nonneg hz.1]
    exact hz.2⟩
  have hmoment (k : ℕ) : moment ν k = a k := by
    let f : BoundedContinuousFunction I ℝ := BoundedContinuousFunction.mkOfCompact
      ⟨fun z => (z : ℝ) ^ k, continuous_subtype_val.pow k⟩
    have hfull : Tendsto (fun n => ∫ z, f z ∂(ρ n : Measure I)) atTop (𝓝 (a k)) := by
      apply (hlim k).congr'
      filter_upwards [hbound] with n hn
      rw [← moment_esd (hA n ω) k]
      change (∫ z : ℝ, z ^ k ∂esd (hA n ω)) = ∫ z, f z ∂(esd (hA n ω)).map clip
      rw [integral_map hclip.measurable.aemeasurable f.continuous.aestronglyMeasurable]
      apply integral_congr_ae
      filter_upwards [ae_esd_of_eigenvalues (hA n ω) hn] with z hz
      change z ^ k = (max 0 (min B z)) ^ k
      rw [min_eq_right (hz.2.trans (le_max_left R 0)), max_eq_right hz.1]
    change (∫ z : ℝ, z ^ k ∂(L : Measure I).map Subtype.val) = a k
    rw [integral_map measurable_subtype_coe.aemeasurable
      (by fun_prop : Continuous fun z : ℝ => z ^ k).aestronglyMeasurable]
    exact tendsto_nhds_unique (ProbabilityMeasure.tendsto_iff_forall_integral_tendsto.1 hL f)
      (hfull.comp hσ.tendsto_atTop)
  refine ⟨ν, ⟨hν, hI.mono (fun _ hz => hz.1), hmoment⟩, ?_⟩
  intro η hη
  have weak (ξ : Measure ℝ) (hc : CompactLaw ξ) (ha : ∀ k, moment ξ k = a k) :
      WeakAS P (fun n w => esd (hA n w)) ξ :=
    weakAS_of_trace_moments (fun n => Nat.zero_lt_succ n) A hA hc
      (fun k => by
        rw [ha k]
        exact hm k)
  letI : IsProbabilityMeasure η := hη.1.1
  apply Measure.ext_of_integral_eq_on_compactlySupported
  intro f
  have hηf := weak η hη.1 hη.2.2 f f.continuous f.hasCompactSupport
  have hνf := weak ν hν hmoment f f.continuous f.hasCompactSupport
  obtain ⟨w, hwη, hwν⟩ := (Filter.Eventually.and hηf hνf).exists
  exact tendsto_nhds_unique hwη hwν

/-- Positive Gram ESD convergence pushes forward to the singular values by square root [J:32–36]. -/
theorem weakAS_sqrt {μ : ℕ → Ω → Measure ℝ} {ν : Measure ℝ}
    (h : WeakAS P μ ν) (hp : ∀ n ω, ∀ᵐ x ∂(μ n ω), 0 ≤ x) (hν : ∀ᵐ x ∂ν, 0 ≤ x) :
    WeakAS P (fun n ω => (μ n ω).map Real.sqrt) (ν.map Real.sqrt) := by
  intro f hf hc
  let F (x : ℝ) := f (Real.sqrt ‖x‖)
  have hF : Continuous F := hf.comp (Real.continuous_sqrt.comp continuous_norm)
  have hcF : HasCompactSupport F := by
    rw [hasCompactSupport_iff_eventuallyEq, coclosedCompact_eq_cocompact] at hc ⊢
    have hproper : Tendsto (fun x : ℝ => Real.sqrt ‖x‖) (cocompact ℝ) (cocompact ℝ) :=
      (Real.tendsto_sqrt_atTop.comp tendsto_norm_cocompact_atTop).mono_right atTop_le_cocompact
    exact hc.comp_tendsto hproper
  have heq (ξ : Measure ℝ) (hξ : ∀ᵐ x ∂ξ, 0 ≤ x) :
      (∫ x, F x ∂ξ) = ∫ y, f y ∂ξ.map Real.sqrt := by
    rw [integral_map Real.continuous_sqrt.measurable.aemeasurable hf.aestronglyMeasurable]
    exact integral_congr_ae (hξ.mono fun x hx => by simp only [F, Real.norm_eq_abs, abs_of_nonneg hx])
  change ∀ᵐ ω ∂P, Tendsto (fun n => ∫ y, f y ∂(μ n ω).map Real.sqrt) atTop
    (𝓝 (∫ y, f y ∂ν.map Real.sqrt))
  rw [← heq ν hν]
  filter_upwards [h F hF hcF] with ω hω
  exact hω.congr (fun n => heq (μ n ω) (hp n ω))

/-- The body Gram ESD and singular-value ESD converge to the squared-gate free product and its square root [J:73–83, thm:JacSVMLP corrected]. -/
theorem mlp_body_gate_spectra {s : ℕ} (X : MLPDraw P d s) (hd : 0 < d) {φ g : ℝ → ℝ}
    (hg : GateData φ g) (x : Fin d → ℝ) :
    let μ := fun n ω => esd (bodyGram_hermitian φ g x s (X.raw n ω))
    ∃! ν : Measure ℝ, (CompactLaw ν ∧ (∀ᵐ y ∂ν, 0 ≤ y) ∧
      ∀ k, moment ν k = productMoments (fun j : Fin s => gateMoment φ g x j) k) ∧
      WeakAS P μ ν ∧ WeakAS P (fun n ω => (μ n ω).map Real.sqrt) (ν.map Real.sqrt) := by
  let hA := fun n ω => bodyGram_hermitian φ g x s (X.raw n ω)
  have hm := bodyGram_trace_moments X hd hg x
  obtain ⟨ν, hν, hu⟩ := existsUnique_gram_law hA (bodyGram_spectral_bound X (φ := φ) hg.gate_bound x) hm
  have hw := weakAS_of_trace_moments (fun n => Nat.zero_lt_succ n)
    (fun n ω => bodyGram φ g x s (X.raw n ω)) hA hν.1
    (fun k => by
      rw [hν.2.2 k]
      exact hm k)
  refine ⟨ν, ⟨hν, hw, weakAS_sqrt hw ?_ hν.2.1⟩, fun y hy => hu y hy.1⟩
  intro n ω
  exact ae_esd_of_eigenvalues (hA n ω)
    (Matrix.eigenvalues_conjTranspose_mul_self_nonneg (bodyGateProduct φ g x s (X.raw n ω)))

/-- The classical derivative has the Gram and singular-value limits of [J:73–83] with squared gates. -/
theorem mlp_body_derivative_esd {s : ℕ} (X : MLPDraw P d s) (hd : 0 < d) {φ g : ℝ → ℝ}
    (hg : GateData φ g) (x : Fin d → ℝ) (hder : ∀ᵐ z ∂volume, HasDerivAt φ (g z) z)
    (hzero : ∀ j : Fin s, 0 < Limits.kernel 1 φ ((∑ i, x i ^ 2) / d) j ∨ HasDerivAt φ (g 0) 0) :
    let μ := fun n ω => esd (Matrix.isHermitian_conjTranspose_mul_self
      (derivativeMatrix φ x s (X.raw n ω)))
    ∃ ν : Measure ℝ, (CompactLaw ν ∧ (∀ᵐ y ∂ν, 0 ≤ y) ∧
      ∀ k, moment ν k = productMoments (fun j : Fin s => gateMoment φ g x j) k) ∧
      WeakAS P μ ν ∧ WeakAS P (fun n ω => (μ n ω).map Real.sqrt) (ν.map Real.sqrt) := by
  obtain ⟨ν, ⟨hν, hw, hs⟩, _⟩ := mlp_body_gate_spectra X hd hg x
  have he : ∀ᵐ ω ∂P, ∀ᶠ n in atTop, esd (bodyGram_hermitian φ g x s (X.raw n ω)) =
      esd (Matrix.isHermitian_conjTranspose_mul_self (derivativeMatrix φ x s (X.raw n ω))) := by
    filter_upwards [bodyGateProduct_eq_derivative_as X hd hg x hder hzero] with ω hω
    exact hω.mono fun n hn => congrArg
      (fun J : Square (n + 1) => esd (Matrix.isHermitian_conjTranspose_mul_self J)) hn.2.symm
  refine ⟨ν, hν, hw.congr he, hs.congr ?_⟩
  filter_upwards [he] with ω hω
  exact hω.mono fun n hn => congrArg (fun ξ : Measure ℝ => ξ.map Real.sqrt) hn

/-- A compactly supported cutoff lets weak ESD convergence test a power on bounded spectra. -/
private theorem weakAS_moment_eq {A : (n : ℕ) → Ω → Square (n + 1)}
    (hA : ∀ n ω, (A n ω).IsHermitian) {ν : Measure ℝ} (hν : CompactLaw ν)
    (hb : ∃ R : ℝ, ∀ᵐ ω ∂P, ∀ᶠ n in atTop, ∀ i, (hA n ω).eigenvalues i ∈ Set.Icc 0 R)
    {k : ℕ} {a : ℝ} (ht : ASLimit P (fun n ω => normalizedTrace (A n ω ^ k)) a)
    (hw : WeakAS P (fun n ω => esd (hA n ω)) ν) : a = moment ν k := by
  obtain ⟨R, hR⟩ := hb
  obtain ⟨T, hT⟩ := hν.2
  let S := max R T
  let χ : ℝ → ℝ := fun y => min 1 (max 0 (S + 1 - |y|))
  have hχ : Continuous χ := continuous_const.min
    (continuous_const.max (continuous_const.sub continuous_abs))
  have hχc : HasCompactSupport χ := by
    apply HasCompactSupport.intro (isCompact_Icc : IsCompact (Set.Icc (-(S + 1)) (S + 1)))
    intro y hy
    have hy' : S + 1 < |y| := lt_of_not_ge fun h => hy (abs_le.mp h)
    simp [χ, max_eq_left (by linarith : S + 1 - |y| ≤ 0)]
  let f : ℝ → ℝ := χ * (fun y => y ^ k)
  have hf (y : ℝ) (hy : |y| ≤ S) : f y = y ^ k := by
    change min 1 (max 0 (S + 1 - |y|)) * y ^ k = y ^ k
    have hle : 1 ≤ S + 1 - |y| := by linarith
    rw [min_eq_left (hle.trans (le_max_right _ _)), one_mul]
  have hνf : (∫ y, f y ∂ν) = moment ν k :=
    integral_congr_ae (hT.mono fun y hy => hf y (hy.trans (le_max_right R T)))
  have hboth : ∀ᵐ ω ∂P,
      Tendsto (fun n => normalizedTrace (A n ω ^ k)) atTop (𝓝 a) ∧
      Tendsto (fun n => ∫ y, f y ∂(esd (hA n ω))) atTop (𝓝 (moment ν k)) ∧
      (∀ᶠ n in atTop, ∀ i, (hA n ω).eigenvalues i ∈ Set.Icc 0 R) := by
    rw [← hνf]
    exact Filter.Eventually.and ht
      (Filter.Eventually.and (hw f (hχ.mul (continuous_id.pow k)) hχc.mul_right) hR)
  obtain ⟨ω, htrace, hweak, hbound⟩ := hboth.exists
  have he : (fun n => ∫ y, f y ∂(esd (hA n ω))) =ᶠ[atTop]
      (fun n => normalizedTrace (A n ω ^ k)) := by
    filter_upwards [hbound] with n hn
    calc
      (∫ y, f y ∂(esd (hA n ω))) = moment (esd (hA n ω)) k :=
        integral_congr_ae (ae_esd_of_eigenvalues (hA n ω) fun i => by
          apply hf
          rw [abs_of_nonneg (hn i).1]
          exact (hn i).2.trans (le_max_left R T))
      _ = normalizedTrace (A n ω ^ k) := moment_esd (hA n ω) k
  exact tendsto_nhds_unique htrace (hweak.congr' he)

/-- Linear activations support constant gates in the gate-product model. -/
private theorem linear_gateData (a c : ℝ) : GateData (fun z => a * z) (fun _ => c) := by
  refine ⟨measurable_const.mul measurable_id, ⟨|a|, 1, ?_⟩, measurable_const, ⟨|c|, ?_⟩⟩
  · intro z
    rw [abs_mul, pow_one]
    exact mul_le_mul_of_nonneg_left (by linarith) (abs_nonneg a)
  · intro z
    exact le_rfl

/-- For a constant gate the preactivation variance does not enter the marginal moments. -/
private theorem gateMoment_const (φ : ℝ → ℝ) (x : Fin d → ℝ) (j k : ℕ) (c : ℝ) :
    gateMoment φ (fun _ => c) x j k = c ^ (2 * k) := by
  simp [gateMoment, Limits.gaussAvg]

/-- A dilation of a compact law is compact and scales each moment by the corresponding power. -/
private theorem compactLaw_dilate {ν : Measure ℝ} (hν : CompactLaw ν) (c : ℝ) :
    CompactLaw (ν.map (fun z => c * z)) ∧
      ∀ k, moment (ν.map (fun z => c * z)) k = c ^ k * moment ν k := by
  letI : IsProbabilityMeasure ν := hν.1
  have hc : Measurable (fun z : ℝ => c * z) := measurable_const.mul measurable_id
  obtain ⟨R, hR⟩ := hν.2
  refine ⟨⟨?_, |c| * R, ?_⟩, ?_⟩
  · infer_instance
  · apply (ae_map_iff hc.aemeasurable
      (measurableSet_le continuous_abs.measurable measurable_const)).2
    filter_upwards [hR] with z hz
    rw [abs_mul]
    exact mul_le_mul_of_nonneg_left hz (abs_nonneg c)
  · intro k
    change (∫ z, z ^ k ∂(ν.map (fun z => c * z))) = c ^ k * (∫ z, z ^ k ∂ν)
    rw [integral_map hc.aemeasurable (by fun_prop : Continuous fun z : ℝ => z ^ k).aestronglyMeasurable]
    simp only [mul_pow, integral_const_mul]

/-- The gate exponents of every term in the free Wishart sum add up to its degree. -/
private theorem freeWishart_dilate_unit (c : ℝ) (k : ℕ) :
    freeWishart (fun r => c ^ r) (fun _ => 1) k =
      c ^ k * freeWishart (fun _ => 1) (fun _ => 1) k := by
  have hprod (m : Multiset ℕ) : (m.map (fun r => c ^ r)).prod = c ^ m.sum := by
    induction m using Multiset.induction_on with
    | empty => simp
    | cons r m ih => rw [Multiset.map_cons, Multiset.prod_cons, ih, Multiset.sum_cons, pow_add]
  by_cases hk : k = 0
  · subst k
    simp [freeWishart]
  · simp only [freeWishart, if_neg hk]
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun π _ => ?_
    split_ifs
    · rw [hprod, (π⁻¹ * finRotate k).partition.parts_sum]
      simp [Multiset.prod_map_one]
    · rw [mul_zero]

/- [J:79] \Spec{J^{\trsp}J}\asto\mu_{\phi'(Z^{h^{1}})}\boxtimes\cdots\boxtimes\mu_{\phi'(Z^{h^{L-1}})}\boxtimes\mump^{\boxtimes(L-1)}
   [J:81] “$\mu_{\phi'(Z^{h^{l}})}$ is the distribution of the random variable $\phi'(Z^{h^{l}})$”.
   L = 2, φ(z) = 2z, g = 2 everywhere: a smooth activation with bounded derivative,
   independent weights [J:39]. J is twice the second-layer matrix. The printed law is MP(1) scaled by 2. -/
theorem linear_gate_square_counterexample (X : MLPDraw P 1 1) :
    let φ := fun z : ℝ => 2 * z
    let g := fun _ : ℝ => (2 : ℝ)
    let x := fun _ : Fin 1 => (1 : ℝ)
    let μ := fun n ω => esd (bodyGram_hermitian φ g x 1 (X.raw n ω))
    ASLimit P (fun n ω => normalizedTrace (bodyGram φ g x 1 (X.raw n ω))) 4 ∧
      WeakAS P μ ((marchenkoPastur 1).map (fun z => 4 * z)) ∧
      ¬ WeakAS P μ ((marchenkoPastur 1).map (fun z => 2 * z)) := by
  intro φ g x μ
  let A := fun n ω => bodyGram φ g x 1 (X.raw n ω)
  let hA := fun n ω => bodyGram_hermitian φ g x 1 (X.raw n ω)
  have hg : GateData φ g := linear_gateData 2 2
  have hm (k : ℕ) : ASLimit P (fun n ω => normalizedTrace (A n ω ^ k))
      (4 ^ k * moment (marchenkoPastur 1) k) := by
    have hgate : (fun j : Fin 1 => gateMoment φ g x j) = fun _ r => (4 : ℝ) ^ r := by
      funext j r
      change gateMoment φ (fun _ => (2 : ℝ)) x j r = (4 : ℝ) ^ r
      rw [gateMoment_const, pow_mul]
      norm_num
    have hp : productMoments (fun j : Fin 1 => gateMoment φ g x j) k =
        4 ^ k * moment (marchenkoPastur 1) k := by
      rw [hgate]
      change freeWishart (fun r => (4 : ℝ) ^ r) (fun _ => 1) k = _
      rw [freeWishart_dilate_unit, freeWishart_unit_mp]
    rw [← hp]
    exact bodyGram_trace_moments X (by omega) hg x k
  obtain ⟨hc, hmp⟩ := marchenkoPastur_density_moments (by norm_num : (0 : ℝ) < 1)
  obtain ⟨hc₄, hd₄⟩ := compactLaw_dilate hc 4
  obtain ⟨hc₂, hd₂⟩ := compactLaw_dilate hc 2
  have h₁ : moment (marchenkoPastur 1) 1 = 1 := by
    rw [hmp]
    norm_num [narayanaMoment, Fin.sum_univ_succ, Nat.choose]
  have ht : ASLimit P (fun n ω => normalizedTrace (A n ω ^ 1)) 4 := by
    simpa only [pow_one, h₁, mul_one] using hm 1
  refine ⟨?_, ?_, ?_⟩
  · simpa only [pow_one] using ht
  · apply weakAS_of_trace_moments (fun n => Nat.zero_lt_succ n) A hA hc₄
    intro k
    rw [hd₄]
    exact hm k
  · intro hw
    have he := weakAS_moment_eq hA hc₂ (bodyGram_spectral_bound X (φ := φ) hg.gate_bound x) ht hw
    rw [hd₂, h₁, pow_one, mul_one] at he
    norm_num at he

/-- With identity external letters, a planar trace at width one counts the admissible pairings. -/
private def unitPairings {M D : ℕ} : ℕ → List (Letter M D) → ℕ
  | 0, [] => 1
  | 0, _ :: _ => 0
  | _ + 1, [] => 1
  | t + 1, .external _ :: v => unitPairings t v
  | t + 1, .weight w tr :: v =>
    ∑ j : Fin v.length,
      if (match v.get j with
          | .weight w' tr' => decide (w = w' ∧ tr ≠ tr')
          | .external _ => false) then
        unitPairings t (v.take j.val) * unitPairings t (v.drop (j.val + 1))
      else 0

/-- Expose the Boolean matching test to evaluate the count in the natural numbers. -/
private theorem planar_weight_step {M D n : ℕ} (B : Fin D → Square n)
    (t : ℕ) (A : Square n) (w : Fin M) (tr : Bool) (v : List (Letter M D)) :
    planar B (t + 1) A (.weight w tr :: v) =
      ∑ j : Fin v.length,
        if (match v.get j with
            | .weight w' tr' => decide (w = w' ∧ tr ≠ tr')
            | .external _ => false) then
          planar B t 1 (v.take j.val) * planar B t A (v.drop (j.val + 1))
        else 0 := rfl

/-- The pairing count evaluates the same recurrence as the width-one planar trace. -/
private theorem planar_unitPairings {M D : ℕ} (t : ℕ) (v : List (Letter M D)) :
    planar (fun _ => (1 : Square 1)) t 1 v = (unitPairings t v : ℝ) := by
  induction t generalizing v with
  | zero =>
    cases v <;> simp [unitPairings, planar, normalizedTrace, Matrix.trace_one]
  | succ t ih =>
    cases v with
    | nil => simp [unitPairings, planar, normalizedTrace, Matrix.trace_one]
    | cons l v =>
      cases l with
      | external j => simpa only [planar, mul_one, unitPairings] using ih v
      | weight w tr =>
        rw [planar_weight_step, unitPairings, Nat.cast_sum]
        apply Finset.sum_congr rfl
        intro j _
        split_ifs <;> simp [ih]

/-- The two identity-gated transitions have second and third moments 3 and 12. -/
private theorem identity_two_gate_moments :
    productMoments (fun (_ : Fin 2) (_ : ℕ) => 1) 2 = 3 ∧
      productMoments (fun (_ : Fin 2) (_ : ℕ) => 1) 3 = 12 := by
  have h (k : ℕ) : productMoments (fun (_ : Fin 2) (_ : ℕ) => 1) k =
      (unitPairings (gramWord 2 k).length (gramWord 2 k) : ℝ) := by
    have hg := planar_gram_moments 2 1 k (by omega) (fun _ _ => (1 : ℝ))
    have hB : (fun _ : Fin 2 => Matrix.diagonal (fun _ : Fin 1 => (1 : ℝ))) =
        (fun _ => (1 : Square 1)) := by
      funext j
      ext i l
      by_cases hil : i = l <;> simp [Matrix.diagonal_apply, Matrix.one_apply, hil]
    have hm : (fun (_ : Fin 2) (r : ℕ) => (∑ _ : Fin 1, (1 : ℝ) ^ (2 * r)) / ((1 : ℕ) : ℝ)) =
        fun _ _ => 1 := by
      funext j r
      simp
    rw [hB, hm] at hg
    rw [← hg, planarTrace, planar_unitPairings]
  have h₂ : unitPairings (gramWord 2 2).length (gramWord 2 2) = 3 := by decide
  have h₃ : unitPairings (gramWord 2 3).length (gramWord 2 3) = 12 := by decide
  constructor
  · rw [h, h₂] <;> norm_num
  · rw [h, h₃] <;> norm_num

/- [J:85] “When $\phi$ is identity, \cref{thm:JacSVMLP} just recovers the Marchenko-Pastur Law.”
   L = 3, φ = id, g = 1, independent [J:39] weights. Matching moment two forces ρ = 2,
   where the third MP moment is 11 and the executed limit is 12. -/
theorem identity_two_weights_counterexample (X : MLPDraw P 1 2) :
    let g := fun _ : ℝ => (1 : ℝ)
    let x := fun _ : Fin 1 => (1 : ℝ)
    let T := fun k : ℕ => fun n ω => normalizedTrace (bodyGram id g x 2 (X.raw n ω) ^ k)
    ASLimit P (T 2) 3 ∧ ASLimit P (T 3) 12 ∧
      ∀ ρ : ℝ, 0 < ρ → ¬ WeakAS P
        (fun n ω => esd (bodyGram_hermitian id g x 2 (X.raw n ω))) (marchenkoPastur ρ) := by
  intro g x T
  have hg : GateData id g := by
    have h := linear_gateData 1 1
    simp only [one_mul] at h
    exact h
  have hgate : (fun j : Fin 2 => gateMoment id g x j) = fun _ _ => 1 := by
    funext j k
    simpa only [one_pow] using (gateMoment_const id x j k 1)
  have hm (k : ℕ) : ASLimit P (T k) (productMoments (fun (_ : Fin 2) (_ : ℕ) => 1) k) := by
    simpa only [T, hgate] using bodyGram_trace_moments X (by omega) hg x k
  have h₂ : ASLimit P (T 2) 3 := identity_two_gate_moments.1 ▸ hm 2
  have h₃ : ASLimit P (T 3) 12 := identity_two_gate_moments.2 ▸ hm 3
  refine ⟨h₂, h₃, ?_⟩
  intro ρ hρ hw
  let hA := fun n ω => bodyGram_hermitian id g x 2 (X.raw n ω)
  have hb := bodyGram_spectral_bound X (φ := id) hg.gate_bound x
  obtain ⟨hc, hmp⟩ := marchenkoPastur_density_moments hρ
  have hm₂ : narayanaMoment ρ 2 = 1 + ρ := by
    norm_num [narayanaMoment, Fin.sum_univ_succ, Nat.choose]
  have hm₃ : narayanaMoment ρ 3 = 1 + 3 * ρ + ρ ^ 2 := by
    norm_num [narayanaMoment, Fin.sum_univ_succ, Nat.choose] <;> ring
  have he₂ := weakAS_moment_eq hA hc hb h₂ hw
  have he₃ := weakAS_moment_eq hA hc hb h₃ hw
  rw [hmp, hm₂] at he₂
  rw [hmp, hm₃] at he₃
  have hρ₂ : ρ = 2 := by linarith
  rw [hρ₂] at he₃
  norm_num at he₃

/-- A nonzero multiple of ReLU has different derivatives on the two closed half-lines. -/
private theorem not_differentiableAt_mul_relu {c : ℝ} (hc : c ≠ 0) :
    ¬ DifferentiableAt ℝ (fun t : ℝ => c * max t 0) 0 := by
  let f := fun t : ℝ => c * max t 0
  intro hd
  have hlin : HasDerivAt (fun t : ℝ => c * t) c 0 := by
    simpa only [mul_one] using (hasDerivAt_id' (x := (0 : ℝ))).const_mul c
  have hright : HasDerivWithinAt f c (Set.Ici 0) 0 :=
    hlin.hasDerivWithinAt.congr_of_mem
      (fun t ht => by simp only [f, max_eq_left (show 0 ≤ t from ht)]) (Set.mem_Ici.2 le_rfl)
  have hconst : HasDerivWithinAt (fun _ : ℝ => (0 : ℝ)) 0 (Set.Iic 0) 0 :=
    hasDerivWithinAt_const (x := 0) (s := Set.Iic 0) (c := 0)
  have hleft : HasDerivWithinAt f 0 (Set.Iic 0) 0 :=
    hconst.congr_of_mem
      (fun t ht => by simp only [f, max_eq_right (show t ≤ 0 from ht), mul_zero]) (Set.mem_Iic.2 le_rfl)
  have hdr : HasDerivWithinAt f (deriv f 0) (Set.Ici 0) 0 := hd.hasDerivAt.hasDerivWithinAt
  have hdl : HasDerivWithinAt f (deriv f 0) (Set.Iic 0) 0 := hd.hasDerivAt.hasDerivWithinAt
  apply hc
  calc
    c = derivWithin f (Set.Ici 0) 0 := (hright.derivWithin (uniqueDiffWithinAt_Ici 0)).symm
    _ = deriv f 0 := hdr.derivWithin (uniqueDiffWithinAt_Ici 0)
    _ = derivWithin f (Set.Iic 0) 0 := (hdl.derivWithin (uniqueDiffWithinAt_Iic 0)).symm
    _ = 0 := hleft.derivWithin (uniqueDiffWithinAt_Iic 0)

/- [J:77] “Then its Jacobian $J=\partial h^L/\partial {h^1} \in \R^{n\times n}$ on a fixed input $\xi \in \R^d$ has the $n\to\infty$ limit”.
   ReLU is the explicit example in [J:75]. With ξ=0 and L=2 the first preactivation is exactly zero. -/
theorem relu_zero_input_body_nondifferentiable (X : MLPDraw P 1 1) (n : ℕ) :
    ∀ᵐ ω ∂P, ¬ DifferentiableAt ℝ (bodyMap (fun z => max z 0) 1 (X.raw n ω))
      (firstPre (fun z => max z 0) (fun _ : Fin 1 => 0) 1 (X.raw n ω)) := by
  let i : Fin (n + 1) := 0
  let a : Programs.Idx 1 (n + 1) := (0, i, i)
  have hp : MeasurePreserving (fun ω => bodyRaw 1 (n + 1) 1 (X.raw n ω) 0 i i)
      P (gaussianReal 0 1) :=
    (measurePreserving_eval (fun _ : Programs.Idx 1 (n + 1) => gaussianReal 0 1) a).comp
      (body_weight_law X n)
  have hgauss : ∀ᵐ z ∂(gaussianReal 0 1), z ≠ 0 := by
    have hset : {z : ℝ | ¬ z ≠ 0} = {0} := by
      ext z
      simp
    rw [ae_iff, hset]
    exact gaussianReal_absolutelyContinuous 0 one_ne_zero Real.volume_singleton
  filter_upwards [hp.quasiMeasurePreserving.ae hgauss] with ω hω
  let p := X.raw n ω
  let φ := fun z : ℝ => max z 0
  have hw : p.2 i i ≠ 0 := by
    have h := hω
    simp only [show (0 : Fin 1) = Fin.last 0 from rfl, bodyRaw, Fin.snoc_last] at h
    exact h
  have hzero : firstPre φ (fun _ : Fin 1 => 0) 1 p = 0 := by
    ext j
    change Ops.linear (1 / Real.sqrt ((1 : ℕ) : ℝ)) p.1.2 (fun _ : Fin 1 => (0 : ℝ)) j = 0
    simp [Ops.linear, Ops.dot, Ops.sumFin_eq_sum]
  let c : ℝ := p.2 i i * (Real.sqrt (n + 1 : ℕ))⁻¹
  have hc : c ≠ 0 :=
    mul_ne_zero hw (inv_ne_zero (ne_of_gt (Real.sqrt_pos.2 (by positivity))))
  let e : ℝ →L[ℝ] (Fin (n + 1) → ℝ) :=
    (ContinuousLinearMap.id ℝ ℝ).smulRight (Pi.single i 1)
  have he (t : ℝ) (j : Fin (n + 1)) : e t j = if j = i then t else 0 := by
    by_cases hj : j = i
    · subst j
      simp [e]
    · simp [e, Pi.single_apply, hj, Ne.symm hj]
  have hline : (fun t : ℝ => bodyMap φ 1 p (e t) i) = fun t => c * max t 0 := by
    funext t
    let w : Fin (n + 1) → Fin (n + 1) → ℝ := p.2
    change Ops.linear (Real.sqrt (n + 1 : ℕ))⁻¹ w (fun j => max (e t j) 0) i =
      w i i * (Real.sqrt (n + 1 : ℕ))⁻¹ * max t 0
    simp only [Ops.linear_apply, he]
    have hsum : (∑ j : Fin (n + 1), w i j * max (if j = i then t else 0) 0) = w i i * max t 0 := by
      calc
        _ = ∑ j : Fin (n + 1), if j = i then w i i * max t 0 else 0 := by
          apply Finset.sum_congr rfl
          intro j _
          by_cases hj : j = i
          · subst j
            simp
          · simp [hj]
        _ = _ := by simp
    rw [hsum]
    ring
  intro hd
  have hd' : DifferentiableAt ℝ (bodyMap φ 1 p) (e 0) := by
    rw [e.map_zero, ← hzero]
    exact hd
  let L : (Fin (n + 1) → ℝ) →L[ℝ] ℝ := ContinuousLinearMap.proj i
  have hslice : DifferentiableAt ℝ (fun t : ℝ => bodyMap φ 1 p (e t) i) 0 :=
    L.differentiableAt.comp 0 (hd'.comp 0 e.differentiableAt)
  rw [hline] at hslice
  exact not_differentiableAt_mul_relu hc hslice

end TensorEngine.TPCor.RMT
