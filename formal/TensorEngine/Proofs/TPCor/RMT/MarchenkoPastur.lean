import Mathlib.Algebra.BigOperators.NatAntidiagonal
import Mathlib.Algebra.Polynomial.Derivative
import Mathlib.RingTheory.PowerSeries.Basic
import TensorEngine.Proofs.MuonBatch.Sums
import TensorEngine.Proofs.Programs.BPLikePlus.YangDerivative
import Mathlib.Analysis.SpecialFunctions.Trigonometric.ArctanDeriv
import Mathlib.MeasureTheory.Function.JacobianOneDim
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
import TensorEngine.Proofs.ProgramsModes.VarDim
import TensorEngine.Proofs.TPCor.RMT.Semicircle
import TensorEngine.Proofs.VardimRate.Initial

open Filter MeasureTheory
open scoped Topology

noncomputable section

namespace TensorEngine.TPCor.RMT

def marchenkoPastur (ρ : ℝ) : Measure ℝ :=
  let a := (1 - Real.sqrt ρ) ^ 2
  let b := (1 + Real.sqrt ρ) ^ 2
  ENNReal.ofReal (1 - ρ⁻¹) • Measure.dirac 0 +
    volume.withDensity (fun x : ℝ =>
      ENNReal.ofReal (Real.sqrt ((b - x) * (x - a)) / (2 * Real.pi * ρ * x)))

def narayanaMoment (ρ : ℝ) (k : ℕ) : ℝ :=
  if k = 0 then 1 else
    ∑ j : Fin k, ((k.choose (j.val + 1) : ℝ) * (k.choose j.val : ℝ) / k) * ρ ^ j.val

/-- The first matmul samples the row-class probe and later uses alternate Aᵀ and A [MP:33–37]. -/
def wishartProgram : VardimReal.Spec Bool where
  M := 2
  source w := decide (w = 0)
  target _ := true
  mat k := if k = 0 then 0 else 1
  tr k := decide (k % 2 = 1)
  σ _ := 1
  φ k := match k with
    | 0 => fun _ _ => 1
    | j + 1 => fun _ u => u (Fin.last j)
  ψ _ _ _ := 0
  momentClass _ := true

def wishartLimit (ρ : ℝ) (k : ℕ) : ℝ :=
  wishartProgram.realLimit (fun c => if c then ρ else 1) true
    (fun u : Fin (2 * k + 1) → ℝ => u 0 * u (Fin.last (2 * k)))

def wishart {m n : ℕ} (G : Fin m → Fin n → ℝ) : Square m :=
  let A : Matrix (Fin m) (Fin n) ℝ := (Real.sqrt n)⁻¹ • Matrix.of G
  A * A.conjTranspose

theorem wishart_hermitian {m n : ℕ} (G : Fin m → Fin n → ℝ) : (wishart G).IsHermitian :=
  Matrix.isHermitian_mul_conjTranspose_self _

/-- A Wishart multiplication reads the preceding register in its own dimension class. -/
private theorem wishart_input_succ (N : Bool → ℕ) (j : ℕ)
    (H : Fin (j + 1) → ℕ → ℝ) (r : ℕ)
    (hc : wishartProgram.outputClass j = wishartProgram.inputClass (j + 1)) :
    VardimReal.input wishartProgram N H r = H (Fin.last j) r := by
  change 1 * VardimReal.history wishartProgram (wishartProgram.inputClass (j + 1)) H r
    (Fin.last j) = _
  rw [one_mul]
  exact if_pos hc

/-- Each row-class endpoint is the corresponding Gram power on the original probe [MP:33–39]. -/
theorem wishart_program_power (k : ℕ) (N : Bool → ℕ)
    (W : VardimReal.WIdx wishartProgram N → ℝ) (i : Fin (N true)) :
    let G := VardimReal.matrix wishartProgram (n := N) W (1 : Fin 2)
    let run := VardimReal.execute wishartProgram N W
    run (2 * k + 1) (Fin.last (2 * k)) i =
      ((wishart G ^ k).mulVec (fun j => run 1 0 j)) i := by
  intro G run
  let A : Matrix (Fin (N true)) (Fin (N false)) ℝ := (Real.sqrt (N false))⁻¹ • Matrix.of G
  have hlast (j : ℕ) : run (j + 1) (Fin.last j) =
      VardimReal.next wishartProgram N W (run j) := by
    simp only [run, VardimReal.execute, Fin.snoc_last]
  induction k generalizing i with
  | zero => simp only [pow_zero, Matrix.one_mulVec, show Fin.last 0 = 0 from rfl]
  | succ k ih =>
    have hp₀ : 2 * k % 2 = 0 := by omega
    have hp₁ : (2 * k + 1) % 2 = 1 := by omega
    have hp₂ : (2 * k + 2) % 2 = 0 := by omega
    have ht₁ : wishartProgram.tr (2 * k + 1) = true := by simp [wishartProgram, hp₁]
    have ht₂ : wishartProgram.tr (2 * k + 2) = false := by simp [wishartProgram, hp₂]
    have hm₁ : wishartProgram.mat (2 * k + 1) = (1 : Fin 2) := by simp [wishartProgram]
    have hm₂ : wishartProgram.mat (2 * k + 2) = (1 : Fin 2) := by simp [wishartProgram]
    have hc₁ : wishartProgram.outputClass (2 * k) = wishartProgram.inputClass (2 * k + 1) := by
      simp [VardimReal.Spec.outputClass, VardimReal.Spec.inputClass, wishartProgram, hp₀, hp₁]
    have hc₂ : wishartProgram.outputClass (2 * k + 1) = wishartProgram.inputClass (2 * k + 2) := by
      simp [VardimReal.Spec.outputClass, VardimReal.Spec.inputClass, wishartProgram, hp₁, hp₂]
    have hi₁ (r : ℕ) := wishart_input_succ N (2 * k) (run (2 * k + 1)) r hc₁
    have hi₂ (r : ℕ) := wishart_input_succ N (2 * k + 1) (run (2 * k + 2)) r hc₂
    have htranspose (j : Fin (N false)) : run (2 * k + 2) (Fin.last (2 * k + 1)) j =
        A.conjTranspose.mulVec (fun l => run (2 * k + 1) (Fin.last (2 * k)) l) j := by
      rw [hlast]
      simp only [VardimReal.next, ht₁, ite_true]
      rw [Programs.eg, dif_pos (by exact j.isLt)]
      simp only [Ops.linearT_apply, VardimReal.factor, hi₁,
        Matrix.mulVec, dotProduct, Matrix.conjTranspose_apply, star_trivial, A,
        Matrix.smul_apply, smul_eq_mul, Matrix.of_apply]
      change (∑ l : Fin (N true), run (2 * k + 1) (Fin.last (2 * k)) l * G l j) *
          (1 / Real.sqrt (N false)) = _
      rw [one_div, Finset.sum_mul]
      exact Finset.sum_congr rfl fun l _ => by
        change _ = (Real.sqrt (N false))⁻¹ * G l j * run (2 * k + 1) (Fin.last (2 * k)) l
        ring
    have hforward (j : Fin (N true)) : run (2 * k + 3) (Fin.last (2 * k + 2)) j =
        A.mulVec (fun l => run (2 * k + 2) (Fin.last (2 * k + 1)) l) j := by
      rw [hlast]
      simp only [VardimReal.next, ht₂, Bool.false_eq_true, ite_false]
      rw [Programs.eg, dif_pos (by exact j.isLt)]
      simp only [Ops.linear_apply, VardimReal.factor, hi₂, Matrix.mulVec,
        dotProduct, A, Matrix.smul_apply, smul_eq_mul, Matrix.of_apply]
      change (∑ l : Fin (N false), G j l * run (2 * k + 2) (Fin.last (2 * k + 1)) l) *
          (1 / Real.sqrt (N false)) = _
      rw [one_div, Finset.sum_mul]
      exact Finset.sum_congr rfl fun l _ => by
        change _ = (Real.sqrt (N false))⁻¹ * G j l * run (2 * k + 2) (Fin.last (2 * k + 1)) l
        ring
    rw [show 2 * (k + 1) = 2 * k + 2 by omega, hforward, funext htranspose, Matrix.mulVec_mulVec]
    change (wishart G).mulVec (fun j => run (2 * k + 1) (Fin.last (2 * k)) j) i = _
    rw [pow_succ', ← Matrix.mulVec_mulVec]
    exact congrArg (fun v => (wishart G).mulVec v i) (funext ih)

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P] {m : ℕ → ℕ}

structure RectDraw (P : Measure Ω) (m : ℕ → ℕ) where
  raw : (n : ℕ) → Ω → Fin (m n) → Fin (n + 1) → ℝ
  law : ∀ n, MeasurePreserving (raw n) P (Limits.weightLaw (m n) (n + 1))

/-- Independent sizes: the coordinates of the product of the size laws form a draw. -/
def RectDraw.canonical (m : ℕ → ℕ) :
    RectDraw (Measure.infinitePi fun n => Limits.weightLaw (m n) (n + 1)) m :=
  ⟨fun n ω => ω n, measurePreserving_eval_infinitePi _⟩

def Aspect (m : ℕ → ℕ) (ρ : ℝ) : Prop :=
  (∀ n, 0 < m n) ∧ 0 < ρ ∧ Tendsto (fun n => (m n : ℝ) / (n + 1 : ℕ)) atTop (𝓝 ρ)

/-- Split the primitive Gaussian entries into the probe and rectangular matrix blocks. -/
private def wishartBlocks (N : Bool → ℕ) :
    (VardimReal.WIdx wishartProgram N → ℝ) ≃ᵐ
      ((Fin (N true) × Fin (N true) → ℝ) × (Fin (N true) × Fin (N false) → ℝ)) :=
  (MeasurableEquiv.piCurry (fun (w : Fin 2)
    (_ : Fin (N true) × Fin (N (wishartProgram.source w))) => ℝ)).trans
    (MeasurableEquiv.piFinTwo _)

/-- The two blocks carry independent standard Gaussian entries. -/
private theorem wishartBlocks_law (N : Bool → ℕ) :
    MeasurePreserving (wishartBlocks N) (VardimReal.law wishartProgram N)
      ((Programs.stdG (Fin (N true) × Fin (N true))).prod
        (Programs.stdG (Fin (N true) × Fin (N false)))) := by
  let B (w : Fin 2) := Fin (N true) × Fin (N (wishartProgram.source w))
  let e := MeasurableEquiv.piCurry (fun (w : Fin 2) (_ : B w) => ℝ)
  have he : MeasurePreserving e (VardimReal.law wishartProgram N)
      (Measure.pi fun w : Fin 2 => Programs.stdG (B w)) := by
    refine ⟨e.measurable, ?_⟩
    have h := Measure.infinitePi_map_piCurry
      (fun (w : Fin 2) (_ : B w) => ProbabilityTheory.gaussianReal 0 1)
    simp only [Measure.infinitePi_eq_pi] at h
    exact h
  exact (measurePreserving_piFinTwo (fun w : Fin 2 => Programs.stdG (B w))).comp he

/-- The seed register is the fan-in normalized matrix-on-ones encoding of the probe. -/
private theorem wishart_seed (N : Bool → ℕ) (W : VardimReal.WIdx wishartProgram N → ℝ)
    (i : Fin (N true)) :
    VardimReal.execute wishartProgram N W 1 0 i =
      Ops.linear (1 / Real.sqrt (N true)) (fun j l => (wishartBlocks N W).1 (j, l))
        (fun _ => 1) i := by
  change VardimReal.execute wishartProgram N W (0 + 1) (Fin.last 0) i = _
  rw [VardimReal.execute, Fin.snoc_last]
  change Programs.eg (Ops.linear (1 / Real.sqrt (N true))
    (fun j l => (wishartBlocks N W).1 (j, l)) (fun _ => 1 * 1)) i = _
  simp only [one_mul, Programs.eg_of_lt]

/-- Conditioning on the first factor of a product integrates out its independent second factor. -/
private theorem condExp_prod_fst {Ξ : Type*} [MeasurableSpace Ξ]
    (Q : Measure Ξ) [IsProbabilityMeasure Q] {F : Ω × Ξ → ℝ}
    (hF : Measurable F) (hi : Integrable F (P.prod Q)) :
    condExp (MeasurableSpace.comap Prod.fst ‹MeasurableSpace Ω›) (P.prod Q) F =ᵐ[P.prod Q]
      fun w => ∫ z, F (w.1, z) ∂Q := by
  let g : Ω → ℝ := fun x => ∫ z, F (x, z) ∂Q
  have hfst : @Measurable (Ω × Ξ) Ω (MeasurableSpace.comap Prod.fst ‹MeasurableSpace Ω›) _
      Prod.fst := by
    intro s hs
    exact ⟨s, hs, rfl⟩
  have hg : Integrable (g ∘ Prod.fst) (P.prod Q) :=
    measurePreserving_fst.integrable_comp_of_integrable hi.integral_prod_left
  refine (ae_eq_condExp_of_forall_setIntegral_eq measurable_fst.comap_le hi
    (fun _ _ _ => hg.integrableOn) ?_
    ((hF.stronglyMeasurable.integral_prod_right').comp_measurable hfst).aestronglyMeasurable).symm
  rintro _ ⟨s, _, rfl⟩ _
  have hs : (Prod.fst : Ω × Ξ → Ω) ⁻¹' s = s ×ˢ (Set.univ : Set Ξ) := by
    ext q
    simp
  have hi' : Integrable F ((P.restrict s).prod Q) := by
    rw [Measure.restrict_prod_eq_prod_univ]
    exact hi.integrableOn
  have hg' : Integrable (g ∘ Prod.fst) ((P.restrict s).prod Q) := by
    rw [Measure.restrict_prod_eq_prod_univ]
    exact hg.integrableOn
  rw [hs, ← Measure.restrict_prod_eq_prod_univ, integral_prod _ hg', integral_prod _ hi']
  simp only [Function.comp_apply, integral_const, probReal_univ, one_smul, g]

/-- The row-class conditional mean in the proportional VarDim master theorem [MP:37–51]. -/
theorem wishart_trace_to_program (X : RectDraw P m) {ρ : ℝ} (h : Aspect m ρ) (k : ℕ) :
    ASLimit P (fun n ω => normalizedTrace (wishart (X.raw n ω) ^ k)) (wishartLimit ρ k) := by
  let N (n : ℕ) (c : Bool) := if c then m n else n + 1
  let r (c : Bool) := if c then ρ else 1
  have hr (c : Bool) : 0 < r c := by cases c <;> simp [r, h.2.1]
  have hδ : Tendsto (fun n : ℕ => ((n + 1 : ℕ) : ℝ) / n) atTop (𝓝 1) := by
    have hc : Tendsto (fun _ : ℕ => (1 : ℝ)) atTop (𝓝 1) := tendsto_const_nhds
    have hs : Tendsto (fun n : ℕ => 1 + 1 / (n : ℝ)) atTop (𝓝 1) := by
      simpa only [add_zero] using hc.add (tendsto_const_div_atTop_nhds_zero_nat (1 : ℝ))
    refine hs.congr' ((eventually_gt_atTop (0 : ℕ)).mono fun n hn => ?_)
    have hn' : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn.ne'
    show 1 + 1 / (n : ℝ) = ((n + 1 : ℕ) : ℝ) / n
    rw [Nat.cast_add, Nat.cast_one, add_div, div_self hn']
  have hn (c : Bool) : Tendsto (fun n => (N n c : ℝ) / n) atTop (𝓝 (r c)) := by
    cases c
    · exact hδ
    · refine (show Tendsto (fun n : ℕ => ((m n : ℝ) / (n + 1 : ℕ)) *
          (((n + 1 : ℕ) : ℝ) / n)) atTop (𝓝 ρ) by
        simpa only [mul_one] using h.2.2.mul hδ).congr fun n => ?_
      change (m n : ℝ) / (n + 1 : ℕ) * (((n + 1 : ℕ) : ℝ) / n) = (m n : ℝ) / n
      rw [← mul_div_assoc, div_mul_cancel₀ _ (by positivity)]
  have hp : VardimReal.PLProgram wishartProgram (2 * k + 1) 1 0 := by
    refine ⟨zero_le_one, fun j _ μ μ' u => ?_, fun j _ u v => ?_⟩
    · cases j <;> rfl
    · cases j with
      | zero => simp [wishartProgram]
      | succ j =>
        simpa only [wishartProgram, one_mul, pow_zero, Real.norm_eq_abs, Pi.sub_apply] using
          norm_le_pi_norm (u - v) (Fin.last j)
  let D := ProgramsModes.historyRowModel wishartProgram (2 * k + 1) true r N
  let f (u : Fin (2 * k + 1) → ℝ) := u 0 * u (Fin.last (2 * k))
  have hf : Limits.PseudoLipschitz f 1 1 := VardimReal.pseudoLipschitz_mul_coord 0 (Fin.last (2 * k))
  have modes : ProgramsModes.RowModel.Modes D := ProgramsModes.vardim_moment_free_modes hr hn hp true
  let Seed (n : ℕ) := Fin (m n) × Fin (m n) → ℝ
  let Ξ := (n : ℕ) → Seed n
  let μ (n : ℕ) : Measure (Seed n) := Programs.stdG (Fin (m n) × Fin (m n))
  let Q : Measure Ξ := Measure.infinitePi μ
  let W (n : ℕ) (w : Ω × Ξ) : VardimReal.WIdx wishartProgram (N n) → ℝ :=
    (wishartBlocks (N n)).symm (w.2 n, fun p => X.raw n w.1 p.1 p.2)
  have hW (n : ℕ) : MeasurePreserving (W n) (P.prod Q) (D.law n) := by
    let e := MeasurableEquiv.curry (Fin (m n)) (Fin (n + 1)) ℝ
    have he : MeasurePreserving e (Programs.stdG (Fin (m n) × Fin (n + 1)))
        (Limits.weightLaw (m n) (n + 1)) := ⟨e.measurable, Blocks.stdG_nested _ _⟩
    have hs := measurePreserving_eval_infinitePi μ n
    have hx := (he.symm e).comp (X.law n)
    -- The inverse split expects the probe before the original weights.
    have hsx := (hs.prod hx).comp (Measure.measurePreserving_swap (μ := P) (ν := Q))
    exact ((wishartBlocks_law (N n)).symm (wishartBlocks (N n))).comp hsx
  let probe (n : ℕ) (q : Seed n) :=
    Ops.linear (1 / Real.sqrt (m n)) (fun i j => q (i, j)) (fun _ => 1)
  have hprobe (n : ℕ) : MeasurePreserving (fun q : Ξ => probe n (q n)) Q (Programs.stdPi (m n)) :=
    (VardimReal.GaussianInputs.onesBlock_law (m n) (m n) (h.1 n)).comp
      (measurePreserving_eval_infinitePi μ n)
  let A (n : ℕ) (ω : Ω) := wishart (X.raw n ω) ^ k
  let g (n : ℕ) (ω : Ω) (v : Fin (m n) → ℝ) := (∑ i, v i * (A n ω).mulVec v i) / (m n : ℝ)
  have havg (n : ℕ) (ω : Ω) (q : Ξ) : D.average f n (W n (ω, q)) = g n ω (probe n (q n)) := by
    let w := W n (ω, q)
    let run := VardimReal.execute wishartProgram (N n) w
    have hb : wishartBlocks (N n) w = (q n, fun p => X.raw n ω p.1 p.2) :=
      (wishartBlocks (N n)).apply_symm_apply _
    have hraw : VardimReal.matrix wishartProgram (n := N n) w (1 : Fin 2) = X.raw n ω := by
      funext i j
      exact congrFun (congrArg Prod.snd hb) (i, j)
    have hv : (fun i : Fin (m n) => run 1 0 i) = probe n (q n) := by
      funext i
      rw [show run 1 0 i = _ from wishart_seed (N n) w i, hb]
      rfl
    have hc₀ : wishartProgram.outputClass 0 = true := rfl
    have hcₖ : wishartProgram.outputClass (2 * k) = true := by
      have hz : 2 * k % 2 = 0 := by omega
      simp [VardimReal.Spec.outputClass, wishartProgram, hz]
    change (∑ i : Fin (m n), f (VardimReal.history wishartProgram true (run (2 * k + 1)) i)) /
      (m n : ℝ) = (∑ i, probe n (q n) i * (A n ω).mulVec (probe n (q n)) i) / (m n : ℝ)
    apply congrArg (fun x : ℝ => x / (m n : ℝ))
    refine Finset.sum_congr rfl fun i _ => ?_
    have hfirst : run (2 * k + 1) 0 i = run 1 0 i := by
      simp only [run, VardimReal.execute_at wishartProgram (N n) w (0 : Fin (2 * k + 1)),
        VardimReal.execute_at wishartProgram (N n) w (0 : Fin 1), Fin.val_zero]
    have hpower := wishart_program_power k (N n) w i
    change run (2 * k + 1) (Fin.last (2 * k)) i =
      ((wishart (VardimReal.matrix wishartProgram (n := N n) w (1 : Fin 2)) ^ k).mulVec
        (fun j : Fin (m n) => run 1 0 j)) i at hpower
    rw [hraw, hv] at hpower
    simp only [f, VardimReal.history, Fin.val_zero, Fin.val_last, hc₀, hcₖ, if_pos rfl]
    rw [hfirst, congrFun hv i, hpower]
    simp only [if_true]
    rfl
  have hmean (n : ℕ) (ω : Ω) :
      (∫ q, D.average f n (W n (ω, q)) ∂Q) = normalizedTrace (A n ω) := by
    have hg : Measurable (g n ω) := by
      simp only [g, Matrix.mulVec, dotProduct]
      refine (Finset.measurable_sum _ fun i _ => (measurable_pi_apply i).mul ?_).div_const _
      exact Finset.measurable_sum _ fun j _ => (measurable_pi_apply j).const_mul _
    simp only [havg]
    calc
      _ = ∫ v, g n ω v ∂Programs.stdPi (m n) := by
        rw [← (hprobe n).map_eq]
        exact (integral_map (hprobe n).aemeasurable
          hg.stronglyMeasurable.aestronglyMeasurable).symm
      _ = _ := gaussian_probe_trace (A n ω)
  have hcond (n : ℕ) : condExp (MeasurableSpace.comap (Prod.fst : Ω × Ξ → Ω) ‹MeasurableSpace Ω›) (P.prod Q) (D.average f n ∘ W n) =ᵐ[P.prod Q]
      fun w => normalizedTrace (A n w.1) := by
    have hm : Measurable (D.average f n) := by
      unfold ProgramsModes.RowModel.average
      exact (Finset.measurable_sum _ fun i _ => hf.continuous.measurable.comp
        ((measurable_pi_apply i).comp (modes.measurable_row n))).div_const _
    have hi : Integrable (D.average f n) (D.law n) := by
      have hirow : D.IntegrableRows := ProgramsModes.historyRows_integrable hp true
      unfold ProgramsModes.RowModel.average
      exact (integrable_finsetSum _ fun i _ => hirow f 1 1 hf n i).div_const _
    exact (condExp_prod_fst Q (hm.comp (hW n).measurable) ((hW n).integrable_comp_of_integrable hi)).trans
      (Eventually.of_forall fun w => hmean n w.1)
  have hall := ae_all_iff.mpr hcond
  have hAS : ∀ᵐ w ∂P.prod Q, Tendsto (fun n => normalizedTrace (A n w.1)) atTop
      (𝓝 (wishartLimit ρ k)) := by
    filter_upwards [modes.conditionalAS f 1 1 hf (P.prod Q) W hW (fun _ => (MeasurableSpace.comap (Prod.fst : Ω × Ξ → Ω) ‹MeasurableSpace Ω›))
      (fun _ => measurable_fst.comap_le),
      hall] with w hlim he
    exact hlim.congr he
  rw [ASLimit, ae_iff]
  rw [ae_iff] at hAS
  let bad : Set Ω := {ω | ¬ Tendsto (fun n => normalizedTrace (A n ω)) atTop (𝓝 (wishartLimit ρ k))}
  change (P.prod Q) {w : Ω × Ξ | w.1 ∈ bad} = 0 at hAS
  have hbad : {w : Ω × Ξ | w.1 ∈ bad} = bad ×ˢ (Set.univ : Set Ξ) := by
    ext w
    simp
  rw [hbad, Measure.prod_prod, measure_univ, mul_one] at hAS
  exact hAS

/-- The two hat expansions have different reverse-use coefficients [MP:98–137]. -/
def WishartRecurrence (ρ : ℝ) (a b : ℕ → ℕ → ℝ) : Prop :=
  (∀ i, a i i = 1 ∧ (0 < i → b i i = 1)) ∧
  (∀ i l, l < i → a i l =
    ∑ j : Fin i, if l ≤ j.val then a j.val l * b i (j.val + 1) else 0) ∧
  (∀ i l, 0 < l → l < i → b i l =
    ρ * ∑ j : Fin i, if l ≤ j.val then b j.val l * a (i - 1) j.val else 0)

section WishartHats

open VardimReal

local notation "S" => wishartProgram

/-- Widths relative to the column class. -/
private abbrev wishartRatio (ρ : ℝ) (c : Bool) : ℝ := if c then ρ else 1

/-- The fresh probe is excluded from the two alternating reverse histories. -/
private lemma wishart_reverse (t r : ℕ) :
    (S).reverse t r ↔ 0 < t ∧ 0 < r ∧ t % 2 ≠ r % 2 := by
  by_cases ht : t = 0 <;> by_cases hr : r = 0 <;>
    by_cases et : t % 2 = 1 <;> by_cases er : r % 2 = 1 <;>
    simp [Spec.reverse, wishartProgram, ht, hr, et, er] <;> omega

/-- Expand in formal hat coordinates before evaluating on their Gaussian law. -/
private def wishartHatCoeff (ρ : ℝ) : ℕ → ℕ → ℝ
  | 0, s => if s = 0 then 1 else 0
  | n + 1, s => (if s = n + 1 then 1 else 0) +
      ∑ r : Fin (n + 1), if (S).reverse (n + 1) r then
        (S).hatScale (wishartRatio ρ) (n + 1) * wishartHatCoeff ρ n r *
          wishartHatCoeff ρ (r.val - 1) s else 0
termination_by t _ => t
decreasing_by all_goals omega

/-- Only the new hat contributes at or above the diagonal. -/
private lemma wishartHatCoeff_top (ρ : ℝ) (t s : ℕ) (hs : t ≤ s) :
    wishartHatCoeff ρ t s = if s = t then 1 else 0 := by
  induction t using Nat.strong_induction_on generalizing s with
  | h t ih =>
    cases t with
    | zero => rw [wishartHatCoeff]
    | succ n =>
      have hz (r : Fin (n + 1)) : wishartHatCoeff ρ (r.val - 1) s = 0 := by
        rw [ih (r.val - 1) (by omega) s (by omega), if_neg (show s ≠ r.val - 1 by omega)]
      rw [wishartHatCoeff]
      simp [hz]

/-- The reversed history contributes only below the new hat. -/
private lemma wishartHatCoeff_lt (ρ : ℝ) {t s : ℕ} (h : s < t) :
    wishartHatCoeff ρ t s = ∑ r : Fin t, if (S).reverse t r then
      (S).hatScale (wishartRatio ρ) t * wishartHatCoeff ρ (t - 1) r *
        wishartHatCoeff ρ (r.val - 1) s else 0 := by
  cases t with
  | zero => omega
  | succ n => simp only [wishartHatCoeff.eq_2, if_neg h.ne, zero_add, Nat.add_sub_cancel]

/-- Group consecutive transposed and forward uses. -/
private lemma wishart_pairs (g : ℕ → ℝ) (i : ℕ) :
    (∑ r : Fin (2 * i), g r) = ∑ j : Fin i, (g (2 * j.val) + g (2 * j.val + 1)) := by
  rw [show 2 * i = i * 2 from Nat.mul_comm 2 i, Programs.GenX.MuonBatch.sum_fin_blocks g 2 i]
  simp [Nat.mul_comm, Fin.sum_univ_two]

/-- Restricting the formal expansion to each orientation yields the two TP3 recurrences. -/
private lemma wishartHatCoeff_recurrence (ρ : ℝ) :
    WishartRecurrence ρ (fun i l => wishartHatCoeff ρ (2 * i) (2 * l))
      (fun i l => wishartHatCoeff ρ (2 * i - 1) (2 * l - 1)) := by
  let c := wishartHatCoeff ρ
  have off {t s : ℕ} (h : t < s) : c t s = 0 := by
    exact (wishartHatCoeff_top ρ t s h.le).trans (if_neg h.ne')
  refine ⟨fun i => ⟨?_, fun _ => ?_⟩, ?_, ?_⟩
  · simp [wishartHatCoeff_top]
  · simp [wishartHatCoeff_top]
  · intro i l hl
    beta_reduce
    let g (r : ℕ) := if (S).reverse (2 * i) r then
      (S).hatScale (wishartRatio ρ) (2 * i) * c (2 * i - 1) r * c (r - 1) (2 * l) else 0
    rw [wishartHatCoeff_lt ρ (show 2 * l < 2 * i by omega)]
    change (∑ r : Fin (2 * i), g r) = _
    rw [wishart_pairs g i]
    have scale : (S).hatScale (wishartRatio ρ) (2 * i) = 1 := by
      simp [Spec.hatScale, Spec.inputClass, wishartProgram, wishartRatio,
        show 2 * i ≠ 0 by omega, show (2 * i) % 2 ≠ 1 by omega]
    refine Finset.sum_congr rfl fun j _ => ?_
    have even : ¬ (S).reverse (2 * i) (2 * j.val) := by
      rw [wishart_reverse]
      omega
    have odd : (S).reverse (2 * i) (2 * j.val + 1) := by
      rw [wishart_reverse]
      omega
    simp only [g, if_neg even, if_pos odd, zero_add, scale, one_mul, Nat.add_sub_cancel]
    rw [show 2 * (j.val + 1) - 1 = 2 * j.val + 1 by omega]
    by_cases h : l ≤ j.val
    · rw [if_pos h, mul_comm]
    · rw [if_neg h, off (show 2 * j.val < 2 * l by omega), mul_zero]
  · intro i l hp hl
    beta_reduce
    let t := 2 * i - 1
    let g (r : ℕ) := if (S).reverse t r then
      (S).hatScale (wishartRatio ρ) t * c (t - 1) r * c (r - 1) (2 * l - 1) else 0
    have ht : t + 1 = 2 * i := by
      dsimp [t]
      omega
    have hg : g t = 0 := by simp [g, wishart_reverse]
    have pairs : (∑ r : Fin t, g r) = ∑ j : Fin i, (g (2 * j.val) + g (2 * j.val + 1)) := by
      calc
        _ = ∑ r : Fin (t + 1), g r := by
          rw [Fin.sum_univ_castSucc]
          simp [hg]
        _ = _ := by rw [ht, wishart_pairs]
    rw [wishartHatCoeff_lt ρ (show 2 * l - 1 < 2 * i - 1 by omega), Finset.mul_sum]
    change (∑ r : Fin t, g r) = _
    rw [pairs]
    have ht0 : t ≠ 0 := by omega
    have ht1 : t % 2 = 1 := by omega
    have scale : (S).hatScale (wishartRatio ρ) t = ρ := by
      simp [Spec.hatScale, Spec.inputClass, wishartProgram, wishartRatio, ht0, ht1]
    refine Finset.sum_congr rfl fun j _ => ?_
    have odd : ¬ (S).reverse t (2 * j.val + 1) := by
      rw [wishart_reverse]
      omega
    simp only [g, if_neg odd, add_zero, scale]
    have ht' : t - 1 = 2 * (i - 1) := by omega
    rw [ht']
    by_cases h : l ≤ j.val
    · have even : (S).reverse t (2 * j.val) := by
        rw [wishart_reverse]
        omega
      rw [if_pos even, if_pos h]
      ring
    · simp [h, off (show 2 * j.val - 1 < 2 * l - 1 by omega)]

/-- Projection and constant instructions are jointly Lipschitz in all their arguments. -/
private lemma wishart_regular (T : ℕ) : FeedbackPLProgram S T 1 0 := by
  refine ⟨zero_le_one, ?_, ?_⟩
  · intro k _ u v
    cases k with
    | zero => simp [wishartProgram]
    | succ n =>
      simpa [wishartProgram, Real.norm_eq_abs] using
        norm_le_pi_norm (u - v) (Fin.natAdd (n + 1) (Fin.last n))
  · intro k _ u v
    simp [wishartProgram]

/-- Each multiplication after the probe reads the preceding output. -/
private lemma wishart_previous {T : ℕ} (ρ : ℝ) (r : Fin T) (hr : 0 < r.val)
    (h : EuclideanSpace ℝ (Fin T)) :
    (S).feedbackInput (wishartRatio ρ) r h =
      (S).feedbackRow (wishartRatio ρ) T ((S).outputClass (r.val - 1)) h
        ⟨r.val - 1, by omega⟩ := by
  rcases r with ⟨_ | n, hn⟩
  · exact (Nat.lt_irrefl 0 hr).elim
  · have hc : (S).inputClass (n + 1) = (S).outputClass n := by
      by_cases hz : n = 0
      · subst n
        rfl
      · by_cases he : n % 2 = 1
        · simp [Spec.inputClass, Spec.outputClass, wishartProgram, hz, he,
            show (n + 1) % 2 ≠ 1 by omega]
        · simp [Spec.inputClass, Spec.outputClass, wishartProgram, hz, he,
            show (n + 1) % 2 = 1 by omega]
    change 1 * (S).feedbackRow (wishartRatio ρ) T ((S).inputClass (n + 1)) h _ =
      (S).feedbackRow (wishartRatio ρ) T ((S).outputClass n) h _
    rw [one_mul, hc]
    rfl

/-- Discard the zero coefficients beyond the prefix used in a derivative. -/
private lemma wishart_prefix {n T : ℕ} (ρ : ℝ) (hn : n + 1 ≤ T) (h : Fin T → ℝ) :
    (∑ s : Fin T, wishartHatCoeff ρ n s * h s) =
      ∑ s : Fin (n + 1), wishartHatCoeff ρ n s * h (Fin.castLE hn s) := by
  obtain ⟨d, rfl⟩ : ∃ d, T = n + 1 + d := ⟨T - (n + 1), by omega⟩
  have hz (s : Fin d) : wishartHatCoeff ρ n (n + 1 + s.val) = 0 := by
    rw [wishartHatCoeff_top ρ n (n + 1 + s.val) (by omega),
      if_neg (show n + 1 + s.val ≠ n by omega)]
  rw [Fin.sum_univ_add]
  simp [Fin.castAdd, Fin.natAdd, Fin.castLE, hz]

/-- Evaluating a coefficient row distributes each reverse-use correction over the earlier hats. -/
private lemma wishart_expand_succ {T n : ℕ} (ρ : ℝ) (hk : n + 1 < T) (h : Fin T → ℝ) :
    (∑ s : Fin T, wishartHatCoeff ρ (n + 1) s * h s) = h ⟨n + 1, hk⟩ +
      ∑ r : Fin (n + 1), if (S).reverse (n + 1) r then
        (S).hatScale (wishartRatio ρ) (n + 1) * wishartHatCoeff ρ n r *
          (∑ s : Fin T, wishartHatCoeff ρ (r.val - 1) s * h s) else 0 := by
  have he (s : Fin T) : s.val = n + 1 ↔ s = ⟨n + 1, hk⟩ := by
    rw [Fin.ext_iff]
  have seed : (∑ s : Fin T, (if s.val = n + 1 then (1 : ℝ) else 0) * h s) =
      h ⟨n + 1, hk⟩ := by simp [he, ite_mul]
  simp_rw [wishartHatCoeff.eq_2, add_mul, Finset.sum_mul]
  rw [Finset.sum_add_distrib, seed, Finset.sum_comm]
  apply congrArg (h ⟨n + 1, hk⟩ + ·)
  refine Finset.sum_congr rfl fun r _ => ?_
  by_cases hr : (S).reverse (n + 1) r <;> simp [hr, Finset.mul_sum, mul_assoc]

/-- Stein's formula evaluates the formal expansion, including under a singular hat law. -/
private lemma wishart_row_expansion {ρ : ℝ} (hρ : 0 < ρ) {T : ℕ} (t : Fin T) :
    ∀ᵐ h ∂(S).feedbackHats (wishartRatio ρ) T,
      (S).feedbackRow (wishartRatio ρ) T ((S).outputClass t) h t =
        ∑ s : Fin T, wishartHatCoeff ρ t s * h s := by
  let R := wishartRatio ρ
  have pos (c : Bool) : 0 < R c := by cases c <;> simp [R, wishartRatio, hρ]
  suffices H : ∀ n (hn : n < T), ∀ᵐ h ∂(S).feedbackHats R T,
      (S).feedbackRow R T ((S).outputClass n) h ⟨n, hn⟩ =
        ∑ s : Fin T, wishartHatCoeff ρ n s * h s from H t.val t.isLt
  intro t
  induction t using Nat.strong_induction_on with
  | h t ih =>
    intro ht
    cases t with
    | zero =>
      apply ae_of_all
      intro h
      have eq0 := feedback_dot_fit S R (wishart_regular T) pos (⟨0, ht⟩ : Fin T) h
      have he (s : Fin T) : s.val = 0 ↔ s = ⟨0, ht⟩ := by
        rw [Fin.ext_iff]
      simpa [Spec.feedbackDot, wishartHatCoeff, he, ite_mul, sub_eq_zero] using eq0
    | succ n =>
      let k : Fin T := ⟨n + 1, ht⟩
      let e : Fin (n + 1) → Fin T := Fin.castLE ht.le
      let L : (Fin (n + 1) → ℝ) →L[ℝ] ℝ :=
        ∑ j : Fin (n + 1), wishartHatCoeff ρ n j • ContinuousLinearMap.proj j
      have applyL (u : Fin (n + 1) → ℝ) : L u = ∑ j : Fin (n + 1), wishartHatCoeff ρ n j * u j := by
        simp [L, ContinuousLinearMap.sum_apply, smul_eq_mul]
      have basis (j : Fin (n + 1)) : L (Pi.single j 1) = wishartHatCoeff ρ n j := by
        simp [applyL, Pi.single_apply, mul_ite]
      have pl : Limits.PseudoLipschitz (fun u => L u) ‖L‖ 0 := by
        intro u v
        simpa [Real.norm_eq_abs] using L.le_opNorm (u - v)
      have input (r : Fin T) (hr : 0 < r.val) (hlt : r.val - 1 < n + 1) :
          ∀ᵐ h ∂(S).feedbackHats R T, (S).feedbackInput R r h =
            ∑ s : Fin T, wishartHatCoeff ρ (r.val - 1) s * h s := by
        filter_upwards [ih _ hlt (show r.val - 1 < T by omega)] with h hh
        exact (wishart_previous ρ r hr h).trans hh
      have hu : ∀ᵐ h ∂(S).feedbackHats R T, (S).feedbackInput R k h = L (fun j => h (e j)) := by
        have hk : k.val - 1 < n + 1 := Nat.sub_lt (Nat.succ_pos n) Nat.zero_lt_one
        filter_upwards [input k (Nat.succ_pos n) hk] with h hh
        rw [hh, applyL]
        exact wishart_prefix ρ ht.le (fun s => h s)
      have hd := feedback_dot_of_unwinding S R (wishart_regular T) pos k
        (fun u => L u) L.differentiable pl hu
      have partialHat (j : Fin (n + 1)) : (S).hatPartial R k (fun u => L u) j =
          wishartHatCoeff ρ n j := by simp [Spec.hatPartial, L.fderiv, basis]
      have history (j : Fin (n + 1)) : ∀ᵐ h ∂(S).feedbackHats R T, (S).reverse k j →
          (S).feedbackInput R (e j) h = ∑ s : Fin T, wishartHatCoeff ρ (j.val - 1) s * h s := by
        by_cases hr : (S).reverse k j
        · have hj : (e j).val - 1 < n + 1 := (Nat.sub_le _ _).trans_lt j.isLt
          exact (input (e j) ((wishart_reverse _ _).mp hr).2.1 hj).mono fun _ hh _ => hh
        · exact ae_of_all _ fun _ h => (hr h).elim
      filter_upwards [hd, ae_all_iff.2 history] with h hdot hist
      rw [wishart_expand_succ ρ ht (fun s => h s), add_comm (h k)]
      apply sub_eq_iff_eq_add.mp
      refine hdot.trans (Finset.sum_congr rfl fun j _ => ?_)
      by_cases hr : (S).reverse k j
      · rw [if_pos hr, partialHat, if_pos hr]
        exact congrArg (fun x => _ * x) (hist j hr)
      · rw [if_neg hr]
        exact (if_neg hr).symm

theorem wishart_limit_coefficients {ρ : ℝ} (hρ : 0 < ρ) :
    ∃ a b, WishartRecurrence ρ a b ∧ ∀ k, wishartLimit ρ k = a k 0 := by
  refine ⟨_, _, wishartHatCoeff_recurrence ρ, fun k => ?_⟩
  let T := 2 * k + 1
  let R := wishartRatio ρ
  let z : Fin T := 0
  let t : Fin T := Fin.last (2 * k)
  let ν := (S).feedbackHats R T
  have pos (c : Bool) : 0 < R c := by cases c <;> simp [R, wishartRatio, hρ]
  have freeze : (S).freeze ((S).alpha R) = S := by
    have he : (fun n (_ : Fin n → ℝ) (u : Fin n → ℝ) =>
        (S).φ n (fun j => (S).alpha R j) u) = (S).φ := by
      funext n
      cases n <;> rfl
    rw [Spec.freeze, he]
  have hout : (S).outputClass t = true := by
    simp [t, Spec.outputClass, wishartProgram, show (2 * k) % 2 ≠ 1 by omega]
  have probe (h : EuclideanSpace ℝ (Fin T)) : (S).feedbackRow R T true h z = h z := by
    have eq0 := feedback_dot_fit S R (wishart_regular T) pos z h
    have hz : (S).outputClass (z : ℕ) = true := rfl
    simp only [Spec.feedbackDot, hz] at eq0
    have hnone (i : Fin (z : ℕ)) : False := by
      have hi := i.isLt
      simp [z] at hi
    rw [Finset.sum_eq_zero fun i _ => (hnone i).elim, sub_eq_zero] at eq0
    exact eq0
  have cov (s : Fin T) : (∫ h, h z * h s ∂ν) = if s = z then 1 else 0 := by
    rw [TransposeBounds.integral_coord_mul
      (((S).freeze ((S).alpha R)).stage_posSemidef R ((wishart_regular T).freeze_pl _) pos le_rfl),
      feedback_hat_cov S R (wishart_regular T) pos]
    by_cases hs : s = z
    · subst s
      simp [z, Spec.sameClass, Spec.hatScale, Spec.inputClass, Spec.feedbackInput, wishartProgram,
        R, wishartRatio, hρ.ne']
    · have hs0 : s.val ≠ 0 := fun h => hs (Fin.ext h)
      simp [Spec.sameClass, z, wishartProgram, hs0, hs]
  have limitEq : wishartLimit ρ k = ∫ h, (S).feedbackRow R T true h z *
      (S).feedbackRow R T true h t ∂ν := by
    dsimp only [ν, Spec.feedbackHats, Spec.feedbackRow]
    rw [freeze] <;> rfl
  rw [limitEq]
  calc
    _ = ∫ h, ∑ s : Fin T, wishartHatCoeff ρ t s * (h z * h s) ∂ν := by
      apply integral_congr_ae
      filter_upwards [wishart_row_expansion hρ t] with h hh
      rw [hout] at hh
      rw [probe, hh, Finset.mul_sum]
      exact Finset.sum_congr rfl fun s _ => by ring
    _ = ∑ s : Fin T, wishartHatCoeff ρ t s * ∫ h, h z * h s ∂ν := by
      rw [integral_finsetSum (f := fun (s : Fin T) (h : EuclideanSpace ℝ (Fin T)) =>
        wishartHatCoeff ρ t s * (h z * h s)) Finset.univ fun s _ =>
        ((TransposeBounds.memLp_coord z).integrable_mul (TransposeBounds.memLp_coord s)).const_mul
          (wishartHatCoeff ρ t s)]
      simp_rw [integral_const_mul]
      rfl
    _ = _ := by simp [cov, mul_ite, z, t]

end WishartHats

section Narayana

open Polynomial

/-- Finite coefficient inversion for the equation Y = z F(Y). -/
private lemma implicit_series_coeff (F : Polynomial ℝ) (E : Polynomial ℝ →+* PowerSeries ℝ)
    (hC : ∀ c, E (C c) = PowerSeries.C c) (hX : E X = PowerSeries.X * E F)
    (n : ℕ) (p : Polynomial ℝ) :
    ((n : ℝ) + 1) * PowerSeries.coeff (n + 1) (E p) =
      (p.derivative * F ^ (n + 1)).coeff n := by
  have splitE (q : Polynomial ℝ) :
      E q = PowerSeries.X * E (q.divX * F) + PowerSeries.C (q.coeff 0) := by
    calc
      E q = E (q.divX * X + C (q.coeff 0)) := congrArg E (divX_mul_X_add q).symm
      _ = _ := by
        rw [map_add, map_mul, hX, hC, map_mul]
        ring
  have shift (q : Polynomial ℝ) (m : ℕ) :
      PowerSeries.coeff (m + 1) (E q) = PowerSeries.coeff m (E (q.divX * F)) := by
    rw [splitE q]
    simp [PowerSeries.coeff_succ_X_mul, PowerSeries.coeff_C]
  induction n generalizing p with
  | zero =>
    rw [shift, splitE (p.divX * F)]
    simp [PowerSeries.coeff_C, coeff_mul, coeff_derivative, coeff_divX]
  | succ n ih =>
    let q := p.divX
    have hp : p.derivative = q.derivative * X + q := by
      simpa only [map_add, derivative_mul, derivative_X, mul_one, derivative_C, add_zero, q] using
        (congrArg derivative (divX_mul_X_add p)).symm
    have h₁ : (q * F).derivative * F ^ (n + 1) =
        q.derivative * F ^ (n + 2) + q * F.derivative * F ^ (n + 1) := by
      rw [derivative_mul, pow_succ F (n + 1)]
      ring
    have h₂ : (q * F ^ (n + 2)).derivative =
        q.derivative * F ^ (n + 2) + C ((n : ℝ) + 2) * (q * F.derivative * F ^ (n + 1)) := by
      rw [derivative_mul, derivative_pow_succ F (n + 1)]
      rw [show ((n + 1 : ℕ) : ℝ) + 1 = (n : ℝ) + 2 by norm_num [Nat.cast_add] <;> ring]
      ring
    have h₃ : p.derivative * F ^ (n + 2) =
        q * F ^ (n + 2) + (q.derivative * F ^ (n + 2)) * X := by
      rw [hp]
      ring
    have hi := ih (q * F)
    rw [h₁, coeff_add] at hi
    have hd := coeff_derivative (q * F ^ (n + 2)) n
    rw [h₂, coeff_add, coeff_C_mul] at hd
    rw [shift, h₃, coeff_add, coeff_mul_X]
    change ((n.succ : ℝ) + 1) * PowerSeries.coeff (n + 1) (E (q * F)) = _
    rw [Nat.cast_succ]
    apply mul_right_cancel₀ (show (n : ℝ) + 1 ≠ 0 by positivity)
    linear_combination ((n : ℝ) + 2) * hi + hd

/-- The two binomial factors select complementary subset sizes in degree k. -/
private lemma narayana_kernel_coeff (ρ : ℝ) (k : ℕ) :
    (((1 + C ρ * X) * (1 + X) : Polynomial ℝ) ^ (k + 1)).coeff k =
      ((k : ℝ) + 1) * narayanaMoment ρ (k + 1) := by
  have scaled (n j : ℕ) : ((1 + C ρ * X) ^ n).coeff j =
      (n.choose j : ℝ) * ρ ^ j := by
    induction n generalizing j with
    | zero => cases j <;> simp [coeff_one]
    | succ n ih =>
      rw [pow_succ, mul_add, mul_one, ← mul_assoc, coeff_add]
      cases j with
      | zero => simp [ih]
      | succ j =>
        rw [coeff_mul_X, coeff_mul_C, ih, ih, Nat.choose_succ_succ, Nat.cast_add, pow_succ]
        ring
  simp only [mul_pow, coeff_mul, Finset.Nat.sum_antidiagonal_eq_sum_range_succ, scaled,
    coeff_one_add_X_pow, narayanaMoment, Nat.succ_ne_zero, if_false, Nat.cast_succ, Finset.mul_sum]
  rw [Finset.Nat.sum_antidiagonal_eq_sum_range_succ
    (fun a b => ((k + 1).choose a : ℝ) * ρ ^ a * ((k + 1).choose b)), ← Fin.sum_univ_eq_sum_range]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [show k - j.val = (k + 1) - (j.val + 1) by omega,
    Nat.choose_symm (show j.val + 1 ≤ k + 1 by omega)]
  field_simp [show (k : ℝ) + 1 ≠ 0 by positivity] <;> ring

/-- The zero-constant solution is constructed one degree at a time. -/
private def narayanaTail (ρ : ℝ) : ℕ → ℝ
  | 0 => 0
  | n + 1 => ∑ j : Fin (n + 1),
      ((if j.val = 0 then 1 else 0) + narayanaTail ρ j.val) *
        ((if n - j.val = 0 then 1 else 0) + ρ * narayanaTail ρ (n - j.val))
termination_by n => n
decreasing_by all_goals omega

/-- The Narayana coefficient formula satisfies the convolution in [MP:145], including M₁ = 1. -/
theorem narayana_convolution (ρ : ℝ) (k : ℕ) :
    narayanaMoment ρ (k + 1) = ∑ j : Fin (k + 1), narayanaMoment ρ j.val *
      (if k = j.val then 1 else ρ * narayanaMoment ρ (k - j.val)) := by
  let Y : PowerSeries ℝ := PowerSeries.mk (narayanaTail ρ)
  let F : Polynomial ℝ := (1 + C ρ * X) * (1 + X)
  let E := eval₂RingHom PowerSeries.C Y
  have hC (c : ℝ) : E (C c) = PowerSeries.C c := eval₂_C ..
  have hY : E X = Y := eval₂_X ..
  have root : E X = PowerSeries.X * E F := by
    rw [hY]
    simp only [F, map_mul, map_add, map_one, hC, hY]
    rw [mul_comm (1 + PowerSeries.C ρ * Y) (1 + Y)]
    apply PowerSeries.ext
    intro m
    cases m with
    | zero => simp [Y, narayanaTail]
    | succ n =>
      rw [PowerSeries.coeff_succ_X_mul, PowerSeries.coeff_mul,
        Finset.Nat.sum_antidiagonal_eq_sum_range_succ (fun a b => PowerSeries.coeff a (1 + Y) *
          PowerSeries.coeff b (1 + PowerSeries.C ρ * Y)), ← Fin.sum_univ_eq_sum_range]
      simp only [Y, PowerSeries.coeff_mk, map_add, PowerSeries.coeff_one, PowerSeries.coeff_C_mul]
      rw [narayanaTail]
  have positive (n : ℕ) : narayanaTail ρ (n + 1) = narayanaMoment ρ (n + 1) := by
    have H := implicit_series_coeff F E hC root n X
    rw [hY, derivative_X, one_mul, narayana_kernel_coeff ρ n] at H
    exact mul_left_cancel₀ (by positivity : (n : ℝ) + 1 ≠ 0) (by simpa [Y] using H)
  have left (n : ℕ) :
      (if n = 0 then 1 else 0) + narayanaTail ρ n = narayanaMoment ρ n := by
    cases n with
    | zero => simp [narayanaMoment, narayanaTail]
    | succ n => simpa using positive n
  rw [← positive k, narayanaTail]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [left]
  by_cases hj : k = j.val
  · simp [if_pos hj, show k - j.val = 0 by omega, narayanaTail]
  · have hn : k - j.val ≠ 0 := by omega
    have hM : narayanaTail ρ (k - j.val) = narayanaMoment ρ (k - j.val) := by
      simpa [hn] using left (k - j.val)
    simp [hj, hn, hM]

end Narayana

/-- Both triangular arrays are determined on the indices in the hat expansions [MP:101–105,141]. -/
theorem wishart_coefficients_narayana {ρ : ℝ} {a b} (h : WishartRecurrence ρ a b)
    (i j : ℕ) (hj : j ≤ i) :
    a i j = narayanaMoment ρ (i - j) ∧
      (0 < j → b i j = if j = i then 1 else ρ * narayanaMoment ρ (i - j)) := by
  have tail (l n : ℕ) (f : ℕ → ℝ) :
      (∑ t : Fin (l + n), if l ≤ t.val then f t.val else 0) =
        ∑ t : Fin n, f (l + t.val) := by
    have off (t : Fin l) : ¬ l ≤ t.val := not_le.mpr t.isLt
    rw [Fin.sum_univ_add]
    simp [Fin.castAdd, Fin.natAdd, off]
  suffices H : ∀ d x l : ℕ, l ≤ x → x - l = d →
      a x l = narayanaMoment ρ d ∧
        (0 < l → b x l = if l = x then 1 else ρ * narayanaMoment ρ d) by
    exact H _ i j hj rfl
  intro d
  induction d using Nat.strong_induction_on with
  | h d ih =>
    intro x l hl hd
    cases d with
    | zero =>
      have hlx : l = x := by omega
      subst l
      simpa [narayanaMoment] using h.1 x
    | succ k =>
      have hx : x = l + (k + 1) := by omega
      have earlier (u v : ℕ) (hv : v ≤ u) (hu : u - v < k + 1) :=
        ih (u - v) hu u v hv rfl
      have shift (f : ℕ → ℝ) :
          (∑ t : Fin x, if l ≤ t.val then f t.val else 0) =
            ∑ t : Fin (k + 1), f (l + t.val) := by
              rw [hx]
              exact tail l (k + 1) f
      constructor
      · rw [h.2.1 x l (by omega), shift (fun r => a r l * b x (r + 1)), narayana_convolution ρ k]
        refine Finset.sum_congr rfl fun t _ => ?_
        have ht := t.isLt
        rw [(earlier (l + t.val) l (by omega) (by omega)).1,
          (earlier x (l + t.val + 1) (by omega) (by omega)).2 (by omega)]
        simp only [show l + t.val - l = t.val by omega,
          show x - (l + t.val + 1) = k - t.val by omega,
          show (l + t.val + 1 = x) ↔ (k = t.val) by omega]
      · intro hpos
        rw [if_neg (show l ≠ x by omega), h.2.2 x l hpos (by omega), shift (fun r => b r l * a (x - 1) r),
          narayana_convolution ρ k]
        congr 1
        let f (t : Fin (k + 1)) := narayanaMoment ρ t.val *
          (if k = t.val then 1 else ρ * narayanaMoment ρ (k - t.val))
        change _ = ∑ t, f t
        rw [← Equiv.sum_comp (Fin.revPerm (n := k + 1)) f]
        refine Finset.sum_congr rfl fun t _ => ?_
        have ht := t.isLt
        rw [(earlier (l + t.val) l (by omega) (by omega)).2 hpos,
          (earlier (x - 1) (l + t.val) (by omega) (by omega)).1]
        have hrev : (Fin.revPerm t).val = k - t.val := by
          simp only [Fin.revPerm_apply, Fin.rev] <;> omega
        simp only [f, hrev,
          show l + t.val - l = t.val by omega,
          show x - 1 - (l + t.val) = k - t.val by omega,
          show k - (k - t.val) = t.val by omega,
          show (k = k - t.val) ↔ (l = l + t.val) by omega]
        exact mul_comm _ _

/-- The row-normalized Gaussian Gram traces converge almost surely [MP:25–39, eq:MPMomentConverge corrected]. -/
theorem marchenkoPastur_trace_moments (X : RectDraw P m) {ρ : ℝ} (h : Aspect m ρ) (k : ℕ) :
    ASLimit P (fun n ω => normalizedTrace (wishart (X.raw n ω) ^ k)) (narayanaMoment ρ k) := by
  obtain ⟨a, b, hab, he⟩ := wishart_limit_coefficients h.2.1
  simpa only [he k, (wishart_coefficients_narayana hab k 0 (Nat.zero_le k)).1, Nat.sub_zero] using
    wishart_trace_to_program X h k

open Set

/-- The continuous density after the substitution x = 1 + s² − 2s cos θ. -/
private def angularDensity (s t : ℝ) : ℝ :=
  2 / Real.pi * Real.sin t ^ 2 / (1 + s ^ 2 - 2 * s * Real.cos t)

/-- The arctangent primitive has a removable endpoint singularity at unit aspect. -/
private lemma angular_mass {s : ℝ} (hs : 0 < s) (hs₁ : s ≤ 1) :
    ∫⁻ t in Ioo 0 Real.pi, ENNReal.ofReal (angularDensity s t) = 1 := by
  have hpos (t : ℝ) (ht : t ∈ Ioo 0 Real.pi) : 0 < 1 + s ^ 2 - 2 * s * Real.cos t := by
    have hc := Real.strictAntiOn_cos (show (0 : ℝ) ∈ Icc 0 Real.pi from
      ⟨le_rfl, Real.pi_pos.le⟩) (Ioo_subset_Icc_self ht) ht.1
    rw [Real.cos_zero] at hc
    nlinarith [sq_nonneg (1 - s), mul_pos hs (sub_pos.mpr hc)]
  suffices ∃ F : ℝ → ℝ, Continuous F ∧ F Real.pi - F 0 = 1 ∧
      ∀ t ∈ Ioo 0 Real.pi, HasDerivAt F (angularDensity s t) t by
    obtain ⟨F, hF, hends, hD⟩ := this
    have hn (t : ℝ) (ht : t ∈ Ioo 0 Real.pi) : 0 ≤ angularDensity s t :=
      div_nonneg (by positivity) (hpos t ht).le
    have hi := intervalIntegral.integrableOn_deriv_of_nonneg hF.continuousOn hD hn
    have hi' : IntervalIntegrable (angularDensity s) volume 0 Real.pi :=
      (intervalIntegrable_iff_integrableOn_Ioc_of_le Real.pi_pos.le).2 hi
    have he := intervalIntegral.integral_eq_sub_of_hasDerivAt_of_le Real.pi_pos.le
      hF.continuousOn hD hi'
    rw [intervalIntegral.integral_of_le Real.pi_pos.le, integral_Ioc_eq_integral_Ioo, hends] at he
    have hio : IntegrableOn (angularDensity s) (Ioo 0 Real.pi) := hi.mono_set Ioo_subset_Ioc_self
    rw [← ofReal_integral_eq_lintegral_ofReal hio
      ((ae_restrict_mem measurableSet_Ioo).mono hn), he, ENNReal.ofReal_one]
  rcases lt_or_eq_of_le hs₁ with hlt | rfl
  · have hd (t : ℝ) : 0 < 1 - s * Real.cos t := by
      nlinarith [mul_nonneg hs.le (sub_nonneg.mpr (Real.cos_le_one t))]
    let u := fun t => s * Real.sin t / (1 - s * Real.cos t)
    have hu : Continuous u :=
      (continuous_const.mul Real.continuous_sin).div
        (continuous_const.sub (continuous_const.mul Real.continuous_cos)) (fun t => (hd t).ne')
    refine ⟨fun t => 2 / Real.pi * (Real.sin t / (2 * s) + t / 2 -
      ((1 - s ^ 2) / (2 * s ^ 2)) * Real.arctan (u t)), ?_, ?_, ?_⟩
    · fun_prop
    · simp [u, Real.pi_ne_zero] <;> field_simp [Real.pi_ne_zero] <;> ring
    · intro t ht
      let D := 1 + s ^ 2 - 2 * s * Real.cos t
      have hD : 0 < D := hpos t ht
      have hsin₂ : Real.sin t ^ 2 = 1 - Real.cos t ^ 2 := by
        linarith [Real.sin_sq_add_cos_sq t]
      have hrat : 1 + u t ^ 2 = D / (1 - s * Real.cos t) ^ 2 := by
        dsimp [u, D]
        field_simp [(hd t).ne'] <;> ring_nf <;> simp only [hsin₂] <;> ring
      have du : HasDerivAt u ((s * Real.cos t - s ^ 2) / (1 - s * Real.cos t) ^ 2) t := by
        convert ((Real.hasDerivAt_sin t).const_mul s).div
          (((Real.hasDerivAt_cos t).const_mul s).const_sub 1) (hd t).ne' using 1
        field_simp [(hd t).ne'] <;> ring_nf <;> simp only [hsin₂] <;> ring
      have dat : HasDerivAt (fun x => Real.arctan (u x)) ((s * Real.cos t - s ^ 2) / D) t := by
        convert du.arctan using 1
        rw [hrat]
        field_simp [hD.ne', (hd t).ne'] <;> ring
      have hv : angularDensity s t = 2 / Real.pi * (Real.cos t / (2 * s) + 1 / 2 -
          (1 - s ^ 2) / (2 * s ^ 2) * ((s * Real.cos t - s ^ 2) / D)) := by
        change 2 / Real.pi * Real.sin t ^ 2 / D = _
        field_simp [hs.ne', Real.pi_ne_zero, hD.ne'] <;> simp only [D, hsin₂] <;> ring
      rw [hv]
      exact ((((Real.hasDerivAt_sin t).div_const (2 * s)).add
        ((hasDerivAt_id t).div_const 2)).sub
        (dat.const_mul ((1 - s ^ 2) / (2 * s ^ 2)))).const_mul (2 / Real.pi)
  · refine ⟨fun t => (t + Real.sin t) / Real.pi, by fun_prop, ?_, ?_⟩
    · simp [Real.pi_ne_zero]
    · intro t ht
      convert ((hasDerivAt_id' t).add (Real.hasDerivAt_sin t)).div_const Real.pi using 1
      unfold angularDensity
      have hp : 0 < 2 - 2 * Real.cos t := by linarith [hpos t ht]
      rw [show (1 : ℝ) + 1 ^ 2 - 2 * 1 * Real.cos t = 2 - 2 * Real.cos t by ring,
        div_eq_iff hp.ne']
      field_simp
      linear_combination Real.sin_sq_add_cos_sq t

/-- The continuous mass for s > 1 follows by factoring s² out of the angular denominator. -/
private lemma angular_mass_all {s : ℝ} (hs : 0 < s) :
    ∫⁻ t in Ioo 0 Real.pi, ENNReal.ofReal (angularDensity s t) =
      if s ≤ 1 then 1 else ENNReal.ofReal ((s ^ 2)⁻¹) := by
  split_ifs with h
  · exact angular_mass hs h
  · have hs' : s⁻¹ ≤ 1 := inv_le_one_of_one_le₀ (le_of_not_ge h)
    have he (t : ℝ) : angularDensity s t = (s ^ 2)⁻¹ * angularDensity s⁻¹ t := by
      have hd : 1 + s⁻¹ ^ 2 - 2 * s⁻¹ * Real.cos t =
          (1 + s ^ 2 - 2 * s * Real.cos t) / s ^ 2 := by
        field_simp [hs.ne'] <;> ring
      have hden : 0 < 1 + s ^ 2 - 2 * s * Real.cos t := by
        nlinarith [sq_pos_of_pos (sub_pos.mpr (lt_of_not_ge h)),
          mul_nonneg hs.le (sub_nonneg.mpr (Real.cos_le_one t))]
      unfold angularDensity
      rw [hd, div_div_eq_mul_div]
      field_simp [hs.ne', Real.pi_ne_zero, hden.ne'] <;> ring
    simp_rw [he, ENNReal.ofReal_mul (inv_nonneg.mpr (sq_nonneg s))]
    rw [lintegral_const_mul' _ _ ENNReal.ofReal_ne_top, angular_mass (inv_pos.mpr hs) hs', mul_one]

/-- Outside the open spectral interval the square-root numerator vanishes, endpoints included. -/
private lemma edge_sqrt_zero {a b x : ℝ} (hab : a ≤ b) (hx : x ∉ Ioo a b) :
    Real.sqrt ((b - x) * (x - a)) = 0 := by
  apply Real.sqrt_eq_zero_of_nonpos
  by_cases hxa : a < x
  · have hb : b ≤ x := le_of_not_gt fun h => hx ⟨hxa, h⟩
    exact mul_nonpos_of_nonpos_of_nonneg (sub_nonpos.mpr hb) (sub_nonneg.mpr hxa.le)
  · have ha := le_of_not_gt hxa
    exact mul_nonpos_of_nonneg_of_nonpos (sub_nonneg.mpr (ha.trans hab)) (sub_nonpos.mpr ha)

/-- Normalization of the atom and density includes the integrable edge at ρ = 1 [MP:18–21]. -/
theorem marchenkoPastur_compact {ρ : ℝ} (h : 0 < ρ) : CompactLaw (marchenkoPastur ρ) := by
  let s := Real.sqrt ρ
  let a := (1 - s) ^ 2
  let b := (1 + s) ^ 2
  let g := fun x : ℝ => ENNReal.ofReal (Real.sqrt ((b - x) * (x - a)) / (2 * Real.pi * ρ * x))
  have hs : 0 < s := Real.sqrt_pos.2 h
  have hsρ : s ^ 2 = ρ := Real.sq_sqrt h.le
  have hab : a ≤ b := by
    dsimp only [a, b]
    nlinarith
  have hg : Measurable g := by
    dsimp only [g]
    fun_prop
  have hoff (x : ℝ) (hx : x ∉ Ioo a b) : g x = 0 := by simp [g, edge_sqrt_zero hab hx]
  change IsProbabilityMeasure (ENNReal.ofReal (1 - ρ⁻¹) • Measure.dirac 0 + volume.withDensity g) ∧ _
  constructor
  · let u := fun t => 1 + s ^ 2 - 2 * s * Real.cos t
    have hu : Continuous u := by
      dsimp only [u]
      fun_prop
    have hm : StrictMonoOn u (Icc 0 Real.pi) := by
      intro t ht v hv htv
      dsimp [u]
      nlinarith [mul_pos hs (sub_pos.mpr (Real.strictAntiOn_cos ht hv htv))]
    have him : u '' Ioo 0 Real.pi = Ioo a b := by
      rw [hu.continuousOn.image_Ioo_of_strictMonoOn Real.pi_pos.le hm]
      congr 1 <;> simp [u, a, b] <;> ring
    have hd (t : ℝ) : HasDerivAt u (2 * s * Real.sin t) t := by
      convert ((Real.hasDerivAt_cos t).const_mul (2 * s)).const_sub (1 + s ^ 2) using 1 <;> ring
    have mass : ∫⁻ x, g x = ∫⁻ t in Ioo 0 Real.pi, ENNReal.ofReal (angularDensity s t) := by
      calc
        ∫⁻ x, g x = ∫⁻ x in Ioo a b, g x := by
          apply Eq.symm
          apply setLIntegral_eq_of_support_subset
          exact fun x hx => by_contra fun hn => hx (hoff x hn)
        _ = _ := by
          rw [← him, lintegral_image_eq_lintegral_abs_deriv_mul measurableSet_Ioo
            (fun t _ => (hd t).hasDerivWithinAt) (hm.injOn.mono Ioo_subset_Icc_self)]
          apply lintegral_congr_ae
          filter_upwards [ae_restrict_mem measurableSet_Ioo] with t ht
          have hsin := Real.sin_pos_of_pos_of_lt_pi ht.1 ht.2
          have hr : Real.sqrt ((b - u t) * (u t - a)) = 2 * s * Real.sin t := by
            rw [show (b - u t) * (u t - a) = (2 * s * Real.sin t) ^ 2 by
              dsimp [u, a, b]
              linear_combination -4 * s ^ 2 * Real.sin_sq_add_cos_sq t]
            exact Real.sqrt_sq (by positivity)
          change ENNReal.ofReal |2 * s * Real.sin t| *
            ENNReal.ofReal (Real.sqrt ((b - u t) * (u t - a)) / (2 * Real.pi * ρ * u t)) = _
          rw [abs_of_pos (by positivity), ← ENNReal.ofReal_mul (by positivity), hr]
          congr 1
          have hx : u t ∈ Ioo a b := him ▸ mem_image_of_mem u ht
          have hu₀ : u t ≠ 0 := ((sq_nonneg (1 - s)).trans_lt hx.1).ne'
          change (2 * s * Real.sin t) * (2 * s * Real.sin t / (2 * Real.pi * ρ * u t)) =
            2 / Real.pi * Real.sin t ^ 2 / u t
          rw [← hsρ]
          field_simp [hs.ne', Real.pi_ne_zero, hu₀] <;> ring
    refine ⟨?_⟩
    simp only [Measure.add_apply, Measure.smul_apply, smul_eq_mul, measure_univ, mul_one,
      withDensity_apply _ MeasurableSet.univ, Measure.restrict_univ]
    rw [mass, angular_mass_all hs]
    split_ifs with hs₁
    · have hρ : ρ ≤ 1 := by nlinarith [mul_nonneg (sub_nonneg.mpr hs₁) (show 0 ≤ 1 + s by linarith)]
      rw [ENNReal.ofReal_of_nonpos (sub_nonpos.mpr ((one_le_inv₀ h).2 hρ)), zero_add]
    · have hρ : 1 ≤ ρ := by nlinarith [sq_nonneg (s - 1), lt_of_not_ge hs₁]
      rw [hsρ, ← ENNReal.ofReal_add (sub_nonneg.mpr (inv_le_one_of_one_le₀ hρ))
        (inv_nonneg.mpr h.le)]
      simp
  · refine ⟨b, ?_⟩
    change ∀ᵐ x ∂(ENNReal.ofReal (1 - ρ⁻¹) • Measure.dirac 0 + volume.withDensity g), |x| ≤ b
    refine ae_add_measure_iff.2 ⟨?_, ?_⟩
    · refine Measure.ae_smul_measure ?_ _
      rw [ae_dirac_eq]
      change |(0 : ℝ)| ≤ b
      simpa only [abs_zero] using sq_nonneg (1 + s)
    · apply (ae_withDensity_iff hg).2
      exact .of_forall fun x hx => by
        have hmem : x ∈ Ioo a b := by_contra fun hn => hx (hoff x hn)
        rw [abs_of_nonneg (le_trans (sq_nonneg _) hmem.1.le)]
        exact hmem.2.le

/-- A continuous test is integrable on the compact interval carrying the law. -/
private lemma compactLaw_integrable {μ : Measure ℝ} (hμ : CompactLaw μ)
    {f : ℝ → ℝ} (hf : Continuous f) : Integrable f μ := by
  obtain ⟨hp, R, hR⟩ := hμ
  letI := hp
  have hm : ∀ᵐ x ∂μ, x ∈ Icc (-R) R := hR.mono fun _ hx => abs_le.mp hx
  have hi := hf.continuousOn.integrableOn_compact (μ := μ) (isCompact_Icc (a := -R) (b := R))
  rwa [IntegrableOn, Measure.restrict_eq_self_of_ae_mem hm] at hi

/-- Multiplying the MP density by x gives a translated, scaled semicircle probability [MP:149]. -/
theorem marchenkoPastur_tilt {ρ : ℝ} (h : 0 < ρ) (k : ℕ) :
    moment (marchenkoPastur ρ) (k + 1) =
      ∫ x, (1 + ρ + Real.sqrt ρ * x) ^ k ∂semicircleLaw := by
  let s := Real.sqrt ρ
  let a := (1 - s) ^ 2
  let b := (1 + s) ^ 2
  let r := fun x : ℝ => Real.sqrt ((b - x) * (x - a))
  let d := fun x : ℝ => r x / (2 * Real.pi * ρ * x)
  have hs : 0 < s := Real.sqrt_pos.2 h
  have hsρ : s ^ 2 = ρ := Real.sq_sqrt h.le
  have hab : a ≤ b := by
    dsimp only [a, b]
    nlinarith
  have hd (x : ℝ) : 0 ≤ d x := by
    by_cases hx : 0 ≤ x
    · exact div_nonneg (Real.sqrt_nonneg _) (by positivity)
    · have ho : x ∉ Ioo a b := fun hx' => hx ((sq_nonneg _).trans hx'.1.le)
      simp [d, r, edge_sqrt_zero hab ho]
  have hi := compactLaw_integrable (marchenkoPastur_compact h)
    (show Continuous (fun x : ℝ => x ^ (k + 1)) by fun_prop)
  change Integrable _ (ENNReal.ofReal (1 - ρ⁻¹) • Measure.dirac 0 +
    volume.withDensity (fun x => ENNReal.ofReal (d x))) at hi
  obtain ⟨hi₀, hi₁⟩ := integrable_add_measure.mp hi
  change (∫ x, x ^ (k + 1) ∂(ENNReal.ofReal (1 - ρ⁻¹) • Measure.dirac 0 +
    volume.withDensity (fun x => ENNReal.ofReal (d x)))) = _
  rw [integral_add_measure hi₀ hi₁, integral_smul_measure, integral_dirac]
  simp only [zero_pow (Nat.succ_ne_zero k), smul_zero, zero_add]
  have hdm : Measurable (fun x => ENNReal.ofReal (d x)) := by
    dsimp only [d, r]
    fun_prop
  rw [integral_withDensity_eq_integral_toReal_smul hdm
    (.of_forall fun _ => ENNReal.ofReal_lt_top)]
  simp_rw [ENNReal.toReal_ofReal (hd _), smul_eq_mul]
  let f := fun x : ℝ => r x / (2 * Real.pi * ρ) * x ^ k
  have hcancel : (∫ x, d x * x ^ (k + 1)) = ∫ x, f x := by
    apply integral_congr_ae
    refine Eventually.of_forall fun x => ?_
    by_cases hx : x = 0
    · subst x
      have h₀ : (0 : ℝ) ∉ Ioo a b := fun hx => (sq_nonneg (1 - s)).not_gt hx.1
      have hr₀ : r 0 = 0 := edge_sqrt_zero hab h₀
      simp [d, f, hr₀]
    · dsimp only [d, f]
      rw [pow_succ]
      field_simp [Real.pi_ne_zero, h.ne', hx] <;> ring
  rw [hcancel]
  let u := fun y : ℝ => 1 + ρ + s * y
  have hu : Function.Surjective u := fun x => ⟨(x - (1 + ρ)) / s, by
    dsimp only [u]
    field_simp [hs.ne'] <;> ring⟩
  have hud (y : ℝ) : HasDerivAt u s y := by
    simpa [u] using ((hasDerivAt_id y).const_mul s).const_add (1 + ρ)
  have hsubst := integral_image_eq_integral_abs_deriv_smul (s := (univ : Set ℝ)) (f' := fun _ => s)
    MeasurableSet.univ (fun y _ => (hud y).hasDerivWithinAt)
    (show InjOn u univ from fun x _ y _ he => by
      have he' : 1 + ρ + s * x = 1 + ρ + s * y := he
      exact mul_left_cancel₀ hs.ne' (add_left_cancel he')) f
  simp only [image_univ, hu.range_eq, Measure.restrict_univ] at hsubst
  have hsc : Measurable (fun y : ℝ => ENNReal.ofReal (Real.sqrt (4 - y ^ 2) / (2 * Real.pi))) := by
    fun_prop
  rw [hsubst, semicircleLaw, integral_withDensity_eq_integral_toReal_smul hsc
    (.of_forall fun _ => ENNReal.ofReal_lt_top)]
  apply integral_congr_ae
  apply Eventually.of_forall
  intro y
  have hr : r (u y) = s * Real.sqrt (4 - y ^ 2) := by
    dsimp [r, u, a, b]
    rw [← hsρ, show ((1 + s) ^ 2 - (1 + s ^ 2 + s * y)) *
      (1 + s ^ 2 + s * y - (1 - s) ^ 2) = s ^ 2 * (4 - y ^ 2) by ring,
      Real.sqrt_mul (sq_nonneg s), Real.sqrt_sq hs.le]
  simp only [f, hr, abs_of_pos hs, smul_eq_mul, ENNReal.toReal_ofReal (by positivity :
    0 ≤ Real.sqrt (4 - y ^ 2) / (2 * Real.pi))]
  change s * (s * Real.sqrt (4 - y ^ 2) / (2 * Real.pi * ρ) * u y ^ k) =
    Real.sqrt (4 - y ^ 2) / (2 * Real.pi) * u y ^ k
  rw [← hsρ]
  field_simp [Real.pi_ne_zero, hs.ne'] <;> ring

/-- Inserting the zero odd moments into Catalan convolution gives the semicircle recursion. -/
private lemma semicircle_convolution (p : ℕ) :
    semicircleMoment (p + 1) = ∑ i ∈ Finset.range p,
      semicircleMoment i * semicircleMoment (p - 1 - i) := by
  have ev (n : ℕ) : semicircleMoment (2 * n) = (catalan n : ℝ) := by
    rw [semicircleMoment, if_pos (by omega : (2 * n) % 2 = 0), show 2 * n / 2 = n by omega]
  have od (n : ℕ) : semicircleMoment (2 * n + 1) = 0 := by
    rw [semicircleMoment, if_neg (by omega : (2 * n + 1) % 2 ≠ 0)]
  by_cases hp : p % 2 = 0
  · rw [show semicircleMoment (p + 1) = 0 by rw [semicircleMoment, if_neg (by omega)]]
    symm
    apply Finset.sum_eq_zero
    intro i hi
    have hip := Finset.mem_range.mp hi
    by_cases he : i % 2 = 0
    · rw [show semicircleMoment (p - 1 - i) = 0 by rw [semicircleMoment, if_neg (by omega)], mul_zero]
    · rw [show semicircleMoment i = 0 by rw [semicircleMoment, if_neg he], zero_mul]
  · obtain ⟨n, rfl⟩ : ∃ n, p = 2 * n + 1 := ⟨p / 2, by omega⟩
    let f := fun i => semicircleMoment i * semicircleMoment (2 * n - i)
    have pairs (m : ℕ) : ∑ i ∈ Finset.range (2 * m + 1), f i =
        ∑ j ∈ Finset.range (m + 1), f (2 * j) := by
      induction m with
      | zero => simp
      | succ m ih =>
        rw [show 2 * (m + 1) + 1 = (2 * m + 1) + 1 + 1 by omega,
          Finset.sum_range_succ, Finset.sum_range_succ _ (2 * m + 1), ih,
          Finset.sum_range_succ _ (m + 1)]
        simp [f, od, show 2 * m + 1 + 1 = 2 * (m + 1) by omega]
    rw [show 2 * n + 1 + 1 = 2 * (n + 1) by omega, ev]
    change (catalan (n + 1) : ℝ) = ∑ i ∈ Finset.range (2 * n + 1), f i
    rw [pairs, catalan_succ, Nat.cast_sum,
      Fin.sum_univ_eq_sum_range (fun j => ((catalan j * catalan (n - j) : ℕ) : ℝ))]
    apply Finset.sum_congr rfl
    intro j hj
    simp [f, show 2 * n - 2 * j = 2 * (n - j) by omega, ev]

/-- The two terms of the divided difference of xᵖ(c+sx)ᵏ give two finite convolutions. -/
private lemma mixed_semicircle_convolution (c s : ℝ) (H : ℕ → ℕ → ℝ)
    (base : ∀ p, H p 0 = semicircleMoment p)
    (step : ∀ p k, H p (k + 1) = c * H p k + s * H (p + 1) k) (k p : ℕ) :
    H (p + 1) k =
      (∑ i ∈ Finset.range p, H i 0 * H (p - 1 - i) k) +
      s * ∑ j ∈ Finset.range k, H p j * H 0 (k - 1 - j) := by
  induction k generalizing p with
  | zero => simpa only [base, Finset.sum_range_zero, mul_zero, add_zero] using semicircle_convolution p
  | succ k ih =>
    have row :
        (∑ i ∈ Finset.range p, H i 0 * H (p - 1 - i) (k + 1)) =
          c * (∑ i ∈ Finset.range p, H i 0 * H (p - 1 - i) k) +
          s * ∑ i ∈ Finset.range p, H i 0 * H (p - i) k := by
      rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
      apply Finset.sum_congr rfl
      intro i hi
      have hip := Finset.mem_range.mp hi
      rw [step, show p - 1 - i + 1 = p - i by omega]
      ring
    have col :
        (∑ j ∈ Finset.range (k + 1), H p j * H 0 (k - j)) =
          c * (∑ j ∈ Finset.range k, H p j * H 0 (k - 1 - j)) +
          s * (∑ j ∈ Finset.range k, H (p + 1) j * H 0 (k - 1 - j)) + H p 0 * H 0 k := by
      rw [Finset.sum_range_succ', Nat.sub_zero, Finset.mul_sum, Finset.mul_sum,
        ← Finset.sum_add_distrib]
      congr 1
      apply Finset.sum_congr rfl
      intro j _
      rw [step, show k - (j + 1) = k - 1 - j by omega]
      ring
    rw [step (p + 1) k, ih p, ih (p + 1), row]
    simp only [Nat.add_sub_cancel, col, Finset.sum_range_succ (fun i => H i 0 * H (p - i) k),
      Nat.sub_self]
    ring

/-- Removing the two endpoint terms puts the Narayana recursion in translated semicircle form. -/
private lemma narayana_shift_rec (ρ : ℝ) (k : ℕ) :
    narayanaMoment ρ (k + 2) = (1 + ρ) * narayanaMoment ρ (k + 1) +
      ρ * ∑ j ∈ Finset.range k, narayanaMoment ρ (j + 1) * narayanaMoment ρ (k - 1 - j + 1) := by
  let M := narayanaMoment ρ
  have hzero : M 0 = 1 := by simp [M, narayanaMoment]
  have hn := narayana_convolution ρ (k + 1)
  change M (k + 2) = ∑ j : Fin (k + 2), M j.val *
    (if k + 1 = j.val then 1 else ρ * M (k + 1 - j.val)) at hn
  rw [Fin.sum_univ_eq_sum_range (fun i => M i * (if k + 1 = i then 1 else ρ * M (k + 1 - i))),
    Finset.sum_range_succ] at hn
  rw [if_pos (rfl : k + 1 = k + 1), mul_one] at hn
  have hmid : (∑ i ∈ Finset.range (k + 1),
      M i * (if k + 1 = i then 1 else ρ * M (k + 1 - i))) =
      ρ * M (k + 1) + ρ * ∑ j ∈ Finset.range k, M (j + 1) * M (k - 1 - j + 1) := by
    rw [Finset.sum_range_succ', if_neg (Nat.succ_ne_zero k), hzero, one_mul, Nat.sub_zero,
      add_comm (ρ * M (k + 1)), Finset.mul_sum]
    congr 1
    apply Finset.sum_congr rfl
    intro j hj
    have hjk := Finset.mem_range.mp hj
    rw [if_neg (by omega : k + 1 ≠ j + 1), show k + 1 - (j + 1) = k - 1 - j + 1 by omega]
    ring
  rw [hmid] at hn
  change M (k + 2) = (1 + ρ) * M (k + 1) + _
  linear_combination hn

/-- The atom and the continuous part together realize every Narayana moment [MP:18–21, MP:149–153]. -/
theorem marchenkoPastur_density_moments {ρ : ℝ} (h : 0 < ρ) :
    CompactLaw (marchenkoPastur ρ) ∧ ∀ k, moment (marchenkoPastur ρ) k = narayanaMoment ρ k := by
  have hp := marchenkoPastur_compact h
  letI : IsProbabilityMeasure (marchenkoPastur ρ) := hp.1
  let c := 1 + ρ
  let s := Real.sqrt ρ
  let H := fun p k : ℕ => ∫ x, x ^ p * (c + s * x) ^ k ∂semicircleLaw
  have base (p : ℕ) : H p 0 = semicircleMoment p := by
    simpa only [H, pow_zero, mul_one] using
      (show (∫ x : ℝ, x ^ p ∂semicircleLaw) = _ from semicircle_density_moments.2 p)
  have step (p k : ℕ) : H p (k + 1) = c * H p k + s * H (p + 1) k := by
    have hi (p : ℕ) : Integrable (fun x : ℝ => x ^ p * (c + s * x) ^ k) semicircleLaw :=
      compactLaw_integrable semicircle_density_moments.1 (by fun_prop)
    dsimp only [H]
    rw [← integral_const_mul, ← integral_const_mul, ← integral_add ((hi p).const_mul c)
      ((hi (p + 1)).const_mul s)]
    apply integral_congr_ae
    exact .of_forall fun x => by
      simp only [pow_succ]
      ring
  -- The α in [MP:153] is the square of the semicircle scale, hence ρ.
  have hsρ : s ^ 2 = ρ := Real.sq_sqrt h.le
  have shifted (k : ℕ) : H 0 k = narayanaMoment ρ (k + 1) := by
    induction k using Nat.strong_induction_on with
    | _ n ih =>
      cases n with
      | zero => norm_num [base, semicircleMoment, narayanaMoment, Fin.sum_univ_one]
      | succ k =>
        have hm := mixed_semicircle_convolution c s H base step k 0
        simp only [zero_add, Finset.sum_range_zero] at hm
        have hsum : (∑ j ∈ Finset.range k, H 0 j * H 0 (k - 1 - j)) =
            ∑ j ∈ Finset.range k, narayanaMoment ρ (j + 1) * narayanaMoment ρ (k - 1 - j + 1) := by
          apply Finset.sum_congr rfl
          intro j hj
          have hjk := Finset.mem_range.mp hj
          rw [ih j (by omega), ih (k - 1 - j) (by omega)]
        calc
          H 0 (k + 1) = c * H 0 k + s * (s * ∑ j ∈ Finset.range k,
              H 0 j * H 0 (k - 1 - j)) := by rw [step 0 k, hm]
          _ = _ := by
            rw [hsum, ih k (Nat.lt_succ_self k), ← mul_assoc s, ← sq, hsρ, narayana_shift_rec ρ k]
  refine ⟨hp, fun k => ?_⟩
  cases k with
  | zero =>
    change (∫ x : ℝ, x ^ 0 ∂marchenkoPastur ρ) = _
    simp [narayanaMoment]
  | succ k =>
    rw [marchenkoPastur_tilt h k]
    simpa only [H, pow_zero, one_mul] using shifted k

/-- Almost-sure weak convergence of the Gaussian Gram ESD [MP:11–21, eqn:MPdefn]. -/
theorem marchenkoPastur_esd (X : RectDraw P m) {ρ : ℝ} (h : Aspect m ρ) :
    WeakAS P (fun n ω => esd (wishart_hermitian (X.raw n ω))) (marchenkoPastur ρ) := by
  obtain ⟨hp, hm⟩ := marchenkoPastur_density_moments h.2.1
  apply weakAS_of_trace_moments h.1 (fun n ω => wishart (X.raw n ω))
    (fun n ω => wishart_hermitian (X.raw n ω)) hp
  intro k
  rw [hm k]
  exact marchenkoPastur_trace_moments X h k

/-- At m = 2n with [MP:14]'s entries the printed [MP:27] divisor n gives first moment 2, not M₁ = 1. -/
theorem wishart_column_normalization (X : RectDraw P (fun n => 2 * (n + 1))) :
    let T := fun n ω => (wishart (X.raw n ω)).trace / (n + 1 : ℕ)
    ASLimit P T 2 ∧ ¬ ASLimit P T (moment (marchenkoPastur 2) 1) := by
  intro T
  have hratio (n : ℕ) : ((2 * (n + 1) : ℕ) : ℝ) / (n + 1 : ℕ) = 2 := by
    have hn : ((n + 1 : ℕ) : ℝ) ≠ 0 := by positivity
    rw [Nat.cast_mul, Nat.cast_ofNat]
    field_simp [hn] <;> ring
  have haspect : Aspect (fun n => 2 * (n + 1)) 2 :=
    ⟨fun n => by show 0 < 2 * (n + 1); omega, by norm_num,
      tendsto_const_nhds.congr' (Eventually.of_forall fun n => (hratio n).symm)⟩
  have hmoment : narayanaMoment 2 1 = 1 := by
    norm_num [narayanaMoment, Fin.sum_univ_one]
  have hrow := marchenkoPastur_trace_moments X haspect 1
  rw [hmoment] at hrow
  have hcolumn : ASLimit P T 2 := by
    filter_upwards [hrow] with ω hω
    have hc : Tendsto (fun _ : ℕ => (2 : ℝ)) atTop (𝓝 2) := tendsto_const_nhds
    have hscaled : Tendsto
        (fun n => 2 * normalizedTrace (wishart (X.raw n ω) ^ 1)) atTop (𝓝 2) := by
      simpa only [mul_one] using hc.mul hω
    refine hscaled.congr' (Eventually.of_forall fun n => ?_)
    change 2 * normalizedTrace (wishart (X.raw n ω) ^ 1) =
      (wishart (X.raw n ω)).trace / (n + 1 : ℕ)
    rw [pow_one, normalizedTrace, Nat.cast_mul, Nat.cast_ofNat]
    have hn : ((n + 1 : ℕ) : ℝ) ≠ 0 := by positivity
    field_simp [hn] <;> ring
  refine ⟨hcolumn, fun hwrong => ?_⟩
  rw [(marchenkoPastur_density_moments (by norm_num : (0 : ℝ) < 2)).2 1, hmoment] at hwrong
  have hfalse : ∀ᵐ _ ∂P, False := by
    filter_upwards [hcolumn, hwrong] with ω h₂ h₁
    exact (by norm_num : (2 : ℝ) ≠ 1) (tendsto_nhds_unique h₂ h₁)
  simpa [ae_iff] using hfalse

end TensorEngine.TPCor.RMT
