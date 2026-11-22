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
      simp only [VardimReal.next, ht₁, ite_true, hm₁, Programs.eg_of_lt,
        Ops.linearT_apply, VardimReal.factor, hi₁,
        Matrix.mulVec, dotProduct, Matrix.conjTranspose_apply, star_trivial, A,
        Matrix.smul_apply, smul_eq_mul, Matrix.of_apply]
      change (∑ l : Fin (N true), run (2 * k + 1) (Fin.last (2 * k)) l * G l j) *
          (1 / Real.sqrt (N false)) = _
      rw [one_div, Finset.sum_mul]
      exact Finset.sum_congr rfl fun l _ => by ring
    have hforward (j : Fin (N true)) : run (2 * k + 3) (Fin.last (2 * k + 2)) j =
        A.mulVec (fun l => run (2 * k + 2) (Fin.last (2 * k + 1)) l) j := by
      rw [hlast]
      simp only [VardimReal.next, ht₂, Bool.false_eq_true, ite_false, hm₂, Programs.eg_of_lt,
        Ops.linear_apply, VardimReal.factor, hi₂, Matrix.mulVec,
        dotProduct, A, Matrix.smul_apply, smul_eq_mul, Matrix.of_apply]
      change (∑ l : Fin (N false), G j l * run (2 * k + 2) (Fin.last (2 * k + 1)) l) *
          (1 / Real.sqrt (N false)) = _
      rw [one_div, Finset.sum_mul]
      exact Finset.sum_congr rfl fun l _ => by ring
    rw [show 2 * (k + 1) = 2 * k + 2 by omega, hforward, funext htranspose, Matrix.mulVec_mulVec]
    change (wishart G).mulVec (fun j => run (2 * k + 1) (Fin.last (2 * k)) j) i = _
    rw [funext ih, Matrix.mulVec_mulVec, pow_succ']

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P] {m : ℕ → ℕ}

structure RectDraw (P : Measure Ω) (m : ℕ → ℕ) where
  raw : (n : ℕ) → Ω → Fin (m n) → Fin (n + 1) → ℝ
  law : ∀ n, MeasurePreserving (raw n) P (Limits.weightLaw (m n) (n + 1))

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
    simpa only [Measure.infinitePi_eq_pi] using
      (Measure.infinitePi_map_piCurry
        (fun (w : Fin 2) (_ : B w) => ProbabilityTheory.gaussianReal 0 1))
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
  let B := MeasurableSpace.comap (Prod.fst : Ω × Ξ → Ω) ‹MeasurableSpace Ω›
  let g (ω : Ω) := ∫ z, F (ω, z) ∂Q
  have hB : B ≤ ‹MeasurableSpace (Ω × Ξ)› := measurable_iff_comap_le.mp measurable_fst
  have hg : StronglyMeasurable g := hF.stronglyMeasurable.integral_prod_right'
  have hgi : Integrable (g ∘ Prod.fst) (P.prod Q) :=
    hi.integral_prod_right.comp_measurePreserving measurePreserving_fst
  have hm : @Measurable (Ω × Ξ) Ω B ‹MeasurableSpace Ω› Prod.fst := Measurable.of_comap_le le_rfl
  change condExp B (P.prod Q) F =ᵐ[P.prod Q] g ∘ Prod.fst
  refine (ae_eq_condExp_of_forall_setIntegral_eq hB hi
    (fun s _ _ => hgi.integrableOn) ?_ (hg.measurable.comp hm).stronglyMeasurable.aestronglyMeasurable).symm
  intro s hs _
  obtain ⟨t, _, rfl⟩ := hs
  have ht : Prod.fst ⁻¹' t = Set.prod t (Set.univ : Set Ξ) := by
    ext w
    simp
  rw [ht, setIntegral_prod _ hgi.integrableOn, setIntegral_prod _ hi.integrableOn]
  simp only [Measure.restrict_univ, Function.comp_apply, integral_const, probReal_univ, one_smul]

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
  let B := MeasurableSpace.comap (Prod.fst : Ω × Ξ → Ω) ‹MeasurableSpace Ω›
  have hB : B ≤ ‹MeasurableSpace (Ω × Ξ)› := measurable_iff_comap_le.mp measurable_fst
  have hcond (n : ℕ) : condExp B (P.prod Q) (D.average f n ∘ W n) =ᵐ[P.prod Q]
      fun w => normalizedTrace (A n w.1) := by
    have hm : Measurable (D.average f n) := by
      unfold ProgramsModes.RowModel.average
      exact (Finset.measurable_sum _ fun i _ => hf.continuous.measurable.comp
        ((measurable_pi_apply i).comp (modes.measurable_row n))).div_const _
    have hi : Integrable (D.average f n) (D.law n) := by
      have hirow : D.IntegrableRows := ProgramsModes.historyRows_integrable hp true
      unfold ProgramsModes.RowModel.average
      exact (integrable_finsetSum _ fun i _ => hirow f 1 1 hf n i).div_const _
    exact (condExp_prod_fst Q (hm.comp (hW n).measurable) (hi.comp_measurePreserving (hW n))).trans
      (Eventually.of_forall fun w => hmean n w.1)
  have hall := ae_all_iff.mpr hcond
  have hAS : ∀ᵐ w ∂P.prod Q, Tendsto (fun n => normalizedTrace (A n w.1)) atTop
      (𝓝 (wishartLimit ρ k)) := by
    filter_upwards [modes.conditionalAS f 1 1 hf (P.prod Q) W hW (fun _ => B) (fun _ => hB),
      hall] with w hlim he
    exact hlim.congr he
  rw [ASLimit, ae_iff]
  rw [ae_iff] at hAS
  let bad : Set Ω := {ω | ¬ Tendsto (fun n => normalizedTrace (A n ω)) atTop (𝓝 (wishartLimit ρ k))}
  change (P.prod Q) {w : Ω × Ξ | w.1 ∈ bad} = 0 at hAS
  have hbad : {w : Ω × Ξ | w.1 ∈ bad} = Set.prod bad (Set.univ : Set Ξ) := by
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

theorem wishart_limit_coefficients {ρ : ℝ} (hρ : 0 < ρ) :
    ∃ a b, WishartRecurrence ρ a b ∧ ∀ k, wishartLimit ρ k = a k 0 := by
  sorry

/-- The Narayana coefficient formula satisfies the convolution in [MP:145], including M₁ = 1. -/
theorem narayana_convolution (ρ : ℝ) (k : ℕ) :
    narayanaMoment ρ (k + 1) = ∑ j : Fin (k + 1), narayanaMoment ρ j.val *
      (if k = j.val then 1 else ρ * narayanaMoment ρ (k - j.val)) := by
  sorry

/-- Both triangular arrays are determined on the indices in the hat expansions [MP:101–105,141]. -/
theorem wishart_coefficients_narayana {ρ : ℝ} {a b} (h : WishartRecurrence ρ a b)
    (i j : ℕ) (hj : j ≤ i) :
    a i j = narayanaMoment ρ (i - j) ∧
      (0 < j → b i j = if j = i then 1 else ρ * narayanaMoment ρ (i - j)) := by
  sorry

/-- The row-normalized Gaussian Gram traces converge almost surely [MP:25–39, eq:MPMomentConverge corrected]. -/
theorem marchenkoPastur_trace_moments (X : RectDraw P m) {ρ : ℝ} (h : Aspect m ρ) (k : ℕ) :
    ASLimit P (fun n ω => normalizedTrace (wishart (X.raw n ω) ^ k)) (narayanaMoment ρ k) := by
  obtain ⟨a, b, hab, he⟩ := wishart_limit_coefficients h.2.1
  simpa only [he k, (wishart_coefficients_narayana hab k 0 (Nat.zero_le k)).1, Nat.sub_zero] using
    wishart_trace_to_program X h k

/-- Normalization of the atom and density includes the integrable edge at ρ = 1 [MP:18–21]. -/
theorem marchenkoPastur_compact {ρ : ℝ} (h : 0 < ρ) : CompactLaw (marchenkoPastur ρ) := by
  sorry

/-- Multiplying the MP density by x gives a translated, scaled semicircle probability [MP:149]. -/
theorem marchenkoPastur_tilt {ρ : ℝ} (h : 0 < ρ) (k : ℕ) :
    moment (marchenkoPastur ρ) (k + 1) =
      ∫ x, (1 + ρ + Real.sqrt ρ * x) ^ k ∂semicircleLaw := by
  sorry

/-- The atom and the continuous part together realize every Narayana moment [MP:18–21, MP:149–153]. -/
theorem marchenkoPastur_density_moments {ρ : ℝ} (h : 0 < ρ) :
    CompactLaw (marchenkoPastur ρ) ∧ ∀ k, moment (marchenkoPastur ρ) k = narayanaMoment ρ k := by
  sorry

/-- Almost-sure weak convergence of the Gaussian Gram ESD [MP:11–21, eqn:MPdefn]. -/
theorem marchenkoPastur_esd (X : RectDraw P m) {ρ : ℝ} (h : Aspect m ρ) :
    WeakAS P (fun n ω => esd (wishart_hermitian (X.raw n ω))) (marchenkoPastur ρ) := by
  obtain ⟨hp, hm⟩ := marchenkoPastur_density_moments h.2.1
  apply weakAS_of_trace_moments h.1 (fun n ω => wishart (X.raw n ω))
    (fun n ω => wishart_hermitian (X.raw n ω)) hp
  intro k
  rw [hm k]
  exact marchenkoPastur_trace_moments X h k

/- [MP:27] “\frac{1}{n}\tr\left(AA^{\trsp}\right)^{k}\to\EV_{\lambda\sim\mump}\lambda^{k}”.
   Here m = 2n and the entries of A are iid N(0,1/n), exactly [MP:14]; M₁ = 1. -/
theorem wishart_column_normalization (X : RectDraw P (fun n => 2 * (n + 1))) :
    let T := fun n ω => (wishart (X.raw n ω)).trace / (n + 1 : ℕ)
    ASLimit P T 2 ∧ ¬ ASLimit P T (moment (marchenkoPastur 2) 1) := by
  intro T
  have hratio (n : ℕ) : ((2 * (n + 1) : ℕ) : ℝ) / (n + 1 : ℕ) = 2 := by
    have hn : ((n + 1 : ℕ) : ℝ) ≠ 0 := by positivity
    rw [Nat.cast_mul, Nat.cast_ofNat]
    field_simp [hn] <;> ring
  have haspect : Aspect (fun n => 2 * (n + 1)) 2 :=
    ⟨fun n => by omega, by norm_num,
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
