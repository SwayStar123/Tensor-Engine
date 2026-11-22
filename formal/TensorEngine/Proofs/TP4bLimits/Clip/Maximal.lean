import TensorEngine.Proofs.Limits.Gaussian
import TensorEngine.Proofs.Limits.MLP
import TensorEngine.Proofs.Programs.Plumbing
import TensorEngine.Proofs.Programs.Rate.Ideal
import TensorEngine.Proofs.ProgramsAS.Coupling
import TensorEngine.Proofs.TP4bLimits.Clip.Rules
import Mathlib.Probability.ProductMeasure
import Mathlib.Analysis.Matrix.Normed

open MeasureTheory ProbabilityTheory Filter Topology
open scoped BigOperators

noncomputable section
namespace TensorEngine.TP4bLimits.Clip

universe u

open Programs.OuterAS
variable {H d B : ℕ}

/-- Independent width draws put any finite collection of readout limits on one path. -/
private theorem exists_readout_path {m : ℕ} (A : Fin m → Readout H d) :
    ∃ z : (n : ℕ) → Draw H d n, ∀ j,
      Tendsto (fun n => (A j).eval (z n)) atTop (𝓝 (A j).ket) := by
  let μ := Measure.infinitePi (fun n => primitiveLaw H (d+1) n)
  haveI : IsProbabilityMeasure μ := by
    unfold μ
    infer_instance
  have h (j : Fin m) : ∀ᵐ z ∂μ,
      Tendsto (fun n => (A j).eval (z n)) atTop (𝓝 (A j).ket) :=
    (A j).ae (fun n z => z n)
      (measurePreserving_eval_infinitePi (fun n => primitiveLaw H (d+1) n))
  exact (ae_all_iff.2 h).exists

abbrev Gains (H : ℕ) := ℕ → Layer H → ℝ

inductive Statistic (H B : ℕ) where
  | logit (a : Fin B)
  | updateEnergy (l : Layer H)
  | inputEnergy
  | outputEnergy

/-- Execute the μ recursion with prescribed layer multipliers, on the very same primitive draw. -/
def frozenStatistic (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B) (ρ : ℝ)
    (γ : Gains H) (t : ℕ) (s : Statistic H B) {n : ℕ} (z : Draw H d n) : ℝ :=
  let p := AbcdParam.mup (H+1)
  let past := history p φ ξ R (1-ρ) (fun _ u _ _ l => (γ u l)⁻¹) z t
  let W := past (Fin.last t)
  match s with
  | .logit a => logits φ ξ W a
  | .updateEnergy l =>
    layerSum (fun e => rawUpdate p φ ξ R t past e ^ 2) l / (n : ℝ) ^ (2 * NT.countExponent l)
  | .inputEnergy => (∑ i, ∑ j, (W (.input i j)) ^ 2) / n
  | .outputEnergy => (∑ j, ((n : ℝ) * W (.output j)) ^ 2) / n

abbrev KetTable (H d B : ℕ) := Gains H → ℕ → Statistic H B → Readout H d

def Represents (A : KetTable H d B) (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (R : Routine H B) (ρ : ℝ) : Prop :=
  ∀ γ t s n, 0 < n → ∀ z : Draw H d n, (A γ t s).eval z = frozenStatistic φ ξ R ρ γ t s z

/-- Unroll the input, transpose, readout and outer updates before taking their kets [eqn:muP_op_update_wd]. -/
theorem frozen_readouts (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B)
    (hs : Smooth φ R) (ρ : ℝ) : ∃ A : KetTable H d B, Represents A φ ξ R ρ := by
  sorry

/-- The ket is intrinsic to the finite observable, independently of its register layout [thm:MasterTheorem]. -/
theorem ket_table_unique (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B)
    (ρ : ℝ) (A A' : KetTable H d B) (hA : Represents A φ ξ R ρ) (hA' : Represents A' φ ξ R ρ)
    (γ : Gains H) (t : ℕ) (q : Statistic H B) : (A γ t q).ket = (A' γ t q).ket := by
  let F : Fin 2 → Readout H d := Fin.cons (A γ t q) (fun _ => A' γ t q)
  obtain ⟨z, hz⟩ := exists_readout_path F
  have h₀ : Tendsto (fun n => (A γ t q).eval (z n)) atTop (𝓝 (A γ t q).ket) := by
    simpa only [F, Fin.cons_zero] using hz 0
  have h₁ : Tendsto (fun n => (A' γ t q).eval (z n)) atTop (𝓝 (A' γ t q).ket) := by
    simpa only [F, Fin.cons_succ] using hz (Fin.succ (0 : Fin 1))
  refine tendsto_nhds_unique_of_eventuallyEq h₀ h₁ ?_
  filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
  exact (hA γ t q n hn (z n)).trans (hA' γ t q n hn (z n)).symm

def muDivisor (mode : Rule H) (ρ : ℝ) (A : KetTable H d B) (γ : Gains H) (s : ℕ)
    (l : Layer H) : ℝ :=
  let w := if l.val = 0 then Real.sqrt (A γ s .inputEnergy).ket
    else if l = Fin.last (H+1) then Real.sqrt (A γ s .outputEnergy).ket else |ρ| ^ s
  mode.divisor l (Real.sqrt (A γ s (.updateEnergy l)).ket) w

/-- At time s the tilde divides the bar by a scalar computed from the already trained kets. -/
def muGains (mode : Rule H) (ρ : ℝ) (A : KetTable H d B) : ℕ → Gains H
  | 0 => fun _ _ => 0
  | s+1 =>
    let γ := muGains mode ρ A s
    fun t l => if t = s then (muDivisor mode ρ A γ s l)⁻¹ else γ t l

/-- Pair a physical weight with a test in μ units (one normalized sum for a matrix operator). -/
def weightPair {n : ℕ} (l : Layer H) (W test : Weights H d n) : ℝ :=
  let p := AbcdParam.mup (H+1)
  (n : ℝ) ^ (p.a l + p.c l - 2 * NT.countExponent l) * layerSum (fun e => W e * test e) l

def PairReadings (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B)
    (ρ : ℝ) (γ : Gains H) (t : ℕ) (l : Layer H)
    (test : (n : ℕ) → Draw H d n → Weights H d n) (before after bar : Readout H d) : Prop :=
  ∀ n, 0 < n → ∀ z : Draw H d n,
    let p := AbcdParam.mup (H+1)
    let ν : Divisor H d := fun _ s _ _ j => (γ s j)⁻¹
    let past := history p φ ξ R (1-ρ) ν z t
    before.eval z = weightPair l (past (Fin.last t)) (test n z) ∧
    after.eval z = weightPair l (trained p φ ξ R (1-ρ) ν (t+1) z) (test n z) ∧
    bar.eval z = layerSum (fun e => rawUpdate p φ ξ R t past e * test n z e) l /
      (n : ℝ) ^ (2 * NT.countExponent l)

/-- A square operator is tested against a product of two executed row-program observables. -/
def productProbe (row col : Readout H d) (v : Fin d → ℝ) (n : ℕ) (z : Draw H d n) :
    Weights H d n :=
  let u := fun i => row.test (row.program.rows row.K 0 z i)
  let x := fun j => col.test (col.program.rows col.K 0 z j)
  fun e => match e with
    | .input i j => u i * v j
    | .middle _ i j => u i * x j
    | .output j => x j

/-- A layer sum reads only edges in the selected physical tensor. -/
private theorem layerSum_eq_on {n : ℕ} (l : Layer H) {f g : Weights H d n}
    (h : ∀ e, e.layer = l → f e = g e) : layerSum f l = layerSum g l := by
  by_cases h₀ : l.val = 0
  · simp only [layerSum, dif_pos h₀]
    refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
    exact h (.input i j) (Fin.ext h₀.symm)
  · by_cases hm : l.val ≤ H
    · simp only [layerSum, dif_neg h₀, dif_pos hm]
      refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
      have hk : l.val - 1 < H := by omega
      apply h (.middle ⟨l.val - 1, hk⟩ i j)
      apply Fin.ext
      change l.val - 1 + 1 = l.val
      omega
    · simp only [layerSum, dif_neg h₀, dif_neg hm]
      refine Finset.sum_congr rfl fun j _ => h (.output j) ?_
      apply Fin.ext
      have hl := l.isLt
      change H + 1 = l.val
      omega

/-- A weighted difference distributes over the edge sum. -/
private theorem layerSum_scaled_sub {n : ℕ} (l : Layer H) (f g : Weights H d n)
    (a b : ℝ) : layerSum (fun e => a * f e - b * g e) l =
      a * layerSum f l - b * layerSum g l := by
  by_cases h₀ : l.val = 0
  · simp only [layerSum, dif_pos h₀, Finset.sum_sub_distrib, Finset.mul_sum]
  · by_cases hm : l.val ≤ H
    · simp only [layerSum, dif_neg h₀, dif_pos hm, Finset.sum_sub_distrib, Finset.mul_sum]
    · simp only [layerSum, dif_neg h₀, dif_neg hm, Finset.sum_sub_distrib, Finset.mul_sum]

/-- Pairing the finite snoc update cancels the physical learning-rate scale. -/
private theorem finite_pair_equation (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B)
    (ρ : ℝ) (γ : Gains H) (t : ℕ) (l : Layer H)
    (test : (n : ℕ) → Draw H d n → Weights H d n) (before after bar : Readout H d)
    (h : PairReadings φ ξ R ρ γ t l test before after bar)
    (n : ℕ) (hn : 0 < n) (z : Draw H d n) :
    after.eval z = ρ * before.eval z - R.η * γ t l * bar.eval z := by
  let p := AbcdParam.mup (H+1)
  let ν : Divisor H d := fun _ s _ _ j => (γ s j)⁻¹
  let past := history p φ ξ R (1-ρ) ν z t
  let f : Weights H d n := fun e => past (Fin.last t) e * test n z e
  let g : Weights H d n := fun e => rawUpdate p φ ξ R t past e * test n z e
  let C : ℝ := (n : ℝ) ^ (p.a l + p.c l - 2 * NT.countExponent l)
  let D : ℝ := (n : ℝ) ^ (-(p.a l + p.c l))
  have hρ : 1 - (1 - ρ) = ρ := by ring
  have hnR : 0 < (n : ℝ) := Nat.cast_pos.mpr hn
  have hCD : C * D = ((n : ℝ) ^ (2 * NT.countExponent l))⁻¹ := by
    dsimp only [C, D]
    rw [← Real.rpow_add hnR, ← Real.rpow_neg hnR.le]
    congr 1
    ring
  have hstep : layerSum (fun e => trained p φ ξ R (1-ρ) ν (t+1) z e * test n z e) l =
      layerSum (fun e => ρ * f e - (R.η * D * γ t l) * g e) l := by
    apply layerSum_eq_on l
    intro e he
    have hw : trained p φ ξ R (1-ρ) ν (t+1) z e =
        ρ * past (Fin.last t) e - R.η * D * rawUpdate p φ ξ R t past e * γ t l := by
      simp only [trained, history, Fin.snoc_last, hρ, he, ν, div_inv_eq_mul, D, past]
    rw [hw]
    dsimp only [f, g]
    ring
  obtain ⟨hb, ha, hg⟩ := h n hn z
  calc
    after.eval z = C * (ρ * layerSum f l - (R.η * D * γ t l) * layerSum g l) := by
      rw [ha]
      change C * layerSum _ l = _
      rw [hstep, layerSum_scaled_sub]
    _ = ρ * (C * layerSum f l) - (R.η * γ t l) * ((C * D) * layerSum g l) := by ring
    _ = ρ * before.eval z - R.η * γ t l * bar.eval z := by
      rw [hCD, hb, hg]
      simp only [weightPair, div_eq_mul_inv, C, f, g, past, ν, p] <;> ring

/-- The weak bar equation holds for represented probes, which include every executed product probe. -/
theorem mu_weight_equation (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B)
    (ρ : ℝ) (γ : Gains H) (t : ℕ) (l : Layer H) :
    (∀ test before after bar, PairReadings φ ξ R ρ γ t l test before after bar →
      after.ket = ρ * before.ket - R.η * γ t l * bar.ket) ∧
    (Smooth φ R → ∀ (row col : Readout H d) (v : Fin d → ℝ),
      ∃ before after bar, PairReadings φ ξ R ρ γ t l (productProbe row col v) before after bar) := by
  constructor
  · intro test before after bar h
    let F : Fin 3 → Readout H d := Fin.cons before (Fin.cons after (fun _ => bar))
    obtain ⟨z, hz⟩ := exists_readout_path F
    have hb : Tendsto (fun n => before.eval (z n)) atTop (𝓝 before.ket) := by
      simpa only [F, Fin.cons_zero] using hz 0
    have ha : Tendsto (fun n => after.eval (z n)) atTop (𝓝 after.ket) := by
      simpa only [F, Fin.cons_succ, Fin.cons_zero] using hz (Fin.succ (0 : Fin 2))
    have hg : Tendsto (fun n => bar.eval (z n)) atTop (𝓝 bar.ket) := by
      simpa only [F, Fin.cons_succ] using hz (Fin.succ (Fin.succ (0 : Fin 1)))
    have he : Tendsto (fun n => ρ * before.eval (z n) - R.η * γ t l * bar.eval (z n))
        atTop (𝓝 (ρ * before.ket - R.η * γ t l * bar.ket)) :=
      (tendsto_const_nhds.mul hb).sub (tendsto_const_nhds.mul hg)
    refine tendsto_nhds_unique_of_eventuallyEq ha he ?_
    filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
    exact finite_pair_equation φ ξ R ρ γ t l test before after bar h n hn (z n)
  · sorry

def finiteMu (mode : Rule H) (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B)
    (ρ : ℝ) (t : ℕ) {n : ℕ} (z : Draw H d n) : Rows B :=
  let p := AbcdParam.mup (H+1)
  logits φ ξ (trained (mode.param p) φ ξ R (1-ρ) (mode.finite p) t z)

/-- Frozen μ observables tolerate convergent adapted gain prefixes [thm:MasterTheorem, eqn:muP_in_update_gclip]. -/
theorem adapted_readout (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B)
    (hs : Smooth φ R) (ρ : ℝ) (A : KetTable H d B) (hA : Represents A φ ξ R ρ)
    (t : ℕ) (q : Statistic H B) {S : Type*} [MeasurableSpace S] {μ : Measure S}
    (Z : (n : ℕ) → S → Draw H d n) (hZ : ∀ n, MeasurePreserving (Z n) μ (primitiveLaw H (d+1) n))
    (γ : ℕ → S → Gains H) (γ₀ : Gains H)
    (hγ : ∀ᵐ ω ∂μ, ∀ s < t, Tendsto (fun n => γ n ω s) atTop (𝓝 (γ₀ s))) :
    ∀ᵐ ω ∂μ, Tendsto (fun n => frozenStatistic φ ξ R ρ (γ n ω) t q (Z n ω)) atTop
      (𝓝 (A γ₀ t q).ket) := by
  sorry

/-- The square matrix contributes n² independent squares, giving summable Chebyshev tails. -/
private lemma hidden_noise_energy (k : Fin H) {S : Type*} [MeasurableSpace S] {μ : Measure S}
    (Z : (n : ℕ) → S → Draw H d n)
    (hZ : ∀ n, MeasurePreserving (Z n) μ (primitiveLaw H (d+1) n)) :
    ∀ᵐ ω ∂μ, Tendsto (fun n =>
      (∑ i, ∑ j, (Z n ω).2 (k, i, j) ^ 2) / (n : ℝ) ^ 2) atTop (𝓝 1) := by
  classical
  let ν := gaussianReal 0 1
  let P (n : ℕ) := Measure.pi fun _ : Fin (n*n) => ν
  let e (n : ℕ) : Fin n × Fin n ≃ Fin (n*n) := finProdFinEquiv
  let ι (n : ℕ) (q : Fin (n*n)) : Programs.Idx H n := (k, (e n).symm q)
  let Y (n : ℕ) (ω : S) (q : Fin (n*n)) := (Z n ω).2 (ι n q)
  have hY (n : ℕ) : MeasurePreserving (Y n) μ (P n) := by
    let f (x : Programs.Idx H n → ℝ) (q : Fin (n*n)) := x (ι n q)
    have hi : Function.Injective (ι n) := fun _ _ h =>
      (e n).symm.injective (congrArg Prod.snd h)
    have hm (q : Fin (n*n)) : Measurable (fun x : Programs.Idx H n → ℝ => f x q) :=
      measurable_pi_apply _
    have hI : iIndepFun (fun (j : Programs.Idx H n) (x : Programs.Idx H n → ℝ) => x j)
        (Programs.matsLaw H n) := iIndepFun_pi (X := fun _ => id) (fun _ => aemeasurable_id)
    have hf : MeasurePreserving f (Programs.matsLaw H n) (P n) := by
      refine ⟨Measurable.of_eval hm, ?_⟩
      rw [(iIndepFun_iff_map_fun_eq_pi_map (fun q => (hm q).aemeasurable)).1 (hI.precomp hi)]
      unfold P
      congr 1
      funext q
      exact (measurePreserving_eval (fun _ : Programs.Idx H n => ν) (ι n q)).map_eq
    exact hf.comp (measurePreserving_snd.comp (hZ n))
  have hL : MemLp (fun x : ℝ => x ^ 2) 2 ν := by
    apply (memLp_two_iff_integrable_sq (by fun_prop)).2
    exact (Limits.integrable_abs_pow_gaussian 4 1).congr (ae_of_all _ fun x => by
      dsimp only
      rw [show 4 = 2 * 2 from rfl, pow_mul, sq_abs])
  have hmean : ∫ x : ℝ, x ^ 2 ∂ν = 1 := Limits.gaussAvg_sq 1
  let E (ε : ℝ) (n : ℕ) : Set (Fin (n*n) → ℝ) :=
    {y | ε ≤ |(∑ q, y q ^ 2) / ((n*n : ℕ) : ℝ) - 1|}
  have hbad (ε : ℝ) (hε : 0 < ε) : Rate.InvSqRate (fun n => P n (E ε n)) := by
    let C := Var[fun x : ℝ => x ^ 2; ν] / ε ^ 2
    refine ⟨ENNReal.ofReal C, ENNReal.ofReal_ne_top, fun n hn => ?_⟩
    have hn' : 0 < n := hn
    have h := Programs.lln_pi_gen ν hL (m := n*n) (Nat.mul_pos hn' hn') hε
    rw [hmean] at h
    refine h.trans_eq ?_
    calc
      _ = ENNReal.ofReal (C / (n : ℝ) ^ 2) := by
        congr 1
        simp only [C, Nat.cast_mul, div_div, pow_two (n : ℝ)]
        rw [mul_comm (ε ^ 2)]
      _ = _ := Rate.ofReal_div_sq C hn'.ne'
  have hav := ProgramsAS.ae_tendsto_of_summable (μ := P)
    (X := fun n y => (∑ q, y q ^ 2) / ((n*n : ℕ) : ℝ)) (c := 1)
    (fun ε hε => Rate.invSq_summable (fun _ => prob_le_one) (hbad ε hε)) μ Y
    (fun n => (hY n).measurable) (fun n => (hY n).map_eq)
  refine hav.mono fun ω hω => hω.congr fun n => ?_
  have hsum : (∑ q, Y n ω q ^ 2) = ∑ i, ∑ j, (Z n ω).2 (k, i, j) ^ 2 := by
    rw [← Equiv.sum_comp (e n), Fintype.sum_prod_type]
    simp [Y, ι]
  rw [hsum, Nat.cast_mul, ← pow_two (n : ℝ)]

/-- Squaring the width scale converts a mean energy into a normalized norm. -/
private lemma sqrt_width_energy {n : ℕ} (x : ℝ) (hx : 0 ≤ x) (b : ℝ) :
    Real.sqrt (x / (n : ℝ) ^ (2 * b)) = Real.sqrt x / (n : ℝ) ^ b := by
  rw [Real.sqrt_div hx, mul_comm 2 b, Real.rpow_mul (Nat.cast_nonneg n), Real.rpow_two,
    Real.sqrt_sq (Real.rpow_nonneg (Nat.cast_nonneg n) b)]

open scoped Matrix.Norms.Frobenius in
/-- Square current weights retain the decayed Gaussian Frobenius scale [TP4b:2555–2569]. -/
theorem hidden_weight_norm (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B)
    (hs : Smooth φ R) (ρ : ℝ) (t : ℕ) (k : Fin H)
    {S : Type*} [MeasurableSpace S] {μ : Measure S} (Z : (n : ℕ) → S → Draw H d n)
    (hZ : ∀ n, MeasurePreserving (Z n) μ (primitiveLaw H (d+1) n))
    (γ : ℕ → S → Gains H) (γ₀ : Gains H)
    (hγ : ∀ᵐ ω ∂μ, ∀ s < t, Tendsto (fun n => γ n ω s) atTop (𝓝 (γ₀ s))) :
    ∀ᵐ ω ∂μ, Tendsto (fun n =>
      let W := trained (AbcdParam.mup (H+1)) φ ξ R (1-ρ)
        (fun _ u _ _ l => (γ n ω u l)⁻¹) t (Z n ω)
      Real.sqrt ((∑ i, ∑ j, W (.middle k i j) ^ 2) / n)) atTop (𝓝 (|ρ| ^ t)) := by
  obtain ⟨A, hA⟩ := frozen_readouts φ ξ R hs ρ
  let p := AbcdParam.mup (H+1)
  let l : Layer H := k.succ.castSucc
  have hkLt := k.isLt
  have h0 : l.val ≠ 0 := by
    change k.val + 1 ≠ 0
    omega
  have hl : l ≠ Fin.last (H+1) := by
    intro he
    have hv : k.val + 1 = H + 1 := congrArg Fin.val he
    omega
  have hm : l.val ≤ H := by
    change k.val + 1 ≤ H
    omega
  have hk : (⟨l.val - 1, by omega⟩ : Fin H) = k := by
    apply Fin.ext
    change k.val + 1 - 1 = k.val
    omega
  have hc : NT.countExponent l = 1 := if_neg (fun h => h.elim h0 hl)
  have hab : p.a l + p.b l = 1/2 := by norm_num [p, AbcdParam.mup, AbcdParam.uniform, h0, hl]
  have hac : p.a l + p.c l = 1 := by norm_num [p, AbcdParam.mup, AbcdParam.uniform, h0, hl]
  let past (n : ℕ) (ω : S) (s : ℕ) :=
    history p φ ξ R (1-ρ) (fun _ u _ _ j => (γ n ω u j)⁻¹) (Z n ω) s
  let W (n : ℕ) (ω : S) (s : ℕ) : Matrix (Fin n) (Fin n) ℝ := fun i j =>
    past n ω s (Fin.last s) (.middle k i j)
  let U (n : ℕ) (ω : S) (s : ℕ) : Matrix (Fin n) (Fin n) ℝ := fun i j =>
    rawUpdate p φ ξ R s (past n ω s) (.middle k i j)
  let F (n : ℕ) (V : Matrix (Fin n) (Fin n) ℝ) := ‖V‖ / Real.sqrt n
  have hnorm (n : ℕ) (V : Matrix (Fin n) (Fin n) ℝ) :
      ‖V‖ = Real.sqrt (∑ i, ∑ j, V i j ^ 2) := by
    rw [Matrix.frobenius_norm_def, Real.sqrt_eq_rpow]
    simp only [Real.norm_eq_abs, Real.rpow_two, sq_abs]
  have hF (n : ℕ) (V : Matrix (Fin n) (Fin n) ℝ) :
      F n V = Real.sqrt ((∑ i, ∑ j, V i j ^ 2) / n) := by
    have hsq : 0 ≤ ∑ i, ∑ j, V i j ^ 2 :=
      Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _
    calc
      F n V = Real.sqrt (∑ i, ∑ j, V i j ^ 2) / Real.sqrt n :=
        congrArg (fun x => x / Real.sqrt n) (hnorm n V)
      _ = _ := (Real.sqrt_div hsq _).symm
  have hstep (n : ℕ) (ω : S) (s : ℕ) :
      W n ω (s+1) = ρ • W n ω s - (R.η * γ n ω s l / (n : ℝ)) • U n ω s := by
    ext i j
    simp only [W, U, past, history, Fin.snoc_last, Matrix.sub_apply, Matrix.smul_apply, smul_eq_mul,
      Edge.layer, show k.succ.castSucc = l from rfl, hac, Real.rpow_neg_one, div_eq_mul_inv, inv_inv]
    ring
  have hlim (s : ℕ) (hst : s ≤ t) :
      ∀ᵐ ω ∂μ, Tendsto (fun n => F n (W n ω s)) atTop (𝓝 (|ρ| ^ s)) := by
    induction s with
    | zero =>
      filter_upwards [hidden_noise_energy k Z hZ] with ω hω
      simp only [pow_zero]
      have h := Real.continuous_sqrt.continuousAt.tendsto.comp hω
      rw [Real.sqrt_one] at h
      apply h.congr
      intro n
      rw [hF]
      change Real.sqrt ((∑ i, ∑ j, (Z n ω).2 (k, i, j) ^ 2) / (n : ℝ) ^ 2) =
        Real.sqrt ((∑ i, ∑ j, (W n ω 0) i j ^ 2) / n)
      have hn : (((n : ℝ) ^ (-(1/2 : ℝ))) ^ (2 : ℕ)) = (n : ℝ)⁻¹ := by
        rw [← Real.rpow_two, ← Real.rpow_mul (Nat.cast_nonneg n)]
        norm_num [Real.rpow_neg_one]
      apply congrArg Real.sqrt
      simp only [W, past, history, initial, Edge.layer, show k.succ.castSucc = l from rfl, hab,
        Edge.noise, mul_pow, hn, ← Finset.mul_sum, div_eq_mul_inv, pow_two (n : ℝ), mul_inv_rev]
      ring
    | succ s ih =>
      have hs' : s < t := hst
      have hp : ∀ᵐ ω ∂μ, ∀ u < s, Tendsto (fun n => γ n ω u) atTop (𝓝 (γ₀ u)) :=
        hγ.mono fun _ hw u hu => hw u (hu.trans hs')
      filter_upwards [ih hs'.le, adapted_readout φ ξ R hs ρ A hA s (.updateEnergy l) Z hZ γ γ₀ hp,
        hγ] with ω hw hu hg
      have hu' : Tendsto (fun n => ‖U n ω s‖ / (n : ℝ)) atTop
          (𝓝 (Real.sqrt (A γ₀ s (.updateEnergy l)).ket)) := by
        apply (Real.continuous_sqrt.continuousAt.tendsto.comp hu).congr
        intro n
        simp only [Function.comp_apply, frozenStatistic, hc, mul_one, layerSum, dif_neg h0,
          dif_pos hm, hk, hnorm]
        simpa only [mul_one, Real.rpow_one] using
          sqrt_width_energy (n := n) (∑ i, ∑ j, (U n ω s i j) ^ 2)
            (Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _) 1
      have hg' := (tendsto_pi_nhds.mp (hg s hs')) l
      have hη : Tendsto (fun n => |R.η * γ n ω s l|) atTop (𝓝 (|R.η * γ₀ s l|)) :=
        (hg'.const_mul R.η).abs
      have hwidth : Tendsto (fun n : ℕ => (Real.sqrt (n : ℝ))⁻¹) atTop (𝓝 0) :=
        tendsto_inv_atTop_zero.comp (Real.tendsto_sqrt_atTop.comp tendsto_natCast_atTop_atTop)
      have hb := (hη.mul hu').mul hwidth
      rw [mul_zero] at hb
      have hdiff : Tendsto (fun n => F n (W n ω (s+1)) - |ρ| * F n (W n ω s)) atTop (𝓝 0) := by
        apply tendsto_iff_dist_tendsto_zero.2
        refine squeeze_zero (fun _ => dist_nonneg) ?_ hb
        intro n
        rw [Real.dist_eq, sub_zero]
        let X := W n ω (s+1)
        let Y : Matrix (Fin n) (Fin n) ℝ := ρ • W n ω s
        have hXY : X - Y = -((R.η * γ n ω s l / (n : ℝ)) • U n ω s) := by
          change W n ω (s+1) - Y = _
          rw [hstep]
          change Y - _ - Y = _
          abel
        calc
          _ = |‖X‖ - ‖Y‖| / Real.sqrt n := by
            simp only [F, X, Y, norm_smul, Real.norm_eq_abs]
            rw [← mul_div_assoc, ← sub_div, abs_div, abs_of_nonneg (Real.sqrt_nonneg _)]
          _ ≤ ‖X - Y‖ / Real.sqrt n :=
            div_le_div_of_nonneg_right (abs_norm_sub_norm_le X Y) (Real.sqrt_nonneg _)
          _ = _ := by
            rw [hXY, norm_neg, norm_smul, Real.norm_eq_abs, abs_div, abs_of_nonneg (Nat.cast_nonneg n)]
            simp only [div_eq_mul_inv]
            ring
      have h := hdiff.add (hw.const_mul (|ρ|))
      rw [zero_add, mul_comm (|ρ|), ← pow_succ] at h
      exact h.congr fun n => sub_add_cancel _ _
  exact (hlim t le_rfl).mono fun ω hw => hw.congr fun n => hF n (W n ω t)

/-- Read the divisor in width-independent units from the executed history. -/
private def observedDivisor (mode : Rule H) (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (R : Routine H B) (ρ : ℝ) {n : ℕ} (z : Draw H d n) (s : ℕ) (l : Layer H) : ℝ :=
  let p := AbcdParam.mup (H+1)
  let past := history (mode.param p) φ ξ R (1-ρ) (mode.finite p) z s
  let w : Weights H d n := fun e => (n : ℝ) ^ (p.a e.layer) * past (Fin.last s) e
  let u := rawUpdate p φ ξ R s past
  let scale := (n : ℝ) ^ mode.exponent p l
  mode.divisor l (Real.sqrt (layerSum (fun e => u e ^ 2) l) / scale)
    (Real.sqrt (layerSum (fun e => w e ^ 2) l) / scale)

/-- Freezing the observed divisors reproduces every weight in the executed history. -/
private lemma observed_history (mode : Rule H) (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (R : Routine H B) (ρ : ℝ) {n : ℕ} (hn : 0 < n) (z : Draw H d n) (s : ℕ) :
    let p := AbcdParam.mup (H+1)
    history (mode.param p) φ ξ R (1-ρ) (mode.finite p) z s =
      history p φ ξ R (1-ρ) (fun _ t _ _ l => observedDivisor mode φ ξ R ρ z t l) z s := by
  dsimp only
  let p := AbcdParam.mup (H+1)
  change history (mode.param p) φ ξ R (1-ρ) (mode.finite p) z s =
    history p φ ξ R (1-ρ) (fun _ t _ _ l => observedDivisor mode φ ξ R ρ z t l) z s
  induction s with
  | zero => rfl
  | succ s ih =>
    let past := history p φ ξ R (1-ρ)
      (fun _ t _ _ l => observedDivisor mode φ ξ R ρ z t l) z s
    rw [history, history, ih]
    apply congrArg (Fin.snoc (α := fun _ => Weights H d n) past)
    funext e
    let l := e.layer
    let W := past (Fin.last s)
    let u := rawUpdate p φ ξ R s past
    let w : Weights H d n := fun e' => (n : ℝ) ^ (p.a e'.layer) * W e'
    let ν := observedDivisor mode φ ξ R ρ z s l
    change (1 - (1-ρ)) * W e -
        R.η * (n : ℝ) ^ (-((mode.param p).a l + (mode.param p).c l)) * u e /
          mode.finite p n s w u l =
      (1 - (1-ρ)) * W e - R.η * (n : ℝ) ^ (-(p.a l + p.c l)) * u e / ν
    have hν : mode.finite p n s w u l = (n : ℝ) ^ mode.exponent p l * ν := by
      simp only [ν, observedDivisor, ih, Rule.finite]
    rw [hν]
    simpa only [div_eq_mul_inv, mul_assoc, mul_left_comm, mul_comm] using
      congrArg (fun x => (1 - (1-ρ)) * W e - R.η * u e * x)
        (effective_step mode p l n hn ν)

/-- The capped divisor is continuous in the norm it reads. -/
private lemma continuous_cap (θ : Option (Layer H → ℝ)) (l : Layer H) :
    Continuous (cap θ l) := by
  cases θ with
  | none => exact continuous_id
  | some v => exact continuous_id.min continuous_const

/-- Normalize the executed Frobenius readings before taking their ket limits. -/
private lemma observed_divisor_limit (mode : Rule H) (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (R : Routine H B) (hs : Smooth φ R) (ρ : ℝ) (A : KetTable H d B) (hA : Represents A φ ξ R ρ)
    (s : ℕ) (l : Layer H) {S : Type*} [MeasurableSpace S] {μ : Measure S}
    (Z : (n : ℕ) → S → Draw H d n) (hZ : ∀ n, MeasurePreserving (Z n) μ (primitiveLaw H (d+1) n))
    (γ₀ : Gains H)
    (hγ : ∀ᵐ ω ∂μ, ∀ u < s, Tendsto (fun n t => (observedDivisor mode φ ξ R ρ (Z n ω) u t)⁻¹)
      atTop (𝓝 (γ₀ u))) :
    ∀ᵐ ω ∂μ, Tendsto (fun n => observedDivisor mode φ ξ R ρ (Z n ω) s l) atTop
      (𝓝 (muDivisor mode ρ A γ₀ s l)) := by
  cases mode with
  | unscaled =>
    exact ae_of_all μ fun _ => tendsto_const_nhds
  | update θ =>
    let γ : ℕ → S → Gains H := fun n ω u j => (observedDivisor (.update θ) φ ξ R ρ (Z n ω) u j)⁻¹
    filter_upwards [adapted_readout φ ξ R hs ρ A hA s (.updateEnergy l) Z hZ γ γ₀ hγ] with ω hω
    have h := (continuous_cap θ l).continuousAt.tendsto.comp
      (Real.continuous_sqrt.continuousAt.tendsto.comp hω)
    apply h.congr'
    filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
    have hh := observed_history (.update θ) φ ξ R ρ hn (Z n ω) s
    simp only [observedDivisor, hh, frozenStatistic, γ, inv_inv, Rule.divisor, Rule.exponent,
      Function.comp_apply]
    apply congrArg (cap θ l)
    apply sqrt_width_energy
    unfold layerSum
    split
    · exact Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _
    · split
      · exact Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _
      · exact Finset.sum_nonneg fun _ _ => sq_nonneg _
  | current θ =>
    let p := AbcdParam.mup (H+1)
    let γ : ℕ → S → Gains H := fun n ω u j => (observedDivisor (.current θ) φ ξ R ρ (Z n ω) u j)⁻¹
    have hobs (n : ℕ) (hn : 0 < n) (ω : S) :
        observedDivisor (.current θ) φ ξ R ρ (Z n ω) s l =
          cap θ l (Real.sqrt (layerSum (fun e =>
            ((n : ℝ) ^ (p.a e.layer) *
              trained p φ ξ R (1-ρ) (fun _ u _ _ j => (γ n ω u j)⁻¹) s (Z n ω) e) ^ 2) l) /
            (n : ℝ) ^ (NT.countExponent l - p.b l)) := by
      have hh := observed_history (.current θ) φ ξ R ρ hn (Z n ω) s
      simp only [observedDivisor, hh, Rule.divisor, Rule.exponent, p, trained, γ, inv_inv]
    by_cases h0 : l.val = 0
    · have hl : l ≠ Fin.last (H+1) := by
        intro he
        rw [he] at h0
        change H + 1 = 0 at h0
        omega
      have ha : p.a l = 0 := by norm_num [p, AbcdParam.mup, AbcdParam.uniform, h0, hl]
      have hb : p.b l = 0 := by norm_num [p, AbcdParam.mup, AbcdParam.uniform, h0, hl]
      have hc : NT.countExponent l = 1/2 := if_pos (Or.inl h0)
      have hi (n : ℕ) (i : Fin n) (j : Fin d) : (Edge.input i j : Edge H d n).layer = l := by
        apply Fin.ext
        simpa only [Edge.layer, Fin.val_zero] using h0.symm
      filter_upwards [adapted_readout φ ξ R hs ρ A hA s .inputEnergy Z hZ γ γ₀ hγ] with ω hω
      have h := (continuous_cap θ l).continuousAt.tendsto.comp
        (Real.continuous_sqrt.continuousAt.tendsto.comp hω)
      rw [muDivisor, if_pos h0, Rule.divisor]
      apply h.congr'
      filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
      rw [hobs n hn ω]
      simp only [Function.comp_apply, frozenStatistic, trained, layerSum, dif_pos h0, hi, ha, hb,
        Real.rpow_zero, one_mul, hc, sub_zero]
      apply congrArg (cap θ l)
      have h := sqrt_width_energy (n := n) _
        (Finset.sum_nonneg fun (_ : Fin n) _ => Finset.sum_nonneg fun (_ : Fin d) _ => sq_nonneg _)
        (1/2)
      simpa only [show (2 : ℝ) * (1/2) = 1 by norm_num, Real.rpow_one] using h
    · by_cases hl : l = Fin.last (H+1)
      · have hm : ¬ l.val ≤ H := by
          rw [hl]
          change ¬ H + 1 ≤ H
          omega
        have ha : p.a (Fin.last (H+1)) = 1 := by norm_num [p, AbcdParam.mup, AbcdParam.uniform]
        have hb : p.b l = 0 := by norm_num [p, AbcdParam.mup, AbcdParam.uniform, hl]
        have hc : NT.countExponent l = 1/2 := if_pos (Or.inr hl)
        filter_upwards [adapted_readout φ ξ R hs ρ A hA s .outputEnergy Z hZ γ γ₀ hγ] with ω hω
        have h := (continuous_cap θ l).continuousAt.tendsto.comp
          (Real.continuous_sqrt.continuousAt.tendsto.comp hω)
        rw [muDivisor, if_neg h0, if_pos hl, Rule.divisor]
        apply h.congr'
        filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
        rw [hobs n hn ω]
        simp only [Function.comp_apply, frozenStatistic, trained, layerSum, dif_neg h0, dif_neg hm,
          Edge.layer, ha, hb, Real.rpow_one, hc, sub_zero]
        apply congrArg (cap θ l)
        have h := sqrt_width_energy (n := n) _
          (Finset.sum_nonneg fun (_ : Fin n) _ => sq_nonneg _) (1/2)
        simpa only [show (2 : ℝ) * (1/2) = 1 by norm_num, Real.rpow_one] using h
      · have hne : l.val ≠ H + 1 := fun he => hl (Fin.ext he)
        have hlt := l.isLt
        have hm : l.val ≤ H := by omega
        let k : Fin H := ⟨l.val - 1, by omega⟩
        have hk : (⟨l.val - 1, by omega⟩ : Fin H) = k := rfl
        have hi (n : ℕ) (i j : Fin n) : (Edge.middle k i j : Edge H d n).layer = l := by
          apply Fin.ext
          change l.val - 1 + 1 = l.val
          omega
        have ha : p.a l = 0 := by norm_num [p, AbcdParam.mup, AbcdParam.uniform, h0, hl]
        have hb : p.b l = 1/2 := by norm_num [p, AbcdParam.mup, AbcdParam.uniform, h0, hl]
        have hc : NT.countExponent l = 1 := if_neg (fun h => h.elim h0 hl)
        filter_upwards [hidden_weight_norm φ ξ R hs ρ s k Z hZ γ γ₀ hγ] with ω hω
        have h := (continuous_cap θ l).continuousAt.tendsto.comp hω
        rw [muDivisor, if_neg h0, if_neg hl, Rule.divisor]
        apply h.congr'
        filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
        rw [hobs n hn ω]
        simp only [Function.comp_apply, layerSum, dif_neg h0, dif_pos hm, hk, hi, ha, hb,
          Real.rpow_zero, one_mul, hc, show (1 : ℝ) - 1/2 = 1/2 by norm_num]
        apply congrArg (cap θ l)
        have h := sqrt_width_energy (n := n) _
          (Finset.sum_nonneg fun (_ : Fin n) _ => Finset.sum_nonneg fun (_ : Fin n) _ => sq_nonneg _)
          (1/2)
        simpa only [show (2 : ℝ) * (1/2) = 1 by norm_num, Real.rpow_one] using h

/-- Closing the finite scalar feedback gives the three tilted μ updates [eqn:muP_in_update_gclip, eqn:muP_op_update_gclip, eqn:muP_out_update_gclip]. -/
theorem mu_feedback (mode : Rule H) (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (R : Routine H B) (hs : Smooth φ R) (ρ : ℝ) (A : KetTable H d B) (hA : Represents A φ ξ R ρ)
    (T : ℕ) (hpos : ∀ s < T, ∀ l, 0 < muDivisor mode ρ A (muGains mode ρ A s) s l)
    {S : Type*} [MeasurableSpace S] {μ : Measure S}
    (Z : (n : ℕ) → S → Draw H d n) (hZ : ∀ n, MeasurePreserving (Z n) μ (primitiveLaw H (d+1) n)) :
    ∀ᵐ ω ∂μ, ∀ t ≤ T, Tendsto (fun n => finiteMu mode φ ξ R ρ t (Z n ω)) atTop
      (𝓝 (fun a => (A (muGains mode ρ A t) t (.logit a)).ket)) := by
  let γ : ℕ → S → Gains H := fun n ω u l => (observedDivisor mode φ ξ R ρ (Z n ω) u l)⁻¹
  have hprefix (s : ℕ) (hsT : s ≤ T) :
      ∀ᵐ ω ∂μ, ∀ u < s, Tendsto (fun n => γ n ω u) atTop (𝓝 (muGains mode ρ A s u)) := by
    induction s with
    | zero => exact ae_of_all μ fun _ u hu => (Nat.not_lt_zero u hu).elim
    | succ s ih =>
      have hsT' : s < T := hsT
      have hp := ih (Nat.le_of_lt hsT')
      have hnext : ∀ᵐ ω ∂μ, ∀ l, Tendsto (fun n => γ n ω s l) atTop
          (𝓝 (muDivisor mode ρ A (muGains mode ρ A s) s l)⁻¹) := by
        rw [ae_all_iff]
        intro l
        exact (observed_divisor_limit mode φ ξ R hs ρ A hA s l Z hZ _ hp).mono fun _ hω =>
          (tendsto_inv₀ (ne_of_gt (hpos s hsT' l))).comp hω
      filter_upwards [hp, hnext] with ω hω hn
      intro u hu
      rcases Nat.lt_succ_iff_lt_or_eq.mp hu with hlt | rfl
      · simpa only [muGains, if_neg (Nat.ne_of_lt hlt)] using hω u hlt
      · apply tendsto_pi_nhds.mpr
        intro l
        simpa only [muGains, if_pos rfl] using hn l
  rw [ae_all_iff]
  intro t
  by_cases ht : t ≤ T
  · have hlogs : ∀ᵐ ω ∂μ, ∀ a, Tendsto (fun n => frozenStatistic φ ξ R ρ (γ n ω) t
        (.logit a) (Z n ω)) atTop (𝓝 (A (muGains mode ρ A t) t (.logit a)).ket) := by
      rw [ae_all_iff]
      intro a
      exact adapted_readout φ ξ R hs ρ A hA t (.logit a) Z hZ γ _ (hprefix t ht)
    filter_upwards [hlogs] with ω hω
    intro _
    apply tendsto_pi_nhds.mpr
    intro a
    apply (hω a).congr'
    filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
    have hh := observed_history mode φ ξ R ρ hn (Z n ω) t
    simp only [finiteMu, trained, frozenStatistic, hh, γ, inv_inv]
  · exact ae_of_all μ fun _ h => (ht h).elim

/-- μP with decay and either Frobenius rule on the executed MLP [defn:muPgradclip, defn:muPgradclip2]. -/
theorem clipped_mu_limit (mode : Rule H) (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (R : Routine H B) (hs : Smooth φ R) (ρ : ℝ) :
    ∃ A : KetTable H d B, Represents A φ ξ R ρ ∧ ∀ T : ℕ,
      (∀ s < T, ∀ l, 0 < muDivisor mode ρ A (muGains mode ρ A s) s l) →
      ∀ {S : Type u} [MeasurableSpace S] (μ : Measure S) (Z : (n : ℕ) → S → Draw H d n),
        (∀ n, MeasurePreserving (Z n) μ (primitiveLaw H (d+1) n)) →
        ∀ᵐ ω ∂μ, ∀ t ≤ T, Tendsto (fun n => finiteMu mode φ ξ R ρ t (Z n ω)) atTop
          (𝓝 (fun a => (A (muGains mode ρ A t) t (.logit a)).ket)) := by
  obtain ⟨A,hA⟩ := frozen_readouts φ ξ R hs ρ
  refine ⟨A, hA, ?_⟩
  intro T hp S inst μ Z hZ
  exact mu_feedback mode φ ξ R hs ρ A hA T hp Z hZ

end TensorEngine.TP4bLimits.Clip
