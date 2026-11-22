import TensorEngine.Proofs.TP4bLimits.Clip.Rules
import Mathlib.Probability.ProductMeasure

open MeasureTheory Filter Topology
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
  sorry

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

/-- Closing the finite scalar feedback gives the three tilted μ updates [eqn:muP_in_update_gclip, eqn:muP_op_update_gclip, eqn:muP_out_update_gclip]. -/
theorem mu_feedback (mode : Rule H) (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (R : Routine H B) (hs : Smooth φ R) (ρ : ℝ) (A : KetTable H d B) (hA : Represents A φ ξ R ρ)
    (T : ℕ) (hpos : ∀ s < T, ∀ l, 0 < muDivisor mode ρ A (muGains mode ρ A s) s l)
    {S : Type*} [MeasurableSpace S] {μ : Measure S}
    (Z : (n : ℕ) → S → Draw H d n) (hZ : ∀ n, MeasurePreserving (Z n) μ (primitiveLaw H (d+1) n)) :
    ∀ᵐ ω ∂μ, ∀ t ≤ T, Tendsto (fun n => finiteMu mode φ ξ R ρ t (Z n ω)) atTop
      (𝓝 (fun a => (A (muGains mode ρ A t) t (.logit a)).ket)) := by
  sorry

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
