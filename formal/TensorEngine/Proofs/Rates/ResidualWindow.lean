import TensorEngine.Proofs.Rates.Embed
import TensorEngine.Proofs.Rates.ResidualRate

/-! The executed residual MLP whose layer 0 is the real first layer `Ops.linear (s/√d0) W⁰ x`, W⁰ ~ `weightLaw n d0`
(`Limits.Space`, `Limits.law`: independent of the block matrices). By `embed_law` its stream x_l has the law of
`execX` at s0 = s √ms(x) (`map_execE`), so `residual_init_rate` transports to the executed model, and
`rms_wsum` (inputs sharing the matrices) and `rms_window_interval` turn it into the window probability for the
weighted RMS of a block's `Ops.linear` output. -/

open MeasureTheory

noncomputable section

namespace TensorEngine.Rates

open Limits Programs.ResNet

variable (act : ℝ → ℝ) (σw c : ℝ) {n : ℕ}

/-- One residual step on the pair (stream, block matrix): `Ops.residualAdd` x (`Ops.linear` (σw/√n) W (act x)) c. -/
def streamStep (p : (Fin n → ℝ) × (Fin n → Fin n → ℝ)) (i : Fin n) : ℝ :=
  Ops.residualAdd (p.1 i) (Ops.linear (σw / Real.sqrt n) p.2 (fun j => act (p.1 j)) i) c

/-- The block's `Ops.linear` output on the pair (stream, block matrix). -/
def branchOut (p : (Fin n → ℝ) × (Fin n → Fin n → ℝ)) : Fin n → ℝ :=
  Ops.linear (σw / Real.sqrt n) p.2 fun j => act (p.1 j)

theorem measurable_linearW {m d : ℕ} (k : ℝ) (v : Fin d → ℝ) :
    Measurable fun W : Fin m → Fin d → ℝ => Ops.linear k W v := by
  rw [measurable_pi_iff]
  intro i
  simp only [Ops.linear_apply]
  exact Measurable.mul_const (Finset.measurable_sum _ fun j _ =>
    ((measurable_pi_apply j).comp (measurable_pi_apply i)).mul measurable_const) _

theorem measurable_branchOut (hact : Measurable act) : Measurable (branchOut act σw (n := n)) := by
  rw [measurable_pi_iff]
  intro i
  simp only [branchOut, Ops.linear_apply]
  exact Measurable.mul_const (Finset.measurable_sum _ fun j _ =>
    ((measurable_pi_apply j).comp ((measurable_pi_apply i).comp measurable_snd)).mul
      (hact.comp ((measurable_pi_apply j).comp measurable_fst))) _

theorem measurable_streamStep (hact : Measurable act) : Measurable (streamStep act σw c (n := n)) := by
  rw [measurable_pi_iff]
  intro i
  have h := (measurable_pi_iff.1 (measurable_branchOut act σw hact)) i
  simp only [streamStep, Ops.residualAdd]
  exact ((measurable_pi_apply i).comp measurable_fst).add (measurable_const.mul h)

/-- The executed stream x_l with the real first layer (the embedding matrix is n × d0). -/
def execE (s : ℝ) {d0 : ℕ} (x : Fin d0 → ℝ) : (l : ℕ) → Space d0 n (l + 1) → Fin n → ℝ
  | 0 => fun ω i => Ops.linear (s / Real.sqrt d0) ω.2 x i
  | l + 1 => fun ω => streamStep act σw c (execE s x l ω.1, ω.2)

theorem measurable_execX (hact : Measurable act) (s0 : ℝ) :
    ∀ l, Measurable (execX act s0 σw c (n := n) l)
  | 0 => (measurable_linearW (s0 / Real.sqrt n) fun _ => (1 : ℝ)).comp measurable_snd
  | l + 1 => (measurable_streamStep act σw c hact).comp
      ((measurable_execX hact s0 l).comp measurable_fst |>.prodMk measurable_snd)

theorem measurable_execE (hact : Measurable act) (s : ℝ) {d0 : ℕ} (x : Fin d0 → ℝ) :
    ∀ l, Measurable (execE act σw c (n := n) s x l)
  | 0 => (measurable_linearW (s / Real.sqrt d0) x).comp measurable_snd
  | l + 1 => (measurable_streamStep act σw c hact).comp
      ((measurable_execE hact s x l).comp measurable_fst |>.prodMk measurable_snd)

/-- The pair (stream, fresh block matrix) has the same law in both models, given the law of the stream. -/
theorem map_stream_pair {d0 l : ℕ} {f : Space d0 n (l + 1) → Fin n → ℝ} {g : PSpace n (l + 1) → Fin n → ℝ}
    (hf : Measurable f) (hg : Measurable g) (h : (law d0 n (l + 1)).map f = (progLaw n (l + 1)).map g) :
    ((law d0 n (l + 1)).prod (weightLaw n n)).map (Prod.map f id)
      = ((progLaw n (l + 1)).prod (weightLaw n n)).map (Prod.map g id) := by
  rw [← Measure.map_prod_map _ _ hf measurable_id, ← Measure.map_prod_map _ _ hg measurable_id, h]

/-- **The executed stream has the law of `execX` at s0 = s √ms(x)** (the first layer by `embed_law`, each
    residual step by independence of the new matrix). -/
theorem map_execE (hact : Measurable act) (s : ℝ) {d0 : ℕ} (x : Fin d0 → ℝ) :
    ∀ l, (law d0 n (l + 1)).map (execE act σw c s x l)
      = (progLaw n (l + 1)).map (execX act (s * Real.sqrt (Ops.meanSquare d0 x)) σw c l)
  | 0 => by
      have e1 : execE act σw c s x 0 (n := n) = (fun W : Fin n → Fin d0 → ℝ =>
          Ops.linear (s / Real.sqrt d0) W x) ∘ Prod.snd := rfl
      have e2 : execX act (s * Real.sqrt (Ops.meanSquare d0 x)) σw c 0 (n := n) = (fun W : Fin n → Fin n → ℝ =>
          Ops.linear (s * Real.sqrt (Ops.meanSquare d0 x) / Real.sqrt n) W (fun _ => (1 : ℝ))) ∘ Prod.snd := rfl
      show ((law d0 n 0).prod (weightLaw n d0)).map _ = ((progLaw n 0).prod (weightLaw n n)).map _
      rw [e1, e2, ← Measure.map_map (measurable_linearW _ x) measurable_snd,
        ← Measure.map_map (measurable_linearW _ _) measurable_snd, Measure.map_snd_prod, Measure.map_snd_prod,
        measure_univ, measure_univ, one_smul, one_smul]
      exact embed_law n d0 s x
  | l + 1 => by
      have ih := map_execE hact s x l
      have hE := measurable_execE act σw c hact s x (n := n) l
      have hX := measurable_execX act σw c hact (s * Real.sqrt (Ops.meanSquare d0 x)) (n := n) l
      have hS := measurable_streamStep act σw c hact (n := n)
      have e1 : execE act σw c s x (l + 1) (n := n)
          = streamStep act σw c ∘ Prod.map (execE act σw c s x l) id := rfl
      have e2 : execX act (s * Real.sqrt (Ops.meanSquare d0 x)) σw c (l + 1) (n := n)
          = streamStep act σw c ∘ Prod.map (execX act (s * Real.sqrt (Ops.meanSquare d0 x)) σw c l) id := rfl
      show ((law d0 n (l + 1)).prod (weightLaw n n)).map _ = ((progLaw n (l + 1)).prod (weightLaw n n)).map _
      rw [e1, e2, ← Measure.map_map hS (hE.prodMap measurable_id), ← Measure.map_map hS (hX.prodMap measurable_id),
        map_stream_pair hE hX ih]

/-- **The executed residual MLP with the real first layer: RMS window of a block's `Ops.linear` output.** Inputs
    x_a (weights w_a ≥ 0) through one n × d0 first-layer matrix and the blocks'. For block l + 1 (l < L), with the true
    limit r = √(Σ w_a σw² F(q_l(a))) ∈ [r_lo, r_hi] and the reported r_t ∈ [r_lo, r_hi] with
    F min(r_lo/r_t, r_t/r_hi) > 1: P(√(Σ w_a ms_a) ∉ [r_t/F, F r_t]) ≤
    (Σ w_a uoRead_a²) / (n (r_lo (1 − 1/(F min(…))))²), q_0(a) = s² ms(x_a). -/
theorem residual_init_window (La s σw c : ℝ) (L : ℕ) (hlip : ∀ x y, |act x - act y| ≤ La * |x - y|)
    (d0 : ℕ) {ι : Type*} (P : Finset ι) (x : ι → Fin d0 → ℝ) (w : ι → ℝ) (hw : ∀ a ∈ P, 0 ≤ w a)
    (n l : ℕ) (hn : 0 < n) (hl : l < L) (rlo rhi rt F : ℝ) (hlo : 0 < rlo) (h1 : rlo ≤ rt) (h2 : rt ≤ rhi)
    (hx1 : rlo ≤ Real.sqrt (∑ a ∈ P, w a *
      (σw ^ 2 * Fsq act (resQ act (s * Real.sqrt (Ops.meanSquare d0 (x a))) σw c l))))
    (hx2 : Real.sqrt (∑ a ∈ P, w a *
      (σw ^ 2 * Fsq act (resQ act (s * Real.sqrt (Ops.meanSquare d0 (x a))) σw c l))) ≤ rhi)
    (hF : 1 < F * min (rlo / rt) (rt / rhi)) :
    law d0 n (l + 2) {ω | Real.sqrt (∑ a ∈ P, w a * Ops.meanSquare n (Ops.linear (σw / Real.sqrt n) ω.2
            (fun j => act (execE act σw c s (x a) l ω.1 j)))) < rt / F
        ∨ F * rt < Real.sqrt (∑ a ∈ P, w a * Ops.meanSquare n (Ops.linear (σw / Real.sqrt n) ω.2
            (fun j => act (execE act σw c s (x a) l ω.1 j))))}
      ≤ ENNReal.ofReal ((∑ a ∈ P, w a * uoRead (initσ (s * Real.sqrt (Ops.meanSquare d0 (x a))) σw 0 L)
            (initφ act c L) (fun k => if 1 ≤ k ∧ k ≤ L then La else 0) (fun _ j => cf c j) (l + 2)
            (fun j => if (j : ℕ) = l + 1 then 1 else 0) ^ 2)
          / (n * (rlo * (1 - 1 / (F * min (rlo / rt) (rt / rhi)))) ^ 2)) := by
  have hact : Measurable act := (lip_continuous hlip).measurable
  have hXf : Measurable fun v : (Fin n → ℝ) × (Fin n → Fin n → ℝ) =>
      Real.sqrt (Ops.meanSquare n (branchOut act σw v)) :=
    (measurable_meanSquare.comp (measurable_branchOut act σw hact)).sqrt
  set r : ι → ℝ := fun a => Real.sqrt (σw ^ 2 * Fsq act (resQ act (s * Real.sqrt (Ops.meanSquare d0 (x a))) σw c l))
  set X : ι → Space d0 n (l + 2) → ℝ := fun a ω =>
    Real.sqrt (Ops.meanSquare n (branchOut act σw (Prod.map (execE act σw c s (x a) l) id ω))) with hXdef
  have hXm : ∀ a, Measurable (X a) := fun a =>
    hXf.comp ((measurable_execE act σw c hact s (x a) (n := n) l).prodMap measurable_id)
  have hmean : ∀ a ∈ P, ∫⁻ ω, ENNReal.ofReal ((X a ω - r a) ^ 2) ∂(law d0 n (l + 2))
      ≤ ENNReal.ofReal (uoRead (initσ (s * Real.sqrt (Ops.meanSquare d0 (x a))) σw 0 L) (initφ act c L)
            (fun k => if 1 ≤ k ∧ k ≤ L then La else 0) (fun _ j => cf c j) (l + 2)
            (fun j => if (j : ℕ) = l + 1 then 1 else 0) ^ 2 / n) := fun a _ => by
    have hE := measurable_execE act σw c hact s (x a) (n := n) l
    have hX := measurable_execX act σw c hact (s * Real.sqrt (Ops.meanSquare d0 (x a))) (n := n) l
    have hρ := map_stream_pair hE hX (map_execE act σw c hact s (x a) l)
    have hg : Measurable fun v : (Fin n → ℝ) × (Fin n → Fin n → ℝ) =>
        ENNReal.ofReal ((Real.sqrt (Ops.meanSquare n (branchOut act σw v)) - r a) ^ 2) :=
      ENNReal.measurable_ofReal.comp ((hXf.sub_const _).pow_const 2)
    have hres := (residual_init_rate act La (s * Real.sqrt (Ops.meanSquare d0 (x a))) σw c L hlip n l hn).1 hl
    calc ∫⁻ ω, ENNReal.ofReal ((X a ω - r a) ^ 2) ∂(law d0 n (l + 2))
        = ∫⁻ v, _ ∂(((law d0 n (l + 1)).prod (weightLaw n n)).map (Prod.map (execE act σw c s (x a) l) id)) :=
          (lintegral_map hg (hE.prodMap measurable_id)).symm
      _ = ∫⁻ v, _ ∂(((progLaw n (l + 1)).prod (weightLaw n n)).map
            (Prod.map (execX act (s * Real.sqrt (Ops.meanSquare d0 (x a))) σw c l) id)) := by rw [hρ]
      _ ≤ _ := (lintegral_map hg (hX.prodMap measurable_id)).trans_le hres
  have hmsq : ∀ a ω, X a ω ^ 2 = Ops.meanSquare n (branchOut act σw (Prod.map (execE act σw c s (x a) l) id ω)) :=
    fun a ω => Real.sq_sqrt (Ops.meanSquare_nonneg _ _)
  have hrsq : ∀ a, r a ^ 2 = σw ^ 2 * Fsq act (resQ act (s * Real.sqrt (Ops.meanSquare d0 (x a))) σw c l) :=
    fun a => Real.sq_sqrt (mul_nonneg (sq_nonneg _) (Fsq_nonneg _ _))
  have hM : ∀ a ∈ P, 0 ≤ uoRead (initσ (s * Real.sqrt (Ops.meanSquare d0 (x a))) σw 0 L) (initφ act c L)
            (fun k => if 1 ≤ k ∧ k ≤ L then La else 0) (fun _ j => cf c j) (l + 2)
            (fun j => if (j : ℕ) = l + 1 then 1 else 0) ^ 2 := fun _ _ => sq_nonneg _
  have hsum := RatesGen.rms_wsum (law d0 n (l + 2)) P X (fun a _ => (hXm a).aemeasurable) r _ w n hw hM hmean
  simp only [hrsq, hmsq] at hsum
  have hXc : Measurable fun ω : Space d0 n (l + 2) => Real.sqrt (∑ a ∈ P, w a *
      Ops.meanSquare n (branchOut act σw (Prod.map (execE act σw c s (x a) l) id ω))) := by
    refine (Finset.measurable_sum _ fun a _ => ?_).sqrt
    exact (measurable_meanSquare.comp ((measurable_branchOut act σw hact).comp
      ((measurable_execE act σw c hact s (x a) (n := n) l).prodMap measurable_id))).const_mul _
  exact RatesGen.rms_window_interval (law d0 n (l + 2)) _ hXc.aemeasurable rlo rhi rt _ F _ n hlo h1 h2 hx1 hx2 hF hsum

end TensorEngine.Rates
