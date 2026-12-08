/- The rank-one swap chain. For rows u_β of A ∈ ℝ^{n×k}, independent w_β ~ ν_β ∈ 𝒞(m), z ~ N(0, I_k) and
   g ~ N(0, I_n), `swapCouple` swaps the summands w_βu_β of Aᵀw one at a time for Gaussians and completes the result
   to ξ ~ N(0, I_n) exactly, with ‖Aᵀw − Aᵀξ‖_p ≤ C·max_β‖u_β‖·n^δ (`swapCouple_lp`). Cf. the Lindeberg swap with
   Gaussian smoothing of Fang–Koike–Su (arXiv:2609.11557, Thm 2.1, unrefereed preprint); here each swap is the exact
   1-D quantile map of `Swap.Quantile`. -/
import TensorEngine.Proofs.Programs.OuterNG.Swap.Complete
import TensorEngine.Proofs.Programs.OuterNG.Swap.OneDim
import TensorEngine.Proofs.Programs.OuterNG.Swap.Potential

open MeasureTheory ProbabilityTheory Matrix Finset
open TensorEngine.TP4bLimits
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.OuterNG.Swap

open Univ

variable {k : ℕ}

/-- G_n: from G₀, swap rows 0, …, n − 1 in turn (row β with the Gram matrix `gram lam u β`). -/
def swapChain (lam : ℝ) : {n : ℕ} → (Fin n → Measure ℝ) → (Fin n → Fin k → ℝ) → (Fin n → ℝ) → (Fin k → ℝ) →
    Fin k → ℝ
  | 0, _, _, _, G => G
  | n + 1, ν, u, w, G =>
    swapStep (gram lam u n) (u (Fin.last n)) (swapMap (ν (Fin.last n)) (swapScale (gram lam u n) (u (Fin.last n))))
      (swapChain lam (Fin.init ν) (Fin.init u) (Fin.init w) G, w (Fin.last n))

theorem gram_init {n : ℕ} (lam : ℝ) (u : Fin (n + 1) → Fin k → ℝ) {β : ℕ} (hβ : β ≤ n) :
    gram lam (Fin.init u) β = gram lam u β := by
  simp only [gram, sum_filter, Fin.sum_univ_castSucc (f := fun γ : Fin (n + 1) =>
    if γ.val < β then vecMulVec (u γ) (u γ) else 0), Fin.val_castSucc, Fin.val_last, Fin.init]
  simp [show ¬n < β by omega]

private theorem gram_full {n : ℕ} (lam : ℝ) (A : Matrix (Fin n) (Fin k) ℝ) :
    gram lam (fun β => A β) n = lam • 1 + Aᵀ * A := by
  ext i j
  simp [gram, vecMulVec_apply, Matrix.mul_apply, Matrix.sum_apply]

/-- `Fin.snoc` splits the product law off its last factor. -/
private theorem measurePreserving_snoc {n : ℕ} (ν : Fin (n + 1) → Measure ℝ) [∀ i, SigmaFinite (ν i)] :
    MeasurePreserving (fun q : (Fin n → ℝ) × ℝ => (Fin.snoc q.1 q.2 : Fin (n + 1) → ℝ))
      ((Measure.pi (Fin.init ν)).prod (ν (Fin.last n))) (Measure.pi ν) := by
  have : ∀ i, SigmaFinite (Fin.init ν i) := fun i => by unfold Fin.init; infer_instance
  have h0 := measurePreserving_piFinSuccAbove ν (Fin.last n)
  rw [show (fun j => ν ((Fin.last n).succAbove j)) = Fin.init ν by funext j; simp [Fin.init]] at h0
  have h := h0.symm.comp (Measure.measurePreserving_swap (μ := Measure.pi (Fin.init ν)) (ν := ν (Fin.last n)))
  convert h using 1
  funext x
  simp [MeasurableEquiv.piFinSuccAbove_symm_apply, Fin.insertNthEquiv, Fin.insertNth_last']

/-- (G, w′, a) ↦ (G, snoc w′ a): the last row's entry is independent of the rest. -/
private theorem measurePreserving_split {n : ℕ} (μ : Measure (Fin k → ℝ)) [SFinite μ] (ν : Fin (n + 1) → Measure ℝ)
    [∀ i, SigmaFinite (ν i)] :
    MeasurePreserving (fun q : ((Fin k → ℝ) × (Fin n → ℝ)) × ℝ => (q.1.1, (Fin.snoc q.1.2 q.2 : Fin (n + 1) → ℝ)))
      ((μ.prod (Measure.pi (Fin.init ν))).prod (ν (Fin.last n))) (μ.prod (Measure.pi ν)) :=
  have : ∀ i, SigmaFinite (Fin.init ν i) := fun i => by unfold Fin.init; infer_instance
  ((MeasurePreserving.id μ).prod (measurePreserving_snoc ν)).comp
    (measurePreserving_prodAssoc μ (Measure.pi (Fin.init ν)) (ν (Fin.last n)))

private theorem measurable_swapGap (ν : Measure ℝ) [IsProbabilityMeasure ν] (σ : ℝ) : Measurable (swapGap ν σ) := by
  unfold swapGap
  have hy : Measurable fun p : ℝ × ℝ => σ * p.1 + p.2 := by fun_prop
  exact hy.sub (measurable_swapMap.comp (measurable_const.prodMk hy))

private theorem measurable_swapStep_swapMap {α : Type*} [MeasurableSpace α] (ν : Measure ℝ) [IsProbabilityMeasure ν]
    {V : α → Matrix (Fin k) (Fin k) ℝ} {u G : α → Fin k → ℝ} {a : α → ℝ} (hV : Measurable V) (hu : Measurable u)
    (hG : Measurable G) (ha : Measurable a) :
    Measurable fun x => swapStep (V x) (u x) (swapMap ν (swapScale (V x) (u x))) (G x, a x) := by
  have hdot : Measurable fun p : (Fin k → ℝ) × (Fin k → ℝ) => p.1 ⬝ᵥ p.2 :=
    (continuous_fst.dotProduct continuous_snd).measurable
  have hmv : Measurable fun x => (V x)⁻¹ *ᵥ u x :=
    (continuous_fst.matrix_mulVec continuous_snd).measurable.comp ((measurable_matrix_inv.comp hV).prodMk hu)
  have hx : Measurable fun x => u x ⬝ᵥ (V x)⁻¹ *ᵥ u x := hdot.comp (hu.prodMk hmv)
  have hc : Measurable fun x => stepDir (V x) (u x) := hx.inv.smul hmv
  have hcG : Measurable fun x => stepDir (V x) (u x) ⬝ᵥ G x := hdot.comp (hc.prodMk hG)
  have hσ : Measurable fun x => swapScale (V x) (u x) := hx.sqrt.inv
  exact hG.add (((measurable_swapMap.comp (hσ.prodMk (hcG.add ha))).sub hcG).smul hu)

/-- The chain is jointly Borel in (lam, u, G₀, w). -/
theorem measurable_swapChain : ∀ {n : ℕ} (ν : Fin n → Measure ℝ) [∀ β, IsProbabilityMeasure (ν β)],
    Measurable fun x : (ℝ × (Fin n → Fin k → ℝ)) × ((Fin k → ℝ) × (Fin n → ℝ)) =>
      swapChain x.1.1 ν x.1.2 x.2.2 x.2.1
  | 0, _, _ => measurable_snd.fst
  | n + 1, ν, _ => by
    have : ∀ β, IsProbabilityMeasure (Fin.init ν β) := fun β => by unfold Fin.init; infer_instance
    have hinit {β : Type} [MeasurableSpace β] : Measurable fun v : Fin (n + 1) → β => Fin.init v :=
      measurable_pi_iff.2 fun i => measurable_pi_apply (Fin.castSucc i)
    have hθ : Continuous fun θ : ℝ × (Fin (n + 1) → Fin k → ℝ) => gram θ.1 θ.2 n := by
      unfold gram
      exact (continuous_fst.smul continuous_const).add (continuous_finsetSum _ fun γ _ =>
        ((continuous_apply γ).comp continuous_snd).matrix_vecMulVec ((continuous_apply γ).comp continuous_snd))
    exact measurable_swapStep_swapMap (ν (Fin.last n)) (hθ.measurable.comp measurable_fst)
      ((measurable_pi_apply _).comp measurable_fst.snd)
      ((measurable_swapChain (Fin.init ν)).comp ((measurable_fst.fst.prodMk (hinit.comp measurable_fst.snd)).prodMk
        (measurable_snd.fst.prodMk (hinit.comp measurable_snd.snd))))
      ((measurable_pi_apply _).comp measurable_snd.snd)

private theorem measurable_swapChain_at {n : ℕ} (lam : ℝ) (ν : Fin n → Measure ℝ) [∀ β, IsProbabilityMeasure (ν β)]
    (u : Fin n → Fin k → ℝ) : Measurable fun p : (Fin k → ℝ) × (Fin n → ℝ) => swapChain lam ν u p.2 p.1 :=
  (measurable_swapChain ν).comp (measurable_const.prodMk measurable_id :
    Measurable fun p : (Fin k → ℝ) × (Fin n → ℝ) => ((lam, u), p))

/-- **Chain law**: G₀ ~ N(0, lam·I) is carried to G_n ~ N(0, lam·I + Σ_β u_βu_βᵀ). -/
theorem swapChain_law {lam : ℝ} (hlam : 0 < lam) :
    ∀ {n : ℕ} (ν : Fin n → Measure ℝ) [∀ β, IsProbabilityMeasure (ν β)] (u : Fin n → Fin k → ℝ),
      ((NT.normal (lam • 1)).prod (Measure.pi ν)).map (fun p => swapChain lam ν u p.2 p.1) =
        NT.normal (gram lam u n)
  | 0, ν, _, u => by
    rw [show (fun p : (Fin k → ℝ) × (Fin 0 → ℝ) => swapChain lam ν u p.2 p.1) = Prod.fst from rfl,
      Measure.map_fst_prod]
    simp [gram]
  | n + 1, ν, _, u => by
    have : ∀ β, IsProbabilityMeasure (Fin.init ν β) := fun β => by unfold Fin.init; infer_instance
    have ih := swapChain_law hlam (Fin.init ν) (Fin.init u)
    have hV := gram_posDef hlam u n
    rw [gram_init lam u le_rfl] at ih
    have hsplit := measurePreserving_split (NT.normal (lam • (1 : Matrix (Fin k) (Fin k) ℝ))) ν
    rw [← hsplit.map_eq, Measure.map_map (measurable_swapChain_at lam ν u) hsplit.measurable]
    have hcomp : (fun p : (Fin k → ℝ) × (Fin (n + 1) → ℝ) => swapChain lam ν u p.2 p.1) ∘
        (fun q : ((Fin k → ℝ) × (Fin n → ℝ)) × ℝ => (q.1.1, (Fin.snoc q.1.2 q.2 : Fin (n + 1) → ℝ))) =
        (swapStep (gram lam u n) (u (Fin.last n))
          (swapMap (ν (Fin.last n)) (swapScale (gram lam u n) (u (Fin.last n))))) ∘
          Prod.map (fun p : (Fin k → ℝ) × (Fin n → ℝ) => swapChain lam (Fin.init ν) (Fin.init u) p.2 p.1) id := by
      ext q : 1
      simp [swapChain, Fin.init_snoc, Fin.snoc_last]
      rfl
    have hQ : Measurable (swapMap (ν (Fin.last n)) (swapScale (gram lam u n) (u (Fin.last n)))) :=
      (measurable_swapMap (ν := ν (Fin.last n))).comp (measurable_const.prodMk measurable_id)
    rw [hcomp, ← Measure.map_map (measurable_swapStep _ _ hQ) ((measurable_swapChain_at lam _ _).prodMap measurable_id),
      ← Measure.map_prod_map _ _ (measurable_swapChain_at lam _ _) measurable_id, ih, Measure.map_id]
    have hsucc : gram lam u (n + 1) = gram lam u n + vecMulVec (u (Fin.last n)) (u (Fin.last n)) := by
      simpa using gram_succ lam u (Fin.last n)
    rw [hsucc]
    by_cases hu : u (Fin.last n) = 0
    · rw [show swapStep (gram lam u n) (u (Fin.last n)) _ = Prod.fst by
        ext p : 1
        simp [swapStep, hu], Measure.map_fst_prod, hu]
      simp
    · exact swapStep_swapMap_law hV hu

/-- The step's displacement ((cᵀG + w) − Q(cᵀG + w))·u, under G ~ N(0, V) and w ~ ν, is that of the 1-D swap. -/
private theorem eLpNorm_stepGap_le {V : Matrix (Fin k) (Fin k) ℝ} (hV : V.PosDef) (u : Fin k → ℝ) (ν : Measure ℝ)
    [IsProbabilityMeasure ν] (q : ℝ≥0∞) :
    eLpNorm (fun p : (Fin k → ℝ) × ℝ => ((stepDir V u ⬝ᵥ p.1 + p.2) -
        swapMap ν (swapScale V u) (stepDir V u ⬝ᵥ p.1 + p.2)) • u) q ((NT.normal V).prod ν) ≤
      ‖u‖ₑ * eLpNorm (swapGap ν (swapScale V u)) q ((gaussianReal 0 1).prod ν) := by
  by_cases hu : u = 0
  · simp [hu]
  set σ := swapScale V u
  set h : ℝ × ℝ → Fin k → ℝ := fun t => ((t.1 + t.2) - swapMap ν σ (t.1 + t.2)) • u
  have hQ : Measurable fun y => swapMap ν σ y := measurable_swapMap.comp (measurable_const.prodMk measurable_id)
  have hh : Measurable h := ((measurable_fst.add measurable_snd).sub (hQ.comp (measurable_fst.add measurable_snd))).smul_const u
  have hd : Measurable (stepDir V u ⬝ᵥ · : (Fin k → ℝ) → ℝ) := (continuous_const.dotProduct continuous_id).measurable
  have hc : Measurable fun p : (Fin k → ℝ) × ℝ => (stepDir V u ⬝ᵥ p.1, p.2) := hd.prodMap measurable_id
  have hlaw : ((NT.normal V).prod ν).map (fun p => (stepDir V u ⬝ᵥ p.1, p.2)) =
      ((gaussianReal 0 1).prod ν).map (Prod.map (σ * ·) id) := by
    rw [show (fun p : (Fin k → ℝ) × ℝ => (stepDir V u ⬝ᵥ p.1, p.2)) = Prod.map (stepDir V u ⬝ᵥ ·) id from rfl,
      ← Measure.map_prod_map _ _ hd measurable_id,
      ← Measure.map_prod_map _ _ (measurable_const_mul σ) measurable_id, normal_map_stepDir hV hu]
  rw [show (fun p : (Fin k → ℝ) × ℝ => ((stepDir V u ⬝ᵥ p.1 + p.2) -
      swapMap ν σ (stepDir V u ⬝ᵥ p.1 + p.2)) • u) = h ∘ fun p => (stepDir V u ⬝ᵥ p.1, p.2) from rfl,
    ← eLpNorm_map_measure hh.aestronglyMeasurable hc.aemeasurable, hlaw,
    eLpNorm_map_measure hh.aestronglyMeasurable ((measurable_const_mul σ).prodMap measurable_id).aemeasurable]
  refine (eLpNorm_le_nnreal_smul_eLpNorm_of_ae_le_mul
    (hh.comp ((measurable_const_mul σ).prodMap measurable_id)).aestronglyMeasurable
    (ae_of_all _ fun t => ?_) q).trans_eq (by rw [ENNReal.smul_def, smul_eq_mul]; rfl)
  simp only [Function.comp, h, Prod.map, id, nnnorm_smul, swapGap]
  rw [mul_comm]

/-- **Pathwise telescoping, in Lᵖ**: Σ_β w_βu_β − (G_n − G₀) is a sum of 1-D swap displacements. -/
theorem eLpNorm_swapChain_le {lam : ℝ} (hlam : 0 < lam) {q : ℝ≥0∞} (hq : 1 ≤ q) :
    ∀ {n : ℕ} (ν : Fin n → Measure ℝ) [∀ β, IsProbabilityMeasure (ν β)] (u : Fin n → Fin k → ℝ),
      eLpNorm (fun p : (Fin k → ℝ) × (Fin n → ℝ) => ∑ β, p.2 β • u β - (swapChain lam ν u p.2 p.1 - p.1)) q
          ((NT.normal (lam • 1)).prod (Measure.pi ν)) ≤
        ∑ β, ‖u β‖ₑ * eLpNorm (swapGap (ν β) (swapScale (gram lam u β) (u β))) q ((gaussianReal 0 1).prod (ν β))
  | 0, ν, _, u => by simp [swapChain]
  | n + 1, ν, _, u => by
    have : ∀ β, IsProbabilityMeasure (Fin.init ν β) := fun β => by unfold Fin.init; infer_instance
    have ih := eLpNorm_swapChain_le hlam hq (Fin.init ν) (Fin.init u)
    have hlaw := swapChain_law hlam (Fin.init ν) (Fin.init u)
    rw [gram_init lam u le_rfl] at hlaw
    set V := gram lam u n
    set c := stepDir V (u (Fin.last n))
    set Q := swapMap (ν (Fin.last n)) (swapScale V (u (Fin.last n)))
    set chain := fun p : (Fin k → ℝ) × (Fin n → ℝ) => swapChain lam (Fin.init ν) (Fin.init u) p.2 p.1
    set F := fun p : (Fin k → ℝ) × (Fin n → ℝ) => ∑ β, p.2 β • Fin.init u β - (chain p - p.1)
    set h := fun p : (Fin k → ℝ) × ℝ => ((c ⬝ᵥ p.1 + p.2) - Q (c ⬝ᵥ p.1 + p.2)) • u (Fin.last n)
    have hQ : Measurable Q := measurable_swapMap.comp (measurable_const.prodMk measurable_id)
    have hchain : Measurable chain := measurable_swapChain_at lam _ _
    have hF : Measurable F := (Finset.measurable_sum _ fun β _ =>
      ((measurable_pi_apply β).comp measurable_snd).smul_const _).sub (hchain.sub measurable_fst)
    have hh : Measurable h := by
      have hy : Measurable fun p : (Fin k → ℝ) × ℝ => c ⬝ᵥ p.1 + p.2 :=
        ((continuous_const.dotProduct continuous_id).measurable.comp measurable_fst).add measurable_snd
      exact (hy.sub (hQ.comp hy)).smul_const _
    have hsplit := measurePreserving_split (NT.normal (lam • (1 : Matrix (Fin k) (Fin k) ℝ))) ν
    have heq : (fun p : (Fin k → ℝ) × (Fin (n + 1) → ℝ) =>
        ∑ β, p.2 β • u β - (swapChain lam ν u p.2 p.1 - p.1)) ∘
        (fun q : ((Fin k → ℝ) × (Fin n → ℝ)) × ℝ => (q.1.1, (Fin.snoc q.1.2 q.2 : Fin (n + 1) → ℝ))) =
        fun q => F q.1 + h (chain q.1, q.2) := by
      ext q : 1
      simp only [Function.comp, Fin.sum_univ_castSucc, Fin.snoc_castSucc, Fin.snoc_last, swapChain, swapStep,
        Fin.init_snoc, F, h, chain, Q, c, V, Fin.init]
      module
    have hm : Measurable fun p : (Fin k → ℝ) × (Fin (n + 1) → ℝ) =>
        ∑ β, p.2 β • u β - (swapChain lam ν u p.2 p.1 - p.1) :=
      (Finset.measurable_sum _ fun β _ => ((measurable_pi_apply β).comp measurable_snd).smul_const _).sub
        ((measurable_swapChain_at lam ν u).sub measurable_fst)
    rw [← eLpNorm_comp_measurePreserving hm.aestronglyMeasurable hsplit, heq, Fin.sum_univ_castSucc]
    refine (eLpNorm_add_le hq).trans (add_le_add ?_ ?_)
    · have hfst : MeasurePreserving (Prod.fst : ((Fin k → ℝ) × (Fin n → ℝ)) × ℝ → _)
          (((NT.normal (lam • 1)).prod (Measure.pi (Fin.init ν))).prod (ν (Fin.last n)))
          ((NT.normal (lam • 1)).prod (Measure.pi (Fin.init ν))) := ⟨measurable_fst, by simp⟩
      rw [show (fun q : ((Fin k → ℝ) × (Fin n → ℝ)) × ℝ => F q.1) = F ∘ Prod.fst from rfl,
        eLpNorm_comp_measurePreserving hF.aestronglyMeasurable hfst]
      refine ih.trans_eq (Finset.sum_congr rfl fun β _ => ?_)
      simp only [Fin.init, gram_init lam u (Nat.le_of_lt β.isLt)]
      rfl
    · have hmap : MeasurePreserving (Prod.map chain id)
          (((NT.normal (lam • 1)).prod (Measure.pi (Fin.init ν))).prod (ν (Fin.last n)))
          ((NT.normal V).prod (ν (Fin.last n))) := ⟨hchain.prodMap measurable_id, by
            rw [← Measure.map_prod_map _ _ hchain measurable_id, hlaw, Measure.map_id]⟩
      rw [show (fun q : ((Fin k → ℝ) × (Fin n → ℝ)) × ℝ => h (chain q.1, q.2)) = h ∘ Prod.map chain id from rfl,
        eLpNorm_comp_measurePreserving hh.aestronglyMeasurable hmap]
      exact eLpNorm_stepGap_le (gram_posDef hlam u n) _ _ q

/-- The regulariser lam = Σ_β|u_β|²/n² of the chain (1 for A = 0). -/
def swapReg {n : ℕ} (A : Matrix (Fin n) (Fin k) ℝ) : ℝ := if A = 0 then 1 else (∑ β, ∑ i, A β i ^ 2) / n ^ 2

private theorem swapReg_of_ne {n : ℕ} {A : Matrix (Fin n) (Fin k) ℝ} (hA : A ≠ 0) :
    swapReg A = (∑ β, A β ⬝ᵥ A β) / n ^ 2 := by
  simp [swapReg, hA, dotProduct, sq]

theorem swapReg_pos {n : ℕ} (A : Matrix (Fin n) (Fin k) ℝ) : 0 < swapReg A := by
  by_cases hA : A = 0
  · simp [swapReg, hA]
  obtain ⟨β, hβ⟩ : ∃ β, A β ≠ 0 := by
    by_contra! h
    exact hA (funext h)
  have hn : (0 : ℝ) < n := Nat.cast_pos.2 (Fin.pos β)
  have hpos : 0 < A β ⬝ᵥ A β := lt_of_le_of_ne (by simpa using dotProduct_star_self_nonneg (A β))
    (Ne.symm (by simpa using hβ))
  have := Finset.sum_pos' (fun γ _ => by simpa using dotProduct_star_self_nonneg (A γ)) ⟨β, mem_univ _, hpos⟩
  rw [swapReg_of_ne hA]
  positivity

/-- **The swap coupling**: ξ = `complete` of the chain's G_n, from (w, z, g) with G₀ = √lam·z. -/
def swapCouple {n : ℕ} (ν : Fin n → Measure ℝ) (A : Matrix (Fin n) (Fin k) ℝ)
    (x : (Fin n → ℝ) × (Fin k → ℝ) × (Fin n → ℝ)) : Fin n → ℝ :=
  complete (swapReg A) A (swapChain (swapReg A) ν (fun β => A β) x.1 (Real.sqrt (swapReg A) • x.2.1), x.2.2)

/-- The input law: w ~ ⊗ν_β, z ~ N(0, I_k) and g ~ N(0, I_n), independent. -/
def swapLaw {n : ℕ} (ν : Fin n → Measure ℝ) (k : ℕ) : Measure ((Fin n → ℝ) × (Fin k → ℝ) × (Fin n → ℝ)) :=
  (Measure.pi ν).prod ((stdPi k).prod (stdPi n))

private theorem normal_smul_one {c : ℝ} (hc : 0 ≤ c) :
    NT.normal (c • 1 : Matrix (Fin k) (Fin k) ℝ) = (stdPi k).map (Real.sqrt c • ·) := by
  have h := normal_map_mulVec (PosSemidef.one (n := Fin k) (R := ℝ)) (Real.sqrt c • (1 : Matrix (Fin k) (Fin k) ℝ))
  rw [normal_one, smul_mul, Matrix.one_mul, smul_mul, Matrix.one_mul, transpose_smul, transpose_one,
    smul_smul, Real.mul_self_sqrt hc] at h
  rw [← h, stdPi]
  congr 1
  ext z : 1
  rw [Matrix.smul_mulVec, one_mulVec]

/-- (w, z, g) ↦ ((√lam·z, w), g). -/
private theorem measurePreserving_reorder {n : ℕ} (ν : Fin n → Measure ℝ) [∀ β, IsProbabilityMeasure (ν β)]
    {lam : ℝ} (hlam : 0 ≤ lam) :
    MeasurePreserving (fun x : (Fin n → ℝ) × (Fin k → ℝ) × (Fin n → ℝ) => ((Real.sqrt lam • x.2.1, x.1), x.2.2))
      (swapLaw ν k) (((NT.normal (lam • 1)).prod (Measure.pi ν)).prod (stdPi n)) := by
  have hs : MeasurePreserving (Real.sqrt lam • · : (Fin k → ℝ) → Fin k → ℝ) (stdPi k) (NT.normal (lam • 1)) :=
    ⟨measurable_const_smul _, (normal_smul_one hlam).symm⟩
  have h := ((hs.prod (MeasurePreserving.id (Measure.pi ν))).prod (MeasurePreserving.id (stdPi n))).comp
    ((Measure.measurePreserving_swap.prod (MeasurePreserving.id (stdPi n))).comp
      (measurePreserving_prodAssoc (Measure.pi ν) (stdPi k) (stdPi n)).symm)
  convert h using 1
  · funext x
    rfl
  · rfl

private theorem measurable_chainOut {n : ℕ} (ν : Fin n → Measure ℝ) [∀ β, IsProbabilityMeasure (ν β)] (lam : ℝ) (A : Matrix (Fin n) (Fin k) ℝ) :
    Measurable fun q : ((Fin k → ℝ) × (Fin n → ℝ)) × (Fin n → ℝ) => (swapChain lam ν (fun β => A β) q.1.2 q.1.1, q.2) :=
  ((measurable_swapChain_at lam ν (fun β => A β)).comp measurable_fst).prodMk measurable_snd

private theorem measurable_complete_at (lam : ℝ) {n : ℕ} (A : Matrix (Fin n) (Fin k) ℝ) :
    Measurable (complete lam A) :=
  ((continuous_const.matrix_mulVec continuous_fst).add (continuous_const.matrix_mulVec continuous_snd)).measurable

/-- **Exact law**: ξ ~ N(0, I_n) for every A, whatever the laws ν_β. -/
theorem swapCouple_law {n : ℕ} (ν : Fin n → Measure ℝ) [∀ β, IsProbabilityMeasure (ν β)]
    (A : Matrix (Fin n) (Fin k) ℝ) : (swapLaw ν k).map (swapCouple ν A) = stdPi n := by
  have hlam := swapReg_pos A
  have hr := measurePreserving_reorder ν hlam.le (k := k)
  rw [show swapCouple ν A = complete (swapReg A) A ∘
      ((fun q : ((Fin k → ℝ) × (Fin n → ℝ)) × (Fin n → ℝ) => (swapChain (swapReg A) ν (fun β => A β) q.1.2 q.1.1, q.2)) ∘
        fun x => ((Real.sqrt (swapReg A) • x.2.1, x.1), x.2.2)) from rfl,
    ← Measure.map_map (measurable_complete_at _ A) ((measurable_chainOut ν _ A).comp hr.measurable),
    ← Measure.map_map (measurable_chainOut ν _ A) hr.measurable, hr.map_eq,
    show (fun q : ((Fin k → ℝ) × (Fin n → ℝ)) × (Fin n → ℝ) => (swapChain (swapReg A) ν (fun β => A β) q.1.2 q.1.1, q.2)) =
      Prod.map (fun p : (Fin k → ℝ) × (Fin n → ℝ) => swapChain (swapReg A) ν (fun β => A β) p.2 p.1) id from rfl,
    ← Measure.map_prod_map _ _ (measurable_swapChain_at _ ν (fun β => A β)) measurable_id, swapChain_law hlam, Measure.map_id,
    gram_full, complete_law hlam]

private theorem eLpNorm_normal_id {c : ℝ} (hc : 0 ≤ c) (q : ℝ≥0∞) :
    eLpNorm id q (NT.normal (c • 1 : Matrix (Fin k) (Fin k) ℝ)) = ‖Real.sqrt c‖ₑ * eLpNorm id q (stdPi k) := by
  rw [normal_smul_one hc, eLpNorm_map_measure measurable_id.aestronglyMeasurable
    (measurable_const_smul _).aemeasurable, ← eLpNorm_const_smul]
  rfl

/-- Aᵀw − Aᵀξ = [Σ_β w_βu_β − (G_n − G₀)] − G₀ − (Aᵀξ − G_n): the swap displacements plus two N(0, lam·I) terms. -/
private theorem eLpNorm_swapCouple_le {n : ℕ} (ν : Fin n → Measure ℝ) [∀ β, IsProbabilityMeasure (ν β)]
    (A : Matrix (Fin n) (Fin k) ℝ) {q : ℝ≥0∞} (hq : 1 ≤ q) :
    eLpNorm (fun x => Aᵀ *ᵥ x.1 - Aᵀ *ᵥ swapCouple ν A x) q (swapLaw ν k) ≤
      ∑ β, ‖A β‖ₑ * eLpNorm (swapGap (ν β) (swapScale (gram (swapReg A) (fun β => A β) β) (A β))) q
        ((gaussianReal 0 1).prod (ν β)) + 2 * (‖Real.sqrt (swapReg A)‖ₑ * eLpNorm id q (stdPi k)) := by
  set lam := swapReg A
  have hlam := swapReg_pos A
  have hr := measurePreserving_reorder ν hlam.le (k := k)
  set chain := fun p : (Fin k → ℝ) × (Fin n → ℝ) => swapChain lam ν (fun β => A β) p.2 p.1
  have hchain : Measurable chain := measurable_swapChain_at lam ν (fun β => A β)
  set F := fun p : (Fin k → ℝ) × (Fin n → ℝ) => ∑ β, p.2 β • A β - (chain p - p.1)
  set E := fun p : (Fin k → ℝ) × (Fin n → ℝ) => Aᵀ *ᵥ complete lam A p - p.1
  have hF : Measurable F := (Finset.measurable_sum _ fun β _ =>
    ((measurable_pi_apply β).comp measurable_snd).smul_const _).sub (hchain.sub measurable_fst)
  have hmv : Measurable fun y : Fin n → ℝ => Aᵀ *ᵥ y := (continuous_const.matrix_mulVec continuous_id).measurable
  have hE : Measurable E := (hmv.comp (measurable_complete_at lam A)).sub measurable_fst
  have hsplit : (fun x : (Fin n → ℝ) × (Fin k → ℝ) × (Fin n → ℝ) => Aᵀ *ᵥ x.1 - Aᵀ *ᵥ swapCouple ν A x) =
      (fun y : ((Fin k → ℝ) × (Fin n → ℝ)) × (Fin n → ℝ) => F y.1 - y.1.1 - E (chain y.1, y.2)) ∘
        fun x => ((Real.sqrt lam • x.2.1, x.1), x.2.2) := by
    ext x : 1
    simp only [Function.comp, F, E, chain, swapCouple, lam, mulVec_transpose, vecMul_eq_sum]
    abel
  have hfst : MeasurePreserving (Prod.fst : ((Fin k → ℝ) × (Fin n → ℝ)) × (Fin n → ℝ) → _)
      (((NT.normal (lam • 1)).prod (Measure.pi ν)).prod (stdPi n)) ((NT.normal (lam • 1)).prod (Measure.pi ν)) :=
    ⟨measurable_fst, by simp⟩
  have hfst' : MeasurePreserving (Prod.fst : (Fin k → ℝ) × (Fin n → ℝ) → _)
      ((NT.normal (lam • 1)).prod (Measure.pi ν)) (NT.normal (lam • 1)) := ⟨measurable_fst, by simp⟩
  have hout : MeasurePreserving (Prod.map chain id)
      (((NT.normal (lam • 1)).prod (Measure.pi ν)).prod (stdPi n)) ((NT.normal (lam • 1 + Aᵀ * A)).prod (stdPi n)) :=
    ⟨hchain.prodMap measurable_id, by
      rw [← Measure.map_prod_map _ _ hchain measurable_id, swapChain_law hlam, gram_full, Measure.map_id]⟩
  have hm : Measurable fun y : ((Fin k → ℝ) × (Fin n → ℝ)) × (Fin n → ℝ) => F y.1 - y.1.1 - E (chain y.1, y.2) :=
    ((hF.comp measurable_fst).sub measurable_fst.fst).sub (hE.comp ((hchain.comp measurable_fst).prodMk
      measurable_snd))
  rw [hsplit, eLpNorm_comp_measurePreserving hm.aestronglyMeasurable hr]
  have e1 : eLpNorm (fun y : ((Fin k → ℝ) × (Fin n → ℝ)) × (Fin n → ℝ) => F y.1) q
      (((NT.normal (lam • 1)).prod (Measure.pi ν)).prod (stdPi n)) =
      eLpNorm F q ((NT.normal (lam • 1)).prod (Measure.pi ν)) :=
    eLpNorm_comp_measurePreserving (g := F) hF.aestronglyMeasurable hfst
  have e2 : eLpNorm (fun y : ((Fin k → ℝ) × (Fin n → ℝ)) × (Fin n → ℝ) => y.1.1) q
      (((NT.normal (lam • 1)).prod (Measure.pi ν)).prod (stdPi n)) =
      ‖Real.sqrt lam‖ₑ * eLpNorm id q (stdPi k) := by
    rw [← eLpNorm_normal_id hlam.le, ← eLpNorm_comp_measurePreserving measurable_id.aestronglyMeasurable hfst',
      ← eLpNorm_comp_measurePreserving (measurable_id.comp measurable_fst).aestronglyMeasurable hfst]
    rfl
  have e3 : eLpNorm (fun y : ((Fin k → ℝ) × (Fin n → ℝ)) × (Fin n → ℝ) => E (chain y.1, y.2)) q
      (((NT.normal (lam • 1)).prod (Measure.pi ν)).prod (stdPi n)) =
      ‖Real.sqrt lam‖ₑ * eLpNorm id q (stdPi k) := by
    rw [← eLpNorm_normal_id hlam.le,
      show (fun y : ((Fin k → ℝ) × (Fin n → ℝ)) × (Fin n → ℝ) => E (chain y.1, y.2)) = E ∘ Prod.map chain id from rfl,
      eLpNorm_comp_measurePreserving hE.aestronglyMeasurable hout, ← complete_err hlam A,
      eLpNorm_map_measure measurable_id.aestronglyMeasurable hE.aemeasurable]
    rfl
  have h4 := eLpNorm_swapChain_le hlam hq ν (fun β => A β)
  refine (eLpNorm_sub_le hq).trans ((add_le_add_left (eLpNorm_sub_le hq) _).trans ?_)
  rw [e1, e2, e3]
  calc _ ≤ ∑ β, ‖A β‖ₑ * eLpNorm (swapGap (ν β) (swapScale (gram lam (fun β => A β) β) (A β))) q
          ((gaussianReal 0 1).prod (ν β)) + ‖Real.sqrt lam‖ₑ * eLpNorm id q (stdPi k) +
          ‖Real.sqrt lam‖ₑ * eLpNorm id q (stdPi k) := by gcongr
    _ = _ := by ring

theorem measurable_swapReg {n : ℕ} : Measurable (swapReg : Matrix (Fin n) (Fin k) ℝ → ℝ) :=
  Measurable.ite (measurableSet_singleton 0) measurable_const ((Finset.measurable_sum _ fun _ _ =>
    Finset.measurable_sum _ fun _ _ => Matrix.measurable_apply.pow_const 2).div_const _)

/-- The coupling is jointly Borel in (A, w, z, g). -/
theorem measurable_swapCouple {n : ℕ} (ν : Fin n → Measure ℝ) [∀ β, IsProbabilityMeasure (ν β)] :
    Measurable fun x : Matrix (Fin n) (Fin k) ℝ × ((Fin n → ℝ) × (Fin k → ℝ) × (Fin n → ℝ)) =>
      swapCouple ν x.1 x.2 := by
  have hlam : Measurable fun x : Matrix (Fin n) (Fin k) ℝ × ((Fin n → ℝ) × (Fin k → ℝ) × (Fin n → ℝ)) =>
      swapReg x.1 := measurable_swapReg.comp measurable_fst
  have hf : Measurable fun x : Matrix (Fin n) (Fin k) ℝ × ((Fin n → ℝ) × (Fin k → ℝ) × (Fin n → ℝ)) =>
      ((swapReg x.1, (fun β => x.1 β : Fin n → Fin k → ℝ)), (Real.sqrt (swapReg x.1) • x.2.2.1, x.2.1)) :=
    (hlam.prodMk measurable_fst).prodMk ((hlam.sqrt.smul measurable_snd.snd.fst).prodMk measurable_snd.fst)
  have hG : Measurable fun x : Matrix (Fin n) (Fin k) ℝ × ((Fin n → ℝ) × (Fin k → ℝ) × (Fin n → ℝ)) =>
      swapChain (swapReg x.1) ν (fun β => x.1 β) x.2.1 (Real.sqrt (swapReg x.1) • x.2.2.1) :=
    (measurable_swapChain ν).comp hf
  have hc := measurable_complete.comp ((hlam.prodMk measurable_fst).prodMk (hG.prodMk measurable_snd.snd.snd))
  have he : (fun x : Matrix (Fin n) (Fin k) ℝ × ((Fin n → ℝ) × (Fin k → ℝ) × (Fin n → ℝ)) => swapCouple ν x.1 x.2) =
      fun x => complete (swapReg x.1) x.1
        (swapChain (swapReg x.1) ν (fun β => x.1 β) x.2.1 (Real.sqrt (swapReg x.1) • x.2.2.1), x.2.2.2) := rfl
  rw [he]
  exact hc

/-- Concavity of t ↦ t^q, 0 < q < 1: Σ a_β^q ≤ n^{1−q}(Σ a_β)^q. -/
private theorem sum_rpow_le {n : ℕ} {a : Fin n → ℝ} (ha : ∀ β, 0 ≤ a β) {q : ℝ} (hq0 : 0 < q) (hq1 : q < 1) :
    ∑ β, a β ^ q ≤ (n : ℝ) ^ (1 - q) * (∑ β, a β) ^ q := by
  have h := Real.inner_le_Lp_mul_Lq_of_nonneg univ (f := fun β => a β ^ q) (g := fun _ => 1)
    (Real.holderConjugate_one_div (b := 1 - q) hq0 (by linarith) (by ring)) (fun β _ => Real.rpow_nonneg (ha β) _)
    fun _ _ => zero_le_one
  simp only [mul_one, Real.one_rpow, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, one_div_one_div] at h
  rw [mul_comm]
  convert h using 3
  refine sum_congr rfl fun β _ => ?_
  rw [← Real.rpow_mul (ha β), mul_one_div_cancel hq0.ne', Real.rpow_one]

private theorem rpow_le_one_add {x a : ℝ} (hx : 0 ≤ x) (ha0 : 0 ≤ a) (ha1 : a ≤ 1) : x ^ a ≤ 1 + x := by
  rcases le_total x 1 with h | h
  · linarith [Real.rpow_le_one hx h ha0]
  · calc x ^ a ≤ x ^ (1 : ℝ) := Real.rpow_le_rpow_of_exponent_le h ha1
      _ = x := Real.rpow_one x
      _ ≤ 1 + x := by linarith

/-- **Lemma AB.** One map, every p: with C = C(k, m, p, δ) uniform over n, A and the laws ν_β ∈ 𝒞(m),
    ξ = `swapCouple ν A (w, z, g)` is exactly N(0, I_n) under `swapLaw` and ‖Aᵀw − Aᵀξ‖_p ≤ C·M·n^δ for every
    bound M ≥ max_β ‖u_β‖ on the rows. The law alone holds for any map such as (w, z, g) ↦ g; the bound is the content. -/
theorem swapCouple_lp (k : ℕ) (m : ℕ → ℝ) {p δ : ℝ} (hp : 1 ≤ p) (hδ : 0 < δ) :
    ∃ C : ℝ, ∀ (n : ℕ) (ν : Fin n → Measure ℝ), (∀ β, Std (ν β) ∧ InClass m (ν β)) →
      ∀ (A : Matrix (Fin n) (Fin k) ℝ) (M : ℝ), (∀ β, ‖A β‖ ≤ M) →
        (swapLaw ν k).map (swapCouple ν A) = stdPi n ∧
          eLpNorm (fun x => Aᵀ *ᵥ x.1 - Aᵀ *ᵥ swapCouple ν A x) (ENNReal.ofReal p) (swapLaw ν k) ≤
            ENNReal.ofReal (C * M * n ^ δ) := by
  set d := min (δ / 4) (1 / 2)
  have hd0 : 0 < d := lt_min (by positivity) (by norm_num)
  have hd1 : d < 1 := (min_le_right _ _).trans_lt (by norm_num)
  have hdδ : 3 * d ≤ δ := by linarith [min_le_left (δ / 4) (1 / 2)]
  obtain ⟨C₁, hC₁⟩ := swap_displacement m hp (δ := d) ⟨hd0, hd1⟩
  set C₁' := max C₁ 0
  have hC₁' : 0 ≤ C₁' := le_max_right _ _
  set Cg := (eLpNorm (id : (Fin k → ℝ) → Fin k → ℝ) (ENNReal.ofReal p) (stdPi k)).toReal
  have hCg : eLpNorm (id : (Fin k → ℝ) → Fin k → ℝ) (ENNReal.ofReal p) (stdPi k) = ENNReal.ofReal Cg :=
    (ENNReal.ofReal_toReal (IsGaussian.memLp_id (stdG (Fin k)) _ ENNReal.ofReal_ne_top).eLpNorm_lt_top.ne).symm
  have hCg0 : 0 ≤ Cg := ENNReal.toReal_nonneg
  have hlog2 : 0 < Real.log 2 := Real.log_pos one_lt_two
  set K := 2 * k / (d * Real.log 2)
  have hK : 0 ≤ K := by positivity
  refine ⟨C₁' * (1 + K) + 2 * Real.sqrt k * Cg, fun n ν hν A M hM => ?_⟩
  have : ∀ β, IsProbabilityMeasure (ν β) := fun β => (hν β).1.prob
  refine ⟨swapCouple_law ν A, ?_⟩
  by_cases hA : A = 0
  · simp [hA]
  obtain ⟨β₀, hβ₀⟩ : ∃ β, A β ≠ 0 := by
    by_contra! h
    exact hA (funext h)
  have hn : (1 : ℝ) ≤ n := Nat.one_le_cast.2 (Fin.pos β₀)
  have hk : (1 : ℝ) ≤ k := Nat.one_le_cast.2 (Nat.pos_of_ne_zero fun h => hβ₀ (by subst h; exact Subsingleton.elim _ _))
  have hM0 : 0 ≤ M := (norm_nonneg _).trans (hM β₀)
  set lam := swapReg A
  have hlam0 : 0 < lam := swapReg_pos A
  have hlam : lam = (∑ β, A β ⬝ᵥ A β) / n ^ 2 := swapReg_of_ne hA
  have hS0 : 0 < ∑ β, A β ⬝ᵥ A β := by
    have h := hlam0
    rw [hlam] at h
    exact (div_pos_iff_of_pos_right (by positivity)).1 h
  -- rows: |u|² ≤ k·M², so √lam ≤ √k·M
  have hdot (β : Fin n) : A β ⬝ᵥ A β ≤ k * M ^ 2 := by
    calc A β ⬝ᵥ A β = ∑ i, A β i ^ 2 := by simp [dotProduct, sq]
      _ ≤ ∑ _i : Fin k, M ^ 2 := sum_le_sum fun i _ => by
          have h := (norm_le_pi_norm (A β) i).trans (hM β)
          rw [Real.norm_eq_abs] at h
          nlinarith [abs_nonneg (A β i), sq_abs (A β i)]
      _ = k * M ^ 2 := by simp
  have hsq : Real.sqrt lam ≤ Real.sqrt k * M := by
    rw [← Real.sqrt_sq hM0, ← Real.sqrt_mul (Nat.cast_nonneg k)]
    refine Real.sqrt_le_sqrt ?_
    rw [hlam, div_le_iff₀ (by positivity)]
    calc ∑ β, A β ⬝ᵥ A β ≤ ∑ _β : Fin n, k * M ^ 2 := sum_le_sum fun β _ => hdot β
      _ = n * (k * M ^ 2) := by simp
      _ ≤ k * M ^ 2 * n ^ 2 := by
          rw [mul_comm]
          exact mul_le_mul_of_nonneg_left (by nlinarith) (by positivity)
  -- per step: ‖u_β‖·D_p(ν_β, σ_β) ≤ M·C₁'·min(1, x_β)^{1−d}
  set x : Fin n → ℝ := fun β => A β ⬝ᵥ (gram lam (fun β => A β) β)⁻¹ *ᵥ A β
  have hx0 (β : Fin n) : 0 ≤ x β := gram_inv_nonneg hlam0 (fun β => A β) β (A β)
  have hstep (β : Fin n) : ‖A β‖ₑ * eLpNorm (swapGap (ν β) (swapScale (gram lam (fun β => A β) β) (A β))) (ENNReal.ofReal p)
      ((gaussianReal 0 1).prod (ν β)) ≤ ENNReal.ofReal (M * C₁' * min 1 (x β) ^ (1 - d)) := by
    by_cases hu : A β = 0
    · simp [hu]
    have hxpos : 0 < x β := by simpa using (gram_posDef hlam0 (fun β => A β) β).inv.dotProduct_mulVec_pos hu
    have hσ : 0 < swapScale (gram lam (fun β => A β) β) (A β) := inv_pos.2 (Real.sqrt_pos.2 hxpos)
    have hpow : swapScale (gram lam (fun β => A β) β) (A β) ^ (-2 * (1 - d)) = x β ^ (1 - d) := by
      rw [swapScale, Real.inv_rpow (Real.sqrt_nonneg _), Real.sqrt_eq_rpow, ← Real.rpow_mul hxpos.le,
        ← Real.rpow_neg hxpos.le]
      congr 1
      ring
    have hmin : min 1 (x β ^ (1 - d)) ≤ min 1 (x β) ^ (1 - d) := by
      rcases le_total (x β) 1 with h | h
      · rw [min_eq_right h]
        exact min_le_right _ _
      · rw [min_eq_left h, Real.one_rpow]
        exact min_le_left _ _
    have h0 : 0 ≤ min 1 (x β ^ (1 - d)) := le_min zero_le_one (Real.rpow_nonneg (hx0 β) _)
    calc _ ≤ ENNReal.ofReal ‖A β‖ * ENNReal.ofReal (C₁ * min 1 (x β ^ (1 - d))) := by
          rw [ofReal_norm, ← hpow]
          gcongr
          exact hC₁ (ν β) (hν β).1 (hν β).2 _ hσ
      _ ≤ _ := by
          rw [← ENNReal.ofReal_mul (norm_nonneg _)]
          refine ENNReal.ofReal_le_ofReal ?_
          calc ‖A β‖ * (C₁ * min 1 (x β ^ (1 - d))) ≤ ‖A β‖ * (C₁' * min 1 (x β) ^ (1 - d)) :=
                mul_le_mul_of_nonneg_left ((mul_le_mul_of_nonneg_right (le_max_left _ _) h0).trans
                  (mul_le_mul_of_nonneg_left hmin hC₁')) (norm_nonneg _)
            _ ≤ M * (C₁' * min 1 (x β) ^ (1 - d)) :=
                mul_le_mul_of_nonneg_right (hM β) (mul_nonneg hC₁' (Real.rpow_nonneg (le_min zero_le_one (hx0 β)) _))
            _ = _ := by ring
  -- the potential: Σ min(1, x_β) ≤ k·log(1 + n²)/log 2 ≤ K·n^{2d}
  have hpot : ∑ β, min 1 (x β) ≤ K * n ^ (2 * d) := by
    refine (sum_min_potential hlam0 (fun β => A β)).trans ?_
    have hratio : (∑ β, A β ⬝ᵥ A β) / (k * lam) ≤ n ^ 2 := by
      rw [hlam, div_le_iff₀ (by positivity)]
      field_simp
      nlinarith
    have hlogn : Real.log (1 + (∑ β, A β ⬝ᵥ A β) / (k * lam)) ≤ 2 / d * n ^ (2 * d) := by
      have h1 := Real.log_le_rpow_div (by positivity : (0 : ℝ) ≤ 1 + (∑ β, A β ⬝ᵥ A β) / (k * lam)) hd0
      have h2 : (1 + (∑ β, A β ⬝ᵥ A β) / (k * lam)) ^ d ≤ (2 * n ^ 2) ^ d :=
        Real.rpow_le_rpow (by positivity) (by nlinarith) hd0.le
      have h3 : (2 * (n : ℝ) ^ 2) ^ d ≤ 2 * n ^ (2 * d) := by
        rw [Real.mul_rpow (by norm_num) (by positivity), ← Real.rpow_natCast, ← Real.rpow_mul (by positivity)]
        gcongr
        · exact Real.rpow_le_self_of_one_le one_le_two hd1.le
        · norm_num
      calc _ ≤ _ := h1
        _ ≤ 2 * n ^ (2 * d) / d := div_le_div_of_nonneg_right (h2.trans h3) hd0.le
        _ = _ := by ring
    calc _ ≤ k * (2 / d * n ^ (2 * d)) / Real.log 2 := by gcongr
      _ = _ := by simp only [K]; ring
  -- Hölder and the power: Σ min(1, x_β)^{1−d} ≤ (1 + K)·n^δ
  have hholder : ∑ β, min 1 (x β) ^ (1 - d) ≤ (1 + K) * n ^ δ := by
    have hnd : (n : ℝ) ^ (1 - (1 - d)) = n ^ d := by ring_nf
    have hpos : (0 : ℝ) ≤ ∑ β, min 1 (x β) := sum_nonneg fun β _ => le_min zero_le_one (hx0 β)
    calc _ ≤ (n : ℝ) ^ d * (∑ β, min 1 (x β)) ^ (1 - d) := by
          rw [← hnd]
          exact sum_rpow_le (fun β => le_min zero_le_one (hx0 β)) (by linarith) (by linarith)
      _ ≤ n ^ d * (1 + K * n ^ (2 * d)) := by
          gcongr
          exact (rpow_le_one_add hpos (by linarith) (by linarith)).trans (by linarith)
      _ ≤ n ^ (3 * d) * (1 + K) := by
          have h1 : (n : ℝ) ^ d ≤ n ^ (3 * d) := Real.rpow_le_rpow_of_exponent_le hn (by linarith)
          have h2 : (n : ℝ) ^ d * n ^ (2 * d) = n ^ (3 * d) := by
            rw [← Real.rpow_add (by linarith)]
            ring_nf
          nlinarith [Real.rpow_nonneg (Nat.cast_nonneg n) d, Real.rpow_nonneg (Nat.cast_nonneg n) (2 * d)]
      _ ≤ _ := by
          rw [mul_comm]
          gcongr
  have hnδ : 1 ≤ (n : ℝ) ^ δ := Real.one_le_rpow hn hδ.le
  calc _ ≤ ∑ β, ‖A β‖ₑ * eLpNorm (swapGap (ν β) (swapScale (gram lam (fun β => A β) β) (A β))) (ENNReal.ofReal p)
          ((gaussianReal 0 1).prod (ν β)) + 2 * (‖Real.sqrt lam‖ₑ * eLpNorm id (ENNReal.ofReal p) (stdPi k)) :=
        eLpNorm_swapCouple_le ν A (ENNReal.one_le_ofReal.2 hp)
    _ ≤ ∑ β, ENNReal.ofReal (M * C₁' * min 1 (x β) ^ (1 - d)) +
          ENNReal.ofReal (2 * (Real.sqrt lam * Cg)) := by
        gcongr with β
        · exact hstep β
        · rw [hCg, ← ofReal_norm, Real.norm_of_nonneg (Real.sqrt_nonneg _),
            ← ENNReal.ofReal_mul (Real.sqrt_nonneg _), ENNReal.ofReal_mul zero_le_two, ENNReal.ofReal_ofNat]
    _ = ENNReal.ofReal (M * C₁' * ∑ β, min 1 (x β) ^ (1 - d) + 2 * (Real.sqrt lam * Cg)) := by
        rw [← ENNReal.ofReal_sum_of_nonneg fun β _ =>
            mul_nonneg (mul_nonneg hM0 hC₁') (Real.rpow_nonneg (le_min zero_le_one (hx0 β)) _),
          ← ENNReal.ofReal_add (sum_nonneg fun β _ =>
            mul_nonneg (mul_nonneg hM0 hC₁') (Real.rpow_nonneg (le_min zero_le_one (hx0 β)) _))
            (by positivity), mul_sum]
    _ ≤ _ := by
        refine ENNReal.ofReal_le_ofReal ?_
        have h1 : M * C₁' * ∑ β, min 1 (x β) ^ (1 - d) ≤ M * C₁' * ((1 + K) * n ^ δ) :=
          mul_le_mul_of_nonneg_left hholder (mul_nonneg hM0 hC₁')
        have h2 : 2 * (Real.sqrt lam * Cg) ≤ 2 * Real.sqrt k * Cg * M * n ^ δ := by
          have : Real.sqrt lam * Cg ≤ Real.sqrt k * M * Cg * n ^ δ :=
            (mul_le_mul_of_nonneg_right hsq hCg0).trans (le_mul_of_one_le_right (by positivity) hnδ)
          nlinarith
        nlinarith

end TensorEngine.Programs.OuterNG.Swap
