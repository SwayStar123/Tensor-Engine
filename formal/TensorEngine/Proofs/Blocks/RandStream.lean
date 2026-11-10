/- The random-stream attention layer at initialisation (the initial network of `trainSpec`, S = 2 positions): the stream
   vectors x_0, x_1 are rows of the base program (embedding matrices on the constant 1: iid N(0, 1) rows), and q_p = Q x_p,
   k_p = K x_p are fresh dense matrices applied to those RANDOM vectors. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Blocks.GqaWit
import TensorEngine.Proofs.Blocks.RandStream.Limit

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Blocks

open Programs
open Limits (PseudoLipschitz)

section Main

variable {dh : ℕ}

/-- **The limit of the random-stream layer at initialisation.** For a bounded continuous function H of the query and key
    rows (positions 0, 1) whose block statistic is pseudo-Lipschitz, the master-theorem limit of the real network (stream
    vectors = rows of the base program, queries and keys = fresh dense matrices applied to those RANDOM vectors) is the
    Gaussian integral of H over iid N(0, 1) coordinates, i.e. the limit depends on the stream only through its limit Gram
    matrix, here the identity (the stream coordinates are iid N(0, 1)): the same limit as for a deterministic orthogonal
    stream. -/
theorem rs_block_limit (hdh : 0 < dh) (H : (Fin 2 → Fin dh → ℝ) × (Fin 2 → Fin dh → ℝ) → ℝ) (hH : Continuous H)
    {B : ℝ} (hB0 : 0 ≤ B) (hB : ∀ y, |H y| ≤ B)
    (hPL : ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (blockFlat (fun r : Fin 9 → Fin dh → ℝ => H (qkRows r))) L p) :
    blockLimit (Rs dh hdh) 9 (fun r : Fin 9 → Fin dh → ℝ => H (qkRows r))
      = Psi H ((1 : ℝ), (0 : ℝ), (1 : ℝ)) := by
  haveI : ∀ m, IsProbabilityMeasure (denseLaw (Rs dh hdh) m) := fun m => denseLaw_prob _ m
  set L := blockLimit (Rs dh hdh) 9 (fun r : Fin 9 → Fin dh → ℝ => H (qkRows r)) with hL
  have hmeasJ : ∀ (m : ℕ) (j : Fin m), Measurable (fun W : DIdx (Rs dh hdh) m → ℝ =>
      H (qkRows (bvars (Rs dh hdh) m W 9 j))) := by
    intro m j
    have e : (fun W : DIdx (Rs dh hdh) m → ℝ => H (qkRows (bvars (Rs dh hdh) m W 9 j)))
        = (fun x : (Fin 2 × Fin (m * dh) → ℝ) × (Jt dh (m * dh) → ℝ) => H (rowsFrom x.2 (xs x.1))) ∘ Theta hdh m j :=
      funext fun W => by simp only [Function.comp]; rw [rs_rows]
    rw [e]
    exact (hH.comp (continuous_rowsFrom.comp (continuous_snd.prodMk continuous_fst))).measurable.comp
      (measurable_Theta hdh m j)
  have hbound : ∀ (m : ℕ) (W : DIdx (Rs dh hdh) m → ℝ), |(∑ j, H (qkRows (bvars (Rs dh hdh) m W 9 j))) / m| ≤ B := by
    intro m W
    rcases Nat.eq_zero_or_pos m with h0 | hm
    · subst h0
      simpa using hB0
    · have hm' : (0 : ℝ) < m := by exact_mod_cast hm
      rw [abs_div, abs_of_pos hm', div_le_iff₀ hm']
      refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
      calc ∑ j, |H (qkRows (bvars (Rs dh hdh) m W 9 j))| ≤ ∑ _j : Fin m, B := Finset.sum_le_sum fun j _ => hB _
        _ = B * m := by simp [mul_comm]
  -- (1) the master theorem and bounded convergence
  have h1 : Tendsto (fun m : ℕ => ∫ W, (∑ j, H (qkRows (bvars (Rs dh hdh) m W 9 j))) / m ∂(denseLaw (Rs dh hdh) m))
      atTop (𝓝 L) := by
    refine integral_tendsto_of_cvp (fun m : ℕ => denseLaw (Rs dh hdh) m)
      (fun m W => (∑ j, H (qkRows (bvars (Rs dh hdh) m W 9 j))) / m)
      (fun m => (Finset.measurable_sum _ fun j _ => hmeasJ m j).div_const _) hB0 hbound ?_
    intro ε hε
    exact block_master_free (Rs dh hdh) (trainSpec_blockPL 2 dh hdh) (trainSpec_momentFree 2 dh hdh) 9
      (fun r : Fin 9 → Fin dh → ℝ => H (qkRows r)) hPL ε hε
  -- (2) the explicit evaluation
  have h2 : Tendsto (fun m : ℕ => ∫ W, (∑ j, H (qkRows (bvars (Rs dh hdh) m W 9 j))) / m ∂(denseLaw (Rs dh hdh) m))
      atTop (𝓝 (Psi H ((1 : ℝ), (0 : ℝ), (1 : ℝ)))) := by
    refine (inner_tendsto hdh H hH hB0 hB).congr' ?_
    filter_upwards [eventually_gt_atTop 0] with m hm
    have hm' : (m : ℝ) ≠ 0 := by exact_mod_cast hm.ne'
    have hint : ∀ j : Fin m, Integrable (fun W : DIdx (Rs dh hdh) m → ℝ => H (qkRows (bvars (Rs dh hdh) m W 9 j)))
        (denseLaw (Rs dh hdh) m) := fun j =>
      Integrable.of_bound (hmeasJ m j).aestronglyMeasurable B (Eventually.of_forall fun W => by
        rw [Real.norm_eq_abs]; exact hB _)
    rw [integral_div, integral_finsetSum _ fun j _ => hint j]
    simp_rw [rs_block_integral hdh m hm _ H hH hB]
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp
    rfl
  exact tendsto_nhds_unique h1 h2

end Main

section Attention

variable {dh : ℕ}

/-- The head statistic of the queries and keys (rows of positions 0, 1): (w - 1/2)², w the softmax weight of position 1
    on key 0. -/
def attnH (dh : ℕ) (τ : ℝ) (y : (Fin 2 → Fin dh → ℝ) × (Fin 2 → Fin dh → ℝ)) : ℝ :=
  headStat dh τ (y.1 1) (fun i => y.2 i.1 i.2)

lemma continuous_attnH (τ : ℝ) : Continuous (attnH dh τ) := by
  have h1 : Continuous (fun y : (Fin 2 → Fin dh → ℝ) × (Fin 2 → Fin dh → ℝ) => y.1 1) :=
    (continuous_apply 1).comp continuous_fst
  have h2 : Continuous (fun y : (Fin 2 → Fin dh → ℝ) × (Fin 2 → Fin dh → ℝ) => fun i : Fin 2 × Fin dh => y.2 i.1 i.2) :=
    continuous_pi fun i => (continuous_apply i.2).comp ((continuous_apply i.1).comp continuous_snd)
  have h := (continuous_headStat (dh := dh) τ).comp (f := fun y : (Fin 2 → Fin dh → ℝ) × (Fin 2 → Fin dh → ℝ) =>
    (y.1 1, fun i : Fin 2 × Fin dh => y.2 i.1 i.2)) (h1.prodMk h2)
  exact h

lemma abs_attnH_le (τ : ℝ) (y : (Fin 2 → Fin dh → ℝ) × (Fin 2 → Fin dh → ℝ)) : |attnH dh τ y| ≤ 1 :=
  headStat_bound τ _ _

/-- The pseudo-Lipschitz regularity of the random-stream head statistic as a function of the block rows. -/
lemma plx_attnH (τ : ℝ) : PLx (blockFlat (fun r : Fin 9 → Fin dh → ℝ => attnH dh τ (qkRows r))) := by
  have hs : ∀ k : Fin 2, PLx (fun v : Fin (9 * dh) → ℝ =>
      (∑ c : Fin dh, v (finProdFinEquiv ((⟨2 + ((1 : Fin 2) : ℕ), by omega⟩ : Fin 9), c)) *
        v (finProdFinEquiv ((⟨4 + (k : ℕ), by have := k.isLt; omega⟩ : Fin 9), c))) * τ) :=
    fun k => PLx.mul_const (PLx.sum _ fun c _ => (PLx.coord _).mul (PLx.coord _)) τ
  have hw := PLx.comp_lip (g := fun s : Fin 2 → ℝ => Ops.causalSoftmaxRow (1 : Fin 2) s 0)
    (s := fun k v => (∑ c : Fin dh, v (finProdFinEquiv ((⟨2 + ((1 : Fin 2) : ℕ), by omega⟩ : Fin 9), c)) *
      v (finProdFinEquiv ((⟨4 + (k : ℕ), by have := k.isLt; omega⟩ : Fin 9), c))) * τ)
    2 (fun u u' => AttnNet.softmaxRow_lip 1 0 u' u) hs
  have h2 := (hw.add (PLx.const (-(1 / 2)))).mul (hw.add (PLx.const (-(1 / 2))))
  convert h2 using 2
  rename_i v
  unfold blockFlat attnH qkRows headStat
  ring

/-- The head statistic of the random-stream layer as a function of the block rows. -/
def rsStat (dh : ℕ) (τ : ℝ) (r : Fin 9 → Fin dh → ℝ) : ℝ := attnH dh τ (qkRows r)

/-- The coordinates (t, c), t < 4, of a block of six rows. -/
def selIdx (dh : ℕ) : Fin 4 × Fin dh → Fin (6 * dh) := fun x => finProdFinEquiv ((⟨x.1.val, by omega⟩ : Fin 6), x.2)

lemma selIdx_injective (dh : ℕ) : Function.Injective (selIdx dh) := by
  intro a b h
  unfold selIdx at h
  obtain ⟨h1, h2⟩ := Prod.mk.inj (finProdFinEquiv.injective h)
  exact Prod.ext (Fin.ext (Fin.mk.inj h1)) h2

lemma Psi_attn_eq (τ : ℝ) :
    Psi (attnH dh τ) ((1 : ℝ), (0 : ℝ), (1 : ℝ))
      = ∫ ξ, blockFlat (attnTest dh τ) ξ ∂(stdPi (6 * dh)) := by
  haveI : IsProbabilityMeasure (stdG (Fin 4 × Fin dh)) := by unfold stdG; infer_instance
  have hlaw : (stdG (Fin (6 * dh))).map (fun (x : Fin (6 * dh) → ℝ) b => x (selIdx dh b)) = stdG (Fin 4 × Fin dh) :=
    stdG_map_comp (selIdx_injective dh)
  have hsel : Measurable (fun (x : Fin (6 * dh) → ℝ) (b : Fin 4 × Fin dh) => x (selIdx dh b)) :=
    measurable_pi_iff.2 fun b => measurable_pi_apply _
  let G : (Fin 4 × Fin dh → ℝ) → ℝ := fun ζ =>
    headStat dh τ (fun c => ζ (1, c)) (fun i => ζ (⟨2 + i.1.val, by omega⟩, i.2))
  have hG : Continuous G := by
    have h1 : Continuous (fun ζ : Fin 4 × Fin dh → ℝ => fun c : Fin dh => ζ (1, c)) :=
      continuous_pi fun c => continuous_apply _
    have h2 : Continuous (fun ζ : Fin 4 × Fin dh → ℝ => fun i : Fin 2 × Fin dh => ζ (⟨2 + i.1.val, by omega⟩, i.2)) :=
      continuous_pi fun i => continuous_apply _
    have h := (continuous_headStat (dh := dh) τ).comp (f := fun ζ : Fin 4 × Fin dh → ℝ =>
      ((fun c : Fin dh => ζ (1, c)), (fun i : Fin 2 × Fin dh => ζ (⟨2 + i.1.val, by omega⟩, i.2)))) (h1.prodMk h2)
    exact h
  have e1 : Psi (attnH dh τ) ((1 : ℝ), (0 : ℝ), (1 : ℝ)) = ∫ ζ, G ζ ∂(stdG (Fin 4 × Fin dh)) := by
    unfold Psi
    refine integral_congr_ae (Eventually.of_forall fun ζ => ?_)
    show attnH dh τ (asm 1 0 1 ζ) = G ζ
    have hq : (asm 1 0 1 ζ).1 1 = fun c => ζ (1, c) := by
      funext c
      simp [asm]
    have hk : (fun i : Fin 2 × Fin dh => (asm 1 0 1 ζ).2 i.1 i.2)
        = fun i : Fin 2 × Fin dh => ζ (⟨2 + i.1.val, by omega⟩, i.2) := by
      funext i
      obtain ⟨i1, c⟩ := i
      fin_cases i1 <;> simp [asm]
    unfold attnH
    rw [hq, hk]
  have e2 : ∀ ξ : Fin (6 * dh) → ℝ, blockFlat (attnTest dh τ) ξ = G (fun b => ξ (selIdx dh b)) := by
    intro ξ
    have := gqaStat_flat (dh := dh) τ 0 1 ξ
    rw [gqaStat_attnTest] at this
    rw [this]
    unfold G headStat qOf keyOf selIdx
    congr 3
    funext k
    congr 1
    refine Finset.sum_congr rfl fun c _ => ?_
    fin_cases k <;> rfl
  rw [e1]
  simp_rw [e2]
  rw [← hlaw, integral_map hsel.aemeasurable hG.aestronglyMeasurable]
  rfl

/-- **Random stream versus deterministic stream.** The master-theorem limit of the real random-stream attention layer at
    initialisation equals that of the deterministic orthogonal-stream witness `attnWit`: both are the Gaussian integral
    of the head statistic over iid N(0, 1) rows, because both streams have the identity Gram matrix. -/
theorem rs_attention_limit (hdh : 2 ≤ dh) (τ : ℝ) :
    blockLimit (Rs dh (by omega)) 9 (rsStat dh τ) = blockLimit (attnWit dh hdh) 6 (attnTest dh τ) := by
  rw [attnWit_blockLimit dh hdh _ (plx_attnTest dh τ), ← Psi_attn_eq]
  exact rs_block_limit (by omega) (attnH dh τ) (continuous_attnH τ) zero_le_one (abs_attnH_le τ) (plx_attnH τ)

/-- The common limit is strictly positive for every logit scale τ ≠ 0. -/
theorem rs_attention_limit_pos (hdh : 2 ≤ dh) {τ : ℝ} (hτ : τ ≠ 0) :
    0 < blockLimit (Rs dh (by omega)) 9 (rsStat dh τ) := by
  rw [rs_attention_limit hdh τ]
  exact attnWit_limit_pos dh hdh hτ

end Attention

end TensorEngine.Blocks
