/- Grouped-query attention with ANY group size g ≥ 2 (fixed head_dim dh ≥ 2, H = m g query heads in m groups): the block
   of a group is the witness `attnWit (g dh)` (six exactly iid N(0, 1) rows of g dh channels), read as
   * the position-1 queries of the g heads of the group: channels (h, c) of row 1 (head h, channel c < dh),
   * the SHARED keys of the group: channels (0, c) of rows 2, 3 (the GQA key matrix of m key heads of width dh is the
     submatrix of W_K with rows (j, 0, c): a dense (m dh) x n iid matrix, the rest of W_K is not read).

   `gqaG_witness`: for any two heads a ≠ b of a group the head-pair statistic (w_a - 1/2)² (w_b - 1/2)² has a deterministic
   limit and, for τ ≠ 0, it is STRICTLY larger than the product of the single-head limits (both single-head limits are the
   same E h(K)): the heads of a group are not independent in the limit, whatever g is. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Blocks.GqaWit

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Blocks

open Programs
open Limits (PseudoLipschitz)

section Defs

variable {g dh : ℕ}

/-- Channel (h, c) of a block of g dh channels. -/
abbrev chG (h : Fin g) (c : Fin dh) : Fin (g * dh) := finProdFinEquiv (h, c)

/-- The query of head h at position 1 (row 1, channels (h, ·)). -/
def gqQ (h : Fin g) (r : Fin 6 → Fin (g * dh) → ℝ) : Fin dh → ℝ := fun c => r 1 (chG h c)

/-- The shared keys of the group (rows 2, 3, channels (0, ·)). -/
def gqK (h0 : Fin g) (r : Fin 6 → Fin (g * dh) → ℝ) : Fin 2 × Fin dh → ℝ :=
  fun i => r (if i.1 = 0 then 2 else 3) (chG h0 i.2)

/-- Head h's statistic (w_h - 1/2)², w_h the executed softmax weight of position 1 on key 0 with the shared keys. -/
def gqHead (dh : ℕ) (τ : ℝ) (h0 h : Fin g) (r : Fin 6 → Fin (g * dh) → ℝ) : ℝ := headStat dh τ (gqQ h r) (gqK h0 r)

lemma plx_gqHead (τ : ℝ) (h0 h : Fin g) : PLx (blockFlat (gqHead dh τ h0 h)) := by
  have hs : ∀ k : Fin 2, PLx (fun v : Fin (6 * (g * dh)) → ℝ =>
      (∑ c : Fin dh, v (finProdFinEquiv ((1 : Fin 6), chG h c))
        * v (finProdFinEquiv (if k = 0 then (2 : Fin 6) else 3, chG h0 c))) * τ) :=
    fun k => PLx.mul_const (PLx.sum _ fun c _ => (PLx.coord _).mul (PLx.coord _)) τ
  have hw := PLx.comp_lip (g := fun s : Fin 2 → ℝ => Ops.causalSoftmaxRow (1 : Fin 2) s 0)
    (s := fun k v => (∑ c : Fin dh, v (finProdFinEquiv ((1 : Fin 6), chG h c))
        * v (finProdFinEquiv (if k = 0 then (2 : Fin 6) else 3, chG h0 c))) * τ)
    2 (fun u u' => AttnNet.softmaxRow_lip 1 0 u' u) hs
  have h2 := (hw.add (PLx.const (-(1 / 2)))).mul (hw.add (PLx.const (-(1 / 2))))
  convert h2 using 2
  rename_i v
  unfold blockFlat gqHead headStat gqQ gqK
  ring

end Defs

section Pair

variable {dh N : ℕ}

/-- **Conditional independence given the keys, for any coordinate selection**: two statistics of two disjoint query
    blocks and the shared keys of an iid block. -/
theorem int_pair_sel (sel : (Fin dh ⊕ Fin dh) ⊕ (Fin 2 × Fin dh) → Fin N) (hsel : Function.Injective sel)
    (G1 G2 : (Fin dh → ℝ) → (Fin 2 × Fin dh → ℝ) → ℝ)
    (h1 : Continuous fun x : (Fin dh → ℝ) × (Fin 2 × Fin dh → ℝ) => G1 x.1 x.2)
    (h2 : Continuous fun x : (Fin dh → ℝ) × (Fin 2 × Fin dh → ℝ) => G2 x.1 x.2) {B : ℝ}
    (hb1 : ∀ q κ, |G1 q κ| ≤ B) (hb2 : ∀ q κ, |G2 q κ| ≤ B) :
    ∫ ξ, G1 (fun c => ξ (sel (.inl (.inl c)))) (fun i => ξ (sel (.inr i)))
        * G2 (fun c => ξ (sel (.inl (.inr c)))) (fun i => ξ (sel (.inr i))) ∂(stdPi N)
      = ∫ κ, (∫ q, G1 q κ ∂(stdPi dh)) * (∫ q, G2 q κ ∂(stdPi dh)) ∂(stdG (Fin 2 × Fin dh)) := by
  set H : (Fin dh ⊕ Fin dh → ℝ) × (Fin 2 × Fin dh → ℝ) → ℝ :=
    fun z => G1 (fun c => z.1 (.inl c)) z.2 * G2 (fun c => z.1 (.inr c)) z.2 with hH
  have c1 : Continuous fun z : (Fin dh ⊕ Fin dh → ℝ) × (Fin 2 × Fin dh → ℝ) => ((fun c => z.1 (.inl c)), z.2) :=
    (continuous_pi fun c => (continuous_apply _).comp continuous_fst).prodMk continuous_snd
  have c2 : Continuous fun z : (Fin dh ⊕ Fin dh → ℝ) × (Fin 2 × Fin dh → ℝ) => ((fun c => z.1 (.inr c)), z.2) :=
    (continuous_pi fun c => (continuous_apply _).comp continuous_fst).prodMk continuous_snd
  have hHc : Continuous H := (h1.comp c1).mul (h2.comp c2)
  let T : (Fin N → ℝ) → (Fin dh ⊕ Fin dh → ℝ) × (Fin 2 × Fin dh → ℝ) :=
    fun x => (fun a => x (sel (.inl a)), fun b => x (sel (.inr b)))
  have hTm : Measurable T :=
    (measurable_pi_iff.2 fun a => measurable_pi_apply _).prodMk (measurable_pi_iff.2 fun a => measurable_pi_apply _)
  have hlaw : (stdPi N).map T = (stdG (Fin dh ⊕ Fin dh)).prod (stdG (Fin 2 × Fin dh)) := by
    have m1 : MeasurePreserving (fun (x : Fin N → ℝ) i => x (sel i)) (stdPi N)
        (stdG ((Fin dh ⊕ Fin dh) ⊕ (Fin 2 × Fin dh))) :=
      ⟨measurable_pi_iff.2 fun i => measurable_pi_apply _, stdG_map_comp hsel⟩
    have m2 := measurePreserving_sumPiEquivProdPi (X := fun _ : (Fin dh ⊕ Fin dh) ⊕ (Fin 2 × Fin dh) => ℝ)
      (fun _ => gaussianReal 0 1)
    exact (m2.comp m1).map_eq
  have hint : ∫ ξ, G1 (fun c => ξ (sel (.inl (.inl c)))) (fun i => ξ (sel (.inr i)))
        * G2 (fun c => ξ (sel (.inl (.inr c)))) (fun i => ξ (sel (.inr i))) ∂(stdPi N)
      = ∫ z, H z ∂((stdG (Fin dh ⊕ Fin dh)).prod (stdG (Fin 2 × Fin dh))) := by
    rw [← hlaw, integral_map hTm.aemeasurable hHc.aestronglyMeasurable]
  rw [hint]
  haveI : IsProbabilityMeasure (stdG (Fin dh ⊕ Fin dh)) := by unfold stdG; infer_instance
  haveI : IsProbabilityMeasure (stdG (Fin 2 × Fin dh)) := by unfold stdG; infer_instance
  have hHi : Integrable H ((stdG (Fin dh ⊕ Fin dh)).prod (stdG (Fin 2 × Fin dh))) :=
    Integrable.of_bound hHc.aestronglyMeasurable (B * B) (Eventually.of_forall fun z => by
      rw [Real.norm_eq_abs, hH]
      simp only
      rw [abs_mul]
      exact mul_le_mul (hb1 _ _) (hb2 _ _) (abs_nonneg _) ((abs_nonneg _).trans (hb1 0 0)))
  rw [integral_prod_symm _ hHi]
  refine integral_congr_ae (Eventually.of_forall fun κ => ?_)
  show ∫ p, H (p, κ) ∂(stdG (Fin dh ⊕ Fin dh)) = _
  have hsplit : MeasurePreserving (MeasurableEquiv.sumPiEquivProdPi (fun _ : Fin dh ⊕ Fin dh => ℝ))
      (stdG (Fin dh ⊕ Fin dh)) ((stdPi dh).prod (stdPi dh)) :=
    measurePreserving_sumPiEquivProdPi (X := fun _ : Fin dh ⊕ Fin dh => ℝ) (fun _ => gaussianReal 0 1)
  have hHk : Continuous fun y : (Fin dh → ℝ) × (Fin dh → ℝ) => G1 y.1 κ * G2 y.2 κ :=
    Continuous.mul (h1.comp (continuous_fst.prodMk continuous_const)) (h2.comp (continuous_snd.prodMk continuous_const))
  have e1 : ∫ p, H (p, κ) ∂(stdG (Fin dh ⊕ Fin dh))
      = ∫ y, G1 y.1 κ * G2 y.2 κ ∂((stdPi dh).prod (stdPi dh)) := by
    rw [← hsplit.map_eq, integral_map hsplit.measurable.aemeasurable hHk.aestronglyMeasurable]
    rfl
  rw [e1]
  exact integral_prod_mul (fun a => G1 a κ) (fun b => G2 b κ)

end Pair

section Main

variable {g dh : ℕ}

/-- The coordinates of a flat group block: the queries of heads a and b, and the shared keys. -/
def gqSel (h0 a b : Fin g) : (Fin dh ⊕ Fin dh) ⊕ (Fin 2 × Fin dh) → Fin (6 * (g * dh))
  | .inl (.inl c) => finProdFinEquiv ((1 : Fin 6), chG a c)
  | .inl (.inr c) => finProdFinEquiv ((1 : Fin 6), chG b c)
  | .inr (k, c) => finProdFinEquiv (if k = 0 then (2 : Fin 6) else 3, chG h0 c)

lemma gqSel_injective (h0 a b : Fin g) (hab : a ≠ b) : Function.Injective (gqSel (dh := dh) h0 a b) := by
  intro x y h
  rcases x with (c | c) | ⟨k, c⟩ <;> rcases y with (c' | c') | ⟨k', c'⟩ <;>
    simp only [gqSel, EmbeddingLike.apply_eq_iff_eq, Prod.mk.injEq] at h
  · rw [h.2.2]
  · exact absurd h.2.1 hab
  · exact absurd h.1 (by split_ifs <;> decide)
  · exact absurd h.2.1 (Ne.symm hab)
  · rw [h.2.2]
  · exact absurd h.1 (by split_ifs <;> decide)
  · exact absurd h.1 (by split_ifs <;> decide)
  · exact absurd h.1 (by split_ifs <;> decide)
  · obtain ⟨h1, -, h2⟩ := h
    have : k = k' := by
      fin_cases k <;> fin_cases k' <;> simp_all
    rw [this, h2]

lemma gqHead_flat (τ : ℝ) (h0 a b : Fin g) (ξ : Fin (6 * (g * dh)) → ℝ) :
    blockFlat (gqHead dh τ h0 a) ξ
      = headStat dh τ (fun c => ξ (gqSel h0 a b (.inl (.inl c)))) (fun i => ξ (gqSel h0 a b (.inr i))) := rfl

lemma gqHead_flat' (τ : ℝ) (h0 a b : Fin g) (ξ : Fin (6 * (g * dh)) → ℝ) :
    blockFlat (gqHead dh τ h0 b) ξ
      = headStat dh τ (fun c => ξ (gqSel h0 a b (.inl (.inr c)))) (fun i => ξ (gqSel h0 a b (.inr i))) := rfl

lemma gq_int_single (τ : ℝ) (h0 a b : Fin g) (hab : a ≠ b) :
    ∫ ξ, blockFlat (gqHead dh τ h0 a) ξ ∂(stdPi (6 * (g * dh))) = ∫ κ, hq dh τ κ ∂(stdG (Fin 2 × Fin dh)) := by
  have h := int_pair_sel (gqSel h0 a b) (gqSel_injective h0 a b hab) (headStat dh τ) (fun _ _ => 1)
    (continuous_headStat τ) continuous_const (B := 1) (headStat_bound τ) (fun _ _ => by simp)
  haveI : IsProbabilityMeasure (stdPi dh) := by unfold stdPi; infer_instance
  have hp : (stdPi dh).real Set.univ = 1 := by simp [Measure.real]
  simp only [mul_one, integral_const, hp, smul_eq_mul] at h
  simp_rw [gqHead_flat τ h0 a b]
  exact h

lemma gq_int_single' (τ : ℝ) (h0 a b : Fin g) (hab : a ≠ b) :
    ∫ ξ, blockFlat (gqHead dh τ h0 b) ξ ∂(stdPi (6 * (g * dh))) = ∫ κ, hq dh τ κ ∂(stdG (Fin 2 × Fin dh)) := by
  have h := int_pair_sel (gqSel h0 a b) (gqSel_injective h0 a b hab) (fun _ _ => 1) (headStat dh τ)
    continuous_const (continuous_headStat τ) (B := 1) (fun _ _ => by simp) (headStat_bound τ)
  haveI : IsProbabilityMeasure (stdPi dh) := by unfold stdPi; infer_instance
  have hp : (stdPi dh).real Set.univ = 1 := by simp [Measure.real]
  simp only [one_mul, integral_const, hp, smul_eq_mul] at h
  simp_rw [gqHead_flat' τ h0 a b]
  exact h

lemma gq_int_pair (τ : ℝ) (h0 a b : Fin g) (hab : a ≠ b) :
    ∫ ξ, blockFlat (fun r => gqHead dh τ h0 a r * gqHead dh τ h0 b r) ξ ∂(stdPi (6 * (g * dh)))
      = ∫ κ, hq dh τ κ * hq dh τ κ ∂(stdG (Fin 2 × Fin dh)) :=
  int_pair_sel (gqSel h0 a b) (gqSel_injective h0 a b hab) (headStat dh τ) (headStat dh τ)
    (continuous_headStat τ) (continuous_headStat τ) (B := 1) (headStat_bound τ) (headStat_bound τ)

/-- **GQA witness for ANY group size g ≥ 2.** In the block program `attnWit (g dh)` read as grouped-query attention with
    g query heads per group (queries of head h = channels (h, ·) of row 1, shared keys = channels (h0, ·) of rows 2, 3):
    for any two heads a ≠ b of a group the head-pair statistic has a deterministic limit, and for τ ≠ 0 this limit is
    STRICTLY larger than the product of the single-head limits. -/
theorem gqaG_witness (hdh : 2 ≤ dh) (hg : 1 ≤ g) {τ : ℝ} (hτ : τ ≠ 0) (h0 a b : Fin g) (hab : a ≠ b) :
    (∀ ε : ℝ, 0 < ε → Tendsto (fun m => denseLaw (attnWit (g * dh) (by nlinarith)) m
      {Wd | ε ≤ |(∑ j, (gqHead dh τ h0 a (bvars (attnWit (g * dh) (by nlinarith)) m Wd 6 j)
            * gqHead dh τ h0 b (bvars (attnWit (g * dh) (by nlinarith)) m Wd 6 j))) / m
          - blockLimit (attnWit (g * dh) (by nlinarith)) 6 (fun r => gqHead dh τ h0 a r * gqHead dh τ h0 b r)|})
        atTop (𝓝 0)) ∧
    blockLimit (attnWit (g * dh) (by nlinarith)) 6 (gqHead dh τ h0 a)
      = blockLimit (attnWit (g * dh) (by nlinarith)) 6 (gqHead dh τ h0 b) ∧
    blockLimit (attnWit (g * dh) (by nlinarith)) 6 (gqHead dh τ h0 a)
        * blockLimit (attnWit (g * dh) (by nlinarith)) 6 (gqHead dh τ h0 b)
      < blockLimit (attnWit (g * dh) (by nlinarith)) 6 (fun r => gqHead dh τ h0 a r * gqHead dh τ h0 b r) := by
  have hgd : 2 ≤ g * dh := by nlinarith
  have hP : PLx (blockFlat (fun r => gqHead dh τ h0 a r * gqHead dh τ h0 b r)) :=
    (plx_gqHead τ h0 a).mul (plx_gqHead τ h0 b)
  refine ⟨fun ε hε => block_master_free (attnWit (g * dh) hgd) (attnWit_blockPL _ hgd) (attnWit_momentFree _ hgd) 6 _
    hP ε hε, ?_, ?_⟩
  · rw [attnWit_blockLimit _ hgd _ (plx_gqHead τ h0 a), attnWit_blockLimit _ hgd _ (plx_gqHead τ h0 b),
      gq_int_single τ h0 a b hab, gq_int_single' τ h0 a b hab]
  · rw [attnWit_blockLimit _ hgd _ (plx_gqHead τ h0 a), attnWit_blockLimit _ hgd _ (plx_gqHead τ h0 b),
      attnWit_blockLimit _ hgd _ hP, gq_int_single τ h0 a b hab, gq_int_single' τ h0 a b hab, gq_int_pair τ h0 a b hab,
      ← sq]
    exact hq_sq_gt τ hdh hτ

end Main

end TensorEngine.Blocks
