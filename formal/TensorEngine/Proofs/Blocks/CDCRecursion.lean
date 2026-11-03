/- Input covariance of the square-block embedding, expressed in scalar CDC histories. -/
import TensorEngine.Proofs.Blocks.CDCMarginal
import TensorEngine.Proofs.Blocks.ClassZdot

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Blocks.CDC

open Programs Programs.GenX

variable {C : Type} [DecidableEq C] {D : ℕ} (S : Spec C D)

/-- One instruction's scaled input as a scalar function of its class history. -/
def inputTest {K : ℕ} (k : ℕ) (hk : k ≤ K) (r : Fin K → ℝ) : ℝ :=
  S.σ k * S.φ k 0 (fun t => if S.outputClass t = S.inputClass k then r (Fin.castLE hk t) else 0)

lemma inputTest_history {K : ℕ} (k : ℕ) (hk : k ≤ K) (u : Fin K → Fin D → ℝ) (b : Fin D) :
    inputTest S k hk (S.history (S.inputClass k) u b) =
      inpRows (S := S.blocks) k (fun t => u (Fin.castLE hk t)) b := by
  change S.σ k * S.φ k 0 _ = S.σ k * S.φ k 0 _
  congr 2
  funext t
  change (if S.outputClass t = S.inputClass k then
    (if S.outputClass t = S.inputClass k then u (Fin.castLE hk t) b else 0) else 0) =
      if S.outputClass t = S.inputClass k then u (Fin.castLE hk t) b else 0
  split_ifs <;> rfl

lemma inputTest_pl (hPL : BlockPL S.blocks) (hMF : BlockMomentFree S.blocks)
    {K : ℕ} (k : ℕ) (hk : k ≤ K) : PLx (inputTest S k hk) := by
  obtain ⟨L, p, h⟩ := plx_inpRows hPL hMF k hk (⟨0, S.hD⟩ : Fin D)
  have hp := pl_comp_lin h (fun v : Fin K → ℝ => fun q : Fin (K * D) => v (finProdFinEquiv.symm q).1)
    1 le_rfl rfl (fun u v => by
      simpa only [one_mul] using norm_sub_comp_le (fun q : Fin (K * D) => (finProdFinEquiv.symm q).1) u v)
  refine ⟨|L| * 1 ^ (p + 1), p, ?_⟩
  convert hp using 1
  funext r
  simp only [inputTest, inpRows, Spec.blocks, Blocks.Spec.mk', Spec.input, Spec.history,
    Equiv.symm_apply_apply]
  rfl

lemma embedded_input (hMF : BlockMomentFree S.blocks) {K k : ℕ} (hk : k < K)
    (a b : Fin D) (ha : a.val < S.blocks.outD k) (hb : b.val < S.blocks.inD k)
    {N : ℕ} (θ : GenX.ParG N) (u : Fin (K * (D * D)) → ℝ) :
    inpM (eσ S.blocks) (eφ S.blocks) θ (K * (D * D))
        (k * (D * D) + ((b : ℕ) + D * (a : ℕ))) u =
      (1 / Real.sqrt (S.size (S.source (S.mat k)))) *
        inputTest S k hk.le (S.history (S.inputClass k) (fun t => asmRow D u t) b) := by
  have he : k * (D * D) + ((b : ℕ) + D * (a : ℕ)) ≤ K * (D * D) := by
    have haD := a.isLt
    have hbD := b.isLt
    have hsub : (b : ℕ) + D * a < D * D := by
      calc (b : ℕ) + D * a < D + D * a := by omega
        _ = D * (a + 1) := by ring
        _ ≤ D * D := Nat.mul_le_mul_left D haD
    nlinarith
  rw [inpM, dif_pos he, eφ_block S.blocks k a b, if_pos ⟨ha, hb⟩, hMF k _ 0]
  have hrow : (fun t : Fin k => asmRow D (fun c => u (Fin.castLE he c)) t) =
      fun t : Fin k => asmRow D u t := by
    funext t
    exact asmRow_restrict he u (by
      have := t.isLt
      nlinarith [Nat.mul_pos S.hD S.hD])
  rw [hrow, inputTest_history]
  simp only [eσ, block_div S.hD k a b, inpRows]
  change S.σ k / Real.sqrt (S.size (S.source (S.mat k))) * S.blocks.Φ k 0 _ b = _
  simp only [Fin.coe_castLE]
  ring

/-- The scalar input second moment, including instruction scales. -/
def inputCov {K : ℕ} (k l : ℕ) (hk : k ≤ K) (hl : l ≤ K) : ℝ :=
  classLimit S K (S.inputClass k) (fun r => inputTest S k hk r * inputTest S l hl r)

lemma embedded_gram_channel (hMF : BlockMomentFree S.blocks) {K k l : ℕ} (hk : k < K) (hl : l < K)
    (a b c : Fin D) (ha : a.val < S.blocks.outD k) (hb : b.val < S.blocks.inD k)
    (hc : c.val < S.blocks.outD l) (hb' : b.val < S.blocks.inD l)
    (hmat : S.mat k = S.mat l) (hclass : S.inputClass k = S.inputClass l) :
    GenX.gramG (eMat S.blocks) (eTr S.blocks) (eσ S.blocks) (eφ S.blocks) (K * (D * D))
        (GenX.thetaStarG (eMat S.blocks) (eTr S.blocks) (eσ S.blocks) (eφ S.blocks) (eψ S.blocks)
          (K * (D * D)) (K * (D * D)))
        (k * (D * D) + ((b : ℕ) + D * (a : ℕ)))
        (l * (D * D) + ((b : ℕ) + D * (c : ℕ))) =
      (S.size (S.source (S.mat k)) : ℝ)⁻¹ * ∫ ξ,
        inputTest S k hk.le (S.history (S.inputClass k) (blockZ S.blocks K ξ) b) *
        inputTest S l hl.le (S.history (S.inputClass k) (blockZ S.blocks K ξ) b)
        ∂stdPi (K * (D * D)) := by
  unfold GenX.gramG
  simp_rw [embedded_input S hMF hk a b ha hb, embedded_input S hMF hl c b hc hb']
  have hn : 0 ≤ (S.size (S.source (S.mat k)) : ℝ) := Nat.cast_nonneg _
  rw [← hmat]
  have hs : (1 / Real.sqrt (S.size (S.source (S.mat k)))) ^ 2 =
      (S.size (S.source (S.mat k)) : ℝ)⁻¹ := by
    rw [one_div, inv_pow, Real.sq_sqrt hn]
  rw [← integral_const_mul]
  apply integral_congr_ae
  filter_upwards [] with ξ
  rw [← hs, ← hclass]
  change (1 / Real.sqrt (S.size (S.source (S.mat k))) *
      inputTest S k hk.le (S.history (S.inputClass k) (blockZ S.blocks K ξ) b)) *
    (1 / Real.sqrt (S.size (S.source (S.mat k))) *
      inputTest S l hl.le (S.history (S.inputClass k) (blockZ S.blocks K ξ) b)) = _
  ring

/-- The input Gram of every active square submatrix is the same scalar class covariance,
    divided by the source block dimension. This uses the proved channel marginal equality. -/
theorem embedded_gram (hPL : BlockPL S.blocks) (hMF : BlockMomentFree S.blocks)
    {K k l : ℕ} (hk : k < K) (hl : l < K)
    (a b c : Fin D) (ha : a.val < S.blocks.outD k) (hb : b.val < S.blocks.inD k)
    (hc : c.val < S.blocks.outD l) (hb' : b.val < S.blocks.inD l)
    (hmat : S.mat k = S.mat l) (htr : S.tr k = S.tr l) :
    GenX.gramG (eMat S.blocks) (eTr S.blocks) (eσ S.blocks) (eφ S.blocks) (K * (D * D))
        (GenX.thetaStarG (eMat S.blocks) (eTr S.blocks) (eσ S.blocks) (eφ S.blocks) (eψ S.blocks)
          (K * (D * D)) (K * (D * D)))
        (k * (D * D) + ((b : ℕ) + D * (a : ℕ)))
        (l * (D * D) + ((b : ℕ) + D * (c : ℕ))) =
      (S.size (S.source (S.mat k)) : ℝ)⁻¹ * inputCov S k l hk.le hl.le := by
  have hclass : S.inputClass k = S.inputClass l := by simp only [Spec.inputClass, hmat, htr]
  rw [embedded_gram_channel S hMF hk hl a b c ha hb hc hb' hmat hclass]
  have hbsize : b.val < S.size (S.inputClass k) := by
    simpa only [Blocks.Spec.inD, Spec.blocks, Blocks.Spec.mk', Spec.inputClass, apply_ite] using hb
  have hp := (inputTest_pl S hPL hMF k hk.le).mul (inputTest_pl S hPL hMF l hl.le)
  have hmarg := classLimit_of_channel hPL hMF K (S.inputClass k) ⟨b.val, hbsize⟩
    (fun r => inputTest S k hk.le r * inputTest S l hl.le r) hp
  have hcast : Fin.castLE (S.size_le (S.inputClass k)) (⟨b.val, hbsize⟩ : Fin (S.size (S.inputClass k))) = b :=
    Fin.ext rfl
  change _ = _ * classLimit S K (S.inputClass k) _
  rw [hmarg]
  simp only [blockLimit, channelTest, hcast]

#print axioms embedded_gram

end TensorEngine.Blocks.CDC
