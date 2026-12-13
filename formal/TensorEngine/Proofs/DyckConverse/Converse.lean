import TensorEngine.Proofs.BorelFeedback.VarDim.DirectNecessity
import TensorEngine.Proofs.DyckConverse.Cut
import TensorEngine.Proofs.DyckConverse.Floors

open Filter MeasureTheory ProbabilityTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs VardimReal VardimReal.Forward Dyck

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M k r : ℕ}
variable (U : Usage C M) (T : Refocusing U k r)

/-- P479 Lemma 2c at every proper cut. Only the root matrix must be absent from the interior. -/
theorem vardim_stein_inner_variance
    (hr : ∀ j ∈ T.derive.chain.tail, U.skeleton.mat j ≠ U.skeleton.mat r)
    (u : ℕ) (hu : u ∈ T.derive.chain) (n : PosProfile C) :
    2 * (T.monomial U n)^2 / n.1 (U.skeleton.outputClass u) ≤
      Var[chainMean U T.chain k n; matsLaw M (Width n)] := by
  rw [mean_eq U n T]
  simpa only [zero_add, pow_one] using inner U n T hr u hu 0

private lemma unit_gain {m : ℕ} (hm : 0 < m) {b δ : ℝ} {p : ℕ}
    (hp : 1 ≤ 2 * δ * p) (h : (m : ℝ)^δ ≤ b) : 1 ≤ (b^2)^p / m := by
  have hm' : 1 ≤ (m : ℝ) := by exact_mod_cast hm
  rw [le_div_iff₀ (Nat.cast_pos.2 hm), one_mul, ← pow_mul]
  refine le_trans ?_ (pow_le_pow_left₀ (Real.rpow_nonneg (by positivity) _) h _)
  rw [← Real.rpow_mul_natCast (by positivity), Nat.cast_mul, Nat.cast_ofNat]
  exact (Real.rpow_one _).symm.le.trans (Real.rpow_le_rpow_of_exponent_le hm' (by linarith))

private lemma failure (s : List ℕ) (a : ℕ) (q : ℕ → ℕ) (c : C)
    (hc : (s ++ [a]).IsChain fun i j => i ∈ U.reads j)
    (hv : ∀ (δ : ℝ) (p : ℕ), 1 ≤ 2 * δ * p → ∀ n : PosProfile C, (n.1 c : ℝ)^δ ≤ T.monomial U n →
      1 ≤ Var[moment n (U.skeleton.outputClass a) (output U n (s ++ [a])) (q p); law M n]) :
    ChainAdmissible U (s ++ [a]) a ∧
    ∀ (δ : ℝ) (p : ℕ), 1 ≤ 2 * δ * p →
    (∀ n : PosProfile C, (n.1 c : ℝ)^δ ≤ T.monomial U n → ∀ L : ℝ,
      ENNReal.ofReal ((3/4)^2 / 9^((s ++ [a]).length * q p)) ≤
        law M n {W | 1/2 ≤ |chainPower U (s ++ [a]) a (q p) n W - L|}) ∧
    ∀ n : ℕ → PosProfile C, (∃ᶠ j in atTop, ((n j).1 c : ℝ)^δ ≤ T.monomial U (n j)) → ∀ L : ℕ → ℝ,
      ¬ Tendsto (fun j => law M (n j)
        {W | 1/2 ≤ |chainPower U (s ++ [a]) a (q p) (n j) W - L j|}) atTop (𝓝 0) := by
  have ho : (s ++ [a]).Pairwise (· < ·) :=
    List.isChain_iff_pairwise.1 (hc.imp fun i j h => (U.causal j i h).1)
  refine ⟨chain_admissible U _ _ hc ho.nodup, ?_⟩
  intro δ p hp
  let d := (s ++ [a]).length * q p
  have h (n : PosProfile C) (hn : (n.1 c : ℝ)^δ ≤ T.monomial U n) (L : ℝ) :
      ENNReal.ofReal ((3/4)^2 / 9^d) ≤ law M n {W | 1/2 ≤ |chainPower U (s ++ [a]) a (q p) n W - L|} := by
    rw [execution U _ _ _ _ hc]
    have hf := moment_poly n (output_poly U n (s ++ [a])) (U.skeleton.outputClass a) (q p)
    have hvar := hv δ p hp n hn
    erw [← variance_sub_const hf.memLp_two.aestronglyMeasurable L] at hvar
    refine hf.deviation L zero_lt_one ?_
    rw [one_pow]
    exact hvar.trans (variance_le_expectation_sq (hf.memLp_two.sub (memLp_const L)).aestronglyMeasurable)
  refine ⟨h, ?_⟩
  intro n hn L ht
  have hpos : 0 < ENNReal.ofReal ((3/4)^2 / 9^d) := by positivity
  obtain ⟨j,hj,hlt⟩ := (hn.and_eventually (ht.eventually (gt_mem_nhds hpos))).exists
  exact hlt.not_ge (h _ hj (L j))

/-- P479 Theorem 2b: the terminal power alone fails, even on a downstream read path with reuse. -/
theorem vardim_stein_downstream_converse
    (t : List ℕ) (a : ℕ) (hc : (k :: (t ++ [a])).IsChain fun i j => i ∈ U.reads j) :
    ChainAdmissible U ((T.chain ++ t) ++ [a]) a ∧
    ∀ (δ : ℝ) (p : ℕ), 1 ≤ 2 * δ * p →
    (∀ n : PosProfile C, (n.1 (U.skeleton.outputClass a) : ℝ)^δ ≤ T.monomial U n → ∀ L : ℝ,
      ENNReal.ofReal ((3/4)^2 / 9^(((T.chain ++ t) ++ [a]).length * p)) ≤
        matsLaw M (Width n) {W | 1/2 ≤ |chainPower U ((T.chain ++ t) ++ [a]) a p n W - L|}) ∧
    ∀ n : ℕ → PosProfile C, (∃ᶠ j in atTop,
      ((n j).1 (U.skeleton.outputClass a) : ℝ)^δ ≤ T.monomial U (n j)) → ∀ L : ℕ → ℝ,
      ¬ Tendsto (fun j => matsLaw M (Width (n j))
        {W | 1/2 ≤ |chainPower U ((T.chain ++ t) ++ [a]) a p (n j) W - L j|}) atTop (𝓝 0) := by
  have h : ((T.chain ++ t) ++ [a]).IsChain fun i j => i ∈ U.reads j := by
    simpa only [Refocusing.chain, List.append_assoc] using
      List.IsChain.append_overlap (l₁ := T.derive.chain) (l₂ := [k]) (l₃ := t ++ [a])
        (refocusing_chain_order U T).2.2 hc (by simp)
  refine failure U T (T.chain ++ t) a id (U.skeleton.outputClass a) h ?_
  intro δ p hp n hn
  have hpos : 0 < p := Nat.pos_of_ne_zero (by
    rintro rfl
    norm_num at hp)
  exact (unit_gain (n.2 _) hp hn).trans (downstream U n T t a p hpos hc)

/-- P479 Theorem 2: the closing power fails without a bound on any proper subtree. -/
theorem vardim_stein_moving_centre_converse :
    ChainAdmissible U T.chain k ∧
    ∀ (δ : ℝ) (p : ℕ), 1 ≤ 2 * δ * p →
    (∀ n : PosProfile C, (n.1 (U.skeleton.outputClass k) : ℝ)^δ ≤ T.monomial U n → ∀ L : ℝ,
      ENNReal.ofReal ((3/4)^2 / 9^(T.chain.length * (p+1))) ≤
        matsLaw M (Width n) {W | 1/2 ≤ |chainPower U T.chain k (p+1) n W - L|}) ∧
    ∀ n : ℕ → PosProfile C, (∃ᶠ j in atTop,
      ((n j).1 (U.skeleton.outputClass k) : ℝ)^δ ≤ T.monomial U (n j)) → ∀ L : ℕ → ℝ,
      ¬ Tendsto (fun j => matsLaw M (Width (n j))
        {W | 1/2 ≤ |chainPower U T.chain k (p+1) (n j) W - L j|}) atTop (𝓝 0) := by
  refine failure U T T.derive.chain k (· + 1) (U.skeleton.outputClass k)
    (refocusing_chain_order U T).2.2 ?_
  intro δ p hp n hn
  exact (unit_gain (n.2 _) hp hn).trans (closing U n T p)

/-- P479 Theorem 2c: any proper cut suffices, without comparing its width to the closing width. -/
theorem vardim_stein_inner_converse
    (hr : ∀ j ∈ T.derive.chain.tail, U.skeleton.mat j ≠ U.skeleton.mat r)
    (u : ℕ) (hu : u ∈ T.derive.chain) :
    ChainAdmissible U T.chain k ∧
    ∀ (δ : ℝ) (p : ℕ), 1 ≤ 2 * δ * p →
    (∀ n : PosProfile C, (n.1 (U.skeleton.outputClass u) : ℝ)^δ ≤ T.monomial U n → ∀ L : ℝ,
      ENNReal.ofReal ((3/4)^2 / 9^(T.chain.length * p)) ≤
        matsLaw M (Width n) {W | 1/2 ≤ |chainPower U T.chain k p n W - L|}) ∧
    ∀ n : ℕ → PosProfile C, (∃ᶠ j in atTop,
      ((n j).1 (U.skeleton.outputClass u) : ℝ)^δ ≤ T.monomial U (n j)) → ∀ L : ℕ → ℝ,
      ¬ Tendsto (fun j => matsLaw M (Width (n j))
        {W | 1/2 ≤ |chainPower U T.chain k p (n j) W - L j|}) atTop (𝓝 0) := by
  refine failure U T T.derive.chain k id (U.skeleton.outputClass u)
    (refocusing_chain_order U T).2.2 ?_
  intro δ p hp n hn
  cases p with
  | zero => norm_num at hp
  | succ p =>
    refine (unit_gain (n.2 _) hp hn).trans (le_trans ?_ (inner U n T hr u hu p))
    rw [← pow_mul, mul_comm 2, pow_mul]
    exact div_le_div_of_nonneg_right (le_mul_of_one_le_left (sq_nonneg _) (by norm_num)) (by positivity)

end TensorEngine.BorelFeedback.VarDim
