import TensorEngine.Proofs.BorelFeedback.VarDim.DirectNecessity
import TensorEngine.Proofs.BorelFeedback.VarDim.GaussianFourth
import TensorEngine.Proofs.DyckConverse.Walk

open Filter MeasureTheory ProbabilityTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M : ℕ}
variable (U : Usage C M 0)

namespace Dyck

lemma unit_gain {m : ℕ} (hm : 0 < m) {b δ : ℝ} {p : ℕ}
    (hp : 1 ≤ 2 * δ * p) (h : (m : ℝ)^δ ≤ b) : 1 ≤ (b^2)^p / m := by
  have hm' : 1 ≤ (m : ℝ) := by exact_mod_cast hm
  rw [le_div_iff₀ (Nat.cast_pos.2 hm), one_mul, ← pow_mul]
  refine le_trans ?_ (pow_le_pow_left₀ (Real.rpow_nonneg (by positivity) _) h _)
  rw [← Real.rpow_mul_natCast (by positivity), Nat.cast_mul, Nat.cast_ofNat]
  exact (Real.rpow_one _).symm.le.trans (Real.rpow_le_rpow_of_exponent_le hm' (by linarith))

lemma power_pos {δ : ℝ} {p : ℕ} (hp : 1 ≤ 2 * δ * p) : 0 < p :=
  Nat.pos_of_ne_zero (by
    rintro rfl
    norm_num at hp)

lemma floor_pos {m : ℕ} (hm : 0 < m) {b : ℝ} (hb : 0 < b) (p : ℕ) :
    0 < (b^2)^p / m :=
  div_pos (pow_pos (pow_pos hb 2) p) (Nat.cast_pos.2 hm)

/-- Any floor on the variance of the chain's power test forces a pointwise deviation at every centre. -/
lemma failure (s : List ℕ) (a : ℕ) (q : ℕ → ℕ) (R : ℕ → Prop) (floor : ℕ → PosProfile C → ℝ)
    (hc : (s ++ [a]).IsChain fun i j => i ∈ U.reads j)
    (hpos : ∀ p, R p → ∀ n, 0 < floor p n)
    (hv : ∀ p, R p → ∀ n : PosProfile C,
      floor p n ≤ Var[moment n (U.skeleton.outputClass a) (output U n (s ++ [a])) (q p); matsLaw M (Width n)]) :
    ChainAdmissible U (s ++ [a]) a ∧
    ∀ p, R p → ∀ (n : PosProfile C) (L : ℝ),
      ENNReal.ofReal ((3/4)^2 / 9^((s ++ [a]).length * q p)) ≤
        matsLaw M (Width n) {W | √(floor p n) / 2 ≤ |chainPower U (s ++ [a]) a (q p) n W - L|} := by
  have ho : (s ++ [a]).Pairwise (· < ·) :=
    List.isChain_iff_pairwise.1 (hc.imp fun i j h => (U.causal j i h).1)
  refine ⟨chain_admissible U _ _ hc ho.nodup, ?_⟩
  intro p hp n L
  rw [power_eq U n s a (q p) hc]
  have hf := moment_poly n (output_poly U n (s ++ [a])) (U.skeleton.outputClass a) (q p)
  have hvar : floor p n ≤ Var[moment n (U.skeleton.outputClass a) (output U n (s ++ [a])) (q p);
      stdG (Idx M (Width n))] := hv p hp n
  rw [← variance_sub_const hf.memLp_two.aestronglyMeasurable L] at hvar
  refine hf.deviation L (Real.sqrt_pos.2 (hpos p hp n)) ?_
  rw [Real.sq_sqrt (hpos p hp n).le]
  exact hvar.trans (variance_le_expectation_sq (hf.memLp_two.sub (memLp_const L)).aestronglyMeasurable)

/-- A unit floor turns the pointwise deviation into the half-tolerance obstruction along a schedule. -/
lemma tracking {g : ∀ n : PosProfile C, Draw M n → ℝ} {D : ℝ} (hD : 0 < D)
    {floor : PosProfile C → ℝ} {P : PosProfile C → Prop}
    (hpt : ∀ (n : PosProfile C) (L : ℝ),
      ENNReal.ofReal D ≤ matsLaw M (Width n) {W | √(floor n) / 2 ≤ |g n W - L|})
    (hfl : ∀ n, P n → 1 ≤ floor n) :
    (∀ n, P n → ∀ L : ℝ, ENNReal.ofReal D ≤ matsLaw M (Width n) {W | 1/2 ≤ |g n W - L|}) ∧
    ∀ n : ℕ → PosProfile C, (∃ᶠ j in atTop, P (n j)) → ∀ L : ℕ → ℝ,
      ¬ Tendsto (fun j => matsLaw M (Width (n j)) {W | 1/2 ≤ |g (n j) W - L j|}) atTop (𝓝 0) := by
  have h (n : PosProfile C) (hn : P n) (L : ℝ) :
      ENNReal.ofReal D ≤ matsLaw M (Width n) {W | 1/2 ≤ |g n W - L|} := by
    refine (hpt n L).trans (measure_mono fun W hW => ?_)
    have h1 : (1 : ℝ) ≤ √(floor n) := Real.one_le_sqrt.2 (hfl n hn)
    have hW' : √(floor n) / 2 ≤ |g n W - L| := hW
    show 1/2 ≤ |g n W - L|
    linarith
  refine ⟨h, ?_⟩
  intro n hn L ht
  have hpos : 0 < ENNReal.ofReal D := ENNReal.ofReal_pos.2 hD
  obtain ⟨j,hj,hlt⟩ := (hn.and_eventually (ht.eventually (gt_mem_nhds hpos))).exists
  exact hlt.not_ge (h _ hj (L j))

end Dyck

end TensorEngine.BorelFeedback.VarDim
