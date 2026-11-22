/- In the model of `prenorm_trained_half` (`PNNet`; families and the one-size inequality: `StreamGram.lean`), the
   independent reading of a depth-free own channel is unsafe when the own changes are coherent.
   * `half_unstable`: under HDEPTH's additive form `PNHDepthAdd`, if k² X_own is unbounded along the sizes, no constant
     bounds the stream change. `PNHDepth.toAdd`: under a pre-norm with O(1) forward gains and k² L = O(1), `PNHDepth`
     gives `PNHDepthAdd`;
   * `zero_last_half_unstable`: `half_unstable` on the class where the coherence is exact: second layers with, on E,
     W0 = 0, no grown part and a rank-one step -η σ τ_lᵀ whose amplitudes η k_B Σ_j τ_l,j relu(a_l)_j are at least
     κmin > 0. There prop = 0 (HDEPTH's content is not exercised) and every own change is a positive multiple of -σ.
     The rank-one step is a hypothesis on `PNNet`'s data: no backward pass is formalised.
   `Witness8.lean` has a Gaussian width-n member. The model evaluates each own change at the base stream (it drops ΔW
   times the relu's change through the moved stream): these are statements about the model, not the executed
   network. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.TrainedDeep.StreamGram
import TensorEngine.Proofs.TrainedDeep.ThmHalf

set_option linter.unusedSimpArgs false
set_option linter.unusedSectionVars false

open MeasureTheory ProbabilityTheory Finset

namespace TensorEngine.Rules.TrainedDeep

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
variable {d0 n m d3 : ℝ → ℕ} {M : PNNet Ω d0 n m d3} {Lb : ℝ → ℕ} {E : ∀ N, Set (Ω N)}

/-- **Under a pre-norm HDEPTH's two forms agree**: with the layers' gains on E (`Gs`, the blocks' step and grown gains
    O(1): uS ≤ 0), ε ≥ 0 and k² L = O(1), the prop channel's scaled diagonal is O(1) (`ms_db_prop_le`), so `PNHDepth`
    gives `PNHDepthAdd`. The alpha = 1/2 gains L (sA + tA + sB + tB) = O(1) are not used. -/
theorem PNHDepth.toAdd {uS : ℝ} {gE sE tE gA sA tA gB sB tB gO sO tO : ℝ → ℝ}
    (G : Gs M Lb E uS gE sE tE gA sA tA gB sB tB gO sO tO) (huS : uS ≤ 0) (heps : 0 ≤ M.eps)
    (hk : UB (fun N => M.kres N ^ 2 * (Lb N : ℝ)) 0) (h : PNHDepth M Lb E) : PNHDepthAdd M Lb E := by
  obtain ⟨κ, hκ, R, hR, hU, h⟩ := h
  have nB : ∀ N, 0 ≤ 36 * (gB N * (gA N + tA N)) := fun N =>
    mul_nonneg (by norm_num) (mul_nonneg (G.nB N).1 (add_nonneg (G.nA N).1 (G.nA N).2.2))
  have nP : ∀ N, 0 ≤ M.kres N ^ 2 * (Lb N : ℝ) * (36 * (gB N * (gA N + tA N))) := fun N =>
    mul_nonneg (mul_nonneg (sq_nonneg _) (Nat.cast_nonneg _)) (nB N)
  have uP : UB (fun N => M.kres N ^ 2 * (Lb N : ℝ) * (36 * (gB N * (gA N + tA N)))) 0 := by
    have hg := UB.const_mul 36 (by norm_num) (UB.mul G.uB.1 (UB.add G.uA.1 (G.uA.2.2.mono huS))
      (fun N _ => (G.nB N).1) (fun N _ => add_nonneg (G.nA N).1 (G.nA N).2.2))
    have := UB.mul hk hg (fun N _ => mul_nonneg (sq_nonneg _) (Nat.cast_nonneg _)) (fun N _ => by
      simpa using nB N)
    simpa using this
  refine ⟨fun N => κ * (M.kres N ^ 2 * (Lb N : ℝ) * (36 * (gB N * (gA N + tA N)))) + R N,
    fun N => add_nonneg (mul_nonneg hκ (nP N)) (hR N), UB.add (UB.const_mul κ hκ uP) hU, fun N hN j hj => ?_⟩
  refine (h N hN j hj).trans ?_
  have hsum : ∑ l ∈ range j, ∫ ω, (E N).indicator (fun ω => ms (n N) (M.db N ω l 2)) ω
      ≤ (Lb N : ℝ) * (36 * (gB N * (gA N + tA N))) := by
    have h1 : ∑ l ∈ range j, ∫ ω, (E N).indicator (fun ω => ms (n N) (M.db N ω l 2)) ω
        ≤ ∑ _l ∈ range j, 36 * (gB N * (gA N + tA N)) :=
      Finset.sum_le_sum fun l hl => integral_indicator_le (E N) _ _ (nB N) (fun ω => ms_nonneg _ _) fun ω hω =>
        M.ms_db_prop_le heps (G.gb N ω hω l (lt_of_lt_of_le (Finset.mem_range.1 hl) hj))
    rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul] at h1
    have h2 : (j : ℝ) ≤ Lb N := by exact_mod_cast hj
    exact h1.trans (mul_le_mul_of_nonneg_right h2 (nB N))
  have h3 := mul_le_mul_of_nonneg_left hsum (sq_nonneg (M.kres N))
  have h4 := mul_le_mul_of_nonneg_left h3 hκ
  linarith

/-- **Coherent own changes force the stream**: under HDEPTH's additive form, if the own changes' scaled off-diagonal
    cross sum k² X_own is unbounded along the sizes, no constant bounds E[1_E ms s_L] and E[1_E ms s_0] at every
    size. The unboundedness of k² X_own is a hypothesis. -/
theorem half_unstable (hp : ∀ N : ℝ, 1 ≤ N → PoolReg (E N) (Lb N) (M.propFam N))
    (ho : ∀ N : ℝ, 1 ≤ N → PoolReg (E N) (Lb N) (M.ownFam N))
    (hIL : ∀ N : ℝ, 1 ≤ N → Integrable ((E N).indicator fun ω => ms (n N) (M.ss N ω (Lb N))))
    (hI0 : ∀ N : ℝ, 1 ≤ N → Integrable ((E N).indicator fun ω => ms (n N) (M.ss N ω 0)))
    (hdepth : PNHDepthAdd M Lb E)
    (hgrow : ∀ B : ℝ, ∃ N : ℝ, 1 ≤ N ∧
      B ≤ M.kres N ^ 2 * poolX (E N) (Lb N) (M.ownFam N) (M.ownFam N)) :
    ¬ ∃ C : ℝ, ∀ N : ℝ, 1 ≤ N → EQT E (fun N ω => M.ss N ω (Lb N)) N ≤ C ∧ EQT E (fun N ω => M.ss N ω 0) N ≤ C := by
  rintro ⟨C, hC⟩
  obtain ⟨R, -, hRU, hR⟩ := hdepth
  obtain ⟨CR, -, hCR⟩ := hRU.bound0
  obtain ⟨N, hN, hB⟩ := hgrow (2 * (4 * C + CR) + 1)
  obtain ⟨h1, h2⟩ := stream_change_ge (hp N hN) (ho N hN) (hIL N hN) (hI0 N hN) (hR N hN (Lb N) le_rfl) le_rfl
  obtain ⟨hC1, hC2⟩ := hC N hN
  have hR' := hCR N hN
  simp only [EQT] at hC1 hC2
  linarith

/-- The zero-last-map class at one size: every block's second layer has W0 = 0, no grown part and step -η σ τ_lᵀ on E,
    with c_l = η k_B Σ_j τ_l,j relu(a_l + da_l,S)_j ≥ κmin > 0. Then the prop channel vanishes (regular, every prefix
    sum zero) and the own changes' pooled off-diagonal sum is at least κmin² E[1_E ms σ] L (L - 1). -/
theorem zero_last_pool {N : ℝ} {L : ℕ} (ho : PoolReg (E N) L (M.ownFam N)) {η κmin : ℝ}
    {σ : Ω N → Fin (n N) → ℝ} {τ : ℕ → Ω N → Fin (m N) → ℝ}
    (hσ : Integrable ((E N).indicator fun ω => ms (n N) (σ ω)))
    (hW : ∀ ω ∈ E N, ∀ l < L, ∀ i j, (M.Wb l).W0 N i j ω = 0)
    (hG : ∀ ω ∈ E N, ∀ l < L, ∀ i j, (M.Wb l).G N ω i j = 0)
    (hΔ : ∀ ω ∈ E N, ∀ l < L, ∀ i j, (M.Wb l).ΔW N ω i j = -η * σ ω i * τ l ω j) (hmin : 0 < κmin)
    (hc : ∀ ω ∈ E N, ∀ l < L,
      κmin ≤ η * (M.Wb l).kf N * ∑ j, τ l ω j * Ops.relu (M.a N ω l j + M.da N ω l 0 j)) :
    PoolReg (E N) L (M.propFam N) ∧
      (∀ j ≤ L, ∫ ω, (E N).indicator (fun ω => ms (n N) (fun i => ∑ l ∈ range j, M.db N ω l 2 i)) ω = 0) ∧
      κmin ^ 2 * (∫ ω, (E N).indicator (fun ω => ms (n N) (σ ω)) ω) * L * ((L : ℝ) - 1)
        ≤ poolX (E N) L (M.ownFam N) (M.ownFam N) := by
  have e : (fun ω => ms (n N) (fun i => -σ ω i)) = fun ω => ms (n N) (σ ω) := by
    funext ω
    have := ms_smul (n N) (-1) (σ ω)
    simp only [neg_one_mul] at this
    rw [this]
    ring
  have hσ' : Integrable ((E N).indicator fun ω => ms (n N) (fun i => -σ ω i)) := by rwa [e]
  have hpz : ∀ ω ∈ E N, ∀ l < L, M.propFam N l ω = fun _ => 0 := fun ω h l hl =>
    (M.own_of_zero_last (hW ω h l hl) (hG ω h l hl) (hΔ ω h l hl)).1
  have hX := pool_parallel (σ := fun ω i => -σ ω i)
    (c := fun l ω => η * (M.Wb l).kf N * ∑ j, τ l ω j * Ops.relu (M.a N ω l j + M.da N ω l 0 j)) ho hσ'
    (fun ω h l hl => (M.own_of_zero_last (hW ω h l hl) (hG ω h l hl) (hΔ ω h l hl)).2) hmin hc
  rw [e] at hX
  refine ⟨fun l hl i => ?_, fun j hj => ?_, hX⟩
  · have e0 : ((E N).indicator fun ω => M.propFam N l ω i) = fun _ => 0 := by
      funext ω
      by_cases h : ω ∈ E N
      · simp [Set.indicator_of_mem h, hpz ω h l hl]
      · simp [Set.indicator_of_notMem h]
    rw [e0]
    exact MemLp.zero
  · refine integral_eq_zero_of_ae (ae_of_all _ fun ω => ?_)
    by_cases h : ω ∈ E N
    · have e0 : (fun i => ∑ l ∈ range j, M.db N ω l 2 i) = fun _ => 0 := by
        funext i
        exact Finset.sum_eq_zero fun l hl => congrFun (hpz ω h l (by have := Finset.mem_range.1 hl; omega)) i
      simp [Set.indicator_of_mem h, e0, ms_zero']
    · simp [Set.indicator_of_notMem h]

/-- **`half_unstable` on the zero-last-map class**: a `PNNet` (any width, random first layers) whose blocks' second
    layers have, on E at every size, W0 = 0, no grown part and step -η σ τ_lᵀ with amplitudes c_l ≥ κmin > 0, with
    E[1_E ms σ] ≥ s0 > 0 and k² L ≥ k0² > 0 from N0 on and unbounded depth, has no uniform bound on E[1_E ms s_L] and
    E[1_E ms s_0]. HDEPTH holds with R = 0 (prop = 0); the rank-one step is a hypothesis. -/
theorem zero_last_half_unstable (ho : ∀ N : ℝ, 1 ≤ N → PoolReg (E N) (Lb N) (M.ownFam N))
    (hIL : ∀ N : ℝ, 1 ≤ N → Integrable ((E N).indicator fun ω => ms (n N) (M.ss N ω (Lb N))))
    (hI0 : ∀ N : ℝ, 1 ≤ N → Integrable ((E N).indicator fun ω => ms (n N) (M.ss N ω 0))) {η : ℝ → ℝ}
    {κmin s0 k0 N0 : ℝ} {σ : ∀ N, Ω N → Fin (n N) → ℝ} {τ : ∀ N, ℕ → Ω N → Fin (m N) → ℝ}
    (hσ : ∀ N : ℝ, 1 ≤ N → Integrable ((E N).indicator fun ω => ms (n N) (σ N ω)))
    (hs : ∀ N : ℝ, N0 ≤ N → s0 ≤ ∫ ω, (E N).indicator (fun ω => ms (n N) (σ N ω)) ω) (hs0 : 0 < s0)
    (hW : ∀ N : ℝ, 1 ≤ N → ∀ ω ∈ E N, ∀ l < Lb N, ∀ i j, (M.Wb l).W0 N i j ω = 0)
    (hG : ∀ N : ℝ, 1 ≤ N → ∀ ω ∈ E N, ∀ l < Lb N, ∀ i j, (M.Wb l).G N ω i j = 0)
    (hΔ : ∀ N : ℝ, 1 ≤ N → ∀ ω ∈ E N, ∀ l < Lb N, ∀ i j, (M.Wb l).ΔW N ω i j = -η N * σ N ω i * τ N l ω j)
    (hmin : 0 < κmin)
    (hc : ∀ N : ℝ, 1 ≤ N → ∀ ω ∈ E N, ∀ l < Lb N,
      κmin ≤ η N * (M.Wb l).kf N * ∑ j, τ N l ω j * Ops.relu (M.a N ω l j + M.da N ω l 0 j))
    (hk0 : 0 < k0) (hk : ∀ N : ℝ, N0 ≤ N → k0 ^ 2 ≤ M.kres N ^ 2 * Lb N)
    (hLb : ∀ B : ℝ, ∃ N : ℝ, 1 ≤ N ∧ N0 ≤ N ∧ B ≤ Lb N) :
    ¬ ∃ C : ℝ, ∀ N : ℝ, 1 ≤ N → EQT E (fun N ω => M.ss N ω (Lb N)) N ≤ C ∧ EQT E (fun N ω => M.ss N ω 0) N ≤ C := by
  have hz := fun N (hN : 1 ≤ N) =>
    zero_last_pool (ho N hN) (hσ N hN) (hW N hN) (hG N hN) (hΔ N hN) hmin (hc N hN)
  refine half_unstable (fun N hN => (hz N hN).1) ho hIL hI0
    ⟨fun _ => 0, fun _ => le_rfl, UB.const 0 le_rfl, fun N hN j hj => by rw [(hz N hN).2.1 j hj, mul_zero]⟩ fun B => ?_
  have hpos : 0 < k0 ^ 2 * κmin ^ 2 * s0 := by positivity
  obtain ⟨N, hN, hN0, hB⟩ := hLb (|B| / (k0 ^ 2 * κmin ^ 2 * s0) + 1)
  refine ⟨N, hN, ?_⟩
  have hX := (hz N hN).2.2
  have hL1 : |B| ≤ ((Lb N : ℝ) - 1) * (k0 ^ 2 * κmin ^ 2 * s0) := by
    have := mul_le_mul_of_nonneg_right hB hpos.le
    have e : (|B| / (k0 ^ 2 * κmin ^ 2 * s0) + 1) * (k0 ^ 2 * κmin ^ 2 * s0) = |B| + k0 ^ 2 * κmin ^ 2 * s0 := by
      field_simp
    linarith
  have hL0 : (0 : ℝ) ≤ (Lb N : ℝ) - 1 := by
    by_contra hlt
    rw [not_le] at hlt
    have := abs_nonneg B
    nlinarith
  have h1 : κmin ^ 2 * s0 * (Lb N * ((Lb N : ℝ) - 1)) ≤ poolX (E N) (Lb N) (M.ownFam N) (M.ownFam N) := by
    have : κmin ^ 2 * s0 * (Lb N * ((Lb N : ℝ) - 1))
        ≤ κmin ^ 2 * (∫ ω, (E N).indicator (fun ω => ms (n N) (σ N ω)) ω) * (Lb N * ((Lb N : ℝ) - 1)) :=
      mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left (hs N hN0) (sq_nonneg _))
        (mul_nonneg (Nat.cast_nonneg _) hL0)
    linarith
  have h2 := mul_le_mul_of_nonneg_left h1 (sq_nonneg (M.kres N))
  have h3 : k0 ^ 2 * (κmin ^ 2 * s0 * ((Lb N : ℝ) - 1)) ≤ M.kres N ^ 2 * Lb N * (κmin ^ 2 * s0 * ((Lb N : ℝ) - 1)) :=
    mul_le_mul_of_nonneg_right (hk N hN0) (by positivity)
  have := le_abs_self B
  nlinarith

end TensorEngine.Rules.TrainedDeep
