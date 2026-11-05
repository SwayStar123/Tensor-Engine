/- The sign structure's diluted action `n²/P + n` (the engine's "sign" update gains, claims.SIGN_UPDATE_COHERENCE) from
   a coherence hypothesis, without Gaussianity. For one output row: if the entries W_j of the step's row are bounded
   by b, the pairs (x_j, W_j) are independent across the inputs j (the positions enter through the pairs' law), and
   each input coordinate is only weakly correlated with the entry it drives, (E x_j W_j)² ≤ (b²/P) E x_j² (P the
   effective number of positions: the engine's P_eff), then E (Σ_j W_j x_j)² ≤ b² (n + n²/P) E ms(x). The proof is the
   expansion of the square: the diagonal terms give n, the cross terms factor by independence and are bounded by
   (Σ_j |E W_j x_j|)² ≤ n Σ_j (E W_j x_j)². The Gaussian sign model of claims.SIGN_UPDATE_COHERENCE satisfies the
   hypothesis with b = 1 and P = (π/2) P_eff (`sign_stein_identity`); here the entries need only be bounded (Adam's
   bound `adam_step_bound`, Lion's ±1), not a sign of a Gaussian. NOT derived: that the hypotheses hold for a
   network trained by backpropagation (the independence across positions and the weak correlation are assumptions of
   the sign structure, as in the engine's "sign" reading). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.RuleCheck.PerOp4
import TensorEngine.Proofs.UpdateActions.Entries

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Actions

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

/-- **One row of the sign structure's action**: for entries W_j bounded by b (every draw), pairs (x_j, W_j)
    independent across j, x_j in L², and (E W_j x_j)² ≤ (b²/P) E x_j² for every j (P > 0):
    E (Σ_j W_j x_j)² ≤ b² (1 + n/P) Σ_j E x_j². -/
theorem integral_sq_sum_coherent {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)] {n : ℕ}
    (X W : Fin n → Ω → ℝ) {b P : ℝ} (hP : 0 < P)
    (hX : ∀ j, MemLp (X j) 2) (hWm : ∀ j, AEStronglyMeasurable (W j) volume) (hW : ∀ j ω, |W j ω| ≤ b)
    (hind : iIndepFun (fun j ω => (X j ω, W j ω)))
    (hcoh : ∀ j, (∫ ω, W j ω * X j ω) ^ 2 ≤ b ^ 2 / P * ∫ ω, X j ω ^ 2) :
    ∫ ω, (∑ j, W j ω * X j ω) ^ 2 ≤ b ^ 2 * (1 + n / P) * ∑ j, ∫ ω, X j ω ^ 2 := by
  set a : Fin n → Ω → ℝ := fun j ω => W j ω * X j ω with ha
  have hW2 : ∀ j ω, W j ω ^ 2 ≤ b ^ 2 := fun j ω => by
    calc W j ω ^ 2 = |W j ω| ^ 2 := (sq_abs _).symm
      _ ≤ b ^ 2 := pow_le_pow_left₀ (abs_nonneg _) (hW j ω) 2
  have haL2 : ∀ j, MemLp (a j) 2 := fun j => by
    have hm : AEStronglyMeasurable (a j) volume := (hWm j).mul (hX j).aestronglyMeasurable
    refine (memLp_two_iff_integrable_sq hm).2 ?_
    refine ((hX j).integrable_sq.const_mul (b ^ 2)).mono' (hm.pow 2) (Filter.Eventually.of_forall fun ω => ?_)
    rw [Real.norm_of_nonneg (sq_nonneg _)]
    calc a j ω ^ 2 = W j ω ^ 2 * X j ω ^ 2 := by simp [ha, mul_pow]
      _ ≤ b ^ 2 * X j ω ^ 2 := mul_le_mul_of_nonneg_right (hW2 j ω) (sq_nonneg _)
  have hindA : ∀ j j', j ≠ j' → IndepFun (a j) (a j') := fun j j' hjj' =>
    (hind.indepFun hjj').comp (φ := fun p : ℝ × ℝ => p.2 * p.1) (ψ := fun p : ℝ × ℝ => p.2 * p.1)
      (by fun_prop) (by fun_prop)
  have hint : ∀ j j', Integrable (fun ω => a j ω * a j' ω) := fun j j' => (haL2 j).integrable_mul (haL2 j')
  have e1 : ∫ ω, (∑ j, a j ω) ^ 2 = ∑ j, ∑ j', ∫ ω, a j ω * a j' ω := by
    simp_rw [sq, Finset.sum_mul_sum]
    rw [integral_finsetSum _ fun j _ => integrable_finsetSum _ fun j' _ => hint j j']
    exact Finset.sum_congr rfl fun j _ => integral_finsetSum _ fun j' _ => hint j j'
  -- each term: the diagonal at most b² E x² (plus the mean's square), the cross terms factor by independence
  have hterm : ∀ j j', ∫ ω, a j ω * a j' ω
      ≤ (if j = j' then b ^ 2 * ∫ ω, X j ω ^ 2 else 0) + |∫ ω, a j ω| * |∫ ω, a j' ω| := by
    intro j j'
    by_cases h : j = j'
    · subst h
      simp only [if_true]
      have : ∫ ω, a j ω * a j ω ≤ b ^ 2 * ∫ ω, X j ω ^ 2 := by
        rw [← integral_const_mul]
        refine integral_mono (hint j j) ((hX j).integrable_sq.const_mul _) fun ω => ?_
        calc a j ω * a j ω = W j ω ^ 2 * X j ω ^ 2 := by simp [ha]; ring
          _ ≤ b ^ 2 * X j ω ^ 2 := mul_le_mul_of_nonneg_right (hW2 j ω) (sq_nonneg _)
      have h2 : 0 ≤ |∫ ω, a j ω| * |∫ ω, a j ω| := mul_nonneg (abs_nonneg _) (abs_nonneg _)
      linarith
    · simp only [h, if_false, zero_add]
      rw [(hindA j j' h).integral_fun_mul_eq_mul_integral (haL2 j).aestronglyMeasurable
        (haL2 j').aestronglyMeasurable]
      calc (∫ ω, a j ω) * ∫ ω, a j' ω ≤ |(∫ ω, a j ω) * ∫ ω, a j' ω| := le_abs_self _
        _ = _ := abs_mul _ _
  have e2 : ∑ j, ∑ j', ∫ ω, a j ω * a j' ω
      ≤ b ^ 2 * (∑ j, ∫ ω, X j ω ^ 2) + (∑ j, |∫ ω, a j ω|) ^ 2 := by
    calc ∑ j, ∑ j', ∫ ω, a j ω * a j' ω
        ≤ ∑ j, ∑ j', ((if j = j' then b ^ 2 * ∫ ω, X j ω ^ 2 else 0) + |∫ ω, a j ω| * |∫ ω, a j' ω|) :=
          Finset.sum_le_sum fun j _ => Finset.sum_le_sum fun j' _ => hterm j j'
      _ = b ^ 2 * (∑ j, ∫ ω, X j ω ^ 2) + (∑ j, |∫ ω, a j ω|) ^ 2 := by
          have h1 : ∑ j, ∑ j', (if j = j' then b ^ 2 * ∫ ω, X j ω ^ 2 else (0 : ℝ))
              = b ^ 2 * ∑ j, ∫ ω, X j ω ^ 2 := by
            rw [Finset.mul_sum]
            exact Finset.sum_congr rfl fun j _ => by simp
          have h2 : ∑ j, ∑ j' : Fin n, |∫ ω, a j ω| * |∫ ω, a j' ω| = (∑ j, |∫ ω, a j ω|) ^ 2 := by
            rw [sq, Finset.sum_mul_sum]
          simp only [Finset.sum_add_distrib]
          linarith [h1, h2]
  have e3 : (∑ j, |∫ ω, a j ω|) ^ 2 ≤ n * ∑ j, (b ^ 2 / P * ∫ ω, X j ω ^ 2) := by
    calc (∑ j, |∫ ω, a j ω|) ^ 2 ≤ (Finset.univ : Finset (Fin n)).card * ∑ j, |∫ ω, a j ω| ^ 2 :=
          sq_sum_le_card_mul_sum_sq
      _ ≤ n * ∑ j, (b ^ 2 / P * ∫ ω, X j ω ^ 2) := by
          rw [Finset.card_univ, Fintype.card_fin]
          refine mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun j _ => ?_) (Nat.cast_nonneg _)
          rw [sq_abs]
          exact hcoh j
  have hsum : ∫ ω, (∑ j, W j ω * X j ω) ^ 2 = ∫ ω, (∑ j, a j ω) ^ 2 := rfl
  rw [hsum, e1]
  have hsc : (n : ℝ) * ∑ j, (b ^ 2 / P * ∫ ω, X j ω ^ 2) = b ^ 2 * (n / P) * ∑ j, ∫ ω, X j ω ^ 2 := by
    rw [← Finset.mul_sum]; ring
  calc ∑ j, ∑ j', ∫ ω, a j ω * a j' ω
      ≤ b ^ 2 * (∑ j, ∫ ω, X j ω ^ 2) + (∑ j, |∫ ω, a j ω|) ^ 2 := e2
    _ ≤ b ^ 2 * (∑ j, ∫ ω, X j ω ^ 2) + n * ∑ j, (b ^ 2 / P * ∫ ω, X j ω ^ 2) := by linarith [e3]
    _ = b ^ 2 * (1 + n / P) * ∑ j, ∫ ω, X j ω ^ 2 := by rw [hsc]; ring

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]

/-- **The sign structure's action on a vector, as expected mean squares**: E ms(k W V) ≤ k² b² (n + n²/P) E ms(V) when,
    for every output row i, the entries of the row are bounded by b, the pairs (V_j, W_ij) are independent across j,
    and (E W_ij V_j)² ≤ (b²/P) E V_j². -/
theorem EQ_linRV_coherent_le {m nn : ℝ → ℕ} (hm : ∀ N, 0 < m N) (hn : ∀ N, 0 < nn N) (kf : ℝ → ℝ)
    (W : ∀ N, Ω N → Fin (m N) → Fin (nn N) → ℝ) (V : ∀ N, Ω N → Fin (nn N) → ℝ) (b P : ℝ → ℝ) (N : ℝ)
    (hP : 0 < P N) (hV2 : ∀ j, MemLp (fun ω => V N ω j) 2)
    (hWm : ∀ i j, AEStronglyMeasurable (fun ω => W N ω i j) volume) (hW : ∀ i j ω, |W N ω i j| ≤ b N)
    (hind : ∀ i, iIndepFun (fun j ω => (V N ω j, W N ω i j)))
    (hcoh : ∀ i j, (∫ ω, W N ω i j * V N ω j) ^ 2 ≤ b N ^ 2 / P N * ∫ ω, V N ω j ^ 2) :
    EQ Ω m (linRV m nn kf W V) N ≤ kf N ^ 2 * (b N ^ 2 * ((nn N : ℝ) + (nn N : ℝ) ^ 2 / P N)) * EQ Ω nn V N := by
  have hm' : (0 : ℝ) < m N := by exact_mod_cast hm N
  have hn' : (0 : ℝ) < nn N := by exact_mod_cast hn N
  have hrow : ∀ i, ∫ ω, (∑ j, W N ω i j * V N ω j) ^ 2
      ≤ b N ^ 2 * (1 + nn N / P N) * ∑ j, ∫ ω, V N ω j ^ 2 := fun i =>
    integral_sq_sum_coherent (fun j ω => V N ω j) (fun j ω => W N ω i j) hP hV2 (fun j => hWm i j)
      (fun j ω => hW i j ω) (hind i) (hcoh i)
  -- the output entries are in L²
  have hY2 : ∀ i, MemLp (fun ω => linRV m nn kf W V N ω i) 2 := fun i => by
    have hprod : ∀ j, MemLp (fun ω => W N ω i j * V N ω j) 2 := fun j => by
      have hm0 : AEStronglyMeasurable (fun ω => W N ω i j * V N ω j) volume :=
        (hWm i j).mul (hV2 j).aestronglyMeasurable
      refine (memLp_two_iff_integrable_sq hm0).2 ?_
      refine ((hV2 j).integrable_sq.const_mul (b N ^ 2)).mono' (hm0.pow 2)
        (Filter.Eventually.of_forall fun ω => ?_)
      rw [Real.norm_of_nonneg (sq_nonneg _)]
      calc (W N ω i j * V N ω j) ^ 2 = W N ω i j ^ 2 * V N ω j ^ 2 := by ring
        _ ≤ b N ^ 2 * V N ω j ^ 2 := by
          refine mul_le_mul_of_nonneg_right ?_ (sq_nonneg _)
          calc W N ω i j ^ 2 = |W N ω i j| ^ 2 := (sq_abs _).symm
            _ ≤ b N ^ 2 := pow_le_pow_left₀ (abs_nonneg _) (hW i j ω) 2
    have hs := (memLp_finset_sum Finset.univ fun j _ => hprod j).mul_const (kf N)
    have he : (fun ω => linRV m nn kf W V N ω i) = fun ω => (∑ j, W N ω i j * V N ω j) * kf N := by
      funext ω; simp [linRV, Ops.linear_apply]
    rw [he]; exact hs
  rw [EQ_eq_sum m _ N hY2, EQ_eq_sum nn V N hV2]
  have hent : ∀ i, ∫ ω, (linRV m nn kf W V N ω i) ^ 2
      ≤ kf N ^ 2 * (b N ^ 2 * (1 + nn N / P N) * ∑ j, ∫ ω, V N ω j ^ 2) := fun i => by
    have e : ∫ ω, (linRV m nn kf W V N ω i) ^ 2 = kf N ^ 2 * ∫ ω, (∑ j, W N ω i j * V N ω j) ^ 2 := by
      rw [← integral_const_mul]
      refine integral_congr_ae (Filter.Eventually.of_forall fun ω => ?_)
      simp only [linRV, Ops.linear_apply]
      ring
    rw [e]
    exact mul_le_mul_of_nonneg_left (hrow i) (sq_nonneg _)
  rw [div_le_iff₀ hm']
  calc ∑ i, ∫ ω, (linRV m nn kf W V N ω i) ^ 2
      ≤ ∑ _i : Fin (m N), kf N ^ 2 * (b N ^ 2 * (1 + nn N / P N) * ∑ j, ∫ ω, V N ω j ^ 2) :=
        Finset.sum_le_sum fun i _ => hent i
    _ = kf N ^ 2 * (b N ^ 2 * ((nn N : ℝ) + (nn N : ℝ) ^ 2 / P N)) * ((∑ j, ∫ ω, V N ω j ^ 2) / nn N) * m N := by
        rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
        field_simp

/-- **The `actions` field with the sign structure's diluted gain** Gq = n²/P + n (the engine's "sign" update gains).
    Hypotheses: the step's entries are bounded by bμ and the grown part's by bG ≥ bμ (every draw); for the step on
    the input X, on the shared change DX 0, and for the grown part on each change DX c, the row-wise sign hypotheses
    of `integral_sq_sum_coherent`: the pairs (changed vector entry j, matrix entry (i, j)) are independent across j
    and (E W_ij V_j)² ≤ (b²/P) E V_j², with b = bμ for the step on X and bG otherwise. Model scales: bμ² ~ μ,
    bG² ~ gr, n²/P + n ~ the gains gs (`upperSum_sq_signGain`). Nothing is assumed about how the step depends on
    the other tensors beyond these (the entries' pairs are not required independent of the other rows or of the
    input's other entries); what is NOT derived is that the hypotheses hold for a trained network. -/
theorem actions_of_sign_coherent {m nn : ℝ → ℕ} (L : LinLayer Ω m nn) (X : ∀ N, Ω N → Fin (nn N) → ℝ)
    (DX : Fin 4 → ∀ N, Ω N → Fin (nn N) → ℝ) {μ gr : Exp} {gs : List Exp}
    (hm : ∀ N, 0 < m N) (hn : ∀ N, 0 < nn N)
    (hX2 : ∀ N j, MemLp (fun ω => X N ω j) 2) (hD2 : ∀ c N j, MemLp (fun ω => DX c N ω j) 2)
    (hW2 : ∀ N i j, MemLp (L.W0 N i j) 2)
    (hindD : ∀ c N i, IndepFun (fun ω j => L.W0 N i j ω) (fun ω j => DX c N ω j))
    (hΔm : ∀ N i j, AEStronglyMeasurable (fun ω => L.ΔW N ω i j) volume)
    (hGm : ∀ N i j, AEStronglyMeasurable (fun ω => L.G N ω i j) volume)
    (bμ bG P : ℝ → ℝ) (hbb : ∀ N : ℝ, bμ N ≤ bG N)
    (hΔb : ∀ N ω i j, |L.ΔW N ω i j| ≤ bμ N) (hGb : ∀ N ω i j, |L.G N ω i j| ≤ bG N)
    (hP : ∀ N : ℝ, 1 ≤ N → 0 < P N)
    (hindX : ∀ N i, iIndepFun (fun j ω => (X N ω j, L.ΔW N ω i j)))
    (hcohX : ∀ N i j, (∫ ω, L.ΔW N ω i j * X N ω j) ^ 2 ≤ bμ N ^ 2 / P N * ∫ ω, X N ω j ^ 2)
    (hindD0 : ∀ N i, iIndepFun (fun j ω => (DX 0 N ω j, L.ΔW N ω i j)))
    (hcohD0 : ∀ N i j, (∫ ω, L.ΔW N ω i j * DX 0 N ω j) ^ 2 ≤ bG N ^ 2 / P N * ∫ ω, DX 0 N ω j ^ 2)
    (hindG : ∀ c N i, iIndepFun (fun j ω => (DX c N ω j, L.G N ω i j)))
    (hcohG : ∀ c N i j, (∫ ω, L.G N ω i j * DX c N ω j) ^ 2 ≤ bG N ^ 2 / P N * ∫ ω, DX c N ω j ^ 2)
    (hmu : Upper A r (fun N => bμ N ^ 2) μ) (hgr : Upper A r (fun N => bG N ^ 2) gr)
    (hgs : UpperSum A r (fun N => (nn N : ℝ) ^ 2 / P N + nn N) gs) :
    ActionsField L A r X DX μ gr gs := by
  have sqb : ∀ (w b : ℝ), |w| ≤ b → w ^ 2 ≤ b ^ 2 := fun w b h => by
    calc w ^ 2 = |w| ^ 2 := (sq_abs _).symm
      _ ≤ b ^ 2 := pow_le_pow_left₀ (abs_nonneg _) h 2
  have hΔb' : ∀ N ω i j, |L.ΔW N ω i j| ≤ bG N := fun N ω i j => (hΔb N ω i j).trans (hbb N)
  have conv : ∀ (kk b P' n E : ℝ), kk * (b * (n + n ^ 2 / P')) * E = 1 * ((n ^ 2 / P' + n) * (kk * b * E)) :=
    fun kk b P' n E => by ring
  refine ⟨fun N => bμ N ^ 2, fun N => bG N ^ 2, fun N => (nn N : ℝ) ^ 2 / P N + nn N, 1, hmu, hgr, hgs, le_rfl,
    ⟨fun N _ => sq_nonneg _, fun N _ => sq_nonneg _, fun N hN => ?_⟩,
    msInt_linRV_of_opBound hm hn L.kf L.ΔW X hX2 hΔm (fun N => m N * nn N * bμ N ^ 2)
      (fun N ω => opBound_of_entries fun i j => sqb _ _ (hΔb N ω i j)),
    msInt_linRV_of_opBound hm hn L.kf L.ΔW (DX 0) (hD2 0) hΔm (fun N => m N * nn N * bG N ^ 2)
      (fun N ω => opBound_of_entries fun i j => sqb _ _ (hΔb' N ω i j)),
    fun c => msInt_linRV_of_opBound hm hn L.kf L.G (DX c) (hD2 c) hGm (fun N => m N * nn N * bG N ^ 2)
      (fun N ω => opBound_of_entries fun i j => sqb _ _ (hGb N ω i j)),
    fun c => msInt_linRV_init L.kf L.W0 (DX c) hW2 (hD2 c) (hindD c), ?_, ?_, ?_⟩
  · have := hP N hN
    positivity
  · intro N hN
    refine (EQ_linRV_coherent_le hm hn L.kf L.ΔW X bμ P N (hP N hN) (hX2 N) (hΔm N) (fun i j ω => hΔb N ω i j) (hindX N)
      (hcohX N)).trans (le_of_eq (conv _ _ _ _ _))
  · intro N hN
    refine (EQ_linRV_coherent_le hm hn L.kf L.ΔW (DX 0) bG P N (hP N hN) (hD2 0 N) (hΔm N) (fun i j ω => hΔb' N ω i j)
      (hindD0 N) (hcohD0 N)).trans (le_of_eq (conv _ _ _ _ _))
  · intro c N hN
    refine (EQ_linRV_coherent_le hm hn L.kf L.G (DX c) bG P N (hP N hN) (hD2 c N) (hGm N) (fun i j ω => hGb N ω i j)
      (hindG c N) (hcohG c N)).trans (le_of_eq (conv _ _ _ _ _))

/-- **The sign gains cover n²/P + n**: with P = N^positions and n = c N^fi, Gq = n²/P + n has the scale of the
    engine's "sign" update gains (`updateGains … "sign" …`: max(fan_in − positions/2, fan_in/2)); the fan-in is only
    required to be of order at most N^fi (`SizeUpper`). -/
theorem upperSum_sq_signGain {fi fo pos : Exp} {rk : Option RankSetting} {gs : List Exp} {nn : ℝ → ℕ}
    (hr : ∀ a, 0 ≤ r a) (hug : updateGains fi fo "sign" pos rk = pure gs) (hn : SizeUpper A r nn fi) {P : ℝ → ℝ}
    (hP : ∀ N : ℝ, 1 ≤ N → P N = N ^ val A r pos) :
    UpperSum A r (fun N => (nn N : ℝ) ^ 2 / P N + nn N) gs := by
  obtain ⟨cn, hcn, hn⟩ := hn
  refine updateGains_sign_sound hr fi fo pos rk gs {} {} (run_of_pure hug {}) _ (fun N => N ^ val A r fi) P
    (fun N _ => rfl) hP (max (cn ^ 2) cn) fun N hN => ?_
  have hP0 : 0 < P N := by rw [hP N hN]; exact Real.rpow_pos_of_pos (by linarith) _
  have hn0 : 0 ≤ N ^ val A r fi := Real.rpow_nonneg (by linarith) _
  refine le_trans (add_le_add (div_le_div_of_nonneg_right (pow_le_pow_left₀ (Nat.cast_nonneg _) (hn N hN) 2) hP0.le)
    (hn N hN)) ?_
  have e : (cn * N ^ val A r fi) ^ 2 / P N = cn ^ 2 * ((N ^ val A r fi) ^ 2 / P N) := by ring
  rw [e]
  have h1 : 0 ≤ (N ^ val A r fi) ^ 2 / P N := div_nonneg (sq_nonneg _) hP0.le
  have h2 : cn ^ 2 ≤ max (cn ^ 2) cn := le_max_left _ _
  have h3 : cn ≤ max (cn ^ 2) cn := le_max_right _ _
  nlinarith [mul_le_mul_of_nonneg_right h2 h1, mul_le_mul_of_nonneg_right h3 hn0]

end TensorEngine.Rules.Actions
