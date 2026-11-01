/- The head's stream bound derived from per-block hypotheses (an induction over the L blocks), replacing the assumed
   `StreamClaims` at the head of nGPT's stream.

   * `gronwall_discrete`: a_{l+1} ≤ (1 + c_l) a_l + b_l (c, b ≥ 0) gives a_m ≤ exp(Σ_{l<m} c_l) (a_0 + Σ_{l<m} b_l).
   * `streamClaims_of_blocks`: the stream's real change (amplitude a_l: the RMS change of the stream after l of the
     L ≤ KL N^d blocks) obeys the per-block recurrence, each block's propagated gain c_l ≤ Kc N^ce and own update
     b_l ≤ Kb N^be; the start a_0 is at most the head's input change outside prop; the head's real change, read as
     a change through the grown maps (the amplitude does not separate the init maps' part), is the stream's change
     at some block. With two exponent checks, decided by computation, d + ce ≤ 0 (the gains' coherent sum over depth
     is O(1)) and d + be ≤ eb (the blocks' own updates summed coherently are O(N^eb)), and the head's input change
     bounded below at eb (the embedding path's change attained), the head's `StreamClaims` follow.
   * `ngpt_sphere_bounds_blocks`: `ngpt_sphere_bounds` with the head's stream hypothesis replaced by these per-block
     hypotheses (d = depth, ce = be = depth^-1: the learned step's scale, the normalised branch's relative gain Θ(1),
     eb = 1).

   The near-identity condition Σ c_l = O(1) (d + ce ≤ 0) is the engine's own check: the residual's grown-map rule
   (`primitives.residual.GROWN_RESPONSE`) requires each block's grown-map action at most L^-1 relative to its incoming
   stream change, and the strict run fails otherwise. This file does not derive `hcheck_c` from that run's require:
   it decides the same inequality again on nGPT's exponents (depth · depth^-1 = 1). The lower bound on the embedding
   path's change (`hhead_low`) is a nondegeneracy claim the rule-level propagation does not provide. -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.RuleCheck.ConcreteNgpt

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 4000000

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

/-- **Discrete Grönwall.** -/
theorem gronwall_discrete (a c b : ℕ → ℝ) (n : ℕ) (hc : ∀ l, 0 ≤ c l) (hb : ∀ l, 0 ≤ b l) (ha : 0 ≤ a 0)
    (h : ∀ l < n, a (l + 1) ≤ (1 + c l) * a l + b l) :
    ∀ m ≤ n, a m ≤ Real.exp (∑ l ∈ Finset.range m, c l) * (a 0 + ∑ l ∈ Finset.range m, b l) := by
  intro m
  induction m with
  | zero => intro _; simp
  | succ m ih =>
    intro hm
    have ih' := ih (by omega)
    have hB : 0 ≤ a 0 + ∑ l ∈ Finset.range m, b l := add_nonneg ha (Finset.sum_nonneg fun l _ => hb l)
    have hE : 0 ≤ Real.exp (∑ l ∈ Finset.range m, c l) := (Real.exp_pos _).le
    have hS1 : 1 ≤ Real.exp (∑ l ∈ Finset.range (m + 1), c l) :=
      Real.one_le_exp (Finset.sum_nonneg fun l _ => hc l)
    rw [Finset.sum_range_succ, Finset.sum_range_succ, Real.exp_add]
    rw [Finset.sum_range_succ, Real.exp_add] at hS1
    have h1 : (1 + c m) * a m ≤ Real.exp (c m) * (Real.exp (∑ l ∈ Finset.range m, c l) *
        (a 0 + ∑ l ∈ Finset.range m, b l)) := by
      calc (1 + c m) * a m ≤ (1 + c m) * (Real.exp (∑ l ∈ Finset.range m, c l) *
            (a 0 + ∑ l ∈ Finset.range m, b l)) := mul_le_mul_of_nonneg_left ih' (by linarith [hc m])
        _ ≤ _ := mul_le_mul_of_nonneg_right (by linarith [Real.add_one_le_exp (c m)]) (mul_nonneg hE hB)
    have h2 : b m ≤ Real.exp (∑ l ∈ Finset.range m, c l) * Real.exp (c m) * b m :=
      le_mul_of_one_le_left (hb m) hS1
    calc a (m + 1) ≤ (1 + c m) * a m + b m := h m (by omega)
      _ ≤ _ := by nlinarith [h1, h2]

/-- An exponent check `e ≤ g` (componentwise, decided) gives N^val e ≤ N^val g along rays (r ≥ 0, N ≥ 1). -/
theorem rpow_le_of_le_check (hr : ∀ a, 0 ≤ r a) {e g : Exp} (h : e.le g = true) {N : ℝ} (hN : 1 ≤ N) :
    N ^ val A r e ≤ N ^ val A r g :=
  Real.rpow_le_rpow_of_exponent_le hN (val_mono A r hr ((le_true_iff e g).mp h))

/-- **The head's stream bound from the blocks.** The stream's real RMS change a N l after l of the Lb N ≤ KL N^d
    blocks obeys the per-block recurrence a_{l+1} ≤ (1 + c_l) a_l + b_l, with the propagated gain c_l ≤ Kc N^ce and
    the block's own update b_l ≤ Kb N^be; its start a_0 is at most the head's input change outside prop (the channels
    a stream merges into prop_grown), and the head output's real change, read in prop_grown (none in prop), is the
    stream's change at some block. Given the depth-sum checks d + ce ≤ 0 and d + be ≤ eb (decided by computation) and
    the head's input change bounded below at eb, the head satisfies `StreamClaims`, with the stream's change bounded
    by a constant times the input's.
    The head's prop entry is ASSUMED zero (`hzero`), not derived: the one amplitude a_l does not separate the change
    through the blocks' init maps from the change through their grown maps, so it cannot show the former absent or
    bound it in prop; that needs a two-amplitude recurrence (one per channel, the init maps' part feeding the grown
    maps' part). For the same reason the theorem does not apply when the head's input carries a prop change: `ha0`
    and `hhead_low` read only its other channels. -/
theorem streamClaims_of_blocks (hr : ∀ a, 0 ≤ r a) {qx qy : ChangeQ} {d ce be eb : Exp}
    (hcheck_c : (d.add ce).le one = true) (hcheck_b : (d.add be).le eb = true)
    (Lb : ℝ → ℕ) (a c b : ℝ → ℕ → ℝ) (KL Kc Kb K0 : ℝ) (hKL : 0 ≤ KL) (hKc : 0 ≤ Kc) (hKb : 0 ≤ Kb)
    (hL : ∀ N : ℝ, 1 ≤ N → (Lb N : ℝ) ≤ KL * N ^ val A r d)
    (hc : ∀ N : ℝ, 1 ≤ N → ∀ l, 0 ≤ c N l ∧ c N l ≤ Kc * N ^ val A r ce)
    (hb : ∀ N : ℝ, 1 ≤ N → ∀ l, 0 ≤ b N l ∧ b N l ≤ Kb * N ^ val A r be)
    (ha : ∀ N : ℝ, 1 ≤ N → ∀ l, 0 ≤ a N l)
    (ha0 : ∀ N : ℝ, 1 ≤ N → a N 0 ^ 2 ≤ K0 * (qx.2.2.2.2 N + qx.2.1 N + qx.2.2.1 N))
    (hstep : ∀ N : ℝ, 1 ≤ N → ∀ l < Lb N, a N (l + 1) ≤ (1 + c N l) * a N l + b N l)
    (hhead : ∀ N : ℝ, 1 ≤ N → ∃ l ≤ Lb N, qy.2.2.2.2 N ≤ a N l ^ 2)
    (hhead_low : Lower A r (fun N => qx.2.2.2.2 N + qx.2.1 N + qx.2.2.1 N) eb)
    (hfwd : ∀ N : ℝ, 1 ≤ N → qy.1 N = qx.1 N)
    (hn : (∀ c, Nonneg (chq qx c)) ∧ Nonneg qy.2.2.2.2)
    (hzero : ∀ N : ℝ, 1 ≤ N → qy.2.1 N = 0 ∧ qy.2.2.1 N = 0 ∧ qy.2.2.2.1 N = 0) :
    StreamClaims A r qx qy := by
  obtain ⟨cl, hcl, hlow⟩ := hhead_low
  set E := Real.exp (KL * Kc) with hEdef
  refine ⟨qx, 2 * E ^ 2 * (max K0 0 + (KL * Kb) ^ 2 / cl), hfwd, fun _ _ _ => le_refl _,
    ⟨hn.1, fun N hN => (hzero N hN).2.2.ge, hn.2⟩, fun N hN => ⟨(hzero N hN).1, (hzero N hN).2.1⟩,
    fun N hN => ?_, fun N hN => ?_⟩
  · rw [(hzero N hN).2.2]
    have hcl0 : 0 ≤ (KL * Kb) ^ 2 / cl := div_nonneg (sq_nonneg _) hcl.le
    exact mul_nonneg (mul_nonneg (by positivity) (add_nonneg (le_max_right _ _) hcl0)) (hn.1 2 N hN)
  have hN0 : 0 < N := by linarith
  obtain ⟨l, hl, hqy⟩ := hhead N hN
  set X := qx.2.2.2.2 N + qx.2.1 N + qx.2.2.1 N with hX
  have hX0 : 0 ≤ X := by
    have h0 : 0 ≤ qx.2.1 N := hn.1 0 N hN
    have h1 : 0 ≤ qx.2.2.1 N := hn.1 1 N hN
    have h3 : 0 ≤ qx.2.2.2.2 N := hn.1 3 N hN
    linarith
  -- the sums over the blocks
  have hcsum : ∑ i ∈ Finset.range l, c N i ≤ KL * Kc := by
    calc ∑ i ∈ Finset.range l, c N i ≤ ∑ i ∈ Finset.range (Lb N), c N i :=
          Finset.sum_le_sum_of_subset_of_nonneg (Finset.range_subset_range.mpr hl) fun i _ _ => (hc N hN i).1
      _ ≤ ∑ i ∈ Finset.range (Lb N), Kc * N ^ val A r ce := Finset.sum_le_sum fun i _ => (hc N hN i).2
      _ = (Lb N : ℝ) * (Kc * N ^ val A r ce) := by simp
      _ ≤ KL * N ^ val A r d * (Kc * N ^ val A r ce) :=
          mul_le_mul_of_nonneg_right (hL N hN) (mul_nonneg hKc (Real.rpow_nonneg hN0.le _))
      _ = KL * Kc * N ^ val A r (d.add ce) := by rw [val_add, Real.rpow_add hN0]; ring
      _ ≤ KL * Kc * N ^ val A r one := mul_le_mul_of_nonneg_left (rpow_le_of_le_check hr hcheck_c hN)
          (mul_nonneg hKL hKc)
      _ = KL * Kc := by simp
  have hbsum : ∑ i ∈ Finset.range l, b N i ≤ KL * Kb * N ^ val A r eb := by
    calc ∑ i ∈ Finset.range l, b N i ≤ ∑ i ∈ Finset.range (Lb N), b N i :=
          Finset.sum_le_sum_of_subset_of_nonneg (Finset.range_subset_range.mpr hl) fun i _ _ => (hb N hN i).1
      _ ≤ ∑ i ∈ Finset.range (Lb N), Kb * N ^ val A r be := Finset.sum_le_sum fun i _ => (hb N hN i).2
      _ = (Lb N : ℝ) * (Kb * N ^ val A r be) := by simp
      _ ≤ KL * N ^ val A r d * (Kb * N ^ val A r be) :=
          mul_le_mul_of_nonneg_right (hL N hN) (mul_nonneg hKb (Real.rpow_nonneg hN0.le _))
      _ = KL * Kb * N ^ val A r (d.add be) := by rw [val_add, Real.rpow_add hN0]; ring
      _ ≤ KL * Kb * N ^ val A r eb := mul_le_mul_of_nonneg_left (rpow_le_of_le_check hr hcheck_b hN)
          (mul_nonneg hKL hKb)
  -- the induction over the blocks
  have hg := gronwall_discrete (a N) (c N) (b N) (Lb N) (fun i => (hc N hN i).1) (fun i => (hb N hN i).1)
    (ha N hN 0) (hstep N hN) l hl
  set Y := KL * Kb * N ^ val A r eb with hY
  have hY0 : 0 ≤ Y := mul_nonneg (mul_nonneg hKL hKb) (Real.rpow_nonneg hN0.le _)
  have hal : a N l ≤ E * (a N 0 + Y) := by
    calc a N l ≤ _ := hg
      _ ≤ E * (a N 0 + Y) := mul_le_mul (Real.exp_le_exp.mpr hcsum) (by linarith)
          (add_nonneg (ha N hN 0) (Finset.sum_nonneg fun i _ => (hb N hN i).1)) (Real.exp_pos _).le
  have hE0 : 0 ≤ E := (Real.exp_pos _).le
  have hsq : a N l ^ 2 ≤ 2 * E ^ 2 * (a N 0 ^ 2 + Y ^ 2) := by
    have h0 := ha N hN l
    have h1 : a N l ^ 2 ≤ (E * (a N 0 + Y)) ^ 2 := pow_le_pow_left₀ h0 hal 2
    nlinarith [sq_nonneg (a N 0 - Y), h1]
  -- Y² is at most the input change, by its lower bound
  have hY2 : Y ^ 2 ≤ (KL * Kb) ^ 2 / cl * X := by
    have hpow : (N ^ val A r eb) ^ 2 = N ^ (2 * val A r eb) := by
      rw [← Real.rpow_natCast, ← Real.rpow_mul hN0.le]; ring_nf
    have hlo := hlow N hN
    rw [hY, mul_pow, hpow, div_mul_eq_mul_div, le_div_iff₀ hcl]
    nlinarith [sq_nonneg (KL * Kb), hlo]
  have hK0 : a N 0 ^ 2 ≤ max K0 0 * X :=
    (ha0 N hN).trans (mul_le_mul_of_nonneg_right (le_max_left _ _) hX0)
  calc qy.2.2.2.2 N ≤ a N l ^ 2 := hqy
    _ ≤ 2 * E ^ 2 * (a N 0 ^ 2 + Y ^ 2) := hsq
    _ ≤ 2 * E ^ 2 * (max K0 0 * X + (KL * Kb) ^ 2 / cl * X) :=
        mul_le_mul_of_nonneg_left (add_le_add hK0 hY2) (by positivity)
    _ = 2 * E ^ 2 * (max K0 0 + (KL * Kb) ^ 2 / cl) * X := by ring

/-- **`ngpt_sphere_bounds` with the head's stream bound derived** from per-block hypotheses on nGPT's stream
    (`streamClaims_of_blocks`): the stream's RMS change a_l after l of the L ≤ KL N^depth blocks obeys
    a_{l+1} ≤ (1 + c_l) a_l + b_l with the propagated gain c_l ≤ Kc depth^-1 (the learned step's scale depth^-1
    times the normalised branch's Θ(1) relative gain) and the block's own update b_l ≤ Kb depth^-1; a_0 is at most
    the embedding norm's change outside prop; the head output's change, read in prop_grown, is the stream's at some
    block; the embedding norm's change
    is bounded below by a constant (`hhead_low`). The two depth-sum checks (depth · depth^-1 ≤ 1 for both) are decided
    by computation. Every other hypothesis is `ngpt_sphere_bounds`'s. It assumes the head's prop change zero
    (`hhead_zero`, with its shared and local ones) and leaves the input's prop change out of the stream's start
    (`ha0`): it does not cover the engine's nGPT prop value (depth^-1/2). -/
theorem ngpt_sphere_bounds_blocks (hr : ∀ a, 0 ≤ r a) (q : Nat → ChangeQ)
    (hx : ChangeR A r (q 0) (one, none, none, none, none)) (hxl : Lower A r (q 0).1 one)
    (hembed : LinearInitClaims A r (q 0) (q 1) one one one one one one [one])
    (hembed_low : LinearInitLower A r (q 0) (q 1) one one one)
    (hembed_norm : NormNoGainClaims (q 1) (q 2)) (hembed_norm_low : NormLower A r (q 2) one)
    -- the stream, block by block
    (Lb : ℝ → ℕ) (a c b : ℝ → ℕ → ℝ) (KL Kc Kb K0 : ℝ) (hKL : 0 ≤ KL) (hKc : 0 ≤ Kc) (hKb : 0 ≤ Kb)
    (hL : ∀ N : ℝ, 1 ≤ N → (Lb N : ℝ) ≤ KL * N ^ val A r (Ex.depth 1))
    (hc : ∀ N : ℝ, 1 ≤ N → ∀ l, 0 ≤ c N l ∧ c N l ≤ Kc * N ^ val A r (Ex.depth (-1)))
    (hb : ∀ N : ℝ, 1 ≤ N → ∀ l, 0 ≤ b N l ∧ b N l ≤ Kb * N ^ val A r (Ex.depth (-1)))
    (ha : ∀ N : ℝ, 1 ≤ N → ∀ l, 0 ≤ a N l)
    (ha0 : ∀ N : ℝ, 1 ≤ N → a N 0 ^ 2 ≤ K0 * ((q 2).2.2.2.2 N + (q 2).2.1 N + (q 2).2.2.1 N))
    (hstep : ∀ N : ℝ, 1 ≤ N → ∀ l < Lb N, a N (l + 1) ≤ (1 + c N l) * a N l + b N l)
    (hhead : ∀ N : ℝ, 1 ≤ N → ∃ l ≤ Lb N, (q 3).2.2.2.2 N ≤ a N l ^ 2)
    (hhead_low : Lower A r (fun N => (q 2).2.2.2.2 N + (q 2).2.1 N + (q 2).2.2.1 N) one)
    (hhead_fwd : ∀ N : ℝ, 1 ≤ N → (q 3).1 N = (q 2).1 N)
    (hhead_n : (∀ c, Nonneg (chq (q 2) c)) ∧ Nonneg (q 3).2.2.2.2)
    (hhead_zero : ∀ N : ℝ, 1 ≤ N → (q 3).2.1 N = 0 ∧ (q 3).2.2.1 N = 0 ∧ (q 3).2.2.2.1 N = 0)
    -- the rest as in `ngpt_sphere_bounds`
    (hW_q : LinearInitClaims A r (q 3) (q 4) (Ex.width (-1/2)) (Ex.width (-1)) (Ex.width (-1)) one
      (Ex.width 1) (Ex.width (1/2)) [Ex.width 1])
    (hW_q_low : LinearInitLower A r (q 3) (q 4) (Ex.width (-1/2)) one (Ex.width 1))
    (hW_k : LinearInitClaims A r (q 3) (q 5) (Ex.width (-1/2)) (Ex.width (-1)) (Ex.width (-1)) one
      (Ex.width 1) (Ex.width (1/2)) [Ex.width 1])
    (hW_k_low : LinearInitLower A r (q 3) (q 5) (Ex.width (-1/2)) one (Ex.width 1))
    (hW_v : LinearInitClaims A r (q 3) (q 6) (Ex.width (-1/2)) (Ex.width (-1)) (Ex.width (-1)) one
      (Ex.width 1) (Ex.width (1/2)) [Ex.width 1])
    (hq_norm : NormClaims A r (q 4) (q 7) one one) (hk_norm : NormClaims A r (q 5) (q 8) one one)
    (hscores : ContractClaims A r (q 7) (q 8) (q 9) one one one)
    (hprobs : SoftmaxClaims A r (q 9) (q 10) one)
    (hattn : AttendClaims A r (q 10) (q 6) (q 11) one one one)
    (hmerge : ReshapeClaims A r (q 11) (q 12))
    (hW_o : LinearInitClaims A r (q 12) (q 13) (Ex.width (-1/2)) (Ex.width (-1)) (Ex.width (-1)) one
      (Ex.width 1) (Ex.width (1/2)) [Ex.width 1])
    (hmerge_low : Lower A r (q 12).1 one)
    (hW_o_low : LinearInitLower A r (q 12) (q 13) (Ex.width (-1/2)) one (Ex.width 1))
    (hres_attn_norm : NormNoGainClaims (q 13) (q 14))
    (hres_attn : ResidualNormalizedClaims A r (q 3) (q 14) (q 15) one (Ex.depth (-1)) (Ex.depth (-1)) Deep.ods)
    (hW_up : LinearInitClaims A r (q 15) (q 16) (Ex.width (-1/2)) (Ex.width (-1)) (Ex.width (-1)) one
      (Ex.width 1) (Ex.width (1/2)) [Ex.width 1])
    (hact : LipschitzActClaims A r (q 16) (q 17)) (hact_low : Lower A r (q 17).1 one)
    (hW_down : LinearInitClaims A r (q 17) (q 18) (Ex.width (-1/2)) (Ex.width (-1)) (Ex.width (-1)) one
      (Ex.width 1) (Ex.width (1/2)) [Ex.width 1])
    (hW_down_low : LinearInitLower A r (q 17) (q 18) (Ex.width (-1/2)) one (Ex.width 1))
    (hres_mlp_norm : NormNoGainClaims (q 18) (q 19))
    (hres_mlp : ResidualNormalizedClaims A r (q 15) (q 19) (q 20) one (Ex.depth (-1)) (Ex.depth (-1)) Deep.ods)
    (hunembed : LinearInitClaims A r (q 20) (q 21) (Ex.width (-1)) (Ex.width (-1)) (Ex.width (-1)) one
      (Ex.width 1) (Ex.width 1) [Ex.width 1])
    (hlogit : GainClaims A r (q 21) (q 22) one one one) :
    ∀ i (hi : i < Ngpt.vals.length), ChangeR A r (q i) Ngpt.vals[i] :=
  ngpt_sphere_bounds hr q hx hxl hembed hembed_low hembed_norm hembed_norm_low
    (streamClaims_of_blocks hr (d := Ex.depth 1) (ce := Ex.depth (-1)) (be := Ex.depth (-1)) (eb := one)
      (by decide +kernel) (by decide +kernel) Lb a c b KL Kc Kb K0 hKL hKc hKb hL hc hb ha ha0 hstep hhead
      hhead_low hhead_fwd hhead_n hhead_zero)
    hW_q hW_q_low hW_k hW_k_low hW_v hq_norm hk_norm hscores hprobs hattn hmerge hW_o hmerge_low hW_o_low
    hres_attn_norm hres_attn hW_up hact hact_low hW_down hW_down_low hres_mlp_norm hres_mlp hunembed hlogit

end TensorEngine.Rules
