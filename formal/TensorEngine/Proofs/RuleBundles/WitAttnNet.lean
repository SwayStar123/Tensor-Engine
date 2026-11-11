/- NON-VACUITY WITNESS for `attn_plain_adam_bounds` on a GROWING ray (round 4): every hypothesis of the theorem
   is discharged by an explicit instance, so the theorem's conclusion holds for it (`attn_witness_bounds`).

   The ray: axes "width" and "seq", both with rate 1 (T ~ N keys, widths ~ N). The attention row is the witness of
   `WitAttend.lean` (number of keys T = ⌈N⌉ + 1, uniform weights, Rademacher values, value dimension 1; keys = eff = ag
   = seq 1), tensors 5 (values), 7 (weights), 8 (output) are ITS quantities (`h5`, `h7`, `h8`). The other tensors are
   the zero-history static quantities `st f` (no change in any channel) with forward scales given by the bundles'
   own forward identities (linear: k s² n x; contract: k n a b; ...), the embedding input constant 1 and the norms'
   outputs 1. Every bundle then holds by the static lemmas of `WitStatic.lean`.

   What this shows: the hypotheses (size laws as `SizeTheta`, exponents, the exact forward equalities, the lower
   bounds, the product bounds) are jointly satisfiable on a growing ray. It is a zero-history witness: it does not
   show that a trained network meets the independence hypotheses, and its weights are independent of its values,
   so the attention claim's score-value covariance term is not exercised. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.RuleCheck.ConcreteAttn
import TensorEngine.Proofs.RuleBundles.WitAttend
import TensorEngine.Proofs.RuleBundles.WitStatic

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option linter.unusedVariables false
set_option maxHeartbeats 8000000

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Bundles

open Exp Claims

/-- The ray: axes "width" and "seq", rate 1. -/
abbrev anA : Finset String := {"width", "seq"}
def anr : String → ℝ := fun _ => 1

theorem anr_nonneg : ∀ a, 0 ≤ anr a := fun _ => zero_le_one

theorem val_aw (q : ℚ) : val anA anr (Attn.width q) = (q : ℝ) := by
  simp [val, anA, anr, Attn.width, Exp.get, Finset.sum_pair]

theorem val_as (q : ℚ) : val anA anr (Attn.seq q) = (q : ℝ) := by
  simp [val, anA, anr, Attn.seq, Exp.get, Finset.sum_pair]

/-- The forward scale of a linear op with no history: k s² n x, as the bundle states it. -/
noncomputable def linOut (σ k fi : Exp) (fx : ℝ → ℝ) : ℝ → ℝ :=
  fun N => pw anA anr k N * pw anA anr σ N * (N ^ val anA anr fi * fx N)

theorem linOut_nonneg (σ k fi : Exp) {fx : ℝ → ℝ} (h : Nonneg fx) : Nonneg (linOut σ k fi fx) := fun N hN => by
  have := h N hN
  have h1 := nonneg_pw (A := anA) (r := anr) σ N hN
  have h2 := nonneg_pw (A := anA) (r := anr) k N hN
  have h3 : 0 ≤ N ^ val anA anr fi := Real.rpow_nonneg (by linarith) _
  unfold linOut
  positivity

/-- The width layers with s² ~ width^-1 and fan-in width: the product s² n is 1. -/
theorem linOut_width (fx : ℝ → ℝ) (N : ℝ) (hN : 1 ≤ N) :
    linOut (Attn.width (-1 / 2)) one (Attn.width 1) fx N = fx N := by
  have hN0 : (0 : ℝ) < N := by linarith
  have e : N ^ (2 * (((-1 / 2 : ℚ)) : ℝ)) * N ^ (((1 : ℚ)) : ℝ) = 1 := by
    rw [← Real.rpow_add hN0]; norm_num
  simp only [linOut, pw, val_aw, val_one, mul_zero, Real.rpow_zero, one_mul]
  rw [← mul_assoc, e, one_mul]

theorem qP_static : atData.qP = st (EQ atΩ atT atData.P) := by
  have : ∀ c : Fin 4, EQ atΩ atT (atData.DP c) = fun _ => 0 := fun c => EQ_zero atT
  show (EQ atΩ atT atData.P, EQ atΩ atT (atData.DP 0), EQ atΩ atT (atData.DP 1), EQ atΩ atT (atData.DP 2),
    EQ atΩ atT (atData.DP 3)) = _
  rw [this 0, this 1, this 2, this 3]; rfl

theorem qV_static : atData.qV = st (EQK atΩ atT atd atData.V) := by
  have : ∀ c : Fin 4, EQK atΩ atT atd (atData.DV c) = fun _ => 0 := fun c => by
    funext N; simp [EQK, atData, avgMs_zero]
  show (EQK atΩ atT atd atData.V, EQK atΩ atT atd (atData.DV 0), EQK atΩ atT atd (atData.DV 1),
    EQK atΩ atT atd (atData.DV 2),
    EQK atΩ atT atd (atData.DV 3)) = _
  rw [this 0, this 1, this 2, this 3]; rfl

theorem qZ_static : atData.qZ = st (EQ atΩ atd atData.out) := by
  have : ∀ c : Fin 4, EQ atΩ atd (atData.chg c) = fun _ => 0 := fun c => by
    have e : atData.chg c = fun _ _ _ => (0 : ℝ) := by
      funext N ω j; simp [AttendData.chg, atData]
    rw [e]; exact EQ_zero atd
  show (EQ atΩ atd atData.out, EQ atΩ atd (atData.chg 0), EQ atΩ atd (atData.chg 1), EQ atΩ atd (atData.chg 2),
    EQ atΩ atd (atData.chg 3)) = _
  rw [this 0, this 1, this 2, this 3]; rfl

/-- E avgMs V = 1 (Rademacher values). -/
theorem EQK_atData (N : ℝ) : EQK atΩ atT atd atData.V N = 1 := by
  have h := avgMs_integral (T := atT N) (d := atd N) (atT_pos N) Nat.one_pos
    (fun k j ω => atData.V N ω k j) (fun _ => 1) (fun k j => MemLp.of_discrete)
    (fun k j => by
      show ∫ ω, (coin (k, j) ω) ^ 2 ∂(coins (atI N)) = 1
      exact integral_coin_sq _)
  have e : (atd N : ℝ) = 1 := by simp [atd]
  show ∫ ω, avgMs (atData.V N ω) = 1
  simpa [e] using h

/-- E ms P = 1/T² (uniform weights). -/
theorem EQ_atP (N : ℝ) : EQ atΩ atT atData.P N = 1 / (atT N : ℝ) ^ 2 := by
  have hT : (atT N : ℝ) ≠ 0 := by exact_mod_cast (atT_pos N).ne'
  unfold EQ
  have : ∀ ω : atΩ N, Ops.meanSquare (atT N) (atData.P N ω) = 1 / (atT N : ℝ) ^ 2 := fun ω => by
    simp only [Ops.meanSquare_eq, atData, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp
  simp [this]

theorem EQ_atZ_nonneg : Nonneg (EQ atΩ atd atData.out) := EQ_nonneg atd atData.out
def af0 : ℝ → ℝ := fun _ => 1
noncomputable def af1 : ℝ → ℝ := linOut one one one (fun _ => 1)
def af2 : ℝ → ℝ := fun _ => 1
noncomputable def af3 : ℝ → ℝ := linOut (Attn.width (-1 / 2)) one (Attn.width 1) (fun _ => 1)
noncomputable def af4 : ℝ → ℝ := linOut (Attn.width (-1 / 2)) one (Attn.width 1) (fun _ => 1)
noncomputable def af5 : ℝ → ℝ := EQK atΩ atT atd atData.V
noncomputable def af6 : ℝ → ℝ := fun N => pw anA anr one N * N ^ val anA anr one * af3 N * af4 N
noncomputable def af7 : ℝ → ℝ := EQ atΩ atT atData.P
noncomputable def af8 : ℝ → ℝ := EQ atΩ atd atData.out
noncomputable def af9 : ℝ → ℝ := EQ atΩ atd atData.out
noncomputable def af10 : ℝ → ℝ := linOut (Attn.width (-1 / 2)) one (Attn.width 1) (EQ atΩ atd atData.out)
noncomputable def af11 : ℝ → ℝ := fun N => af1 N + af10 N
def af12 : ℝ → ℝ := fun _ => 1
noncomputable def af13 : ℝ → ℝ := linOut (Attn.width (-1)) one (Attn.width 1) (fun _ => 1)

/-- The network's quantities. -/
noncomputable def aq : Nat → ChangeQ
  | 0 => st af0
  | 1 => st af1
  | 2 => st af2
  | 3 => st af3
  | 4 => st af4
  | 5 => st af5
  | 6 => st af6
  | 7 => st af7
  | 8 => st af8
  | 9 => st af9
  | 10 => st af10
  | 11 => st af11
  | 12 => st af12
  | 13 => st af13
  | _ => st (fun _ => 0)

theorem af_nonneg_1 : Nonneg af1 := linOut_nonneg _ _ _ (fun _ _ => zero_le_one)
theorem af_nonneg_3 : Nonneg af3 := linOut_nonneg _ _ _ (fun _ _ => zero_le_one)
theorem af_nonneg_4 : Nonneg af4 := linOut_nonneg _ _ _ (fun _ _ => zero_le_one)
theorem af_nonneg_6 : Nonneg af6 := fun N hN => by
  have h1 := nonneg_pw (A := anA) (r := anr) one N hN
  have h2 : 0 ≤ N ^ val anA anr one := Real.rpow_nonneg (by linarith) _
  have h3 := af_nonneg_3 N hN
  have h4 := af_nonneg_4 N hN
  show 0 ≤ pw anA anr one N * N ^ val anA anr one * af3 N * af4 N
  positivity
theorem af_nonneg_10 : Nonneg af10 := linOut_nonneg _ _ _ EQ_atZ_nonneg
theorem af_nonneg_11 : Nonneg af11 := fun N hN => add_nonneg (af_nonneg_1 N hN) (af_nonneg_10 N hN)

theorem aq5_tied : aq 5 = atData.qV := qV_static.symm
theorem aq7_tied : aq 7 = atData.qP := qP_static.symm
theorem aq8_tied : aq 8 = atData.qZ := qZ_static.symm

theorem upper_one_fn : Upper anA anr (fun _ => (1 : ℝ)) one := ⟨1, fun N hN => by simp⟩

/-- On the witness's ray, mean plus noise (its weights are independent of its values, `AttendReal`) bounds the output
    with the covariance term too. -/
private theorem attendOverlap_of_meanNoise {qw qv ql qz : ChangeQ} {keys eff e ag : Exp}
    (h : AttendClaims anA anr qw qv qz keys eff ag) (hl : Nonneg ql.1) :
    AttendOverlapClaims anA anr qw qv ql qz keys eff e ag := by
  obtain ⟨n, qm, G, Km, K, hn, hG, ⟨nw, nm, nv, nG, nch⟩, hz, hcommon, hF, hid⟩ := h
  refine ⟨n, qm, G, Km, |K|, hn, hG, ⟨nw, nm, nv, hl, nG, nch⟩, hz, hcommon, fun N hN => ?_,
    fun c N hN => (hid c N hN).trans ?_⟩
  · have hn2 : 0 ≤ n N ^ 2 * qw.1 N := mul_nonneg (sq_nonneg _) (nw N hN)
    have ha := mul_nonneg hn2 (nm N hN)
    have hb := mul_nonneg hn2 (mul_nonneg (mul_nonneg (nv N hN) (hl N hN))
      (Real.rpow_nonneg (by linarith : (0 : ℝ) ≤ N) (2 * val anA anr e)))
    have hc := mul_nonneg (mul_nonneg (count_nonneg hn N hN) (nw N hN)) (nv N hN)
    calc qz.1 N ≤ K * (n N ^ 2 * qw.1 N * qm N + n N * qw.1 N * qv.1 N) := hF N hN
      _ ≤ |K| * (n N ^ 2 * qw.1 N * qm N + n N * qw.1 N * qv.1 N) :=
        mul_le_mul_of_nonneg_right (le_abs_self K) (add_nonneg ha hc)
      _ ≤ _ := mul_le_mul_of_nonneg_left (by linarith) (abs_nonneg K)
  · exact mul_le_mul_of_nonneg_right (le_abs_self K) (mul_nonneg (nG N hN) (add_nonneg (add_nonneg
      (mul_nonneg ((nch c).1 N hN) (nv N hN)) (mul_nonneg (nw N hN) ((nch c).2 N hN)))
      (mul_nonneg ((nch c).1 N hN) ((nch c).2 N hN))))

/-- **Every hypothesis of `attn_plain_adam_bounds` holds for the witness, so its conclusion does.** -/
theorem attn_witness_bounds :
    ∀ i (hi : i < Attn.vals.length), ChangeR anA anr (aq i) Attn.vals[i] := by
  have hx : ChangeR anA anr (aq 0) (one, none, none, none, none) :=
    ⟨⟨1, fun N hN => by simp [aq, st, af0]⟩, fun N hN => rfl, fun N hN => rfl, fun N hN => rfl, fun N hN => rfl⟩
  have hxl : Lower anA anr (aq 0).1 one := ⟨1, one_pos, fun N hN => by simp [aq, st, af0]⟩
  have hembed : LinearInitClaims anA anr (aq 0) (aq 1) one one one one one one [one] :=
    linearInit_static one one one one one one [one] af0 af1 (fun _ _ => zero_le_one) (fun N _ => rfl)
  have hembed_low : LinearInitLower anA anr (aq 0) (aq 1) one one one :=
    linearInitLower_static one one one af0 af1 (fun N _ => rfl)
  have hln : NormClaims anA anr (aq 1) (aq 2) one one :=
    norm_static one one af1 af2 af_nonneg_1 (fun _ _ => zero_le_one) (fun _ => 1) upper_one_fn
      (fun _ _ => zero_le_one) 1 (fun N _ => by simp [af2])
  have hW_q : LinearInitClaims anA anr (aq 2) (aq 3) (Attn.width (-1 / 2)) (Attn.width (-1)) (Attn.width (-1)) one
      (Attn.width 1) (Attn.width (1 / 2)) [Attn.width 1] :=
    linearInit_static _ _ _ _ _ _ _ af2 af3 (fun _ _ => zero_le_one) (fun N _ => rfl)
  have hW_k : LinearInitClaims anA anr (aq 2) (aq 4) (Attn.width (-1 / 2)) (Attn.width (-1)) (Attn.width (-1)) one
      (Attn.width 1) (Attn.width (1 / 2)) [Attn.width 1] :=
    linearInit_static _ _ _ _ _ _ _ af2 af4 (fun _ _ => zero_le_one) (fun N _ => rfl)
  have hW_v : LinearInitClaims anA anr (aq 2) (aq 5) (Attn.width (-1 / 2)) (Attn.width (-1)) (Attn.width (-1)) one
      (Attn.width 1) (Attn.width (1 / 2)) [Attn.width 1] :=
    linearInit_static _ _ _ _ _ _ _ af2 af5 (fun _ _ => zero_le_one) (fun N hN => by
      show EQK atΩ atT atd atData.V N = linOut (Attn.width (-1 / 2)) one (Attn.width 1) (fun _ => 1) N
      rw [EQK_atData N, linOut_width _ N hN])
  have hscores : ContractClaims anA anr (aq 3) (aq 4) (aq 6) one one one :=
    contract_static one one one af3 af4 af6 af_nonneg_3 af_nonneg_4 (fun N _ => rfl) af_nonneg_6
  have hprobs : SoftmaxClaims anA anr (aq 6) (aq 7) (Attn.seq 1) :=
    softmax_static (Attn.seq 1) af6 af7 1 (fun N hN => by
      show EQ atΩ atT atData.P N * (N ^ val anA anr (Attn.seq 1)) ^ 2 ≤ 1
      rw [EQ_atP N, val_as]
      have hN0 : (0 : ℝ) < N := by linarith
      have hT : N ≤ (atT N : ℝ) := by
        simp only [atT]; push_cast
        have := Nat.le_ceil N
        linarith
      have hTp : (0 : ℝ) < atT N := by exact_mod_cast atT_pos N
      have e : N ^ (((1 : ℚ)) : ℝ) = N := by simp
      rw [e, one_div, inv_mul_le_iff₀ (by positivity)]
      nlinarith)
  have hmerge : ReshapeClaims anA anr (aq 8) (aq 9) :=
    reshape_static af8 af9 1 EQ_atZ_nonneg (fun N _ => by simp [af8, af9])
  have hW_o : LinearInitClaims anA anr (aq 9) (aq 10) (Attn.width (-1 / 2)) (Attn.width (-1)) (Attn.width (-1)) one
      (Attn.width 1) (Attn.width (1 / 2)) [Attn.width 1] :=
    linearInit_static _ _ _ _ _ _ _ af9 af10 EQ_atZ_nonneg (fun N _ => rfl)
  have hres : AddClaims anA anr (aq 1) (aq 10) (aq 11) :=
    add_static af1 af10 af11 1 af_nonneg_1 af_nonneg_10 (fun N _ => by simp [af11])
  have hres_low : ∃ c : ℝ, 0 < c ∧ ∀ N : ℝ, 1 ≤ N → c * (aq 1).1 N ≤ (aq 11).1 N :=
    ⟨1, one_pos, fun N hN => by
      show 1 * af1 N ≤ af11 N
      have := af_nonneg_10 N hN
      show 1 * af1 N ≤ af1 N + af10 N
      linarith⟩
  have hln_f : NormClaims anA anr (aq 11) (aq 12) one one :=
    norm_static one one af11 af12 af_nonneg_11 (fun _ _ => zero_le_one) (fun _ => 1) upper_one_fn
      (fun _ _ => zero_le_one) 1 (fun N _ => by simp [af12])
  have hunembed : LinearInitClaims anA anr (aq 12) (aq 13) (Attn.width (-1)) (Attn.width (-1)) (Attn.width (-1)) one
      (Attn.width 1) (Attn.width 1) [Attn.width 1] :=
    linearInit_static _ _ _ _ _ _ _ af12 af13 (fun _ _ => zero_le_one) (fun N _ => rfl)
  have hattn : AttendClaims anA anr (aq 7) (aq 5) (aq 8) (Attn.seq 1) (Attn.seq 1) (Attn.seq 1) := by
    rw [aq7_tied, aq5_tied, aq8_tied]
    exact (atWitnessG anA anr (by simpa using val_as 1)).claims
  exact attn_plain_adam_bounds anr_nonneg aq hx hxl hembed hembed_low hln hW_q hW_k hW_v hscores hprobs
    ((attendOverlap_of_meanNoise hattn hscores.nonneg).weaken_eff (by simp [val_as]))
    hmerge hW_o hres hres_low hln_f hunembed

end TensorEngine.Rules.Bundles
