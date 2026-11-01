/- NON-VACUITY WITNESS for `deep_adam_bounds_derived_orth` on a GROWING depth ray (round 4): every hypothesis is
   discharged by an explicit instance (`deep_witness_bounds`), with the real objects of `WitDeepData.lean` (the attention
   row and the two residual stacks, on one probability space, L = ⌈N⌉ + 1 blocks per sublayer) tied to tensors 10 / 6 /
   11 (attention weights / values / output), 2 / 13 / 14 (first residual) and 14 / 18 / 19 (second residual), and the
   other tensors the zero-history static quantities of `WitStatic.lean` with the bundles' own forward identities.

   What this shows: the hypotheses (size laws as `SizeTheta`, exponents, the exact forward equalities, lower bounds,
   product bounds, the coherent / orthogonal depth-sum readings with the engine's `Deep.ods`) are satisfiable together
   on a growing depth ray. Zero training history: it does not show that a trained network meets the independence or
   orthogonality hypotheses. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.RuleBundles.Restate
import TensorEngine.Proofs.RuleBundles.WitDeepData
import TensorEngine.Proofs.RuleBundles.WitStatic

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option linter.unusedVariables false
set_option maxHeartbeats 8000000

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Bundles

open Exp Claims

/-- The forward scale of a linear op with no history on the deep ray: k s² n x. -/
noncomputable def dlin (σ k fi : Exp) (fx : ℝ → ℝ) : ℝ → ℝ :=
  fun N => pw dnA dnr k N * pw dnA dnr σ N * (N ^ val dnA dnr fi * fx N)

theorem dlin_nonneg (σ k fi : Exp) {fx : ℝ → ℝ} (h : Nonneg fx) : Nonneg (dlin σ k fi fx) := fun N hN => by
  have := h N hN
  have h1 := nonneg_pw (A := dnA) (r := dnr) σ N hN
  have h2 := nonneg_pw (A := dnA) (r := dnr) k N hN
  have h3 : 0 ≤ N ^ val dnA dnr fi := Real.rpow_nonneg (by linarith) _
  unfold dlin
  positivity

theorem dlin_width (fx : ℝ → ℝ) (N : ℝ) (hN : 1 ≤ N) :
    dlin (Deep.width (-1 / 2)) one (Deep.width 1) fx N = fx N := by
  have hN0 : (0 : ℝ) < N := by linarith
  have e : N ^ (2 * (((-1 / 2 : ℚ)) : ℝ)) * N ^ (((1 : ℚ)) : ℝ) = 1 := by
    rw [← Real.rpow_add hN0]; norm_num
  simp only [dlin, pw, val_dw, val_one, mul_zero, Real.rpow_zero, one_mul]
  rw [← mul_assoc, e, one_mul]

theorem dlin_one (fx : ℝ → ℝ) (N : ℝ) : dlin one one one fx N = fx N := by
  simp [dlin, pw]

/-! ### static forms of the real objects' quantities -/

theorem sum_fin_one {T : ℕ} (hT : T = 1) (g : Fin T → ℝ) : ∑ k, g k = g ⟨0, hT ▸ Nat.one_pos⟩ := by
  subst hT; simp

theorem dnAtt_qP : dnAtt.qP = st (fun _ => 1) := by
  have h0 : ∀ c : Fin 4, EQ dnΩ dnT (dnAtt.DP c) = fun _ => 0 := fun c => EQ_zero dnT
  have h1 : EQ dnΩ dnT dnAtt.P = fun _ => 1 := by
    funext N
    unfold EQ
    have : ∀ ω : dnΩ N, Ops.meanSquare (dnT N) (dnAtt.P N ω) = 1 := fun ω => by
      have e := ms_const_vec (dnT N) (by simp [dnT]) (1 / (dnT N : ℝ))
      simp only [dnAtt]
      rw [e]; simp [dnT]
    simp [this]
  show (EQ dnΩ dnT dnAtt.P, EQ dnΩ dnT (dnAtt.DP 0), EQ dnΩ dnT (dnAtt.DP 1), EQ dnΩ dnT (dnAtt.DP 2),
    EQ dnΩ dnT (dnAtt.DP 3)) = _
  rw [h0 0, h0 1, h0 2, h0 3, h1]; rfl

theorem EQK_dnAtt (N : ℝ) : EQK dnΩ dnT dnd dnAtt.V N = 1 := by
  have h := avgMs_integral (T := dnT N) (d := dnd N) (by simp [dnT]) Nat.one_pos
    (fun k j ω => dnAtt.V N ω k j) (fun _ => 1) (fun k j => MemLp.of_discrete)
    (fun k j => by
      show ∫ ω, (coin (Sum.inl (k, j)) ω) ^ 2 ∂(coins (dnI N)) = 1
      exact integral_coin_sq _)
  have e : (dnd N : ℝ) = 1 := by simp [dnd]
  show ∫ ω, avgMs (dnAtt.V N ω) = 1
  simpa [e] using h

theorem dnAtt_qV : dnAtt.qV = st (fun _ => 1) := by
  have h0 : ∀ c : Fin 4, EQK dnΩ dnT dnd (dnAtt.DV c) = fun _ => 0 := fun c => by
    funext N; simp [EQK, dnAtt, avgMs_zero]
  have h1 : EQK dnΩ dnT dnd dnAtt.V = fun _ => 1 := funext EQK_dnAtt
  show (EQK dnΩ dnT dnd dnAtt.V, EQK dnΩ dnT dnd (dnAtt.DV 0), EQK dnΩ dnT dnd (dnAtt.DV 1),
    EQK dnΩ dnT dnd (dnAtt.DV 2),
    EQK dnΩ dnT dnd (dnAtt.DV 3)) = _
  rw [h0 0, h0 1, h0 2, h0 3, h1]; rfl

theorem EQ_dnAtt_out (N : ℝ) : EQ dnΩ dnd dnAtt.out N = 1 := by
  have hT : dnT N = 1 := rfl
  have hd : dnd N = 1 := rfl
  have : ∀ ω : dnΩ N, Ops.meanSquare (dnd N) (dnAtt.out N ω) = 1 := fun ω => by
    have e : ∀ j, dnAtt.out N ω j = coin (Sum.inl (⟨0, by simp [dnT]⟩, j) : dnI N) ω := fun j => by
      simp only [AttendData.out, dnAtt, Ops.attend, Ops.sumFin_eq_sum]
      rw [sum_fin_one hT]
      simp [dnT]
    simp only [Ops.meanSquare_eq, e]
    rw [sum_fin_one hd, coin_sq]
    simp [dnd]
  unfold EQ
  simp [this]

theorem dnAtt_qZ : dnAtt.qZ = st (fun _ => 1) := by
  have h0 : ∀ c : Fin 4, EQ dnΩ dnd (dnAtt.chg c) = fun _ => 0 := fun c => by
    have e : dnAtt.chg c = fun _ _ _ => (0 : ℝ) := by
      funext N ω j; simp [AttendData.chg, dnAtt]
    rw [e]; exact EQ_zero dnd
  have h1 : EQ dnΩ dnd dnAtt.out = fun _ => 1 := funext EQ_dnAtt_out
  show (EQ dnΩ dnd dnAtt.out, EQ dnΩ dnd (dnAtt.chg 0), EQ dnΩ dnd (dnAtt.chg 1), EQ dnΩ dnd (dnAtt.chg 2),
    EQ dnΩ dnd (dnAtt.chg 3)) = _
  rw [h0 0, h0 1, h0 2, h0 3, h1]; rfl

theorem EQ_dnR1_X : EQ dnΩ dnn dnR1.X = fun _ => 1 := by
  funext N
  unfold EQ
  have : ∀ ω : dnΩ N, Ops.meanSquare (dnn N) (dnR1.X N ω) = 1 := fun ω => by
    have e := ms_const_vec (dnn N) (dnn_ne N) 1
    simpa [dnR1] using e
  simp [this]

theorem dnR1_qx : dnR1.qx = st (fun _ => 1) := by
  show (EQ dnΩ dnn dnR1.X, EQ dnΩ dnn (dnR1.DX 0), EQ dnΩ dnn (dnR1.DX 1), EQ dnΩ dnn (dnR1.DX 2),
    EQ dnΩ dnn (dnR1.DX 3)) = _
  have hz : ∀ c : Fin 4, EQ dnΩ dnn (dnR1.DX c) = fun _ => 0 := fun c => EQ_zero dnn
  rw [EQ_dnR1_X, hz 0, hz 1, hz 2, hz 3]; rfl

theorem EQL_zero (B : ∀ N, Fin (dnL N) → dnΩ N → Fin (dnn N) → ℝ) (hB : ∀ N l ω i, B N l ω i = 0) :
    EQL dnΩ dnn dnL B = fun _ => 0 := by
  funext N
  unfold EQL
  have : ∀ (l : Fin (dnL N)) (ω : dnΩ N), Ops.meanSquare (dnn N) (B N l ω) = 0 := fun l ω => by
    have : B N l ω = fun _ => 0 := funext fun i => hB N l ω i
    rw [this]; simp [Ops.meanSquare_eq]
  simp [this]

theorem EQL_coin (B : ∀ N, Fin (dnL N) → dnΩ N → Fin (dnn N) → ℝ) (idx : ∀ N, Fin (dnL N) → dnI N)
    (hB : ∀ N l ω i, B N l ω i = coin (idx N l) ω) : EQL dnΩ dnn dnL B = fun _ => 1 := by
  funext N
  unfold EQL
  have : ∀ (l : Fin (dnL N)), ∫ ω : dnΩ N, Ops.meanSquare (dnn N) (B N l ω) ∂(volume) = 1 := fun l => by
    have h : ∀ ω : dnΩ N, Ops.meanSquare (dnn N) (B N l ω) = coin (idx N l) ω ^ 2 := fun ω => by
      have : B N l ω = fun _ => coin (idx N l) ω := funext fun i => hB N l ω i
      rw [this]; exact ms_const_vec _ (dnn_ne N) _
    simp_rw [h]
    exact integral_coin_sq _
  have hL : (dnL N : ℝ) ≠ 0 := by exact_mod_cast (dnL_pos N).ne'
  simp only [this, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one]
  field_simp

theorem dnR1_qb : dnR1.qb = st (fun _ => 1) := by
  show (EQL dnΩ dnn dnL dnR1.B, EQL dnΩ dnn dnL (dnR1.DB 0), EQL dnΩ dnn dnL (dnR1.DB 1),
    EQL dnΩ dnn dnL (dnR1.DB 2),
    EQL dnΩ dnn dnL (dnR1.DB 3)) = _
  have hz : ∀ c : Fin 4, EQL dnΩ dnn dnL (dnR1.DB c) = fun _ => 0 := fun c => EQL_zero _ (fun N l ω i => rfl)
  rw [EQL_coin dnR1.B (fun _ l => Sum.inr (Sum.inl l)) (fun N l ω i => rfl), hz 0, hz 1, hz 2, hz 3]
  rfl

theorem dnR2_qb : dnR2.qb = st (fun _ => 1) := by
  show (EQL dnΩ dnn dnL dnR2.B, EQL dnΩ dnn dnL (dnR2.DB 0), EQL dnΩ dnn dnL (dnR2.DB 1),
    EQL dnΩ dnn dnL (dnR2.DB 2),
    EQL dnΩ dnn dnL (dnR2.DB 3)) = _
  have hz : ∀ c : Fin 4, EQL dnΩ dnn dnL (dnR2.DB c) = fun _ => 0 := fun c => EQL_zero _ (fun N l ω i => rfl)
  rw [EQL_coin dnR2.B (fun _ l => Sum.inr (Sum.inr l)) (fun N l ω i => rfl), hz 0, hz 1, hz 2, hz 3]
  rfl

theorem streamChg_zero {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] {n : ℝ → ℕ} (D : Fin 4 → ∀ N, Ω N → Fin (n N) → ℝ)
    (h : ∀ c N ω i, D c N ω i = 0) (c : Fin 4) : streamChg D c = fun _ _ _ => 0 := by
  match c with
  | 0 => rfl
  | 1 => rfl
  | 2 => funext N ω i; simp [streamChg, h]
  | 3 => funext N ω i; simp [streamChg, h]

theorem dnR1_qz : dnR1.qz = st (EQ dnΩ dnn dnR1.out) := by
  have h : ∀ c, EQ dnΩ dnn (streamChg dnR1.chg c) = fun _ => 0 := fun c => by
    rw [streamChg_zero _ dnR1_chg_zero]; exact EQ_zero dnn
  show (EQ dnΩ dnn dnR1.out, EQ dnΩ dnn (streamChg dnR1.chg 0), EQ dnΩ dnn (streamChg dnR1.chg 1),
    EQ dnΩ dnn (streamChg dnR1.chg 2),
    EQ dnΩ dnn (streamChg dnR1.chg 3)) = _
  rw [h 0, h 1, h 2, h 3]; rfl

theorem dnR2_chg_zero (c : Fin 4) (N : ℝ) (ω : dnΩ N) (i : Fin (dnn N)) : dnR2.chg c N ω i = 0 := by
  rw [ResData.chg_eq, dnR2_DX_zero]; simp [dnR2]

theorem dnR2_qz : dnR2.qz = st (EQ dnΩ dnn dnR2.out) := by
  have h : ∀ c, EQ dnΩ dnn (streamChg dnR2.chg c) = fun _ => 0 := fun c => by
    rw [streamChg_zero _ dnR2_chg_zero]; exact EQ_zero dnn
  show (EQ dnΩ dnn dnR2.out, EQ dnΩ dnn (streamChg dnR2.chg 0), EQ dnΩ dnn (streamChg dnR2.chg 1),
    EQ dnΩ dnn (streamChg dnR2.chg 2),
    EQ dnΩ dnn (streamChg dnR2.chg 3)) = _
  rw [h 0, h 1, h 2, h 3]; rfl

/-! ### the network's tensors (Deep.ops order) -/

def d1 : ℝ → ℝ := fun _ => 1
noncomputable def d4 : ℝ → ℝ := dlin (Deep.width (-1 / 2)) one (Deep.width 1) d1
noncomputable def d9 : ℝ → ℝ := fun N => pw dnA dnr one N * N ^ val dnA dnr one * d1 N * d1 N
noncomputable def d14 : ℝ → ℝ := EQ dnΩ dnn dnR1.out
noncomputable def d19 : ℝ → ℝ := EQ dnΩ dnn dnR2.out
noncomputable def d21 : ℝ → ℝ := dlin (Deep.width (-1)) one (Deep.width 1) d1

/-- The network's quantities. -/
noncomputable def dq : Nat → ChangeQ
  | 14 => st d14
  | 19 => st d19
  | 21 => st d21
  | 4 => st d4
  | 5 => st d4
  | 9 => st d9
  | 16 => st d1
  | 17 => st d1
  | 13 => st d1
  | 18 => st d1
  | _ => st d1

theorem d_nonneg_14 : Nonneg d14 := EQ_nonneg dnn dnR1.out
theorem d_nonneg_19 : Nonneg d19 := EQ_nonneg dnn dnR2.out
theorem d_nonneg_1 : Nonneg d1 := fun _ _ => zero_le_one
theorem d_nonneg_4 : Nonneg d4 := dlin_nonneg _ _ _ d_nonneg_1
theorem d_nonneg_9 : Nonneg d9 := fun N hN => by
  have h1 := nonneg_pw (A := dnA) (r := dnr) one N hN
  have h2 : 0 ≤ N ^ val dnA dnr one := Real.rpow_nonneg (by linarith) _
  show 0 ≤ pw dnA dnr one N * N ^ val dnA dnr one * d1 N * d1 N
  unfold d1; positivity

theorem upper_one_fn' : Upper dnA dnr (fun _ => (1 : ℝ)) one := ⟨1, fun N hN => by simp⟩

/-- **Every hypothesis of `deep_adam_bounds_derived_orth` holds for the witness, so its conclusion does.** -/
theorem deep_witness_bounds :
    ∀ i (hi : i < Deep.vals.length), ChangeR dnA dnr (dq i) Deep.vals[i] := by
  have e0 : dq 0 = st d1 := rfl
  have hx : ChangeR dnA dnr (dq 0) (one, none, none, none, none) :=
    ⟨⟨1, fun N hN => by simp [dq, st, d1]⟩, fun N hN => rfl, fun N hN => rfl, fun N hN => rfl, fun N hN => rfl⟩
  have hxl : Lower dnA dnr (dq 0).1 one := ⟨1, one_pos, fun N hN => by simp [dq, st, d1]⟩
  have hembed : LinearInitClaims dnA dnr (dq 0) (dq 1) one one one one one one [one] :=
    linearInit_static one one one one one one [one] d1 d1 d_nonneg_1 (fun N _ => by
      show d1 N = dlin one one one d1 N
      rw [dlin_one])
  have hembed_low : LinearInitLower dnA dnr (dq 0) (dq 1) one one one :=
    linearInitLower_static one one one d1 d1 (fun N _ => by
      show d1 N = dlin one one one d1 N
      rw [dlin_one])
  have hstream : StreamClaims dnA dnr (dq 1) (dq 2) := stream_static d1 d_nonneg_1
  have hln_attn : NormClaims dnA dnr (dq 2) (dq 3) one one :=
    norm_static one one d1 d1 d_nonneg_1 d_nonneg_1 (fun _ => 1) upper_one_fn' (fun _ _ => zero_le_one) 1
      (fun N _ => by simp [d1])
  have hln_attn_low : NormLower dnA dnr (dq 3) one :=
    normLower_static one d1 (fun _ => 1) 1 ⟨1, one_pos, fun N hN => by simp⟩ one_pos (fun N _ => by simp [d1])
  have hlin : ∀ (σ μ gr k fi pg : Exp) (gs : List Exp) (fx fy : ℝ → ℝ), Nonneg fx →
      (∀ N : ℝ, 1 ≤ N → fy N = pw dnA dnr k N * pw dnA dnr σ N * (N ^ val dnA dnr fi * fx N)) →
      LinearInitClaims dnA dnr (st fx) (st fy) σ μ gr k fi pg gs := fun σ μ gr k fi pg gs fx fy h e =>
    linearInit_static σ μ gr k fi pg gs fx fy h e
  have hW_q : LinearInitClaims dnA dnr (dq 3) (dq 4) (Deep.width (-1 / 2)) (Deep.width (-1)) (Deep.width (-1)) one
      (Deep.width 1) (Deep.width (1 / 2)) [Deep.width 1] := hlin _ _ _ _ _ _ _ d1 d4 d_nonneg_1 (fun N _ => rfl)
  have hW_q_low : LinearInitLower dnA dnr (dq 3) (dq 4) (Deep.width (-1 / 2)) one (Deep.width 1) :=
    linearInitLower_static _ _ _ d1 d4 (fun N _ => rfl)
  have hW_k : LinearInitClaims dnA dnr (dq 3) (dq 5) (Deep.width (-1 / 2)) (Deep.width (-1)) (Deep.width (-1)) one
      (Deep.width 1) (Deep.width (1 / 2)) [Deep.width 1] := hlin _ _ _ _ _ _ _ d1 d4 d_nonneg_1 (fun N _ => rfl)
  have hW_k_low : LinearInitLower dnA dnr (dq 3) (dq 5) (Deep.width (-1 / 2)) one (Deep.width 1) :=
    linearInitLower_static _ _ _ d1 d4 (fun N _ => rfl)
  have hW_v : LinearInitClaims dnA dnr (dq 3) (dq 6) (Deep.width (-1 / 2)) (Deep.width (-1)) (Deep.width (-1)) one
      (Deep.width 1) (Deep.width (1 / 2)) [Deep.width 1] :=
    hlin _ _ _ _ _ _ _ d1 d1 d_nonneg_1 (fun N hN => by
      show d1 N = dlin (Deep.width (-1 / 2)) one (Deep.width 1) d1 N
      rw [dlin_width _ N hN])
  have hq_norm : NormClaims dnA dnr (dq 4) (dq 7) one one :=
    norm_static one one d4 d1 d_nonneg_4 d_nonneg_1 (fun _ => 1) upper_one_fn' (fun _ _ => zero_le_one) 1
      (fun N _ => by simp [d1])
  have hk_norm : NormClaims dnA dnr (dq 5) (dq 8) one one :=
    norm_static one one d4 d1 d_nonneg_4 d_nonneg_1 (fun _ => 1) upper_one_fn' (fun _ _ => zero_le_one) 1
      (fun N _ => by simp [d1])
  have hscores : ContractClaims dnA dnr (dq 7) (dq 8) (dq 9) one one one :=
    contract_static one one one d1 d1 d9 d_nonneg_1 d_nonneg_1 (fun N _ => rfl) d_nonneg_9
  have hprobs : SoftmaxClaims dnA dnr (dq 9) (dq 10) one :=
    softmax_static one d9 d1 1 (fun N hN => by simp [d1])
  have hmerge : ReshapeClaims dnA dnr (dq 11) (dq 12) :=
    reshape_static d1 d1 1 d_nonneg_1 (fun N _ => by simp)
  have hW_o : LinearInitClaims dnA dnr (dq 12) (dq 13) (Deep.width (-1 / 2)) (Deep.width (-1)) (Deep.width (-1)) one
      (Deep.width 1) (Deep.width (1 / 2)) [Deep.width 1] :=
    hlin _ _ _ _ _ _ _ d1 d1 d_nonneg_1 (fun N hN => by
      show d1 N = dlin (Deep.width (-1 / 2)) one (Deep.width 1) d1 N
      rw [dlin_width _ N hN])
  have hln_mlp : NormClaims dnA dnr (dq 14) (dq 15) one one :=
    norm_static one one d14 d1 d_nonneg_14 d_nonneg_1 (fun _ => 1) upper_one_fn' (fun _ _ => zero_le_one) 1
      (fun N _ => by simp [d1])
  have hW_up : LinearInitClaims dnA dnr (dq 15) (dq 16) (Deep.width (-1 / 2)) (Deep.width (-1)) (Deep.width (-1)) one
      (Deep.width 1) (Deep.width (1 / 2)) [Deep.width 1] :=
    hlin _ _ _ _ _ _ _ d1 d1 d_nonneg_1 (fun N hN => by
      show d1 N = dlin (Deep.width (-1 / 2)) one (Deep.width 1) d1 N
      rw [dlin_width _ N hN])
  have hact : ReluClaims dnA dnr (dq 16) (dq 17) := relu_static d1 d1 1 d_nonneg_1 (fun N _ => by simp)
  have hW_down : LinearInitClaims dnA dnr (dq 17) (dq 18) (Deep.width (-1 / 2)) (Deep.width (-1)) (Deep.width (-1))
      one (Deep.width 1) (Deep.width (1 / 2)) [Deep.width 1] :=
    hlin _ _ _ _ _ _ _ d1 d1 d_nonneg_1 (fun N hN => by
      show d1 N = dlin (Deep.width (-1 / 2)) one (Deep.width 1) d1 N
      rw [dlin_width _ N hN])
  have hln_f : NormClaims dnA dnr (dq 19) (dq 20) one one :=
    norm_static one one d19 d1 d_nonneg_19 d_nonneg_1 (fun _ => 1) upper_one_fn' (fun _ _ => zero_le_one) 1
      (fun N _ => by simp [d1])
  have hunembed : LinearInitClaims dnA dnr (dq 20) (dq 21) (Deep.width (-1)) (Deep.width (-1)) (Deep.width (-1)) one
      (Deep.width 1) (Deep.width 1) [Deep.width 1] :=
    hlin _ _ _ _ _ _ _ d1 d21 d_nonneg_1 (fun N _ => rfl)
  have h10 : dq 10 = dnAttReal.D.qP := dnAtt_qP.symm
  have h6 : dq 6 = dnAttReal.D.qV := dnAtt_qV.symm
  have h11 : dq 11 = dnAttReal.D.qZ := dnAtt_qZ.symm
  have h2 : dq 2 = dnBase1.D.qx := dnR1_qx.symm
  have h13 : dq 13 = dnBase1.D.qb := dnR1_qb.symm
  have h14 : dq 14 = dnBase1.D.qz := dnR1_qz.symm
  have h14' : dq 14 = dnBase2.D.qx := dnR1_qz.symm
  have h18 : dq 18 = dnBase2.D.qb := dnR2_qb.symm
  have h19 : dq 19 = dnBase2.D.qz := dnR2_qz.symm
  exact (deep_adam_bounds_derived_orth dnr_nonneg dq hx hxl hembed hembed_low hstream hln_attn hln_attn_low hW_q
    hW_q_low hW_k hW_k_low hW_v hq_norm hk_norm hscores hprobs dnAttReal h10 h6 h11 hmerge hW_o dnBase1
    dnBase1_horth h2 h13 h14 hln_mlp hW_up hact hW_down dnBase2 dnBase2_horth h14' h18 h19 hln_f hunembed).2

end TensorEngine.Rules.Bundles
