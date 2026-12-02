/- Head shares (`claims/head_scores.py`): shares of q, k, v and their changes at most β give the per-head conditions `HeadSup` of the trained attention block. -/
import Mathlib.Tactic.FinCases
import TensorEngine.Proofs.TrainedAttention.Quant2Basic
import TensorEngine.Proofs.TrainedAttention.QuantClaims

open Finset

namespace TensorEngine.HeadScores

open Rules Rules.TrainedAttn Ops

/-- Every head's share of q, k, v and of their changes (its squared norm over the head mean D·ms) is at most β. -/
structure ShareSup (β : ℝ) {V H D T : ℕ} (I : Inst V H D T) : Prop where
  hq : ∀ hd, headSq I.q hd ≤ β * D * meanSquare (H * D) I.q
  hk : ∀ s hd, headSq (I.k s) hd ≤ β * D * meanSquare (H * D) (I.k s)
  hv : ∀ s hd, headSq (I.v s) hd ≤ β * D * meanSquare (H * D) (I.v s)
  hdq : ∀ c hd, headSq (I.dq c) hd ≤ β * D * meanSquare (H * D) (I.dq c)
  hdk : ∀ c s hd, headSq (I.dk c s) hd ≤ β * D * meanSquare (H * D) (I.dk c s)
  hdv : ∀ c s hd, headSq (I.dv c s) hd ≤ β * D * meanSquare (H * D) (I.dv c s)

/-- **Shares at most β give the per-head conditions** of a realisation satisfying `Cond`, with the prefix's
    mean-square bounds. -/
theorem headSup_of_shares (A : Finset String) (r : String → ℝ) (p : Par) (V H D T : ℝ → ℕ) (N β : ℝ)
    (hNW : 0 < NW A r N) (I : Inst (V N) (H N) (D N) (T N)) (hC : Cond p N I) (hβ : 0 ≤ β)
    (hS : ShareSup β I) : HeadSup β (q3 A r p V H D) (q4 A r p V H D) (q5 A r p V H D) N I := by
  obtain ⟨-, -, hq, hk, hv⟩ := prefix_chain A r p V H D T N hNW I hC
  have f : ∀ (x : Fin (H N * D N) → ℝ) (B : ℝ) hd, headSq x hd ≤ β * D N * meanSquare (H N * D N) x →
      meanSquare (H N * D N) x ≤ B → headSq x hd ≤ β * D N * B := fun x B hd h1 h2 =>
    h1.trans (mul_le_mul_of_nonneg_left h2 (mul_nonneg hβ (Nat.cast_nonneg _)))
  exact ⟨fun hd => f _ _ hd (hS.hq hd) hq.1, fun s hd => f _ _ hd (hS.hk s hd) (hk s).1,
    fun s hd => f _ _ hd (hS.hv s hd) (hv s).1, fun c hd => f _ _ hd (hS.hdq c hd) (hq.2 c),
    fun c s hd => f _ _ hd (hS.hdk c s hd) ((hk s).2 c), fun c s hd => f _ _ hd (hS.hdv c s hd) ((hv s).2 c)⟩

/-- A vector with equal coordinates has every head's share 1: headSq = D·ms. -/
theorem headSq_const {H D : ℕ} (x : Fin (H * D) → ℝ) (hx : ∀ i j, x i = x j) (hd : Fin H) :
    headSq x hd = D * meanSquare (H * D) x := by
  have hH : (H : ℝ) ≠ 0 := by exact_mod_cast (Fin.pos hd).ne'
  have he : ∀ h, headSq x h = headSq x hd := fun h =>
    Finset.sum_congr rfl fun o _ => by rw [hx (hc h o) (hc hd o)]
  have h := sum_headSq_ms x
  rw [Finset.sum_congr rfl fun h _ => he h, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    at h
  push_cast at h
  exact mul_left_cancel₀ hH (by rw [h]; ring)

/-- The witness realisation: one token, H = 2 heads of D = 1, one position; W_q, W_k, W_v and their steps all-ones
    (every output's coordinates equal), W_o, W_u and the grown parts zero, gains 1. -/
noncomputable def shareInst : Inst 1 2 1 1 where
  tok := fun _ => 0
  qr := 0
  ke := 1
  We := fun _ _ => 1
  Ge := fun _ _ => 0
  dWe := fun _ _ => 0
  eps := 1
  Γ := fun _ => 1
  dΓ := fun _ => 0
  kq := 1
  Wq := fun _ _ => 1
  Gq := fun _ _ => 0
  dWq := fun _ _ => 1
  kk := 1
  Wk := fun _ _ => 1
  Gk := fun _ _ => 0
  dWk := fun _ _ => 1
  kv := 1
  Wv := fun _ _ => 1
  Gv := fun _ _ => 0
  dWv := fun _ _ => 1
  κ := 1
  ko := 1
  Wo := fun _ _ => 0
  Go := fun _ _ => 0
  dWo := fun _ _ => 0
  epsf := 1
  Γf := fun _ => 1
  dΓf := fun _ => 0
  ku := 1
  Wu := fun _ _ => 0
  Gu := fun _ _ => 0
  dWu := fun _ _ => 0

/-- Its scales, as loose bounds. -/
noncomputable def shareP : Par where
  ke := fun _ => 1
  kq := fun _ => 1
  kk := fun _ => 1
  kv := fun _ => 1
  ko := fun _ => 1
  ku := fun _ => 1
  κ := fun _ => 1
  sE := fun _ => 1
  sQ := fun _ => 1
  sK := fun _ => 1
  sV := fun _ => 1
  sO := fun _ => 0
  sU := fun _ => 0
  aE := fun _ => 0
  aQ := fun _ => 1
  aK := fun _ => 1
  aV := fun _ => 1
  aO := fun _ => 0
  aU := fun _ => 0
  gE := fun _ => 0
  gQ := fun _ => 0
  gK := fun _ => 0
  gV := fun _ => 0
  gO := fun _ => 0
  gU := fun _ => 0
  aG := fun _ => 0
  aGf := fun _ => 0
  γ := fun _ => 1
  γf := fun _ => 1
  xl := fun _ => 1
  xlf := fun _ => 1

theorem shareInst_h (s : Fin 1) : shareInst.h s = fun _ => (1 : ℝ) := by
  funext i
  show linear 1 (fun _ _ => 1) (onehot (0 : Fin 1)) i = 1
  simp [onehot]

theorem shareInst_res : shareInst.res = fun _ => (1 : ℝ) := by
  funext i
  rw [Inst.res, shareInst_h]
  simp [Inst.o, shareInst]

theorem ms_ones (n : ℕ) (hn : 0 < n) : meanSquare n (fun _ : Fin n => (1 : ℝ)) = 1 := by
  rw [meanSquare_eq]
  have : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  simp [Finset.sum_const, this]

/-- An all-ones m × n matrix: squared operator norm m n ≤ 64 (m + n) for m, n ≤ 2. -/
theorem opB_ones {m nn : ℕ} (hm : m ≤ 2) (hn : nn ≤ 2) : OpB m nn (64 * 1 ^ 2) fun _ _ => (1 : ℝ) := by
  intro w
  have hcs := sq_sum_le_card_mul_sum_sq (s := (Finset.univ : Finset (Fin nn))) (f := w)
  simp only [Finset.card_univ, Fintype.card_fin, one_mul, Finset.sum_const, nsmul_eq_mul] at hcs ⊢
  have hw : 0 ≤ ∑ j, w j ^ 2 := Finset.sum_nonneg fun j _ => sq_nonneg _
  have hm' : (m : ℝ) ≤ 2 := by exact_mod_cast hm
  have hn' : (nn : ℝ) ≤ 2 := by exact_mod_cast hn
  have hm0 : (0 : ℝ) ≤ m := Nat.cast_nonneg _
  have hn0 : (0 : ℝ) ≤ nn := Nat.cast_nonneg _
  calc (m : ℝ) * (∑ j, w j) ^ 2 ≤ m * (nn * ∑ j, w j ^ 2) := mul_le_mul_of_nonneg_left hcs hm0
    _ ≤ 64 * 1 ^ 2 * ((m : ℝ) + nn) * ∑ j, w j ^ 2 := by nlinarith [mul_nonneg hm0 hn0, mul_nonneg hn0 hw]

theorem opB_zero' {m nn : ℕ} : OpB m nn (64 * 0 ^ 2) fun _ _ => (0 : ℝ) := fun w => by simp

theorem shareInst_cond : Cond shareP 1 shareInst where
  pos := ⟨Nat.one_pos, two_pos, Nat.one_pos⟩
  mult := ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩
  opE := opB_ones (by norm_num) (by norm_num)
  opQ := opB_ones (by norm_num) (by norm_num)
  opK := opB_ones (by norm_num) (by norm_num)
  opV := opB_ones (by norm_num) (by norm_num)
  opO := opB_zero'
  opU := opB_zero'
  eE := ⟨fun _ _ => by norm_num [shareInst, shareP], fun _ _ => by norm_num [shareInst, shareP]⟩
  eQ := ⟨fun _ _ => by norm_num [shareInst, shareP], fun _ _ => by norm_num [shareInst, shareP]⟩
  eK := ⟨fun _ _ => by norm_num [shareInst, shareP], fun _ _ => by norm_num [shareInst, shareP]⟩
  eV := ⟨fun _ _ => by norm_num [shareInst, shareP], fun _ _ => by norm_num [shareInst, shareP]⟩
  eO := ⟨fun _ _ => by norm_num [shareInst, shareP], fun _ _ => by norm_num [shareInst, shareP]⟩
  eU := ⟨fun _ _ => by norm_num [shareInst, shareP], fun _ _ => by norm_num [shareInst, shareP]⟩
  gain := ⟨fun _ => by norm_num [shareInst, shareP], fun _ => by norm_num [shareInst, shareP],
    fun _ => by norm_num [shareInst, shareP], fun _ => by norm_num [shareInst, shareP]⟩
  eps := ⟨zero_le_one, zero_le_one⟩
  postDivisor := ⟨fun _ _ => add_pos_of_nonneg_of_pos (meanSquare_nonneg _ _) zero_lt_one,
    fun _ => add_pos_of_nonneg_of_pos (meanSquare_nonneg _ _) zero_lt_one⟩
  low := ⟨fun s => by rw [shareInst_h, ms_ones _ (by norm_num)]; rfl,
    by rw [shareInst_res, ms_ones _ (by norm_num)]; rfl⟩
  xpos := ⟨by norm_num [shareP], by norm_num [shareP]⟩
  last := fun k => (Subsingleton.elim k 0).le

/-- **Nondegenerate witness**: on `shareInst` (H = 2 heads, q ≠ 0, satisfying `Cond`) every share is 1, so
    `headSup_of_shares` gives `HeadSup 1`, a bound below the trivial β = H. -/
theorem share_witness (A : Finset String) (r : String → ℝ) :
    shareInst.q ≠ 0 ∧ (1 : ℝ) < 2 ∧
      HeadSup 1 (q3 A r shareP (fun _ => 1) (fun _ => 2) (fun _ => 1))
        (q4 A r shareP (fun _ => 1) (fun _ => 2) (fun _ => 1))
        (q5 A r shareP (fun _ => 1) (fun _ => 2) (fun _ => 1)) 1 shareInst := by
  have one : ∀ x : Fin (2 * 1) → ℝ, (∀ i j, x i = x j) → ∀ hd, headSq x hd ≤ 1 * (1 : ℕ) * meanSquare (2 * 1) x :=
    fun x hx hd => (headSq_const x hx hd).le.trans_eq (by ring)
  have hS : ShareSup 1 shareInst :=
    ⟨one _ fun _ _ => rfl, fun _ => one _ fun _ _ => rfl, fun _ => one _ fun _ _ => rfl,
      fun c => one _ fun i j => by fin_cases c <;> rfl, fun c _ => one _ fun i j => by fin_cases c <;> rfl,
      fun c _ => one _ fun i j => by fin_cases c <;> rfl⟩
  refine ⟨fun h => ?_, by norm_num,
    headSup_of_shares A r shareP (fun _ => 1) (fun _ => 2) (fun _ => 1) (fun _ => 1) 1 1
      (by simp [NW]) shareInst shareInst_cond zero_le_one hS⟩
  have h0 := congrFun h 0
  simp only [Inst.q, Inst.xh, shareInst_h, linear_apply, rmsnormGain_apply] at h0
  simp [shareInst, ms_ones 2 two_pos] at h0

end TensorEngine.HeadScores
