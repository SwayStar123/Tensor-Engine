/- The training witness without a hypothesis on a limit moment, and attention itself learns.

   * `twMom1_f0`: on the witness (`trainWit`: deterministic orthogonal stream, iid N(0, 1) rows) the limit output after 0
     steps is f*_p = 0 for every position: the limit is a Gaussian integral (`twit_blockLimit`) of a function that is odd
     under u ↦ −u (the readout adjoint W_Oᵀ r is a row of its own, independent of q, k, v), and negating a block of
     coordinates preserves the standard Gaussian. So the limit loss gradient is −y*_p: nonzero iff the target is.
   * `twit_attn_positive`: the squared one-step change of the attention weight of the last query on key 0 has a strictly
     positive limit whenever η, τ, y*_(S−1) ≠ 0 and S ≥ 2: the probe row (queries 0, k_0 = v_0 = u = e_0) moves the query
     by η τ y* (S−1)/S² in channel 0 and leaves the keys fixed, so the score of key 0 moves by δ = η τ² y* (S−1)/S² ≠ 0
     and the weight e^δ/(e^δ + S − 1) differs from 1/S. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Blocks.TrainWit

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Blocks

open Programs
open Limits (PseudoLipschitz)

/-! ### Odd functions of a standard Gaussian vector integrate to 0 -/

/-- Negate the coordinates in A. -/
def flipA {N : ℕ} (A : Finset (Fin N)) (v : Fin N → ℝ) : Fin N → ℝ := fun i => if i ∈ A then -v i else v i

lemma flipA_measurePreserving {N : ℕ} (A : Finset (Fin N)) :
    MeasurePreserving (flipA A) (stdPi N) (stdPi N) := by
  let g : Fin N → ℝ → ℝ := fun i => if i ∈ A then (fun x => -x) else id
  have hg : ∀ i, MeasurePreserving (g i) (gaussianReal 0 1) (gaussianReal 0 1) := by
    intro i
    by_cases hi : i ∈ A
    · simp only [g, if_pos hi]
      refine ⟨measurable_neg, ?_⟩
      rw [gaussianReal_map_neg, neg_zero]
    · simp only [g, if_neg hi]
      exact MeasurePreserving.id _
  have h := measurePreserving_pi (fun _ : Fin N => gaussianReal 0 1) (fun _ : Fin N => gaussianReal 0 1) hg
  have e : (fun (a : Fin N → ℝ) (i : Fin N) => g i (a i)) = flipA A := by
    funext a i
    by_cases hi : i ∈ A <;> simp [g, flipA, hi]
  rw [e] at h
  exact h

theorem integral_odd_zero {N : ℕ} (A : Finset (Fin N)) {G : (Fin N → ℝ) → ℝ} (hG : Continuous G)
    (hodd : ∀ v, G (flipA A v) = -G v) : ∫ v, G v ∂(stdPi N) = 0 := by
  have hmp := flipA_measurePreserving A
  have h1 : ∫ v, G v ∂(stdPi N) = ∫ v, G (flipA A v) ∂(stdPi N) := by
    conv_lhs => rw [← hmp.map_eq]
    exact integral_map hmp.measurable.aemeasurable hG.aestronglyMeasurable
  simp_rw [hodd, integral_neg] at h1
  linarith

/-! ### The limit output of the witness at step 0 is 0 -/

/-- The coordinates of the row 4 S (the readout adjoint u = W_Oᵀ r). -/
def uSet (S dh : ℕ) : Finset (Fin ((4 * S + 1) * dh)) :=
  Finset.univ.image fun c : Fin dh => finProdFinEquiv ((⟨4 * S, by omega⟩ : Fin (4 * S + 1)), c)

section F0

variable {S dh : ℕ} (hdh : 0 < dh) (hS : 0 < S) (hSd : S ≤ dh) (T : ℕ) (τ η : ℝ) (ys : Fin S → ℝ)

lemma rv_flip (μ : Fin (momN S T) → ℝ) (v : Fin ((4 * S + 1) * dh) → ℝ) (t c : ℕ) :
    rv (Fin.append μ (flipA (uSet S dh) v)) t c
      = if t = 4 * S then -rv (Fin.append μ v) t c else rv (Fin.append μ v) t c := by
  unfold rv
  by_cases h : t < 4 * S + 1 ∧ c < dh
  · simp only [dif_pos h, Fin.append_right, flipA]
    have hmem : finProdFinEquiv ((⟨t, h.1⟩ : Fin (4 * S + 1)), (⟨c, h.2⟩ : Fin dh)) ∈ uSet S dh ↔ t = 4 * S := by
      unfold uSet
      simp only [Finset.mem_image, Finset.mem_univ, true_and]
      constructor
      · rintro ⟨c', hc'⟩
        have := congrArg (fun x => (x.1 : ℕ)) (finProdFinEquiv.injective hc')
        simp only at this
        omega
      · intro ht
        refine ⟨⟨c, h.2⟩, ?_⟩
        congr 2
        exact Fin.ext ht.symm
    by_cases ht : t = 4 * S
    · rw [if_pos (hmem.2 ht), if_pos ht]
    · rw [if_neg (fun hm => ht (hmem.1 hm)), if_neg ht]
  · simp only [dif_neg h]
    split_ifs <;> simp

/-- The initial state reads the readout adjoint row with a sign under the flip, the other rows unchanged. -/
lemma state0_flip (μ : Fin (momN S T) → ℝ) (v : Fin ((4 * S + 1) * dh) → ℝ) :
    stateAt S dh T τ η ys (Fin.append μ (flipA (uSet S dh) v)) 0
      = ⟨(stateAt S dh T τ η ys (Fin.append μ v) 0).q, (stateAt S dh T τ η ys (Fin.append μ v) 0).k,
         (stateAt S dh T τ η ys (Fin.append μ v) 0).vv, fun c => -(stateAt S dh T τ η ys (Fin.append μ v) 0).u c⟩ := by
  simp only [stateAt]
  congr 1
  · funext p c
    rw [rv_flip, if_neg (by omega)]
  · funext p c
    rw [rv_flip, if_neg (by omega)]
  · funext p c
    rw [rv_flip, if_neg (by omega)]
  · funext c
    rw [rv_flip, if_pos rfl]

/-- The statistic of the step-0 output moment f_(0, p). -/
def f0Stat (p : Fin S) : (Fin ((4 * S + 1) * dh) → ℝ) → ℝ := fun v =>
  trPsi S dh T τ η ys 0 (idxF (⟨0, Nat.succ_pos T⟩ : Fin (T + 1)) p) (Fin.append (trMom0 S T (twGram S)) v)

lemma f0Stat_eq (p : Fin S) (v : Fin ((4 * S + 1) * dh) → ℝ) :
    f0Stat T τ η ys p v = (1 / (dh : ℝ)) * ∑ c : Fin dh,
      (stateAt S dh T τ η ys (Fin.append (trMom0 S T (twGram S)) v) 0).u c
        * outAt S dh T τ η ys (Fin.append (trMom0 S T (twGram S)) v) 0 p c := by
  unfold f0Stat trPsi idxF
  simp only [Fin.addCases_right, Equiv.symm_apply_apply, if_true]

lemma f0Stat_odd (p : Fin S) (v : Fin ((4 * S + 1) * dh) → ℝ) :
    f0Stat T τ η ys p (flipA (uSet S dh) v) = -f0Stat T τ η ys p v := by
  rw [f0Stat_eq, f0Stat_eq]
  unfold outAt
  rw [state0_flip]
  simp only [neg_mul, Finset.sum_neg_distrib, mul_neg]

include hS hSd in
/-- **The limit output of the first forward pass is 0** at every position: the limit loss gradient of the witness is
    −y*_p, so the hypothesis of `twit_step_positive` holds iff the target is nonzero. -/
theorem twMom1_f0 (p : Fin S) : twMom1 S dh hdh T τ η ys (idxF (⟨0, Nat.succ_pos T⟩ : Fin (T + 1)) p) = 0 := by
  have hpl := pl_fix_moments (plx_trPsi S dh T τ η ys 0 (idxF (⟨0, Nat.succ_pos T⟩ : Fin (T + 1)) p))
    (K := 4 * S + 1) (D := dh) (trMom0 S T (twGram S))
  show blockLimit (trainWit S dh hdh) (4 * S + 1)
    (fun r => trPsi S dh T τ η ys 0 (idxF (⟨0, Nat.succ_pos T⟩ : Fin (T + 1)) p) (joint (trMom0 S T (twGram S)) r)) = 0
  rw [twit_blockLimit S dh hdh hS hSd _ (by
    obtain ⟨L, q, h⟩ := hpl
    refine ⟨L, q, ?_⟩
    rw [blockFlat_joint]
    exact h), blockFlat_joint]
  obtain ⟨L, q, h⟩ := hpl
  exact integral_odd_zero (uSet S dh) (G := f0Stat T τ η ys p) h.continuous (f0Stat_odd T τ η ys p)

end F0

/-! ### Softmax rows of the last query -/

section Soft

lemma softmax_last_zero {S : ℕ} (hS : 0 < S) (j : Fin S) :
    Ops.causalSoftmaxRow (⟨S - 1, by omega⟩ : Fin S) (fun _ => 0) j = 1 / (S : ℝ) := by
  have hle : ∀ i : Fin S, i ≤ (⟨S - 1, by omega⟩ : Fin S) := fun i => by
    rw [Fin.le_def]
    have := i.isLt
    simp only
    omega
  rw [Ops.causalSoftmaxRow_eq, if_pos (hle j)]
  simp only [hle, if_true, Real.exp_zero, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
    mul_one]

lemma softmax_last_spike {S : ℕ} (hS : 2 ≤ S) (δ : ℝ) :
    Ops.causalSoftmaxRow (⟨S - 1, by omega⟩ : Fin S) (fun j => if j = ⟨0, by omega⟩ then δ else 0) ⟨0, by omega⟩
      = Real.exp δ / (Real.exp δ + ((S : ℝ) - 1)) := by
  have hle : ∀ i : Fin S, i ≤ (⟨S - 1, by omega⟩ : Fin S) := fun i => by
    rw [Fin.le_def]
    have := i.isLt
    simp only
    omega
  rw [Ops.causalSoftmaxRow_eq, if_pos (hle _)]
  simp only [hle, if_true]
  congr 1
  obtain ⟨S', rfl⟩ : ∃ S', S = S' + 1 := ⟨S - 1, by omega⟩
  rw [Fin.sum_univ_succ]
  have h0 : (0 : Fin (S' + 1)) = ⟨0, by omega⟩ := rfl
  simp only [← h0]
  have : ∀ i : Fin S', (if i.succ = (0 : Fin (S' + 1)) then δ else 0) = 0 := fun i => by
    rw [if_neg (Fin.succ_ne_zero i)]
  simp only [this, Real.exp_zero, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one]
  push_cast
  ring

lemma spike_ne {S : ℕ} (hS : 2 ≤ S) {δ : ℝ} (hδ : δ ≠ 0) :
    Real.exp δ / (Real.exp δ + ((S : ℝ) - 1)) ≠ 1 / (S : ℝ) := by
  have hS' : (2 : ℝ) ≤ S := by exact_mod_cast hS
  have he : 0 < Real.exp δ := Real.exp_pos δ
  intro h
  rw [div_eq_div_iff (by linarith) (by linarith)] at h
  have h1 : ((S : ℝ) - 1) * (Real.exp δ - 1) = 0 := by linarith
  rcases mul_eq_zero.1 h1 with h2 | h2
  · linarith
  · exact hδ (Real.exp_eq_one_iff δ |>.1 (by linarith))

end Soft

/-! ### Attention learns: the attention weights move at Θ(1) after one step -/

/-- The probe rows: k_0 = v_0 = u = e_0 (channel 0 of rows 2 S, 3 S, 4 S), all other coordinates 0. -/
def twVA (S dh : ℕ) (hdh : 0 < dh) : Fin ((4 * S + 1) * dh) → ℝ := fun q =>
  if q = finProdFinEquiv ((⟨2 * S, by omega⟩ : Fin (4 * S + 1)), (⟨0, hdh⟩ : Fin dh))
    ∨ q = finProdFinEquiv ((⟨3 * S, by omega⟩ : Fin (4 * S + 1)), (⟨0, hdh⟩ : Fin dh))
    ∨ q = finProdFinEquiv ((⟨4 * S, by omega⟩ : Fin (4 * S + 1)), (⟨0, hdh⟩ : Fin dh)) then 1 else 0

section Attn

variable {S dh : ℕ} (hdh : 0 < dh) (hS : 0 < S) (T : ℕ) (τ η : ℝ) (ys : Fin S → ℝ)

/-- The attention weight of the last query on key 0 at step t. -/
def lastW (v : JV S dh T) (t : ℕ) : ℝ :=
  Ops.causalSoftmaxRow (⟨S - 1, by omega⟩ : Fin S)
    (fun k' => (∑ c', (stateAt S dh T τ η ys v t).q ⟨S - 1, by omega⟩ c' * (stateAt S dh T τ η ys v t).k k' c') * τ)
    ⟨0, hS⟩

/-- The squared one-step change of that attention weight. -/
def twAttnStat (v : JV S dh T) : ℝ := (lastW hS T τ η ys v 1 - lastW hS T τ η ys v 0) ^ 2

lemma plx_lastW (t : ℕ) : PLx (fun v : JV S dh T => lastW hS T τ η ys v t) := by
  obtain ⟨hq, hk, _, _⟩ := plx_state S dh T τ η ys t
  exact plx_softmaxScores (τ := τ) (fun v => (stateAt S dh T τ η ys v t).q) (fun v => (stateAt S dh T τ η ys v t).k)
    hq hk _ _

lemma plx_twAttnStat : PLx (twAttnStat (dh := dh) hS T τ η ys) := by
  have h := (plx_lastW (dh := dh) hS T τ η ys 1).add ((plx_lastW (dh := dh) hS T τ η ys 0).const_mul (-1))
  have h2 := h.mul h
  unfold twAttnStat
  convert h2 using 2
  ring

lemma rv_twVA (μ : Fin (momN S T) → ℝ) (t c : ℕ) :
    rv (Fin.append μ (twVA S dh hdh)) t c = if (t = 2 * S ∨ t = 3 * S ∨ t = 4 * S) ∧ c = 0 then 1 else 0 := by
  unfold rv
  by_cases h : t < 4 * S + 1 ∧ c < dh
  · simp only [dif_pos h, Fin.append_right, twVA]
    have key : ∀ a : ℕ, ∀ ha : a < 4 * S + 1,
        finProdFinEquiv ((⟨t, h.1⟩ : Fin (4 * S + 1)), (⟨c, h.2⟩ : Fin dh))
          = finProdFinEquiv ((⟨a, ha⟩ : Fin (4 * S + 1)), (⟨0, hdh⟩ : Fin dh)) ↔ t = a ∧ c = 0 := by
      intro a ha
      constructor
      · intro he
        have := finProdFinEquiv.injective he
        simp only [Prod.mk.injEq, Fin.mk.injEq] at this
        exact this
      · rintro ⟨rfl, rfl⟩
        rfl
    simp only [key]
    by_cases hc : c = 0
    · simp [hc]
    · simp [hc]
  · simp only [dif_neg h]
    rw [if_neg]
    rintro ⟨ht, rfl⟩
    exact h ⟨by omega, hdh⟩

variable (hS2 : 2 ≤ S)

include hS2 in
/-- The attention-weight change at the probe point, with the identity stream Gram and zero step-0 outputs. -/
lemma twAttnStat_at (μ : Fin (momN S T) → ℝ) (hG : ∀ p p', μ (idxG p p') = if p = p' then 1 else 0)
    (hF : ∀ p, μ (idxF (⟨0, Nat.succ_pos T⟩ : Fin (T + 1)) p) = 0) :
    twAttnStat hS T τ η ys (Fin.append μ (twVA S dh hdh))
      = (Real.exp (η * τ ^ 2 * ys ⟨S - 1, by omega⟩ * ((S : ℝ) - 1) / (S : ℝ) ^ 2)
          / (Real.exp (η * τ ^ 2 * ys ⟨S - 1, by omega⟩ * ((S : ℝ) - 1) / (S : ℝ) ^ 2) + ((S : ℝ) - 1))
        - 1 / (S : ℝ)) ^ 2 := by
  set v : JV S dh T := Fin.append μ (twVA S dh hdh) with hv
  set L : Fin S := ⟨S - 1, by omega⟩ with hL
  set z : Fin S := ⟨0, hS⟩ with hz
  have hrv : ∀ t c : ℕ, rv v t c = if (t = 2 * S ∨ t = 3 * S ∨ t = 4 * S) ∧ c = 0 then 1 else 0 :=
    rv_twVA hdh T μ
  have hgm : ∀ p p' : Fin S, gm v p p' = if p = p' then 1 else 0 := fun p p' => by
    unfold gm
    rw [hv, Fin.append_left]
    exact hG p p'
  have hfm : ∀ p : Fin S, fm v 0 p = 0 := fun p => by
    unfold fm
    rw [dif_pos (Nat.succ_pos T), hv, Fin.append_left]
    exact hF p
  -- the initial state
  have hq0 : (stateAt S dh T τ η ys v 0).q = fun _ _ => 0 := by
    funext p c
    show rv v (S + p) c = 0
    rw [hrv, if_neg]
    rintro ⟨h, _⟩
    have := p.isLt
    omega
  have hk0 : (stateAt S dh T τ η ys v 0).k = fun p c => if p = z ∧ c = ⟨0, hdh⟩ then 1 else 0 := by
    funext p c
    show rv v (2 * S + p) c = _
    rw [hrv]
    have hpS := p.isLt
    have e1 : ((2 * S + (p : ℕ) = 2 * S ∨ 2 * S + (p : ℕ) = 3 * S ∨ 2 * S + (p : ℕ) = 4 * S) ∧ (c : ℕ) = 0)
        ↔ (p = z ∧ c = ⟨0, hdh⟩) := by
      constructor
      · rintro ⟨h1, h2⟩
        exact ⟨Fin.ext (by rw [hz]; simp only; omega), Fin.ext h2⟩
      · rintro ⟨h1, h2⟩
        rw [h1, h2, hz]
        simp
    by_cases h : p = z ∧ c = ⟨0, hdh⟩
    · rw [if_pos (e1.2 h), if_pos h]
    · rw [if_neg (fun h' => h (e1.1 h')), if_neg h]
  have hv0 : (stateAt S dh T τ η ys v 0).vv = fun p c => if p = z ∧ c = ⟨0, hdh⟩ then 1 else 0 := by
    funext p c
    show rv v (3 * S + p) c = _
    rw [hrv]
    have hpS := p.isLt
    have e1 : ((3 * S + (p : ℕ) = 2 * S ∨ 3 * S + (p : ℕ) = 3 * S ∨ 3 * S + (p : ℕ) = 4 * S) ∧ (c : ℕ) = 0)
        ↔ (p = z ∧ c = ⟨0, hdh⟩) := by
      constructor
      · rintro ⟨h1, h2⟩
        exact ⟨Fin.ext (by rw [hz]; simp only; omega), Fin.ext h2⟩
      · rintro ⟨h1, h2⟩
        rw [h1, h2, hz]
        simp
    by_cases h : p = z ∧ c = ⟨0, hdh⟩
    · rw [if_pos (e1.2 h), if_pos h]
    · rw [if_neg (fun h' => h (e1.1 h')), if_neg h]
  have hu0 : (stateAt S dh T τ η ys v 0).u = fun c => if c = ⟨0, hdh⟩ then 1 else 0 := by
    funext c
    show rv v (4 * S) c = _
    rw [hrv]
    by_cases hc : c = ⟨0, hdh⟩
    · subst hc
      simp
    · have : (c : ℕ) ≠ 0 := fun h => hc (Fin.ext h)
      simp [hc, this]
  -- zero scores at step 0: uniform weights 1/S on the last row
  have hsc0 : ∀ (kk : Fin S → Fin dh → ℝ), (fun k' => (∑ c', (fun (_ : Fin S) (_ : Fin dh) => (0 : ℝ)) L c' * kk k' c') * τ)
      = fun _ => (0 : ℝ) := fun kk => by
    funext k'
    simp
  -- step 1: the keys do not move (zero queries), the last query moves in channel 0
  set go : Fin S → Fin dh → ℝ := fun p c => (fm v 0 p - ys p) * (stateAt S dh T τ η ys v 0).u c with hgo
  have hk1 : (stateAt S dh T τ η ys v 1).k = (stateAt S dh T τ η ys v 0).k := by
    funext p' c
    show (stateAt S dh T τ η ys v 0).k p' c - η * ∑ p, headDK S dh τ (stateAt S dh T τ η ys v 0).q
      (stateAt S dh T τ η ys v 0).k (stateAt S dh T τ η ys v 0).vv go p c * gm v p p' = _
    rw [hq0]
    unfold headDK
    simp only [Ops.contractBackB_apply, mul_zero, Finset.sum_const_zero, zero_mul, mul_zero, sub_zero]
  have hdq : headDQ S dh τ (fun _ _ => 0) (stateAt S dh T τ η ys v 0).k (stateAt S dh T τ η ys v 0).vv go L
      = fun c => if c = ⟨0, hdh⟩ then τ * (-ys L) * ((S : ℝ) - 1) / (S : ℝ) ^ 2 else 0 := by
    funext c
    unfold headDQ
    rw [Ops.contractBackA_apply]
    have hS' : (S : ℝ) ≠ 0 := by exact_mod_cast hS.ne'
    have hsoft : ∀ (kk : Fin S → Fin dh → ℝ) (i : Fin S),
        Ops.causalSoftmaxRow L (fun k' => (∑ c', (fun (_ : Fin S) (_ : Fin dh) => (0 : ℝ)) L c' * kk k' c') * τ) i
          = 1 / (S : ℝ) := by
      intro kk i
      simp only [zero_mul, Finset.sum_const_zero]
      rw [hL]
      exact softmax_last_zero hS i
    have hgv : ∀ i : Fin S, ∑ c : Fin dh, go L c * (stateAt S dh T τ η ys v 0).vv i c = if i = z then -ys L else 0 := by
      intro i
      rw [hv0, Finset.sum_eq_single (⟨0, hdh⟩ : Fin dh)]
      · simp only [hgo, hfm, hu0, if_true, mul_one, and_true]
        by_cases hi : i = z
        · rw [if_pos hi, if_pos hi]
          ring
        · rw [if_neg hi, if_neg hi]
          ring
      · intro b _ hb
        simp [hb]
      · intro h
        exact absurd (Finset.mem_univ _) h
    have hds : headDS S dh τ (fun _ _ => 0) (stateAt S dh T τ η ys v 0).k (stateAt S dh T τ η ys v 0).vv go L z
        = (-ys L) * ((S : ℝ) - 1) / (S : ℝ) ^ 2 := by
      rw [headDS_eq, hsoft, hgv]
      simp only [hgv, hsoft]
      rw [Finset.sum_eq_single z]
      · simp only [if_pos rfl, if_true]
        field_simp
        ring
      · intro b _ hb
        simp [hb]
      · intro h
        exact absurd (Finset.mem_univ _) h
    rw [Finset.sum_eq_single z]
    · rw [hds, hk0]
      by_cases hc : c = ⟨0, hdh⟩
      · simp only [hc, and_self, if_true]
        ring
      · simp [hc]
    · intro b _ hb
      rw [hk0]
      simp [hb]
    · intro h
      exact absurd (Finset.mem_univ _) h
  have hq1 : (stateAt S dh T τ η ys v 1).q L
      = fun c => if c = ⟨0, hdh⟩ then η * τ * ys L * ((S : ℝ) - 1) / (S : ℝ) ^ 2 else 0 := by
    funext c
    show (stateAt S dh T τ η ys v 0).q L c - η * ∑ p, headDQ S dh τ (stateAt S dh T τ η ys v 0).q
      (stateAt S dh T τ η ys v 0).k (stateAt S dh T τ η ys v 0).vv go p c * gm v p L = _
    rw [Finset.sum_eq_single L]
    · rw [hgm, if_pos rfl, mul_one, hq0, hdq]
      by_cases hc : c = ⟨0, hdh⟩
      · simp only [hc, if_true]
        ring
      · simp [hc]
    · intro b _ hb
      rw [hgm, if_neg hb, mul_zero]
    · intro h
      exact absurd (Finset.mem_univ _) h
  -- the scores and weights
  have hw0 : lastW hS T τ η ys v 0 = 1 / (S : ℝ) := by
    unfold lastW
    rw [hq0]
    simp only [zero_mul, Finset.sum_const_zero]
    exact softmax_last_zero hS _
  have hw1 : lastW hS T τ η ys v 1 = Real.exp (η * τ ^ 2 * ys L * ((S : ℝ) - 1) / (S : ℝ) ^ 2)
      / (Real.exp (η * τ ^ 2 * ys L * ((S : ℝ) - 1) / (S : ℝ) ^ 2) + ((S : ℝ) - 1)) := by
    unfold lastW
    rw [hk1, hk0]
    have hs : (fun k' : Fin S => (∑ c', (stateAt S dh T τ η ys v 1).q L c'
        * (if k' = z ∧ c' = ⟨0, hdh⟩ then 1 else 0)) * τ)
        = fun j => if j = ⟨0, by omega⟩ then η * τ ^ 2 * ys L * ((S : ℝ) - 1) / (S : ℝ) ^ 2 else 0 := by
      funext k'
      rw [hq1, Finset.sum_eq_single (⟨0, hdh⟩ : Fin dh)]
      · by_cases hk : k' = z
        · have : k' = ⟨0, by omega⟩ := hk
          simp only [hk, and_self, if_true, mul_one, this, if_pos hz]
          ring
        · have : k' ≠ ⟨0, by omega⟩ := hk
          simp [hk, this]
      · intro b _ hb
        simp [hb]
      · intro h
        exact absurd (Finset.mem_univ _) h
    rw [hs]
    exact softmax_last_spike hS2 _
  unfold twAttnStat
  rw [hw0, hw1]

end Attn

/-! ### The witness theorems -/

section Wit

variable {S dh : ℕ} (hdh : 0 < dh) (hS : 0 < S) (hSd : S ≤ dh) (T : ℕ) (τ η : ℝ) (ys : Fin S → ℝ)

/-- The limit of the attention-weight change of the witness: a Gaussian expectation over one head's row at the limit
    moments after one step. -/
def twAttnLimit : ℝ :=
  blockLimit (trainWit S dh hdh) (4 * S + 1) (fun r => twAttnStat hS T τ η ys (joint (twMom1 S dh hdh T τ η ys) r))

include hSd in
/-- **Attention itself learns at fixed head_dim.** One SGD step on the witness: the head average of the squared change
    of the attention weight of the last query on key 0 converges in probability to `twAttnLimit`, which is STRICTLY
    POSITIVE whenever η ≠ 0, τ ≠ 0, the target y*_(S−1) ≠ 0 and S ≥ 2 (no hypothesis on a limit moment: the limit
    output is 0 by `twMom1_f0`). -/
theorem twit_attn_positive (hS2 : 2 ≤ S) (hη : η ≠ 0) (hτ : τ ≠ 0) (hy : ys ⟨S - 1, by omega⟩ ≠ 0) :
    0 < twAttnLimit hdh hS T τ η ys ∧
    BCvP (trainWit S dh hdh) (fun m W => (∑ j, twAttnStat hS T τ η ys
        (joint (momSeq (trainWit S dh hdh) (4 * S + 1) (momN S T) (trPsi S dh T τ η ys)
          (fun m W => trMom0 S T (twGram S)) 1 m W) (bvars (trainWit S dh hdh) m W (4 * S + 1) j))) / m)
      (twAttnLimit hdh hS T τ η ys) := by
  have hG : ∀ p p', BCvP (trainWit S dh hdh) (fun (m : ℕ) (W : DIdx (trainWit S dh hdh) m → ℝ) => twGram S p p')
      (twGram S p p') := fun p p' => bcvp_const _
  refine ⟨?_, train_stat (trainWit S dh hdh) (trainWit_blockPL S dh hdh) (trainWit_momentFree S dh hdh)
    (fun m W => twGram S) (twGram S) hG (plx_twAttnStat hS T τ η ys) 1⟩
  have hpl := pl_fix_moments (plx_twAttnStat (dh := dh) hS T τ η ys) (K := 4 * S + 1) (D := dh)
    (twMom1 S dh hdh T τ η ys)
  unfold twAttnLimit
  rw [twit_blockLimit S dh hdh hS hSd _ (by
    obtain ⟨L, p, h⟩ := hpl
    refine ⟨L, p, ?_⟩
    rw [blockFlat_joint]
    exact h), blockFlat_joint]
  have := openPos_stdPi ((4 * S + 1) * dh)
  obtain ⟨Lc, pc, hplc⟩ := hpl
  have hi : Integrable (fun v : Fin ((4 * S + 1) * dh) → ℝ =>
      twAttnStat hS T τ η ys (Fin.append (twMom1 S dh hdh T τ η ys) v)) (stdPi ((4 * S + 1) * dh)) :=
    Limits.integrable_pi_gaussian hplc (fun _ => 1)
  have hG1 : ∀ p p', twMom1 S dh hdh T τ η ys (idxG p p') = if p = p' then 1 else 0 := fun p p' =>
    momLim_one_G (trainWit S dh hdh) (twGram S) p p'
  have hne : twAttnStat hS T τ η ys (Fin.append (twMom1 S dh hdh T τ η ys) (twVA S dh hdh)) ≠ 0 := by
    rw [twAttnStat_at hdh hS T τ η ys hS2 _ hG1 (twMom1_f0 hdh hS hSd T τ η ys)]
    have hS' : (S : ℝ) ≠ 0 := by exact_mod_cast hS.ne'
    have hS1 : (S : ℝ) - 1 ≠ 0 := by
      have : (2 : ℝ) ≤ S := by exact_mod_cast hS2
      linarith
    have hδ : η * τ ^ 2 * ys ⟨S - 1, by omega⟩ * ((S : ℝ) - 1) / (S : ℝ) ^ 2 ≠ 0 := by
      exact div_ne_zero (mul_ne_zero (mul_ne_zero (mul_ne_zero hη (pow_ne_zero 2 hτ)) hy) hS1) (pow_ne_zero 2 hS')
    exact pow_ne_zero 2 (sub_ne_zero.2 (spike_ne hS2 hδ))
  exact integral_pos_of_integrable_nonneg_nonzero (μ := stdPi ((4 * S + 1) * dh)) (x := twVA S dh hdh)
    hplc.continuous hi (fun v => sq_nonneg _) hne

include hSd in
/-- The value-vector witness with the limit loss gradient discharged (`twMom1_f0`): only y*_(S−1) ≠ 0. -/
theorem twit_value_positive (hη : η ≠ 0) (hy : ys ⟨S - 1, by omega⟩ ≠ 0) :
    0 < twLimit S dh hdh hS T τ η ys ∧
    BCvP (trainWit S dh hdh) (fun m W => (∑ j, twStat hdh hS T τ η ys
        (joint (momSeq (trainWit S dh hdh) (4 * S + 1) (momN S T) (trPsi S dh T τ η ys)
          (fun m W => trMom0 S T (twGram S)) 1 m W) (bvars (trainWit S dh hdh) m W (4 * S + 1) j))) / m)
      (twLimit S dh hdh hS T τ η ys) := by
  refine twit_step_positive hdh hS T τ η ys hSd hη ?_
  rw [twMom1_f0 hdh hS hSd T τ η ys]
  exact fun h => hy h.symm

end Wit

end TensorEngine.Blocks
