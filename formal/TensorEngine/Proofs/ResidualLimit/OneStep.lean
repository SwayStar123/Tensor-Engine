/- One SGD step of the executed residual network moves the stream by an amount bounded uniformly in depth when the
   engine's depth exponents are used (α = 1): a deterministic finite-width estimate on the event that every block has
   operator norm ‖W_l/√n‖ ≤ 8 (probability ≥ 1 − L (81 e^(-8))^n, `gaussian_matrix_operator_norm`).

   Notation: nrm v = √ms(v) (root mean square). With x^0_l = netX of the weights, x^1_l of the weights after the step,
   Δ_l = x^1_l − x^0_l, z = act x:
     Δ_0 = −η_u δ_0,    Δ_(l+1) = Δ_l + c (W_l (z^1_l − z^0_l)/√n) − c² η_W ⟨z^0_l, z^1_l⟩_n δ_(l+1),
   (the second term: the block's propagated change; the third: its own update), so with |act(a) − act(b)| ≤ A|a − b|,
   ‖W_l/√n‖ ≤ 8 and Cauchy-Schwarz,
     nrm Δ_(l+1) ≤ (1 + 8 |c| A) nrm Δ_l + |c|² |η_W| nrm δ_(l+1) nrm z^0_l nrm z^1_l,
   a Gronwall recursion whose solution over L blocks is bounded uniformly in L iff |c| L and |c|² |η_W| L are
   (c = c0/L and η_W = η0 L: the engine's SGD rule for α = 1). For α < 1 this worst-case (spectral) argument grows
   as exp(8 c0 A L^(1−α)); the engine's claim for α ∈ [1/2, 1) rests on incoherence, not covered here. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.Positivity.Core
import TensorEngine.Proofs.Programs.Stability.Basic
import TensorEngine.Proofs.ResidualLimit.Net

open Finset

noncomputable section

namespace TensorEngine.Programs.ResNet

open TensorEngine.Programs

section Nrm

variable {n : ℕ}

/-- Root mean square of a width-n vector. -/
def nrm (v : Fin n → ℝ) : ℝ := Real.sqrt (Stab.ms v)

lemma ms_nonneg' (v : Fin n → ℝ) : 0 ≤ Stab.ms v :=
  div_nonneg (sum_nonneg fun i _ => sq_nonneg _) (Nat.cast_nonneg n)

lemma nrm_nonneg (v : Fin n → ℝ) : 0 ≤ nrm v := Real.sqrt_nonneg _

open Lean Meta Qq Mathlib.Meta.Positivity in
/-- `positivity`: `nrm v ≥ 0`. -/
@[positivity nrm _]
def evalNrm : PositivityExt where eval {u α} _zα pα? e :=
  match pα? with | none => pure .none | some _ => do
  match u, α, e with
  | 0, ~q(ℝ), ~q(@nrm $n $v) =>
    assertInstancesCommute
    pure (.nonnegative q(nrm_nonneg $v))
  | _, _, _ => throwError "not nrm"

open Lean Meta Qq Mathlib.Meta.Positivity in
/-- `positivity`: `Stab.ms v ≥ 0`. -/
@[positivity Stab.ms _]
def evalMs : PositivityExt where eval {u α} _zα pα? e :=
  match pα? with | none => pure .none | some _ => do
  match u, α, e with
  | 0, ~q(ℝ), ~q(@Stab.ms $n $v) =>
    assertInstancesCommute
    pure (.nonnegative q(ms_nonneg' $v))
  | _, _, _ => throwError "not Stab.ms"

lemma nrm_sq (v : Fin n → ℝ) : nrm v ^ 2 = Stab.ms v := Real.sq_sqrt (ms_nonneg' v)

lemma nrm_smul (a : ℝ) (v : Fin n → ℝ) : nrm (fun i => a * v i) = |a| * nrm v := by
  unfold nrm Stab.ms
  have : (∑ i, (a * v i) ^ 2) / n = a ^ 2 * ((∑ i, v i ^ 2) / n) := by
    rw [mul_div_assoc', Finset.mul_sum]
    congr 1
    exact Finset.sum_congr rfl fun i _ => by ring
  rw [this, Real.sqrt_mul (sq_nonneg a), Real.sqrt_sq_eq_abs]

lemma abs_avg_le (v w : Fin n → ℝ) : |(∑ i, v i * w i) / n| ≤ nrm v * nrm w := by
  rcases Nat.eq_zero_or_pos n with hn | hn
  · subst hn; simp [nrm, Stab.ms]
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have hcs : (∑ i, v i * w i) ^ 2 ≤ (∑ i, v i ^ 2) * (∑ i, w i ^ 2) :=
    Finset.sum_mul_sq_le_sq_mul_sq _ v w
  have h1 : ((∑ i, v i * w i) / n) ^ 2 ≤ Stab.ms v * Stab.ms w := by
    unfold Stab.ms
    rw [div_pow, div_mul_div_comm, ← sq]
    exact div_le_div_of_nonneg_right hcs (sq_nonneg _)
  have h2 : |(∑ i, v i * w i) / n| = Real.sqrt (((∑ i, v i * w i) / n) ^ 2) := (Real.sqrt_sq_eq_abs _).symm
  rw [h2, nrm, nrm, ← Real.sqrt_mul (ms_nonneg' v)]
  exact Real.sqrt_le_sqrt h1

lemma nrm_add_le (v w : Fin n → ℝ) : nrm (fun i => v i + w i) ≤ nrm v + nrm w := by
  have hcs := abs_avg_le v w
  have h : Stab.ms (fun i => v i + w i) ≤ (nrm v + nrm w) ^ 2 := by
    have e : Stab.ms (fun i => v i + w i) = Stab.ms v + 2 * ((∑ i, v i * w i) / n) + Stab.ms w := by
      unfold Stab.ms
      have : ∑ i, (v i + w i) ^ 2 = ∑ i, v i ^ 2 + 2 * ∑ i, v i * w i + ∑ i, w i ^ 2 := by
        rw [Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
        exact Finset.sum_congr rfl fun i _ => by ring
      rw [this]; ring
    rw [e]
    have := (abs_le.1 hcs).2
    nlinarith [nrm_sq v, nrm_sq w]
  unfold nrm at *
  calc Real.sqrt (Stab.ms fun i => v i + w i) ≤ Real.sqrt ((Real.sqrt (Stab.ms v) + Real.sqrt (Stab.ms w)) ^ 2) :=
        Real.sqrt_le_sqrt h
    _ = _ := Real.sqrt_sq (by positivity)

lemma nrm_le_mul {K : ℝ} (hK : 0 ≤ K) (v w : Fin n → ℝ) (h : ∀ i, |v i| ≤ K * |w i|) :
    nrm v ≤ K * nrm w := by
  unfold nrm Stab.ms
  have h1 : (∑ i, v i ^ 2) / n ≤ K ^ 2 * ((∑ i, w i ^ 2) / n) := by
    rw [mul_div_assoc', Finset.mul_sum]
    refine div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => ?_) (Nat.cast_nonneg n)
    have := h i
    have h2 : |v i| ^ 2 ≤ (K * |w i|) ^ 2 := pow_le_pow_left₀ (abs_nonneg _) this 2
    rw [sq_abs, mul_pow, sq_abs] at h2
    exact h2
  calc Real.sqrt ((∑ i, v i ^ 2) / n) ≤ Real.sqrt (K ^ 2 * ((∑ i, w i ^ 2) / n)) := Real.sqrt_le_sqrt h1
    _ = K * Real.sqrt ((∑ i, w i ^ 2) / n) := by
        rw [Real.sqrt_mul (sq_nonneg K), Real.sqrt_sq hK]

lemma nrm_sub_le (v w : Fin n → ℝ) : nrm (fun i => v i - w i) ≤ nrm v + nrm w := by
  have h := nrm_add_le v (fun i => -1 * w i)
  rw [nrm_smul] at h
  have e : (fun i => v i - w i) = fun i => v i + -1 * w i := funext fun i => by ring
  rw [e]
  simpa using h

/-- The all-ones vector has unit RMS at every positive width. -/
lemma ones_nrm {n : ℕ} (hn : 0 < n) : nrm (fun _ : Fin n => (1 : ℝ)) = 1 := by
  simp [nrm, Stab.ms, Nat.cast_ne_zero.2 hn.ne']

lemma nrm_le_add_sub (u v : Fin n → ℝ) : nrm u ≤ nrm v + nrm (fun i => v i - u i) := by
  have e : u = fun i => v i - (v i - u i) := funext fun i => by ring
  calc nrm u = nrm (fun i => v i - (v i - u i)) := congrArg nrm e
    _ ≤ _ := nrm_sub_le _ _

lemma nrm_linear_le {W : Fin n → Fin n → ℝ} (hW : Stab.OpNormLe (fun i j => W i j / Real.sqrt n) 8)
    (y : Fin n → ℝ) : nrm (Ops.linear (1 / Real.sqrt n) W y) ≤ 8 * nrm y := by
  have h := hW y
  unfold nrm Stab.ms
  have e : ∀ i, Ops.linear (1 / Real.sqrt n) W y i = ∑ j, W i j / Real.sqrt n * y j := by
    intro i
    rw [Ops.linear_apply, Finset.sum_mul]
    exact Finset.sum_congr rfl fun j _ => by ring
  have h1 : (∑ i, Ops.linear (1 / Real.sqrt n) W y i ^ 2) / n ≤ 8 ^ 2 * ((∑ j, y j ^ 2) / n) := by
    rw [mul_div_assoc']
    refine div_le_div_of_nonneg_right ?_ (Nat.cast_nonneg n)
    simpa only [e] using h
  calc Real.sqrt ((∑ i, Ops.linear (1 / Real.sqrt n) W y i ^ 2) / n)
      ≤ Real.sqrt (8 ^ 2 * ((∑ j, y j ^ 2) / n)) := Real.sqrt_le_sqrt h1
    _ = 8 * Real.sqrt ((∑ j, y j ^ 2) / n) := by
        rw [Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq (by norm_num)]

lemma nrm_linearT_le {W : Fin n → Fin n → ℝ} (hW : Stab.OpNormLe (fun i j => W i j / Real.sqrt n) 8)
    (y : Fin n → ℝ) : nrm (Ops.linearT (1 / Real.sqrt n) W y) ≤ 8 * nrm y := by
  have h := Stab.opNormLe_transpose hW y
  unfold nrm Stab.ms
  have e : ∀ j, Ops.linearT (1 / Real.sqrt n) W y j = ∑ i, W i j / Real.sqrt n * y i := by
    intro j
    rw [Ops.linearT_apply, Finset.sum_mul]
    exact Finset.sum_congr rfl fun i _ => by ring
  have h1 : (∑ j, Ops.linearT (1 / Real.sqrt n) W y j ^ 2) / n ≤ 8 ^ 2 * ((∑ j, y j ^ 2) / n) := by
    rw [mul_div_assoc']
    refine div_le_div_of_nonneg_right ?_ (Nat.cast_nonneg n)
    simpa only [e] using h
  calc Real.sqrt ((∑ j, Ops.linearT (1 / Real.sqrt n) W y j ^ 2) / n)
      ≤ Real.sqrt (8 ^ 2 * ((∑ j, y j ^ 2) / n)) := Real.sqrt_le_sqrt h1
    _ = 8 * Real.sqrt ((∑ j, y j ^ 2) / n) := by
        rw [Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq (by norm_num)]

end Nrm

/-! ### Gronwall -/

lemma gronwall {ρ κ : ℝ} (hρ : 1 ≤ ρ) (hκ : 0 ≤ κ) (a : ℕ → ℝ) (L : ℕ)
    (h : ∀ l, l < L → a (l + 1) ≤ ρ * a l + κ) : ∀ l, l ≤ L → a l ≤ ρ ^ l * (a 0 + l * κ) := by
  intro l
  induction l with
  | zero => intro _; simp
  | succ l ih =>
      intro hl
      have h1 := ih (Nat.le_of_succ_le hl)
      have h2 := h l (Nat.lt_of_succ_le hl)
      have hp : 1 ≤ ρ ^ (l + 1) := one_le_pow₀ hρ
      have hρ0 : 0 ≤ ρ := by linarith
      calc a (l + 1) ≤ ρ * a l + κ := h2
        _ ≤ ρ * (ρ ^ l * (a 0 + l * κ)) + κ := by gcongr
        _ ≤ ρ ^ (l + 1) * (a 0 + (l + 1 : ℕ) * κ) := by
            rw [pow_succ]
            push_cast
            have hp' : 1 ≤ ρ ^ l * ρ := by rwa [← pow_succ]
            nlinarith [mul_nonneg hκ (sub_nonneg.2 hp')]


/-! ### The network: forward, backward, one step -/

section Network

variable {act dact dl : ℝ → ℝ} {c ηu ηW ηv : ℝ} {L : ℕ} {n : ℕ}
variable {A Bd Bl : ℝ}

/-- The pointwise bounds on act, act', ℓ'. -/
structure Bounds (act dact dl : ℝ → ℝ) (A Bd Bl : ℝ) : Prop where
  hA : 0 ≤ A
  hBd : 0 ≤ Bd
  hBl : 0 ≤ Bl
  act0 : act 0 = 0
  lipA : ∀ x y, |act x - act y| ≤ A * |x - y|
  bdd : ∀ x, |dact x| ≤ Bd
  bddl : ∀ f, |dl f| ≤ Bl

lemma nrm_act_le (hb : Bounds act dact dl A Bd Bl) (x : Fin n → ℝ) : nrm (fun i => act (x i)) ≤ A * nrm x := by
  refine nrm_le_mul hb.hA _ _ fun i => ?_
  have := hb.lipA (x i) 0
  rwa [hb.act0, sub_zero, sub_zero] at this

lemma nrm_act_sub_le (hb : Bounds act dact dl A Bd Bl) (x y : Fin n → ℝ) :
    nrm (fun i => act (x i) - act (y i)) ≤ A * nrm (fun i => x i - y i) :=
  nrm_le_mul hb.hA _ _ fun i => hb.lipA (x i) (y i)

lemma netX_succ_apply (W : ℕ → Fin n → Fin n → ℝ) (u : Fin n → ℝ) (l : ℕ) (i : Fin n) :
    netX act c W u (l + 1) i
      = netX act c W u l i + c * (Ops.linear (1 / Real.sqrt n) (W l) (fun j => act (netX act c W u l j)) i) := by
  simp [netX, blockMap, Ops.residualAdd]

variable (W : ℕ → Fin n → Fin n → ℝ) (u v : Fin n → ℝ)

lemma nrm_netX_le (hb : Bounds act dact dl A Bd Bl) (hW : ∀ l < L, Stab.OpNormLe (fun i j => W l i j / Real.sqrt n) 8) :
    ∀ l, l ≤ L → nrm (netX act c W u l) ≤ (1 + 8 * |c| * A) ^ l * nrm u := by
  intro l
  induction l with
  | zero => intro _; simp [netX]
  | succ l ih =>
      intro hl
      have h1 := ih (Nat.le_of_succ_le hl)
      have e : netX act c W u (l + 1) = fun i => netX act c W u l i
          + c * Ops.linear (1 / Real.sqrt n) (W l) (fun j => act (netX act c W u l j)) i :=
        funext fun i => netX_succ_apply W u l i
      have h2 := nrm_add_le (netX act c W u l) (fun i => c * Ops.linear (1 / Real.sqrt n) (W l)
        (fun j => act (netX act c W u l j)) i)
      rw [nrm_smul] at h2
      have h3 := nrm_linear_le (hW l (Nat.lt_of_succ_le hl)) (fun j => act (netX act c W u l j))
      have h4 := nrm_act_le hb (netX act c W u l)
      have hpow : 0 ≤ (1 + 8 * |c| * A) ^ l := by have := hb.hA; positivity
      rw [e]
      calc _ ≤ nrm (netX act c W u l) + |c| * nrm (Ops.linear (1 / Real.sqrt n) (W l) (fun j => act (netX act c W u l j))) := h2
        _ ≤ nrm (netX act c W u l) + |c| * (8 * (A * nrm (netX act c W u l))) := by
            gcongr
            exact h3.trans (by gcongr)
        _ = (1 + 8 * |c| * A) * nrm (netX act c W u l) := by ring
        _ ≤ (1 + 8 * |c| * A) * ((1 + 8 * |c| * A) ^ l * nrm u) := by
            gcongr
            have := hb.hA; positivity
        _ = (1 + 8 * |c| * A) ^ (l + 1) * nrm u := by ring

lemma nrm_netDk_le (hb : Bounds act dact dl A Bd Bl) (hW : ∀ l < L, Stab.OpNormLe (fun i j => W l i j / Real.sqrt n) 8) :
    ∀ k, k ≤ L → nrm (netDk act dact dl c L W u v k) ≤ (1 + 8 * |c| * Bd) ^ k * (Bl * nrm v) := by
  intro k
  induction k with
  | zero =>
      intro _
      have : netDk act dact dl c L W u v 0 = fun i => dl (netOut act c L W u v) * v i := rfl
      rw [this, nrm_smul]
      simpa using mul_le_mul_of_nonneg_right (hb.bddl _) (nrm_nonneg v)
  | succ k ih =>
      intro hk
      have h1 := ih (Nat.le_of_succ_le hk)
      have hlt : L - (k + 1) < L := by omega
      have e : netDk act dact dl c L W u v (k + 1) = fun i => netDk act dact dl c L W u v k i
          + c * dact (netX act c W u (L - (k + 1)) i)
            * Ops.linearT (1 / Real.sqrt n) (W (L - (k + 1))) (netDk act dact dl c L W u v k) i := rfl
      have h2 := nrm_add_le (netDk act dact dl c L W u v k) (fun i => c * dact (netX act c W u (L - (k + 1)) i)
        * Ops.linearT (1 / Real.sqrt n) (W (L - (k + 1))) (netDk act dact dl c L W u v k) i)
      have h3 : nrm (fun i => c * dact (netX act c W u (L - (k + 1)) i)
          * Ops.linearT (1 / Real.sqrt n) (W (L - (k + 1))) (netDk act dact dl c L W u v k) i)
          ≤ |c| * Bd * nrm (Ops.linearT (1 / Real.sqrt n) (W (L - (k + 1))) (netDk act dact dl c L W u v k)) := by
        refine nrm_le_mul (mul_nonneg (abs_nonneg c) hb.hBd) _ _ fun i => ?_
        rw [abs_mul, abs_mul]
        have := hb.bdd (netX act c W u (L - (k + 1)) i)
        gcongr
      have h4 := nrm_linearT_le (hW _ hlt) (netDk act dact dl c L W u v k)
      rw [e]
      have hBl' : 0 ≤ (1 + 8 * |c| * Bd) ^ k * (Bl * nrm v) := by
        have := hb.hBd; have := hb.hBl; have := nrm_nonneg v; positivity
      calc _ ≤ nrm (netDk act dact dl c L W u v k) + |c| * Bd * (8 * nrm (netDk act dact dl c L W u v k)) :=
            h2.trans (add_le_add le_rfl (h3.trans (mul_le_mul_of_nonneg_left h4 (mul_nonneg (abs_nonneg c) hb.hBd))))
        _ = (1 + 8 * |c| * Bd) * nrm (netDk act dact dl c L W u v k) := by ring
        _ ≤ (1 + 8 * |c| * Bd) * ((1 + 8 * |c| * Bd) ^ k * (Bl * nrm v)) := by
            gcongr
            have := hb.hBd; positivity
        _ = _ := by ring


end Network

section Step

variable (act dact dl : ℝ → ℝ) (c ηu ηW ηv : ℝ) (L : ℕ) {n : ℕ} (W : ℕ → Fin n → Fin n → ℝ) (u v : Fin n → ℝ)

lemma n_ne_zero' (i : Fin n) : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 (Fin.pos i).ne'

lemma inv_sqrt_sq (n : ℕ) : 1 / Real.sqrt n * (1 / Real.sqrt n) = 1 / (n : ℝ) := by
  rw [div_mul_div_comm, one_mul, Real.mul_self_sqrt (Nat.cast_nonneg _)]

/-- The embedding vector after one step: u − η_u δ_0. -/
lemma step_u (i : Fin n) :
    (netStep act dact dl c L ηu ηW ηv (u, W, v)).1 i = u i - ηu * netDk act dact dl c L W u v L i := by
  have hn := n_ne_zero' i
  simp only [netStep, gradU]
  field_simp

/-- A block after one step acts on y as before, minus its own update ηW c δ_(l+1) ⟨act x_l, y⟩_n. -/
lemma step_blk (l : ℕ) (i : Fin n) (y : Fin n → ℝ) :
    (∑ j, (netStep act dact dl c L ηu ηW ηv (u, W, v)).2.1 l i j * y j) * (1 / Real.sqrt n)
      = (∑ j, W l i j * y j) * (1 / Real.sqrt n)
        - ηW * c * netDk act dact dl c L W u v (L - (l + 1)) i
          * ((∑ j, act (netX act c W u l j) * y j) / n) := by
  have hn := n_ne_zero' i
  have h1 : (n : ℝ) * (1 / (n : ℝ)) = 1 := by field_simp
  have h2 := inv_sqrt_sq n
  have e : ∑ j, (W l i j - ηW * n * (1 / (n : ℝ) * c * netDk act dact dl c L W u v (L - (l + 1)) i
        * act (netX act c W u l j) * (1 / Real.sqrt n))) * y j
      = ∑ j, W l i j * y j - ηW * n * (1 / (n : ℝ)) * c * netDk act dact dl c L W u v (L - (l + 1)) i
        * (1 / Real.sqrt n) * ∑ j, act (netX act c W u l j) * y j := by
    rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun j _ => by ring
  simp only [netStep, gradW]
  rw [e]
  set S := ∑ j, act (netX act c W u l j) * y j
  set δ := netDk act dact dl c L W u v (L - (l + 1)) i
  linear_combination (-(ηW * c * δ * S * n * (1 / (n : ℝ)))) * h2 + (-(ηW * c * δ * S * (1 / (n : ℝ)))) * h1

/-- The same, transposed: y acts from the left. -/
lemma step_blkT (l : ℕ) (j : Fin n) (y : Fin n → ℝ) (hn : (n : ℝ) ≠ 0) :
    (∑ i, y i * (netStep act dact dl c L ηu ηW ηv (u, W, v)).2.1 l i j) * (1 / Real.sqrt n)
      = (∑ i, y i * W l i j) * (1 / Real.sqrt n)
        - ηW * c * act (netX act c W u l j)
          * ((∑ i, netDk act dact dl c L W u v (L - (l + 1)) i * y i) / n) := by
  have h1 : (n : ℝ) * (1 / (n : ℝ)) = 1 := by field_simp
  have h2 := inv_sqrt_sq n
  have e : ∑ i, y i * (W l i j - ηW * n * (1 / (n : ℝ) * c * netDk act dact dl c L W u v (L - (l + 1)) i
        * act (netX act c W u l j) * (1 / Real.sqrt n)))
      = ∑ i, y i * W l i j - ηW * n * (1 / (n : ℝ)) * c * act (netX act c W u l j)
        * (1 / Real.sqrt n) * ∑ i, netDk act dact dl c L W u v (L - (l + 1)) i * y i := by
    rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring
  simp only [netStep, gradW]
  rw [e]
  set S := ∑ i, netDk act dact dl c L W u v (L - (l + 1)) i * y i
  set a := act (netX act c W u l j)
  linear_combination (-(ηW * c * a * S * n * (1 / (n : ℝ)))) * h2 + (-(ηW * c * a * S * (1 / (n : ℝ)))) * h1

/-- The readout weights after one step: v − η_v ℓ'(f) x_L. -/
lemma step_v (i : Fin n) :
    (netStep act dact dl c L ηu ηW ηv (u, W, v)).2.2 i
      = v i - ηv * (dl (netOut act c L W u v) * netX act c W u L i) := by
  have hn := n_ne_zero' i
  simp only [netStep, gradV]
  field_simp

end Step

section StepBound

variable (act dact dl : ℝ → ℝ) (c ηu ηW ηv : ℝ) (L : ℕ) {n : ℕ} (W : ℕ → Fin n → Fin n → ℝ) (u v : Fin n → ℝ)
variable {act dact dl} {c ηu ηW ηv} {L} {A Bd Bl : ℝ}

/-- The stream change over one block (exact). -/
lemma stream_diff (l : ℕ) (i : Fin n) :
    netX act c (netStep act dact dl c L ηu ηW ηv (u, W, v)).2.1 (netStep act dact dl c L ηu ηW ηv (u, W, v)).1 (l + 1) i
      - netX act c W u (l + 1) i
    = (netX act c (netStep act dact dl c L ηu ηW ηv (u, W, v)).2.1 (netStep act dact dl c L ηu ηW ηv (u, W, v)).1 l i
        - netX act c W u l i)
      + c * Ops.linear (1 / Real.sqrt n) (W l) (fun j => act (netX act c (netStep act dact dl c L ηu ηW ηv (u, W, v)).2.1
          (netStep act dact dl c L ηu ηW ηv (u, W, v)).1 l j) - act (netX act c W u l j)) i
      - c * (ηW * c * ((∑ j, act (netX act c W u l j) * act (netX act c (netStep act dact dl c L ηu ηW ηv (u, W, v)).2.1
          (netStep act dact dl c L ηu ηW ηv (u, W, v)).1 l j)) / n)) * netDk act dact dl c L W u v (L - (l + 1)) i := by
  rw [netX_succ_apply, netX_succ_apply]
  simp only [Ops.linear_apply]
  rw [step_blk act dact dl c ηu ηW ηv L W u v l i]
  have : ∑ j, W l i j * (act (netX act c (netStep act dact dl c L ηu ηW ηv (u, W, v)).2.1
        (netStep act dact dl c L ηu ηW ηv (u, W, v)).1 l j) - act (netX act c W u l j))
      = ∑ j, W l i j * act (netX act c (netStep act dact dl c L ηu ηW ηv (u, W, v)).2.1
        (netStep act dact dl c L ηu ηW ηv (u, W, v)).1 l j) - ∑ j, W l i j * act (netX act c W u l j) := by
    rw [← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun j _ => by ring
  rw [this]
  ring

/-- **One SGD step moves the stream by a bounded amount (finite width, deterministic).** On weights whose blocks have
    ‖W_l/√n‖ ≤ 8: with X = (1 + 8|c|A)^L ‖u‖, D = (1 + 8|c|B_d)^L B_ℓ ‖v‖, E = |c|(|η_W||c|) D A²,
    ρ = 1 + 8|c|A + E X and κ = E X²: ‖x_L^1 − x_L^0‖ ≤ ρ^L (|η_u| D + L κ). -/
theorem oneStep_stream (hb : Bounds act dact dl A Bd Bl)
    (hW : ∀ l < L, Stab.OpNormLe (fun i j => W l i j / Real.sqrt n) 8) :
    nrm (fun i => netX act c (netStep act dact dl c L ηu ηW ηv (u, W, v)).2.1
        (netStep act dact dl c L ηu ηW ηv (u, W, v)).1 L i - netX act c W u L i)
      ≤ (1 + 8 * |c| * A + |c| * (|ηW| * |c|) * ((1 + 8 * |c| * Bd) ^ L * (Bl * nrm v)) * (A * A)
          * ((1 + 8 * |c| * A) ^ L * nrm u)) ^ L
        * (|ηu| * ((1 + 8 * |c| * Bd) ^ L * (Bl * nrm v))
          + L * (|c| * (|ηW| * |c|) * ((1 + 8 * |c| * Bd) ^ L * (Bl * nrm v)) * (A * A)
            * ((1 + 8 * |c| * A) ^ L * nrm u) * ((1 + 8 * |c| * A) ^ L * nrm u))) := by
  set st := netStep act dact dl c L ηu ηW ηv (u, W, v) with hst
  have hA := hb.hA
  have hBd := hb.hBd
  have hBl := hb.hBl
  set X := (1 + 8 * |c| * A) ^ L * nrm u with hXdef
  set D := (1 + 8 * |c| * Bd) ^ L * (Bl * nrm v) with hDdef
  set E := |c| * (|ηW| * |c|) * D * (A * A) with hEdef
  have hb1 : 1 ≤ 1 + 8 * |c| * A := by have := abs_nonneg c; nlinarith [mul_nonneg this hA]
  have hb2 : 1 ≤ 1 + 8 * |c| * Bd := by have := abs_nonneg c; nlinarith [mul_nonneg this hBd]
  have hX0 : 0 ≤ X := by have := nrm_nonneg u; positivity
  have hD0 : 0 ≤ D := by have := nrm_nonneg v; positivity
  have hE0 : 0 ≤ E := by positivity
  have hX : ∀ l, l ≤ L → nrm (netX act c W u l) ≤ X := fun l hl =>
    (nrm_netX_le W u hb hW l hl).trans (mul_le_mul_of_nonneg_right (pow_le_pow_right₀ hb1 hl) (nrm_nonneg u))
  have hD : ∀ k, k ≤ L → nrm (netDk act dact dl c L W u v k) ≤ D := fun k hk =>
    (nrm_netDk_le W u v hb hW k hk).trans
      (mul_le_mul_of_nonneg_right (pow_le_pow_right₀ hb2 hk) (mul_nonneg hBl (nrm_nonneg v)))
  set a : ℕ → ℝ := fun l => nrm (fun i => netX act c st.2.1 st.1 l i - netX act c W u l i) with ha
  have hnn : ∀ l, 0 ≤ a l := fun l => nrm_nonneg _
  have ha0 : a 0 ≤ |ηu| * D := by
    have e : (fun i => netX act c st.2.1 st.1 0 i - netX act c W u 0 i)
        = fun i => (-ηu) * netDk act dact dl c L W u v L i := by
      funext i
      show st.1 i - u i = _
      rw [hst, step_u]; ring
    show nrm (fun i => netX act c st.2.1 st.1 0 i - netX act c W u 0 i) ≤ _
    rw [e, nrm_smul, abs_neg]
    exact mul_le_mul_of_nonneg_left (hD L le_rfl) (abs_nonneg _)
  have hrec : ∀ l, l < L → a (l + 1) ≤ (1 + 8 * |c| * A + E * X) * a l + E * X * X := by
    intro l hl
    set x0 := netX act c W u l with hx0
    set x1 := netX act c st.2.1 st.1 l with hx1
    set z0 : Fin n → ℝ := fun j => act (x0 j) with hz0
    set z1 : Fin n → ℝ := fun j => act (x1 j) with hz1
    set δ := netDk act dact dl c L W u v (L - (l + 1)) with hδ
    set ip := (∑ j, act (x0 j) * act (x1 j)) / n with hip
    set Δ : Fin n → ℝ := fun i => x1 i - x0 i with hΔ
    have e : (fun i => netX act c st.2.1 st.1 (l + 1) i - netX act c W u (l + 1) i)
        = fun i => (Δ i + c * Ops.linear (1 / Real.sqrt n) (W l) (fun j => z1 j - z0 j) i)
            + (-(c * (ηW * c * ip))) * δ i := by
      funext i
      rw [stream_diff W u v l i]
      simp only [hΔ, hz0, hz1, hx0, hx1, hip, hδ]
      ring
    have h1 := nrm_add_le (fun i => Δ i + c * Ops.linear (1 / Real.sqrt n) (W l) (fun j => z1 j - z0 j) i)
      (fun i => (-(c * (ηW * c * ip))) * δ i)
    have h2 := nrm_add_le Δ (fun i => c * Ops.linear (1 / Real.sqrt n) (W l) (fun j => z1 j - z0 j) i)
    rw [nrm_smul] at h1 h2
    have h3 := nrm_linear_le (hW l hl) (fun j => z1 j - z0 j)
    have h4 := nrm_act_sub_le hb x1 x0
    have hl' : l ≤ L := hl.le
    have hz0n : nrm z0 ≤ A * X := (nrm_act_le hb x0).trans (mul_le_mul_of_nonneg_left (hX l hl') hA)
    have hx1n : nrm x1 ≤ X + a l := by
      have := nrm_add_le x0 Δ
      have e1 : x1 = fun i => x0 i + Δ i := funext fun i => by simp [hΔ]
      rw [e1]
      exact this.trans (add_le_add (hX l hl') le_rfl)
    have hz1n : nrm z1 ≤ A * (X + a l) := (nrm_act_le hb x1).trans (mul_le_mul_of_nonneg_left hx1n hA)
    have hip1 : |ip| ≤ nrm z0 * nrm z1 := abs_avg_le z0 z1
    have hip2 : |ip| ≤ (A * X) * (A * (X + a l)) :=
      hip1.trans (mul_le_mul hz0n hz1n (nrm_nonneg _) (by positivity))
    have hδn : nrm δ ≤ D := hD _ (by omega)
    have hcoef : |-(c * (ηW * c * ip))| = |c| * (|ηW| * |c|) * |ip| := by
      rw [abs_neg, abs_mul, abs_mul, abs_mul]; ring
    show nrm (fun i => netX act c st.2.1 st.1 (l + 1) i - netX act c W u (l + 1) i) ≤ _
    rw [e]
    have hlin : |c| * nrm (Ops.linear (1 / Real.sqrt n) (W l) (fun j => z1 j - z0 j))
        ≤ |c| * (8 * (A * a l)) := by
      refine mul_le_mul_of_nonneg_left (h3.trans ?_) (abs_nonneg c)
      exact mul_le_mul_of_nonneg_left (by simpa [hΔ, ha] using h4) (by norm_num)
    have hown : |-(c * (ηW * c * ip))| * nrm δ ≤ E * X * (X + a l) := by
      rw [hcoef]
      have hc0 : 0 ≤ |c| * (|ηW| * |c|) := by positivity
      have h5 : |c| * (|ηW| * |c|) * |ip| * nrm δ
          ≤ |c| * (|ηW| * |c|) * ((A * X) * (A * (X + a l))) * D :=
        mul_le_mul (mul_le_mul_of_nonneg_left hip2 hc0) hδn (nrm_nonneg _)
          (mul_nonneg hc0 (mul_nonneg (mul_nonneg hA hX0) (mul_nonneg hA (add_nonneg hX0 (hnn l)))))
      calc _ ≤ _ := h5
        _ = E * X * (X + a l) := by rw [hEdef]; ring
    calc nrm (fun i => (Δ i + c * Ops.linear (1 / Real.sqrt n) (W l) (fun j => z1 j - z0 j) i)
            + (-(c * (ηW * c * ip))) * δ i)
        ≤ nrm (fun i => Δ i + c * Ops.linear (1 / Real.sqrt n) (W l) (fun j => z1 j - z0 j) i)
            + |-(c * (ηW * c * ip))| * nrm δ := h1
      _ ≤ (nrm Δ + |c| * nrm (Ops.linear (1 / Real.sqrt n) (W l) (fun j => z1 j - z0 j)))
            + |-(c * (ηW * c * ip))| * nrm δ := by gcongr
      _ ≤ (a l + |c| * (8 * (A * a l))) + E * X * (X + a l) := by
            gcongr
      _ = (1 + 8 * |c| * A + E * X) * a l + E * X * X := by ring
  have hρ : 1 ≤ 1 + 8 * |c| * A + E * X := by
    have := mul_nonneg hE0 hX0; linarith [mul_nonneg (abs_nonneg c) hA]
  have hκ : 0 ≤ E * X * X := by positivity
  have hg := gronwall hρ hκ a L hrec L le_rfl
  calc nrm (fun i => netX act c st.2.1 st.1 L i - netX act c W u L i) = a L := rfl
    _ ≤ (1 + 8 * |c| * A + E * X) ^ L * (a 0 + L * (E * X * X)) := hg
    _ ≤ (1 + 8 * |c| * A + E * X) ^ L * (|ηu| * D + L * (E * X * X)) := by
        gcongr

lemma pow_le_exp_mul {x : ℝ} (hx : 0 ≤ x) (L : ℕ) : (1 + x) ^ L ≤ Real.exp (L * x) := by
  calc (1 + x) ^ L ≤ Real.exp x ^ L := pow_le_pow_left₀ (by positivity) (by linarith [Real.add_one_le_exp x]) L
    _ = Real.exp (L * x) := by rw [← Real.exp_nat_mul]

/-- **Uniform bound.** If |c| L ≤ S (the engine's multiplier c0 L^-α gives S = c0 L^(1-α), bounded iff α = 1) and
    |c|(|η_W||c|) L ≤ Θ (the engine's SGD rule: c² η_W = c0² η0 / L for every α, Θ = c0² η0), then
    ‖x_L^1 − x_L^0‖ ≤ exp(8 S A + Θ D̄ A² X̄) (|η_u| D̄ + Θ D̄ A² X̄²), D̄ = exp(8 S B_d) B_ℓ ‖v‖, X̄ = exp(8 S A) ‖u‖,
    a bound that does not depend on L or n beyond ‖u‖, ‖v‖. -/
theorem oneStep_uniform (hb : Bounds act dact dl A Bd Bl)
    (hW : ∀ l < L, Stab.OpNormLe (fun i j => W l i j / Real.sqrt n) 8)
    {S Θ : ℝ} (hS : |c| * L ≤ S) (hΘ : |c| * (|ηW| * |c|) * L ≤ Θ) :
    nrm (fun i => netX act c (netStep act dact dl c L ηu ηW ηv (u, W, v)).2.1
        (netStep act dact dl c L ηu ηW ηv (u, W, v)).1 L i - netX act c W u L i)
      ≤ Real.exp (8 * S * A + Θ * (Real.exp (8 * S * Bd) * (Bl * nrm v)) * (A * A) * (Real.exp (8 * S * A) * nrm u))
        * (|ηu| * (Real.exp (8 * S * Bd) * (Bl * nrm v))
          + Θ * (Real.exp (8 * S * Bd) * (Bl * nrm v)) * (A * A) * (Real.exp (8 * S * A) * nrm u)
            * (Real.exp (8 * S * A) * nrm u)) := by
  have h := oneStep_stream (c := c) (ηu := ηu) (ηW := ηW) (ηv := ηv) (act := act) (dact := dact) (dl := dl) (L := L) W u v hb hW
  refine h.trans ?_
  have hA := hb.hA
  have hBd := hb.hBd
  have hBl := hb.hBl
  have hc0 := abs_nonneg c
  have hS0 : 0 ≤ S := (mul_nonneg hc0 (Nat.cast_nonneg L)).trans hS
  have hΘ0 : 0 ≤ Θ := (mul_nonneg (mul_nonneg hc0 (mul_nonneg (abs_nonneg ηW) hc0)) (Nat.cast_nonneg L)).trans hΘ
  set X := (1 + 8 * |c| * A) ^ L * nrm u with hX
  set D := (1 + 8 * |c| * Bd) ^ L * (Bl * nrm v) with hD
  set X' := Real.exp (8 * S * A) * nrm u with hX'
  set D' := Real.exp (8 * S * Bd) * (Bl * nrm v) with hD'
  have hu0 := nrm_nonneg u
  have hv0 := nrm_nonneg v
  have hXX : X ≤ X' := by
    refine mul_le_mul_of_nonneg_right ((pow_le_exp_mul (by positivity) L).trans (Real.exp_le_exp.2 ?_)) hu0
    nlinarith [mul_nonneg hc0 hA]
  have hDD : D ≤ D' := by
    refine mul_le_mul_of_nonneg_right ((pow_le_exp_mul (by positivity) L).trans (Real.exp_le_exp.2 ?_))
      (mul_nonneg hBl hv0)
    nlinarith [mul_nonneg hc0 hBd]
  have hX0 : 0 ≤ X := by positivity
  have hD0 : 0 ≤ D := by positivity
  have hE : (L : ℝ) * (|c| * (|ηW| * |c|) * D * (A * A)) ≤ Θ * D' * (A * A) := by
    have : (L : ℝ) * (|c| * (|ηW| * |c|) * D * (A * A)) = (|c| * (|ηW| * |c|) * L) * D * (A * A) := by ring
    rw [this]
    have h1 : (|c| * (|ηW| * |c|) * L) * D * (A * A) ≤ Θ * D * (A * A) := by gcongr
    exact h1.trans (by gcongr)
  have hρ : (1 + 8 * |c| * A + |c| * (|ηW| * |c|) * D * (A * A) * X) ^ L
      ≤ Real.exp (8 * S * A + Θ * D' * (A * A) * X') := by
    have hx : 0 ≤ 8 * |c| * A + |c| * (|ηW| * |c|) * D * (A * A) * X :=
      add_nonneg (mul_nonneg (mul_nonneg (by norm_num) hc0) hA)
        (mul_nonneg (mul_nonneg (mul_nonneg (mul_nonneg hc0 (mul_nonneg (abs_nonneg ηW) hc0)) hD0)
          (mul_nonneg hA hA)) hX0)
    have hre : 1 + 8 * |c| * A + |c| * (|ηW| * |c|) * D * (A * A) * X
        = 1 + (8 * |c| * A + |c| * (|ηW| * |c|) * D * (A * A) * X) := by ring
    rw [hre]
    refine (pow_le_exp_mul hx L).trans (Real.exp_le_exp.2 ?_)
    have : (L : ℝ) * (8 * |c| * A + |c| * (|ηW| * |c|) * D * (A * A) * X)
        = 8 * (|c| * L) * A + ((L : ℝ) * (|c| * (|ηW| * |c|) * D * (A * A))) * X := by ring
    rw [this]
    have h1 : 8 * (|c| * L) * A ≤ 8 * S * A := by gcongr
    have h2 : ((L : ℝ) * (|c| * (|ηW| * |c|) * D * (A * A))) * X ≤ Θ * D' * (A * A) * X' :=
      mul_le_mul hE hXX hX0 (by positivity)
    linarith
  have hκ : (L : ℝ) * (|c| * (|ηW| * |c|) * D * (A * A) * X * X) ≤ Θ * D' * (A * A) * X' * X' := by
    have : (L : ℝ) * (|c| * (|ηW| * |c|) * D * (A * A) * X * X)
        = ((L : ℝ) * (|c| * (|ηW| * |c|) * D * (A * A))) * X * X := by ring
    rw [this]
    calc ((L : ℝ) * (|c| * (|ηW| * |c|) * D * (A * A))) * X * X ≤ (Θ * D' * (A * A)) * X * X := by gcongr
      _ ≤ (Θ * D' * (A * A)) * X' * X' := by gcongr
  gcongr

end StepBound

end TensorEngine.Programs.ResNet
