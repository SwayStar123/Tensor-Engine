/- The random-stream attention layer at initialisation for ANY number S of positions and ANY stream kernel, the values
   included, and the output projection W_O.

   The program (`Blocks.rgSpec`): d embedding matrices E_c on the basis input (iid N(0, 1) vectors e_c), the stream
   x_p = Σ_c x̂_pc e_c for an arbitrary input matrix x̂ (S x d: the stream kernel is K = x̂ x̂ᵀ, any positive
   semidefinite matrix), queries / keys / values q_p = W_Q x_p, k_p = W_K x_p, v_p = W_V x_p (dense, fresh), and
   y_p = W_O o_p with o_p the executed per-head causal softmax attention.

   `rg_block_limit`: for every bounded continuous statistic H of one head's query, key and value rows (block statistic
   pseudo-Lipschitz), the master theorem's limit is the Gaussian integral E H(x̂ ζ) with ζ iid N(0, 1): per channel the
   rows are N(0, K). Proof: for one head the stream array and that head's weights are independent iid arrays
   (`rg_joint_law`); given the stream the head's rows are x̂ A ζ with A Aᵀ the empirical Gram G of the e_c, whose law is
   that of x̂ L ζ' with L the Cholesky coefficients of G (`map_rows_eq`, `gram_chol`: no nondegeneracy needed); G → I in
   probability, L(G) → L(I) = I (`cholRec_cvp`), and bounded convergence. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Finset.Basic
import Mathlib.LinearAlgebra.Matrix.BilinearForm
import Mathlib.MeasureTheory.Measure.MeasureSpaceDef
import TensorEngine.Proofs.Blocks.CondGauss
import TensorEngine.Proofs.Blocks.TrainAllExec
import Mathlib.Analysis.Matrix.Order

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Blocks

open Programs
open Limits (PseudoLipschitz)

/-! ### The program -/

/-- Matrix of instruction k: E_c (k < d), W_Q = d, W_K = d + 1, W_V = d + 2, W_O = d + 3. -/
def rgMatN (S d k : ℕ) : ℕ :=
  if k < d then k else if k < d + S then d else if k < d + 2 * S then d + 1 else if k < d + 3 * S then d + 2 else d + 3

lemma rgMatN_lt (S d k : ℕ) : rgMatN S d k < d + 4 := by
  unfold rgMatN
  split_ifs <;> omega

def rgMat (S d k : ℕ) : Fin (d + 4) := ⟨rgMatN S d k, rgMatN_lt S d k⟩

section Inputs

variable {k : ℕ} (S d dh : ℕ) (τ : ℝ) (xh : Fin S → Fin d → ℝ) (u : Fin k → Fin dh → ℝ)

/-- The stream at position p (channel b of the block): Σ_c x̂_pc e_c. -/
def rgStream (p : ℕ) (b : Fin dh) : ℝ := if hp : p < S then ∑ c : Fin d, xh ⟨p, hp⟩ c * rdc u c b else 0

/-- The per-head query (a = 0), key (1), value (2) arrays read from the rows. -/
def rgArr (a : ℕ) : Fin S → Fin dh → ℝ := fun p c => rdc u (d + a * S + p) c

/-- The attention output of position p. -/
def rgOut (p : ℕ) (b : Fin dh) : ℝ :=
  if hp : p < S then headOut S dh τ (rgArr S d dh u 0) (rgArr S d dh u 1) (rgArr S d dh u 2) ⟨p, hp⟩ b else 0

/-- The input of instruction k: the constant 1 (embeddings, k < d), the stream (q, k, v), the head output (W_O). -/
def rgPhi (b : Fin dh) : ℝ :=
  if k < d then 1
  else if k < d + 3 * S then rgStream S d dh xh u ((k - d) % S) b
  else if k < d + 4 * S then rgOut S d dh τ u (k - (d + 3 * S)) b
  else 0

end Inputs

/-- The random-stream attention layer (S positions, stream kernel x̂ x̂ᵀ) with its output projection. -/
def rgSpec (S d dh : ℕ) (τ : ℝ) (xh : Fin S → Fin d → ℝ) (hdh : 0 < dh) : Spec dh :=
  Spec.mk' (d + 4) (fun _ => dh) (fun _ => dh) (rgMat S d) (fun _ => false) (fun _ => 1)
    (fun k _ u b => rgPhi S d dh τ xh u b) (fun _ _ _ => 0) hdh (fun _ => le_rfl) (fun _ => le_rfl)

lemma rgSpec_blockPL (S d dh : ℕ) (τ : ℝ) (xh : Fin S → Fin d → ℝ) (hdh : 0 < dh) :
    BlockPL (rgSpec S d dh τ xh hdh) := by
  intro k
  refine ⟨fun b => ?_, ⟨0, 0, pl_const 0⟩⟩
  show PLx (fun v : Fin (k + k * dh) → ℝ => rgPhi S d dh τ xh (viewB v) b)
  unfold rgPhi
  by_cases h1 : k < d
  · simp only [if_pos h1]
    exact PLx.const _
  simp only [if_neg h1]
  by_cases h2 : k < d + 3 * S
  · simp only [if_pos h2]
    unfold rgStream
    split_ifs
    · exact PLx.sum _ fun c _ => (PLx.const _).mul (plx_rdc _ _ _ _)
    · exact PLx.const 0
  simp only [if_neg h2]
  by_cases h3 : k < d + 4 * S
  · simp only [if_pos h3]
    unfold rgOut
    split_ifs
    · exact plx_headOut τ (fun v => rgArr S d dh (viewB v) 0) (fun v => rgArr S d dh (viewB v) 1)
        (fun v => rgArr S d dh (viewB v) 2) (fun _ _ => plx_rdc _ _ _ _) (fun _ _ => plx_rdc _ _ _ _)
        (fun _ _ => plx_rdc _ _ _ _) _ _
    · exact PLx.const 0
  simp only [if_neg h3]
  exact PLx.const 0

lemma rgSpec_momentFree (S d dh : ℕ) (τ : ℝ) (xh : Fin S → Fin d → ℝ) (hdh : 0 < dh) :
    BlockMomentFree (rgSpec S d dh τ xh hdh) := by
  intro k m m' u b
  rfl

/-- The query (a = 0), key (1), value (2) rows of one head (block rows d + a S + p). -/
def qkvRows {S d dh : ℕ} (r : Fin (d + 4 * S) → Fin dh → ℝ) : Fin 3 → Fin S → Fin dh → ℝ :=
  fun a p c => r ⟨d + a * S + p, by have := a.isLt; have := p.isLt; interval_cases (a : ℕ) <;> omega⟩ c


lemma rgMat_qkv {S d : ℕ} (a : ℕ) (ha : a < 3) (p : Fin S) :
    rgMat S d (d + a * S + p) = ⟨d + a, by omega⟩ := Fin.ext (by
  show rgMatN S d (d + a * S + p) = d + a
  have := p.isLt
  unfold rgMatN
  interval_cases a
  · rw [if_neg (by omega), if_pos (by omega)]
    simp
  · rw [if_neg (by omega), if_neg (by omega), if_pos (by omega)]
  · rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), if_pos (by omega)])

/-! ### The rows of the executed program -/

section Rows

variable {S d dh : ℕ} {τ : ℝ} {xh : Fin S → Fin d → ℝ} {hdh : 0 < dh} {m : ℕ}
  (W : DIdx (rgSpec S d dh τ xh hdh) m → ℝ)

lemma rg_row {t K : ℕ} (ht : t < K) (j : Fin m) (c : Fin dh) :
    bvars (rgSpec S d dh τ xh hdh) m W K j ⟨t, ht⟩ c
      = Ops.linear (cn dh m) (wblk W (rgMat S d t))
          (mg fun j' b => rgPhi S d dh τ xh (bvars (rgSpec S d dh τ xh hdh) m W t j') b) (finProdFinEquiv (j, c)) := by
  rw [bvars_col _ m W ht j]
  have hfl : flatIn (D := dh) m dh (binp (rgSpec S d dh τ xh hdh) m (bvars (rgSpec S d dh τ xh hdh) m W t))
      = mg fun j' b => rgPhi S d dh τ xh (bvars (rgSpec S d dh τ xh hdh) m W t j') b := by
    funext i
    unfold flatIn mg
    rw [dif_pos (finProdFinEquiv.symm i).2.isLt]
    show 1 * _ = _
    rw [one_mul]
    rfl
  unfold bnext
  have htr : ¬ (rgSpec S d dh τ xh hdh).tr t = true := Bool.false_ne_true
  rw [if_neg htr]
  unfold readOut
  split_ifs with h
  swap
  · exact absurd c.isLt h
  change Ops.linear (cn dh m) (wblk W (rgMat S d t)) (flatIn (D := dh) m dh
    (binp (rgSpec S d dh τ xh hdh) m (bvars (rgSpec S d dh τ xh hdh) m W t))) _ = _
  rw [hfl]
  rfl

/-- The flat embedding vector c: e_c(i) = (1/√n) Σ_q E_c[i, q]. -/
def rgE (c : Fin d) (i : Fin (m * dh)) : ℝ :=
  (∑ q : Fin (m * dh), W ⟨⟨c, show (c : ℕ) < d + 4 by omega⟩, i, q⟩) * cn dh m

/-- The flat stream vector of position p: x_p = Σ_c x̂_pc e_c. -/
def rgX (p : Fin S) (i : Fin (m * dh)) : ℝ := ∑ c, xh p c * rgE W c i

lemma rg_e (c : Fin d) {K : ℕ} (hc : (c : ℕ) < K) (j : Fin m) (b : Fin dh) :
    bvars (rgSpec S d dh τ xh hdh) m W K j ⟨c, hc⟩ b = rgE W c (finProdFinEquiv (j, b)) := by
  rw [rg_row]
  have hm : rgMat S d c = ⟨c, show (c : ℕ) < d + 4 by omega⟩ := Fin.ext (by
    show rgMatN S d c = c
    unfold rgMatN
    rw [if_pos c.isLt])
  rw [hm, Ops.linear_apply]
  have h1 : ∀ q : Fin (m * dh), (mg fun j' b => rgPhi S d dh τ xh (bvars (rgSpec S d dh τ xh hdh) m W c j') b) q = 1 := by
    intro q
    unfold mg rgPhi
    dsimp only
    rw [if_pos c.isLt]
  unfold rgE
  congr 1
  refine Finset.sum_congr rfl fun q _ => ?_
  calc _ = W ⟨⟨c, show (c : ℕ) < d + 4 by omega⟩, finProdFinEquiv (j, b), q⟩ * 1 := by
        congr 1
        exact h1 q
    _ = _ := mul_one _

lemma rg_stream_in {t : ℕ} (h1 : d ≤ t) (h2 : t < d + 3 * S) (hp : (t - d) % S < S) :
    (mg fun j' b => rgPhi S d dh τ xh (bvars (rgSpec S d dh τ xh hdh) m W t j') b)
      = rgX W ⟨(t - d) % S, hp⟩ := by
  funext i
  unfold mg rgPhi
  dsimp only
  rw [if_neg (by omega), if_pos h2]
  unfold rgStream
  rw [dif_pos hp]
  unfold rgX
  refine Finset.sum_congr rfl fun c _ => ?_
  congr 1
  unfold rdc
  rw [dif_pos (by omega), dif_pos (finProdFinEquiv.symm i).2.isLt, rg_e]
  simp only [Fin.eta, Prod.mk.eta, Equiv.apply_symm_apply]

/-- Rows d + a S + p: queries (a = 0), keys (1), values (2) of the stream. -/
lemma rg_qkv (a : ℕ) (ha : a < 3) (p : Fin S) {K : ℕ} (hK : d + 3 * S ≤ K) (j : Fin m) (b : Fin dh) :
    bvars (rgSpec S d dh τ xh hdh) m W K j ⟨d + a * S + p, by have := p.isLt; interval_cases a <;> omega⟩ b
      = (∑ i, W ⟨⟨d + a, show d + a < d + 4 by omega⟩, finProdFinEquiv (j, b), i⟩ * rgX W p i) * cn dh m := by
  have hp := p.isLt
  rw [rg_row W (t := d + a * S + p) (K := K), rgMat_qkv a ha p, Ops.linear_apply]
  have hmod : (d + a * S + p - d) % S = p := by
    rw [show d + a * S + (p : ℕ) - d = p + a * S by omega, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hp]
  have hin : ∀ i : Fin (m * dh),
      (mg fun j' b => rgPhi S d dh τ xh (bvars (rgSpec S d dh τ xh hdh) m W (d + a * S + p) j') b) i = rgX W p i := by
    intro i
    rw [rg_stream_in W (t := d + a * S + p) (by omega) (by interval_cases a <;> omega) (by rw [hmod]; exact hp)]
    have hpp : (⟨(d + a * S + p - d) % S, by rw [hmod]; exact hp⟩ : Fin S) = p := Fin.ext hmod
    rw [hpp]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  congr 1
  exact hin i

end Rows


/-! ### One head: the stream vectors and the head's weights are independent iid arrays -/

section Joint

variable (S d dh : ℕ) (τ : ℝ) (xh : Fin S → Fin d → ℝ) (hdh : 0 < dh) (m : ℕ)

/-- The row slots of one head: (query / key / value, channel). -/
abbrev RIdx (dh : ℕ) : Type := Fin 3 × Fin dh

/-- The weight (a, b, i) of head j: entry ((j, b), i) of W_Q / W_K / W_V. -/
def rgIdx (j : Fin m) (x : RIdx dh × Fin (m * dh)) : DIdx (rgSpec S d dh τ xh hdh) m :=
  ⟨⟨d + x.1.1, show d + (x.1.1 : ℕ) < d + 4 by omega⟩, finProdFinEquiv (j, x.1.2), x.2⟩

/-- The weights summed into the coordinates of the joint array: row i of E_c, and the selected weights of head j. -/
def rgT (j : Fin m) : (Fin d × Fin (m * dh)) ⊕ (RIdx dh × Fin (m * dh)) → Finset (DIdx (rgSpec S d dh τ xh hdh) m)
  | .inl ci => (Finset.univ : Finset (Fin (m * dh))).image
      (fun q => (⟨⟨ci.1, show (ci.1 : ℕ) < d + 4 by omega⟩, ci.2, q⟩ : DIdx (rgSpec S d dh τ xh hdh) m))
  | .inr x => {rgIdx S d dh τ xh hdh m j x}

lemma rgT_inl_card (j : Fin m) (ci : Fin d × Fin (m * dh)) : (rgT S d dh τ xh hdh m j (.inl ci)).card = m * dh := by
  unfold rgT
  rw [Finset.card_image_of_injective _ (fun a b h => by
    simp only [Sigma.mk.inj_iff, heq_eq_eq] at h
    exact (Prod.mk.inj h.2).2)]
  simp

lemma rgT_card_pos (hm : 0 < m) (j : Fin m) (ι : (Fin d × Fin (m * dh)) ⊕ (RIdx dh × Fin (m * dh))) :
    0 < (rgT S d dh τ xh hdh m j ι).card := by
  rcases ι with ci | x
  · rw [rgT_inl_card]
    exact Nat.mul_pos hm hdh
  · simp [rgT]

lemma rgIdx_injective (j : Fin m) : Function.Injective (rgIdx S d dh τ xh hdh m j) := by
  rintro ⟨⟨a, b⟩, i⟩ ⟨⟨a', b'⟩, i'⟩ h
  have h1 := congrArg (fun w : DIdx (rgSpec S d dh τ xh hdh) m => ((w.1 : Fin (d + 4)) : ℕ)) h
  simp only [rgIdx] at h1
  have ha : a = a' := Fin.ext (by omega)
  subst ha
  have h2 := congrArg (fun w : DIdx (rgSpec S d dh τ xh hdh) m => ((w.2.1 : ℕ), (w.2.2 : ℕ))) h
  dsimp only [rgIdx] at h2
  obtain ⟨h3, h4⟩ := Prod.mk.inj h2
  have hb : b = b' := by
    have := finProdFinEquiv.injective (Fin.ext h3 : (finProdFinEquiv (j, b) : Fin (m * dh)) = finProdFinEquiv (j, b'))
    exact (Prod.mk.inj this).2
  rw [hb, Fin.ext h4]

lemma rgT_disjoint (j : Fin m) (ι ι' : (Fin d × Fin (m * dh)) ⊕ (RIdx dh × Fin (m * dh))) (h : ι ≠ ι') :
    Disjoint (rgT S d dh τ xh hdh m j ι) (rgT S d dh τ xh hdh m j ι') := by
  rw [Finset.disjoint_left]
  intro w hw hw'
  rcases ι with ⟨c, i⟩ | x <;> rcases ι' with ⟨c', i'⟩ | x'
  · unfold rgT at hw hw'
    obtain ⟨q1, _, rfl⟩ := Finset.mem_image.1 hw
    obtain ⟨q2, _, h2⟩ := Finset.mem_image.1 hw'
    have hv := congrArg (fun w : DIdx (rgSpec S d dh τ xh hdh) m => (((w.1 : Fin (d + 4)) : ℕ), ((w.2.1 : ℕ)))) h2
    simp only [Prod.mk.injEq] at hv
    exact h (by rw [Sum.inl.injEq, Prod.mk.injEq]; exact ⟨Fin.ext hv.1.symm, Fin.ext hv.2.symm⟩)
  · unfold rgT at hw hw'
    obtain ⟨q1, _, rfl⟩ := Finset.mem_image.1 hw
    rw [Finset.mem_singleton] at hw'
    have h1 := congrArg (fun w : DIdx (rgSpec S d dh τ xh hdh) m => ((w.1 : Fin (d + 4)) : ℕ)) hw'
    simp only [rgIdx] at h1
    have := c.isLt
    omega
  · unfold rgT at hw hw'
    obtain ⟨q1, _, rfl⟩ := Finset.mem_image.1 hw'
    rw [Finset.mem_singleton] at hw
    have h1 := congrArg (fun w : DIdx (rgSpec S d dh τ xh hdh) m => ((w.1 : Fin (d + 4)) : ℕ)) hw
    simp only [rgIdx] at h1
    have := c'.isLt
    omega
  · unfold rgT at hw hw'
    rw [Finset.mem_singleton] at hw hw'
    exact h (by rw [Sum.inr.injEq]; exact rgIdx_injective S d dh τ xh hdh m j (hw.symm.trans hw'))

/-- The embedding coordinates (all heads) and the query / key / value weights of head j. -/
def rgTheta (j : Fin m) (W : DIdx (rgSpec S d dh τ xh hdh) m → ℝ) :
    (Fin d × Fin (m * dh) → ℝ) × (RIdx dh × Fin (m * dh) → ℝ) :=
  (fun ci => (∑ q : Fin (m * dh), W ⟨⟨ci.1, show (ci.1 : ℕ) < d + 4 by omega⟩, ci.2, q⟩) / Real.sqrt ((m * dh : ℕ) : ℝ),
   fun x => W (rgIdx S d dh τ xh hdh m j x))

lemma rgTheta_eq (j : Fin m) (W : DIdx (rgSpec S d dh τ xh hdh) m → ℝ) :
    rgTheta S d dh τ xh hdh m j W
      = MeasurableEquiv.sumPiEquivProdPi (fun _ : (Fin d × Fin (m * dh)) ⊕ (RIdx dh × Fin (m * dh)) => ℝ)
        (fun ι => (∑ w ∈ rgT S d dh τ xh hdh m j ι, W w) / Real.sqrt (rgT S d dh τ xh hdh m j ι).card) := by
  refine Prod.ext (funext fun ci => ?_) (funext fun x => ?_)
  · show _ = (∑ w ∈ rgT S d dh τ xh hdh m j (.inl ci), W w) / Real.sqrt (rgT S d dh τ xh hdh m j (.inl ci)).card
    rw [rgT_inl_card]
    unfold rgT
    rw [Finset.sum_image (fun a _ b _ h => by
      simp only [Sigma.mk.inj_iff, heq_eq_eq] at h
      exact (Prod.mk.inj h.2).2)]
    rfl
  · show W (rgIdx S d dh τ xh hdh m j x)
      = (∑ w ∈ rgT S d dh τ xh hdh m j (.inr x), W w) / Real.sqrt (rgT S d dh τ xh hdh m j (.inr x)).card
    simp [rgT]

lemma measurable_rgTheta (j : Fin m) : Measurable (rgTheta S d dh τ xh hdh m j) := by
  refine Measurable.prodMk ?_ ?_
  · exact measurable_pi_iff.2 fun ci => (Finset.measurable_sum _ fun q _ => measurable_pi_apply
      (⟨⟨ci.1, show (ci.1 : ℕ) < d + 4 by omega⟩, ci.2, q⟩ : DIdx (rgSpec S d dh τ xh hdh) m)).div_const _
  · exact measurable_pi_iff.2 fun x => measurable_pi_apply _

/-- **The embedding coordinates and the query / key / value weights of a head are independent iid N(0, 1) arrays.** -/
theorem rg_joint_law (hm : 0 < m) (j : Fin m) :
    (denseLaw (rgSpec S d dh τ xh hdh) m).map (rgTheta S d dh τ xh hdh m j)
      = (stdG (Fin d × Fin (m * dh))).prod (stdG (RIdx dh × Fin (m * dh))) := by
  have h1 := map_sel_sum_var (A := DIdx (rgSpec S d dh τ xh hdh) m)
    (ι := (Fin d × Fin (m * dh)) ⊕ (RIdx dh × Fin (m * dh)))
    (rgT S d dh τ xh hdh m j) (rgT_card_pos S d dh τ xh hdh m hm j) (rgT_disjoint S d dh τ xh hdh m j)
  have hflat : Measurable (fun (x : DIdx (rgSpec S d dh τ xh hdh) m → ℝ)
      (ι : (Fin d × Fin (m * dh)) ⊕ (RIdx dh × Fin (m * dh))) =>
      (∑ a ∈ rgT S d dh τ xh hdh m j ι, x a) / Real.sqrt (rgT S d dh τ xh hdh m j ι).card) :=
    measurable_pi_iff.2 fun ι => (Finset.measurable_sum _ fun a _ => measurable_pi_apply a).div_const _
  have hsplit : MeasurePreserving
      (MeasurableEquiv.sumPiEquivProdPi (fun _ : (Fin d × Fin (m * dh)) ⊕ (RIdx dh × Fin (m * dh)) => ℝ))
      (stdG ((Fin d × Fin (m * dh)) ⊕ (RIdx dh × Fin (m * dh))))
      ((stdG (Fin d × Fin (m * dh))).prod (stdG (RIdx dh × Fin (m * dh)))) :=
    measurePreserving_sumPiEquivProdPi (X := fun _ : (Fin d × Fin (m * dh)) ⊕ (RIdx dh × Fin (m * dh)) => ℝ)
      (fun _ => gaussianReal 0 1)
  have e : rgTheta S d dh τ xh hdh m j
      = (MeasurableEquiv.sumPiEquivProdPi (fun _ : (Fin d × Fin (m * dh)) ⊕ (RIdx dh × Fin (m * dh)) => ℝ)) ∘
        (fun (x : DIdx (rgSpec S d dh τ xh hdh) m → ℝ) (ι : (Fin d × Fin (m * dh)) ⊕ (RIdx dh × Fin (m * dh))) =>
          (∑ a ∈ rgT S d dh τ xh hdh m j ι, x a) / Real.sqrt (rgT S d dh τ xh hdh m j ι).card) := by
    funext W
    exact rgTheta_eq S d dh τ xh hdh m j W
  rw [e, ← Measure.map_map hsplit.measurable hflat]
  have hd : denseLaw (rgSpec S d dh τ xh hdh) m = stdG (DIdx (rgSpec S d dh τ xh hdh) m) := rfl
  rw [hd, h1, hsplit.map_eq]

/-- The head statistic as a function of the rows on the embedding vectors: the rows of position p are
    Σ_c x̂_pc Y(·, c). -/
def mixH (H : (Fin 3 → Fin S → Fin dh → ℝ) → ℝ) (Y : RIdx dh × Fin d → ℝ) : ℝ :=
  H (fun a p b => ∑ c, xh p c * Y ((a, b), c))

lemma continuous_mixH {H : (Fin 3 → Fin S → Fin dh → ℝ) → ℝ} (hH : Continuous H) : Continuous (mixH S d dh xh H) := by
  unfold mixH
  exact hH.comp (continuous_pi fun a => continuous_pi fun p => continuous_pi fun b =>
    continuous_finsetSum _ fun c _ => continuous_const.mul (continuous_apply _))

/-- **The rows of one head are the mixed fresh rows on the embedding vectors.** -/
lemma rg_rows (j : Fin m) (W : DIdx (rgSpec S d dh τ xh hdh) m → ℝ) :
    qkvRows (bvars (rgSpec S d dh τ xh hdh) m W (d + 4 * S) j)
      = fun a p b => ∑ c, xh p c * yRows (rgTheta S d dh τ xh hdh m j W).2 (rgTheta S d dh τ xh hdh m j W).1 ((a, b), c) := by
  funext a p b
  have e := rg_qkv W a a.isLt p (K := d + 4 * S) (by omega) j b
  have e2 : qkvRows (bvars (rgSpec S d dh τ xh hdh) m W (d + 4 * S) j) a p b
      = bvars (rgSpec S d dh τ xh hdh) m W (d + 4 * S) j
          ⟨d + (a : ℕ) * S + p, by
            have h1 := p.isLt
            have h2 : (a : ℕ) * S ≤ 2 * S := Nat.mul_le_mul_right S (by omega)
            omega⟩ b := rfl
  rw [e2, e]
  unfold rgX rgE yRows rgTheta rgIdx
  simp only [Finset.mul_sum, Finset.sum_mul, Finset.sum_div, div_eq_mul_inv, one_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun c _ => Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun q _ => ?_
  ring

/-- **One head of the random-stream program: embedding coordinates outside, the head's weights inside.** -/
theorem rg_block_integral (hm : 0 < m) (j : Fin m) (H : (Fin 3 → Fin S → Fin dh → ℝ) → ℝ) (hH : Continuous H)
    {B : ℝ} (hB : ∀ y, |H y| ≤ B) :
    ∫ W, H (qkvRows (bvars (rgSpec S d dh τ xh hdh) m W (d + 4 * S) j)) ∂(denseLaw (rgSpec S d dh τ xh hdh) m)
      = ∫ X, ∫ Z, mixH S d dh xh H (yRows Z X) ∂(stdG (RIdx dh × Fin (m * dh))) ∂(stdG (Fin d × Fin (m * dh))) := by
  haveI : IsProbabilityMeasure (stdG (Fin d × Fin (m * dh))) := by unfold stdG; infer_instance
  haveI : IsProbabilityMeasure (stdG (RIdx dh × Fin (m * dh))) := by unfold stdG; infer_instance
  let G : (Fin d × Fin (m * dh) → ℝ) × (RIdx dh × Fin (m * dh) → ℝ) → ℝ := fun x => mixH S d dh xh H (yRows x.2 x.1)
  have hyc : Continuous (fun x : (Fin d × Fin (m * dh) → ℝ) × (RIdx dh × Fin (m * dh) → ℝ) => yRows x.2 x.1) :=
    continuous_pi fun rc => by
      unfold yRows
      refine (continuous_finsetSum _ fun i _ => Continuous.mul ?_ ?_).div_const _
      · exact (continuous_apply (rc.1, i)).comp continuous_snd
      · exact (continuous_apply (rc.2, i)).comp continuous_fst
  have hG : Continuous G := (continuous_mixH S d dh xh hH).comp hyc
  have e : ∀ W, H (qkvRows (bvars (rgSpec S d dh τ xh hdh) m W (d + 4 * S) j)) = G (rgTheta S d dh τ xh hdh m j W) :=
    fun W => by rw [rg_rows]; rfl
  simp_rw [e]
  rw [← integral_map (measurable_rgTheta S d dh τ xh hdh m j).aemeasurable hG.aestronglyMeasurable,
    rg_joint_law S d dh τ xh hdh m hm j]
  have hi : Integrable G ((stdG (Fin d × Fin (m * dh))).prod (stdG (RIdx dh × Fin (m * dh)))) :=
    Integrable.of_bound hG.aestronglyMeasurable B (Eventually.of_forall fun x => by
      rw [Real.norm_eq_abs]; exact hB _)
  exact integral_prod _ hi

end Joint


/-! ### The limit -/

section Main

variable (S d dh : ℕ) (τ : ℝ) (xh : Fin S → Fin d → ℝ) (hdh : 0 < dh)

/-- **The limit of the random-stream layer at initialisation, S positions, any stream kernel.** For a bounded
    continuous statistic H of one head's query, key and value rows whose block statistic is pseudo-Lipschitz, the
    master-theorem limit of the real network (stream x_p = Σ_c x̂_pc e_c with e_c rows of the base program, queries /
    keys / values = fresh dense matrices applied to those RANDOM vectors) is the Gaussian integral E H(x̂ ζ), ζ iid
    N(0, 1): per (query / key / value, channel) the rows over the positions are N(0, x̂ x̂ᵀ). -/
theorem rg_block_limit (H : (Fin 3 → Fin S → Fin dh → ℝ) → ℝ) (hH : Continuous H) {B : ℝ} (hB0 : 0 ≤ B)
    (hB : ∀ y, |H y| ≤ B)
    (hPL : ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (blockFlat (fun r : Fin (d + 4 * S) → Fin dh → ℝ => H (qkvRows r))) L p) :
    blockLimit (rgSpec S d dh τ xh hdh) (d + 4 * S) (fun r => H (qkvRows r))
      = ∫ ζ, H (fun a p b => ∑ c, xh p c * ζ ((a, b), c)) ∂(stdG (RIdx dh × Fin d)) := by
  haveI : ∀ m, IsProbabilityMeasure (denseLaw (rgSpec S d dh τ xh hdh) m) := fun m => denseLaw_prob _ m
  set L := blockLimit (rgSpec S d dh τ xh hdh) (d + 4 * S) (fun r => H (qkvRows r)) with hL
  have hyc : ∀ m : ℕ, Continuous (fun x : (Fin d × Fin (m * dh) → ℝ) × (RIdx dh × Fin (m * dh) → ℝ) =>
      yRows x.2 x.1) := fun m =>
    continuous_pi fun rc => by
      unfold yRows
      refine (continuous_finsetSum _ fun i _ => Continuous.mul ?_ ?_).div_const _
      · exact (continuous_apply (rc.1, i)).comp continuous_snd
      · exact (continuous_apply (rc.2, i)).comp continuous_fst
  have hmeasJ : ∀ (m : ℕ) (j : Fin m), Measurable (fun W : DIdx (rgSpec S d dh τ xh hdh) m → ℝ =>
      H (qkvRows (bvars (rgSpec S d dh τ xh hdh) m W (d + 4 * S) j))) := by
    intro m j
    have e : (fun W : DIdx (rgSpec S d dh τ xh hdh) m → ℝ => H (qkvRows (bvars (rgSpec S d dh τ xh hdh) m W (d + 4 * S) j)))
        = (fun x : (Fin d × Fin (m * dh) → ℝ) × (RIdx dh × Fin (m * dh) → ℝ) => mixH S d dh xh H (yRows x.2 x.1)) ∘
          rgTheta S d dh τ xh hdh m j :=
      funext fun W => by simp only [Function.comp]; rw [rg_rows]; rfl
    rw [e]
    exact ((continuous_mixH S d dh xh hH).comp (hyc m)).measurable.comp (measurable_rgTheta S d dh τ xh hdh m j)
  have hbound : ∀ (m : ℕ) (W : DIdx (rgSpec S d dh τ xh hdh) m → ℝ),
      |(∑ j, H (qkvRows (bvars (rgSpec S d dh τ xh hdh) m W (d + 4 * S) j))) / m| ≤ B := by
    intro m W
    rcases Nat.eq_zero_or_pos m with h0 | hm
    · subst h0
      simpa using hB0
    · have hm' : (0 : ℝ) < m := by exact_mod_cast hm
      rw [abs_div, abs_of_pos hm', div_le_iff₀ hm']
      refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
      calc ∑ j, |H (qkvRows (bvars (rgSpec S d dh τ xh hdh) m W (d + 4 * S) j))| ≤ ∑ _j : Fin m, B :=
            Finset.sum_le_sum fun j _ => hB _
        _ = B * m := by simp [mul_comm]
  -- (1) the master theorem and bounded convergence
  have h1 : Tendsto (fun m : ℕ => ∫ W, (∑ j, H (qkvRows (bvars (rgSpec S d dh τ xh hdh) m W (d + 4 * S) j))) / m
      ∂(denseLaw (rgSpec S d dh τ xh hdh) m)) atTop (𝓝 L) := by
    refine integral_tendsto_of_cvp (fun m : ℕ => denseLaw (rgSpec S d dh τ xh hdh) m)
      (fun m W => (∑ j, H (qkvRows (bvars (rgSpec S d dh τ xh hdh) m W (d + 4 * S) j))) / m)
      (fun m => (Finset.measurable_sum _ fun j _ => hmeasJ m j).div_const _) hB0 hbound ?_
    intro ε hε
    exact block_master_free (rgSpec S d dh τ xh hdh) (rgSpec_blockPL S d dh τ xh hdh)
      (rgSpec_momentFree S d dh τ xh hdh) (d + 4 * S) (fun r => H (qkvRows r)) hPL ε hε
  -- (2) the explicit evaluation
  have h2 : Tendsto (fun m : ℕ => ∫ W, (∑ j, H (qkvRows (bvars (rgSpec S d dh τ xh hdh) m W (d + 4 * S) j))) / m
      ∂(denseLaw (rgSpec S d dh τ xh hdh) m)) atTop
      (𝓝 (∫ ζ, H (fun a p b => ∑ c, xh p c * ζ ((a, b), c)) ∂(stdG (RIdx dh × Fin d)))) := by
    refine (cond_rows_limit hdh (mixH S d dh xh H) (continuous_mixH S d dh xh hH) hB0 (fun y => hB _)).congr' ?_
    filter_upwards [eventually_gt_atTop 0] with m hm
    have hm' : (m : ℝ) ≠ 0 := by exact_mod_cast hm.ne'
    have hint : ∀ j : Fin m, Integrable (fun W : DIdx (rgSpec S d dh τ xh hdh) m → ℝ =>
        H (qkvRows (bvars (rgSpec S d dh τ xh hdh) m W (d + 4 * S) j))) (denseLaw (rgSpec S d dh τ xh hdh) m) := fun j =>
      Integrable.of_bound (hmeasJ m j).aestronglyMeasurable B (Eventually.of_forall fun W => by
        rw [Real.norm_eq_abs]; exact hB _)
    rw [integral_div, integral_finsetSum _ fun j _ => hint j]
    simp_rw [rg_block_integral S d dh τ xh hdh m hm _ H hH hB]
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp
  exact tendsto_nhds_unique h1 h2

open Matrix in
/-- **The same limit as a multivariate Gaussian**: the limit rows are N(0, I ⊗ x̂ x̂ᵀ). -/
theorem rg_block_limit_gauss (H : (Fin 3 → Fin S → Fin dh → ℝ) → ℝ) (hH : Continuous H) {B : ℝ} (hB0 : 0 ≤ B)
    (hB : ∀ y, |H y| ≤ B)
    (hPL : ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (blockFlat (fun r : Fin (d + 4 * S) → Fin dh → ℝ => H (qkvRows r))) L p) :
    blockLimit (rgSpec S d dh τ xh hdh) (d + 4 * S) (fun r => H (qkvRows r))
      = ∫ y, H (fun a p b => WithLp.ofLp y ((a, b), p))
          ∂(multivariateGaussian 0 (kronK (ι := RIdx dh) (fun p q => ∑ c, xh p c * xh q c))) := by
  rw [rg_block_limit S d dh τ xh hdh H hH hB0 hB hPL]
  set A : Matrix (RIdx dh × Fin S) (RIdx dh × Fin d) ℝ := bdMat (ι := RIdx dh) xh with hA
  have hAA : A * A.transpose = kronK (ι := RIdx dh) (fun p q => ∑ c, xh p c * xh q c) := by
    funext x y
    rw [hA, bdMat_gram]
    rfl
  let H' : (RIdx dh × Fin S → ℝ) → ℝ := fun v => H (fun a p b => v ((a, b), p))
  have hH' : Continuous H' := hH.comp (continuous_pi fun a => continuous_pi fun p => continuous_pi fun b =>
    continuous_apply _)
  have e1 : ∀ ζ : RIdx dh × Fin d → ℝ, H (fun a p b => ∑ c, xh p c * ζ ((a, b), c)) = H' (A *ᵥ ζ) := by
    intro ζ
    show _ = H (fun a p b => (A *ᵥ ζ) ((a, b), p))
    congr 1
    funext a p b
    rw [hA, bdMat_mulVec]
  simp_rw [e1]
  have hmeas : Measurable (fun ζ : RIdx dh × Fin d → ℝ => A *ᵥ ζ) := measurable_mulVec A
  rw [← integral_map hmeas.aemeasurable hH'.aestronglyMeasurable]
  have hA' : (fun ζ : RIdx dh × Fin d → ℝ => A *ᵥ ζ) = WithLp.ofLp ∘ matCLM A ∘ WithLp.toLp 2 := by
    funext ζ
    rfl
  have hmA : Measurable (matCLM A) := (matCLM A).continuous.measurable
  rw [hA', ← Measure.map_map (by fun_prop) (hmA.comp (by fun_prop)), ← Measure.map_map hmA (by fun_prop),
    stdG_map_toLp, rows_gauss, hAA, integral_map (by fun_prop) hH'.aestronglyMeasurable]

open scoped MatrixOrder in
/-- **Any stream kernel.** For every positive semidefinite S x S kernel K there is a stream (x̂ with x̂ x̂ᵀ = K, d = S
    embedding vectors) whose random-stream layer has the limit E H(rows), rows ~ N(0, I ⊗ K). -/
theorem rg_kernel_limit (K : Matrix (Fin S) (Fin S) ℝ) (hK : K.PosSemidef) :
    ∃ xh : Fin S → Fin S → ℝ, (∀ p q, ∑ c, xh p c * xh q c = K p q) ∧
      ∀ (H : (Fin 3 → Fin S → Fin dh → ℝ) → ℝ), Continuous H → ∀ {B : ℝ}, 0 ≤ B → (∀ y, |H y| ≤ B) →
        (∃ (L : ℝ) (p : ℕ), PseudoLipschitz (blockFlat (fun r : Fin (S + 4 * S) → Fin dh → ℝ => H (qkvRows r))) L p) →
        blockLimit (rgSpec S S dh τ xh hdh) (S + 4 * S) (fun r => H (qkvRows r))
          = ∫ y, H (fun a p b => WithLp.ofLp y ((a, b), p)) ∂(multivariateGaussian 0 (kronK (ι := RIdx dh) K)) := by
  obtain ⟨y, hy⟩ := CStarAlgebra.nonneg_iff_eq_star_mul_self.mp hK.nonneg
  have hxh : ∀ p q, ∑ c, y c p * y c q = K p q := by
    intro p q
    rw [hy, Matrix.mul_apply]
    rfl
  refine ⟨fun p c => y c p, hxh, fun H hH B hB0 hB hPL => ?_⟩
  rw [rg_block_limit_gauss S S dh τ _ hdh H hH hB0 hB hPL]
  have e : (fun p q => ∑ c, y c p * y c q) = K := funext fun p => funext fun q => hxh p q
  simp only [e]

end Main

end TensorEngine.Blocks
