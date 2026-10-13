/- The pre-norm causal multi-head attention sublayer, built from the shipped ops (`rmsnormGain`, `linear`, `contract`,
   `causalSoftmax`, `attendMap`; heads laid out by any e : Fin n ≃ Fin H × Fin D), and its FOUR BOUNDS for the depth
   recursion (`Sub`, `SubOK`), deterministic and global in the stream and its change (no ball), for ε > 0:
   * output F = H ao² av² G²;
   * the own change, by an EXACT telescope over the hybrids θ → O' → (O', V') → (O', V', Q') → (O', V', Q', K') → θ'
     (`attnSub_sum`): channel 0 (O, V) at most U0, channel 1 (Q, K, gain) at most U1;
   * the prop channel (the stream moves by S at the trained point) in the PREFIX norm: if ms S_j ≤ D for every j ≤ i, then
     ms P_i ≤ Λ D with Λ = KU G²/ε (a bound in S_i alone is false: earlier keys and values move output i).
   KU = 2 H ao² av² (1 + 4 ν² aq² ak² G⁴) is the squared Lipschitz constant in the normalised inputs (value route plus
   probability route), ν = |κ| n the score multiplier per unit mean square (ν = H for κ = 1/D). The constants depend on
   the head count H, the envelopes and ε only, not on n (at fixed ν), T or the depth. The value routes cost a factor H
   (each head attends to its own positions), so growing H at fixed head size is not covered. -/
import TensorEngine.Proofs.TrainedStack.AttnOps
import TensorEngine.Proofs.TrainedStack.SubStack

open Finset

namespace TensorEngine.Rules.TrainedDeep

open Ops

/-- The sublayer's multipliers: the norm's ε, the score multiplier κ and the projections' factors. -/
structure AttnCfg where
  eps : ℝ
  κ : ℝ
  kq : ℝ
  kk : ℝ
  kv : ℝ
  ko : ℝ

/-- One parameter point: the norm gain and the four matrices. -/
structure AttnPar (n : ℕ) where
  g : Fin n → ℝ
  q : Fin n → Fin n → ℝ
  k : Fin n → Fin n → ℝ
  v : Fin n → Fin n → ℝ
  o : Fin n → Fin n → ℝ

variable {T n H D : ℕ}

/-- Head h's coordinates of a width-n vector. -/
def slice (e : Fin n ≃ Fin H × Fin D) (x : Fin n → ℝ) (h : Fin H) : Fin D → ℝ := fun o => x (e.symm (h, o))

/-- The merged heads on normalised inputs U: per head (e a).1 the scores `contract κ` of the query and key slices, the
    weights `causalSoftmax`, the output `attendMap` of the value slices. -/
noncomputable def attnZ (c : AttnCfg) (e : Fin n ≃ Fin H × Fin D) (θ : AttnPar n) (U : Fin T → Fin n → ℝ) :
    Fin T → Fin n → ℝ := fun i a =>
  attendMap (causalSoftmax (contract c.κ (fun j => slice e (linear c.kq θ.q (U j)) (e a).1)
      (fun j => slice e (linear c.kk θ.k (U j)) (e a).1)))
    (fun j => slice e (linear c.kv θ.v (U j)) (e a).1) i (e a).2

/-- The sublayer on normalised inputs: W_o of the merged heads. -/
noncomputable def attnCore (c : AttnCfg) (e : Fin n ≃ Fin H × Fin D) (θ : AttnPar n) (U : Fin T → Fin n → ℝ) :
    Fin T → Fin n → ℝ := fun i => linear c.ko θ.o (attnZ c e θ U i)

/-- The norm's output at every position. -/
noncomputable def attnIn (c : AttnCfg) (g : Fin n → ℝ) (X : Fin T → Fin n → ℝ) : Fin T → Fin n → ℝ :=
  fun j => rmsnormGain c.eps g (X j)

/-- **The pre-norm attention sublayer.** -/
noncomputable def attn (c : AttnCfg) (e : Fin n ≃ Fin H × Fin D) (θ : AttnPar n) (X : Fin T → Fin n → ℝ) :
    Fin T → Fin n → ℝ := attnCore c e θ (attnIn c θ.g X)

/-! ### the hybrids and the sublayer -/

/-- The telescope's hybrids: O', then V', then Q' replaced in θ; `hybK` is θ' with θ's gain. -/
def hybO (θ θ' : AttnPar n) : AttnPar n := { θ with o := θ'.o }
def hybV (θ θ' : AttnPar n) : AttnPar n := { θ with o := θ'.o, v := θ'.v }
def hybQ (θ θ' : AttnPar n) : AttnPar n := { θ with o := θ'.o, v := θ'.v, q := θ'.q }
def hybK (θ θ' : AttnPar n) : AttnPar n := { θ' with g := θ.g }

/-- The attention sublayer from θ to θ': output at θ; shared channel the O and V steps, local channel the Q, K and gain
    steps, prop channel the trained sublayer's change when the stream moves by S. -/
noncomputable def attnSub (c : AttnCfg) (e : Fin n ≃ Fin H × Fin D) (θ θ' : AttnPar n) : Sub T n where
  b := attn c e θ
  db X S
    | 0 => fun i a => (attn c e (hybO θ θ') X i a - attn c e θ X i a)
        + (attn c e (hybV θ θ') X i a - attn c e (hybO θ θ') X i a)
    | 1 => fun i a => (attn c e (hybQ θ θ') X i a - attn c e (hybV θ θ') X i a)
        + (attn c e (hybK θ θ') X i a - attn c e (hybQ θ θ') X i a) + (attn c e θ' X i a - attn c e (hybK θ θ') X i a)
    | 2 => fun i a => attn c e θ' (fun j b => X j b + S j b) i a - attn c e θ' X i a

/-- **The telescope is exact**: the three channels sum to the sublayer's total change. -/
theorem attnSub_sum (c : AttnCfg) (e : Fin n ≃ Fin H × Fin D) (θ θ' : AttnPar n) (X S : Fin T → Fin n → ℝ) (i : Fin T)
    (a : Fin n) :
    (attnSub c e θ θ').db X S 0 i a + (attnSub c e θ θ').db X S 1 i a + (attnSub c e θ θ').db X S 2 i a
      = attn c e θ' (fun j b => X j b + S j b) i a - attn c e θ X i a := by
  simp only [attnSub]; ring

/-! ### the envelopes -/

/-- A matrix's squared gain (with its factor) on every vector: ms(k W x) ≤ a² ms x. -/
def OpG (n : ℕ) (k : ℝ) (W : Fin n → Fin n → ℝ) (a : ℝ) : Prop := ∀ x, ms n (linear k W x) ≤ a ^ 2 * ms n x

/-- The constants: gain bound G, the matrices' gain envelopes, the steps' gains. -/
structure AttnConst where
  G : ℝ
  aq : ℝ
  ak : ℝ
  av : ℝ
  ao : ℝ
  δg : ℝ
  δq : ℝ
  δk : ℝ
  δv : ℝ
  δo : ℝ

/-- The base point θ and the trained point θ' within the envelopes (every hypothesis the bounds read). -/
structure AttnEnv (c : AttnCfg) (θ θ' : AttnPar n) (K : AttnConst) : Prop where
  eps : 0 < c.eps
  g : ∀ a, |θ.g a| ≤ K.G
  g' : ∀ a, |θ'.g a| ≤ K.G
  δg : ∀ a, |θ'.g a - θ.g a| ≤ K.δg
  q' : OpG n c.kq θ'.q K.aq
  k : OpG n c.kk θ.k K.ak
  k' : OpG n c.kk θ'.k K.ak
  v : OpG n c.kv θ.v K.av
  v' : OpG n c.kv θ'.v K.av
  o : OpG n c.ko θ.o K.ao
  o' : OpG n c.ko θ'.o K.ao
  δq : OpG n c.kq (fun a b => θ'.q a b - θ.q a b) K.δq
  δk : OpG n c.kk (fun a b => θ'.k a b - θ.k a b) K.δk
  δv : OpG n c.kv (fun a b => θ'.v a b - θ.v a b) K.δv
  δo : OpG n c.ko (fun a b => θ'.o a b - θ.o a b) K.δo

namespace AttnConst

variable (K : AttnConst) (c : AttnCfg) (n H : ℕ)

/-- ν = |κ| n, the score per unit mean square of query and key. -/
noncomputable def ν : ℝ := |c.κ| * n

/-- The squared Lipschitz constant in the normalised inputs. -/
noncomputable def KU : ℝ := 2 * H * K.ao ^ 2 * K.av ^ 2 * (1 + 4 * ν c n ^ 2 * K.aq ^ 2 * K.ak ^ 2 * K.G ^ 4)

noncomputable def F : ℝ := H * K.ao ^ 2 * K.av ^ 2 * K.G ^ 2

noncomputable def U0 : ℝ := 2 * (H * K.δo ^ 2 * K.av ^ 2 * K.G ^ 2 + H * K.ao ^ 2 * K.δv ^ 2 * K.G ^ 2)

noncomputable def U1 : ℝ :=
  3 * (H * K.ao ^ 2 * K.av ^ 2 * K.G ^ 2 * (ν c n ^ 2 * K.δq ^ 2 * K.ak ^ 2 * K.G ^ 4)
    + H * K.ao ^ 2 * K.av ^ 2 * K.G ^ 2 * (ν c n ^ 2 * K.aq ^ 2 * K.δk ^ 2 * K.G ^ 4) + K.KU c n H * K.δg ^ 2)

noncomputable def Λ : ℝ := K.KU c n H * (K.G ^ 2 / c.eps)

theorem KU_nonneg : 0 ≤ K.KU c n H := by unfold KU; positivity
theorem F_nonneg : 0 ≤ K.F H := by unfold F; positivity
theorem U0_nonneg : 0 ≤ K.U0 H := by unfold U0; positivity
theorem U1_nonneg : 0 ≤ K.U1 c n H := by have := K.KU_nonneg c n H; unfold U1; positivity
theorem Λ_nonneg (heps : 0 < c.eps) : 0 ≤ K.Λ c n H := by have := K.KU_nonneg c n H; unfold Λ; positivity

end AttnConst

/-! ### vectors, heads and rows -/

theorem sum_sq_eq (x : Fin n → ℝ) : ∑ a, x a ^ 2 = n * ms n x := by
  rw [ms, meanSquare_eq]
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simp
  · field_simp

theorem sum_heads (e : Fin n ≃ Fin H × Fin D) (f : Fin n → ℝ) : ∑ a, f a = ∑ h, ∑ o, f (e.symm (h, o)) := by
  rw [← Fintype.sum_prod_type', ← Equiv.sum_comp e.symm]

theorem slice_sq_le (e : Fin n ≃ Fin H × Fin D) (x : Fin n → ℝ) (h : Fin H) :
    ∑ o, slice e x h o ^ 2 ≤ n * ms n x := by
  rw [← sum_sq_eq, sum_heads e]
  exact Finset.single_le_sum (f := fun h => ∑ o, x (e.symm (h, o)) ^ 2)
    (fun h _ => Finset.sum_nonneg fun o _ => sq_nonneg _) (Finset.mem_univ h)

/-- A vector whose every head has squared norm at most n X has mean square at most H X. -/
theorem ms_of_heads (e : Fin n ≃ Fin H × Fin D) (z : Fin n → ℝ) (X : ℝ) (hX : 0 ≤ X)
    (hh : ∀ h, ∑ o, slice e z h o ^ 2 ≤ n * X) : ms n z ≤ H * X := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simp [ms, meanSquare_eq]; positivity
  have hnR : (0 : ℝ) < n := by exact_mod_cast hn
  have hs : (n : ℝ) * ms n z ≤ n * (H * X) := by
    rw [← sum_sq_eq, sum_heads e]
    calc _ ≤ ∑ _h : Fin H, (n : ℝ) * X := Finset.sum_le_sum fun h _ => hh h
      _ = _ := by simp; ring
  exact le_of_mul_le_mul_left hs hnR

theorem linear_sub (k : ℝ) (W : Fin n → Fin n → ℝ) (x y : Fin n → ℝ) :
    (fun a => linear k W x a - linear k W y a) = linear k W (fun b => x b - y b) := by
  funext a; simp only [linear_apply, mul_sub, Finset.sum_sub_distrib, sub_mul]

theorem linear_subW (k : ℝ) (W W' : Fin n → Fin n → ℝ) (x : Fin n → ℝ) :
    (fun a => linear k W' x a - linear k W x a) = linear k (fun a b => W' a b - W a b) x := by
  funext a; simp only [linear_apply, sub_mul, Finset.sum_sub_distrib]

theorem OpG.sub {k : ℝ} {W : Fin n → Fin n → ℝ} {a : ℝ} (h : OpG n k W a) (x y : Fin n → ℝ) :
    ms n (fun b => linear k W x b - linear k W y b) ≤ a ^ 2 * ms n (fun b => x b - y b) := by
  rw [linear_sub]; exact h _

/-- A dot product's change on one side: (⟨a', b⟩ − ⟨a, b⟩)² ≤ |a' − a|² |b|². -/
theorem dot_sub_sq_le {D : ℕ} (a a' b : Fin D → ℝ) :
    (∑ o, a' o * b o - ∑ o, a o * b o) ^ 2 ≤ (∑ o, (a' o - a o) ^ 2) * ∑ o, b o ^ 2 := by
  rw [← Finset.sum_sub_distrib]
  simp only [← sub_mul]
  exact Finset.sum_mul_sq_le_sq_mul_sq _ _ _

theorem slice_sub (e : Fin n ≃ Fin H × Fin D) (x y : Fin n → ℝ) (h : Fin H) (o : Fin D) :
    slice e x h o - slice e y h o = slice e (fun b => x b - y b) h o := rfl

theorem csr_zero {i j : Fin T} (a : Fin T → ℝ) (h : ¬ j ≤ i) : causalSoftmaxRow i a j = 0 := by
  rw [causalSoftmaxRow_eq]; simp [h]

theorem csr_nonneg' (i : Fin T) (a : Fin T → ℝ) (j : Fin T) : 0 ≤ causalSoftmaxRow i a j := by
  rw [causalSoftmaxRow_eq]
  split_ifs
  · exact div_nonneg (Real.exp_pos _).le (Finset.sum_nonneg fun k _ => by split_ifs <;> positivity)
  · exact le_rfl

/-- The value route: a causal row's combination has squared norm at most the prefix's largest. -/
theorem head_value (i : Fin T) (a : Fin T → ℝ) (w : Fin T → Fin D → ℝ) (B : ℝ) (hw : ∀ j ≤ i, ∑ o, w j o ^ 2 ≤ B) :
    ∑ o, (∑ j, causalSoftmaxRow i a j * w j o) ^ 2 ≤ B := by
  have h := sq_comb_le (fun j => causalSoftmaxRow i a j) w B fun j hj => by
    by_contra hji
    exact hj (by
      by_cases hle : j ≤ i
      · exact absurd (hw j hle) hji
      · exact csr_zero a hle)
  have h1 : ∑ j, |causalSoftmaxRow i a j| = 1 := by
    simp only [abs_of_nonneg (csr_nonneg' i a _)]; exact causalSoftmaxRow_sum i a
  rwa [h1, one_pow, one_mul] at h

/-- The probability route: the change of a causal row (scores moving by at most Δ on the prefix) combines vectors of
    squared norm at most B into a vector of squared norm at most Δ² B. -/
theorem head_prob (i : Fin T) (a a' : Fin T → ℝ) (w : Fin T → Fin D → ℝ) (Δ B : ℝ)
    (hd : ∀ j ≤ i, |a' j - a j| ≤ Δ) (hw : ∀ j ≤ i, ∑ o, w j o ^ 2 ≤ B) :
    ∑ o, (∑ j, (causalSoftmaxRow i a' j - causalSoftmaxRow i a j) * w j o) ^ 2 ≤ Δ ^ 2 * B := by
  have hB : 0 ≤ B := le_trans (Finset.sum_nonneg fun o _ => sq_nonneg _) (hw i le_rfl)
  have h := sq_comb_le (fun j => causalSoftmaxRow i a' j - causalSoftmaxRow i a j) w B fun j hj => by
    by_cases hle : j ≤ i
    · exact hw j hle
    · exact absurd (by simp [csr_zero a hle, csr_zero a' hle]) hj
  have e : a' = fun k => a k + (a' k - a k) := by funext k; ring
  have hl1 := csr_l1_sup i a (fun k => a' k - a k) Δ hd
  rw [← e] at hl1
  have h0 : 0 ≤ ∑ j, |causalSoftmaxRow i a' j - causalSoftmaxRow i a j| :=
    Finset.sum_nonneg fun j _ => abs_nonneg _
  exact h.trans (mul_le_mul_of_nonneg_right (pow_le_pow_left₀ h0 hl1 2) hB)

/-! ### the sublayer's heads -/

/-- Head h's scores at query i. -/
noncomputable def attnS (c : AttnCfg) (e : Fin n ≃ Fin H × Fin D) (θ : AttnPar n) (U : Fin T → Fin n → ℝ) (h : Fin H)
    (i : Fin T) : Fin T → ℝ :=
  fun j => (∑ o, slice e (linear c.kq θ.q (U i)) h o * slice e (linear c.kk θ.k (U j)) h o) * c.κ

theorem attnZ_slice (c : AttnCfg) (e : Fin n ≃ Fin H × Fin D) (θ : AttnPar n) (U : Fin T → Fin n → ℝ) (i : Fin T)
    (h : Fin H) (o : Fin D) :
    slice e (attnZ c e θ U i) h o
      = ∑ j, causalSoftmaxRow i (attnS c e θ U h i) j * slice e (linear c.kv θ.v (U j)) h o := by
  have hs : contract c.κ (fun j => slice e (linear c.kq θ.q (U j)) h) (fun j => slice e (linear c.kk θ.k (U j)) h) i
      = attnS c e θ U h i := by
    funext j; simp only [attnS, contract_apply]
  simp only [slice, attnZ, Equiv.apply_symm_apply, attendMap_apply, causalSoftmax]
  rw [hs]

variable (c : AttnCfg) (e : Fin n ≃ Fin H × Fin D)

/-- A score change's square: κ² (2 |Δq|² |k'|² + 2 |q|² |Δk|²) on the head (general query and key moves). -/
theorem score_change_sq (θ θ' : AttnPar n) (U U' : Fin T → Fin n → ℝ) (h : Fin H) (i j : Fin T) :
    (attnS c e θ' U' h i j - attnS c e θ U h i j) ^ 2 ≤ c.κ ^ 2 *
      (2 * ((∑ o, (slice e (linear c.kq θ'.q (U' i)) h o - slice e (linear c.kq θ.q (U i)) h o) ^ 2)
        * ∑ o, slice e (linear c.kk θ'.k (U' j)) h o ^ 2)
      + 2 * ((∑ o, slice e (linear c.kq θ.q (U i)) h o ^ 2)
        * ∑ o, (slice e (linear c.kk θ'.k (U' j)) h o - slice e (linear c.kk θ.k (U j)) h o) ^ 2)) := by
  have e1 : attnS c e θ' U' h i j - attnS c e θ U h i j
      = (∑ o, slice e (linear c.kq θ'.q (U' i)) h o * slice e (linear c.kk θ'.k (U' j)) h o
        - ∑ o, slice e (linear c.kq θ.q (U i)) h o * slice e (linear c.kk θ.k (U j)) h o) * c.κ := by
    simp only [attnS]; ring
  rw [e1, mul_pow, mul_comm]
  exact mul_le_mul_of_nonneg_left (dot_change_sq _ _ _ _) (sq_nonneg _)

variable {c e}

/-- The normalised inputs' bound: every mean square at most G². -/
def InBall (n : ℕ) (U : Fin T → Fin n → ℝ) (G : ℝ) : Prop := ∀ j, ms n (U j) ≤ G ^ 2

theorem attnIn_ball (c : AttnCfg) (heps : 0 < c.eps) {g : Fin n → ℝ} {G : ℝ} (hg : ∀ a, |g a| ≤ G)
    (X : Fin T → Fin n → ℝ) : InBall n (attnIn c g X) G :=
  fun j => TrainedAttn.ms_rmsnormGain_le n c.eps heps.le g (X j) G hg

/-- A projection's heads on the G-ball: squared norm at most n a² G². -/
theorem value_sq_le {k : ℝ} {W : Fin n → Fin n → ℝ} {a G : ℝ} (hv : OpG n k W a) {U : Fin T → Fin n → ℝ}
    (hU : InBall n U G) (h : Fin H) (j : Fin T) : ∑ o, slice e (linear k W (U j)) h o ^ 2 ≤ n * (a ^ 2 * G ^ 2) :=
  (slice_sq_le e _ h).trans (mul_le_mul_of_nonneg_left ((hv _).trans
    (mul_le_mul_of_nonneg_left (hU j) (sq_nonneg _))) (Nat.cast_nonneg _))

/-- The merged heads: ms(z_i) ≤ H av² G² at every position (value route). -/
theorem attnZ_le {θ : AttnPar n} {G av : ℝ} (hv : OpG n c.kv θ.v av) {U : Fin T → Fin n → ℝ} (hU : InBall n U G)
    (i : Fin T) : ms n (attnZ c e θ U i) ≤ H * (av ^ 2 * G ^ 2) :=
  ms_of_heads e _ _ (by positivity) fun h => by
    simp only [attnZ_slice]
    exact head_value i _ _ _ fun j _ => value_sq_le hv hU h j

/-- **The output**: ms(f_i) ≤ ao² H av² G² at every position. -/
theorem attnCore_le {θ : AttnPar n} {G av ao : ℝ} (hv : OpG n c.kv θ.v av) (ho : OpG n c.ko θ.o ao)
    {U : Fin T → Fin n → ℝ} (hU : InBall n U G) (i : Fin T) :
    ms n (attnCore c e θ U i) ≤ ao ^ 2 * (H * (av ^ 2 * G ^ 2)) :=
  (ho _).trans (mul_le_mul_of_nonneg_left (attnZ_le hv hU i) (sq_nonneg _))

/-- **Lipschitz in the normalised inputs**: if ms(U'_j − U_j) ≤ E on the prefix j ≤ i (both inputs in the G-ball), the
    output at i moves by at most KU E: the value route (2 av² E per head) plus the probability route (the scores move by
    at most 2 ν aq ak G √E, the weights by that in ℓ1, `csr_l1_sup`). -/
theorem attnCore_lip (K : AttnConst) {θ : AttnPar n} (hq : OpG n c.kq θ.q K.aq) (hk : OpG n c.kk θ.k K.ak)
    (hv : OpG n c.kv θ.v K.av) (ho : OpG n c.ko θ.o K.ao) {U U' : Fin T → Fin n → ℝ} (hU : InBall n U K.G)
    (hU' : InBall n U' K.G) (i : Fin T) (E : ℝ) (hE : ∀ j ≤ i, ms n (fun b => U' j b - U j b) ≤ E) :
    ms n (fun b => attnCore c e θ U' i b - attnCore c e θ U i b) ≤ K.KU c n H * E := by
  have hE0 : 0 ≤ E := le_trans (ms_nonneg _ _) (hE i le_rfl)
  have hn0 : (0 : ℝ) ≤ n := Nat.cast_nonneg _
  set ν := AttnConst.ν c n
  -- squared norms of the heads' moves and sizes
  have dsl : ∀ (k : ℝ) (W : Fin n → Fin n → ℝ) (a : ℝ), OpG n k W a → ∀ h j, j ≤ i →
      ∑ o, (slice e (linear k W (U' j)) h o - slice e (linear k W (U j)) h o) ^ 2 ≤ n * (a ^ 2 * E) :=
    fun k W a hW h j hj => by
      simp only [slice_sub]
      exact (slice_sq_le e _ h).trans (mul_le_mul_of_nonneg_left ((hW.sub _ _).trans
        (mul_le_mul_of_nonneg_left (hE j hj) (sq_nonneg _))) hn0)
  have ssl : ∀ (k : ℝ) (W : Fin n → Fin n → ℝ) (a : ℝ), OpG n k W a → ∀ (V : Fin T → Fin n → ℝ), InBall n V K.G →
      ∀ h j, ∑ o, slice e (linear k W (V j)) h o ^ 2 ≤ n * (a ^ 2 * K.G ^ 2) := fun k W a hW V hV h j =>
    (slice_sq_le e _ h).trans (mul_le_mul_of_nonneg_left ((hW _).trans
      (mul_le_mul_of_nonneg_left (hV j) (sq_nonneg _))) hn0)
  set Δ := Real.sqrt (4 * ν ^ 2 * K.aq ^ 2 * K.ak ^ 2 * K.G ^ 2 * E)
  have hΔ2 : Δ ^ 2 = 4 * ν ^ 2 * K.aq ^ 2 * K.ak ^ 2 * K.G ^ 2 * E := Real.sq_sqrt (by positivity)
  have hscore : ∀ h, ∀ j ≤ i, |attnS c e θ U' h i j - attnS c e θ U h i j| ≤ Δ := fun h j hj => by
    refine Real.abs_le_sqrt ((score_change_sq c e θ θ U U' h i j).trans ?_)
    have a1 := dsl _ _ _ hq h i le_rfl
    have a2 := ssl _ _ _ hk U' hU' h j
    have a3 := ssl _ _ _ hq U hU h i
    have a4 := dsl _ _ _ hk h j hj
    have p1 := mul_le_mul a1 a2 (Finset.sum_nonneg fun o _ => sq_nonneg _) (by positivity)
    have p2 := mul_le_mul a3 a4 (Finset.sum_nonneg fun o _ => sq_nonneg _) (by positivity)
    have hν : ν ^ 2 = c.κ ^ 2 * (n : ℝ) ^ 2 := by simp only [ν, AttnConst.ν, mul_pow, sq_abs]
    rw [hν]
    have hκ := sq_nonneg c.κ
    calc c.κ ^ 2 * (2 * _ + 2 * _)
        ≤ c.κ ^ 2 * (2 * (n * (K.aq ^ 2 * E) * (n * (K.ak ^ 2 * K.G ^ 2)))
          + 2 * (n * (K.aq ^ 2 * K.G ^ 2) * (n * (K.ak ^ 2 * E)))) := by gcongr
      _ = _ := by ring
  -- per head: value route plus probability route
  have hhead : ∀ h, ∑ o, slice e (fun b => attnZ c e θ U' i b - attnZ c e θ U i b) h o ^ 2
      ≤ n * (2 * K.av ^ 2 * (1 + 4 * ν ^ 2 * K.aq ^ 2 * K.ak ^ 2 * K.G ^ 4) * E) := fun h => by
    set p' := causalSoftmaxRow i (attnS c e θ U' h i)
    set p := causalSoftmaxRow i (attnS c e θ U h i)
    set v' := fun j => slice e (linear c.kv θ.v (U' j)) h
    set v := fun j => slice e (linear c.kv θ.v (U j)) h
    have split : ∀ o, slice e (fun b => attnZ c e θ U' i b - attnZ c e θ U i b) h o
        = ∑ j, p' j * (v' j o - v j o) + ∑ j, (p' j - p j) * v j o := fun o => by
      rw [← slice_sub, attnZ_slice, attnZ_slice, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl fun j _ => by ring
    have r1 := head_value i (attnS c e θ U' h i) (fun j o => v' j o - v j o) (n * (K.av ^ 2 * E))
      fun j hj => dsl _ _ _ hv h j hj
    have r2 := head_prob i (attnS c e θ U h i) (attnS c e θ U' h i) v Δ (n * (K.av ^ 2 * K.G ^ 2))
      (hscore h) fun j _ => ssl _ _ _ hv U hU h j
    calc ∑ o, slice e (fun b => attnZ c e θ U' i b - attnZ c e θ U i b) h o ^ 2
        ≤ ∑ o, (2 * (∑ j, p' j * (v' j o - v j o)) ^ 2 + 2 * (∑ j, (p' j - p j) * v j o) ^ 2) :=
          Finset.sum_le_sum fun o _ => by rw [split]; nlinarith [sq_nonneg (∑ j, p' j * (v' j o - v j o)
            - ∑ j, (p' j - p j) * v j o)]
      _ = 2 * ∑ o, (∑ j, p' j * (v' j o - v j o)) ^ 2 + 2 * ∑ o, (∑ j, (p' j - p j) * v j o) ^ 2 := by
          rw [Finset.sum_add_distrib, Finset.mul_sum, Finset.mul_sum]
      _ ≤ 2 * (n * (K.av ^ 2 * E)) + 2 * (Δ ^ 2 * (n * (K.av ^ 2 * K.G ^ 2))) := by linarith
      _ = _ := by rw [hΔ2]; ring
  have hz := ms_of_heads e _ _ (by positivity) hhead
  have hlin := ho.sub (attnZ c e θ U' i) (attnZ c e θ U i)
  calc _ ≤ K.ao ^ 2 * ms n (fun b => attnZ c e θ U' i b - attnZ c e θ U i b) := hlin
    _ ≤ K.ao ^ 2 * (H * (2 * K.av ^ 2 * (1 + 4 * ν ^ 2 * K.aq ^ 2 * K.ak ^ 2 * K.G ^ 4) * E)) :=
        mul_le_mul_of_nonneg_left hz (sq_nonneg _)
    _ = _ := by simp only [AttnConst.KU]; ring

/-! ### the own-change telescope -/

section Own

variable {θ θ' : AttnPar n} {K : AttnConst}

theorem attn_eq (X : Fin T → Fin n → ℝ) :
    attn c e θ X = fun i => linear c.ko θ.o (attnZ c e θ (attnIn c θ.g X) i) := rfl
theorem attn_hybO (X : Fin T → Fin n → ℝ) :
    attn c e (hybO θ θ') X = fun i => linear c.ko θ'.o (attnZ c e θ (attnIn c θ.g X) i) := rfl
theorem attn_hybV (X : Fin T → Fin n → ℝ) :
    attn c e (hybV θ θ') X = fun i => linear c.ko θ'.o (attnZ c e (hybV θ θ') (attnIn c θ.g X) i) := rfl
theorem attn_hybQ (X : Fin T → Fin n → ℝ) :
    attn c e (hybQ θ θ') X = fun i => linear c.ko θ'.o (attnZ c e (hybQ θ θ') (attnIn c θ.g X) i) := rfl
theorem attn_hybK (X : Fin T → Fin n → ℝ) :
    attn c e (hybK θ θ') X = fun i => linear c.ko θ'.o (attnZ c e θ' (attnIn c θ.g X) i) := rfl
theorem attnS_hybV (U : Fin T → Fin n → ℝ) : attnS c e (hybV θ θ') U = attnS c e θ U := rfl
theorem attnS_hybQ (U : Fin T → Fin n → ℝ) :
    attnS c e (hybQ θ θ') U = fun h i j =>
      (∑ o, slice e (linear c.kq θ'.q (U i)) h o * slice e (linear c.kk θ.k (U j)) h o) * c.κ := rfl

/-- The O step: (O' − O) z, at most δo² H av² G². -/
theorem own_O (hE : AttnEnv c θ θ' K) (X : Fin T → Fin n → ℝ) (i : Fin T) :
    ms n (fun a => attn c e (hybO θ θ') X i a - attn c e θ X i a) ≤ K.δo ^ 2 * (H * (K.av ^ 2 * K.G ^ 2)) := by
  rw [attn_hybO, attn_eq, linear_subW]
  exact (hE.δo _).trans (mul_le_mul_of_nonneg_left (attnZ_le hE.v (attnIn_ball c hE.eps hE.g X) i) (sq_nonneg _))

/-- The V step at O': the same weights combine the values' changes, at most ao² H δv² G². -/
theorem own_V (hE : AttnEnv c θ θ' K) (X : Fin T → Fin n → ℝ) (i : Fin T) :
    ms n (fun a => attn c e (hybV θ θ') X i a - attn c e (hybO θ θ') X i a) ≤ K.ao ^ 2 * (H * (K.δv ^ 2 * K.G ^ 2)) := by
  rw [attn_hybV, attn_hybO]
  set U := attnIn c θ.g X
  have hU : InBall n U K.G := attnIn_ball c hE.eps hE.g X
  have hz : ms n (fun b => attnZ c e (hybV θ θ') U i b - attnZ c e θ U i b) ≤ H * (K.δv ^ 2 * K.G ^ 2) := by
    refine ms_of_heads e _ _ (by positivity) fun h => ?_
    have hs : ∀ o, slice e (fun b => attnZ c e (hybV θ θ') U i b - attnZ c e θ U i b) h o
        = ∑ j, causalSoftmaxRow i (attnS c e θ U h i) j
          * slice e (linear c.kv (fun a b => θ'.v a b - θ.v a b) (U j)) h o := fun o => by
      rw [← slice_sub, attnZ_slice, attnZ_slice, attnS_hybV, ← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun j _ => ?_
      have := congrFun (linear_subW c.kv θ.v θ'.v (U j)) (e.symm (h, o))
      simp only [slice] at this ⊢
      rw [← this, mul_sub]
      rfl
    simp only [hs]
    exact head_value i _ _ _ fun j _ => value_sq_le hE.δv hU h j
  exact (hE.o'.sub _ _).trans (mul_le_mul_of_nonneg_left hz (sq_nonneg _))

/-- The Q step at (O', V'): the weights move with the scores ⟨(Q' − Q) u_i, K u_j⟩ κ, at most ao² H av² G² ν² δq² ak² G⁴. -/
theorem own_Q (hE : AttnEnv c θ θ' K) (X : Fin T → Fin n → ℝ) (i : Fin T) :
    ms n (fun a => attn c e (hybQ θ θ') X i a - attn c e (hybV θ θ') X i a)
      ≤ K.ao ^ 2 * (H * (K.av ^ 2 * K.G ^ 2 * (AttnConst.ν c n ^ 2 * K.δq ^ 2 * K.ak ^ 2 * K.G ^ 4))) := by
  rw [attn_hybQ, attn_hybV]
  set U := attnIn c θ.g X
  have hU := attnIn_ball c hE.eps hE.g X
  have hn0 : (0 : ℝ) ≤ n := Nat.cast_nonneg _
  refine (hE.o'.sub _ _).trans (mul_le_mul_of_nonneg_left (ms_of_heads e _ _ (by positivity) fun h => ?_) (sq_nonneg _))
  have hs : ∀ o, slice e (fun b => attnZ c e (hybQ θ θ') U i b - attnZ c e (hybV θ θ') U i b) h o
      = ∑ j, (causalSoftmaxRow i (attnS c e (hybQ θ θ') U h i) j - causalSoftmaxRow i (attnS c e θ U h i) j)
        * slice e (linear c.kv θ'.v (U j)) h o := fun o => by
    rw [← slice_sub, attnZ_slice, attnZ_slice, attnS_hybV, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun j _ => by rw [sub_mul]; rfl
  simp only [hs]
  have hscore : ∀ j ≤ i, |attnS c e (hybQ θ θ') U h i j - attnS c e θ U h i j|
      ≤ Real.sqrt (AttnConst.ν c n ^ 2 * K.δq ^ 2 * K.ak ^ 2 * K.G ^ 4) := fun j _ => by
    refine Real.abs_le_sqrt ?_
    have e1 : attnS c e (hybQ θ θ') U h i j - attnS c e θ U h i j
        = (∑ o, slice e (linear c.kq θ'.q (U i)) h o * slice e (linear c.kk θ.k (U j)) h o
          - ∑ o, slice e (linear c.kq θ.q (U i)) h o * slice e (linear c.kk θ.k (U j)) h o) * c.κ := by
      rw [attnS_hybQ]; simp only [attnS]; ring
    have d1 := dot_sub_sq_le (slice e (linear c.kq θ.q (U i)) h) (slice e (linear c.kq θ'.q (U i)) h)
      (slice e (linear c.kk θ.k (U j)) h)
    have a1 : ∑ o, (slice e (linear c.kq θ'.q (U i)) h o - slice e (linear c.kq θ.q (U i)) h o) ^ 2
        ≤ n * (K.δq ^ 2 * K.G ^ 2) := by
      simp only [slice_sub, linear_subW]; exact value_sq_le hE.δq hU h i
    have a2 := value_sq_le (e := e) hE.k hU h j
    have hν : AttnConst.ν c n ^ 2 = c.κ ^ 2 * (n : ℝ) ^ 2 := by simp only [AttnConst.ν, mul_pow, sq_abs]
    rw [e1, mul_pow, hν]
    calc _ ≤ (n * (K.δq ^ 2 * K.G ^ 2)) * (n * (K.ak ^ 2 * K.G ^ 2)) * c.κ ^ 2 :=
          mul_le_mul_of_nonneg_right (d1.trans (mul_le_mul a1 a2 (Finset.sum_nonneg fun o _ => sq_nonneg _)
            (by positivity))) (sq_nonneg _)
      _ = _ := by ring
  have := head_prob i _ _ _ _ _ hscore fun j _ => value_sq_le (e := e) hE.v' hU h j
  rw [Real.sq_sqrt (by positivity)] at this
  calc _ ≤ _ := this
    _ = _ := by ring

/-- The K step at (O', V', Q'): the scores move by ⟨Q' u_i, (K' − K) u_j⟩ κ, at most ao² H av² G² ν² aq² δk² G⁴. -/
theorem own_K (hE : AttnEnv c θ θ' K) (X : Fin T → Fin n → ℝ) (i : Fin T) :
    ms n (fun a => attn c e (hybK θ θ') X i a - attn c e (hybQ θ θ') X i a)
      ≤ K.ao ^ 2 * (H * (K.av ^ 2 * K.G ^ 2 * (AttnConst.ν c n ^ 2 * K.aq ^ 2 * K.δk ^ 2 * K.G ^ 4))) := by
  rw [attn_hybK, attn_hybQ]
  set U := attnIn c θ.g X
  have hU := attnIn_ball c hE.eps hE.g X
  have hn0 : (0 : ℝ) ≤ n := Nat.cast_nonneg _
  refine (hE.o'.sub _ _).trans (mul_le_mul_of_nonneg_left (ms_of_heads e _ _ (by positivity) fun h => ?_) (sq_nonneg _))
  have hs : ∀ o, slice e (fun b => attnZ c e θ' U i b - attnZ c e (hybQ θ θ') U i b) h o
      = ∑ j, (causalSoftmaxRow i (attnS c e θ' U h i) j - causalSoftmaxRow i (attnS c e (hybQ θ θ') U h i) j)
        * slice e (linear c.kv θ'.v (U j)) h o := fun o => by
    rw [← slice_sub, attnZ_slice, attnZ_slice, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun j _ => by rw [sub_mul]; rfl
  simp only [hs]
  have hscore : ∀ j ≤ i, |attnS c e θ' U h i j - attnS c e (hybQ θ θ') U h i j|
      ≤ Real.sqrt (AttnConst.ν c n ^ 2 * K.aq ^ 2 * K.δk ^ 2 * K.G ^ 4) := fun j _ => by
    refine Real.abs_le_sqrt ?_
    have e1 : attnS c e θ' U h i j - attnS c e (hybQ θ θ') U h i j
        = (∑ o, slice e (linear c.kk θ'.k (U j)) h o * slice e (linear c.kq θ'.q (U i)) h o
          - ∑ o, slice e (linear c.kk θ.k (U j)) h o * slice e (linear c.kq θ'.q (U i)) h o) * c.κ := by
      rw [attnS_hybQ]
      simp only [attnS, mul_comm (slice e (linear c.kq θ'.q (U i)) h _)]
      ring
    have d1 := dot_sub_sq_le (slice e (linear c.kk θ.k (U j)) h) (slice e (linear c.kk θ'.k (U j)) h)
      (slice e (linear c.kq θ'.q (U i)) h)
    have a1 : ∑ o, (slice e (linear c.kk θ'.k (U j)) h o - slice e (linear c.kk θ.k (U j)) h o) ^ 2
        ≤ n * (K.δk ^ 2 * K.G ^ 2) := by
      simp only [slice_sub, linear_subW]; exact value_sq_le hE.δk hU h j
    have a2 := value_sq_le (e := e) hE.q' hU h i
    have hν : AttnConst.ν c n ^ 2 = c.κ ^ 2 * (n : ℝ) ^ 2 := by simp only [AttnConst.ν, mul_pow, sq_abs]
    rw [e1, mul_pow, hν]
    calc _ ≤ (n * (K.δk ^ 2 * K.G ^ 2)) * (n * (K.aq ^ 2 * K.G ^ 2)) * c.κ ^ 2 :=
          mul_le_mul_of_nonneg_right (d1.trans (mul_le_mul a1 a2 (Finset.sum_nonneg fun o _ => sq_nonneg _)
            (by positivity))) (sq_nonneg _)
      _ = _ := by ring
  have := head_prob i _ _ _ _ _ hscore fun j _ => value_sq_le (e := e) hE.v' hU h j
  rw [Real.sq_sqrt (by positivity)] at this
  calc _ ≤ _ := this
    _ = _ := by ring

/-- The gain step at θ': the normalised inputs move by at most δg², so the output by at most KU δg². -/
theorem own_gain (hE : AttnEnv c θ θ' K) (X : Fin T → Fin n → ℝ) (i : Fin T) :
    ms n (fun a => attn c e θ' X i a - attn c e (hybK θ θ') X i a) ≤ K.KU c n H * K.δg ^ 2 :=
  attnCore_lip (e := e) (θ := θ') K hE.q' hE.k' hE.v' hE.o' (attnIn_ball c hE.eps hE.g X) (attnIn_ball c hE.eps hE.g' X) i _
    fun j _ => ms_rmsnormGain_gain n c.eps hE.eps.le θ.g θ'.g (X j) K.δg hE.δg

/-- **The prop channel in the prefix norm**: if ms S_j ≤ Dv for every j ≤ i, the trained sublayer's output at i moves by
    at most Λ Dv = KU (G²/ε) Dv (RMSNorm is (G/√ε)-Lipschitz, then `attnCore_lip`). -/
theorem prop_le (hE : AttnEnv c θ θ' K) (X S : Fin T → Fin n → ℝ) (i : Fin T) (Dv : ℝ)
    (hS : ∀ j ≤ i, ms n (S j) ≤ Dv) :
    ms n (fun a => attn c e θ' (fun j b => X j b + S j b) i a - attn c e θ' X i a) ≤ K.Λ c n H * Dv := by
  have h := attnCore_lip (e := e) (θ := θ') K hE.q' hE.k' hE.v' hE.o' (attnIn_ball c hE.eps hE.g' X)
    (attnIn_ball c hE.eps hE.g' (fun j b => X j b + S j b)) i (K.G ^ 2 / c.eps * Dv) fun j hj => by
      have := ms_rmsnormGain_lip n c.eps hE.eps θ'.g (fun b => X j b + S j b) (X j) K.G hE.g'
      have e1 : (fun b => X j b + S j b - X j b) = S j := by funext b; ring
      rw [e1] at this
      exact this.trans (mul_le_mul_of_nonneg_left (hS j hj) (by have := hE.eps; positivity))
  calc _ ≤ _ := h
    _ = _ := by simp only [AttnConst.Λ]; ring

end Own

/-! ### the four bounds -/

/-- **The attention sublayer's four bounds**, at every position i, for any stream X and change S: output F, shared
    channel U0, local channel U1, and the prop channel's prefix Lipschitz bound Λ. -/
theorem attn_bounds {θ θ' : AttnPar n} {K : AttnConst} (hE : AttnEnv c θ θ' K) (X S : Fin T → Fin n → ℝ) (i : Fin T) :
    ms n ((attnSub c e θ θ').b X i) ≤ K.F H ∧ ms n ((attnSub c e θ θ').db X S 0 i) ≤ K.U0 H ∧
      ms n ((attnSub c e θ θ').db X S 1 i) ≤ K.U1 c n H ∧
      ∀ Dv, (∀ j ≤ i, ms n (S j) ≤ Dv) → ms n ((attnSub c e θ θ').db X S 2 i) ≤ K.Λ c n H * Dv := by
  refine ⟨?_, ?_, ?_, fun Dv hS => prop_le hE X S i Dv hS⟩
  · refine (attnCore_le hE.v hE.o (attnIn_ball c hE.eps hE.g X) i).trans (le_of_eq ?_)
    simp only [AttnConst.F]; ring
  · have h := ms_add2 n (fun a => attn c e (hybO θ θ') X i a - attn c e θ X i a)
      (fun a => attn c e (hybV θ θ') X i a - attn c e (hybO θ θ') X i a)
    have h1 := own_O (e := e) hE X i
    have h2 := own_V (e := e) hE X i
    calc _ ≤ _ := h
      _ ≤ _ := by simp only [AttnConst.U0]; nlinarith
  · have h := ms_add3 n (fun a => attn c e (hybQ θ θ') X i a - attn c e (hybV θ θ') X i a)
      (fun a => attn c e (hybK θ θ') X i a - attn c e (hybQ θ θ') X i a)
      (fun a => attn c e θ' X i a - attn c e (hybK θ θ') X i a)
    have h1 := own_Q (e := e) hE X i
    have h2 := own_K (e := e) hE X i
    have h3 := own_gain (e := e) hE X i
    calc _ ≤ _ := h
      _ ≤ _ := by simp only [AttnConst.U1]; nlinarith

/-- The four bounds as `SubOK` at any sublayer l of a stack that is an attention sublayer within the envelopes. -/
theorem attnSub_ok {S : ℕ → Sub T n} {l : ℕ} {θ θ' : AttnPar n} {K : AttnConst} (hl : S l = attnSub c e θ θ')
    (hE : AttnEnv c θ θ' K) (k : ℝ) (x0 s0 : Fin T → Fin n → ℝ) :
    SubOK S k x0 s0 (K.F H) (K.U0 H) (K.U1 c n H) (K.Λ c n H) l := by
  have hB := fun i => attn_bounds (e := e) hE (subx S k x0 s0 l) (subs S k x0 s0 l) i
  unfold SubOK
  rw [hl]
  exact ⟨mxs_le (fun i => (hB i).1) (K.F_nonneg H), mxs_le (fun i => (hB i).2.1) (K.U0_nonneg H),
    mxs_le (fun i => (hB i).2.2.1) (K.U1_nonneg c n H),
    mxs_le (fun i => (hB i).2.2.2 _ fun j _ => ms_le_mxs _ j)
      (mul_nonneg (K.Λ_nonneg c n H hE.eps) (mxs_nonneg _))⟩

end TensorEngine.Rules.TrainedDeep
