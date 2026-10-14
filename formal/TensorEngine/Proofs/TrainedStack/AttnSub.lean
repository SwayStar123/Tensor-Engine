/- The pre-norm causal multi-head attention sublayer, built from the shipped ops (`rmsnormGain`, `linear`, `contract`,
   `causalSoftmax`, `attendMap`; heads laid out by any e : Fin n ≃ Fin H × Fin D; the query and key projections read
   through score feature maps: the identity, or QK-norm `qkNorm`, a per-head `rmsnormGain`), and its four bounds for the
   depth recursion (claim `attention_sublayer_bounds`): an exact telescope θ → O' → (O', V') → (O', V', Q') →
   (O', V', Q', K') → θ' for the own changes, and the prop channel's Lipschitz bound in the prefix norm. The bounds read
   a feature map only through its mean-square gain and Lipschitz constant ρ and its step's gain μ (`FeatG`, `FeatS`). -/
import TensorEngine.Proofs.TrainedStack.AttnOps
import TensorEngine.Proofs.TrainedStack.PairStack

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

/-- One parameter point: the norm gain, the four matrices and the query and key feature maps (QK-norm's gains live in
    these). -/
structure AttnPar (n : ℕ) where
  g : Fin n → ℝ
  q : Fin n → Fin n → ℝ
  k : Fin n → Fin n → ℝ
  v : Fin n → Fin n → ℝ
  o : Fin n → Fin n → ℝ
  fq : (Fin n → ℝ) → Fin n → ℝ
  fk : (Fin n → ℝ) → Fin n → ℝ

variable {T n H D : ℕ}

/-- Head h's coordinates of a width-n vector. -/
def slice (e : Fin n ≃ Fin H × Fin D) (x : Fin n → ℝ) (h : Fin H) : Fin D → ℝ := fun o => x (e.symm (h, o))

/-- The score features: the query and key projections read through their feature maps. -/
noncomputable abbrev qfeat (c : AttnCfg) (θ : AttnPar n) (x : Fin n → ℝ) : Fin n → ℝ := θ.fq (linear c.kq θ.q x)
noncomputable abbrev kfeat (c : AttnCfg) (θ : AttnPar n) (x : Fin n → ℝ) : Fin n → ℝ := θ.fk (linear c.kk θ.k x)

/-- The merged heads on normalised inputs U: per head (e a).1 the scores `contract κ` of the query and key features'
    slices, the weights `causalSoftmax`, the output `attendMap` of the value slices. -/
noncomputable def attnZ (c : AttnCfg) (e : Fin n ≃ Fin H × Fin D) (θ : AttnPar n) (U : Fin T → Fin n → ℝ) :
    Fin T → Fin n → ℝ := fun i a =>
  attendMap (causalSoftmax (contract c.κ (fun j => slice e (qfeat c θ (U j)) (e a).1)
      (fun j => slice e (kfeat c θ (U j)) (e a).1)))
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

/-- The telescope's hybrids: O', then V', then Q' (with its feature map) replaced in θ; `hybK` is θ' with θ's gain. -/
def hybO (θ θ' : AttnPar n) : AttnPar n := { θ with o := θ'.o }
def hybV (θ θ' : AttnPar n) : AttnPar n := { θ with o := θ'.o, v := θ'.v }
def hybQ (θ θ' : AttnPar n) : AttnPar n := { θ with o := θ'.o, v := θ'.v, q := θ'.q, fq := θ'.fq }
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
def OpG {m nn : ℕ} (k : ℝ) (W : Fin m → Fin nn → ℝ) (a : ℝ) : Prop := ∀ x, ms m (linear k W x) ≤ a ^ 2 * ms nn x

/-- A score feature map with squared gain and squared Lipschitz constant at most ρ² in mean square. -/
def FeatG (n : ℕ) (f : (Fin n → ℝ) → Fin n → ℝ) (ρ : ℝ) : Prop :=
  (∀ x, ms n (f x) ≤ ρ ^ 2 * ms n x) ∧ ∀ x y, ms n (fun a => f x a - f y a) ≤ ρ ^ 2 * ms n (fun a => x a - y a)

/-- A feature map's step from f to f': ms(f' x − f x) ≤ μ² ms x. -/
def FeatS (n : ℕ) (f f' : (Fin n → ℝ) → Fin n → ℝ) (μ : ℝ) : Prop := ∀ x, ms n (fun a => f' x a - f x a) ≤ μ ^ 2 * ms n x

/-- The constants: gain bound G, the matrices' gain envelopes, the feature maps' constant ρ, the steps' gains. -/
structure AttnConst where
  G : ℝ
  aq : ℝ
  ak : ℝ
  av : ℝ
  ao : ℝ
  ρ : ℝ
  δg : ℝ
  δq : ℝ
  δk : ℝ
  δv : ℝ
  δo : ℝ
  μ : ℝ

/-- The base point θ and the trained point θ' within the envelopes (every hypothesis the bounds read). -/
structure AttnEnv (c : AttnCfg) (θ θ' : AttnPar n) (K : AttnConst) : Prop where
  eps : 0 < c.eps
  g : ∀ a, |θ.g a| ≤ K.G
  g' : ∀ a, |θ'.g a| ≤ K.G
  δg : ∀ a, |θ'.g a - θ.g a| ≤ K.δg
  q' : OpG c.kq θ'.q K.aq
  k : OpG c.kk θ.k K.ak
  k' : OpG c.kk θ'.k K.ak
  v : OpG c.kv θ.v K.av
  v' : OpG c.kv θ'.v K.av
  o : OpG c.ko θ.o K.ao
  o' : OpG c.ko θ'.o K.ao
  δq : OpG c.kq (fun a b => θ'.q a b - θ.q a b) K.δq
  δk : OpG c.kk (fun a b => θ'.k a b - θ.k a b) K.δk
  δv : OpG c.kv (fun a b => θ'.v a b - θ.v a b) K.δv
  δo : OpG c.ko (fun a b => θ'.o a b - θ.o a b) K.δo
  fq : FeatG n θ.fq K.ρ
  fq' : FeatG n θ'.fq K.ρ
  fk : FeatG n θ.fk K.ρ
  fk' : FeatG n θ'.fk K.ρ
  δfq : FeatS n θ.fq θ'.fq K.μ
  δfk : FeatS n θ.fk θ'.fk K.μ

namespace AttnConst

variable (K : AttnConst) (c : AttnCfg) (n H : ℕ)

/-- ν = |κ| n, the score per unit mean square of query and key. -/
noncomputable def ν : ℝ := |c.κ| * n

/-- The squared Lipschitz constant in the normalised inputs. -/
noncomputable def KU : ℝ :=
  2 * H * K.ao ^ 2 * K.av ^ 2 * (1 + 4 * ν c n ^ 2 * K.ρ ^ 4 * K.aq ^ 2 * K.ak ^ 2 * K.G ^ 4)

noncomputable def F : ℝ := H * K.ao ^ 2 * K.av ^ 2 * K.G ^ 2

noncomputable def U0 : ℝ := 2 * (H * K.δo ^ 2 * K.av ^ 2 * K.G ^ 2 + H * K.ao ^ 2 * K.δv ^ 2 * K.G ^ 2)

/-- A query or key step's squared move per unit G²: the feature map's step plus the matrix's. -/
noncomputable def mv (a δ : ℝ) : ℝ := 2 * K.μ ^ 2 * a ^ 2 + 2 * K.ρ ^ 2 * δ ^ 2

noncomputable def U1 : ℝ :=
  3 * (H * K.ao ^ 2 * K.av ^ 2 * K.G ^ 2 * (ν c n ^ 2 * K.ρ ^ 2 * K.ak ^ 2 * K.G ^ 4 * K.mv K.aq K.δq)
    + H * K.ao ^ 2 * K.av ^ 2 * K.G ^ 2 * (ν c n ^ 2 * K.ρ ^ 2 * K.aq ^ 2 * K.G ^ 4 * K.mv K.ak K.δk)
    + K.KU c n H * K.δg ^ 2)

noncomputable def Λ : ℝ := K.KU c n H * (K.G ^ 2 / c.eps)

theorem ν_sq : ν c n ^ 2 = c.κ ^ 2 * (n : ℝ) ^ 2 := by simp only [ν, mul_pow, sq_abs]

/-- The constants read a configuration only through κ (and ε for Λ). -/
theorem U1_congr {c' : AttnCfg} (h : c'.κ = c.κ) : K.U1 c' n H = K.U1 c n H := by simp only [U1, KU, ν, h]
theorem Λ_congr {c' : AttnCfg} (h : c'.κ = c.κ) (he : c'.eps = c.eps) : K.Λ c' n H = K.Λ c n H := by
  simp only [Λ, KU, ν, h, he]

theorem KU_nonneg : 0 ≤ K.KU c n H := by unfold KU; positivity
theorem F_nonneg : 0 ≤ K.F H := by unfold F; positivity
theorem U0_nonneg : 0 ≤ K.U0 H := by unfold U0; positivity
theorem mv_nonneg (a δ : ℝ) : 0 ≤ K.mv a δ := by unfold mv; positivity
theorem U1_nonneg : 0 ≤ K.U1 c n H := by
  have := K.KU_nonneg c n H; have := K.mv_nonneg K.aq K.δq; have := K.mv_nonneg K.ak K.δk; unfold U1; positivity
theorem Λ_nonneg (heps : 0 < c.eps) : 0 ≤ K.Λ c n H := by have := K.KU_nonneg c n H; unfold Λ; positivity

/-- The constants that read ν are monotone in it. -/
theorem KU_mono {c' : AttnCfg} {n' : ℕ} (h : ν c n ≤ ν c' n') : K.KU c n H ≤ K.KU c' n' H := by
  have h0 : 0 ≤ ν c n := by unfold ν; positivity
  have h2 : ν c n ^ 2 ≤ ν c' n' ^ 2 := pow_le_pow_left₀ h0 h 2
  unfold KU
  gcongr 2 * _ * _ * _ * (1 + 4 * ?_ * _ * _ * _ * _)

theorem U1_mono {c' : AttnCfg} {n' : ℕ} (h : ν c n ≤ ν c' n') : K.U1 c n H ≤ K.U1 c' n' H := by
  have h0 : 0 ≤ ν c n := by unfold ν; positivity
  have h2 : ν c n ^ 2 ≤ ν c' n' ^ 2 := pow_le_pow_left₀ h0 h 2
  have hK := K.KU_mono c n H h
  unfold U1 mv
  gcongr 3 * (_ * (?_ * _ * _ * _ * _) + _ * (?_ * _ * _ * _ * _) + ?_ * _)

theorem Λ_mono {c' : AttnCfg} {n' : ℕ} (h : ν c n ≤ ν c' n') (he : c'.eps = c.eps) (heps : 0 ≤ c.eps) :
    K.Λ c n H ≤ K.Λ c' n' H := by
  unfold Λ
  rw [he]
  exact mul_le_mul_of_nonneg_right (K.KU_mono c n H h) (by positivity)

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

theorem linear_sub {m nn : ℕ} (k : ℝ) (W : Fin m → Fin nn → ℝ) (x y : Fin nn → ℝ) :
    (fun a => linear k W x a - linear k W y a) = linear k W (fun b => x b - y b) := by
  funext a; simp only [linear_apply, mul_sub, Finset.sum_sub_distrib, sub_mul]

theorem linear_subW {m nn : ℕ} (k : ℝ) (W W' : Fin m → Fin nn → ℝ) (x : Fin nn → ℝ) :
    (fun a => linear k W' x a - linear k W x a) = linear k (fun a b => W' a b - W a b) x := by
  funext a; simp only [linear_apply, sub_mul, Finset.sum_sub_distrib]

theorem OpG.sub {m nn : ℕ} {k : ℝ} {W : Fin m → Fin nn → ℝ} {a : ℝ} (h : OpG k W a) (x y : Fin nn → ℝ) :
    ms m (fun b => linear k W x b - linear k W y b) ≤ a ^ 2 * ms nn (fun b => x b - y b) := by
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
  fun j => (∑ o, slice e (qfeat c θ (U i)) h o * slice e (kfeat c θ (U j)) h o) * c.κ

theorem attnZ_slice (c : AttnCfg) (e : Fin n ≃ Fin H × Fin D) (θ : AttnPar n) (U : Fin T → Fin n → ℝ) (i : Fin T)
    (h : Fin H) (o : Fin D) :
    slice e (attnZ c e θ U i) h o
      = ∑ j, causalSoftmaxRow i (attnS c e θ U h i) j * slice e (linear c.kv θ.v (U j)) h o := by
  have hs : contract c.κ (fun j => slice e (qfeat c θ (U j)) h) (fun j => slice e (kfeat c θ (U j)) h) i
      = attnS c e θ U h i := by
    funext j; simp only [attnS, contract_apply]
  simp only [slice, attnZ, Equiv.apply_symm_apply, attendMap_apply, causalSoftmax]
  rw [hs]

variable (c : AttnCfg) (e : Fin n ≃ Fin H × Fin D)

/-- A score change's square: κ² (2 |Δq|² |k'|² + 2 |q|² |Δk|²) on the head (general query and key moves). -/
theorem score_change_sq (θ θ' : AttnPar n) (U U' : Fin T → Fin n → ℝ) (h : Fin H) (i j : Fin T) :
    (attnS c e θ' U' h i j - attnS c e θ U h i j) ^ 2 ≤ c.κ ^ 2 *
      (2 * ((∑ o, (slice e (qfeat c θ' (U' i)) h o - slice e (qfeat c θ (U i)) h o) ^ 2)
        * ∑ o, slice e (kfeat c θ' (U' j)) h o ^ 2)
      + 2 * ((∑ o, slice e (qfeat c θ (U i)) h o ^ 2)
        * ∑ o, (slice e (kfeat c θ' (U' j)) h o - slice e (kfeat c θ (U j)) h o) ^ 2)) := by
  have e1 : attnS c e θ' U' h i j - attnS c e θ U h i j
      = (∑ o, slice e (qfeat c θ' (U' i)) h o * slice e (kfeat c θ' (U' j)) h o
        - ∑ o, slice e (qfeat c θ (U i)) h o * slice e (kfeat c θ (U j)) h o) * c.κ := by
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
theorem value_sq_le {k : ℝ} {W : Fin n → Fin n → ℝ} {a G : ℝ} (hv : OpG k W a) {U : Fin T → Fin n → ℝ}
    (hU : InBall n U G) (h : Fin H) (j : Fin T) : ∑ o, slice e (linear k W (U j)) h o ^ 2 ≤ n * (a ^ 2 * G ^ 2) :=
  (slice_sq_le e _ h).trans (mul_le_mul_of_nonneg_left ((hv _).trans
    (mul_le_mul_of_nonneg_left (hU j) (sq_nonneg _))) (Nat.cast_nonneg _))

/-! ### score features -/

/-- A projection's feature on the G-ball: per head at most n ρ² a² G². -/
theorem feat_sq_le {f : (Fin n → ℝ) → Fin n → ℝ} {ρ : ℝ} (hf : FeatG n f ρ) {k : ℝ} {W : Fin n → Fin n → ℝ}
    {a G : ℝ} (hW : OpG k W a) {u : Fin n → ℝ} (hu : ms n u ≤ G ^ 2) (h : Fin H) :
    ∑ o, slice e (f (linear k W u)) h o ^ 2 ≤ n * (ρ ^ 2 * a ^ 2 * G ^ 2) := by
  refine (slice_sq_le e _ h).trans (mul_le_mul_of_nonneg_left ?_ (Nat.cast_nonneg _))
  calc ms n (f (linear k W u)) ≤ ρ ^ 2 * ms n (linear k W u) := hf.1 _
    _ ≤ ρ ^ 2 * (a ^ 2 * G ^ 2) :=
        mul_le_mul_of_nonneg_left ((hW u).trans (mul_le_mul_of_nonneg_left hu (sq_nonneg _))) (sq_nonneg _)
    _ = _ := by ring

/-- A projection's feature under an input move of mean square at most E: per head at most n ρ² a² E. -/
theorem feat_lip_sq {f : (Fin n → ℝ) → Fin n → ℝ} {ρ : ℝ} (hf : FeatG n f ρ) {k : ℝ} {W : Fin n → Fin n → ℝ} {a : ℝ}
    (hW : OpG k W a) (u u' : Fin n → ℝ) {E : ℝ} (hE : ms n (fun b => u' b - u b) ≤ E) (h : Fin H) :
    ∑ o, (slice e (f (linear k W u')) h o - slice e (f (linear k W u)) h o) ^ 2 ≤ n * (ρ ^ 2 * a ^ 2 * E) := by
  simp only [slice_sub]
  refine (slice_sq_le e _ h).trans (mul_le_mul_of_nonneg_left ?_ (Nat.cast_nonneg _))
  calc _ ≤ ρ ^ 2 * ms n (fun b => linear k W u' b - linear k W u b) := hf.2 _ _
    _ ≤ ρ ^ 2 * (a ^ 2 * E) :=
        mul_le_mul_of_nonneg_left ((hW.sub u' u).trans (mul_le_mul_of_nonneg_left hE (sq_nonneg _))) (sq_nonneg _)
    _ = _ := by ring

/-- A query or key step (the matrix W → W' and the feature map f → f') on the G-ball: per head at most
    n G² (2 μ² a'² + 2 ρ² δ²). -/
theorem feat_step_sq {f f' : (Fin n → ℝ) → Fin n → ℝ} {ρ μ : ℝ} (hf : FeatG n f ρ) (hs : FeatS n f f' μ) {k : ℝ}
    {W W' : Fin n → Fin n → ℝ} {a' δ : ℝ} (hW' : OpG k W' a') (hδ : OpG k (fun a b => W' a b - W a b) δ)
    {u : Fin n → ℝ} {G : ℝ} (hu : ms n u ≤ G ^ 2) (h : Fin H) :
    ∑ o, (slice e (f' (linear k W' u)) h o - slice e (f (linear k W u)) h o) ^ 2
      ≤ n * (G ^ 2 * (2 * μ ^ 2 * a' ^ 2 + 2 * ρ ^ 2 * δ ^ 2)) := by
  simp only [slice_sub]
  refine (slice_sq_le e _ h).trans (mul_le_mul_of_nonneg_left ?_ (Nat.cast_nonneg _))
  have e1 : (fun b => f' (linear k W' u) b - f (linear k W u) b)
      = fun b => (f' (linear k W' u) b - f (linear k W' u) b) + (f (linear k W' u) b - f (linear k W u) b) := by
    funext b; ring
  rw [e1]
  have h1 := hs (linear k W' u)
  have h2 := hf.2 (linear k W' u) (linear k W u)
  rw [linear_subW] at h2
  have h3 := (hW' u).trans (mul_le_mul_of_nonneg_left hu (sq_nonneg a'))
  have h4 := (hδ u).trans (mul_le_mul_of_nonneg_left hu (sq_nonneg δ))
  have h5 := mul_le_mul_of_nonneg_left h3 (sq_nonneg μ)
  have h6 := mul_le_mul_of_nonneg_left h4 (sq_nonneg ρ)
  refine (ms_add2 n _ _).trans ?_
  nlinarith

/-! ### the sublayer's bounds -/

/-- The merged heads: ms(z_i) ≤ H av² G² at every position (value route). -/
theorem attnZ_le {θ : AttnPar n} {G av : ℝ} (hv : OpG c.kv θ.v av) {U : Fin T → Fin n → ℝ} (hU : InBall n U G)
    (i : Fin T) : ms n (attnZ c e θ U i) ≤ H * (av ^ 2 * G ^ 2) :=
  ms_of_heads e _ _ (by positivity) fun h => by
    simp only [attnZ_slice]
    exact head_value i _ _ _ fun j _ => value_sq_le hv hU h j

/-- **The output**: ms(f_i) ≤ ao² H av² G² at every position. -/
theorem attnCore_le {θ : AttnPar n} {G av ao : ℝ} (hv : OpG c.kv θ.v av) (ho : OpG c.ko θ.o ao)
    {U : Fin T → Fin n → ℝ} (hU : InBall n U G) (i : Fin T) :
    ms n (attnCore c e θ U i) ≤ ao ^ 2 * (H * (av ^ 2 * G ^ 2)) :=
  (ho _).trans (mul_le_mul_of_nonneg_left (attnZ_le hv hU i) (sq_nonneg _))

/-- **Lipschitz in the normalised inputs**: if ms(U'_j − U_j) ≤ E on the prefix j ≤ i (both inputs in the G-ball), the
    output at i moves by at most KU E: the value route (2 av² E per head) plus the probability route (the scores move by
    at most 2 ν ρ² aq ak G √E, the weights by that in ℓ1, `csr_l1_sup`). -/
theorem attnCore_lip (K : AttnConst) {θ : AttnPar n} (hq : OpG c.kq θ.q K.aq) (hk : OpG c.kk θ.k K.ak)
    (hv : OpG c.kv θ.v K.av) (ho : OpG c.ko θ.o K.ao) (hfq : FeatG n θ.fq K.ρ) (hfk : FeatG n θ.fk K.ρ)
    {U U' : Fin T → Fin n → ℝ} (hU : InBall n U K.G) (hU' : InBall n U' K.G) (i : Fin T) (E : ℝ)
    (hE : ∀ j ≤ i, ms n (fun b => U' j b - U j b) ≤ E) :
    ms n (fun b => attnCore c e θ U' i b - attnCore c e θ U i b) ≤ K.KU c n H * E := by
  have hE0 : 0 ≤ E := le_trans (ms_nonneg _ _) (hE i le_rfl)
  have hn0 : (0 : ℝ) ≤ n := Nat.cast_nonneg _
  set ν := AttnConst.ν c n
  -- squared norms of the values' moves
  have dsl : ∀ h j, j ≤ i →
      ∑ o, (slice e (linear c.kv θ.v (U' j)) h o - slice e (linear c.kv θ.v (U j)) h o) ^ 2 ≤ n * (K.av ^ 2 * E) :=
    fun h j hj => by
      simp only [slice_sub]
      exact (slice_sq_le e _ h).trans (mul_le_mul_of_nonneg_left ((hv.sub _ _).trans
        (mul_le_mul_of_nonneg_left (hE j hj) (sq_nonneg _))) hn0)
  set Δ := Real.sqrt (4 * ν ^ 2 * K.ρ ^ 4 * K.aq ^ 2 * K.ak ^ 2 * K.G ^ 2 * E)
  have hΔ2 : Δ ^ 2 = 4 * ν ^ 2 * K.ρ ^ 4 * K.aq ^ 2 * K.ak ^ 2 * K.G ^ 2 * E := Real.sq_sqrt (by positivity)
  have hscore : ∀ h, ∀ j ≤ i, |attnS c e θ U' h i j - attnS c e θ U h i j| ≤ Δ := fun h j hj => by
    refine Real.abs_le_sqrt ((score_change_sq c e θ θ U U' h i j).trans ?_)
    have a1 := feat_lip_sq (e := e) hfq hq (U i) (U' i) (hE i le_rfl) h
    have a2 := feat_sq_le (e := e) hfk hk (hU' j) h
    have a3 := feat_sq_le (e := e) hfq hq (hU i) h
    have a4 := feat_lip_sq (e := e) hfk hk (U j) (U' j) (hE j hj) h
    have p1 := mul_le_mul a1 a2 (Finset.sum_nonneg fun o _ => sq_nonneg _) (by positivity)
    have p2 := mul_le_mul a3 a4 (Finset.sum_nonneg fun o _ => sq_nonneg _) (by positivity)
    rw [AttnConst.ν_sq]
    have hκ := sq_nonneg c.κ
    calc c.κ ^ 2 * (2 * _ + 2 * _)
        ≤ c.κ ^ 2 * (2 * (n * (K.ρ ^ 2 * K.aq ^ 2 * E) * (n * (K.ρ ^ 2 * K.ak ^ 2 * K.G ^ 2)))
          + 2 * (n * (K.ρ ^ 2 * K.aq ^ 2 * K.G ^ 2) * (n * (K.ρ ^ 2 * K.ak ^ 2 * E)))) := by gcongr
      _ = _ := by ring
  -- per head: value route plus probability route
  have hhead : ∀ h, ∑ o, slice e (fun b => attnZ c e θ U' i b - attnZ c e θ U i b) h o ^ 2
      ≤ n * (2 * K.av ^ 2 * (1 + 4 * ν ^ 2 * K.ρ ^ 4 * K.aq ^ 2 * K.ak ^ 2 * K.G ^ 4) * E) := fun h => by
    set p' := causalSoftmaxRow i (attnS c e θ U' h i)
    set p := causalSoftmaxRow i (attnS c e θ U h i)
    set v' := fun j => slice e (linear c.kv θ.v (U' j)) h
    set v := fun j => slice e (linear c.kv θ.v (U j)) h
    have split : ∀ o, slice e (fun b => attnZ c e θ U' i b - attnZ c e θ U i b) h o
        = ∑ j, p' j * (v' j o - v j o) + ∑ j, (p' j - p j) * v j o := fun o => by
      rw [← slice_sub, attnZ_slice, attnZ_slice, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl fun j _ => by ring
    have r1 := head_value i (attnS c e θ U' h i) (fun j o => v' j o - v j o) (n * (K.av ^ 2 * E))
      fun j hj => dsl h j hj
    have r2 := head_prob i (attnS c e θ U h i) (attnS c e θ U' h i) v Δ (n * (K.av ^ 2 * K.G ^ 2))
      (hscore h) fun j _ => value_sq_le (e := e) hv hU h j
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
    _ ≤ K.ao ^ 2 * (H * (2 * K.av ^ 2 * (1 + 4 * ν ^ 2 * K.ρ ^ 4 * K.aq ^ 2 * K.ak ^ 2 * K.G ^ 4) * E)) :=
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
      (∑ o, slice e (qfeat c θ' (U i)) h o * slice e (kfeat c θ (U j)) h o) * c.κ := rfl
theorem attnS_hybK (U : Fin T → Fin n → ℝ) :
    attnS c e (hybK θ θ') U = fun h i j =>
      (∑ o, slice e (qfeat c θ' (U i)) h o * slice e (kfeat c θ' (U j)) h o) * c.κ := rfl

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

/-- Two points with the same values and output matrix whose scores move by at most √X on the prefix: the output moves
    by at most ao² H av² G² X (the probability route). -/
theorem core_scores {θa θb : AttnPar n} {G av ao X : ℝ} (hv : θa.v = θb.v) (ho : θa.o = θb.o)
    (hvb : OpG c.kv θb.v av) (hob : OpG c.ko θb.o ao) {U : Fin T → Fin n → ℝ} (hU : InBall n U G) (i : Fin T)
    (hX : 0 ≤ X) (hs : ∀ h, ∀ j ≤ i, (attnS c e θb U h i j - attnS c e θa U h i j) ^ 2 ≤ X) :
    ms n (fun a => attnCore c e θb U i a - attnCore c e θa U i a) ≤ ao ^ 2 * (H * (av ^ 2 * G ^ 2 * X)) := by
  simp only [attnCore, ho]
  refine (hob.sub _ _).trans (mul_le_mul_of_nonneg_left (ms_of_heads e _ _ (by positivity) fun h => ?_) (sq_nonneg _))
  have split : ∀ o, slice e (fun b => attnZ c e θb U i b - attnZ c e θa U i b) h o
      = ∑ j, (causalSoftmaxRow i (attnS c e θb U h i) j - causalSoftmaxRow i (attnS c e θa U h i) j)
        * slice e (linear c.kv θb.v (U j)) h o := fun o => by
    rw [← slice_sub, attnZ_slice, attnZ_slice, hv, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun j _ => by rw [sub_mul]
  simp only [split]
  have := head_prob i _ _ _ _ _ (fun j hj => Real.abs_le_sqrt (hs h j hj)) fun j _ => value_sq_le (e := e) hvb hU h j
  rw [Real.sq_sqrt hX] at this
  calc _ ≤ _ := this
    _ = _ := by ring

/-- The Q step at (O', V'): the scores move by ⟨q̃' u_i − q̃ u_i, k̃ u_j⟩ κ (the matrix's and the feature map's steps), at
    most ao² H av² G² ν² ρ² ak² G⁴ mv(aq, δq). -/
theorem own_Q (hE : AttnEnv c θ θ' K) (X : Fin T → Fin n → ℝ) (i : Fin T) :
    ms n (fun a => attn c e (hybQ θ θ') X i a - attn c e (hybV θ θ') X i a)
      ≤ K.ao ^ 2 * (H * (K.av ^ 2 * K.G ^ 2 * (AttnConst.ν c n ^ 2 * K.ρ ^ 2 * K.ak ^ 2 * K.G ^ 4 * K.mv K.aq K.δq))) := by
  have hU := attnIn_ball c hE.eps hE.g X
  refine core_scores (θa := hybV θ θ') (θb := hybQ θ θ') rfl rfl hE.v' hE.o' hU i (by
    have := K.mv_nonneg K.aq K.δq; positivity) fun h j _ => ?_
  set U := attnIn c θ.g X
  have e1 : attnS c e (hybQ θ θ') U h i j - attnS c e (hybV θ θ') U h i j
      = (∑ o, slice e (qfeat c θ' (U i)) h o * slice e (kfeat c θ (U j)) h o
        - ∑ o, slice e (qfeat c θ (U i)) h o * slice e (kfeat c θ (U j)) h o) * c.κ := by
    rw [attnS_hybQ, attnS_hybV]; simp only [attnS]; ring
  have d1 := dot_sub_sq_le (slice e (qfeat c θ (U i)) h) (slice e (qfeat c θ' (U i)) h) (slice e (kfeat c θ (U j)) h)
  have a1 := feat_step_sq (e := e) hE.fq hE.δfq hE.q' hE.δq (hU i) h
  have a2 := feat_sq_le (e := e) hE.fk hE.k (hU j) h
  rw [e1, mul_pow, AttnConst.ν_sq]
  calc _ ≤ (n * (K.G ^ 2 * K.mv K.aq K.δq)) * (n * (K.ρ ^ 2 * K.ak ^ 2 * K.G ^ 2)) * c.κ ^ 2 :=
        mul_le_mul_of_nonneg_right (d1.trans (mul_le_mul a1 a2 (Finset.sum_nonneg fun o _ => sq_nonneg _)
          (by have := K.mv_nonneg K.aq K.δq; positivity))) (sq_nonneg _)
    _ = _ := by ring

/-- The K step at (O', V', Q'): the scores move by ⟨q̃' u_i, k̃' u_j − k̃ u_j⟩ κ, at most
    ao² H av² G² ν² ρ² aq² G⁴ mv(ak, δk). -/
theorem own_K (hE : AttnEnv c θ θ' K) (X : Fin T → Fin n → ℝ) (i : Fin T) :
    ms n (fun a => attn c e (hybK θ θ') X i a - attn c e (hybQ θ θ') X i a)
      ≤ K.ao ^ 2 * (H * (K.av ^ 2 * K.G ^ 2 * (AttnConst.ν c n ^ 2 * K.ρ ^ 2 * K.aq ^ 2 * K.G ^ 4 * K.mv K.ak K.δk))) := by
  have hU := attnIn_ball c hE.eps hE.g X
  refine core_scores (θa := hybQ θ θ') (θb := hybK θ θ') rfl rfl hE.v' hE.o' hU i (by
    have := K.mv_nonneg K.ak K.δk; positivity) fun h j _ => ?_
  set U := attnIn c θ.g X
  have e1 : attnS c e (hybK θ θ') U h i j - attnS c e (hybQ θ θ') U h i j
      = (∑ o, slice e (kfeat c θ' (U j)) h o * slice e (qfeat c θ' (U i)) h o
        - ∑ o, slice e (kfeat c θ (U j)) h o * slice e (qfeat c θ' (U i)) h o) * c.κ := by
    rw [attnS_hybQ, attnS_hybK]
    simp only [mul_comm (slice e (qfeat c θ' (U i)) h _)]
    ring
  have d1 := dot_sub_sq_le (slice e (kfeat c θ (U j)) h) (slice e (kfeat c θ' (U j)) h) (slice e (qfeat c θ' (U i)) h)
  have a1 := feat_step_sq (e := e) hE.fk hE.δfk hE.k' hE.δk (hU j) h
  have a2 := feat_sq_le (e := e) hE.fq' hE.q' (hU i) h
  rw [e1, mul_pow, AttnConst.ν_sq]
  calc _ ≤ (n * (K.G ^ 2 * K.mv K.ak K.δk)) * (n * (K.ρ ^ 2 * K.aq ^ 2 * K.G ^ 2)) * c.κ ^ 2 :=
        mul_le_mul_of_nonneg_right (d1.trans (mul_le_mul a1 a2 (Finset.sum_nonneg fun o _ => sq_nonneg _)
          (by have := K.mv_nonneg K.ak K.δk; positivity))) (sq_nonneg _)
    _ = _ := by ring

/-- The gain step at θ': the normalised inputs move by at most δg², so the output by at most KU δg². -/
theorem own_gain (hE : AttnEnv c θ θ' K) (X : Fin T → Fin n → ℝ) (i : Fin T) :
    ms n (fun a => attn c e θ' X i a - attn c e (hybK θ θ') X i a) ≤ K.KU c n H * K.δg ^ 2 :=
  attnCore_lip (e := e) (θ := θ') K hE.q' hE.k' hE.v' hE.o' hE.fq' hE.fk' (attnIn_ball c hE.eps hE.g X)
    (attnIn_ball c hE.eps hE.g' X) i _
    fun j _ => ms_rmsnormGain_gain n c.eps hE.eps.le θ.g θ'.g (X j) K.δg hE.δg

/-- **The prop channel in the prefix norm**: if ms S_j ≤ Dv for every j ≤ i, the trained sublayer's output at i moves by
    at most Λ Dv = KU (G²/ε) Dv (RMSNorm is (G/√ε)-Lipschitz, then `attnCore_lip`). -/
theorem prop_le (hE : AttnEnv c θ θ' K) (X S : Fin T → Fin n → ℝ) (i : Fin T) (Dv : ℝ)
    (hS : ∀ j ≤ i, ms n (S j) ≤ Dv) :
    ms n (fun a => attn c e θ' (fun j b => X j b + S j b) i a - attn c e θ' X i a) ≤ K.Λ c n H * Dv := by
  have h := attnCore_lip (e := e) (θ := θ') K hE.q' hE.k' hE.v' hE.o' hE.fq' hE.fk' (attnIn_ball c hE.eps hE.g' X)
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

/-- **The attention sublayer's four bounds for every stream and change** (`SubBound`; the prefix norm gives the `mxs`
    form). -/
theorem attnSub_bound {θ θ' : AttnPar n} {K : AttnConst} (hE : AttnEnv c θ θ' K) :
    SubBound (T := T) (attnSub c e θ θ') (K.F H) (K.U0 H) (K.U1 c n H) (K.Λ c n H) := fun X V =>
  have hB := fun i => attn_bounds (e := e) hE X V i
  ⟨mxs_le (fun i => (hB i).1) (K.F_nonneg H), mxs_le (fun i => (hB i).2.1) (K.U0_nonneg H),
    mxs_le (fun i => (hB i).2.2.1) (K.U1_nonneg c n H),
    mxs_le (fun i => (hB i).2.2.2 _ fun j _ => ms_le_mxs _ j) (mul_nonneg (K.Λ_nonneg c n H hE.eps) (mxs_nonneg _))⟩

end TensorEngine.Rules.TrainedDeep
