/- One SGD step with EVERY parameter trained (stream / embedding, readout, W_Q, W_K, W_V, W_O) at fixed head_dim, H = m
   heads, as a MOMENT-FREE block program plus statistics that read moments.

   The network: S positions with distinct tokens, stream x_p = E_p b/√n and readout r = R b/√n (E_p, R dense n x n,
   b the basis input √dh e_0 per block: iid N(0, 1) vectors), per-head attention o_p, y_p = W_O o_p/√n,
   f_p = <r, y_p>_n, loss Σ_p (f_p − y*_p)²/2, λ_p = f_p − y*_p, SGD with learning rate η n on every parameter.

   The reuse of a matrix on a moment-dependent vector is avoided by EXACT linearity: the gradient at the queries of
   position p is λ_p hq_p (the head backward depends linearly on the incoming gradient of its own query position), the
   gradients at the keys / values are Σ_p'' λ_p'' hk^(p'')_p, Σ_p'' λ_p'' hv^(p'')_p with moment-free per-head vectors,
   so the stream step x¹_p = x_p − η (λ_p W_Qᵀ hq_p + Σ_p'' λ_p'' (W_Kᵀ hk^(p'')_p + W_Vᵀ hv^(p'')_p))/√n is a linear
   combination, with moment coefficients, of transposed uses on MOMENT-FREE inputs, and W_Q x¹_p (likewise W_K, W_V) is
   the same combination of forward uses on those (moment-free) vectors: the Ż terms W_Q W_Qᵀ hq_p/n are instructions of
   a moment-free program. The readout: r¹ = r − η Σ_p λ_p y_p, u¹ = W_O,1ᵀ r¹/√n = u − η Σ_p λ_p W_Oᵀ y_p/√n
   − η <r, r¹>_n Σ_p λ_p o_p with <r, r¹>_n = <r, r>_n − η Σ_p λ_p f_p. So `block_master_stat` gives the limit of every
   statistic of the state after the step, with NO rank, pivot or nondegeneracy hypothesis. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Blocks.TrainExec

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Blocks

open Programs
open Limits (PseudoLipschitz)

/-! ### Layout -/

/-- Number of moment-free stream-step sources: S query pieces, S² key pieces, S² value pieces. -/
abbrev aNZ (S : ℕ) : ℕ := S + 2 * (S * S)

/-- Start of the forward uses of W_Q, W_K, W_V on the stream-step sources. -/
abbrev aZB (S : ℕ) : ℕ := 6 * S + 2 + aNZ S

/-- Number of instructions. -/
abbrev aK (S : ℕ) : ℕ := aZB S + 3 * aNZ S

/-- Matrix index of instruction k: E_p (p < S), R = S, W_Q = S + 1, W_K = S + 2, W_V = S + 3, W_O = S + 4. -/
def aMatN (S k : ℕ) : ℕ :=
  if k < S then k
  else if k = S then S
  else if k < 2 * S + 1 then S + 1
  else if k < 3 * S + 1 then S + 2
  else if k < 4 * S + 1 then S + 3
  else if k < 6 * S + 2 then S + 4
  else if k < 7 * S + 2 then S + 1
  else if k < 7 * S + 2 + S * S then S + 2
  else if k < 7 * S + 2 + 2 * (S * S) then S + 3
  else if k < 8 * S + 2 + 4 * (S * S) then S + 1
  else if k < 9 * S + 2 + 6 * (S * S) then S + 2
  else S + 3

lemma aMatN_lt (S k : ℕ) : aMatN S k < S + 5 := by
  unfold aMatN
  by_cases h : k < S
  · rw [if_pos h]
    omega
  · rw [if_neg h]
    repeat' (first | (rw [ite_eq_ite]) | split)
    all_goals omega

/-- Matrices: E_p (p < S), R = S, W_Q = S + 1, W_K = S + 2, W_V = S + 3, W_O = S + 4. -/
def aMat (S k : ℕ) : Fin (S + 5) := ⟨aMatN S k, aMatN_lt S k⟩

/-- Transposed uses: W_Oᵀ r (4 S + 1), W_Oᵀ y_p (5 S + 2 ..), W_Qᵀ hq, W_Kᵀ hk, W_Vᵀ hv (6 S + 2 .. 6 S + 2 + aNZ S). -/
def aTr (S k : ℕ) : Bool := decide (k = 4 * S + 1 ∨ (5 * S + 2 ≤ k ∧ k < 6 * S + 2 + aNZ S))

section Inputs

variable {k : ℕ} (S dh : ℕ) (τ : ℝ) (u : Fin k → Fin dh → ℝ)

/-- The per-head arrays read from the earlier block rows: queries, keys, values at the stream, u = W_Oᵀ r/√n. -/
def aq : Fin S → Fin dh → ℝ := fun p c => rdc u (S + 1 + p) c
def ak : Fin S → Fin dh → ℝ := fun p c => rdc u (2 * S + 1 + p) c
def av : Fin S → Fin dh → ℝ := fun p c => rdc u (3 * S + 1 + p) c
def au : Fin dh → ℝ := fun c => rdc u (4 * S + 1) c

/-- Attention output of position p. -/
def aOutIn (p : ℕ) (b : Fin dh) : ℝ :=
  if hp : p < S then headOut S dh τ (aq S dh u) (ak S dh u) (av S dh u) ⟨p, hp⟩ b else 0

/-- The query piece hq_p: the head backward at query p with incoming gradient u at every position. -/
def aHq (p : ℕ) (b : Fin dh) : ℝ :=
  if hp : p < S then headDQ S dh τ (aq S dh u) (ak S dh u) (av S dh u) (fun _ c => au S dh u c) ⟨p, hp⟩ b else 0

/-- The key piece hk^(p'')_p: the head backward at key p with incoming gradient u at position p'' only. -/
def aHk (p'' p : ℕ) (b : Fin dh) : ℝ :=
  if hp : p < S then headDK S dh τ (aq S dh u) (ak S dh u) (av S dh u)
    (fun p' c => if (p' : ℕ) = p'' then au S dh u c else 0) ⟨p, hp⟩ b else 0

/-- The value piece hv^(p'')_p. -/
def aHv (p'' p : ℕ) (b : Fin dh) : ℝ :=
  if hp : p < S then headDV S dh τ (aq S dh u) (ak S dh u) (av S dh u)
    (fun p' c => if (p' : ℕ) = p'' then au S dh u c else 0) ⟨p, hp⟩ b else 0

/-- The input of instruction k at block j, channel b. -/
def aPhi (b : Fin dh) : ℝ :=
  if k ≤ S then (if (b : ℕ) = 0 then Real.sqrt dh else 0)
  else if k < 4 * S + 1 then rdc u ((k - (S + 1)) % S) b
  else if k = 4 * S + 1 then rdc u S b
  else if k < 5 * S + 2 then aOutIn S dh τ u (k - (4 * S + 2)) b
  else if k < 6 * S + 2 then rdc u (k - S) b
  else if k < 7 * S + 2 then aHq S dh τ u (k - (6 * S + 2)) b
  else if k < 7 * S + 2 + S * S then aHk S dh τ u ((k - (7 * S + 2)) / S) ((k - (7 * S + 2)) % S) b
  else if k < 6 * S + 2 + aNZ S then aHv S dh τ u ((k - (7 * S + 2 + S * S)) / S) ((k - (7 * S + 2 + S * S)) % S) b
  else if k < aK S then rdc u (6 * S + 2 + (k - aZB S) % aNZ S) b
  else 0

end Inputs

/-- The one-step program with every parameter trained. -/
def allSpec (S dh : ℕ) (τ : ℝ) (hdh : 0 < dh) : Spec dh :=
  Spec.mk' (S + 5) (fun _ => dh) (fun _ => dh) (aMat S) (aTr S) (fun _ => 1) (fun k _ u b => aPhi S dh τ u b)
    (fun _ _ _ => 0) hdh (fun _ => le_rfl) (fun _ => le_rfl)

section PL

variable {N k : ℕ} (S dh : ℕ) (τ : ℝ)

lemma plx_aOutIn (p : ℕ) (b : Fin dh) : PLx (fun v : Fin (k + k * dh) → ℝ => aOutIn S dh τ (viewB v) p b) := by
  unfold aOutIn
  by_cases hp : p < S
  · simp only [dif_pos hp]
    exact plx_headOut τ (fun v => aq S dh (viewB v)) (fun v => ak S dh (viewB v)) (fun v => av S dh (viewB v))
      (fun _ _ => plx_rdc _ _ _ _) (fun _ _ => plx_rdc _ _ _ _) (fun _ _ => plx_rdc _ _ _ _) _ _
  · simp only [dif_neg hp]
    exact PLx.const 0

lemma plx_aHq (p : ℕ) (b : Fin dh) : PLx (fun v : Fin (k + k * dh) → ℝ => aHq S dh τ (viewB v) p b) := by
  unfold aHq
  by_cases hp : p < S
  · simp only [dif_pos hp]
    exact plx_headDQ (fun v => aq S dh (viewB v)) (fun v => ak S dh (viewB v)) (fun v => av S dh (viewB v))
      (fun v _ c => au S dh (viewB v) c) (fun _ _ => plx_rdc _ _ _ _) (fun _ _ => plx_rdc _ _ _ _)
      (fun _ _ => plx_rdc _ _ _ _) (fun _ _ => plx_rdc _ _ _ _) _ _
  · simp only [dif_neg hp]
    exact PLx.const 0

lemma plx_go1 (p'' : ℕ) : ∀ (p' : Fin S) (c : Fin dh),
    PLx (fun v : Fin (k + k * dh) → ℝ => if (p' : ℕ) = p'' then au S dh (viewB v) c else 0) := by
  intro p' c
  by_cases h : (p' : ℕ) = p''
  · simp only [if_pos h]
    exact plx_rdc _ _ _ _
  · simp only [if_neg h]
    exact PLx.const 0

lemma plx_aHk (p'' p : ℕ) (b : Fin dh) : PLx (fun v : Fin (k + k * dh) → ℝ => aHk S dh τ (viewB v) p'' p b) := by
  unfold aHk
  by_cases hp : p < S
  · simp only [dif_pos hp]
    exact plx_headDK (fun v => aq S dh (viewB v)) (fun v => ak S dh (viewB v)) (fun v => av S dh (viewB v))
      (fun v p' c => if (p' : ℕ) = p'' then au S dh (viewB v) c else 0) (fun _ _ => plx_rdc _ _ _ _)
      (fun _ _ => plx_rdc _ _ _ _) (fun _ _ => plx_rdc _ _ _ _)
      (plx_go1 S dh p'') _ _
  · simp only [dif_neg hp]
    exact PLx.const 0

lemma plx_aHv (p'' p : ℕ) (b : Fin dh) : PLx (fun v : Fin (k + k * dh) → ℝ => aHv S dh τ (viewB v) p'' p b) := by
  unfold aHv
  by_cases hp : p < S
  · simp only [dif_pos hp]
    exact plx_headDV (fun v => aq S dh (viewB v)) (fun v => ak S dh (viewB v)) (fun v => av S dh (viewB v))
      (fun v p' c => if (p' : ℕ) = p'' then au S dh (viewB v) c else 0) (fun _ _ => plx_rdc _ _ _ _)
      (fun _ _ => plx_rdc _ _ _ _) (plx_go1 S dh p'') _ _
  · simp only [dif_neg hp]
    exact PLx.const 0

lemma allSpec_blockPL (hdh : 0 < dh) : BlockPL (allSpec S dh τ hdh) := by
  intro k
  refine ⟨fun b => ?_, ⟨0, 0, pl_const 0⟩⟩
  show PLx (fun v : Fin (k + k * dh) → ℝ => aPhi S dh τ (viewB v) b)
  unfold aPhi
  by_cases h1 : k ≤ S
  · simp only [if_pos h1]
    exact PLx.const _
  simp only [if_neg h1]
  by_cases h2 : k < 4 * S + 1
  · simp only [if_pos h2]
    exact plx_rdc _ _ _ _
  simp only [if_neg h2]
  by_cases h3 : k = 4 * S + 1
  · simp only [if_pos h3]
    exact plx_rdc _ _ _ _
  simp only [if_neg h3]
  by_cases h4 : k < 5 * S + 2
  · simp only [if_pos h4]
    exact plx_aOutIn S dh τ _ _
  simp only [if_neg h4]
  by_cases h5 : k < 6 * S + 2
  · simp only [if_pos h5]
    exact plx_rdc _ _ _ _
  simp only [if_neg h5]
  by_cases h6 : k < 7 * S + 2
  · simp only [if_pos h6]
    exact plx_aHq S dh τ _ _
  simp only [if_neg h6]
  by_cases h7 : k < 7 * S + 2 + S * S
  · simp only [if_pos h7]
    exact plx_aHk S dh τ _ _ _
  simp only [if_neg h7]
  by_cases h8 : k < 6 * S + 2 + aNZ S
  · simp only [if_pos h8]
    exact plx_aHv S dh τ _ _ _
  simp only [if_neg h8]
  by_cases h9 : k < aK S
  · simp only [if_pos h9]
    exact plx_rdc _ _ _ _
  simp only [if_neg h9]
  exact PLx.const 0

lemma allSpec_momentFree (hdh : 0 < dh) : BlockMomentFree (allSpec S dh τ hdh) := by
  intro k m m' u b
  rfl

end PL

/-! ### Moments, the state after the step, and its regularity -/

/-- Moments: f⁰_p (S), the stream Gram G⁰⁰ (S²), <r, r>_n (1), the cross Gram G⁰¹_p'p = <x_p', x¹_p>_n (S²). -/
abbrev aN (S : ℕ) : ℕ := S + S * S + 1 + S * S

/-- The joint vector: moments and the aK S block rows of dh channels. -/
abbrev JA (S dh : ℕ) : Type := Fin (aN S + aK S * dh) → ℝ

section State

variable {S dh : ℕ}

/-- Row t, channel c of the joint vector (0 outside). -/
def ra (v : JA S dh) (t c : ℕ) : ℝ :=
  if h : t < aK S ∧ c < dh then v (Fin.natAdd (aN S) (finProdFinEquiv ((⟨t, h.1⟩ : Fin (aK S)), (⟨c, h.2⟩ : Fin dh))))
  else 0

/-- Moment i of the joint vector (0 outside). -/
def mr (v : JA S dh) (i : ℕ) : ℝ := if h : i < aN S then v (Fin.castAdd _ ⟨i, h⟩) else 0

lemma plx_ra (t c : ℕ) : PLx (fun v : JA S dh => ra v t c) := by
  unfold ra
  split_ifs
  · exact PLx.coord _
  · exact PLx.const 0

lemma plx_mr (i : ℕ) : PLx (fun v : JA S dh => mr v i) := by
  unfold mr
  split_ifs
  · exact PLx.coord _
  · exact PLx.const 0

/-- Moment indices. -/
abbrev iG (S : ℕ) (p p' : ℕ) : ℕ := S + S * p + p'
abbrev iR (S : ℕ) : ℕ := S + S * S
abbrev iG1 (S : ℕ) (p' p : ℕ) : ℕ := S + S * S + 1 + S * p' + p

/-- Stream-step source indices z: query pieces p, key pieces S + S p'' + p, value pieces S + S² + S p'' + p. -/
abbrev zB (S : ℕ) (p'' p : ℕ) : ℕ := S + S * p'' + p
abbrev zC (S : ℕ) (p'' p : ℕ) : ℕ := S + S * S + S * p'' + p

/-- The per-head state: stream, queries, keys, values at the stream, and u = W_Oᵀ r/√n. -/
structure AState (S dh : ℕ) where
  x : Fin S → Fin dh → ℝ
  q : Fin S → Fin dh → ℝ
  k : Fin S → Fin dh → ℝ
  vv : Fin S → Fin dh → ℝ
  u : Fin dh → ℝ

variable (S dh) (τ η : ℝ) (ys : Fin S → ℝ)

/-- The initial state (block rows). -/
def a0 (v : JA S dh) : AState S dh :=
  ⟨fun p c => ra v p c, fun p c => ra v (S + 1 + p) c, fun p c => ra v (2 * S + 1 + p) c,
   fun p c => ra v (3 * S + 1 + p) c, fun c => ra v (4 * S + 1) c⟩

/-- The loss derivative λ_p = f⁰_p − y*_p. -/
def aLam (v : JA S dh) (p : Fin S) : ℝ := mr v p - ys p

/-- The stream-step combination of the rows starting at offset o (the sources at o = 6 S + 2, their images under W_Q,
    W_K, W_V at aZB, aZB + aNZ, aZB + 2 aNZ): λ_p row(o + p) + Σ_p'' λ_p'' (row(o + zB p'' p) + row(o + zC p'' p)). -/
def aComb (v : JA S dh) (o : ℕ) (p : Fin S) (c : Fin dh) : ℝ :=
  aLam S dh ys v p * ra v (o + p) c
    + ∑ p'' : Fin S, aLam S dh ys v p'' * (ra v (o + zB S p'' p) c + ra v (o + zC S p'' p) c)

/-- The attention output at step 0. -/
def aO0 (v : JA S dh) : Fin S → Fin dh → ℝ := headOut S dh τ (a0 S dh v).q (a0 S dh v).k (a0 S dh v).vv

/-- The gradients (times n) at the queries, keys, values at step 0: λ_p hq_p, Σ_p'' λ_p'' hk^(p''), Σ_p'' λ_p'' hv^(p''). -/
def aGq (v : JA S dh) (p : Fin S) (c : Fin dh) : ℝ :=
  aLam S dh ys v p * headDQ S dh τ (a0 S dh v).q (a0 S dh v).k (a0 S dh v).vv (fun _ c => (a0 S dh v).u c) p c

def aGk (v : JA S dh) (p : Fin S) (c : Fin dh) : ℝ :=
  ∑ p'' : Fin S, aLam S dh ys v p'' * headDK S dh τ (a0 S dh v).q (a0 S dh v).k (a0 S dh v).vv
    (fun p' c => if p' = p'' then (a0 S dh v).u c else 0) p c

def aGv (v : JA S dh) (p : Fin S) (c : Fin dh) : ℝ :=
  ∑ p'' : Fin S, aLam S dh ys v p'' * headDV S dh τ (a0 S dh v).q (a0 S dh v).k (a0 S dh v).vv
    (fun p' c => if p' = p'' then (a0 S dh v).u c else 0) p c

/-- <r, r¹>_n = <r, r>_n − η Σ_p λ_p f⁰_p. -/
def aRR1 (v : JA S dh) : ℝ := mr v (iR S) - η * ∑ p : Fin S, aLam S dh ys v p * mr v p

/-- **The state after one SGD step with every parameter trained.** -/
def aSt1 (v : JA S dh) : AState S dh :=
  ⟨fun p c => (a0 S dh v).x p c - η * aComb S dh ys v (6 * S + 2) p c,
   fun p c => (a0 S dh v).q p c - η * aComb S dh ys v (aZB S) p c
     - η * ∑ p' : Fin S, aGq S dh τ ys v p' c * mr v (iG1 S p' p),
   fun p c => (a0 S dh v).k p c - η * aComb S dh ys v (aZB S + aNZ S) p c
     - η * ∑ p' : Fin S, aGk S dh τ ys v p' c * mr v (iG1 S p' p),
   fun p c => (a0 S dh v).vv p c - η * aComb S dh ys v (aZB S + 2 * aNZ S) p c
     - η * ∑ p' : Fin S, aGv S dh τ ys v p' c * mr v (iG1 S p' p),
   fun c => (a0 S dh v).u c - η * ∑ p' : Fin S, aLam S dh ys v p' * ra v (5 * S + 2 + p') c
     - η * aRR1 S dh η ys v * ∑ p : Fin S, aLam S dh ys v p * aO0 S dh τ v p c⟩

/-- The state as one flat vector. -/
def aVec (st : AState S dh) : Fin (S * dh + S * dh + S * dh + S * dh + dh) → ℝ :=
  Fin.append (Fin.append (Fin.append (Fin.append (rowsFlat st.x) (rowsFlat st.q)) (rowsFlat st.k)) (rowsFlat st.vv)) st.u

/-! Regularity -/

lemma plx_a0 : (∀ p c, PLx (fun v : JA S dh => (a0 S dh v).x p c)) ∧ (∀ p c, PLx (fun v : JA S dh => (a0 S dh v).q p c))
    ∧ (∀ p c, PLx (fun v : JA S dh => (a0 S dh v).k p c)) ∧ (∀ p c, PLx (fun v : JA S dh => (a0 S dh v).vv p c))
    ∧ (∀ c, PLx (fun v : JA S dh => (a0 S dh v).u c)) :=
  ⟨fun _ _ => plx_ra _ _, fun _ _ => plx_ra _ _, fun _ _ => plx_ra _ _, fun _ _ => plx_ra _ _, fun _ => plx_ra _ _⟩

lemma plx_aLam (p : Fin S) : PLx (fun v : JA S dh => aLam S dh ys v p) := by
  have := (plx_mr (S := S) (dh := dh) p).add (PLx.const (-ys p))
  convert this using 2
  simp only [aLam]
  ring

lemma plx_aComb (o : ℕ) (p : Fin S) (c : Fin dh) : PLx (fun v : JA S dh => aComb S dh ys v o p c) :=
  ((plx_aLam S dh ys p).mul (plx_ra _ _)).add
    (PLx.sum _ fun p'' _ => (plx_aLam S dh ys p'').mul ((plx_ra _ _).add (plx_ra _ _)))

lemma plx_aO0 (p : Fin S) (c : Fin dh) : PLx (fun v : JA S dh => aO0 S dh τ v p c) := by
  obtain ⟨_, hq, hk, hv, _⟩ := plx_a0 S dh
  exact plx_headOut τ (fun v => (a0 S dh v).q) (fun v => (a0 S dh v).k) (fun v => (a0 S dh v).vv) hq hk hv p c

lemma plx_go_sel (p'' : Fin S) : ∀ (p' : Fin S) (c : Fin dh),
    PLx (fun v : JA S dh => if p' = p'' then (a0 S dh v).u c else 0) := by
  intro p' c
  by_cases h : p' = p''
  · simp only [if_pos h]
    exact plx_ra _ _
  · simp only [if_neg h]
    exact PLx.const 0

lemma plx_aGq (p : Fin S) (c : Fin dh) : PLx (fun v : JA S dh => aGq S dh τ ys v p c) := by
  obtain ⟨_, hq, hk, hv, hu⟩ := plx_a0 S dh
  exact (plx_aLam S dh ys p).mul (plx_headDQ (fun v => (a0 S dh v).q) (fun v => (a0 S dh v).k)
    (fun v => (a0 S dh v).vv) (fun v _ c => (a0 S dh v).u c) hq hk hv (fun _ c => hu c) p c)

lemma plx_aGk (p : Fin S) (c : Fin dh) : PLx (fun v : JA S dh => aGk S dh τ ys v p c) := by
  obtain ⟨_, hq, hk, hv, _⟩ := plx_a0 S dh
  exact PLx.sum _ fun p'' _ => (plx_aLam S dh ys p'').mul (plx_headDK (fun v => (a0 S dh v).q)
    (fun v => (a0 S dh v).k) (fun v => (a0 S dh v).vv) (fun v p' c => if p' = p'' then (a0 S dh v).u c else 0)
    hq hk hv (plx_go_sel S dh p'') p c)

lemma plx_aGv (p : Fin S) (c : Fin dh) : PLx (fun v : JA S dh => aGv S dh τ ys v p c) := by
  obtain ⟨_, hq, hk, _, _⟩ := plx_a0 S dh
  exact PLx.sum _ fun p'' _ => (plx_aLam S dh ys p'').mul (plx_headDV (fun v => (a0 S dh v).q)
    (fun v => (a0 S dh v).k) (fun v => (a0 S dh v).vv) (fun v p' c => if p' = p'' then (a0 S dh v).u c else 0)
    hq hk (plx_go_sel S dh p'') p c)

lemma plx_aSt1 : (∀ p c, PLx (fun v : JA S dh => (aSt1 S dh τ η ys v).x p c))
    ∧ (∀ p c, PLx (fun v : JA S dh => (aSt1 S dh τ η ys v).q p c))
    ∧ (∀ p c, PLx (fun v : JA S dh => (aSt1 S dh τ η ys v).k p c))
    ∧ (∀ p c, PLx (fun v : JA S dh => (aSt1 S dh τ η ys v).vv p c))
    ∧ (∀ c, PLx (fun v : JA S dh => (aSt1 S dh τ η ys v).u c)) := by
  have hrr : PLx (fun v : JA S dh => aRR1 S dh η ys v) :=
    plx_sub_mul (plx_mr _) (PLx.sum _ fun p _ => (plx_aLam S dh ys p).mul (plx_mr _)) η
  refine ⟨fun p c => ?_, fun p c => ?_, fun p c => ?_, fun p c => ?_, fun c => ?_⟩
  · exact plx_sub_mul (plx_ra _ _) (plx_aComb S dh ys _ p c) η
  · exact plx_sub_mul (plx_sub_mul (plx_ra _ _) (plx_aComb S dh ys _ p c) η)
      (PLx.sum _ fun p' _ => (plx_aGq S dh τ ys p' c).mul (plx_mr _)) η
  · exact plx_sub_mul (plx_sub_mul (plx_ra _ _) (plx_aComb S dh ys _ p c) η)
      (PLx.sum _ fun p' _ => (plx_aGk S dh τ ys p' c).mul (plx_mr _)) η
  · exact plx_sub_mul (plx_sub_mul (plx_ra _ _) (plx_aComb S dh ys _ p c) η)
      (PLx.sum _ fun p' _ => (plx_aGv S dh τ ys p' c).mul (plx_mr _)) η
  · have h1 := plx_sub_mul (plx_ra (S := S) (dh := dh) (4 * S + 1) c)
      (PLx.sum (Finset.univ : Finset (Fin S)) fun p' _ => (plx_aLam S dh ys p').mul (plx_ra (5 * S + 2 + p') c)) η
    have h2 := (hrr.mul (PLx.sum (Finset.univ : Finset (Fin S)) fun p _ =>
      (plx_aLam S dh ys p).mul (plx_aO0 S dh τ p c))).const_mul (-η)
    have := h1.add h2
    convert this using 2
    simp only [aSt1, a0]
    ring

lemma plx_aVec (i : Fin (S * dh + S * dh + S * dh + S * dh + dh)) :
    PLx (fun v : JA S dh => aVec S dh (aSt1 S dh τ η ys v) i) := by
  obtain ⟨hx, hq, hk, hv, hu⟩ := plx_aSt1 S dh τ η ys
  refine Fin.addCases (fun i1 => ?_) (fun iu => ?_) i
  · refine Fin.addCases (fun i2 => ?_) (fun iv => ?_) i1
    · refine Fin.addCases (fun i3 => ?_) (fun ik => ?_) i2
      · refine Fin.addCases (fun ix => ?_) (fun iq => ?_) i3
        · simp only [aVec, Fin.append_left, rowsFlat]
          exact hx _ _
        · simp only [aVec, Fin.append_left, Fin.append_right, rowsFlat]
          exact hq _ _
      · simp only [aVec, Fin.append_left, Fin.append_right, rowsFlat]
        exact hk _ _
    · simp only [aVec, Fin.append_left, Fin.append_right, rowsFlat]
      exact hv _ _
  · simp only [aVec, Fin.append_right]
    exact hu _

end State

/-! ### The moment statistics and the program-level limit -/

section Mom

variable (S dh : ℕ) (τ η : ℝ) (ys : Fin S → ℝ)

lemma aG_lt {S i : ℕ} (h1 : ¬ i < S) (h2 : i < S + S * S) : (i - S) / S < S ∧ (i - S) % S < S := by
  have hS : 0 < S := Nat.pos_of_ne_zero fun h => by subst h; simp at h2
  exact ⟨Nat.div_lt_of_lt_mul (by omega), Nat.mod_lt _ hS⟩

lemma aG1_lt {S i : ℕ} (h1 : S + S * S + 1 ≤ i) (h2 : i < aN S) :
    (i - (S + S * S + 1)) / S < S ∧ (i - (S + S * S + 1)) % S < S := by
  have hS : 0 < S := Nat.pos_of_ne_zero fun h => by subst h; simp [aN] at h2; omega
  exact ⟨Nat.div_lt_of_lt_mul (by simp only [aN] at h2; omega), Nat.mod_lt _ hS⟩

/-- The moment statistics: level 0 computes f⁰, G⁰⁰, <r, r>_n (moment free), level 1 the cross Gram G⁰¹ (reads f⁰
    through λ), all other entries are kept. -/
def aPsi (t : ℕ) (i : Fin (aN S)) (v : JA S dh) : ℝ :=
  if t = 0 then
    (if h : (i : ℕ) < S then (1 / (dh : ℝ)) * ∑ c : Fin dh, (a0 S dh v).u c * aO0 S dh τ v ⟨i, h⟩ c
     else if h2 : (i : ℕ) < S + S * S then (1 / (dh : ℝ)) * ∑ c : Fin dh,
        (a0 S dh v).x ⟨((i : ℕ) - S) / S, (aG_lt h h2).1⟩ c * (a0 S dh v).x ⟨((i : ℕ) - S) % S, (aG_lt h h2).2⟩ c
     else if (i : ℕ) = S + S * S then (1 / (dh : ℝ)) * ∑ c : Fin dh, ra v S c * ra v S c
     else mr v i)
  else if t = 1 then
    (if h : S + S * S + 1 ≤ (i : ℕ) then (1 / (dh : ℝ)) * ∑ c : Fin dh,
        (a0 S dh v).x ⟨((i : ℕ) - (S + S * S + 1)) / S, (aG1_lt h i.isLt).1⟩ c
          * (aSt1 S dh τ η ys v).x ⟨((i : ℕ) - (S + S * S + 1)) % S, (aG1_lt h i.isLt).2⟩ c
     else mr v i)
  else mr v i

lemma plx_aPsi (t : ℕ) (i : Fin (aN S)) : PLx (aPsi S dh τ η ys t i) := by
  obtain ⟨hx, _, _, _, hu⟩ := plx_a0 S dh
  obtain ⟨hx1, _, _, _, _⟩ := plx_aSt1 S dh τ η ys
  unfold aPsi
  by_cases ht0 : t = 0
  · simp only [if_pos ht0]
    by_cases h1 : (i : ℕ) < S
    · simp only [dif_pos h1]
      exact PLx.const_mul _ (PLx.sum _ fun c _ => (hu c).mul (plx_aO0 S dh τ _ c))
    simp only [dif_neg h1]
    by_cases h2 : (i : ℕ) < S + S * S
    · simp only [dif_pos h2]
      exact PLx.const_mul _ (PLx.sum _ fun c _ => (hx _ c).mul (hx _ c))
    simp only [dif_neg h2]
    by_cases h3 : (i : ℕ) = S + S * S
    · simp only [if_pos h3]
      exact PLx.const_mul _ (PLx.sum _ fun c _ => (plx_ra _ _).mul (plx_ra _ _))
    simp only [if_neg h3]
    exact plx_mr _
  simp only [if_neg ht0]
  by_cases ht1 : t = 1
  · simp only [if_pos ht1]
    by_cases h1 : S + S * S + 1 ≤ (i : ℕ)
    · simp only [dif_pos h1]
      exact PLx.const_mul _ (PLx.sum _ fun c _ => (hx _ c).mul (hx1 _ c))
    simp only [dif_neg h1]
    exact plx_mr _
  simp only [if_neg ht1]
  exact plx_mr _

variable (hdh : 0 < dh)

/-- The executed moments of the program (`momSeq`, from the zero vector). -/
abbrev aMomSeq (t : ℕ) : ∀ m, (DIdx (allSpec S dh τ hdh) m → ℝ) → Fin (aN S) → ℝ :=
  momSeq (allSpec S dh τ hdh) (aK S) (aN S) (aPsi S dh τ η ys) (fun _ _ => 0) t

/-- The limit moments. -/
abbrev aMomLim (t : ℕ) : Fin (aN S) → ℝ :=
  momLim (allSpec S dh τ hdh) (aK S) (aN S) (aPsi S dh τ η ys) 0 t

/-- **Program-level limit of one SGD step with every parameter trained.** Every moment converges in probability, and
    the head average of every pseudo-Lipschitz statistic of the state after the step converges to the master
    theorem's expectation at the limit moments. No rank, pivot or nondegeneracy hypothesis (the program is moment
    free). -/
theorem train_all_program_limit :
    (∀ t i, BCvP (allSpec S dh τ hdh) (fun m W => aMomSeq S dh τ η ys hdh t m W i) (aMomLim S dh τ η ys hdh t i)) ∧
    ∀ (g : (Fin (S * dh + S * dh + S * dh + S * dh + dh) → ℝ) → ℝ), PLx g →
      BCvP (allSpec S dh τ hdh)
        (fun m W => (∑ j, g (aVec S dh (aSt1 S dh τ η ys
          (joint (aMomSeq S dh τ η ys hdh 2 m W) (bvars (allSpec S dh τ hdh) m W (aK S) j))))) / m)
        (blockLimit (allSpec S dh τ hdh) (aK S)
          (fun r => g (aVec S dh (aSt1 S dh τ η ys (joint (aMomLim S dh τ η ys hdh 2) r))))) := by
  have hPL := allSpec_blockPL S dh τ hdh
  have hMF := allSpec_momentFree S dh τ hdh
  have hmom : ∀ t i, BCvP (allSpec S dh τ hdh) (fun m W => aMomSeq S dh τ η ys hdh t m W i)
      (aMomLim S dh τ η ys hdh t i) :=
    momSeq_bcvp hPL hMF (plx_aPsi S dh τ η ys) _ _ (fun i => bcvp_const 0)
  refine ⟨hmom, fun g hg => ?_⟩
  have hH : PLx (fun v : JA S dh => g (aVec S dh (aSt1 S dh τ η ys v))) :=
    PLx.comp_pl hg (fun i => plx_aVec S dh τ η ys i)
  exact block_master_stat hPL hMF (aK S) (aN S) hH _ _ (hmom 2)

end Mom

end TensorEngine.Blocks
