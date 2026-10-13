/- Training of one attention layer at FIXED head_dim, H = m heads: T SGD steps with learning rate eta n on W_Q, W_K, W_V,
   W_O (stream x_p and readout r frozen), as a block program plus statistics that read moments.

   The network: stream x_p (S positions, block vectors, iid N(0, 1)), per-head q_p = Q x_p, k_p = K x_p, v_p = V x_p, per-head
   causal softmax attention o_p (the executed `headOut`), y_p = W_O o_p, readout f_p = <r, y_p>_n with the frozen
   deterministic readout r = (1, ..., 1), loss sum_p (f_p - ystar_p)^2 / 2, SGD with learning rate eta n (muP).
   By the adjoint identity f_p = <u, o_p>_n with u = W_O^T r, and every update of Q, K, V is a rank-S outer product of
   the executed per-head backward vectors with the stream, W_O's update acts on u through o: so the whole dynamics is
   expressed with ONE matrix use per weight at initialisation (x_p, Q x_p, K x_p, V x_p, W_O^T r), all of whose inputs
   are moment free, and recursions in the block arrays whose coefficients are the moments (the stream Gram G and the
   outputs f_t). `block_master_stat` then gives the limit of every step with no rank or pivot hypothesis. -/
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Blocks.Stat
import TensorEngine.Proofs.Blocks.Backward

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Blocks

open Programs
open Limits (PseudoLipschitz)

/-- Input block sizes of the matrices: the S embeddings (input = the constant 1) and Q, K, V, W_O (dh x dh). -/
def trDI (S dh : ℕ) (w : Fin (S + 4)) : ℕ := if w.val < S then 1 else dh

/-- The base program: instructions 0..S-1 the stream x_p (matrix p applied to the constant 1), S..2S-1 q_p, 2S..3S-1 k_p,
    3S..4S-1 v_p (matrices Q, K, V on x_p), 4S the vector W_O^T r (W_O TRANSPOSED on the constant readout r = 1).
    No moments in the inputs. -/
def trainSpec (S dh : ℕ) (hdh : 0 < dh) : Spec dh :=
  Spec.mk' (S + 4) (fun _ => dh) (trDI S dh) (hMat S) (fun k => decide (k = 4 * S)) (fun _ => 1)
    (fun k _ u b => if k < S then 1 else if k < 4 * S then rdc u (k % S) b else if k = 4 * S then 1 else 0)
    (fun _ _ _ => 0) hdh (fun _ => le_rfl)
    (fun w => by
      unfold trDI
      split_ifs
      · exact hdh
      · exact le_rfl)

lemma trainSpec_blockPL (S dh : ℕ) (hdh : 0 < dh) : BlockPL (trainSpec S dh hdh) := by
  intro k
  refine ⟨fun b => ?_, ⟨0, 0, pl_const 0⟩⟩
  show PLx (fun v : Fin (k + k * dh) → ℝ =>
    if k < S then (1 : ℝ) else if k < 4 * S then rdc (viewB v) (k % S) b else if k = 4 * S then 1 else 0)
  by_cases h1 : k < S
  · simp only [if_pos h1]
    exact PLx.const 1
  simp only [if_neg h1]
  by_cases h2 : k < 4 * S
  · simp only [if_pos h2]
    exact plx_rdc _ _ _ _
  simp only [if_neg h2]
  by_cases h3 : k = 4 * S
  · simp only [if_pos h3]
    exact PLx.const 1
  · simp only [if_neg h3]
    exact PLx.const 0

lemma trainSpec_momentFree (S dh : ℕ) (hdh : 0 < dh) : BlockMomentFree (trainSpec S dh hdh) := by
  intro k m m' u b
  rfl

/-! ### Moments and the joint vector -/

/-- Number of moments: the stream Gram G (S x S) and the outputs f_t (t = 0..T, S positions). -/
abbrev momN (S T : ℕ) : ℕ := S * S + (T + 1) * S

/-- The joint vector of the moments and the 4 S + 1 block rows of dh channels. -/
abbrev JV (S dh T : ℕ) : Type := Fin (momN S T + (4 * S + 1) * dh) → ℝ

def idxG {S T : ℕ} (p p' : Fin S) : Fin (momN S T) := Fin.castAdd _ (finProdFinEquiv (p, p'))

def idxF {S T : ℕ} (t : Fin (T + 1)) (p : Fin S) : Fin (momN S T) := Fin.natAdd (S * S) (finProdFinEquiv (t, p))

/-- Entry (t, c) of the block rows (0 outside). -/
def rv {S dh T : ℕ} (v : JV S dh T) (t c : ℕ) : ℝ :=
  if h : t < 4 * S + 1 ∧ c < dh then
    v (Fin.natAdd (momN S T) (finProdFinEquiv ((⟨t, h.1⟩ : Fin (4 * S + 1)), (⟨c, h.2⟩ : Fin dh)))) else 0

lemma plx_rv (S dh T t c : ℕ) : PLx (fun v : JV S dh T => rv v t c) := by
  unfold rv
  by_cases h : t < 4 * S + 1 ∧ c < dh
  · simp only [dif_pos h]
    exact PLx.coord _
  · simp only [dif_neg h]
    exact PLx.const 0

/-- The stream Gram moment G_pp'. -/
def gm {S dh T : ℕ} (v : JV S dh T) (p p' : Fin S) : ℝ := v (Fin.castAdd _ (idxG p p'))

/-- The output moment f_(t, p) (0 for t > T). -/
def fm {S dh T : ℕ} (v : JV S dh T) (t : ℕ) (p : Fin S) : ℝ :=
  if h : t < T + 1 then v (Fin.castAdd _ (idxF ⟨t, h⟩ p)) else 0

lemma plx_gm (S dh T : ℕ) (p p' : Fin S) : PLx (fun v : JV S dh T => gm v p p') := PLx.coord _

lemma plx_fm (S dh T t : ℕ) (p : Fin S) : PLx (fun v : JV S dh T => fm v t p) := by
  unfold fm
  by_cases h : t < T + 1
  · simp only [dif_pos h]
    exact PLx.coord _
  · simp only [dif_neg h]
    exact PLx.const 0

lemma plx_sub_mul {n : ℕ} {A B : (Fin n → ℝ) → ℝ} (hA : PLx A) (hB : PLx B) (η : ℝ) :
    PLx (fun v => A v - η * B v) := by
  have := hA.add (hB.const_mul (-η))
  convert this using 2
  ring

/-! ### The training state -/

/-- The state at one block: the queries, keys, values of every position (dh channels) and u = W_O^T r. -/
structure TState (S dh : ℕ) where
  q : Fin S → Fin dh → ℝ
  k : Fin S → Fin dh → ℝ
  vv : Fin S → Fin dh → ℝ
  u : Fin dh → ℝ

variable (S dh T : ℕ) (τ η : ℝ) (ys : Fin S → ℝ)

/-- The state after t SGD steps, as a function of the joint vector of the moments and the block rows. -/
def stateAt (v : JV S dh T) : ℕ → TState S dh
  | 0 => ⟨fun p c => rv v (S + p) c, fun p c => rv v (2 * S + p) c, fun p c => rv v (3 * S + p) c,
      fun c => rv v (4 * S) c⟩
  | t + 1 =>
    let st := stateAt v t
    let o := headOut S dh τ st.q st.k st.vv
    let ℓ : Fin S → ℝ := fun p => fm v t p - ys p
    let go : Fin S → Fin dh → ℝ := fun p c => ℓ p * st.u c
    let gq := headDQ S dh τ st.q st.k st.vv go
    let gk := headDK S dh τ st.q st.k st.vv go
    let gv := headDV S dh τ st.q st.k st.vv go
    ⟨fun p' c => st.q p' c - η * ∑ p, gq p c * gm v p p',
     fun p' c => st.k p' c - η * ∑ p, gk p c * gm v p p',
     fun p' c => st.vv p' c - η * ∑ p, gv p c * gm v p p',
     fun c => st.u c - η * ∑ p, ℓ p * o p c⟩

/-- The head output at step t. -/
def outAt (v : JV S dh T) (t : ℕ) : Fin S → Fin dh → ℝ :=
  headOut S dh τ (stateAt S dh T τ η ys v t).q (stateAt S dh T τ η ys v t).k (stateAt S dh T τ η ys v t).vv

/-- Pseudo-Lipschitz coordinates of the state at every step. -/
lemma plx_state (t : ℕ) :
    (∀ p c, PLx (fun v : JV S dh T => (stateAt S dh T τ η ys v t).q p c)) ∧
    (∀ p c, PLx (fun v : JV S dh T => (stateAt S dh T τ η ys v t).k p c)) ∧
    (∀ p c, PLx (fun v : JV S dh T => (stateAt S dh T τ η ys v t).vv p c)) ∧
    (∀ c, PLx (fun v : JV S dh T => (stateAt S dh T τ η ys v t).u c)) := by
  induction t with
  | zero =>
      refine ⟨fun p c => ?_, fun p c => ?_, fun p c => ?_, fun c => ?_⟩ <;> exact plx_rv _ _ _ _ _
  | succ t ih =>
      obtain ⟨hq, hk, hv, hu⟩ := ih
      have hℓ : ∀ p, PLx (fun v : JV S dh T => fm v t p - ys p) := fun p => by
        have := (plx_fm S dh T t p).add (PLx.const (-ys p))
        convert this using 2
      have hG : ∀ p c, PLx (fun v : JV S dh T => (fm v t p - ys p) * (stateAt S dh T τ η ys v t).u c) :=
        fun p c => (hℓ p).mul (hu c)
      have hdq := fun p c => plx_headDQ (τ := τ) (fun v : JV S dh T => (stateAt S dh T τ η ys v t).q)
        (fun v => (stateAt S dh T τ η ys v t).k) (fun v => (stateAt S dh T τ η ys v t).vv)
        (fun v p c => (fm v t p - ys p) * (stateAt S dh T τ η ys v t).u c) hq hk hv hG p c
      have hdk := fun p c => plx_headDK (τ := τ) (fun v : JV S dh T => (stateAt S dh T τ η ys v t).q)
        (fun v => (stateAt S dh T τ η ys v t).k) (fun v => (stateAt S dh T τ η ys v t).vv)
        (fun v p c => (fm v t p - ys p) * (stateAt S dh T τ η ys v t).u c) hq hk hv hG p c
      have hdv := fun p c => plx_headDV (τ := τ) (fun v : JV S dh T => (stateAt S dh T τ η ys v t).q)
        (fun v => (stateAt S dh T τ η ys v t).k) (fun v => (stateAt S dh T τ η ys v t).vv)
        (fun v p c => (fm v t p - ys p) * (stateAt S dh T τ η ys v t).u c) hq hk hG p c
      have hout := fun p c => plx_headOut (τ := τ) (fun v : JV S dh T => (stateAt S dh T τ η ys v t).q)
        (fun v => (stateAt S dh T τ η ys v t).k) (fun v => (stateAt S dh T τ η ys v t).vv) hq hk hv p c
      refine ⟨fun p' c => ?_, fun p' c => ?_, fun p' c => ?_, fun c => ?_⟩
      · exact plx_sub_mul (hq p' c) (PLx.sum _ fun p _ => (hdq p c).mul (plx_gm S dh T p p')) η
      · exact plx_sub_mul (hk p' c) (PLx.sum _ fun p _ => (hdk p c).mul (plx_gm S dh T p p')) η
      · exact plx_sub_mul (hv p' c) (PLx.sum _ fun p _ => (hdv p c).mul (plx_gm S dh T p p')) η
      · exact plx_sub_mul (hu c) (PLx.sum _ fun p _ => (hℓ p).mul (hout p c)) η

/-! ### The moment recursion of training -/

/-- The initial moments: the stream Gram `G` and zero outputs. -/
def trMom0 (G : Fin S → Fin S → ℝ) : Fin (momN S T) → ℝ :=
  Fin.addCases (motive := fun _ => ℝ) (fun j => G (finProdFinEquiv.symm j).1 (finProdFinEquiv.symm j).2)
    (fun _ => 0)

lemma trMom0_G (G : Fin S → Fin S → ℝ) (p p' : Fin S) : trMom0 S T G (idxG p p') = G p p' := by
  simp only [trMom0, idxG, Fin.addCases_left, Equiv.symm_apply_apply]

/-- The statistic updating the moment i at step t: the output f_(t, p) = <u_t, o_t,p>_n (all other moments are kept). -/
def trPsi (t : ℕ) (i : Fin (momN S T)) (v : JV S dh T) : ℝ :=
  Fin.addCases (motive := fun _ => ℝ) (fun _ => v (Fin.castAdd _ i))
    (fun j => if (finProdFinEquiv.symm j).1.val = t then
        (1 / (dh : ℝ)) * ∑ c : Fin dh, (stateAt S dh T τ η ys v t).u c
          * outAt S dh T τ η ys v t (finProdFinEquiv.symm j).2 c
      else v (Fin.castAdd _ i)) i

lemma plx_trPsi (t : ℕ) (i : Fin (momN S T)) : PLx (trPsi S dh T τ η ys t i) := by
  obtain ⟨hq, hk, hv, hu⟩ := plx_state S dh T τ η ys t
  refine Fin.addCases (fun j => ?_) (fun j => ?_) i
  · unfold trPsi
    simp only [Fin.addCases_left]
    exact PLx.coord _
  · unfold trPsi
    simp only [Fin.addCases_right]
    by_cases h : (finProdFinEquiv.symm j).1.val = t
    · simp only [if_pos h]
      refine PLx.const_mul _ (PLx.sum _ fun c _ => (hu c).mul ?_)
      exact plx_headOut (τ := τ) (fun v : JV S dh T => (stateAt S dh T τ η ys v t).q)
        (fun v => (stateAt S dh T τ η ys v t).k) (fun v => (stateAt S dh T τ η ys v t).vv) hq hk hv _ c
    · simp only [if_neg h]
      exact PLx.coord _

variable {S dh T τ η ys}

/-- **The training moments converge.** The executed moments of the training dynamics (stream Gram `Gn`, outputs f_t:
    `momSeq` of the statistics `trPsi`) converge in probability, step by step, to the limit recursion `momLim`,
    for any moment-free block program `Sp` of dh-channel blocks (the base program `trainSpec`, or the witness) and any
    stream Gram that converges. No rank, pivot or nondegeneracy hypothesis. -/
theorem train_moments (Sp : Spec dh) (hPL : BlockPL Sp) (hMF : BlockMomentFree Sp)
    (Gn : ∀ m, (DIdx Sp m → ℝ) → Fin S → Fin S → ℝ)
    (Gs : Fin S → Fin S → ℝ) (hG : ∀ p p', BCvP Sp (fun m W => Gn m W p p') (Gs p p')) :
    ∀ t i, BCvP Sp
      (fun m W => momSeq Sp (4 * S + 1) (momN S T) (trPsi S dh T τ η ys)
        (fun m W => trMom0 S T (Gn m W)) t m W i)
      (momLim Sp (4 * S + 1) (momN S T) (trPsi S dh T τ η ys) (trMom0 S T Gs) t i) := by
  refine momSeq_bcvp hPL hMF (plx_trPsi S dh T τ η ys) _ _ ?_
  intro i
  refine Fin.addCases (fun j => ?_) (fun j => ?_) i
  · simp only [trMom0, Fin.addCases_left]
    exact hG _ _
  · simp only [trMom0, Fin.addCases_right]
    intro ε hε
    simpa [abs_zero, not_le.2 hε] using tendsto_const_nhds

/-- **Every statistic of the trained state converges**: the head average of any pseudo-Lipschitz statistic of the
    joint vector (moments at step t, block rows) tends to its master-theorem expectation at the limit moments. -/
theorem train_stat (Sp : Spec dh) (hPL : BlockPL Sp) (hMF : BlockMomentFree Sp)
    (Gn : ∀ m, (DIdx Sp m → ℝ) → Fin S → Fin S → ℝ)
    (Gs : Fin S → Fin S → ℝ) (hG : ∀ p p', BCvP Sp (fun m W => Gn m W p p') (Gs p p'))
    {Hh : JV S dh T → ℝ} (hH : PLx Hh) (t : ℕ) :
    BCvP Sp (fun m W => (∑ j, Hh (joint (momSeq Sp (4 * S + 1) (momN S T) (trPsi S dh T τ η ys)
        (fun m W => trMom0 S T (Gn m W)) t m W) (bvars Sp m W (4 * S + 1) j))) / m)
      (blockLimit Sp (4 * S + 1) (fun r => Hh (joint (momLim Sp (4 * S + 1) (momN S T) (trPsi S dh T τ η ys)
        (trMom0 S T Gs) t) r))) :=
  block_master_stat hPL hMF (4 * S + 1) (momN S T) hH _ _ (train_moments Sp hPL hMF Gn Gs hG t)

/-- The stream Gram moments do not move: after one update the limit moments still hold `Gs`. -/
lemma momLim_one_G (Sp : Spec dh) (Gs : Fin S → Fin S → ℝ) (p p' : Fin S) :
    momLim Sp (4 * S + 1) (momN S T) (trPsi S dh T τ η ys) (trMom0 S T Gs) 1 (idxG p p') = Gs p p' := by
  show blockLimit Sp (4 * S + 1) (fun r => trPsi S dh T τ η ys 0 (idxG p p') (joint (trMom0 S T Gs) r)) = _
  have : (fun r : Fin (4 * S + 1) → Fin dh → ℝ => trPsi S dh T τ η ys 0 (idxG p p') (joint (trMom0 S T Gs) r))
      = fun _ => Gs p p' := by
    funext r
    unfold trPsi idxG
    simp only [Fin.addCases_left, joint_castAdd, trMom0, Equiv.symm_apply_apply]
  rw [this, blockLimit_const]

/-! ### The real network: the stream Gram is the block average of the stream rows -/

/-- The stream Gram of block rows: G_pp' = (1/dh) sum_c x_p(c) x_p'(c) (a block moment of the stream vectors). -/
def trGram {S dh : ℕ} (hdh : 0 < dh) (r : Fin (4 * S + 1) → Fin dh → ℝ) (p p' : Fin S) : ℝ :=
  (1 / (dh : ℝ)) * ∑ c : Fin dh, r ⟨p, by omega⟩ c * r ⟨p', by omega⟩ c

lemma pl_trGram {S dh : ℕ} (hdh : 0 < dh) (p p' : Fin S) :
    ∃ (L : ℝ) (q : ℕ), PseudoLipschitz (blockFlat (trGram hdh (S := S) (dh := dh) · p p')) L q := by
  have : PLx (fun v : Fin ((4 * S + 1) * dh) → ℝ => (1 / (dh : ℝ)) * ∑ c : Fin dh,
      v (finProdFinEquiv (⟨p, by omega⟩, c)) * v (finProdFinEquiv (⟨p', by omega⟩, c))) :=
    PLx.const_mul _ (PLx.sum _ fun c _ => (PLx.coord _).mul (PLx.coord _))
  obtain ⟨L, q, h⟩ := this
  refine ⟨L, q, ?_⟩
  convert h using 1
  funext v
  simp [blockFlat, trGram]

/-- **Training limit of the real network** (random stream: the stream vectors are rows of the base program, the Gram
    moment is their block average): every moment of every step, and every pseudo-Lipschitz statistic of the trained
    state, converges in probability (the moments to the recursion `momLim` started at the limit stream Gram). -/
theorem train_limit (hdh : 0 < dh) :
    let Gs : Fin S → Fin S → ℝ := fun p p' => blockLimit (trainSpec S dh hdh) (4 * S + 1) (fun r => trGram hdh r p p')
    let Gn : ∀ m, (DIdx (trainSpec S dh hdh) m → ℝ) → Fin S → Fin S → ℝ :=
      fun m W p p' => (∑ j, trGram hdh (bvars (trainSpec S dh hdh) m W (4 * S + 1) j) p p') / m
    (∀ t i, BCvP (trainSpec S dh hdh)
      (fun m W => momSeq (trainSpec S dh hdh) (4 * S + 1) (momN S T) (trPsi S dh T τ η ys)
        (fun m W => trMom0 S T (Gn m W)) t m W i)
      (momLim (trainSpec S dh hdh) (4 * S + 1) (momN S T) (trPsi S dh T τ η ys) (trMom0 S T Gs) t i)) ∧
    ∀ (Hh : JV S dh T → ℝ), PLx Hh → ∀ t,
      BCvP (trainSpec S dh hdh) (fun m W => (∑ j, Hh (joint (momSeq (trainSpec S dh hdh) (4 * S + 1) (momN S T)
          (trPsi S dh T τ η ys) (fun m W => trMom0 S T (Gn m W)) t m W) (bvars (trainSpec S dh hdh) m W (4 * S + 1) j))) / m)
        (blockLimit (trainSpec S dh hdh) (4 * S + 1) (fun r => Hh (joint (momLim (trainSpec S dh hdh) (4 * S + 1) (momN S T)
          (trPsi S dh T τ η ys) (trMom0 S T Gs) t) r))) := by
  intro Gs Gn
  have hG : ∀ p p', BCvP (trainSpec S dh hdh) (fun m W => Gn m W p p') (Gs p p') := fun p p' ε hε =>
    block_master_free (trainSpec S dh hdh) (trainSpec_blockPL S dh hdh) (trainSpec_momentFree S dh hdh) (4 * S + 1)
      (fun r => trGram hdh r p p') (pl_trGram hdh p p') ε hε
  exact ⟨train_moments (trainSpec S dh hdh) (trainSpec_blockPL S dh hdh) (trainSpec_momentFree S dh hdh) Gn Gs hG,
    fun Hh hH t => train_stat (trainSpec S dh hdh) (trainSpec_blockPL S dh hdh) (trainSpec_momentFree S dh hdh) Gn Gs hG hH t⟩

end TensorEngine.Blocks
