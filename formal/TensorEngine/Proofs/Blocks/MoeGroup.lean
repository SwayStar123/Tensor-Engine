/- Mixture of experts with a SOFTMAX-normalised gate over a fixed number N of experts per block: one block = one group
   of N experts with its own router (N logits per block). The gate of expert e is the softmax of the block's N router
   logits (a per-block, bounded, 2-Lipschitz function), the hidden of expert e is act(u) on its df channels; the dense down
   projection sums over all groups. Pseudo-Lipschitz block nonlinearity, so `block_master_free` applies. -/
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Blocks.Moe
import TensorEngine.Proofs.Blocks.Stat

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Blocks

open Programs
open Limits (PseudoLipschitz)

/-- Block sizes: matrices 0 (stream: ds x 1), 1 (router: N x ds), 2 (up: N df x ds), 3 (down: ds x N df). -/
def mgDO (ds df N : ℕ) (w : Fin 4) : ℕ := if w.val = 0 then ds else if w.val = 1 then N else if w.val = 2 then N * df else ds

def mgDI (ds df N : ℕ) (w : Fin 4) : ℕ := if w.val = 0 then 1 else if w.val = 3 then N * df else ds

/-- The gate of expert e: the softmax of the N router logits of the block (channels 0..N-1 of vector 1). -/
def mgGate {D k : ℕ} (N : ℕ) (hN : 0 < N) (u : Fin k → Fin D → ℝ) (e : ℕ) : ℝ :=
  if he : e < N then
    Ops.causalSoftmaxRow (⟨N - 1, by omega⟩ : Fin N) (fun e' => rdc u 1 e') ⟨e, he⟩
  else 0

/-- The group layer: instruction 0 the token's stream vector, 1 the router logits (N channels per block), 2 the hidden
    pre-activations (df channels per expert), 3 the output of the dense down projection of the gated hidden
    softmax_e(r) act(u_(e, c)). -/
def moeGroupSpec (ds df N : ℕ) (act : ℝ → ℝ) (hds : 0 < ds) (hdf : 0 < df) (hN : 0 < N) : Spec (ds + N * df + N) :=
  Spec.mk' 4 (mgDO ds df N) (mgDI ds df N) moeMat (fun _ => false) (fun _ => 1)
    (fun k _ u b =>
      if k = 0 then 1
      else if k = 1 then rdc u 0 b
      else if k = 2 then rdc u 0 b
      else if k = 3 then mgGate N hN u ((b : ℕ) / df) * act (rdc u 2 b)
      else 0)
    (fun _ _ _ => 0) (by omega)
    (fun w => by
      unfold mgDO
      split_ifs <;> omega)
    (fun w => by
      unfold mgDI
      split_ifs <;> omega)

lemma plx_mgGate (D k N : ℕ) (hN : 0 < N) (e : ℕ) :
    PLx (fun v : Fin (k + k * D) → ℝ => mgGate N hN (viewB v) e) := by
  unfold mgGate
  by_cases he : e < N
  · simp only [dif_pos he]
    refine PLx.comp_lip (g := fun s : Fin N → ℝ => Ops.causalSoftmaxRow (⟨N - 1, by omega⟩ : Fin N) s ⟨e, he⟩)
      (s := fun e' v => rdc (viewB v) 1 e') 2 ?_ (fun e' => plx_rdc D k 1 e')
    intro u u'
    exact AttnNet.softmaxRow_lip _ _ u' u
  · simp only [dif_neg he]
    exact PLx.const 0

lemma moeGroupSpec_blockPL (ds df N : ℕ) (act : ℝ → ℝ) (hds : 0 < ds) (hdf : 0 < df) (hN : 0 < N) (Ca : ℝ)
    (hCa : 0 ≤ Ca) (ha : ∀ x y, |act x - act y| ≤ Ca * |x - y|) : BlockPL (moeGroupSpec ds df N act hds hdf hN) := by
  intro k
  refine ⟨fun b => ?_, ⟨0, 0, pl_const 0⟩⟩
  show PLx (fun v : Fin (k + k * (ds + N * df + N)) → ℝ =>
    if k = 0 then (1 : ℝ) else if k = 1 then rdc (viewB v) 0 b else if k = 2 then rdc (viewB v) 0 b
      else if k = 3 then mgGate N hN (viewB v) ((b : ℕ) / df) * act (rdc (viewB v) 2 b) else 0)
  by_cases h0 : k = 0
  · simp only [if_pos h0]
    exact PLx.const 1
  simp only [if_neg h0]
  by_cases h1 : k = 1
  · simp only [if_pos h1]
    exact plx_rdc _ _ _ _
  simp only [if_neg h1]
  by_cases h2 : k = 2
  · simp only [if_pos h2]
    exact plx_rdc _ _ _ _
  simp only [if_neg h2]
  by_cases h3 : k = 3
  · simp only [if_pos h3]
    exact (plx_mgGate _ _ N hN _).mul (plx_lip_rdc _ _ _ _ act Ca hCa ha)
  · simp only [if_neg h3]
    exact PLx.const 0

lemma moeGroupSpec_momentFree (ds df N : ℕ) (act : ℝ → ℝ) (hds : 0 < ds) (hdf : 0 < df) (hN : 0 < N) :
    BlockMomentFree (moeGroupSpec ds df N act hds hdf hN) := by
  intro k m m' u b
  rfl

/-! ### Gates normalised by a moment (a growing number of experts) -/

/-- The block test function f(entry (t, c)) as a function of the flat rows. -/
lemma plx_rdcFlat (K D t c : ℕ) : PLx (fun v : Fin (K * D) → ℝ => rdc (fun (t' : Fin K) (c' : Fin D) => v (finProdFinEquiv (t', c'))) t c) := by
  unfold rdc
  by_cases h : t < K
  · by_cases h' : c < D
    · simp only [dif_pos h, dif_pos h']
      exact PLx.coord _
    · simp only [dif_pos h, dif_neg h']
      exact PLx.const 0
  · simp only [dif_neg h]
    exact PLx.const 0

lemma pl_test_rdc_sq {K D : ℕ} (t c : ℕ) :
    ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (blockFlat (fun r : Fin K → Fin D → ℝ => (rdc r t c) ^ 2)) L p := by
  have := (plx_rdcFlat K D t c).mul (plx_rdcFlat K D t c)
  obtain ⟨L, p, h⟩ := this
  refine ⟨L, p, ?_⟩
  convert h using 1
  funext v
  simp only [blockFlat, sq]

lemma pl_test_rdc_gate {K D : ℕ} (t c : ℕ) (gate : ℝ → ℝ) (Cg : ℝ) (hCg : 0 ≤ Cg)
    (hg : ∀ x y, |gate x - gate y| ≤ Cg * |x - y|) :
    ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (blockFlat (fun r : Fin K → Fin D → ℝ => gate (rdc r t c))) L p := by
  have : PLx (fun v : Fin (K * D) → ℝ => gate (rdc (fun (t' : Fin K) (c' : Fin D) => v (finProdFinEquiv (t', c'))) t c)) := by
    refine PLx.comp_lip (r := 1) (g := fun u : Fin 1 → ℝ => gate (u 0)) (s := fun _ v => rdc (fun (t' : Fin K) (c' : Fin D) => v (finProdFinEquiv (t', c'))) t c) Cg ?_
      (fun _ => plx_rdcFlat K D t c)
    intro u u'
    refine (hg _ _).trans ?_
    have := norm_le_pi_norm (u - u') 0
    simp only [Pi.sub_apply, Real.norm_eq_abs] at this
    exact mul_le_mul_of_nonneg_left this hCg
  obtain ⟨L, p, h⟩ := this
  exact ⟨L, p, h⟩

/-- **Mixture of experts with gates NORMALISED BY A MOMENT** (a growing number m of experts): the layer output
    y / M, with M = (1/m) sum_e gate(r_e) the experts' mean gate (a block moment; e.g. gate = sigmoid, the sigmoid gates
    normalised by their sum). The unnormalised program `moeSpec` is moment free (its matrix inputs do not read M), and
    the normalisation acts outside the matrix uses, so the head average of the normalised output energy
    (y_c / M)^2 converges to A* / M*^2 (A* the limit energy, M* the limit mean gate) whenever M* ≠ 0, with no rank or
    pivot hypothesis. (The softmax normaliser exp(r_e) / sum exp(r_e') is NOT covered: exp is not polynomially
    bounded, so the unnormalised program is not pseudo-Lipschitz.) -/
theorem moe_norm_energy (ds df : ℕ) (act gate : ℝ → ℝ) (hds : 0 < ds) (hdf : 0 < df) (Ca Cg : ℝ) (hCa : 0 ≤ Ca)
    (hCg : 0 ≤ Cg) (ha : ∀ x y, |act x - act y| ≤ Ca * |x - y|) (hg : ∀ x y, |gate x - gate y| ≤ Cg * |x - y|)
    (c : ℕ)
    (hM : Blocks.blockLimit (moeSpec ds df act gate hds hdf) 4 (fun r => gate (rdc r 1 0)) ≠ 0) :
    BCvP (moeSpec ds df act gate hds hdf)
      (fun m W => ((∑ j, (rdc (bvars (moeSpec ds df act gate hds hdf) m W 4 j) 3 c) ^ 2) / m)
        / ((∑ j, gate (rdc (bvars (moeSpec ds df act gate hds hdf) m W 4 j) 1 0)) / m) ^ 2)
      (blockLimit (moeSpec ds df act gate hds hdf) 4 (fun r => (rdc r 3 c) ^ 2)
        / (blockLimit (moeSpec ds df act gate hds hdf) 4 (fun r => gate (rdc r 1 0))) ^ 2) := by
  have hPL := moeSpec_blockPL ds df act gate hds hdf Ca Cg hCa hCg ha hg
  have hMF := moeSpec_momentFree ds df act gate hds hdf
  have hA : BCvP (moeSpec ds df act gate hds hdf)
      (fun m W => (∑ j, (rdc (bvars (moeSpec ds df act gate hds hdf) m W 4 j) 3 c) ^ 2) / m)
      (blockLimit (moeSpec ds df act gate hds hdf) 4 (fun r => (rdc r 3 c) ^ 2)) := fun ε hε =>
    block_master_free _ hPL hMF 4 _ (pl_test_rdc_sq 3 c) ε hε
  have hMm : BCvP (moeSpec ds df act gate hds hdf)
      (fun m W => (∑ j, gate (rdc (bvars (moeSpec ds df act gate hds hdf) m W 4 j) 1 0)) / m)
      (blockLimit (moeSpec ds df act gate hds hdf) 4 (fun r => gate (rdc r 1 0))) := fun ε hε =>
    block_master_free _ hPL hMF 4 _ (pl_test_rdc_gate 1 0 gate Cg hCg hg) ε hε
  have := bcvp_comp (S := moeSpec ds df act gate hds hdf) (ι := Fin 2)
    (fun i m W => if i = 0 then (∑ j, (rdc (bvars (moeSpec ds df act gate hds hdf) m W 4 j) 3 c) ^ 2) / m
      else (∑ j, gate (rdc (bvars (moeSpec ds df act gate hds hdf) m W 4 j) 1 0)) / m)
    (fun i => if i = 0 then blockLimit (moeSpec ds df act gate hds hdf) 4 (fun r => (rdc r 3 c) ^ 2)
      else blockLimit (moeSpec ds df act gate hds hdf) 4 (fun r => gate (rdc r 1 0)))
    (fun i => by
      fin_cases i
      · exact hA
      · exact hMm)
    (fun x => x 0 / (x 1) ^ 2) (by
      refine ContinuousAt.div (continuous_apply 0).continuousAt ((continuous_apply 1).pow 2).continuousAt ?_
      simpa using hM)
  simpa using this

end TensorEngine.Blocks
