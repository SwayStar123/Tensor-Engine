/- One SGD step of the top-k MoE layer (round 4, T10): the block-local recursion and its limit.

   Layer (per block j = one group of N experts): frozen stream x (ds channels), router logits r = R x (N), hidden
   pre-activations u = W_up x (N df), gate g_e = softmax of the logits over the top-k set (`normGate exp`), gated
   hidden ĝ_(e, c) = g_e act(u_(e, c)), output y = W_down ĝ, readout f = (1/n) Σ y (frozen readout 1), loss
   (f − y*)²/2, one SGD step with learning rate η n on R, W_up, W_down (μP gauge, as `block_train_exec`).

   With the stream and readout frozen, every quantity after the step is a BLOCK-LOCAL function of the base rows
   (x, r0, u0, a = W_downᵀ 1 / √(m N df)) and two moments (c_x = |x|²/n, the step-0 output f0):
     r1 = r0 − η (f0 − y*) c_x J0ᵀ w,  w_e = Σ_c a_(e,c) act(u0_(e,c)),  J0 the softmax-on-the-selected-set Jacobian,
     u1 = u0 − η (f0 − y*) c_x a ⊙ g0 ⊙ act'(u0),  a1 = a − η (f0 − y*) (ds / (N df)) g0 act(u0),
     f1 = block average of (1/ds) Σ a1 g1 act(u1),  g1 the top-k gate of r1.
   The base program (`mtSpec`) is single use (W_down transposed on the readout), so the step-1 statistics are piecewise
   statistics with moment-dependent kinks (the step-1 selection), and `block_master_stat_pw` gives their limit once the
   step-1 logits are shown to have no ties in the limit (`r1_noTie`). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Blocks.StatPw
import TensorEngine.Proofs.Blocks.TopKExpr
import TensorEngine.Proofs.Blocks.MoeWit
import TensorEngine.Proofs.Blocks.TrainExec

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Blocks

open Programs Programs.GenX Programs.GenX.NonSmooth
open Limits (PseudoLipschitz)

/-! ### The base program -/

variable (ds df N : ℕ)

/-- Base nonlinearities: 0 the constant 1 (stream x = W_0 1), 1 and 2 the stream's channels (r0 = R x,
    u0 = W_up x), 3 the constant 1 (a = W_downᵀ 1, a transposed use). -/
def mtPhi : (k : ℕ) → (Fin k → ℝ) → (Fin k → Fin (ds + N * df + N) → ℝ) → Fin (ds + N * df + N) → ℝ :=
  fun k _ u b => if k = 0 then 1 else if k = 1 then rdc u 0 b else if k = 2 then rdc u 0 b else if k = 3 then 1 else 0

def mtSpec (hds : 0 < ds) : Spec (ds + N * df + N) :=
  Spec.mk' 4 (mgDO ds df N) (mgDI ds df N) moeMat (fun k => decide (k = 3)) (fun _ => 1) (mtPhi ds df N)
    (fun _ _ _ => 0) (by omega)
    (fun w => by
      unfold mgDO
      split_ifs <;> omega)
    (fun w => by
      unfold mgDI
      split_ifs <;> omega)

variable {ds df N}
variable (hds : 0 < ds)

/-- The base program with piecewise (here: pseudo-Lipschitz) expressions. -/
def mtPW : BlockPW (mtSpec ds df N hds) where
  E := fun k b => if k = 0 then fnE (fun _ => 1) else if k = 1 then fnE (fun v => rdc (viewB v) 0 b)
    else if k = 2 then fnE (fun v => rdc (viewB v) 0 b) else if k = 3 then fnE (fun _ => 1) else zeroE
  EΨ := fun _ => zeroE
  wf := by
    intro k b
    split_ifs
    · exact wf_fnE (PLx.const 1)
    · exact wf_fnE (plx_rdc _ _ _ _)
    · exact wf_fnE (plx_rdc _ _ _ _)
    · exact wf_fnE (PLx.const 1)
    · exact wf_zeroE
  wfΨ := fun _ => wf_zeroE
  hΦ := by
    intro k v b
    show mtPhi ds df N k (viewM v) (viewB v) b = _
    unfold mtPhi
    split_ifs <;> rfl
  hΨ := fun _ _ => rfl

lemma mt_kinks (K : ℕ) : BlockKinksOK (mtPW (df := df) (N := N) hds) K := by
  refine ⟨fun k _ b _ => ?_, fun k _ => noKink_zeroE _ _⟩
  show (if k = 0 then fnE (fun _ => 1) else if k = 1 then fnE (fun v => rdc (viewB v) 0 b)
    else if k = 2 then fnE (fun v => rdc (viewB v) 0 b) else if k = 3 then fnE (fun _ => 1) else zeroE).NoKinkAtom _ _
  split_ifs
  · exact noKink_fnE _ _ _
  · exact noKink_fnE _ _ _
  · exact noKink_fnE _ _ _
  · exact noKink_fnE _ _ _
  · exact noKink_zeroE _ _

lemma mt_singleUse : SingleUse (mtSpec ds df N hds) 4 where
  lab := by
    intro w w' a a' b b' hl
    have h1 := finProdFinEquiv.injective hl
    have h2 := finProdFinEquiv.injective (Prod.mk.inj h1).1
    exact ⟨(Prod.mk.inj h2).1, (Prod.mk.inj h2).2, (Prod.mk.inj h1).2⟩
  mat := by
    intro k k' hkk hk' heq
    have := congrArg Fin.val heq
    simp only [mtSpec, moeMat] at this
    split_ifs at this <;> simp at this <;> omega

lemma mt_psi : ∀ k m u, (mtSpec ds df N hds).Ψ k m u = 0 := fun _ _ _ => rfl

lemma mt_rankStable : RankStableG (eMat (mtSpec ds df N hds)) (eTr (mtSpec ds df N hds)) (eσ (mtSpec ds df N hds))
    (eφ (mtSpec ds df N hds)) (eψ (mtSpec ds df N hds)) (4 * ((ds + N * df + N) * (ds + N * df + N))) :=
  singleUse_rankStable (mt_singleUse hds)

/-! ### The joint vector (2 moments: c_x, f0; 4 block rows) and the block-local step -/

variable {D : ℕ}

/-- Moment i of the joint vector. -/
def jm (v : Fin (2 + 4 * D) → ℝ) (i : Fin 2) : ℝ := v (Fin.castAdd _ i)

/-- Row t, channel c of the joint vector (0 outside). -/
def jr (v : Fin (2 + 4 * D) → ℝ) (t c : ℕ) : ℝ :=
  rdc (fun (t' : Fin 4) (c' : Fin D) => v (Fin.natAdd 2 (finProdFinEquiv (t', c')))) t c

lemma plx_jm (i : Fin 2) : PLx (fun v : Fin (2 + 4 * D) → ℝ => jm v i) := PLx.coord _

lemma plx_jr (t c : ℕ) : PLx (fun v : Fin (2 + 4 * D) → ℝ => jr v t c) := by
  unfold jr rdc
  by_cases h : t < 4
  · by_cases h' : c < D
    · simp only [dif_pos h, dif_pos h']
      exact PLx.coord _
    · simp only [dif_pos h, dif_neg h']
      exact PLx.const 0
  · simp only [dif_neg h]
    exact PLx.const 0

lemma jm_joint (μ : Fin 2 → ℝ) (r : Fin 4 → Fin D → ℝ) (i : Fin 2) : jm (joint μ r) i = μ i := joint_castAdd μ r i

lemma jr_joint (μ : Fin 2 → ℝ) (r : Fin 4 → Fin D → ℝ) (t c : ℕ) : jr (joint μ r) t c = rdc r t c := by
  unfold jr rdc
  split_ifs <;> simp [joint_natAdd]

variable (df N : ℕ) (kk : ℕ) (η ys : ℝ) (act act' : ℝ → ℝ)

/-- The step-0 logits. -/
def r0v (v : Fin (2 + 4 * D) → ℝ) : Fin N → ℝ := fun e => jr v 1 e

/-- The hidden channel (e, c) is channel c + df e. -/
abbrev hc (e : Fin N) (c : Fin df) : ℕ := (c : ℕ) + df * e

/-- The step-0 gate (softmax over the top-k set of r0). -/
def g0v (v : Fin (2 + 4 * D) → ℝ) (e : Fin N) : ℝ := normGate Real.exp (topSet kk (r0v N v)) e (r0v N v)

/-- The step-0 Jacobian ∂ g_e' / ∂ r_e on the selected set. -/
def j0v (v : Fin (2 + 4 * D) → ℝ) (e' e : Fin N) : ℝ := jacN (topSet kk (r0v N v)) e' e (r0v N v)

/-- w_e = Σ_c a_(e,c) act(u0_(e,c)): the router's backward signal per expert (up to (f0 − y*)/n). -/
def wv (v : Fin (2 + 4 * D) → ℝ) (e : Fin N) : ℝ := ∑ c : Fin df, jr v 3 (hc df N e c) * act (jr v 2 (hc df N e c))

/-- The step coefficient η (f0 − y*) c_x. -/
def dFv (v : Fin (2 + 4 * D) → ℝ) : ℝ := η * (jm v 1 - ys) * jm v 0

/-- The step-1 logits r1 = r0 − η (f0 − y*) c_x J0ᵀ w. -/
def r1v (v : Fin (2 + 4 * D) → ℝ) (e : Fin N) : ℝ :=
  r0v N v e - dFv η ys v * ∑ e' : Fin N, j0v N kk v e' e * wv df N act v e'

/-- The step-1 pre-activations u1 = u0 − η (f0 − y*) c_x a g0 act'(u0). -/
def u1v (v : Fin (2 + 4 * D) → ℝ) (e : Fin N) (c : Fin df) : ℝ :=
  jr v 2 (hc df N e c) - dFv η ys v * (jr v 3 (hc df N e c) * g0v N kk v e * act' (jr v 2 (hc df N e c)))

/-- The step-1 readout adjoint a1 = a − η (f0 − y*) (ds / (N df)) g0 act(u0). -/
def a1v (v : Fin (2 + 4 * D) → ℝ) (e : Fin N) (c : Fin df) : ℝ :=
  jr v 3 (hc df N e c) - η * (jm v 1 - ys) * ((ds : ℝ) / (N * df)) * (g0v N kk v e * act (jr v 2 (hc df N e c)))

/-- The step-1 gate. -/
def g1v (v : Fin (2 + 4 * D) → ℝ) (e : Fin N) : ℝ :=
  normGate Real.exp (topSet kk (r1v df N kk η ys act v)) e (r1v df N kk η ys act v)

/-- The block contribution to the step-1 output: (1/ds) Σ a1 g1 act(u1). -/
def f1v (v : Fin (2 + 4 * D) → ℝ) : ℝ :=
  (1 / (ds : ℝ)) * ∑ e : Fin N, ∑ c : Fin df,
    a1v (ds := ds) df N kk η ys act v e c * g1v df N kk η ys act v e * act (u1v df N kk η ys act' v e c)

/-! ### The step as piecewise expressions -/

variable {N}

lemma sum_chiA_sel (k : ℕ) (r : Fin N → ℝ) (F : Finset (Fin N) → ℝ) :
    ∑ A : Finset (Fin N), chiA A (selInd k r) * F A = F (topSet k r) := by
  have : selInd k r = fun a => if a ∈ topSet k r then 1 else 0 := rfl
  rw [this]
  simp only [chiA_ind, ite_mul, one_mul, zero_mul]
  rw [Finset.sum_ite_eq']
  simp

/-- The gate and the Jacobian as functions of (selection indicators, logits). -/
def gmix (s r : Fin N → ℝ) (e : Fin N) : ℝ := ∑ A : Finset (Fin N), chiA A s * normGate Real.exp A e r

def jmix (s r : Fin N → ℝ) (e' e : Fin N) : ℝ := ∑ A : Finset (Fin N), chiA A s * jacN A e' e r

lemma gmix_sel (k : ℕ) (r : Fin N → ℝ) (e : Fin N) :
    gmix (selInd k r) r e = normGate Real.exp (topSet k r) e r := sum_chiA_sel k r _

lemma jmix_sel (k : ℕ) (r : Fin N → ℝ) (e' e : Fin N) :
    jmix (selInd k r) r e' e = jacN (topSet k r) e' e r := sum_chiA_sel k r _

/-- The selection part and the variable part of x = (s, v). -/
def mxs {d : ℕ} (x : Fin (N + d) → ℝ) : Fin N → ℝ := fun a => x (Fin.castAdd d a)
def xv {d : ℕ} (x : Fin (N + d) → ℝ) : Fin d → ℝ := fun i => x (Fin.natAdd N i)

@[simp] lemma mxs_append {d : ℕ} (s : Fin N → ℝ) (v : Fin d → ℝ) : mxs (Fin.append s v) = s := by
  funext a
  simp [mxs]

@[simp] lemma xv_append {d : ℕ} (s : Fin N → ℝ) (v : Fin d → ℝ) : xv (Fin.append s v) = v := by
  funext a
  simp [xv]

variable (N)

def r1G (x : Fin (N + (2 + 4 * D)) → ℝ) (e : Fin N) : ℝ :=
  r0v N (xv x) e - dFv η ys (xv x) * ∑ e' : Fin N, jmix (mxs x) (r0v N (xv x)) e' e * wv df N act (xv x) e'

def u1G (x : Fin (N + (2 + 4 * D)) → ℝ) (e : Fin N) (c : Fin df) : ℝ :=
  jr (xv x) 2 (hc df N e c) - dFv η ys (xv x) * (jr (xv x) 3 (hc df N e c) * gmix (mxs x) (r0v N (xv x)) e
    * act' (jr (xv x) 2 (hc df N e c)))

def a1G (x : Fin (N + (2 + 4 * D)) → ℝ) (e : Fin N) (c : Fin df) : ℝ :=
  jr (xv x) 3 (hc df N e c) - η * (jm (xv x) 1 - ys) * ((ds : ℝ) / (N * df))
    * (gmix (mxs x) (r0v N (xv x)) e * act (jr (xv x) 2 (hc df N e c)))

/-- The step-0 selection indicators. -/
def s0E (e : Fin N) : PExpr (2 + 4 * D) := selPE kk (fun a => fnE (fun v => jr v 1 a)) e

def r1E (e : Fin N) : PExpr (2 + 4 * D) := mixE (fun x => r1G df N η ys act x e) (s0E N kk)
def u1E (e : Fin N) (c : Fin df) : PExpr (2 + 4 * D) := mixE (fun x => u1G df N η ys act' x e c) (s0E N kk)
def a1E (e : Fin N) (c : Fin df) : PExpr (2 + 4 * D) := mixE (fun x => a1G (ds := ds) df N η ys act x e c) (s0E N kk)
def g1E (e : Fin N) : PExpr (2 + 4 * D) := gatePE kk (normGate Real.exp) (r1E (D := D) df N kk η ys act) e

lemma eval_s0E (e : Fin N) (v : Fin (2 + 4 * D) → ℝ) : (s0E (D := D) N kk e).eval v = selInd kk (r0v N v) e := by
  rw [s0E, eval_selPE]
  rfl

lemma s0E_vec (v : Fin (2 + 4 * D) → ℝ) : (fun a => (s0E (D := D) N kk a).eval v) = selInd kk (r0v N v) := by
  funext a
  exact eval_s0E N kk a v

lemma eval_r1E (e : Fin N) (v : Fin (2 + 4 * D) → ℝ) : (r1E df N kk η ys act e).eval v = r1v df N kk η ys act v e := by
  rw [r1E, eval_mixE, s0E_vec]
  simp only [r1G, mxs_append, xv_append, r1v, j0v, jmix_sel]

lemma eval_u1E (e : Fin N) (c : Fin df) (v : Fin (2 + 4 * D) → ℝ) :
    (u1E df N kk η ys act' e c).eval v = u1v df N kk η ys act' v e c := by
  rw [u1E, eval_mixE, s0E_vec]
  simp only [u1G, mxs_append, xv_append, u1v, g0v, gmix_sel]

lemma eval_a1E (e : Fin N) (c : Fin df) (v : Fin (2 + 4 * D) → ℝ) :
    (a1E (ds := ds) df N kk η ys act e c).eval v = a1v (ds := ds) df N kk η ys act v e c := by
  rw [a1E, eval_mixE, s0E_vec]
  simp only [a1G, mxs_append, xv_append, a1v, g0v, gmix_sel]

lemma eval_g1E (e : Fin N) (v : Fin (2 + 4 * D) → ℝ) : (g1E df N kk η ys act e).eval v = g1v df N kk η ys act v e := by
  rw [g1E, eval_gatePE]
  simp only [eval_r1E]
  rfl

/-! ### Well-formedness -/

variable {N}

lemma plx_jr_xv (t c : ℕ) : PLx (fun x : Fin (N + (2 + 4 * D)) → ℝ => jr (xv x) t c) := by
  unfold jr rdc xv
  by_cases h : t < 4
  · by_cases h' : c < D
    · simp only [dif_pos h, dif_pos h']
      exact PLx.coord _
    · simp only [dif_pos h, dif_neg h']
      exact PLx.const 0
  · simp only [dif_neg h]
    exact PLx.const 0

lemma plx_jm_xv (i : Fin 2) : PLx (fun x : Fin (N + (2 + 4 * D)) → ℝ => jm (xv x) i) := PLx.coord _

lemma plx_chiA_mxs (A : Finset (Fin N)) : PLx (fun x : Fin (N + (2 + 4 * D)) → ℝ => chiA A (mxs x)) := by
  unfold chiA mxs
  exact (PLx.prod _ fun a _ => PLx.coord _).mul (PLx.prod _ fun a _ => PLx.one_sub_coord _)

lemma plx_r0_xv (F : (Fin N → ℝ) → ℝ) (hF : PLx F) :
    PLx (fun x : Fin (N + (2 + 4 * D)) → ℝ => F (r0v N (xv x))) :=
  PLx.comp_pl hF fun j => plx_jr_xv 1 j

lemma plx_gmix_xv (e : Fin N) : PLx (fun x : Fin (N + (2 + 4 * D)) → ℝ => gmix (mxs x) (r0v N (xv x)) e) := by
  unfold gmix
  exact PLx.sum _ fun A _ => (plx_chiA_mxs A).mul (plx_r0_xv _ (plx_normGate_exp A e))

lemma plx_jmix_xv (e' e : Fin N) :
    PLx (fun x : Fin (N + (2 + 4 * D)) → ℝ => jmix (mxs x) (r0v N (xv x)) e' e) := by
  unfold jmix
  exact PLx.sum _ fun A _ => (plx_chiA_mxs A).mul (plx_r0_xv _ (plx_jacN A e' e))

variable {act act'} {Ca Cd : ℝ} (hCa : 0 ≤ Ca) (ha : ∀ x y, |act x - act y| ≤ Ca * |x - y|)
  (hCd : 0 ≤ Cd) (hd : ∀ x y, |act' x - act' y| ≤ Cd * |x - y|)

include hCa ha in
lemma plx_wv_xv (e : Fin N) : PLx (fun x : Fin (N + (2 + 4 * D)) → ℝ => wv df N act (xv x) e) := by
  unfold wv
  exact PLx.sum _ fun c _ => (plx_jr_xv _ _).mul (PLx.lip1 act hCa ha (plx_jr_xv _ _))

lemma plx_dFv_xv : PLx (fun x : Fin (N + (2 + 4 * D)) → ℝ => dFv η ys (xv x)) := by
  unfold dFv
  exact ((PLx.const η).mul ((plx_jm_xv 1).sub (PLx.const ys))).mul (plx_jm_xv 0)

include hCa ha in
lemma wf_r1E (e : Fin N) : (r1E (D := D) df N kk η ys act e).WF := by
  refine wf_mixE ?_ (fun a => wf_selPE kk (fun a => wf_fnE (plx_jr _ _)) a)
  unfold r1G
  exact (plx_jr_xv 1 e).sub ((plx_dFv_xv η ys).mul
    (PLx.sum _ fun e' _ => (plx_jmix_xv e' e).mul (plx_wv_xv df hCa ha e')))

include hCd hd in
lemma wf_u1E (e : Fin N) (c : Fin df) : (u1E (D := D) df N kk η ys act' e c).WF := by
  refine wf_mixE ?_ (fun a => wf_selPE kk (fun a => wf_fnE (plx_jr _ _)) a)
  unfold u1G
  exact (plx_jr_xv _ _).sub ((plx_dFv_xv η ys).mul (((plx_jr_xv _ _).mul (plx_gmix_xv e)).mul
    (PLx.lip1 act' hCd hd (plx_jr_xv _ _))))

include hCa ha in
lemma wf_a1E (e : Fin N) (c : Fin df) : (a1E (D := D) (ds := ds) df N kk η ys act e c).WF := by
  refine wf_mixE ?_ (fun a => wf_selPE kk (fun a => wf_fnE (plx_jr _ _)) a)
  unfold a1G
  exact (plx_jr_xv _ _).sub ((((PLx.const η).mul ((plx_jm_xv 1).sub (PLx.const ys))).mul (PLx.const _)).mul
    ((plx_gmix_xv e).mul (PLx.lip1 act hCa ha (plx_jr_xv _ _))))

include hCa ha in
lemma wf_g1E (e : Fin N) : (g1E (D := D) df N kk η ys act e).WF :=
  wf_gatePE kk (fun A e => ⟨_, normGate_lip Real.exp Real.exp_pos zero_le_one log_exp_lip A e⟩)
    (fun e => wf_r1E df kk η ys hCa ha e) e

/-! ### The step-0 and step-1 outputs as expressions -/

variable (N act act')

/-- The block contribution to the step-0 output: (1/ds) Σ a g0 act(u0). -/
def f0v (v : Fin (2 + 4 * D) → ℝ) : ℝ :=
  (1 / (ds : ℝ)) * ∑ e : Fin N, ∑ c : Fin df, jr v 3 (hc df N e c) * g0v N kk v e * act (jr v 2 (hc df N e c))

def f0G (x : Fin (N + (2 + 4 * D)) → ℝ) : ℝ :=
  (1 / (ds : ℝ)) * ∑ e : Fin N, ∑ c : Fin df,
    jr (xv x) 3 (hc df N e c) * gmix (mxs x) (r0v N (xv x)) e * act (jr (xv x) 2 (hc df N e c))

def f0E : PExpr (2 + 4 * D) := mixE (f0G (ds := ds) df N act) (s0E N kk)

lemma eval_f0E (v : Fin (2 + 4 * D) → ℝ) : (f0E (ds := ds) df N kk act).eval v = f0v (ds := ds) df N kk act v := by
  rw [f0E, eval_mixE, s0E_vec]
  simp only [f0G, mxs_append, xv_append, f0v, g0v, gmix_sel]

/-- The arguments of the step-1 output: a1 (flat), g1, u1 (flat). -/
def f1Args : Fin ((N * df + N) + N * df) → PExpr (2 + 4 * D) :=
  Fin.append (Fin.append (fun q : Fin (N * df) => a1E (ds := ds) df N kk η ys act (finProdFinEquiv.symm q).1
    (finProdFinEquiv.symm q).2) (g1E df N kk η ys act))
    (fun q : Fin (N * df) => u1E df N kk η ys act' (finProdFinEquiv.symm q).1 (finProdFinEquiv.symm q).2)

def f1F (y : Fin ((N * df + N) + N * df) → ℝ) : ℝ :=
  (1 / (ds : ℝ)) * ∑ e : Fin N, ∑ c : Fin df, y (Fin.castAdd _ (Fin.castAdd _ (finProdFinEquiv (e, c))))
    * y (Fin.castAdd _ (Fin.natAdd _ e)) * act (y (Fin.natAdd _ (finProdFinEquiv (e, c))))

def f1E : PExpr (2 + 4 * D) := .comp (f1F (ds := ds) df N act) (f1Args (ds := ds) df N kk η ys act act')

lemma eval_f1E (v : Fin (2 + 4 * D) → ℝ) :
    (f1E (ds := ds) df N kk η ys act act').eval v = f1v (ds := ds) df N kk η ys act act' v := by
  show f1F (ds := ds) df N act (fun i => (f1Args (ds := ds) df N kk η ys act act' i).eval v) = _
  simp only [f1F, f1Args, Fin.append_left, Fin.append_right, Equiv.symm_apply_apply, eval_a1E, eval_g1E,
    eval_u1E, f1v]

variable {N act act'}

include hCa ha in
lemma wf_f0E : (f0E (D := D) (ds := ds) df N kk act).WF := by
  refine wf_mixE ?_ (fun a => wf_selPE kk (fun a => wf_fnE (plx_jr _ _)) a)
  unfold f0G
  exact (PLx.const _).mul (PLx.sum _ fun e _ => PLx.sum _ fun c _ =>
    ((plx_jr_xv _ _).mul (plx_gmix_xv e)).mul (PLx.lip1 act hCa ha (plx_jr_xv _ _)))

include hCa ha hCd hd in
lemma wf_f1E : (f1E (D := D) (ds := ds) df N kk η ys act act').WF := by
  refine ⟨?_, fun i => ?_⟩
  · unfold f1F
    exact (PLx.const _).mul (PLx.sum _ fun e _ => PLx.sum _ fun c _ =>
      ((PLx.coord _).mul (PLx.coord _)).mul (PLx.lip1 act hCa ha (PLx.coord _)))
  · refine Fin.addCases (fun i' => ?_) (fun q => ?_) i
    · refine Fin.addCases (fun q => ?_) (fun e => ?_) i'
      · simp only [f1Args, Fin.append_left]
        exact wf_a1E df kk η ys hCa ha _ _
      · simp only [f1Args, Fin.append_left, Fin.append_right]
        exact wf_g1E df kk η ys hCa ha e
    · simp only [f1Args, Fin.append_right]
      exact wf_u1E df kk η ys hCd hd _ _

/-! ### Kinks -/

section Kinks

variable {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) (u : Ω → Fin (2 + 4 * D) → ℝ)

/-- No ties between the step-0 logits at the evaluation point u. -/
def R0NoTie : Prop :=
  ∀ e e' : Fin N, e' ≠ e → μ {ω | jr (u ω) 1 e' + (-1) * jr (u ω) 1 e = 0} = 0

/-- No ties between the step-1 logits at the evaluation point u. -/
def R1NoTie : Prop :=
  ∀ e e' : Fin N, e' ≠ e → μ {ω | r1v df N kk η ys act (u ω) e' + (-1) * r1v df N kk η ys act (u ω) e = 0} = 0

variable {μ u}

lemma noKink_s0E (h0 : R0NoTie (N := N) μ u) (e : Fin N) : (s0E N kk e).NoKinkAtom μ u :=
  noKink_selPE μ u kk (fun _ => noKink_fnE _ _ _) e fun e' he => h0 e e' he

lemma noKink_r1E (h0 : R0NoTie (N := N) μ u) (e : Fin N) : (r1E df N kk η ys act e).NoKinkAtom μ u :=
  noKink_mixE _ (noKink_s0E kk h0)

lemma noKink_f0E (h0 : R0NoTie (N := N) μ u) : (f0E (ds := ds) df N kk act).NoKinkAtom μ u :=
  noKink_mixE _ (noKink_s0E kk h0)

lemma noKink_f1E (h0 : R0NoTie (N := N) μ u) (h1 : R1NoTie (N := N) (act := act) df kk η ys μ u) :
    (f1E (ds := ds) df N kk η ys act act').NoKinkAtom μ u := by
  intro i
  refine Fin.addCases (fun i' => ?_) (fun q => ?_) i
  · refine Fin.addCases (fun q => ?_) (fun e => ?_) i'
    · simp only [f1Args, Fin.append_left]
      exact noKink_mixE _ (noKink_s0E kk h0)
    · simp only [f1Args, Fin.append_left, Fin.append_right]
      refine noKink_gatePE μ u kk _ (fun e => noKink_r1E df kk η ys h0 e) e fun a e' he => ?_
      simp only [eval_r1E]
      exact h1 a e' he
  · simp only [f1Args, Fin.append_right]
    exact noKink_mixE _ (noKink_s0E kk h0)

end Kinks

/-! ### The limit of the base program: step-0 logits without ties, the moments -/

variable (N act)

lemma mt_bell_router (e : Fin (ds + N * df + N)) (he : (e : ℕ) < N) :
    bell (mtSpec ds df N hds) (1 * ((ds + N * df + N) * (ds + N * df + N)) + (ds + N * df + N) * e) ≠ 0 := by
  have hb := bell_router (mtSpec ds df N hds) Nat.one_pos rfl rfl (fun _ _ _ => rfl) rfl
    (by simp [mtSpec, moeMat, mgDI]) (by simp [mtSpec, moeMat, mgDO]; exact hds) (fun _ _ _ => rfl) rfl
    (by simp [mtSpec, moeMat, mgDI]; exact hds) e (by simp [mtSpec, moeMat, mgDO]; exact he)
  simp only [zero_add] at hb
  rw [hb]
  have : (0 : ℝ) < 1 / ((mtSpec ds df N hds).dI ((mtSpec ds df N hds).mat 1) : ℝ) := by
    simp [mtSpec, moeMat, mgDI]
    exact hds
  exact (Real.sqrt_pos.2 this).ne'

lemma mt_rdc_blockZ (ξ : Fin (4 * ((ds + N * df + N) * (ds + N * df + N))) → ℝ) (t : Fin 4) (c : Fin (ds + N * df + N)) :
    rdc (blockZ (mtSpec ds df N hds) 4 ξ) t c = asmRow (ds + N * df + N) (diagRow (bell (mtSpec ds df N hds)) ξ) t c := by
  unfold rdc
  rw [dif_pos t.isLt, dif_pos c.isLt, blockZ_singleUse (mt_singleUse hds) (mt_psi hds)]

/-- **No ties between the limit step-0 logits** (at any moment vector: r0 does not read the moments). -/
lemma mt_r0_noTie (μv : Fin 2 → ℝ) :
    R0NoTie (N := N) (stdPi (4 * ((ds + N * df + N) * (ds + N * df + N))))
      (fun ξ => joint μv (blockZ (mtSpec ds df N hds) 4 ξ)) := by
  intro e e' hne
  have hN : N ≤ ds + N * df + N := by omega
  simp only [jr_joint]
  have e1 : ∀ ξ (a : Fin N), rdc (blockZ (mtSpec ds df N hds) 4 ξ) 1 a
      = asmRow (ds + N * df + N) (diagRow (bell (mtSpec ds df N hds)) ξ) 1 ⟨a, by omega⟩ := fun ξ a =>
    mt_rdc_blockZ (hds := hds) (df := df) (N := N) ξ ⟨1, by norm_num⟩ ⟨a, by omega⟩
  simp only [e1]
  refine diag_noTie _ 1 _ _ (fun h' => hne (Fin.ext (by simpa using congrArg Fin.val h'))) ?_
    (mt_bell_router (hds := hds) (df := df) (N := N) ⟨e', by omega⟩ e'.isLt)
  have := e'.isLt
  have h2 : (ds + N * df + N) * (e' : ℕ) < (ds + N * df + N) * (ds + N * df + N) :=
    Nat.mul_lt_mul_of_pos_left (by omega) (by omega)
  nlinarith

/-- The joint vector with zero moments, as expressions of the flat block rows. -/
def jtf : Fin (2 + 4 * D) → PExpr (4 * D) := Fin.addCases (fun _ => zeroE) (fun q => PExpr.var q)

lemma eval_jtf (r : Fin 4 → Fin D → ℝ) : (fun i => (jtf (D := D) i).eval (flatB r)) = joint 0 r := by
  funext i
  refine Fin.addCases (fun j => ?_) (fun q => ?_) i
  · simp only [jtf, Fin.addCases_left, joint_castAdd]
    rfl
  · simp only [jtf, Fin.addCases_right, joint, Fin.append_right]
    rfl

lemma wf_jtf (i : Fin (2 + 4 * D)) : (jtf (D := D) i).WF := by
  refine Fin.addCases (fun j => ?_) (fun q => ?_) i
  · simp only [jtf, Fin.addCases_left]
    exact wf_zeroE
  · simp only [jtf, Fin.addCases_right]
    trivial

lemma noKink_jtf {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) (u : Ω → Fin (4 * D) → ℝ) (i : Fin (2 + 4 * D)) :
    (jtf (D := D) i).NoKinkAtom μ u := by
  refine Fin.addCases (fun j => ?_) (fun q => ?_) i
  · simp only [jtf, Fin.addCases_left]
    exact noKink_zeroE _ _
  · simp only [jtf, Fin.addCases_right]
    trivial

/-- **Moment-free statistics of the base rows** (expressions of the joint vector at zero moments): the block average
    converges to its limit. -/
lemma mt_flat_limit (F : PExpr (2 + 4 * (ds + N * df + N))) (hF : F.WF)
    (hk : F.NoKinkAtom (stdPi (4 * ((ds + N * df + N) * (ds + N * df + N))))
      (fun ξ => joint 0 (blockZ (mtSpec ds df N hds) 4 ξ))) :
    BCvP (mtSpec ds df N hds) (fun m W => (∑ j, F.eval (joint 0 (bvars (mtSpec ds df N hds) m W 4 j))) / m)
      (∫ ξ, F.eval (joint 0 (blockZ (mtSpec ds df N hds) 4 ξ))
        ∂(stdPi (4 * ((ds + N * df + N) * (ds + N * df + N))))) := by
  intro ε hε
  have hfk : (psubst F jtf).NoKinkAtom (stdPi (4 * ((ds + N * df + N) * (ds + N * df + N))))
      (fun ξ => flatB (blockZ (mtSpec ds df N hds) 4 ξ)) := by
    refine noKink_psubst _ _ _ (noKink_jtf _ _) F ?_
    convert hk using 2 with ξ
    exact eval_jtf _
  have h := block_master_pw _ (mtPW hds) 4 (mt_rankStable hds) (mt_kinks hds 4) (psubst F jtf)
    (wf_psubst _ wf_jtf F hF) hfk ε hε
  simp only [eval_psubst, eval_jtf] at h
  exact h

/-- c_x = (1/ds) Σ_b x_b², a moment-free expression. -/
def cxE : PExpr (2 + 4 * D) := fnE (fun v => (1 / (ds : ℝ)) * ∑ b : Fin ds, jr v 0 b * jr v 0 b)

lemma wf_cxE : (cxE (D := D) (ds := ds)).WF :=
  wf_fnE ((PLx.const _).mul (PLx.sum _ fun _ _ => (plx_jr _ _).mul (plx_jr _ _)))

/-- The executed moments (c_x, f0) as functions of the block rows. -/
def mtMom (m : ℕ) (G : Fin m → Fin 4 → Fin (ds + N * df + N) → ℝ) : Fin 2 → ℝ :=
  ![(∑ j, (cxE (ds := ds)).eval (joint 0 (G j))) / m, (∑ j, (f0E (ds := ds) df N kk act).eval (joint 0 (G j))) / m]

/-- The limit moments. -/
def mtMomLim : Fin 2 → ℝ :=
  ![∫ ξ, (cxE (ds := ds)).eval (joint 0 (blockZ (mtSpec ds df N hds) 4 ξ))
      ∂(stdPi (4 * ((ds + N * df + N) * (ds + N * df + N)))),
    ∫ ξ, (f0E (ds := ds) df N kk act).eval (joint 0 (blockZ (mtSpec ds df N hds) 4 ξ))
      ∂(stdPi (4 * ((ds + N * df + N) * (ds + N * df + N))))]

include hCa ha in
lemma mtMom_bcvp (i : Fin 2) :
    BCvP (mtSpec ds df N hds) (fun m W => mtMom (ds := ds) (df := df) (N := N) (kk := kk) (act := act) m (bvars (mtSpec ds df N hds) m W 4) i)
      ((mtMomLim (hds := hds) (df := df) (N := N) (kk := kk) (act := act)) i) := by
  fin_cases i
  · exact mt_flat_limit (hds := hds) (df := df) (N := N) _ wf_cxE (noKink_fnE _ _ _)
  · exact mt_flat_limit (hds := hds) (df := df) (N := N) _ (wf_f0E df kk hCa ha) (noKink_f0E df kk (mt_r0_noTie (hds := hds) (df := df) (N := N) 0))

include hCa ha in
lemma measurable_mtMom (m : ℕ) :
    Measurable (mtMom (ds := ds) (df := df) (N := N) (kk := kk) (act := act) m) := by
  have hj : ∀ (F : PExpr (2 + 4 * (ds + N * df + N))), F.WF →
      Measurable fun G : Fin m → Fin 4 → Fin (ds + N * df + N) → ℝ => (∑ j, F.eval (joint 0 (G j))) / m := by
    intro F hF
    refine (Finset.measurable_sum _ fun j _ => ?_).div_const _
    exact (PExpr.measurable_eval F hF).comp (measurable_joint.comp (measurable_const.prodMk (measurable_pi_apply j)))
  refine measurable_pi_iff.2 fun i => ?_
  fin_cases i
  · exact hj _ wf_cxE
  · exact hj _ (wf_f0E df kk hCa ha)

include hCa ha hCd hd in
/-- **The step-1 output converges** (the trained limit at the block-local level), given no ties between the limit
    step-1 logits. -/
theorem mt_f1_limit
    (h1 : R1NoTie (N := N) (act := act) df kk η ys (stdPi (4 * ((ds + N * df + N) * (ds + N * df + N))))
      (fun ξ => joint ((mtMomLim (hds := hds) (df := df) (N := N) (kk := kk) (act := act))) (blockZ (mtSpec ds df N hds) 4 ξ))) :
    BCvP (mtSpec ds df N hds) (fun m W => (∑ j, f1v (ds := ds) df N kk η ys act act'
        (joint (mtMom (ds := ds) (df := df) (N := N) (kk := kk) (act := act) m (bvars (mtSpec ds df N hds) m W 4)) (bvars (mtSpec ds df N hds) m W 4 j))) / m)
      (∫ ξ, f1v (ds := ds) df N kk η ys act act' (joint ((mtMomLim (hds := hds) (df := df) (N := N) (kk := kk) (act := act))) (blockZ (mtSpec ds df N hds) 4 ξ))
        ∂(stdPi (4 * ((ds + N * df + N) * (ds + N * df + N))))) := by
  have h := block_master_stat_pw _ (mtPW hds) 4 2 (mt_rankStable hds) (mt_kinks hds 4)
    (f1E (ds := ds) df N kk η ys act act') (wf_f1E df kk η ys hCa ha hCd hd) ((mtMomLim (hds := hds) (df := df) (N := N) (kk := kk) (act := act)))
    (noKink_f1E df kk η ys (mt_r0_noTie (hds := hds) (df := df) (N := N) _) h1) (mtMom (ds := ds) (df := df) (N := N) (kk := kk) (act := act)) (measurable_mtMom (ds := ds) (df := df) (N := N) (kk := kk) act hCa ha)
    (mtMom_bcvp (hds := hds) (df := df) (N := N) (kk := kk) act hCa ha)
  simp only [eval_f1E] at h
  exact h

end TensorEngine.Blocks
