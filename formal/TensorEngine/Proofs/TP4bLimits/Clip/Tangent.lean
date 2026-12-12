import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.MeasureTheory.Integral.Prod
import TensorEngine.Proofs.DepthRay.OpNorm
import TensorEngine.Proofs.GrownMap.Core
import TensorEngine.Proofs.Programs.Rate.Fourth
import TensorEngine.Proofs.TP4bLimits.Clip.Rules

open MeasureTheory ProbabilityTheory Filter Topology
open scoped BigOperators

noncomputable section
namespace TensorEngine.TP4bLimits.Clip

open Programs.OuterAS NT
variable {H d B T : ℕ}

def ntDivisor (mode : Rule H) (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (ρ : ℝ)
    (R : Routine H B) (s : ℕ) (χ : Fin (s+1) → Rows B) (l : Layer H) (T : ℕ) : ℝ :=
  mode.divisor l (Real.sqrt (∫ v, response R.Q l s χ v ^ 2 ∂tangent H T φ ξ ρ l))
    (|ρ| ^ s * (if l.val = 0 then Real.sqrt d else 1))

/-- Duhamel sum around the jointly Gaussian decay-only trajectory [thm:NTlimitWD, TP4b:2538–2542]. -/
def ntHistory (mode : Rule H) (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (ρ : ℝ)
    (R : Routine H B) (base : SiteValues T B) : (t : ℕ) → t ≤ T → Fin (t+1) → Rows B
  | 0, _ => fun _ a => base (0,a)
  | t+1, ht =>
    let past := ntHistory mode φ ξ ρ R base t (Nat.le_trans (Nat.le_succ t) ht)
    let target : Fin (T+1) := ⟨t+1, Nat.lt_succ_of_le ht⟩
    Fin.snoc past (fun a => base (target,a) - R.η *
      ∑ s : Fin (t+1), ρ ^ (t-s.val) *
        ∑ l : Layer H,
          let χ := fun u : Fin (s.val+1) => R.error u.val (past ⟨u.val, by omega⟩)
          operator (tangent H T φ ξ ρ) R.Q s.val χ (target,a) l /
            ntDivisor mode φ ξ ρ R s.val χ l T)

def regularPath (mode : Rule H) (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (ρ : ℝ)
    (R : Routine H B) (base : SiteValues T B) : Prop :=
  ∀ s : Fin T, ∀ l, 0 < ntDivisor mode φ ξ ρ R s.val
    (fun u => R.error u.val (ntHistory mode φ ξ ρ R base s.val s.isLt.le u)) l T

def finiteNT (mode : Rule H) (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (ρ : ℝ)
    (R : Routine H B) (t : ℕ) {n : ℕ} (z : Draw H d n) : Rows B :=
  let p := AbcdParam.ntp (H+1)
  logits φ ξ (trained (mode.param p) φ ξ R (1-ρ) (mode.finite p) t z)

/-- Squared updates have an independent-copy outer representation [TP4b:2513–2536]. -/
theorem tangent_norm_readout (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (ρ : ℝ) (R : Routine H B)
    (hs : Smooth φ R) (s : ℕ) (χ : Fin (s+1) → Rows B) (l : Layer H) (T : ℕ) :
    ∃ A : Readout H d, (∀ n, 0 < n → ∀ z : Draw H d n, A.eval z =
      layerSum (fun e => (response R.Q l s χ (baseTangent (T := T) φ ξ ρ z e)) ^ 2) l /
        (n : ℝ) ^ (2 * countExponent l)) ∧
      A.ket = ∫ v, response R.Q l s χ v ^ 2 ∂tangent H T φ ξ ρ l := by
  have hf := (response_tests (T := T) R l s (hs.optimizer l s) χ).2
  obtain ⟨A,hA⟩ := jacobian_readout φ ξ R hs ρ l _ hf
  exact ⟨A,hA,jacobian_readout_ket φ ξ R hs ρ l _ hf A hA⟩

/-- The raw update and inverse divisor are read before the step is taken. -/
private def ntControls (mode : Rule H) (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (ρ : ℝ) (R : Routine H B) {n : ℕ} (z : Draw H d n) (s : ℕ) :
    Weights H d n × (Layer H → ℝ) :=
  let p := AbcdParam.ntp (H+1)
  let past := history (mode.param p) φ ξ R (1-ρ) (mode.finite p) z s
  let w := fun e : Edge H d n => (n : ℝ) ^ p.a e.layer * past (Fin.last s) e
  let u := rawUpdate p φ ξ R s past
  let ν := fun l => mode.divisor l
    (Real.sqrt (layerSum (fun e => u e ^ 2) l) / (n : ℝ) ^ mode.exponent p l)
    (Real.sqrt (layerSum (fun e => w e ^ 2) l) / (n : ℝ) ^ mode.exponent p l)
  (u, fun l => (ν l)⁻¹)

/-- Insert the first m prescribed updates into the baseline at target time t. -/
private def ntSlice (ρ η : ℝ) {n : ℕ} (z : Draw H d n) (U : ℕ → Weights H d n)
    (γ : ℕ → Layer H → ℝ) (t m : ℕ) : Weights H d n := fun e =>
  let p := AbcdParam.ntp (H+1)
  ρ ^ t * initial p z e - η * (n : ℝ) ^ (-(p.a e.layer + p.c e.layer)) *
    ∑ u : Fin m, ρ ^ (t-1-u.val) * γ u.val e.layer * U u.val e

/-- Repeated snocs retain the physical weights from the indicated step. -/
private lemma nt_history_entry (p : AbcdParam (H+1)) (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (R : Routine H B) (lamw : ℝ) (ν : Divisor H d) {n : ℕ} (z : Draw H d n)
    (t : ℕ) (u : Fin (t+1)) :
    history p φ ξ R lamw ν z t u = trained p φ ξ R lamw ν u.val z := by
  induction t with
  | zero =>
    have hu : u = 0 := Fin.eq_zero u
    subst u
    rfl
  | succ t ih =>
    refine Fin.lastCases ?_ (fun j => ?_) u
    · rfl
    · simpa only [history, Fin.snoc_castSucc, Fin.val_castSucc] using ih j

/-- The diagonal slice unrolls the clipped execution, including total division at early widths. -/
private lemma ntSlice_trained (mode : Rule H) (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (ρ : ℝ) (R : Routine H B) {n : ℕ} (hn : 0 < n) (z : Draw H d n) (t : ℕ) :
    let ctrl := ntControls mode φ ξ ρ R z
    let p := AbcdParam.ntp (H+1)
    ntSlice ρ R.η z (fun u => (ctrl u).1) (fun u => (ctrl u).2) t t =
      trained (mode.param p) φ ξ R (1-ρ) (mode.finite p) t z := by
  let p := AbcdParam.ntp (H+1)
  let ctrl := ntControls mode φ ξ ρ R z
  let W := fun t => trained (mode.param p) φ ξ R (1-ρ) (mode.finite p) t z
  change ntSlice ρ R.η z (fun u => (ctrl u).1) (fun u => (ctrl u).2) t t = W t
  induction t with
  | zero =>
    funext e
    simp [ntSlice, W, trained, history, initial, Rule.param, p]
  | succ t ih =>
    funext e
    let l := e.layer
    let k := (n : ℝ) ^ (-(p.a l + p.c l))
    let term (s : ℕ) := (ctrl s).2 l * (ctrl s).1 e
    have hsum :
        (∑ u : Fin (t+1), ρ ^ (t-u.val) * term u.val) =
          ρ * (∑ u : Fin t, ρ ^ (t-1-u.val) * term u.val) + term t := by
      rw [Fin.sum_univ_castSucc]
      simp only [Fin.val_last, Nat.sub_self, pow_zero, one_mul, Finset.mul_sum]
      apply congrArg (· + term t)
      refine Finset.sum_congr rfl fun u _ => ?_
      have he : t-u.val = (t-1-u.val)+1 := by
        have := u.isLt
        omega
      change ρ ^ (t-u.val) * term u.val = _
      rw [he, pow_succ]
      ring
    have hslice : ntSlice ρ R.η z (fun u => (ctrl u).1) (fun u => (ctrl u).2) (t+1) (t+1) e =
        ρ * W t e - R.η * k * term t := by
      rw [← ih]
      change ρ ^ (t+1) * initial p z e - R.η * k *
          (∑ u : Fin (t+1), ρ ^ (t-u.val) * (ctrl u.val).2 l * (ctrl u.val).1 e) =
        ρ * (ρ ^ t * initial p z e - R.η * k *
          ∑ u : Fin t, ρ ^ (t-1-u.val) * (ctrl u.val).2 l * (ctrl u.val).1 e) -
          R.η * k * term t
      simp only [mul_assoc] at hsum ⊢
      rw [show (∑ u : Fin (t+1), ρ ^ (t-u.val) * ((ctrl u.val).2 l * (ctrl u.val).1 e)) =
        ρ * (∑ u : Fin t, ρ ^ (t-1-u.val) * ((ctrl u.val).2 l * (ctrl u.val).1 e)) +
          term t from hsum, pow_succ]
      ring
    let u := (ctrl t).1
    let w : Weights H d n := fun b => (n : ℝ) ^ p.a b.layer * W t b
    let scale := (n : ℝ) ^ mode.exponent p l
    let ν := mode.divisor l (Real.sqrt (layerSum (fun b => u b ^ 2) l) / scale)
      (Real.sqrt (layerSum (fun b => w b ^ 2) l) / scale)
    have hstep := effective_step mode p l n hn ν
    rw [hslice]
    simp only [W, trained, history, Fin.snoc_last]
    change ρ * W t e - R.η * k * (ν⁻¹ * u e) =
      (1-(1-ρ)) * W t e - R.η * (n : ℝ) ^ (-((mode.param p).a l + (mode.param p).c l)) *
        u e / (scale * ν)
    have h := congrArg (fun x : ℝ => R.η * u e * x) hstep
    simp only [div_eq_mul_inv] at h ⊢
    change R.η * u e * ((n : ℝ) ^ (-((mode.param p).a l + (mode.param p).c l)) *
        (scale * ν)⁻¹) = R.η * u e * (k * ν⁻¹) at h
    linear_combination h

/-- Appending one source update changes a target slice in a single prescribed direction. -/
private lemma ntSlice_succ (ρ η : ℝ) {n : ℕ} (z : Draw H d n) (U : ℕ → Weights H d n)
    (γ : ℕ → Layer H → ℝ) (t m : ℕ) :
    let p := AbcdParam.ntp (H+1)
    ntSlice ρ η z U γ t (m+1) = fun e => ntSlice ρ η z U γ t m e -
      η * (n : ℝ) ^ (-(p.a e.layer + p.c e.layer)) *
        (ρ ^ (t-1-m) * γ m e.layer) * U m e := by
  funext e
  simp only [ntSlice, Fin.sum_univ_castSucc, Fin.val_castSucc, Fin.val_last]
  ring

/-- Earlier predictions are independent of how many later snocs have been appended. -/
private lemma ntHistory_entry (mode : Rule H) (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (ρ : ℝ) (R : Routine H B) (g : SiteValues T B) (t : ℕ) (ht : t ≤ T) (u : Fin (t+1)) :
    ntHistory mode φ ξ ρ R g t ht u =
      ntHistory mode φ ξ ρ R g u.val (by omega) (Fin.last u.val) := by
  induction t with
  | zero =>
    have hu : u = 0 := Fin.eq_zero u
    subst u
    rfl
  | succ t ih =>
    refine Fin.lastCases ?_ (fun j => ?_) u
    · rfl
    · simpa only [ntHistory, Fin.snoc_castSucc, Fin.val_castSucc] using
        ih (Nat.le_trans (Nat.le_succ t) ht) j

/-- Each mode takes the reciprocal only after selecting its normalized Frobenius reading. -/
private lemma nt_gain_limit (mode : Rule H) (p : AbcdParam (H+1)) (l : Layer H)
    (u w : ℕ → ℝ → ℝ) {r v : ℝ}
    (hu : Tendsto (fun n => u n (countExponent l)) atTop (𝓝 r))
    (hw : Tendsto (fun n => w n (countExponent l - p.b l)) atTop (𝓝 v))
    (hpos : 0 < mode.divisor l r v) :
    Tendsto (fun n => (mode.divisor l (u n (mode.exponent p l))
      (w n (mode.exponent p l)))⁻¹) atTop (𝓝 (mode.divisor l r v)⁻¹) := by
  refine Filter.Tendsto.inv₀ ?_ hpos.ne'
  cases mode with
  | unscaled => exact tendsto_const_nhds
  | update θ => exact (continuous_normDivisor θ l).continuousAt.tendsto.comp hu
  | current θ => exact (continuous_normDivisor θ l).continuousAt.tendsto.comp hw

/-- The optimizer can be probed with errors supplied independently of the network logits. -/
private def ntProbe (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B) {n : ℕ}
    (s : ℕ) (χ : Fin (s+1) → Rows B) (W : Fin (s+1) → Weights H d n) (e : Edge H d n) : ℝ :=
  let p := AbcdParam.ntp (H+1)
  R.Q e.layer s fun u => (n : ℝ) ^ (p.d e.layer - p.a e.layer) *
    ∑ a, χ u a * jacobian φ ξ (W u) a e

/-- Root mean square in the width units for one layer, retaining the input-coordinate sum. -/
private def ntNorm {n : ℕ} (w : Weights H d n) (l : Layer H) (b : ℝ) : ℝ :=
  Real.sqrt (layerSum (fun e => w e ^ 2) l) / (n : ℝ) ^ b

/-- Forward directional derivative of the preactivations in physical weight coordinates. -/
private def ntPreSlope {n : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (A D : Weights H d n) (a : Fin B) : ℕ → Rows n
  | 0 => fun i => ∑ j, D (.input i j) * ξ a j
  | k+1 => if hk : k < H then fun i => ∑ j,
      (D (.middle ⟨k, hk⟩ i j) * φ (preact φ ξ A k a j) +
      A (.middle ⟨k, hk⟩ i j) * (deriv φ (preact φ ξ A k a j) * ntPreSlope φ ξ A D a k j))
    else 0

/-- The physical readout pairs both its weight and its activation with their variations. -/
private def ntSlope {n : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (A D : Weights H d n) (a : Fin B) : ℝ :=
  ∑ j, (D (.output j) * φ (preact φ ξ A H a j) +
    A (.output j) * (deriv φ (preact φ ξ A H a j) * ntPreSlope φ ξ A D a H j))

/-- Differentiate the executed network along a line through all of its physical weights. -/
private lemma ntSlope_deriv {n : ℕ} (φ : ℝ → ℝ) (hφ : Differentiable ℝ φ)
    (ξ : Fin B → Fin d → ℝ) (A D : Weights H d n) (a : Fin B) (r : ℝ) :
    let W := fun t e => A e + t * D e
    HasDerivAt (fun t => logits φ ξ (W t) a) (ntSlope φ ξ (W r) D a) r := by
  let W (t : ℝ) (e : Edge H d n) := A e + t * D e
  have hW (e : Edge H d n) : HasDerivAt (fun t => W t e) (D e) r := by
    simpa only [W, id_eq, one_mul] using
      (((hasDerivAt_id r).mul_const (D e)).const_add (A e))
  have hp (k : ℕ) (i : Fin n) : HasDerivAt (fun t => preact φ ξ (W t) k a i)
      (ntPreSlope φ ξ (W r) D a k i) r := by
    induction k generalizing i with
    | zero =>
      simp only [preact, Ops.linear_apply, mul_one, ntPreSlope]
      exact HasDerivAt.fun_sum fun j _ => (hW (.input i j)).mul_const (ξ a j)
    | succ k ih =>
      by_cases hk : k < H
      · simp only [preact, dif_pos hk, Ops.linear_apply, mul_one, ntPreSlope]
        exact HasDerivAt.fun_sum fun j _ => (hW (.middle ⟨k, hk⟩ i j)).mul
          ((hφ (preact φ ξ (W r) k a j)).hasDerivAt.comp r (ih j))
      · simp only [preact, dif_neg hk, ntPreSlope, Pi.zero_apply]
        exact hasDerivAt_const r 0
  change HasDerivAt (fun t => logits φ ξ (W t) a) (ntSlope φ ξ (W r) D a) r
  simp only [logits, Ops.linear_apply, mul_one, ntSlope]
  exact HasDerivAt.fun_sum fun j _ => (hW (.output j)).mul
    ((hφ (preact φ ξ (W r) H a j)).hasDerivAt.comp r (hp H j))

/-- Discrete forward and reverse differentiation give the same layerwise pairing. -/
private lemma ntSlope_eq_pairing {n : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (A D : Weights H d n) (a : Fin B) :
    ntSlope φ ξ A D a = ∑ l : Layer H, layerSum (fun e => jacobian φ ξ A a e * D e) l := by
  let entry (e : Edge H d n) := jacobian φ ξ A a e * D e
  let part (k : ℕ) := ∑ i, sensitivity φ ξ A k a i * ntPreSlope φ ξ A D a k i
  let mid (k : Fin H) := ∑ i, ∑ j, entry (.middle k i j)
  have reverseStep (k : Fin H) (j : Fin n) : sensitivity φ ξ A k.val a j =
      (∑ i, sensitivity φ ξ A (k.val+1) a i * A (.middle k i j)) *
        deriv φ (preact φ ξ A k.val a j) := by
    let q := H - (k.val+1)
    have hk := k.isLt
    have hq : q < H := by
      dsimp [q]
      omega
    have hdepth : H-k.val = q+1 := by
      dsimp [q]
      omega
    have hnext : H-q = k.val+1 := by
      dsimp [q]
      omega
    have hidx : (⟨H-1-q, by omega⟩ : Fin H) = k := by
      apply Fin.ext
      change H-1-q = k.val
      dsimp [q]
      omega
    change upstream φ ξ A (H-k.val) a j * _ =
      (∑ i, (upstream φ ξ A q a i * deriv φ (preact φ ξ A (k.val+1) a i)) *
        A (.middle k i j)) * _
    rw [hdepth, upstream]
    simp only [dif_pos hq, Ops.linearT_apply, mul_one, hnext, hidx]
  have step (k : Fin H) : part (k.val+1) = part k.val + mid k := by
    let z (i j : Fin n) := sensitivity φ ξ A (k.val+1) a i * A (.middle k i j) *
      deriv φ (preact φ ξ A k.val a j) * ntPreSlope φ ξ A D a k.val j
    calc
      part (k.val+1) = ∑ i, ∑ j, (z i j + entry (.middle k i j)) := by
        refine Finset.sum_congr rfl fun i _ => ?_
        rw [ntPreSlope, dif_pos k.isLt, Finset.mul_sum]
        refine Finset.sum_congr rfl fun j _ => ?_
        dsimp only [z, entry, jacobian]
        ring
      _ = (∑ i, ∑ j, z i j) + mid k := by simp only [mid, Finset.sum_add_distrib]
      _ = (∑ j, ∑ i, z i j) + mid k := congrArg (· + mid k) Finset.sum_comm
      _ = part k.val + mid k := by
        apply congrArg (· + mid k)
        refine Finset.sum_congr rfl fun j _ => ?_
        rw [reverseStep k j]
        simp only [z, Finset.sum_mul]
  have hprefix (m : ℕ) (hm : m ≤ H) :
      part m = part 0 + ∑ k : Fin m, mid ⟨k.val, lt_of_lt_of_le k.isLt hm⟩ := by
    induction m with
    | zero => simp
    | succ m ih =>
      have he := step (⟨m, hm⟩ : Fin H)
      change part (m+1) = part m + mid ⟨m, hm⟩ at he
      rw [he, ih (Nat.le_trans (Nat.le_succ m) hm), Fin.sum_univ_castSucc]
      simp only [Fin.val_last, Fin.val_castSucc, add_assoc]
  have hfirst : part 0 = layerSum entry 0 := by
    rw [layerSum, dif_pos (show (0 : Layer H).val = 0 from rfl)]
    change (∑ i, sensitivity φ ξ A 0 a i * ∑ j, D (.input i j) * ξ a j) =
      ∑ i, ∑ j, sensitivity φ ξ A 0 a i * ξ a j * D (.input i j)
    simp only [Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
    ring
  have hmiddle (k : Fin H) : layerSum entry k.succ.castSucc = mid k := by
    have h0 : k.succ.castSucc.val ≠ 0 := by
      change k.val+1 ≠ 0
      omega
    have hk : k.succ.castSucc.val ≤ H := k.isLt
    simp only [layerSum, dif_neg h0, dif_pos hk, mid]
    rfl
  have hlast : layerSum entry (Fin.last (H+1)) = ∑ j, entry (.output j) := by
    have h0 : (Fin.last (H+1)).val ≠ 0 := by
      change H+1 ≠ 0
      omega
    have hk : ¬ (Fin.last (H+1)).val ≤ H := by
      change ¬ H+1 ≤ H
      omega
    rw [layerSum, dif_neg h0, dif_neg hk]
  calc
    ntSlope φ ξ A D a = part H + ∑ j, entry (.output j) := by
      unfold ntSlope part
      rw [← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun j _ => ?_
      simp only [entry, jacobian, sensitivity, Nat.sub_self, upstream]
      ring
    _ = ∑ l : Layer H, layerSum entry l := by
      rw [hprefix H le_rfl, hfirst, Fin.sum_univ_castSucc (fun l : Layer H => layerSum entry l),
        Fin.sum_univ_succ (fun l : Fin (H+1) => layerSum entry l.castSucc)]
      simp only [hlast, hmiddle]
      rfl

/-- A common event controlling every intermediate Jacobian controls the finite logit increment. -/
private lemma nt_increment_limit (φ : ℝ → ℝ) (hφ : Differentiable ℝ φ)
    (ξ : Fin B → Fin d → ℝ) (A D : (n : ℕ) → Weights H d n) (a : Fin B) {v : Layer H → ℝ}
    (h : ∀ θ : ℕ → ℝ, (∀ n, θ n ∈ Set.Ioo 0 1) → ∀ l, Tendsto (fun n =>
      layerSum (fun e => jacobian φ ξ (fun b => A n b + θ n * D n b) a e * D n e) l)
        atTop (𝓝 (v l))) :
    Tendsto (fun n => logits φ ξ (fun e => A n e + D n e) a - logits φ ξ (A n) a)
      atTop (𝓝 (∑ l, v l)) := by
  let f (n : ℕ) (t : ℝ) := logits φ ξ (fun e => A n e + t * D n e) a
  let f' (n : ℕ) (t : ℝ) := ntSlope φ ξ (fun e => A n e + t * D n e) (D n) a
  have hd (n : ℕ) (t : ℝ) : HasDerivAt (f n) (f' n t) t :=
    ntSlope_deriv φ hφ ξ (A n) (D n) a t
  have hm (n : ℕ) := exists_hasDerivAt_eq_slope (f n) (f' n) (zero_lt_one : (0 : ℝ) < 1)
    (continuous_iff_continuousAt.2 (fun t => (hd n t).continuousAt)).continuousOn
    (fun t _ => hd n t)
  choose θ hθ heq using hm
  apply (tendsto_finsetSum Finset.univ fun l _ => h θ hθ l).congr
  intro n
  change (∑ l, layerSum (fun e => jacobian φ ξ (fun b => A n b + θ n * D n b) a e * D n e) l) = _
  rw [← ntSlope_eq_pairing]
  simpa only [f, f', sub_zero, div_one, one_mul, zero_mul, add_zero] using heq n

/-- Pull a layerwise constant out of the actual finite edge sum. -/
private lemma nt_layer_factor {n : ℕ} (l : Layer H) (f v : Weights H d n) (c : ℝ)
    (h : ∀ e, e.layer = l → f e = c * v e) : layerSum f l = c * layerSum v l := by
  by_cases h₀ : l.val = 0
  · have he : (0 : Layer H) = l := Fin.ext h₀.symm
    simp only [layerSum, dif_pos h₀, Finset.mul_sum]
    exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => h (.input i j) he
  by_cases hm : l.val ≤ H
  · let k : Fin H := ⟨l.val-1, by omega⟩
    have he : k.succ.castSucc = l := by
      apply Fin.ext
      change l.val-1+1 = l.val
      omega
    simp only [layerSum, dif_neg h₀, dif_pos hm, Finset.mul_sum]
    exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => h (.middle k i j) he
  · have he : Fin.last (H+1) = l := by
      apply Fin.ext
      have := l.isLt
      change H+1 = l.val
      omega
    simp only [layerSum, dif_neg h₀, dif_neg hm, Finset.mul_sum]
    exact Finset.sum_congr rfl fun j _ => h (.output j) he

/-- NTP converts a physical directional derivative to the empirical tangent contraction. -/
private lemma nt_pair_scale {n : ℕ} (hn : 0 < n) (l : Layer H) (η : ℝ) (c : Layer H → ℝ)
    (J V : Weights H d n) :
    let p := AbcdParam.ntp (H+1)
    layerSum (fun e => J e * -(η * (n : ℝ) ^ (-(p.a e.layer + p.c e.layer)) *
          c e.layer * V e)) l =
      -η * (c l * (layerSum (fun e => (n : ℝ) ^ (p.d e.layer - p.a e.layer) * J e * V e) l /
        (n : ℝ) ^ (2 * countExponent l))) := by
  let p := AbcdParam.ntp (H+1)
  have hexp : p.c l + p.d l = 2 * countExponent l := by
    by_cases hl : l = Fin.last (H+1)
    · subst l
      norm_num [p, AbcdParam.ntp, AbcdParam.uniform, countExponent]
    · by_cases h₀ : l = 0
      · norm_num [p, AbcdParam.ntp, AbcdParam.uniform, countExponent, hl, h₀]
      · norm_num [p, AbcdParam.ntp, AbcdParam.uniform, countExponent, hl, h₀]
  have hpow : (n : ℝ) ^ (-(p.a l + p.c l)) =
      (n : ℝ) ^ (p.d l - p.a l) / (n : ℝ) ^ (2 * countExponent l) := by
    rw [← Real.rpow_sub (Nat.cast_pos.mpr hn)]
    congr 1
    linarith
  let K := -η * c l / (n : ℝ) ^ (2 * countExponent l)
  let v (e : Edge H d n) := (n : ℝ) ^ (p.d e.layer - p.a e.layer) * J e * V e
  let f (e : Edge H d n) := J e * -(η * (n : ℝ) ^ (-(p.a e.layer + p.c e.layer)) *
    c e.layer * V e)
  change layerSum f l = -η * (c l * (layerSum v l / _))
  have he (e : Edge H d n) (hl : e.layer = l) : f e = K * v e := by
    dsimp only [f, K, v]
    rw [hl, hpow]
    ring
  rw [nt_layer_factor l f v K he]
  dsimp only [K]
  ring

/-- Fixed signal energies converge on the supplied Gaussian draws. -/
private lemma nt_frozen_energy (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (ρ : ℝ)
    (R : Routine H B) (hs : Smooth φ R) (T s : ℕ) (χ : Fin (s+1) → Rows B) (l : Layer H)
    {S : Type*} [MeasurableSpace S] {μ : Measure S} (Z : (n : ℕ) → S → Draw H d n)
    (hZ : ∀ n, MeasurePreserving (Z n) μ (primitiveLaw H (d+1) n)) :
    ∀ᵐ ω ∂μ, Tendsto (fun n => layerSum (fun e =>
      response R.Q l s χ (baseTangent (T := T) φ ξ ρ (Z n ω) e) ^ 2) l /
        (n : ℝ) ^ (2 * countExponent l)) atTop
      (𝓝 (∫ v, response R.Q l s χ v ^ 2 ∂tangent H T φ ξ ρ l)) := by
  obtain ⟨A, hA, hket⟩ := tangent_norm_readout φ ξ ρ R hs s χ l T
  rw [← hket]
  filter_upwards [A.ae Z hZ] with ω hω
  apply hω.congr'
  filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
  exact hA n hn (Z n ω)

/-- Enumerate a single tensor, keeping the input dimension and both square-matrix indices. -/
private lemma nt_layer_entries {n : ℕ} (l : Layer H) :
    ∃ (I : Type) (_ : Fintype I) (e : I → Edge H d n), (∀ i, (e i).layer = l) ∧
      ∀ w, layerSum w l = ∑ i, w (e i) := by
  by_cases h₀ : l.val = 0
  · refine ⟨Fin n × Fin d, inferInstance, fun i => .input i.1 i.2,
      fun _ => Fin.ext h₀.symm, fun w => ?_⟩
    simp only [layerSum, dif_pos h₀, Fintype.sum_prod_type]
  by_cases hm : l.val ≤ H
  · let k : Fin H := ⟨l.val-1, by omega⟩
    refine ⟨Fin n × Fin n, inferInstance, fun i => .middle k i.1 i.2, ?_, fun w => ?_⟩
    · intro i
      apply Fin.ext
      change l.val - 1 + 1 = l.val
      omega
    · simp only [layerSum, dif_neg h₀, dif_pos hm, k, Fintype.sum_prod_type]
  · refine ⟨Fin n, inferInstance, Edge.output, ?_, fun w => ?_⟩
    · intro i
      apply Fin.ext
      have := l.isLt
      change H + 1 = l.val
      omega
    · simp only [layerSum, dif_neg h₀, dif_neg hm]

/-- In layer coordinates the normalized Frobenius reading is a Euclidean norm. -/
private lemma nt_norm_entries {n : ℕ} (l : Layer H) {I : Type} [Fintype I]
    (e : I → Edge H d n) (he : ∀ w, layerSum w l = ∑ i, w (e i))
    (w : Weights H d n) (b : ℝ) :
    ntNorm w l b = ‖(WithLp.toLp 2 (fun i => w (e i)) : EuclideanSpace ℝ I)‖ / (n : ℝ) ^ b := by
  simp only [ntNorm, he, EuclideanSpace.norm_eq, Real.norm_eq_abs, sq_abs,
    WithLp.ofLp_toLp]

/-- Size of a direction before multiplication by its NTP step scale. -/
private def ntBounded (U : (n : ℕ) → Weights H d n) : Prop :=
  ∀ l, ∃ C : ℝ, ∀ᶠ n in atTop, ntNorm (U n) l (countExponent l) ≤ C

/-- The displacement is a bounded direction in the physical update units of its own layer. -/
private def ntNear (A W : (n : ℕ) → Weights H d n) : Prop :=
  let p := AbcdParam.ntp (H+1)
  ∃ U : (n : ℕ) → Weights H d n, ntBounded U ∧ ∀ n e,
    W n e = A n e + (n : ℝ) ^ (-(p.a e.layer + p.c e.layer)) * U n e

/-- A bounded scalar multiple of another bounded direction stays in the same neighborhood. -/
private lemma nt_near_add {A W W' : (n : ℕ) → Weights H d n} (hW : ntNear A W)
    {V : (n : ℕ) → Weights H d n} (hV : ntBounded V) (c : ℕ → Layer H → ℝ)
    (hc : ∀ l, ∃ C : ℝ, ∀ᶠ n in atTop, |c n l| ≤ C)
    (hstep : ∀ n e, W' n e = W n e +
      (n : ℝ) ^ (-((AbcdParam.ntp (H+1)).a e.layer + (AbcdParam.ntp (H+1)).c e.layer)) *
        (c n e.layer * V n e)) : ntNear A W' := by
  obtain ⟨U, hU, h⟩ := hW
  refine ⟨fun n e => U n e + c n e.layer * V n e, ?_, fun n e => ?_⟩
  · intro l
    obtain ⟨u, hu⟩ := hU l
    obtain ⟨v, hv⟩ := hV l
    obtain ⟨k, hk⟩ := hc l
    refine ⟨u + |k| * v, ?_⟩
    filter_upwards [hu, hv, hk] with n hun hvn hkn
    obtain ⟨I, inst, e, hl, he⟩ := nt_layer_entries (d := d) (n := n) l
    let row (w : Weights H d n) : EuclideanSpace ℝ I := WithLp.toLp 2 (fun i => w (e i))
    have hr : row (fun b => U n b + c n b.layer * V n b) = row (U n) + c n l • row (V n) := by
      ext i
      change U n (e i) + c n (e i).layer * V n (e i) = U n (e i) + c n l * V n (e i)
      rw [hl]
    let b := countExponent l
    have hn := Real.rpow_nonneg (Nat.cast_nonneg n) b
    simp only [nt_norm_entries l e he] at hun hvn ⊢
    change ‖row (fun a => U n a + c n a.layer * V n a)‖ / (n : ℝ) ^ b ≤ _
    rw [hr]
    calc
      _ ≤ (‖row (U n)‖ + ‖c n l • row (V n)‖) / (n : ℝ) ^ b :=
        div_le_div_of_nonneg_right (norm_add_le _ _) hn
      _ = ‖row (U n)‖ / (n : ℝ) ^ b + |c n l| * (‖row (V n)‖ / (n : ℝ) ^ b) := by
        rw [norm_smul, Real.norm_eq_abs, add_div, mul_div_assoc]
      _ ≤ _ := add_le_add hun (mul_le_mul (hkn.trans (le_abs_self k)) hvn
        (div_nonneg (norm_nonneg _) hn) (abs_nonneg k))
  · rw [hstep, h]
    ring

/-- Every prefix of prescribed updates is near the decay-only tensor at its evaluation time. -/
private lemma nt_slice_near (ρ η : ℝ) (z : (n : ℕ) → Draw H d n)
    (U : (n : ℕ) → ℕ → Weights H d n) (γ : ℕ → ℕ → Layer H → ℝ) (t m : ℕ)
    (hU : ∀ u < m, ntBounded (fun n => U n u))
    (hγ : ∀ u < m, ∀ l, ∃ c : ℝ, Tendsto (fun n => γ n u l) atTop (𝓝 c)) :
    ntNear (fun n e => ρ ^ t * initial (AbcdParam.ntp (H+1)) (z n) e)
      (fun n => ntSlice ρ η (z n) (U n) (γ n) t m) := by
  induction m with
  | zero =>
    refine ⟨fun _ _ => 0, fun l => ⟨0, ?_⟩, fun n e => ?_⟩
    · exact Eventually.of_forall fun n => by simp [ntNorm, layerSum]
    · simp [ntSlice]
  | succ m ih =>
    have hp := ih (fun u hu => hU u (Nat.lt_succ_of_lt hu))
      (fun u hu => hγ u (Nat.lt_succ_of_lt hu))
    let k := -η * ρ ^ (t-1-m)
    apply nt_near_add hp (hU m (Nat.lt_succ_self m)) (fun n l => k * γ n m l)
    · intro l
      obtain ⟨c, hc⟩ := hγ m (Nat.lt_succ_self m) l
      have h := (hc.const_mul k).abs
      exact ⟨|k * c| + 1, (h.eventually_lt_const (by linarith : |k * c| < |k * c| + 1)).mono
        fun _ hn => hn.le⟩
    · intro n e
      rw [ntSlice_succ]
      dsimp only [k]
      ring

/-- Fourth-moment tails are summable for every Gaussian array with at least n entries. -/
private lemma nt_noise_mean {S : Type*} [MeasurableSpace S] {μ : Measure S}
    (m : ℕ → ℕ) (hm : ∀ n, n ≤ m n) (Y : (n : ℕ) → S → Rows (m n))
    (hY : ∀ n, MeasurePreserving (Y n) μ (Programs.stdPi (m n))) :
    ∀ᵐ ω ∂μ, Tendsto (fun n => (∑ i, Y n ω i ^ 2) / (m n : ℝ)) atTop (𝓝 1) := by
  let ν := gaussianReal 0 1
  have hsq : MemLp (fun x : ℝ => x ^ 2) 4 ν := by
    apply (integrable_norm_rpow_iff (f := fun x : ℝ => x ^ 2) (μ := ν) (p := 4)
      (by fun_prop) (by norm_num) (by norm_num)).1
    apply (Limits.integrable_abs_pow_gaussian 8 1).congr
    refine ae_of_all _ fun x => ?_
    change |x| ^ (8 : ℕ) = ‖x ^ (2 : ℕ)‖ ^ (4 : ENNReal).toReal
    rw [show (4 : ENNReal).toReal = ((4 : ℕ) : ℝ) by norm_num, Real.rpow_natCast,
      Real.norm_eq_abs, abs_pow, ← pow_mul]
  have hmean : ∫ x : ℝ, x ^ 2 ∂ν = 1 := Limits.gaussAvg_sq 1
  refine ProgramsAS.ae_tendsto_of_summable (μ := fun n => Programs.stdPi (m n))
    (X := fun n y => (∑ i, y i ^ 2) / (m n : ℝ)) ?_ μ Y
    (fun n => (hY n).measurable) (fun n => (hY n).map_eq)
  intro ε hε
  obtain ⟨C, hC, h⟩ := Rate.lln_pi_fourth_le ν hsq hε
  rw [hmean] at h
  apply Rate.invSq_summable (fun _ => prob_le_one)
  refine ⟨ENNReal.ofReal C, ENNReal.ofReal_ne_top, fun n hn => ?_⟩
  have hpos : 0 < n := hn
  have hmn : (n : ℝ) ≤ m n := by exact_mod_cast hm n
  refine (h (m n) (hpos.trans_le (hm n))).trans ?_
  rw [← Rate.ofReal_div_pow C hpos.ne' 2]
  apply ENNReal.ofReal_le_ofReal
  exact div_le_div_of_nonneg_left hC (by positivity) (pow_le_pow_left₀ (Nat.cast_nonneg n) hmn 2)

/-- The frozen trainable tensor has unit Gaussian energy per entry, including each input column. -/
private lemma nt_noise_norm {S : Type*} [MeasurableSpace S] {μ : Measure S}
    (Z : (n : ℕ) → S → Draw H d n)
    (hZ : ∀ n, MeasurePreserving (Z n) μ (primitiveLaw H (d+1) n)) :
    ∀ᵐ ω ∂μ, ∀ l : Layer H, Tendsto (fun n =>
      ntNorm (fun e => e.noise (Z n ω)) l (countExponent l)) atTop
        (𝓝 (if l.val = 0 then Real.sqrt d else 1)) := by
  classical
  have hcol (j : Fin (d+1)) := nt_noise_mean id (fun _ => le_rfl)
    (fun n ω i => (Z n ω).1 i j) (fun n =>
      (measurePreserving_pi (fun _ : Fin n => Programs.stdPi (d+1))
        (fun _ : Fin n => gaussianReal 0 1)
        (fun _ => measurePreserving_eval (fun _ : Fin (d+1) => gaussianReal 0 1) j)).comp
        (measurePreserving_fst.comp (hZ n)))
  have hsquare (k : Fin H) : ∀ᵐ ω ∂μ, Tendsto
      (fun n => (∑ i, ∑ j, (Z n ω).2 (k,i,j) ^ 2) / (n : ℝ)^2) atTop (𝓝 1) := by
    let e (n : ℕ) : Fin n × Fin n ≃ Fin (n*n) := finProdFinEquiv
    let idx (n : ℕ) (j : Fin (n*n)) : Programs.Idx H n := (k, (e n).symm j)
    let Y (n : ℕ) (ω : S) (j : Fin (n*n)) := (Z n ω).2 (idx n j)
    have hY (n : ℕ) : MeasurePreserving (Y n) μ (Programs.stdPi (n*n)) := by
      let f (w : Programs.Idx H n → ℝ) (j : Fin (n*n)) := w (idx n j)
      have hm (j : Fin (n*n)) : Measurable (fun w : Programs.Idx H n → ℝ => f w j) :=
        measurable_pi_apply _
      have hi : Function.Injective (idx n) := fun _ _ he =>
        (e n).symm.injective (congrArg Prod.snd he)
      have hI : iIndepFun (fun (i : Programs.Idx H n) (w : Programs.Idx H n → ℝ) => w i)
          (Programs.matsLaw H n) := iIndepFun_pi (X := fun _ => id) (fun _ => aemeasurable_id)
      have hf : MeasurePreserving f (Programs.matsLaw H n) (Programs.stdPi (n*n)) := by
        refine ⟨Measurable.of_eval hm, ?_⟩
        rw [(iIndepFun_iff_map_fun_eq_pi_map (fun j => (hm j).aemeasurable)).1 (hI.precomp hi)]
        unfold Programs.stdPi
        congr 1
        funext j
        exact (measurePreserving_eval (fun _ : Programs.Idx H n => gaussianReal 0 1) (idx n j)).map_eq
      exact hf.comp (measurePreserving_snd.comp (hZ n))
    filter_upwards [nt_noise_mean (fun n => n*n) (fun n => Nat.le_mul_self n) Y hY] with ω hw
    apply hw.congr fun n => ?_
    rw [← Equiv.sum_comp (e n), Fintype.sum_prod_type, Nat.cast_mul, pow_two (n : ℝ)]
    simp [Y, idx]
  filter_upwards [ae_all_iff.2 hcol, ae_all_iff.2 hsquare] with ω hvec hmat
  intro l
  by_cases h₀ : l.val = 0
  · have h := tendsto_finsetSum Finset.univ (fun j (_ : j ∈ (Finset.univ : Finset (Fin d))) =>
      hvec j.castSucc)
    have he : Tendsto (fun n => (∑ i, ∑ j : Fin d, (Z n ω).1 i j.castSucc ^ 2) / (n : ℝ))
        atTop (𝓝 (d : ℝ)) := by
      simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one] at h
      apply h.congr fun n => ?_
      rw [← Finset.sum_div, Finset.sum_comm]
      rfl
    rw [if_pos h₀]
    apply (Real.continuous_sqrt.continuousAt.tendsto.comp he).congr fun n => ?_
    have hc : countExponent l = 1/2 := if_pos (Or.inl h₀)
    simp only [Function.comp_apply, ntNorm, layerSum, dif_pos h₀, hc, Edge.noise,
      Real.sqrt_eq_rpow]
    rw [Real.div_rpow (by positivity) (Nat.cast_nonneg n)]
  by_cases hm : l.val ≤ H
  · let k : Fin H := ⟨l.val-1, by omega⟩
    have hl : l ≠ Fin.last (H+1) := fun he => by simpa [he] using hm
    have h := Real.continuous_sqrt.continuousAt.tendsto.comp (hmat k)
    rw [Real.sqrt_one] at h
    simp only [if_neg h₀]
    apply h.congr fun n => ?_
    have hc : countExponent l = 1 := if_neg (fun h => h.elim h₀ hl)
    simp only [Function.comp_apply, ntNorm, layerSum, dif_neg h₀, dif_pos hm, hc, Real.rpow_one,
      Edge.noise, k, Real.sqrt_div' _ (sq_nonneg (n : ℝ)), Real.sqrt_sq (Nat.cast_nonneg n)]
  · have hl : l = Fin.last (H+1) := by
      apply Fin.ext
      have := l.isLt
      change l.val = H+1
      omega
    have h := Real.continuous_sqrt.continuousAt.tendsto.comp (hvec (Fin.last d))
    rw [Real.sqrt_one] at h
    simp only [if_neg h₀]
    apply h.congr fun n => ?_
    have hc : countExponent l = 1/2 := if_pos (Or.inr hl)
    simp only [Function.comp_apply, id_eq, ntNorm, layerSum, dif_neg h₀, dif_neg hm, hc,
      Edge.noise, Real.sqrt_eq_rpow]
    rw [Real.div_rpow (by positivity) (Nat.cast_nonneg n)]

/-- The reverse triangle inequality bounds the current-norm error by a vanishing trainable step. -/
private lemma nt_near_current (ρ : ℝ) (t : ℕ) (z : (n : ℕ) → Draw H d n)
    (W : (n : ℕ) → Weights H d n)
    (hW : ntNear (fun n e => ρ ^ t * initial (AbcdParam.ntp (H+1)) (z n) e) W)
    (l : Layer H) {v : ℝ}
    (hv : Tendsto (fun n => ntNorm (fun e => e.noise (z n)) l (countExponent l)) atTop (𝓝 v)) :
    let p := AbcdParam.ntp (H+1)
    Tendsto (fun n : ℕ => ntNorm (fun e => (n : ℝ) ^ p.a e.layer * W n e)
      l (countExponent l - p.b l)) atTop (𝓝 (|ρ| ^ t * v)) := by
  let p := AbcdParam.ntp (H+1)
  have hbc : p.b l = 0 ∧ 0 < p.c l := by
    by_cases hl : l = Fin.last (H+1)
    · subst l
      norm_num [p, AbcdParam.ntp, AbcdParam.uniform]
    · by_cases h₀ : l = 0 <;> norm_num [p, AbcdParam.ntp, AbcdParam.uniform, hl, h₀]
  obtain ⟨U, hU, heq⟩ := hW
  obtain ⟨C, hC⟩ := hU l
  let b := countExponent l
  let w (n : ℕ) (e : Edge H d n) := (n : ℝ) ^ p.a e.layer * W n e
  let base (n : ℕ) := |ρ| ^ t * ntNorm (fun e => e.noise (z n)) l b
  have hr : Tendsto (fun n : ℕ => (n : ℝ) ^ (-p.c l)) atTop (𝓝 0) :=
    (tendsto_rpow_neg_atTop hbc.2).comp tendsto_natCast_atTop_atTop
  have hb := hv.const_mul (|ρ| ^ t)
  have herr : Tendsto (fun n => ntNorm (w n) l b - base n) atTop (𝓝 0) := by
    apply squeeze_zero_norm' _ (show Tendsto (fun n : ℕ => (n : ℝ) ^ (-p.c l) * C) atTop (𝓝 0) by
      simpa only [zero_mul] using hr.mul_const C)
    filter_upwards [eventually_gt_atTop (0 : ℕ), hC] with n hn hUn
    obtain ⟨I, inst, e, hl, he⟩ := nt_layer_entries (d := d) (n := n) l
    let row (f : Weights H d n) : EuclideanSpace ℝ I := WithLp.toLp 2 (fun i => f (e i))
    let g : Weights H d n := fun a => a.noise (z n)
    let a := ρ ^ t • row g
    let k := (n : ℝ) ^ (-p.c l)
    have hp : (0 : ℝ) < n := Nat.cast_pos.mpr hn
    have hrow : row (w n) = a + k • row (U n) := by
      ext i
      change (n : ℝ) ^ p.a (e i).layer * W n (e i) =
        ρ ^ t * g (e i) + k * U n (e i)
      rw [heq]
      have hb0 : (AbcdParam.ntp (H+1)).b l = 0 := hbc.1
      simp only [initial, hl, hb0, add_zero, g, k, mul_add]
      have h1 : (n : ℝ) ^ p.a l * (n : ℝ) ^ (-p.a l) = 1 := by
        rw [← Real.rpow_add hp, add_neg_cancel, Real.rpow_zero]
      have h2 : (n : ℝ) ^ p.a l * (n : ℝ) ^ (-(p.a l + p.c l)) = k := by
        rw [← Real.rpow_add hp, show p.a l + -(p.a l + p.c l) = -p.c l by ring]
      linear_combination (ρ ^ t * (e i).noise (z n)) * h1 + U n (e i) * h2
    have hk : 0 ≤ k := Real.rpow_nonneg hp.le _
    have ha : ‖a‖ = |ρ| ^ t * ‖row g‖ := by
      rw [show a = ρ ^ t • row g from rfl, norm_smul, Real.norm_eq_abs, abs_pow]
    have hdelta := abs_norm_sub_norm_le (a + k • row (U n)) a
    rw [add_sub_cancel_left, norm_smul k (row (U n)), Real.norm_eq_abs k, abs_of_nonneg hk] at hdelta
    rw [nt_norm_entries l e he] at hUn
    simp only [base, nt_norm_entries l e he, Real.norm_eq_abs]
    change |‖row (w n)‖ / (n : ℝ)^b - |ρ|^t * (‖row g‖ / (n : ℝ)^b)| ≤ k * C
    rw [← mul_div_assoc, ← ha, ← sub_div, abs_div, abs_of_nonneg (Real.rpow_nonneg hp.le b), hrow]
    exact (div_le_div_of_nonneg_right hdelta (Real.rpow_nonneg hp.le b)).trans
      (by
        rw [mul_div_assoc]
        exact mul_le_mul_of_nonneg_left hUn hk)
  change Tendsto (fun n => ntNorm (w n) l (countExponent l - p.b l)) atTop _
  rw [hbc.1, sub_zero]
  have h : Tendsto (fun n => (ntNorm (w n) l b - base n) + base n) atTop
      (𝓝 (0 + |ρ| ^ t * v)) := herr.add hb
  simpa only [zero_add, sub_add_cancel] using h

/-- A diagonal choice from a countable dense graph realizes each population value along nearby signals. -/
private lemma nt_graph_trace {E S : Type*} [NormedAddCommGroup E] [SecondCountableTopology E]
    [MeasurableSpace S] {μ : Measure S} (f : ℕ → S → E → ℝ) (g : E → ℝ)
    (hf : ∀ x, ∀ᵐ ω ∂μ, Tendsto (fun n => f n ω x) atTop (𝓝 (g x))) :
    ∀ᵐ ω ∂μ, ∀ x, ∃ y : ℕ → E, Tendsto y atTop (𝓝 x) ∧
      Tendsto (fun n => f n ω (y n)) atTop (𝓝 (g x)) := by
  classical
  let G := Set.range (fun x : E => (x, g x))
  letI : Nonempty G := ⟨⟨(0, g 0), ⟨0, rfl⟩⟩⟩
  obtain ⟨q, hq⟩ := TopologicalSpace.exists_dense_seq G
  have hgraph (j : ℕ) : g (q j).val.1 = (q j).val.2 := by
    obtain ⟨v, hv⟩ := (q j).property
    exact (congrArg g (congrArg Prod.fst hv)).symm.trans (congrArg Prod.snd hv)
  filter_upwards [ae_all_iff.2 (fun j => hf (q j).val.1)] with ω hω
  intro x
  let r (k : ℕ) := 1 / ((k : ℝ) + 1)
  have hr (k : ℕ) : 0 < r k := by
    dsimp [r]
    positivity
  let p : G := ⟨(x, g x), ⟨x, rfl⟩⟩
  have hclose (k : ℕ) := hq.mem_nhds (Metric.ball_mem_nhds p (hr k))
  choose j hj using hclose
  have hx (k : ℕ) : max (dist (q (j k)).val.1 x) (dist (q (j k)).val.2 (g x)) < r k := hj k
  have hev (k : ℕ) := Metric.tendsto_atTop.1 (hω (j k)) (r k) (hr k)
  choose N hN using hev
  let k (n : ℕ) := Nat.findGreatest (fun i => N i ≤ n) n
  have hk : Tendsto k atTop atTop := by
    refine tendsto_atTop.2 fun i => ?_
    filter_upwards [eventually_ge_atTop (max i (N i))] with n hn
    exact Nat.le_findGreatest ((le_max_left _ _).trans hn) ((le_max_right _ _).trans hn)
  have hrk : Tendsto (fun n => r (k n)) atTop (𝓝 0) :=
    tendsto_one_div_add_atTop_nhds_zero_nat.comp hk
  refine ⟨fun n => (q (j (k n))).val.1, Metric.tendsto_nhds.2 ?_, Metric.tendsto_nhds.2 ?_⟩
  · intro ε hε
    filter_upwards [hrk.eventually_lt_const hε] with n hn
    exact ((max_lt_iff.mp (hx (k n))).1).trans hn
  · intro ε hε
    filter_upwards [hrk.eventually_lt_const (half_pos hε), eventually_ge_atTop (N 0)] with n hn hn₀
    have ht : N (k n) ≤ n := Nat.findGreatest_spec (P := fun i => N i ≤ n) (Nat.zero_le n) hn₀
    have hval := hN (k n) n ht
    rw [hgraph] at hval
    exact (dist_triangle _ (q (j (k n))).val.2 _).trans_lt (by
      linarith only [hval, (max_lt_iff.mp (hx (k n))).2, hn])

/-- The full scaled Jacobian keeps all time and data coordinates of one edge together. -/
private def ntField {n : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (A : Fin (T+1) → Weights H d n) (e : Edge H d n) (i : Site T B) : ℝ :=
  let p := AbcdParam.ntp (H+1)
  (n : ℝ) ^ (p.d e.layer - p.a e.layer) * jacobian φ ξ (A i.1) i.2 e

/-- Entry average in TP units, with total mass d on the input layer. -/
private def ntAvg {n : ℕ} (l : Layer H) (w : Weights H d n) : ℝ :=
  layerSum w l / (n : ℝ) ^ (2 * countExponent l)

/-- One neuron contributes its feature or its sensitivity in optimizer units. -/
private def ntPassValue {n : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (W : Weights H d n) (back : Bool) (k : Fin (H+1)) (a : Fin B) (j : Fin n) : ℝ :=
  if back then (n : ℝ) ^ (1/2 : ℝ) * sensitivity φ ξ W k.val a j
  else φ (preact φ ξ W k.val a j)

/-- Keep every time and data coordinate of the same neuron together. -/
private abbrev ntPassRow {n : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (W : Fin (T+1) → Weights H d n) (back : Bool) (k : Fin (H+1))
    (j : Fin n) (i : Site T B) := ntPassValue φ ξ (W i.1) back k i.2 j

/-- The supremum controls PL multipliers and the row sum counts each perturbation once. -/
private structure ntRowBound {n : ℕ} (x y : Fin n → SiteValues T B) (K : ℝ) : Prop where
  left : ∀ j, ‖x j‖ ≤ K
  right : ∀ j, ‖y j‖ ≤ K
  gap : (∑ j, ‖x j - y j‖) ≤ Real.sqrt n * K

/-- In physical coordinates only the input tensor can move by an order-one Frobenius norm. -/
private lemma nt_near_frobenius {W A : (n : ℕ) → Weights H d n} (h : ntNear W A)
    (l : Layer H) : ∃ C : ℝ, ∀ᶠ n in atTop,
      Real.sqrt (layerSum (fun e => (A n e - W n e)^2) l) ≤
        (n : ℝ) ^ (if l.val = 0 then (0 : ℝ) else -(1/2)) * C := by
  let p := AbcdParam.ntp (H+1)
  obtain ⟨U, hU, hstep⟩ := h
  obtain ⟨C, hC⟩ := hU l
  refine ⟨C, ?_⟩
  filter_upwards [hC, eventually_gt_atTop (0 : ℕ)] with n hu hn
  have hn' : 0 < (n : ℝ) := Nat.cast_pos.mpr hn
  let s := (n : ℝ) ^ (-(p.a l + p.c l))
  have hs : 0 ≤ s := Real.rpow_nonneg hn'.le _
  obtain ⟨I, inst, e, hl, he⟩ := nt_layer_entries (d := d) (n := n) l
  have hentry (j : I) : A n (e j) - W n (e j) = s * U n (e j) := by
    rw [hstep, hl, add_sub_cancel_left]
  have hexp : -(p.a l + p.c l) + countExponent l =
      (if l.val = 0 then (0 : ℝ) else -(1/2)) := by
    by_cases hlast : l = Fin.last (H+1)
    · subst l
      norm_num [p, AbcdParam.ntp, AbcdParam.uniform, countExponent, Fin.val_last]
    · by_cases h0 : l.val = 0
      · have hl0 : l = 0 := Fin.ext (by simpa using h0)
        norm_num [p, AbcdParam.ntp, AbcdParam.uniform, countExponent, h0, hl0, hlast]
      · have hl0 : l ≠ 0 := fun h => h0 (by simp [h])
        norm_num [p, AbcdParam.ntp, AbcdParam.uniform, countExponent, h0, hl0, hlast]
  change Real.sqrt (layerSum (fun a => U n a ^ 2) l) / (n : ℝ) ^ countExponent l ≤ C at hu
  rw [he] at hu
  rw [he]
  simp only [hentry, mul_pow, ← Finset.mul_sum, Real.sqrt_mul (sq_nonneg s), Real.sqrt_sq hs]
  calc
    _ ≤ s * (C * (n : ℝ) ^ countExponent l) :=
      mul_le_mul_of_nonneg_left ((div_le_iff₀ (Real.rpow_pos_of_pos hn' _)).mp hu) hs
    _ = (s * (n : ℝ) ^ countExponent l) * C := by ring
    _ = _ := by
      dsimp only [s]
      rw [← Real.rpow_add hn', hexp]

section

open private WidthBound RowError RowClose rowClose_of_gap rowClose_map activation_pl
  frozen_width_bounds fieldRows fieldSlot from TensorEngine.Proofs.TP4bLimits.NT.Limit

/-- A common weight multiplier can be absorbed into the input and each activation. -/
private lemma nt_rescaled_passes {n : ℕ} (φ : ℝ → ℝ) (hd : Differentiable ℝ φ)
    (ξ : Fin B → Fin d → ℝ) (P : Weights H d n) (c : ℝ) (a : Fin B) :
    let F := fun e => c * P e
    let ψ := fun v => c * φ v
    let ζ := fun b j => c * ξ b j
    (∀ r i, preact φ ξ F r a i = preact ψ ζ P r a i) ∧
      ∀ r i, upstream φ ξ F r a i = c * upstream ψ ζ P r a i := by
  intro F ψ ζ
  have hpre (r : ℕ) (i : Fin n) : preact φ ξ F r a i = preact ψ ζ P r a i := by
    induction r generalizing i with
    | zero =>
      simp only [preact, Ops.linear_apply, mul_one, F, ζ]
      exact Finset.sum_congr rfl fun j _ => by ring
    | succ r ih =>
      by_cases hr : r < H
      · simp only [preact, dif_pos hr, Ops.linear_apply, mul_one]
        refine Finset.sum_congr rfl fun j _ => ?_
        rw [ih j]
        dsimp only [F, ψ]
        ring
      · simp only [preact, dif_neg hr]
  refine ⟨hpre, ?_⟩
  have hψ (v : ℝ) : deriv ψ v = c * deriv φ v := ((hd v).hasDerivAt.const_mul c).deriv
  intro r i
  induction r generalizing i with
  | zero => rfl
  | succ r ih =>
    by_cases hr : r < H
    · simp only [upstream, dif_pos hr, Ops.linearT_apply, mul_one, Finset.mul_sum]
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [ih j, hpre, hψ]
      dsimp only [F]
      ring
    · simp only [upstream, dif_neg hr, Pi.zero_apply, mul_zero]

/-- The scaled Gaussian initialization bounds both ungated passes and every square matrix. -/
private lemma nt_frozen_pass_bounds (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (R : Routine H B) (hs : Smooth φ R) (c : ℝ) (a : Fin B) {S : Type*}
    [MeasurableSpace S] {μ : Measure S} (Z : (n : ℕ) → S → Draw H d n)
    (hZ : ∀ n, MeasurePreserving (Z n) μ (primitiveLaw H (d+1) n)) :
    ∀ᵐ ω ∂μ,
      let F := fun n e => c * initial (AbcdParam.ntp (H+1)) (Z n ω) e
      ∃ K V : WidthBound, (∀ (r : Fin (H+1)) n i, |preact φ ξ (F n) r.val a i| ≤ K n) ∧
        (∀ (r : Fin (H+1)) (n : ℕ) i, |Real.sqrt n * upstream φ ξ (F n) r.val a i| ≤ V n) ∧
        ∀ j : Fin H, ∀ᶠ n in atTop, Programs.Stab.OpNormLe (fun i b => F n (.middle j i b)) (|c| * 8) := by
  classical
  let ψ (v : ℝ) := c * φ v
  let ζ (b : Fin B) (j : Fin d) := c * ξ b j
  have hψ (v : ℝ) : deriv ψ v = c * deriv φ v := ((hs.diff v).hasDerivAt.const_mul c).deriv
  have hsψ : Smooth ψ R := ⟨fun v => ((hs.diff v).hasDerivAt.const_mul c).differentiableAt,
    by simpa only [hψ] using Blocks.PLx.const_mul c hs.derivative, hs.signals, hs.optimizer⟩
  filter_upwards [frozen_width_bounds ψ ζ R hsψ Z hZ] with ω hω
  obtain ⟨K, hK, hmat⟩ := hω
  let P (n : ℕ) := initial (AbcdParam.ntp (H+1)) (Z n ω)
  let F (n : ℕ) (e : Edge H d n) := c * P n e
  let U (W : (n : ℕ) → Weights H d n) (r n : ℕ) (i : Fin n) :=
    Real.sqrt n * upstream φ ξ (W n) r a i
  let V := WidthBound.mul (WidthBound.const |c|) K
  have href (r : Fin (H+1)) (n : ℕ) (i : Fin n) : |preact φ ξ (F n) r.val a i| ≤ K n := by
    have he : preact φ ξ (F n) r.val a i = preact ψ ζ (P n) r.val a i :=
      (nt_rescaled_passes φ hs.diff ξ (P n) c a).1 r.val i
    rw [he]
    simpa only [fieldRows, fieldSlot, Equiv.symm_apply_apply, Sum.elim_inl, one_pow, one_mul,
      Real.norm_eq_abs, P] using
      (norm_le_pi_norm (fieldRows (T := 0) ψ ζ 1 (Z n ω) i) (fieldSlot (.inl r) (0,a))).trans (hK n i)
  have uref (r : Fin (H+1)) (n : ℕ) (i : Fin n) : |U F r.val n i| ≤ V n := by
    have hb : |Real.sqrt n * upstream ψ ζ (P n) r.val a i| ≤ K n := by
      simpa only [fieldRows, fieldSlot, Equiv.symm_apply_apply, Sum.elim_inr, one_pow, one_mul,
        Real.norm_eq_abs, P] using
        (norm_le_pi_norm (fieldRows (T := 0) ψ ζ 1 (Z n ω) i) (fieldSlot (.inr r) (0,a))).trans (hK n i)
    have he : upstream φ ξ (F n) r.val a i = c * upstream ψ ζ (P n) r.val a i :=
      (nt_rescaled_passes φ hs.diff ξ (P n) c a).2 r.val i
    change |Real.sqrt n * upstream φ ξ (F n) r.val a i| ≤ V n
    rw [he, mul_left_comm, abs_mul]
    exact mul_le_mul (le_max_right _ _) hb (abs_nonneg _) (le_trans zero_le_one (le_max_left _ _))
  let M := |c| * 8
  have hop (j : Fin H) : ∀ᶠ n in atTop,
      Programs.Stab.OpNormLe (fun i b => F n (.middle j i b)) M := by
    have he : -((AbcdParam.ntp (H+1)).a j.succ.castSucc +
        (AbcdParam.ntp (H+1)).b j.succ.castSucc) = -(1/2 : ℝ) := by
      norm_num [AbcdParam.ntp, AbcdParam.uniform, Fin.castSucc_ne_last]
    filter_upwards [hmat, eventually_gt_atTop (0 : ℕ)] with n hm hn
    have hentry (i b : Fin n) : F n (.middle j i b) = c * ((Z n ω).2 (j,i,b) / Real.sqrt n) := by
      simp only [F, P, initial, Edge.layer, Edge.noise, he, Real.rpow_neg (Nat.cast_nonneg n),
        ← Real.sqrt_eq_rpow]
      ring
    simpa only [hentry, M] using DepthRay.opNormLe_smul hn c (hm j) (by norm_num)
  exact ⟨K, V, href, uref, hop⟩

/-- Cauchy–Schwarz bounds the action of the rectangular input perturbation and each square perturbation. -/
private lemma nt_frobenius_action {n m : ℕ} (D : Fin n → Fin m → ℝ) (x : Rows m) :
    ProgramsAS.l2 (fun i => ∑ j, D i j * x j) ≤
      Real.sqrt (∑ i, ∑ j, D i j ^ 2) * ProgramsAS.l2 x := by
  have hD : 0 ≤ ∑ i, ∑ j, D i j ^ 2 :=
    Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun j _ => sq_nonneg _
  simpa only [ProgramsAS.l2, Real.sqrt_mul hD] using Real.sqrt_le_sqrt (GrownMap.action_le D x)

/-- The Frobenius change costs its norm times the Euclidean size of the perturbed operand. -/
private lemma nt_close_matvec (A F : (n : ℕ) → Fin n → Fin n → ℝ)
    {x y : (n : ℕ) → Rows n} (hxy : RowClose x y) (K : WidthBound) {C M : ℝ}
    (hM : 0 ≤ M) (hop : ∀ᶠ n in atTop, Programs.Stab.OpNormLe (F n) M)
    (hD : ∀ᶠ n : ℕ in atTop, Real.sqrt n * Real.sqrt (∑ i, ∑ j, (A n i j - F n i j)^2) ≤ C)
    (href : ∀ n i, |∑ j, F n i j * y n j| ≤ K n) :
    RowClose (fun n i => ∑ j, A n i j * x n j) (fun n i => ∑ j, F n i j * y n j) := by
  obtain ⟨L, hL⟩ := hxy
  apply rowClose_of_gap K (WidthBound.mul (WidthBound.const (M+C)) L) (Eventually.of_forall href)
  filter_upwards [hop, hD, hL] with n hF hf hx
  let D (i j : Fin n) := A n i j - F n i j
  let u (i : Fin n) := ∑ j, F n i j * (x n - y n) j
  let v (i : Fin n) := ∑ j, D i j * x n j
  have he : (fun i => ∑ j, A n i j * x n j) - (fun i => ∑ j, F n i j * y n j) = u + v := by
    funext i
    simp only [u, v, D, Pi.sub_apply, Pi.add_apply, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun j _ => by ring
  rw [he]
  have hu : ProgramsAS.l2 u ≤ M * L n :=
    (ProgramsAS.l2_mulVec_le hM hF _).trans (mul_le_mul_of_nonneg_left (RowError.gap hx) hM)
  have hv := (nt_frobenius_action D (x n)).trans (mul_le_mul_of_nonneg_left
    (ProgramsAS.l2_le_of_abs_le (RowError.left hx)) (Real.sqrt_nonneg _))
  calc
    ProgramsAS.l2 (u + v) ≤ ProgramsAS.l2 u + ProgramsAS.l2 v := ProgramsAS.l2_add_le _ _
    _ ≤ M * L n + Real.sqrt (∑ i, ∑ j, D i j ^ 2) * (Real.sqrt n * L n) := add_le_add hu hv
    _ = (M + Real.sqrt n * Real.sqrt (∑ i, ∑ j, D i j ^ 2)) * L n := by ring
    _ ≤ max 1 (M+C) * L n := mul_le_mul_of_nonneg_right
      ((add_le_add (le_refl M) hf).trans (le_max_right _ _)) (zero_le_one.trans (WidthBound.one_le L n))

/-- Single-site Euclidean stability for a fixed-depth forward or reverse pass. -/
private lemma nt_single_pass_l2 (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (hd : Differentiable ℝ φ) (hd' : Blocks.PLx (fun x : Rows 1 => deriv φ (x 0)))
    (c : ℝ) (a : Fin B) (back : Bool) (k : Fin (H+1)) {S : Type*}
    [MeasurableSpace S] {μ : Measure S} (Z : (n : ℕ) → S → Draw H d n)
    (hZ : ∀ n, MeasurePreserving (Z n) μ (primitiveLaw H (d+1) n)) :
    ∀ᵐ ω ∂μ,
      let W := fun n e => c * initial (AbcdParam.ntp (H+1)) (Z n ω) e
      ∀ A : (n : ℕ) → Weights H d n, (∀ l : Layer H, ∃ C : ℝ, ∀ᶠ n in atTop,
        Real.sqrt (layerSum (fun e => (A n e - W n e)^2) l) ≤
          (n : ℝ) ^ (if l.val = 0 then (0 : ℝ) else -(1/2)) * C) →
        ∀ ε : ℝ, 0 < ε → ∀ᶠ n in atTop,
          let x := ntPassValue φ ξ (A n) back k a
          let y := ntPassValue φ ξ (W n) back k a
          (∀ j, |y j| ≤ (n : ℝ)^ε) ∧ ProgramsAS.l2 (x-y) ≤ (n : ℝ)^ε := by
  classical
  let R : Routine H B := ⟨0, fun _ _ _ => 0, fun _ _ _ => 0⟩
  have hs : Smooth φ R := ⟨hd, hd', fun _ _ => Blocks.PLx.const 0, fun _ _ => Blocks.PLx.const 0⟩
  filter_upwards [nt_frozen_pass_bounds φ ξ R hs c a Z hZ] with ω hω
  obtain ⟨K, V, href, uref, hop⟩ := hω
  let F (n : ℕ) (e : Edge H d n) := c * initial (AbcdParam.ntp (H+1)) (Z n ω) e
  let U (W : (n : ℕ) → Weights H d n) (r n : ℕ) (i : Fin n) :=
    Real.sqrt n * upstream φ ξ (W n) r a i
  have hM : 0 ≤ |c| * 8 := mul_nonneg (abs_nonneg _) (by norm_num)
  dsimp only
  intro A hA
  let Δ (n : ℕ) (e : Edge H d n) := A n e - F n e
  have hscaled (l : Layer H) (hl : l.val ≠ 0) : ∃ C : ℝ, ∀ᶠ n : ℕ in atTop,
      Real.sqrt n * Real.sqrt (layerSum (fun e => Δ n e ^ 2) l) ≤ C := by
    obtain ⟨C, hC⟩ := hA l
    refine ⟨C, ?_⟩
    filter_upwards [hC, eventually_gt_atTop (0 : ℕ)] with n hc hn
    have hr := Real.sqrt_pos.2 (Nat.cast_pos.mpr hn : 0 < (n : ℝ))
    rw [if_neg hl, Real.rpow_neg (Nat.cast_nonneg n), ← Real.sqrt_eq_rpow] at hc
    calc
      _ ≤ Real.sqrt n * ((Real.sqrt n)⁻¹ * C) := mul_le_mul_of_nonneg_left hc hr.le
      _ = C := by field_simp [hr.ne']
  have hmiddle (j : Fin H) : ∃ C : ℝ, ∀ᶠ n : ℕ in atTop,
      Real.sqrt n * Real.sqrt (∑ i, ∑ b, Δ n (.middle j i b)^2) ≤ C := by
    have h0 : j.succ.castSucc.val ≠ 0 := Nat.succ_ne_zero _
    obtain ⟨C, hC⟩ := hscaled j.succ.castSucc h0
    have hj : (j : ℕ) + 1 ≤ H := j.isLt
    refine ⟨C, ?_⟩
    simpa only [layerSum, Fin.val_castSucc, Fin.val_succ, Nat.add_one_ne_zero, ↓reduceDIte,
      dif_pos hj, Nat.add_sub_cancel, Fin.eta] using hC
  have closePre (r : ℕ) (hr : r ≤ H) :
      RowClose (fun n => preact φ ξ (A n) r a) (fun n => preact φ ξ (F n) r a) := by
    induction r with
    | zero =>
      obtain ⟨C, hC⟩ := hA 0
      apply rowClose_of_gap K (WidthBound.const (C * ProgramsAS.l2 (ξ a))) (Eventually.of_forall (href 0))
      filter_upwards [hC] with n hc
      have hf : Real.sqrt (∑ i, ∑ j, Δ n (.input i j)^2) ≤ C := by
        simpa only [layerSum, Fin.val_zero, dif_pos rfl, if_pos rfl, ↓reduceIte, Real.rpow_zero, one_mul, Δ,
          F] using hc
      have he : preact φ ξ (A n) 0 a - preact φ ξ (F n) 0 a =
          fun i => ∑ j, Δ n (.input i j) * ξ a j := by
        funext i
        simp only [preact, Ops.linear_apply, mul_one, Pi.sub_apply, Δ, sub_mul, Finset.sum_sub_distrib]
      change ProgramsAS.l2 (preact φ ξ (A n) 0 a - preact φ ξ (F n) 0 a) ≤ _
      rw [he]
      exact (nt_frobenius_action (fun i j => Δ n (.input i j)) (ξ a)).trans
        ((mul_le_mul_of_nonneg_right hf (ProgramsAS.l2_nonneg _)).trans (le_max_right _ _))
    | succ r ih =>
      let j : Fin H := ⟨r, hr⟩
      have hx := rowClose_map (fun v : Rows 1 => φ (v 0)) (activation_pl hs)
        (x := fun _ n => preact φ ξ (A n) r a) (y := fun _ n => preact φ ξ (F n) r a)
        (fun _ => ih (by omega))
      have step (W : (n : ℕ) → Weights H d n) : (fun n => preact φ ξ (W n) (r+1) a) =
          fun n i => ∑ b, W n (.middle j i b) * φ (preact φ ξ (W n) r a b) := by
        funext n i
        simp only [preact, dif_pos (show r < H from hr), Ops.linear_apply, mul_one, j]
      obtain ⟨C, hC⟩ := hmiddle j
      rw [step A, step F]
      exact nt_close_matvec (fun n i b => A n (.middle j i b)) (fun n i b => F n (.middle j i b))
        hx K hM (hop j) hC (fun n i => by
          rw [← congrFun (congrFun (step F) n) i]
          exact href ⟨r+1, by omega⟩ n i)
  have gate {v w h g : (n : ℕ) → Rows n} (hv : RowClose v w) (hh : RowClose h g) :
      RowClose (fun n i => v n i * deriv φ (h n i)) (fun n i => w n i * deriv φ (g n i)) := by
    let f := fun z : Rows 2 => z 0 * deriv φ (z 1)
    have hf : Blocks.PLx f := (Blocks.PLx.coord 0).mul (Blocks.PLx.comp_pl hd'
      (s := fun _ (z : Rows 2) => z 1) fun _ => Blocks.PLx.coord 1)
    apply rowClose_map f hf (x := ![v,h]) (y := ![w,g])
    intro b
    fin_cases b
    · exact hv
    · exact hh
  have closeUp (r : ℕ) (hr : r ≤ H) : RowClose (U A r) (U F r) := by
    induction r with
    | zero =>
      let l : Layer H := Fin.last (H+1)
      obtain ⟨C, hC⟩ := hscaled l (Nat.succ_ne_zero H)
      apply rowClose_of_gap V (WidthBound.const C) (Eventually.of_forall (uref 0))
      filter_upwards [hC] with n hc
      have he : U A 0 n - U F 0 n = fun i => Real.sqrt n * Δ n (.output i) := by
        funext i
        exact (mul_sub _ _ _).symm
      change ProgramsAS.l2 (U A 0 n - U F 0 n) ≤ _
      rw [he, ProgramsAS.l2_const_mul, abs_of_nonneg (Real.sqrt_nonneg _)]
      have hf : Real.sqrt n * ProgramsAS.l2 (fun i => Δ n (.output i)) ≤ C := by
        simpa only [l, layerSum, Fin.val_last, dif_neg (Nat.succ_ne_zero H),
          dif_neg (Nat.not_succ_le_self H), ProgramsAS.l2] using hc
      exact hf.trans (le_max_right _ _)
    | succ r ih =>
      let j : Fin H := ⟨H-1-r, by omega⟩
      let x (W : (n : ℕ) → Weights H d n) (n : ℕ) (i : Fin n) :=
        U W r n i * deriv φ (preact φ ξ (W n) (H-r) a i)
      have hx : RowClose (x A) (x F) := gate (ih (by omega)) (closePre (H-r) (Nat.sub_le _ _))
      have step (W : (n : ℕ) → Weights H d n) : U W (r+1) =
          fun n i => ∑ b, W n (.middle j b i) * x W n b := by
        funext n i
        simp only [U, upstream, dif_pos (show r < H from hr), Ops.linearT_apply, mul_one,
          Finset.mul_sum, j, x]
        exact Finset.sum_congr rfl fun b _ => by ring
      obtain ⟨C, hC⟩ := hmiddle j
      have htr : ∀ᶠ n : ℕ in atTop, Real.sqrt n * Real.sqrt (∑ i, ∑ b, Δ n (.middle j b i)^2) ≤ C := by
        filter_upwards [hC] with n hc
        rwa [Finset.sum_comm]
      rw [step A, step F]
      exact nt_close_matvec (fun n i b => A n (.middle j b i)) (fun n i b => F n (.middle j b i))
        hx V hM ((hop j).mono fun _ hj => Programs.Stab.opNormLe_transpose hj) htr (fun n i => by
          rw [← congrFun (congrFun (step F) n) i]
          exact uref ⟨r+1, by omega⟩ n i)
  have hk : k.val ≤ H := Nat.le_of_lt_succ k.isLt
  have hpass : RowClose (fun n => ntPassValue φ ξ (A n) back k a)
      (fun n => ntPassValue φ ξ (F n) back k a) := by
    cases back with
    | false =>
      exact rowClose_map (fun v : Rows 1 => φ (v 0)) (activation_pl hs)
        (x := fun _ n => preact φ ξ (A n) k.val a) (y := fun _ n => preact φ ξ (F n) k.val a)
        (fun _ => closePre k.val hk)
    | true =>
      have hv (W : (n : ℕ) → Weights H d n) : (fun n => ntPassValue φ ξ (W n) true k a) =
          fun n i => U W (H-k.val) n i * deriv φ (preact φ ξ (W n) k.val a i) := by
        funext n i
        simp only [ntPassValue, ↓reduceIte, ← Real.sqrt_eq_rpow, sensitivity, U, mul_assoc]
      rw [hv A, hv F]
      exact gate (closeUp (H-k.val) (Nat.sub_le _ _)) (closePre k.val hk)
  obtain ⟨L, hL⟩ := hpass
  intro ε hε
  filter_upwards [hL, WidthBound.small L ε hε] with n hn hsmall
  exact ⟨fun i => (RowError.right hn i).trans hsmall, (RowError.gap hn).trans hsmall⟩

end

/-- A finite number of single-site Euclidean errors controls the empirical sum of site sup norms. -/
private lemma nt_pack_row_bound {n : ℕ} (X Y : Fin n → SiteValues T B) {K L : ℝ}
    (hK : 0 ≤ K) (hL : ((Fintype.card (Site T B) : ℝ)+2)*K ≤ L)
    (hs : ∀ i : Site T B, (∀ j, |Y j i| ≤ K) ∧
      ProgramsAS.l2 (fun j => X j i - Y j i) ≤ K) : ntRowBound X Y L := by
  have hc : 0 ≤ (Fintype.card (Site T B) : ℝ) := Nat.cast_nonneg _
  have h₂ : K+K ≤ L := by nlinarith [mul_nonneg hc hK]
  have hY (j) : ‖Y j‖ ≤ K := (pi_norm_le_iff_of_nonneg hK).2 fun i => (hs i).1 j
  have hdiff (j) : ‖X j-Y j‖ ≤ K := (pi_norm_le_iff_of_nonneg hK).2 fun i =>
    (ProgramsAS.abs_le_l2 (fun r => X r i - Y r i) j).trans (hs i).2
  refine ⟨fun j => by linarith [norm_sub_norm_le (X j) (Y j), hY j, hdiff j],
    fun j => (hY j).trans (by linarith), ?_⟩
  let v (i : Site T B) (j : Fin n) := X j i - Y j i
  have hsum (i) : (∑ j, |v i j|) ≤ Real.sqrt n * K := by
    have hcs := Real.sum_mul_le_sqrt_mul_sqrt Finset.univ (fun _ : Fin n => (1 : ℝ))
      (fun j => |v i j|)
    simp only [one_mul, one_pow, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
      nsmul_eq_mul, mul_one, sq_abs] at hcs
    exact hcs.trans (mul_le_mul_of_nonneg_left (hs i).2 (Real.sqrt_nonneg _))
  calc
    _ ≤ ∑ j, ∑ i, |v i j| := by
      refine Finset.sum_le_sum fun j _ => (pi_norm_le_iff_of_nonneg (by positivity)).2 fun i => ?_
      exact Finset.single_le_sum (f := fun i => |v i j|) (fun r _ => abs_nonneg _) (Finset.mem_univ i)
    _ = ∑ i, ∑ j, |v i j| := Finset.sum_comm
    _ ≤ ∑ _i : Site T B, Real.sqrt n * K := Finset.sum_le_sum fun i _ => hsum i
    _ = Real.sqrt n * ((Fintype.card (Site T B) : ℝ)*K) := by
      simp only [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
      ring
    _ ≤ _ := mul_le_mul_of_nonneg_left (by nlinarith only [hK, hL]) (Real.sqrt_nonneg _)

/-- Forward features and scaled reverse sensitivities share a subpolynomial row bound. -/
private lemma nt_pass_row_bound (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (ρ : ℝ)
    (R : Routine H B) (hs : Smooth φ R) (T : ℕ) {S : Type*} [MeasurableSpace S] {μ : Measure S}
    (Z : (n : ℕ) → S → Draw H d n)
    (hZ : ∀ n, MeasurePreserving (Z n) μ (primitiveLaw H (d+1) n)) :
    ∀ᵐ ω ∂μ,
      let W := fun n (t : Fin (T+1)) e =>
        ρ ^ t.val * initial (AbcdParam.ntp (H+1)) (Z n ω) e
      ∀ A : (n : ℕ) → Fin (T+1) → Weights H d n,
        (∀ t, ntNear (fun n => W n t) (fun n => A n t)) → ∀ ε : ℝ, 0 < ε →
        ∀ᶠ n in atTop, ∀ back k, ntRowBound
          (ntPassRow φ ξ (A n) back k) (ntPassRow φ ξ (W n) back k) ((n : ℝ)^ε) := by
  have hall := ae_all_iff.2 fun i : Site T B => ae_all_iff.2 fun b : Bool =>
    ae_all_iff.2 fun k : Fin (H+1) =>
      nt_single_pass_l2 φ ξ hs.diff hs.derivative (ρ^i.1.val) i.2 b k Z hZ
  filter_upwards [hall] with ω hω
  dsimp only
  intro A hA ε hε
  let δ := ε/2
  have hδ : 0 < δ := half_pos hε
  have hsamp := Filter.eventually_all.2 fun i : Site T B =>
    Filter.eventually_all.2 fun b : Bool => Filter.eventually_all.2 fun k : Fin (H+1) =>
      hω i b k (fun n => A n i.1) (nt_near_frobenius (hA i.1)) δ hδ
  have ht := ((tendsto_rpow_atTop hδ).comp tendsto_natCast_atTop_atTop).eventually_ge_atTop
    ((Fintype.card (Site T B) : ℝ)+2)
  filter_upwards [hsamp, ht, eventually_gt_atTop (0 : ℕ)] with n hh hcard hn
  intro b k
  have hn' : 0 < (n : ℝ) := Nat.cast_pos.mpr hn
  refine nt_pack_row_bound (ntPassRow φ ξ (A n) b k) _ (Real.rpow_nonneg hn'.le δ) ?_
    (fun i => hh i b k)
  calc
    _ ≤ (n : ℝ)^δ * (n : ℝ)^δ := mul_le_mul_of_nonneg_right hcard (Real.rpow_nonneg hn'.le δ)
    _ = _ := by rw [← Real.rpow_add hn', show δ+δ = ε from add_halves ε]

/-- In each tensor the two factors use the actual row and column of the edge. -/
private lemma ntField_factors {n : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (W : Fin (T+1) → Weights H d n) (e : Edge H d n) :
    ntField φ ξ W e = match e with
      | .input i j => ntPassRow φ ξ W true 0 i * (fun a : Site T B => ξ a.2 j)
      | .middle k i j => ntPassRow φ ξ W true k.succ i * ntPassRow φ ξ W false k.castSucc j
      | .output j => ntPassRow φ ξ W false (Fin.last H) j := by
  let p := AbcdParam.ntp (H+1)
  have hidden (l : Layer H) (hl : l ≠ Fin.last (H+1)) : p.d l - p.a l = 1/2 := by
    by_cases h0 : l.val = 0 <;> norm_num [p, AbcdParam.ntp, AbcdParam.uniform, hl, h0]
  cases e with
  | input i j =>
    have h : (0 : Layer H) ≠ Fin.last (H+1) := by
      intro he
      have hval := congrArg Fin.val he
      change 0 = H+1 at hval
      omega
    funext a
    change (n : ℝ)^(p.d 0-p.a 0) * (_ * _) = ((n : ℝ)^(1/2 : ℝ) * _) * _
    rw [hidden 0 h]
    exact (mul_assoc _ _ _).symm
  | middle k i j =>
    have h : k.succ.castSucc ≠ Fin.last (H+1) := Fin.castSucc_ne_last _
    funext a
    let l := k.succ.castSucc
    change (n : ℝ)^(p.d l-p.a l) * (_ * _) = ((n : ℝ)^(1/2 : ℝ) * _) * _
    rw [hidden l h]
    exact (mul_assoc _ _ _).symm
  | output j =>
    funext a
    simp [ntField, Edge.layer, AbcdParam.ntp, AbcdParam.uniform, jacobian, ntPassRow, ntPassValue]

/-- A perturbation of a row product is the sum of one error in each factor. -/
private lemma nt_product_gap (x y u v : SiteValues T B) {K : ℝ}
    (hy : ‖y‖ ≤ K) (hu : ‖u‖ ≤ K) :
    ‖x*u - y*v‖ ≤ K * (‖x-y‖ + ‖u-v‖) := by
  have he : x*u - y*v = (x-y)*u + y*(u-v) := by ring
  calc
    ‖x*u - y*v‖ ≤ ‖(x-y)*u‖ + ‖y*(u-v)‖ := by
      rw [he]
      exact norm_add_le _ _
    _ ≤ ‖x-y‖ * K + K * ‖u-v‖ := add_le_add
      ((norm_mul_le _ _).trans (mul_le_mul_of_nonneg_left hu (norm_nonneg _)))
      ((norm_mul_le _ _).trans (mul_le_mul_of_nonneg_right hy (norm_nonneg _)))
    _ = _ := by ring

/-- The input sum, square outer product and readout each cost at most one inverse square root. -/
private lemma nt_field_average_bound {n : ℕ} (hn : 0 < n) (φ : ℝ → ℝ)
    (ξ : Fin B → Fin d → ℝ) (A W : Fin (T+1) → Weights H d n)
    (l : Layer H) (q : ℕ) {K : ℝ} (hK : 1 ≤ K) (hξ : ‖ξ‖ ≤ K)
    (hrow : ∀ b k, ntRowBound (ntPassRow φ ξ A b k) (ntPassRow φ ξ W b k) K) :
    ntAvg l (fun e => (1 + ‖ntField φ ξ A e‖ + ‖ntField φ ξ W e‖)^q *
        ‖ntField φ ξ A e - ntField φ ξ W e‖) ≤
      ((d : ℝ)+2) * 3^q * K^(2*q+2) / Real.sqrt n := by
  let X := ntPassRow φ ξ A
  let Y := ntPassRow φ ξ W
  let gap (b : Bool) (k : Fin (H+1)) (j : Fin n) := ‖X b k j - Y b k j‖
  let cost : Edge H d n → ℝ
    | .input i _ => gap true 0 i
    | .middle k i j => gap true k.succ i + gap false k.castSucc j
    | .output j => gap false (Fin.last H) j
  let C := (3*K^2)^q * K
  have hK₀ : 0 ≤ K := zero_le_one.trans hK
  have hC : 0 ≤ C := mul_nonneg (pow_nonneg (by positivity) _) hK₀
  have hK₂ : K ≤ K^2 := by simpa only [sq] using le_mul_of_one_le_right hK₀ hK
  have hdata (j : Fin d) : ‖fun a : Site T B => ξ a.2 j‖ ≤ K :=
    (pi_norm_le_iff_of_nonneg hK₀).2 fun a =>
      (norm_le_pi_norm (ξ a.2) j).trans ((norm_le_pi_norm ξ a.2).trans hξ)
  have hp {x y u v : SiteValues T B} (hx : ‖x‖ ≤ K) (hy : ‖y‖ ≤ K)
      (hu : ‖u‖ ≤ K) (hv : ‖v‖ ≤ K) :
      (1+‖x*u‖+‖y*v‖)^q * ‖x*u-y*v‖ ≤ C * (‖x-y‖+‖u-v‖) := by
    have hxu := (norm_mul_le x u).trans (mul_le_mul hx hu (norm_nonneg u) hK₀)
    have hyv := (norm_mul_le y v).trans (mul_le_mul hy hv (norm_nonneg v) hK₀)
    have hw : 1+‖x*u‖+‖y*v‖ ≤ 3*K^2 := by nlinarith [hK₂]
    simpa only [C, mul_assoc] using mul_le_mul
      (pow_le_pow_left₀ (by positivity) hw q) (nt_product_gap x y u v hy hu)
      (norm_nonneg _) (pow_nonneg (by positivity) _)
  have hentry (e : Edge H d n) :
      (1+‖ntField φ ξ A e‖+‖ntField φ ξ W e‖)^q * ‖ntField φ ξ A e-ntField φ ξ W e‖ ≤
        C * cost e := by
    simp only [ntField_factors]
    cases e with
    | input i j =>
      simpa only [cost, gap, X, Y, sub_self, norm_zero, add_zero] using
        hp ((hrow true 0).left i) ((hrow true 0).right i) (hdata j) (hdata j)
    | middle k i j =>
      exact hp ((hrow true k.succ).left i) ((hrow true k.succ).right i)
        ((hrow false k.castSucc).left j) ((hrow false k.castSucc).right j)
    | output j =>
      let k := Fin.last H
      have hw : 1+‖X false k j‖+‖Y false k j‖ ≤ 3*K^2 := by
        linarith [(hrow false k).left j, (hrow false k).right j]
      have hc : (3*K^2)^q ≤ C := le_mul_of_one_le_right (by positivity) hK
      exact mul_le_mul_of_nonneg_right ((pow_le_pow_left₀ (by positivity) hw q).trans hc)
        (norm_nonneg _)
  have hsum (b k) : (∑ j, gap b k j) ≤ Real.sqrt n * K := (hrow b k).gap
  have hnr : 0 < (n : ℝ) := Nat.cast_pos.mpr hn
  have hsqrt := Real.sq_sqrt hnr.le
  have hspos := Real.sqrt_pos.2 hnr
  have hcost : ntAvg l cost ≤ ((d : ℝ)+2) * K / Real.sqrt n := by
    by_cases h0 : l.val = 0
    · have hc : countExponent l = 1/2 := if_pos (Or.inl h0)
      simp only [ntAvg, layerSum, dif_pos h0, hc, cost,
        Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, ← Finset.mul_sum]
      rw [show 2 * (1/2 : ℝ) = 1 by norm_num, Real.rpow_one]
      apply (div_le_div_iff₀ hnr hspos).2
      calc
        _ ≤ ((d : ℝ) * (Real.sqrt n * K)) * Real.sqrt n :=
          mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left (hsum true 0) (by positivity)) hspos.le
        _ = (d : ℝ) * K * n := by linear_combination (d : ℝ)*K*hsqrt
        _ ≤ _ := by nlinarith [mul_nonneg hK₀ hnr.le]
    · by_cases hm : l.val ≤ H
      · let k : Fin H := ⟨l.val-1, by omega⟩
        have hl : l ≠ Fin.last (H+1) := by
          intro he
          rw [he] at hm
          change H+1 ≤ H at hm
          omega
        have hc : countExponent l = 1 := if_neg (not_or_intro h0 hl)
        simp only [ntAvg, layerSum, dif_neg h0, dif_pos hm, hc, mul_one, Real.rpow_two,
          cost, Finset.sum_add_distrib,
          Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, ← Finset.mul_sum]
        apply (div_le_div_iff₀ (sq_pos_of_pos hnr) hspos).2
        change ((n : ℝ) * (∑ i, gap true k.succ i) + n * (∑ j, gap false k.castSucc j)) *
          Real.sqrt n ≤ _
        calc
          _ ≤ ((n : ℝ)*(Real.sqrt n*K) + n*(Real.sqrt n*K))*Real.sqrt n :=
            mul_le_mul_of_nonneg_right (add_le_add
              (mul_le_mul_of_nonneg_left (hsum true k.succ) hnr.le)
              (mul_le_mul_of_nonneg_left (hsum false k.castSucc) hnr.le)) hspos.le
          _ = 2*K*(n : ℝ)^2 := by linear_combination 2*(n : ℝ)*K*hsqrt
          _ ≤ _ := by nlinarith [mul_nonneg (mul_nonneg (Nat.cast_nonneg d) hK₀) (sq_nonneg (n : ℝ))]
      · have hl : l = Fin.last (H+1) := by
          apply Fin.ext
          have := l.isLt
          change l.val = H+1
          omega
        have hc : countExponent l = 1/2 := if_pos (Or.inr hl)
        simp only [ntAvg, layerSum, dif_neg h0, dif_neg hm, hc, cost]
        rw [show 2 * (1/2 : ℝ) = 1 by norm_num, Real.rpow_one]
        apply (div_le_div_iff₀ hnr hspos).2
        calc
          _ ≤ (Real.sqrt n * K) * Real.sqrt n :=
            mul_le_mul_of_nonneg_right (hsum false (Fin.last H)) hspos.le
          _ = K * n := by linear_combination K*hsqrt
          _ ≤ _ := by nlinarith [mul_nonneg (mul_nonneg (Nat.cast_nonneg d) hK₀) hnr.le,
            mul_nonneg hK₀ hnr.le]
  obtain ⟨I, inst, e, _, he⟩ := nt_layer_entries (d := d) (n := n) l
  calc
    _ ≤ ntAvg l (fun a => C * cost a) := by
      simp only [ntAvg, he]
      exact div_le_div_of_nonneg_right (Finset.sum_le_sum fun j _ => hentry (e j))
        (Real.rpow_nonneg hnr.le _)
    _ = C * ntAvg l cost := by simp only [ntAvg, he, ← Finset.mul_sum, mul_div_assoc]
    _ ≤ C * (((d : ℝ)+2)*K/Real.sqrt n) := mul_le_mul_of_nonneg_left hcost hC
    _ = _ := by
      simp only [C, pow_add K (2*q) 2, pow_mul K 2 q, mul_pow]
      ring

/-- Polynomially weighted Jacobian errors vanish in the NTP neighborhood, on the given draws. -/
private lemma nt_jacobian_moment_gap (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (ρ : ℝ)
    (R : Routine H B) (hs : Smooth φ R) (T : ℕ) {S : Type*} [MeasurableSpace S] {μ : Measure S}
    (Z : (n : ℕ) → S → Draw H d n)
    (hZ : ∀ n, MeasurePreserving (Z n) μ (primitiveLaw H (d+1) n)) :
    ∀ᵐ ω ∂μ, ∀ A : (n : ℕ) → Fin (T+1) → Weights H d n,
      (∀ t, ntNear (fun n e => ρ ^ t.val * initial (AbcdParam.ntp (H+1)) (Z n ω) e)
        (fun n => A n t)) → ∀ l q,
      Tendsto (fun n => ntAvg l fun e =>
        let x := ntField φ ξ (A n) e
        let y := baseTangent (T := T) φ ξ ρ (Z n ω) e
        (1 + ‖x‖ + ‖y‖) ^ (q : ℕ) * ‖x-y‖) atTop (𝓝 0) := by
  filter_upwards [nt_pass_row_bound φ ξ ρ R hs T Z hZ] with ω hω
  intro A hA l q
  let W (n : ℕ) (t : Fin (T+1)) (e : Edge H d n) :=
    ρ ^ t.val * initial (AbcdParam.ntp (H+1)) (Z n ω) e
  let m := 2*q+2
  have hm : 0 < (m : ℝ) := by
    dsimp [m]
    positivity
  let ε := (1/4 : ℝ) / m
  have hε : 0 < ε := div_pos (by norm_num) hm
  have htop := (tendsto_rpow_atTop hε).comp tendsto_natCast_atTop_atTop
  let C := ((d : ℝ)+2) * 3^q
  have hz : Tendsto (fun n : ℕ => C * (n : ℝ)^(-(1/4 : ℝ))) atTop (𝓝 0) := by
    simpa only [mul_zero, Function.comp_apply] using
      (((tendsto_rpow_neg_atTop (show 0 < (1/4 : ℝ) by norm_num)).comp
        tendsto_natCast_atTop_atTop).const_mul C)
  apply squeeze_zero' _ _ hz
  · exact Eventually.of_forall fun n => by
      obtain ⟨I, inst, e, _, he⟩ := nt_layer_entries (d := d) (n := n) l
      simp only [ntAvg, he]
      positivity
  · filter_upwards [hω A hA ε hε, eventually_gt_atTop (0 : ℕ),
        htop.eventually_ge_atTop (max 1 ‖ξ‖)] with n hr hn hK
    have hn' : 0 < (n : ℝ) := Nat.cast_pos.mpr hn
    have hb := nt_field_average_bound hn φ ξ (A n) (W n) l q
      ((le_max_left _ _).trans hK) ((le_max_right _ _).trans hK) hr
    have hpow : ((n : ℝ)^ε)^m = (n : ℝ)^(1/4 : ℝ) := by
      rw [← Real.rpow_natCast, ← Real.rpow_mul hn'.le,
        show ε*(m : ℝ) = 1/4 from div_mul_cancel₀ (1/4 : ℝ) hm.ne']
    refine hb.trans_eq ?_
    change C * ((n : ℝ)^ε)^m / Real.sqrt n = _
    rw [hpow, Real.sqrt_eq_rpow, mul_div_assoc, ← Real.rpow_sub hn']
    norm_num

/-- Each polynomial envelope of the frozen Jacobian has an eventual bound on the original draws. -/
private lemma nt_frozen_moments (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (ρ : ℝ)
    (R : Routine H B) (hs : Smooth φ R) (T : ℕ) {S : Type*} [MeasurableSpace S] {μ : Measure S}
    (Z : (n : ℕ) → S → Draw H d n)
    (hZ : ∀ n, MeasurePreserving (Z n) μ (primitiveLaw H (d+1) n)) :
    ∀ᵐ ω ∂μ, ∀ l q, ∃ C : ℝ, ∀ᶠ n in atTop, ntAvg l (fun e =>
      (1 + ‖baseTangent (T := T) φ ξ ρ (Z n ω) e‖)^((q : ℕ)+1)) ≤ C := by
  apply ae_all_iff.2
  intro l
  apply ae_all_iff.2
  intro q
  let k : Fin ((T+1)*B) ≃ Site T B := finProdFinEquiv.symm
  let flatten : SiteValues T B →+ Rows ((T+1)*B) :=
    { toFun := fun v j => v (k j), map_zero' := rfl, map_add' := fun _ _ => rfl }
  have hn (v : SiteValues T B) : ‖flatten v‖ = ‖v‖ := by
    apply le_antisymm
    · exact (pi_norm_le_iff_of_nonneg (norm_nonneg v)).2 fun j => norm_le_pi_norm v (k j)
    · apply (pi_norm_le_iff_of_nonneg (norm_nonneg (flatten v))).2
      intro i
      have hi := norm_le_pi_norm (flatten v) (k.symm i)
      change ‖v (k (k.symm i))‖ ≤ _ at hi
      rwa [k.apply_symm_apply] at hi
  let F (v : SiteValues T B) := (1 + ‖flatten v‖)^(q+1)
  have hp : Limits.PLn (fun v : Rows ((T+1)*B) => (1+‖v‖)^(q+1)) _ q :=
    Limits.pseudoLipschitz_one_add_norm_pow q
  obtain ⟨A,hA⟩ := jacobian_readout φ ξ R hs ρ l F ⟨_, _, hp.comp_hom flatten (fun v => (hn v).le)⟩
  filter_upwards [A.ae Z hZ] with ω hω
  refine ⟨A.ket + 1, ?_⟩
  filter_upwards [eventually_gt_atTop (0 : ℕ), hω.eventually_lt_const (lt_add_one A.ket)] with n hn' h
  simpa only [hA n hn', F, hn, ntAvg] using h.le

/-- A slowly converging signal costs its error times an eventually bounded empirical moment. -/
private lemma nt_signal_moment_gap (l : Layer H) (X Y : (n : ℕ) → Edge H d n → SiteValues T B)
    (hY : ∀ q : ℕ, ∃ C : ℝ, ∀ᶠ n in atTop,
      ntAvg l (fun e => (1 + ‖Y n e‖)^(q+1)) ≤ C)
    (hXY : ∀ q : ℕ, Tendsto (fun n => ntAvg l fun e =>
      (1+‖X n e‖+‖Y n e‖)^q * ‖X n e-Y n e‖) atTop (𝓝 0))
    (q : ℕ) (δ : ℕ → ℝ) (hδ : Tendsto δ atTop (𝓝 0)) :
    Tendsto (fun n => ntAvg l fun e =>
      (1+‖X n e‖+‖Y n e‖)^q * (‖X n e-Y n e‖ + |δ n|)) atTop (𝓝 0) := by
  let w (n : ℕ) (e : Edge H d n) := (1+‖X n e‖+‖Y n e‖)^q
  let r (n : ℕ) (e : Edge H d n) := ‖X n e-Y n e‖
  obtain ⟨C, hC⟩ := hY q
  have hb : ∀ᶠ n in atTop, ntAvg l (w n) ≤ (2 : ℝ)^q * C + 1 := by
    filter_upwards [hC, (hXY q).eventually_lt_const zero_lt_one] with n hn herr
    obtain ⟨I, inst, e, _, he⟩ := nt_layer_entries (d := d) (n := n) l
    let b (a : Edge H d n) := (1 + ‖Y n a‖)^(q+1)
    have hpt (a : Edge H d n) : w n a ≤ 2^q * b a + w n a * r n a := by
      have hw₀ : 0 ≤ w n a := by
        dsimp [w]
        positivity
      have hb₀ : 0 ≤ b a := by
        dsimp [b]
        positivity
      by_cases hr : r n a ≤ 1
      · have hx : ‖X n a‖ ≤ 1 + ‖Y n a‖ := by
          change ‖X n a-Y n a‖ ≤ 1 at hr
          linarith [norm_sub_norm_le (X n a) (Y n a)]
        have hw : w n a ≤ (2 * (1 + ‖Y n a‖))^q :=
          pow_le_pow_left₀ (by positivity) (by linarith) q
        rw [mul_pow] at hw
        refine hw.trans ((mul_le_mul_of_nonneg_left ?_ (by positivity)).trans
          (le_add_of_nonneg_right (mul_nonneg hw₀ (norm_nonneg _))))
        dsimp only [b]
        rw [pow_succ]
        exact le_mul_of_one_le_right (by positivity) (by linarith [norm_nonneg (Y n a)])
      · exact (le_mul_of_one_le_right hw₀ (le_of_lt (lt_of_not_ge hr))).trans
          (le_add_of_nonneg_left (mul_nonneg (by positivity) hb₀))
    calc
      ntAvg l (w n) ≤ ntAvg l (fun a => 2^q * b a + w n a * r n a) := by
        simp only [ntAvg, he]
        exact div_le_div_of_nonneg_right (Finset.sum_le_sum fun j _ => hpt (e j))
          (Real.rpow_nonneg (Nat.cast_nonneg n) _)
      _ = 2^q * ntAvg l b + ntAvg l (fun a => w n a * r n a) := by
        simp only [ntAvg, he, Finset.sum_add_distrib, ← Finset.mul_sum, add_div, mul_div_assoc]
      _ ≤ _ := add_le_add (mul_le_mul_of_nonneg_left hn (by positivity)) herr.le
  have hslow : Tendsto (fun n => ntAvg l (w n) * |δ n|) atTop (𝓝 0) := by
    apply squeeze_zero' _ _ (show Tendsto (fun n => ((2 : ℝ)^q*C+1) * |δ n|) atTop (𝓝 0) by
      simpa only [abs_zero, mul_zero] using hδ.abs.const_mul ((2 : ℝ)^q*C+1))
    · apply Eventually.of_forall
      intro n
      obtain ⟨I, inst, e, _, he⟩ := nt_layer_entries (d := d) (n := n) l
      apply mul_nonneg _ (abs_nonneg _)
      simp only [ntAvg, he, w]
      positivity
    · exact hb.mono fun n hn => mul_le_mul_of_nonneg_right hn (abs_nonneg _)
  have h := (hXY q).add hslow
  rw [zero_add] at h
  apply h.congr fun n => ?_
  obtain ⟨I, inst, e, _, he⟩ := nt_layer_entries (d := d) (n := n) l
  simp only [ntAvg, he, w, mul_add, Finset.sum_add_distrib, add_div, ← Finset.sum_mul]
  ring

/-- Place the signal history and the tangent field in one sup-norm vector for joint PL tests. -/
private def ntPack {s : ℕ} (x : Fin (s+1) → Rows B) (v : SiteValues T B) :
    Rows (Fintype.card ((Fin (s+1) × Fin B) ⊕ Site T B)) :=
  fun j => Sum.elim (fun i => x i.1 i.2) v ((Fintype.equivFin _).symm j)

/-- A square probe and a target-times-probe are jointly PL in the signals and Jacobian field. -/
private lemma nt_packed_tests (R : Routine H B) (l : Layer H) (s : ℕ) (hq : Blocks.PLx (R.Q l s))
    (i : Option (Site T B)) :
    ∃ f : Rows (Fintype.card ((Fin (s+1) × Fin B) ⊕ Site T B)) → ℝ, Blocks.PLx f ∧
      ∀ x v, f (ntPack x v) = match i with
        | none => response R.Q l s x v ^ 2
        | some a => v a * response R.Q l s x v := by
  let k := Fintype.equivFin ((Fin (s+1) × Fin B) ⊕ Site T B)
  let probe (w : Rows (Fintype.card ((Fin (s+1) × Fin B) ⊕ Site T B))) := R.Q l s (fun u => ∑ a : Fin B,
    w (k (.inl (u,a))) * w (k (.inr (timeIndex T u.val,a))))
  have h : Blocks.PLx probe := Blocks.PLx.comp_pl hq fun u =>
    Blocks.PLx.sum Finset.univ fun a _ => (Blocks.PLx.coord _).mul (Blocks.PLx.coord _)
  have he (x : Fin (s+1) → Rows B) (v : SiteValues T B) :
      probe (ntPack x v) = response R.Q l s x v := by
    simp only [probe, ntPack, k, Equiv.symm_apply_apply, Sum.elim_inl, Sum.elim_inr, response]
  cases i with
  | none =>
    exact ⟨fun w => probe w * probe w, h.mul h, fun x v => by
      dsimp only
      rw [he, pow_two]⟩
  | some a =>
    refine ⟨fun w => w (k (.inr a)) * probe w, (Blocks.PLx.coord _).mul h, fun x v => ?_⟩
    dsimp only
    rw [he]
    simp only [ntPack, k, Equiv.symm_apply_apply, Sum.elim_inr]

/-- A vanishing weighted field error transfers any jointly PL scalar reading. -/
private lemma nt_test_gap {s : ℕ} (l : Layer H)
    (X Y : (n : ℕ) → Edge H d n → SiteValues T B)
    (u v : ℕ → Fin (s+1) → Rows B) {x : Fin (s+1) → Rows B}
    (hu : Tendsto u atTop (𝓝 x)) (hv : Tendsto v atTop (𝓝 x))
    (hg : ∀ q : ℕ, ∀ δ : ℕ → ℝ, Tendsto δ atTop (𝓝 0) →
      Tendsto (fun n => ntAvg l fun e =>
        (1 + ‖X n e‖ + ‖Y n e‖)^q * (‖X n e-Y n e‖ + |δ n|)) atTop (𝓝 0))
    (f : Rows (Fintype.card ((Fin (s+1) × Fin B) ⊕ Site T B)) → ℝ) (hf : Blocks.PLx f) :
    Tendsto (fun n => ntAvg l (fun e => f (ntPack (u n) (X n e))) -
      ntAvg l (fun e => f (ntPack (v n) (Y n e)))) atTop (𝓝 0) := by
  obtain ⟨L, q, hpl⟩ := hf
  let M := ‖x‖ + 1
  let K := |L| * (1 + 2*M)^q
  have hM : 0 ≤ M := by
    dsimp [M]
    positivity
  have hnorm (a : Fin (s+1) → Rows B) (b : SiteValues T B) :
      ‖ntPack a b‖ ≤ ‖a‖ + ‖b‖ := by
    apply (pi_norm_le_iff_of_nonneg (by positivity)).2
    intro j
    unfold ntPack
    generalize (Fintype.equivFin ((Fin (s+1) × Fin B) ⊕ Site T B)).symm j = c
    rcases c with i | i
    · exact ((norm_le_pi_norm (a i.1) i.2).trans (norm_le_pi_norm a i.1)).trans
        (le_add_of_nonneg_right (norm_nonneg _))
    · exact (norm_le_pi_norm b i).trans (le_add_of_nonneg_left (norm_nonneg _))
  have hsub (a c : Fin (s+1) → Rows B) (b d' : SiteValues T B) :
      ntPack a b - ntPack c d' = ntPack (a-c) (b-d') := by
    funext j
    simp only [ntPack, Pi.sub_apply]
    cases (Fintype.equivFin ((Fin (s+1) × Fin B) ⊕ Site T B)).symm j <;> rfl
  have hd : Tendsto (fun n => ‖u n-v n‖) atTop (𝓝 0) := by
    simpa only [sub_self, norm_zero] using (hu.sub hv).norm
  apply squeeze_zero_norm' _ (show Tendsto (fun n => K * ntAvg l (fun e =>
    (1 + ‖X n e‖ + ‖Y n e‖)^q * (‖X n e-Y n e‖ + |‖u n-v n‖|))) atTop (𝓝 0) by
    simpa only [mul_zero] using (hg q _ hd).const_mul K)
  have hlt : ‖x‖ < M := by
    dsimp [M]
    linarith
  filter_upwards [hu.norm.eventually_lt_const hlt, hv.norm.eventually_lt_const hlt] with n hun hvn
  obtain ⟨I, inst, e, _, he⟩ := nt_layer_entries (d := d) (n := n) l
  simp only [Real.norm_eq_abs, ntAvg, he, ← sub_div, ← Finset.sum_sub_distrib,
    abs_div, abs_of_nonneg (Real.rpow_nonneg (Nat.cast_nonneg n) _), ← mul_div_assoc,
    Finset.mul_sum]
  apply div_le_div_of_nonneg_right _ (Real.rpow_nonneg (Nat.cast_nonneg n) _)
  refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun j _ => ?_)
  let b := X n (e j)
  let d' := Y n (e j)
  have hmult : 1 + ‖ntPack (u n) b‖ + ‖ntPack (v n) d'‖ ≤
      (1 + 2*M) * (1 + ‖b‖ + ‖d'‖) := by
    nlinarith only [hnorm (u n) b, hnorm (v n) d', hun, hvn,
      mul_nonneg hM (norm_nonneg b), mul_nonneg hM (norm_nonneg d')]
  calc
    _ ≤ |L| * (1 + ‖ntPack (u n) b‖ + ‖ntPack (v n) d'‖)^q *
        ‖ntPack (u n) b - ntPack (v n) d'‖ := Limits.PLn.abs hpl _ _
    _ ≤ |L| * ((1 + 2*M) * (1 + ‖b‖ + ‖d'‖))^q * (‖u n-v n‖ + ‖b-d'‖) := by
      rw [hsub]
      exact mul_le_mul (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) hmult q)
        (abs_nonneg _)) (hnorm _ _) (norm_nonneg _) (by positivity)
    _ = _ := by
      rw [abs_of_nonneg (norm_nonneg (u n-v n)), mul_pow]
      dsimp only [K, b, d']
      ring

/-- On its own layer the prescribed probe contracts exactly the scaled Jacobian field. -/
private lemma nt_field_response {n s : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (R : Routine H B) (l : Layer H) (e : Edge H d n) (hl : e.layer = l)
    (χ : Fin (s+1) → Rows B) (A : Fin (T+1) → Weights H d n)
    (S : Fin (s+1) → Weights H d n) (hA : ∀ u, A (timeIndex T u.val) = S u) :
    response R.Q l s χ (ntField φ ξ A e) = ntProbe φ ξ R s χ S e := by
  subst l
  unfold response ntProbe
  apply congrArg (R.Q e.layer s)
  funext u
  simp only [ntField, hA, Finset.mul_sum]
  refine Finset.sum_congr rfl fun a _ => ?_
  ring

/-- The layer RMS is the square root of its TP-normalized energy at every width. -/
private lemma nt_norm_energy {n : ℕ} (l : Layer H) (w : Weights H d n) :
    Real.sqrt (ntAvg l (fun e => w e ^ 2)) = ntNorm w l (countExponent l) := by
  unfold ntAvg ntNorm
  rw [Real.sqrt_div' _ (Real.rpow_nonneg (Nat.cast_nonneg n) _),
    mul_comm 2 (countExponent l), Real.rpow_mul (Nat.cast_nonneg n), Real.rpow_two,
    Real.sqrt_sq (Real.rpow_nonneg (Nat.cast_nonneg n) _)]

/-- Uniform normalized Jacobian and norm readings in bounded perturbations of a decay-only path. -/
private lemma nt_perturbed_readouts (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (ρ : ℝ)
    (R : Routine H B) (hs : Smooth φ R) (T : ℕ)
    {S : Type*} [MeasurableSpace S] {μ : Measure S} (Z : (n : ℕ) → S → Draw H d n)
    (hZ : ∀ n, MeasurePreserving (Z n) μ (primitiveLaw H (d+1) n))
    (henergy : ∀ s (χ : Fin (s+1) → Rows B) l, ∀ᵐ ω ∂μ, Tendsto (fun n =>
      layerSum (fun e => response R.Q l s χ (baseTangent (T := T) φ ξ ρ (Z n ω) e) ^ 2) l /
        (n : ℝ) ^ (2 * countExponent l)) atTop
      (𝓝 (∫ v, response R.Q l s χ v ^ 2 ∂tangent H T φ ξ ρ l)))
    (hpair : ∀ s (χ : Fin (s+1) → Rows B) (i : Site T B) l, ∀ᵐ ω ∂μ,
      Tendsto (fun n => contraction φ ξ R ρ s χ i l (Z n ω)) atTop
        (𝓝 (operator (tangent H T φ ξ ρ) R.Q s χ i l))) :
    ∀ᵐ ω ∂μ, ∀ (s : Fin T)
      (U : (n : ℕ) → ℕ → Weights H d n) (γ : ℕ → ℕ → Layer H → ℝ),
      (∀ u < s.val, ∀ l, ∃ C : ℝ, ∀ᶠ n in atTop, ntNorm (U n u) l (countExponent l) ≤ C) →
      (∀ u < s.val, ∀ l, ∃ c : ℝ, Tendsto (fun n => γ n u l) atTop (𝓝 c)) →
      ∀ (χn : ℕ → Fin (s.val+1) → Rows B) (χ : Fin (s.val+1) → Rows B),
      Tendsto χn atTop (𝓝 χ) →
      let p := AbcdParam.ntp (H+1)
      let W := fun n => ntSlice ρ R.η (Z n ω) (U n) (γ n)
      let V := fun n => ntProbe φ ξ R s.val (χn n) (fun u => W n u.val u.val)
      (∀ l, Tendsto (fun n => ntNorm (V n) l (countExponent l)) atTop
        (𝓝 (Real.sqrt (∫ v, response R.Q l s.val χ v ^ 2 ∂tangent H T φ ξ ρ l)))) ∧
      (∀ l, Tendsto (fun n : ℕ => ntNorm (fun e => (n : ℝ) ^ p.a e.layer * W n s.val s.val e)
        l (countExponent l - p.b l)) atTop
        (𝓝 (|ρ| ^ s.val * (if l.val = 0 then Real.sqrt d else 1)))) ∧
      ∀ (i : Site T B), s.val < i.1.val → ∀ (c : ℕ → Layer H → ℝ) (c₀ : Layer H → ℝ),
        Tendsto c atTop (𝓝 c₀) →
        let D := fun (n : ℕ) (e : Edge H d n) =>
          -(R.η * (n : ℝ) ^ (-(p.a e.layer + p.c e.layer)) * c n e.layer * V n e)
        ∀ θ : ℕ → ℝ, (∀ n, θ n ∈ Set.Ioo 0 1) → ∀ l,
        Tendsto (fun n : ℕ => layerSum (fun e => (n : ℝ) ^ (p.d e.layer - p.a e.layer) *
          jacobian φ ξ (fun b => W n i.1.val s.val b + θ n * D n b) i.2 e * V n e) l /
            (n : ℝ) ^ (2 * countExponent l)) atTop
          (𝓝 (operator (tangent H T φ ξ ρ) R.Q s.val χ i l)) := by
  classical
  let test (s : ℕ) (l : Layer H) (j : Option (Site T B)) (x : Fin (s+1) → Rows B)
      (v : SiteValues T B) := match j with
    | none => response R.Q l s x v ^ 2
    | some i => v i * response R.Q l s x v
  let mean (s : ℕ) (l : Layer H) (j : Option (Site T B)) (x : Fin (s+1) → Rows B) :=
    ∫ v, test s l j x v ∂tangent H T φ ξ ρ l
  have trace (s : Fin T) (l : Layer H) (j : Option (Site T B)) :=
    nt_graph_trace (μ := μ) (fun n ω x => ntAvg l fun e =>
      test s.val l j x (baseTangent φ ξ ρ (Z n ω) e)) (mean s.val l j) (by
        intro x
        cases j with
        | none => exact henergy s.val x l
        | some i => exact hpair s.val x i l)
  filter_upwards [nt_jacobian_moment_gap φ ξ ρ R hs T Z hZ, nt_frozen_moments φ ξ ρ R hs T Z hZ,
    nt_noise_norm Z hZ,
    ae_all_iff.2 (fun s => ae_all_iff.2 (fun l => ae_all_iff.2 (trace s l)))]
    with ω hgap hmom hnoise htrace
  intro s U γ hU hγ χn χ hχ
  let p := AbcdParam.ntp (H+1)
  let z (n : ℕ) := Z n ω
  let base (n : ℕ) (t : Fin (T+1)) (e : Edge H d n) := ρ ^ t.val * initial p (z n) e
  let W (n : ℕ) := ntSlice ρ R.η (z n) (U n) (γ n)
  let V (n : ℕ) := ntProbe φ ξ R s.val (χn n) (fun u => W n u.val u.val)
  have near (t : Fin (T+1)) (m : ℕ) (hm : m ≤ s.val) :
      ntNear (fun n => base n t) (fun n => W n t.val m) :=
    nt_slice_near ρ R.η z U γ t.val m (fun u hu => hU u (hu.trans_le hm))
      (fun u hu => hγ u (hu.trans_le hm))
  have read (A : (n : ℕ) → Fin (T+1) → Weights H d n)
      (hA : ∀ t, ntNear (fun n => base n t) (fun n => A n t))
      (l : Layer H) (j : Option (Site T B)) :
      Tendsto (fun n => ntAvg l fun e => test s.val l j (χn n) (ntField φ ξ (A n) e))
        atTop (𝓝 (mean s.val l j χ)) := by
    obtain ⟨y, hy, hfrozen⟩ := htrace s l j χ
    obtain ⟨f, hf, htest⟩ := nt_packed_tests R l s.val (hs.optimizer l s.val) j
    have he (u : Fin (s.val+1) → Rows B) (v : SiteValues T B) :
        f (ntPack u v) = test s.val l j u v := htest u v
    have herr := nt_test_gap l (fun n => ntField φ ξ (A n))
      (fun n => baseTangent φ ξ ρ (z n)) χn y hχ hy
      (nt_signal_moment_gap l _ _ (hmom l) (hgap A hA l)) f hf
    simp only [he] at herr
    have h := herr.add hfrozen
    simpa only [sub_add_cancel, zero_add, z] using h
  let S (n : ℕ) (t : Fin (T+1)) := W n t.val (min t.val s.val)
  have hS (t : Fin (T+1)) := near t _ (min_le_right t.val s.val)
  have htime (u : Fin (s.val+1)) : (timeIndex T u.val).val = u.val := by
    exact min_eq_left ((Nat.lt_succ_iff.mp u.isLt).trans s.isLt.le)
  have hsrc (n : ℕ) (u : Fin (s.val+1)) : S n (timeIndex T u.val) = W n u.val u.val := by
    simp only [S, htime, min_eq_left (Nat.lt_succ_iff.mp u.isLt)]
  have energy (l : Layer H) : Tendsto (fun n => ntNorm (V n) l (countExponent l)) atTop
      (𝓝 (Real.sqrt (∫ v, response R.Q l s.val χ v ^ 2 ∂tangent H T φ ξ ρ l))) := by
    apply (Real.continuous_sqrt.continuousAt.tendsto.comp (read S hS l none)).congr
    intro n
    rw [← nt_norm_energy]
    apply congrArg Real.sqrt
    obtain ⟨I, inst, e, hl, he⟩ := nt_layer_entries (d := d) (n := n) l
    change ntAvg l (fun b => response R.Q l s.val (χn n) (ntField φ ξ (S n) b) ^ 2) = _
    unfold ntAvg
    rw [he, he]
    apply congrArg (fun r : ℝ => r / (n : ℝ) ^ (2 * countExponent l))
    refine Finset.sum_congr rfl fun b _ => ?_
    rw [nt_field_response φ ξ R l _ (hl b) (χn n) (S n) _ (hsrc n)]
  refine ⟨energy, fun l => nt_near_current ρ s.val z (fun n => W n s.val s.val)
    (near ⟨s.val, Nat.lt_succ_of_lt s.isLt⟩ s.val le_rfl) l (hnoise l), ?_⟩
  intro i hi c c₀ hc D θ hθ l
  let target (n : ℕ) (e : Edge H d n) := W n i.1.val s.val e + θ n * D n e
  have hV : ntBounded V := by
    intro b
    exact ⟨_, ((energy b).eventually_lt_const (lt_add_one _)).mono fun _ h => h.le⟩
  have ht : ntNear (fun n => base n i.1) target := by
    apply nt_near_add (near i.1 s.val le_rfl) hV (fun n b => -θ n * (R.η * c n b))
    · intro b
      have h := (tendsto_pi_nhds.mp hc b).abs.eventually_lt_const (lt_add_one _)
      refine ⟨|R.η| * (|c₀ b|+1), ?_⟩
      filter_upwards [h] with n hn
      rw [abs_mul, abs_neg, abs_of_pos (hθ n).1, abs_mul]
      exact (mul_le_of_le_one_left (by positivity) (hθ n).2.le).trans
        (mul_le_mul_of_nonneg_left hn.le (abs_nonneg _))
    · intro n e
      dsimp [target, D]
      ring
  let A (n : ℕ) (t : Fin (T+1)) := if t = i.1 then target n else S n t
  have hA (t : Fin (T+1)) : ntNear (fun n => base n t) (fun n => A n t) := by
    by_cases h : t = i.1
    · subst t
      simpa only [A, if_pos rfl] using ht
    · simpa only [A, if_neg h] using hS t
  have hprior (n : ℕ) (u : Fin (s.val+1)) : A n (timeIndex T u.val) = W n u.val u.val := by
    have hne : timeIndex T u.val ≠ i.1 := by
      intro he
      have h := congrArg Fin.val he
      rw [htime] at h
      exact (Nat.lt_of_le_of_lt (Nat.lt_succ_iff.mp u.isLt) hi).ne h
    simpa only [A, if_neg hne] using hsrc n u
  apply (read A hA l (some i)).congr
  intro n
  obtain ⟨I, inst, e, hl, he⟩ := nt_layer_entries (d := d) (n := n) l
  change ntAvg l (fun b => ntField φ ξ (A n) b i *
    response R.Q l s.val (χn n) (ntField φ ξ (A n) b)) = ntAvg l _
  unfold ntAvg
  rw [he, he]
  apply congrArg (fun r : ℝ => r / (n : ℝ) ^ (2 * countExponent l))
  refine Finset.sum_congr rfl fun b _ => ?_
  rw [nt_field_response φ ξ R l _ (hl b) (χn n) (A n) _ (hprior n)]
  simp only [ntField, A, if_pos rfl, target, D, p, V, W, z]

/-- A convergent decay-only path determines the trained path wherever its divisors are positive [TP4b:2389–2403,2538–2542]. -/
theorem nt_transport_of_regular (mode : Rule H) (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (ρ : ℝ) (R : Routine H B) (hs : Smooth φ R) (T : ℕ)
    {S : Type*} [MeasurableSpace S] {μ : Measure S} (Z : (n : ℕ) → S → Draw H d n)
    (hZ : ∀ n, MeasurePreserving (Z n) μ (primitiveLaw H (d+1) n))
    (g : S → SiteValues T B) (hg : ∀ᵐ ω ∂μ, Tendsto (fun n (i : Site T B) =>
      logits φ ξ (fun e => ρ ^ i.1.val * initial (AbcdParam.ntp (H+1)) (Z n ω) e) i.2)
      atTop (𝓝 (g ω))) :
    ∀ᵐ ω ∂μ, regularPath mode φ ξ ρ R (g ω) →
      Tendsto (fun n (s : Fin (T+1)) => finiteNT mode φ ξ ρ R s.val (Z n ω))
        atTop (𝓝 (ntHistory mode φ ξ ρ R (g ω) T le_rfl)) := by
  classical
  have hread := nt_perturbed_readouts φ ξ ρ R hs T Z hZ
    (fun s χ l => nt_frozen_energy φ ξ ρ R hs T s χ l Z hZ)
    (fun s χ i l => contraction_ae φ ξ R hs ρ s χ i l Z hZ)
  filter_upwards [hg, hread] with ω hbase hlocal
  intro hregular
  let p := AbcdParam.ntp (H+1)
  let z (n : ℕ) := Z n ω
  let U (n t : ℕ) := (ntControls mode φ ξ ρ R (z n) t).1
  let γ (n t : ℕ) := (ntControls mode φ ξ ρ R (z n) t).2
  let W (n t : ℕ) := trained (mode.param p) φ ξ R (1-ρ) (mode.finite p) t (z n)
  let slice (n : ℕ) := ntSlice ρ R.η (z n) (U n) (γ n)
  let Y (n : ℕ) (i : Site T B) (m : ℕ) := logits φ ξ (slice n i.1.val m) i.2
  have hdiag (n : ℕ) (hn : 0 < n) (t : ℕ) : slice n t t = W n t :=
    ntSlice_trained mode φ ξ ρ R hn (z n) t
  let F (t : ℕ) := ntHistory mode φ ξ ρ R (g ω) (min t T) (min_le_right _ _)
    (Fin.last (min t T))
  have hF (t : ℕ) (ht : t ≤ T) (u : Fin (t+1)) :
      ntHistory mode φ ξ ρ R (g ω) t ht u = F u.val := by
    have hu : u.val ≤ T := Nat.le_trans (Nat.lt_succ_iff.mp u.isLt) ht
    have key : ∀ m (hm : m = u.val) (h1 : m ≤ T),
        ntHistory mode φ ξ ρ R (g ω) u.val hu (Fin.last u.val) =
          ntHistory mode φ ξ ρ R (g ω) m h1 (Fin.last m) := by
      intro m hm h1
      subst hm
      rfl
    exact (ntHistory_entry mode φ ξ ρ R (g ω) t ht u).trans (key _ (min_eq_left hu) _)
  let χ (s : ℕ) (u : Fin (s+1)) := R.error u.val (F u.val)
  let ν (s : ℕ) (l : Layer H) := ntDivisor mode φ ξ ρ R s (χ s) l T
  let term (i : Site T B) (s : ℕ) := ρ ^ (i.1.val-1-s) *
    ∑ l : Layer H, operator (tangent H T φ ξ ρ) R.Q s (χ s) i l / ν s l
  have hformula (i : Site T B) :
      F i.1.val i.2 = g ω i - R.η * ∑ u : Fin i.1.val, term i u.val := by
    obtain ⟨⟨t, ht⟩, a⟩ := i
    have hle : t ≤ T := Nat.lt_succ_iff.mp ht
    change F t a = g ω (⟨t, ht⟩, a) - R.η * ∑ u : Fin t, term (⟨t, ht⟩, a) u.val
    rw [show F t = ntHistory mode φ ξ ρ R (g ω) t hle (Fin.last t) from
      (hF t hle (Fin.last t)).symm]
    cases t with
    | zero => simp [ntHistory]
    | succ t =>
      simp only [ntHistory, Fin.snoc_last, term, ν, χ, hF,
        Fin.val_mk, Nat.add_sub_cancel]
  let Increment (s : ℕ) := ∀ i : Site T B, s < i.1.val →
    Tendsto (fun n => Y n i (s+1) - Y n i s) atTop (𝓝 (-R.η * term i s))
  have hlog (t : ℕ) (ht : t ≤ T) (hinc : ∀ s < t, Increment s) :
      Tendsto (fun n => finiteNT mode φ ξ ρ R t (z n)) atTop (𝓝 (F t)) := by
    apply tendsto_pi_nhds.2
    intro a
    let i : Site T B := (⟨t, Nat.lt_succ_of_le ht⟩, a)
    have hsum (m : ℕ) (hm : m ≤ t) :
        Tendsto (fun n => Y n i m) atTop (𝓝 (g ω i - R.η * ∑ u : Fin m, term i u.val)) := by
      induction m with
      | zero =>
        simp only [Finset.univ_eq_empty, Finset.sum_empty, mul_zero, sub_zero]
        refine (tendsto_pi_nhds.mp hbase i).congr fun n => ?_
        change logits φ ξ _ i.2 = logits φ ξ (ntSlice ρ R.η (Z n ω) (U n) (γ n) i.1.val 0) i.2
        congr 1
        funext e
        simp [ntSlice]
      | succ m ih =>
        have hlt : m < t := hm
        have h := (hinc m hlt i hlt).add (ih hlt.le)
        have heq : -R.η * term i m + (g ω i - R.η * ∑ u : Fin m, term i u.val) =
            g ω i - R.η * ∑ u : Fin (m+1), term i u.val := by
          rw [Fin.sum_univ_castSucc]
          simp only [Fin.val_castSucc, Fin.val_last]
          ring
        rw [heq] at h
        exact h.congr fun n => sub_add_cancel _ _
    have h := hsum t le_rfl
    change Tendsto (fun n => Y n i t) atTop
      (𝓝 (g ω i - R.η * ∑ u : Fin i.1.val, term i u.val)) at h
    rw [← hformula i] at h
    apply h.congr'
    filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
    change logits φ ξ (slice n t t) a = logits φ ξ (W n t) a
    rw [hdiag n hn t]
  let Good (s : ℕ) :=
    (∀ l, ∃ C : ℝ, ∀ᶠ n in atTop, ntNorm (U n s) l (countExponent l) ≤ C) ∧
    (∀ l, Tendsto (fun n => γ n s l) atTop (𝓝 (ν s l)⁻¹)) ∧ Increment s
  have good (s : ℕ) : s < T → Good s := by
    induction s using Nat.strong_induction_on with
    | h s ih =>
      intro hsT
      have prev (u : ℕ) (hu : u < s) : Good u := ih u hu (hu.trans hsT)
      let χn (n : ℕ) (u : Fin (s+1)) := R.error u.val (finiteNT mode φ ξ ρ R u.val (z n))
      have hχ : Tendsto χn atTop (𝓝 (χ s)) := by
        refine tendsto_pi_nhds.2 fun u => tendsto_pi_nhds.2 fun a => ?_
        have hus : u.val ≤ s := Nat.lt_succ_iff.mp u.isLt
        have hf := hlog u.val (hus.trans hsT.le) (fun j hj => (prev j (hj.trans_le hus)).2.2)
        obtain ⟨C, k, hk⟩ := hs.signals u.val a
        exact (hk.continuous.tendsto (F u.val)).comp hf
      obtain ⟨hU, hW, hstep⟩ := hlocal ⟨s, hsT⟩ U γ (fun u hu => (prev u hu).1)
        (fun u hu l => ⟨_, (prev u hu).2.1 l⟩) χn (χ s) hχ
      let V (n : ℕ) := ntProbe φ ξ R s (χn n) (fun u => slice n u.val u.val)
      have hV (n : ℕ) (hn : 0 < n) : V n = U n s := by
        funext e
        change R.Q e.layer s _ = R.Q e.layer s _
        apply congrArg (R.Q e.layer s)
        funext u
        have hp := nt_history_entry (mode.param p) φ ξ R (1-ρ) (mode.finite p) (z n) s u
        change (n : ℝ) ^ (p.d e.layer - p.a e.layer) *
            (∑ a, R.error u.val (logits φ ξ (W n u.val)) a *
              jacobian φ ξ (slice n u.val u.val) a e) =
          optimizerInput (mode.param p) φ ξ R u.val
            (history (mode.param p) φ ξ R (1-ρ) (mode.finite p) (z n) s u) e
        simp only [hp, hdiag n hn u.val, optimizerInput]
        rfl
      let r (l : Layer H) := Real.sqrt (∫ v, response R.Q l s (χ s) v ^ 2 ∂tangent H T φ ξ ρ l)
      let w (n : ℕ) (e : Edge H d n) := (n : ℝ) ^ p.a e.layer * W n s e
      have hu (l : Layer H) : Tendsto (fun n => ntNorm (U n s) l (countExponent l))
          atTop (𝓝 (r l)) := by
        apply (hU l).congr'
        filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
        exact congrArg (fun v => ntNorm v l (countExponent l)) (hV n hn)
      have hw (l : Layer H) : Tendsto (fun n => ntNorm (w n) l (countExponent l - p.b l))
          atTop (𝓝 (|ρ| ^ s * (if l.val = 0 then Real.sqrt d else 1))) := by
        apply (hW l).congr'
        filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
        change ntNorm (fun e => (n : ℝ) ^ p.a e.layer * slice n s s e) l _ = _
        rw [hdiag n hn s]
      have hgain (l : Layer H) : Tendsto (fun n => γ n s l) atTop (𝓝 (ν s l)⁻¹) := by
        have hpos : 0 < ν s l := by
          simpa only [ν, χ, hF] using hregular (⟨s, hsT⟩ : Fin T) l
        exact nt_gain_limit mode p l (fun n => ntNorm (U n s) l) (fun n => ntNorm (w n) l)
          (hu l) (hw l) hpos
      refine ⟨fun l => ⟨r l + 1, ((hu l).eventually_lt_const (show r l < r l + 1 by linarith)).mono
        fun n hn => hn.le⟩, hgain, ?_⟩
      intro i hi
      let b := ρ ^ (i.1.val-1-s)
      let c (n : ℕ) (l : Layer H) := b * γ n s l
      let c₀ (l : Layer H) := b * (ν s l)⁻¹
      have hc : Tendsto c atTop (𝓝 c₀) := tendsto_pi_nhds.2 fun l => (hgain l).const_mul b
      let D (n : ℕ) (e : Edge H d n) :=
        -(R.η * (n : ℝ) ^ (-(p.a e.layer + p.c e.layer)) * c n e.layer * V n e)
      let v (l : Layer H) := -R.η * (c₀ l * operator (tangent H T φ ξ ρ) R.Q s (χ s) i l)
      have h := nt_increment_limit φ hs.diff ξ (fun n => slice n i.1.val s) D i.2 (v := v) (by
        intro θ hθ l
        let J (n : ℕ) := jacobian φ ξ (fun b => slice n i.1.val s b + θ n * D n b) i.2
        have hl := hstep i hi c c₀ hc θ hθ l
        apply (((tendsto_pi_nhds.mp hc l).mul hl).const_mul (-R.η)).congr'
        filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
        exact (nt_pair_scale hn l R.η (c n) (J n) (V n)).symm)
      have heq : (∑ l, c₀ l * operator (tangent H T φ ξ ρ) R.Q s (χ s) i l) = term i s := by
        unfold term
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun l _ => ?_
        dsimp only [c₀, b]
        ring
      dsimp only [v] at h
      rw [← Finset.mul_sum, heq] at h
      apply h.congr'
      filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
      change logits φ ξ (fun e => slice n i.1.val s e +
          -(R.η * (n : ℝ) ^ (-(p.a e.layer + p.c e.layer)) * c n e.layer * V n e)) i.2 -
          Y n i s = logits φ ξ (ntSlice ρ R.η (z n) (U n) (γ n) i.1.val (s+1)) i.2 - Y n i s
      simp only [hV n hn, ntSlice_succ, sub_eq_add_neg]
      rfl
  refine tendsto_pi_nhds.2 fun u => ?_
  rw [hF T le_rfl u]
  exact hlog u.val (Nat.lt_succ_iff.mp u.isLt)
    (fun s hs => (good s (hs.trans_le (Nat.lt_succ_iff.mp u.isLt))).2.2)

/-- Pseudo-Lipschitz coordinate operations are Borel. -/
private lemma measurable_plx {m : ℕ} {f : Rows m → ℝ} (hf : Blocks.PLx f) :
    Measurable f := by
  obtain ⟨C, p, hp⟩ := hf
  exact hp.continuous.measurable

/-- Appending one measurable value preserves measurability of a history. -/
private lemma measurable_snoc {X Y : Type*} [MeasurableSpace X] [MeasurableSpace Y]
    {t : ℕ} {f : X → Fin t → Y} {y : X → Y}
    (hf : Measurable f) (hy : Measurable y) :
    Measurable (fun x => Fin.snoc (α := fun _ => Y) (f x) (y x)) := by
  refine measurable_pi_iff.2 fun i => Fin.lastCases ?_ (fun j => ?_) i
  · simpa only [Fin.snoc_last] using hy
  · simp only [Fin.snoc_castSucc]
    exact (measurable_pi_apply j).comp hf

/-- The layer divisor is Borel as a function of its two norm readings. -/
private lemma measurable_divisor {X : Type*} [MeasurableSpace X]
    (mode : Rule H) (l : Layer H) {u w : X → ℝ}
    (hu : Measurable u) (hw : Measurable w) :
    Measurable (fun x => mode.divisor l (u x) (w x)) := by
  cases mode with
  | unscaled => exact measurable_const
  | update θ => exact (continuous_normDivisor θ l).measurable.comp hu
  | current θ => exact (continuous_normDivisor θ l).measurable.comp hw

/-- The forward and reverse passes use only Borel coordinate operations. -/
private lemma measurable_passes {n : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (R : Routine H B) (hs : Smooth φ R) :
    Measurable (logits (H := H) (n := n) φ ξ) ∧
      ∀ a e, Measurable (fun W : Weights H d n => jacobian φ ξ W a e) := by
  have hφ : Measurable φ := hs.diff.continuous.measurable
  have hdφ : Measurable (deriv φ) := by
    have hrow : Measurable (fun x : ℝ => fun _ : Fin 1 => x) :=
      measurable_pi_iff.2 fun _ => measurable_id
    exact (measurable_plx hs.derivative).comp hrow
  have hpre (k : ℕ) (a : Fin B) (i : Fin n) :
      Measurable (fun W : Weights H d n => preact φ ξ W k a i) := by
    induction k generalizing i with
    | zero =>
      simp only [preact, Ops.linear, Ops.dot, Ops.sumFin_eq_sum, mul_one]
      exact Finset.measurable_sum _ fun j _ =>
        (measurable_pi_apply (Edge.input i j)).mul measurable_const
    | succ k ih =>
      by_cases hk : k < H
      · simp only [preact, dif_pos hk, Ops.linear, Ops.dot, Ops.sumFin_eq_sum, mul_one]
        exact Finset.measurable_sum _ fun j _ =>
          (measurable_pi_apply (Edge.middle ⟨k, hk⟩ i j)).mul (hφ.comp (ih j))
      · simp only [preact, dif_neg hk, Pi.zero_apply]
        exact measurable_const
  have hup (k : ℕ) (a : Fin B) (i : Fin n) :
      Measurable (fun W : Weights H d n => upstream φ ξ W k a i) := by
    induction k generalizing i with
    | zero => exact measurable_pi_apply (Edge.output i)
    | succ k ih =>
      by_cases hk : k < H
      · simp only [upstream, dif_pos hk, Ops.linearT, Ops.dot, Ops.sumFin_eq_sum, mul_one]
        refine Finset.measurable_sum _ fun j _ => ?_
        exact ((ih j).mul (hdφ.comp (hpre (H-k) a j))).mul (measurable_pi_apply _)
      · simp only [upstream, dif_neg hk, Pi.zero_apply]
        exact measurable_const
  have hsens (k : ℕ) (a : Fin B) (i : Fin n) :
      Measurable (fun W : Weights H d n => sensitivity φ ξ W k a i) :=
    (hup (H-k) a i).mul (hdφ.comp (hpre k a i))
  refine ⟨measurable_pi_iff.2 fun a => ?_, fun a e => ?_⟩
  · simp only [logits, Ops.linear, Ops.dot, Ops.sumFin_eq_sum, mul_one]
    exact Finset.measurable_sum _ fun j _ =>
      (measurable_pi_apply (Edge.output j)).mul (hφ.comp (hpre H a j))
  · cases e with
    | input i j => exact (hsens 0 a i).mul measurable_const
    | middle k i j => exact (hsens (k.val+1) a i).mul (hφ.comp (hpre k.val a j))
    | output j => exact hφ.comp (hpre H a j)

/-- Tangent entry laws have finite mass, including the fixed input-coordinate sum. -/
private lemma tangent_finite (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (ρ : ℝ) (l : Layer H) :
    IsFiniteMeasure (tangent H T φ ξ ρ l) := by
  have hnormal (K : Matrix (Site T B) (Site T B) ℝ) : IsFiniteMeasure (normal K) :=
    Measure.isFiniteMeasure_map (multivariateGaussian 0 K) WithLp.ofLp
  have hpre (k : ℕ) : IsFiniteMeasure (preLaw T φ ξ ρ k) := by
    cases k with
    | zero => exact hnormal _
    | succ k => exact hnormal _
  have hpush (k : ℕ) : IsFiniteMeasure (pushActivation φ (preLaw T φ ξ ρ k)) := by
    letI := hpre k
    exact Measure.isFiniteMeasure_map _ _
  have hmap (m v : Measure (SiteValues T B)) (hm : IsFiniteMeasure m)
      (hv : IsFiniteMeasure v) (f : SiteValues T B × SiteValues T B → SiteValues T B) :
      IsFiniteMeasure ((m.prod v).map f) := by
    letI := hm
    letI := hv
    exact Measure.isFiniteMeasure_map _ _
  have hback (k : ℕ) : IsFiniteMeasure (backLaw H T φ ξ ρ k) := by
    cases k with
    | zero => exact hmap _ _ (hpre H) (hnormal _) _
    | succ k => exact hmap _ _ (hpre _) (hnormal _) _
  by_cases h₀ : l.val = 0
  · rw [tangent, if_pos h₀]
    letI := hback H
    letI : ∀ j : Fin d, IsFiniteMeasure
        ((backLaw H T φ ξ ρ H).map (fun g a => g a * ξ a.2 j)) :=
      fun _ => Measure.isFiniteMeasure_map _ _
    infer_instance
  · by_cases hlast : l = Fin.last (H+1)
    · simpa only [tangent, if_neg h₀, if_pos hlast] using hpush H
    · rw [tangent, if_neg h₀, if_neg hlast]
      exact hmap _ _ (hback _) (hpush _) _

/-- Finite Frobenius divisors and their population counterparts are Borel [TP4b:2410–2417,2513–2542]. -/
theorem clipped_measurable (mode : Rule H) (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (ρ : ℝ)
    (R : Routine H B) (hs : Smooth φ R) (T : ℕ) :
    (∀ n, Measurable (fun (z : Draw H d n) (s : Fin (T+1)) => finiteNT mode φ ξ ρ R s.val z)) ∧
    Measurable (fun g : EuclideanSpace ℝ (Site T B) => ntHistory mode φ ξ ρ R g.ofLp T le_rfl) := by
  have herror (s : ℕ) (a : Fin B) : Measurable (fun x => R.error s x a) :=
    measurable_plx (hs.signals s a)
  have hQ (l : Layer H) (s : ℕ) : Measurable (R.Q l s) := measurable_plx (hs.optimizer l s)
  constructor
  · intro n
    obtain ⟨hlog, hjac⟩ := measurable_passes (n := n) φ ξ R hs
    let p := AbcdParam.ntp (H+1)
    let P := mode.param p
    let past (t : ℕ) (z : Draw H d n) := history P φ ξ R (1-ρ) (mode.finite p) z t
    have hnorm (f : Draw H d n → Weights H d n) (hf : ∀ e, Measurable (fun z => f z e))
        (l : Layer H) : Measurable (fun z => Real.sqrt (layerSum (fun e => f z e ^ 2) l)) := by
      apply Real.continuous_sqrt.measurable.comp
      by_cases h₀ : l.val = 0
      · simp only [layerSum, dif_pos h₀]
        exact Finset.measurable_sum _ fun i _ =>
          Finset.measurable_sum _ fun j _ => (hf (Edge.input i j)).pow_const (2 : ℕ)
      · by_cases hm : l.val ≤ H
        · simp only [layerSum, dif_neg h₀, dif_pos hm]
          exact Finset.measurable_sum _ fun _ _ =>
            Finset.measurable_sum _ fun _ _ => (hf _).pow_const (2 : ℕ)
        · simp only [layerSum, dif_neg h₀, dif_neg hm]
          exact Finset.measurable_sum _ fun j _ => (hf (Edge.output j)).pow_const (2 : ℕ)
    have hpast (t : ℕ) : Measurable (past t) := by
      induction t with
      | zero =>
        refine measurable_pi_iff.2 fun _ => measurable_pi_iff.2 fun e => ?_
        change Measurable (fun z : Draw H d n => (n : ℝ) ^ (-(P.a e.layer + P.b e.layer)) * e.noise z)
        refine measurable_const.mul ?_
        cases e with
        | input i j =>
          change Measurable (fun z : Draw H d n => z.1 i j.castSucc)
          fun_prop
        | middle k i j =>
          change Measurable (fun z : Draw H d n => z.2 (k, i, j))
          fun_prop
        | output j =>
          change Measurable (fun z : Draw H d n => z.1 j (Fin.last d))
          fun_prop
      | succ t ih =>
        have hW (s : Fin (t+1)) : Measurable (fun z => past t z s) :=
          (measurable_pi_apply s).comp ih
        let u (z : Draw H d n) := rawUpdate P φ ξ R t (past t z)
        have hu (e : Edge H d n) : Measurable (fun z => u z e) := by
          change Measurable (fun z => R.Q e.layer t
            (fun s => optimizerInput P φ ξ R s.val (past t z s) e))
          refine (hQ e.layer t).comp (measurable_pi_iff.2 fun s => ?_)
          unfold optimizerInput
          refine measurable_const.mul (Finset.measurable_sum _ fun a _ => ?_)
          exact ((herror s.val a).comp (hlog.comp (hW s))).mul ((hjac a e).comp (hW s))
        let w (z : Draw H d n) (e : Edge H d n) :=
          (n : ℝ) ^ P.a e.layer * past t z (Fin.last t) e
        have hw (e : Edge H d n) : Measurable (fun z => w z e) :=
          measurable_const.mul ((measurable_pi_apply e).comp (hW (Fin.last t)))
        have hν (l : Layer H) :
            Measurable (fun z : Draw H d n => mode.finite p n t (w z) (u z) l) := by
          unfold Rule.finite
          exact measurable_const.mul (measurable_divisor mode l
            ((hnorm u hu l).div_const _) ((hnorm w hw l).div_const _))
        change Measurable (fun z => Fin.snoc (α := fun _ => Weights H d n) (past t z) (fun e =>
          (1-(1-ρ)) * past t z (Fin.last t) e -
            R.η * (n : ℝ) ^ (-(P.a e.layer + P.c e.layer)) * u z e /
              mode.finite p n t (w z) (u z) e.layer))
        refine measurable_snoc ih (measurable_pi_iff.2 fun e => ?_)
        exact (measurable_const.mul ((measurable_pi_apply e).comp (hW (Fin.last t)))).sub
          ((measurable_const.mul (hu e)).div (hν e.layer))
    refine measurable_pi_iff.2 fun s => ?_
    change Measurable (fun z => logits φ ξ (past s.val z (Fin.last s.val)))
    exact hlog.comp ((measurable_pi_apply (Fin.last s.val)).comp (hpast s.val))
  · have hresponse (s : ℕ) (l : Layer H) :
        Measurable (fun cv : (Fin (s+1) → Rows B) × SiteValues T B =>
          response R.Q l s cv.1 cv.2) := by
      unfold response
      refine (hQ l s).comp (measurable_pi_iff.2 fun u =>
        Finset.measurable_sum _ fun a _ => ?_)
      have h₁ : Measurable (fun cv : (Fin (s+1) → Rows B) × SiteValues T B => cv.1 u a) :=
        (measurable_pi_apply a).comp ((measurable_pi_apply u).comp measurable_fst)
      have h₂ : Measurable (fun cv : (Fin (s+1) → Rows B) × SiteValues T B =>
          cv.2 (timeIndex T u.val, a)) :=
        (measurable_pi_apply _).comp measurable_snd
      exact h₁.mul h₂
    have hoperator (s : ℕ) (i : Site T B) (l : Layer H) :
        Measurable (fun χ => operator (tangent H T φ ξ ρ) R.Q s χ i l) := by
      letI := tangent_finite (T := T) φ ξ ρ l
      have hf : Measurable (fun cv : (Fin (s+1) → Rows B) × SiteValues T B =>
          cv.2 i * response R.Q l s cv.1 cv.2) :=
        ((measurable_pi_apply i).comp measurable_snd).mul (hresponse s l)
      exact (hf.stronglyMeasurable.integral_prod_right'
        (ν := tangent H T φ ξ ρ l)).measurable
    have hntDivisor (s : ℕ) (l : Layer H) :
        Measurable (fun χ => ntDivisor mode φ ξ ρ R s χ l T) := by
      letI := tangent_finite (T := T) φ ξ ρ l
      have he := ((hresponse s l).pow_const (2 : ℕ)).stronglyMeasurable.integral_prod_right'
        (ν := tangent H T φ ξ ρ l)
      exact measurable_divisor mode l (Real.continuous_sqrt.measurable.comp he.measurable)
        measurable_const
    have hhistory (t : ℕ) (ht : t ≤ T) :
        Measurable (fun g => ntHistory mode φ ξ ρ R g t ht) := by
      induction t with
      | zero =>
        exact measurable_pi_iff.2 fun _ => measurable_pi_iff.2 fun a =>
          measurable_pi_apply (0, a)
      | succ t ih =>
        let hle := Nat.le_trans (Nat.le_succ t) ht
        let target : Fin (T+1) := ⟨t+1, Nat.lt_succ_of_le ht⟩
        let past (g : SiteValues T B) := ntHistory mode φ ξ ρ R g t hle
        let χ (s : Fin (t+1)) (g : SiteValues T B) (u : Fin (s.val+1)) :=
          R.error u.val (past g ⟨u.val, by omega⟩)
        have hχ (s : Fin (t+1)) : Measurable (χ s) :=
          measurable_pi_iff.2 fun u => measurable_pi_iff.2 fun a =>
            (herror u.val a).comp ((measurable_pi_apply _).comp (ih hle))
        change Measurable (fun g => Fin.snoc (α := fun _ => Rows B) (past g) (fun a => g (target,a) - R.η *
          ∑ s : Fin (t+1), ρ ^ (t-s.val) * ∑ l : Layer H,
            operator (tangent H T φ ξ ρ) R.Q s.val (χ s g) (target,a) l /
              ntDivisor mode φ ξ ρ R s.val (χ s g) l T))
        refine measurable_snoc (ih hle) (measurable_pi_iff.2 fun a => ?_)
        refine (measurable_pi_apply (target,a)).sub
          (measurable_const.mul (Finset.measurable_sum _ fun s _ => measurable_const.mul
            (Finset.measurable_sum _ fun l _ => ?_)))
        exact ((hoperator s.val (target,a) l).comp (hχ s)).div
          ((hntDivisor s.val l).comp (hχ s))
    exact (hhistory T le_rfl).comp (PiLp.continuous_ofLp 2 _).measurable

/-- The clipped or normalized NT limit, including decoupled decay [defn:NTPgradclip, thm:NTlimitWD]. -/
theorem nt_limit_of_regular (mode : Rule H) (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (ρ : ℝ) (R : Routine H B) (hs : Smooth φ R) (T : ℕ)
    (hpos : ∀ᵐ g ∂multivariateGaussian 0 (baseCov H T φ ξ ρ),
      regularPath mode φ ξ ρ R g.ofLp) :
    TendstoInDistribution (fun n (z : Draw H d n) (s : Fin (T+1)) => finiteNT mode φ ξ ρ R s.val z)
      atTop (fun g : EuclideanSpace ℝ (Site T B) => ntHistory mode φ ξ ρ R g.ofLp T le_rfl)
      (primitiveLaw H (d+1)) (multivariateGaussian 0 (baseCov H T φ ξ ρ)) := by
  obtain ⟨μ,hZ,hg,hbase⟩ := baseline_coupling H T φ ξ R hs ρ
  obtain ⟨hm,hF⟩ := clipped_measurable mode φ ξ ρ R hs T
  apply law_of_coupled_paths _ μ _ _ hZ hg _ _ hm hF
  have ht := nt_transport_of_regular mode φ ξ ρ R hs T _ hZ _ hbase
  filter_upwards [ht, hg.quasiMeasurePreserving.ae hpos] with z hz hp
  exact hz hp

/-- Every path is regular for a positive update threshold, including paths with zero raw update. -/
private theorem clip_regularPath (θ : Threshold H) (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (ρ : ℝ) (R : Routine H B) (base : SiteValues T B) :
    regularPath (.update (some θ)) φ ξ ρ R base := by
  intro s l
  exact clip_divisor_pos θ l _

/-- Positive-threshold clipping transports the whole NT path under a coupled decay-only baseline. -/
theorem clipped_nt_transport (θ : Threshold H) (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (ρ : ℝ) (R : Routine H B) (hs : Smooth φ R) (T : ℕ)
    {S : Type*} [MeasurableSpace S] {μ : Measure S} (Z : (n : ℕ) → S → Draw H d n)
    (hZ : ∀ n, MeasurePreserving (Z n) μ (primitiveLaw H (d+1) n))
    (g : S → SiteValues T B) (hg : ∀ᵐ ω ∂μ, Tendsto (fun n (i : Site T B) =>
      logits φ ξ (fun e => ρ ^ i.1.val * initial (AbcdParam.ntp (H+1)) (Z n ω) e) i.2)
      atTop (𝓝 (g ω))) :
    let mode := Rule.update (some θ)
    ∀ᵐ ω ∂μ, Tendsto (fun n (s : Fin (T+1)) => finiteNT mode φ ξ ρ R s.val (Z n ω))
      atTop (𝓝 (ntHistory mode φ ξ ρ R (g ω) T le_rfl)) := by
  intro mode
  exact (nt_transport_of_regular mode φ ξ ρ R hs T Z hZ g hg).mono fun ω hw =>
    hw (clip_regularPath θ φ ξ ρ R (g ω))

/-- Joint weak limit of the clipped NT trajectory around its decay-only Gaussian baseline. -/
theorem clipped_nt_limit (θ : Threshold H) (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (ρ : ℝ) (R : Routine H B) (hs : Smooth φ R) (T : ℕ) :
    let mode := Rule.update (some θ)
    TendstoInDistribution (fun n (z : Draw H d n) (s : Fin (T+1)) => finiteNT mode φ ξ ρ R s.val z)
      atTop (fun g : EuclideanSpace ℝ (Site T B) => ntHistory mode φ ξ ρ R g.ofLp T le_rfl)
      (primitiveLaw H (d+1)) (multivariateGaussian 0 (baseCov H T φ ξ ρ)) := by
  intro mode
  exact nt_limit_of_regular mode φ ξ ρ R hs T
    (ae_of_all _ fun g => clip_regularPath θ φ ξ ρ R g.ofLp)

end TensorEngine.TP4bLimits.Clip
