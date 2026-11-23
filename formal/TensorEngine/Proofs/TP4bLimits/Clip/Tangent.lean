import TensorEngine.Proofs.TP4bLimits.Clip.Rules
import TensorEngine.OpsReal
import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.MeasureTheory.Integral.Prod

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
  exact ⟨A,hA,jacobian_ket φ ξ R hs ρ l _ hf A hA⟩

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
  | update θ =>
    cases θ with
    | none => exact hu
    | some θ => exact hu.min tendsto_const_nhds
  | current θ =>
    cases θ with
    | none => exact hw
    | some θ => exact hw.min tendsto_const_nhds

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
  -- Bounded previous RMS gives physical Frobenius displacements O(1), O(1/√n), O(1/√n)
  -- at input, square and output layers. The reverse triangle inequality and Gaussian
  -- second moments give the current norm, including the sum of d input variances.
  -- On the frozen Gaussian operator-norm and row-moment event, propagate the unnormalized
  -- ℓ² errors of activations and √n-scaled upstreams through the forward and reverse passes.
  -- They are n^o(1): matrix multiplication costs O(1), and PL slopes cost n^o(1)
  -- since a row maximum is bounded by its frozen maximum plus the ℓ² error (P74 R2).
  -- Thus normalized Jacobians have vanishing empirical L² error, also after applying Q.
  -- The source estimate bounds the added direction everywhere on the target segment.
  -- Pair the scaled target Jacobian with V by Cauchy–Schwarz in the normalized edge sum.
  -- Apply henergy and hpair on rational signal nets. The PL modulus on each bounded
  -- signal cube is controlled by frozen higher moments, giving a single event (P73 E1).
  sorry

/-- A convergent decay-only path determines the trained path wherever its divisors are positive [TP4b:2389–2403,2538–2542]. -/
theorem clipped_nt_transport (mode : Rule H) (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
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

/-- Capping a norm preserves measurability. -/
private lemma measurable_divisor {X : Type*} [MeasurableSpace X]
    (mode : Rule H) (l : Layer H) {u w : X → ℝ}
    (hu : Measurable u) (hw : Measurable w) :
    Measurable (fun x => mode.divisor l (u x) (w x)) := by
  cases mode with
  | unscaled => exact measurable_const
  | update θ =>
    cases θ with
    | none => exact hu
    | some v => exact hu.min measurable_const
  | current θ =>
    cases θ with
    | none => exact hw
    | some v => exact hw.min measurable_const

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
theorem clipped_nt_limit (mode : Rule H) (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (ρ : ℝ) (R : Routine H B) (hs : Smooth φ R) (T : ℕ)
    (hpos : ∀ᵐ g ∂multivariateGaussian 0 (baseCov H T φ ξ ρ),
      regularPath mode φ ξ ρ R g.ofLp) :
    TendstoInDistribution (fun n (z : Draw H d n) (s : Fin (T+1)) => finiteNT mode φ ξ ρ R s.val z)
      atTop (fun g : EuclideanSpace ℝ (Site T B) => ntHistory mode φ ξ ρ R g.ofLp T le_rfl)
      (primitiveLaw H (d+1)) (multivariateGaussian 0 (baseCov H T φ ξ ρ)) := by
  obtain ⟨μ,hZ,hg,hbase⟩ := baseline_coupling H T φ ξ R hs ρ
  obtain ⟨hm,hF⟩ := clipped_measurable mode φ ξ ρ R hs T
  apply law_of_coupled_paths _ μ _ _ hZ hg _ _ hm hF
  have ht := clipped_nt_transport mode φ ξ ρ R hs T _ hZ _ hbase
  filter_upwards [ht, hg.quasiMeasurePreserving.ae hpos] with z hz hp
  exact hz hp

end TensorEngine.TP4bLimits.Clip
