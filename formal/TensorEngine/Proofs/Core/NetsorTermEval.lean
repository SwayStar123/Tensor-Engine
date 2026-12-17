/- A row term (`Core/NetsorTerm.lean`'s `DTerm`) over ℝ at width `n`, its reverse-mode adjoint `DTerm.vjp` (the rule
   `DTerm.bw` compiles), and the generic theorem that `vjp` is the adjoint of the Fréchet derivative of the term in its
   input wherever every `rsqrt` argument is positive. Proved once for every term, in place of one proof per norm. -/
import Mathlib.Analysis.Calculus.FDeriv.Prod
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.SpecialFunctions.Sqrt
import TensorEngine.Core.NetsorTerm
import TensorEngine.OpsReal.Norm

open Finset

noncomputable section

namespace TensorEngine.Core.Netsor

variable {n : ℕ}

/-- The term's value at each coordinate of the input row `x`, with gain row `w`; a `mean` is a constant row. -/
def DTerm.eval (x w : Fin n → ℝ) : DTerm → Fin n → ℝ
  | .x => x
  | .p => w
  | .k q => fun _ => (q : ℝ)
  | .mul a b => fun i => a.eval x w i * b.eval x w i
  | .add a b => fun i => a.eval x w i + b.eval x w i
  | .sub a b => fun i => a.eval x w i - b.eval x w i
  | .sq a => fun i => a.eval x w i * a.eval x w i
  | .rsqrt a => fun i => 1 / Real.sqrt (a.eval x w i)
  | .mean a => fun _ => (∑ j, a.eval x w j) / n

/-- The adjoint `A` of the term's row pulled back to the input row, rule by rule as `DTerm.bw` compiles it. -/
def DTerm.vjp (x w : Fin n → ℝ) : DTerm → (Fin n → ℝ) → Fin n → ℝ
  | .x, A => A
  | .p, _ => 0
  | .k _, _ => 0
  | .mul a b, A => a.vjp x w (fun i => A i * b.eval x w i) + b.vjp x w (fun i => A i * a.eval x w i)
  | .add a b, A => a.vjp x w A + b.vjp x w A
  | .sub a b, A => a.vjp x w A + b.vjp x w (fun i => -1 * A i)
  | .sq a, A => a.vjp x w (fun i => A i * a.eval x w i + A i * a.eval x w i)
  | .rsqrt a, A => a.vjp x w fun i =>
    A i * (-1 / 2) * (1 / Real.sqrt (a.eval x w i) * (1 / Real.sqrt (a.eval x w i) * (1 / Real.sqrt (a.eval x w i))))
  | .mean a, A => a.vjp x w fun _ => (∑ i, A i) / n

/-- Every `rsqrt` in the term reads a positive argument at `x`. -/
def DTerm.Pos (x w : Fin n → ℝ) : DTerm → Prop
  | .x | .p | .k _ => True
  | .mul a b | .add a b | .sub a b => a.Pos x w ∧ b.Pos x w
  | .sq a | .mean a => a.Pos x w
  | .rsqrt a => a.Pos x w ∧ ∀ i, 0 < a.eval x w i

theorem hasDerivAt_rsqrt {s : ℝ} (hs : 0 < s) :
    HasDerivAt (fun s => 1 / Real.sqrt s) (-1 / 2 * (1 / Real.sqrt s * (1 / Real.sqrt s * (1 / Real.sqrt s)))) s := by
  have h := HasDerivAt.inv (Real.hasDerivAt_sqrt hs.ne') (Real.sqrt_pos.2 hs).ne'
  have hr := Real.sqrt_pos.2 hs
  convert h using 1
  · funext y
    simp [one_div]
  · field_simp

/-- `vjp` is the adjoint of the derivative of `x ↦ eval x w` (its coordinate maps' derivatives `L`) at every `x` where
    the term's `rsqrt` arguments are positive. -/
theorem DTerm.hasFDerivAt_vjp (w : Fin n → ℝ) (t : DTerm) (x : Fin n → ℝ) (hp : t.Pos x w) :
    ∃ L : Fin n → ((Fin n → ℝ) →L[ℝ] ℝ), (∀ i, HasFDerivAt (fun x' => t.eval x' w i) (L i) x) ∧
      ∀ A j, t.vjp x w A j = ∑ i, A i * L i (Pi.single j 1) := by
  induction t with
  | x =>
    refine ⟨fun i => ContinuousLinearMap.proj i, fun i => hasFDerivAt_apply i x, fun A j => ?_⟩
    simp [DTerm.vjp, Pi.single_apply]
  | p =>
    exact ⟨fun _ => 0, fun i => hasFDerivAt_const _ _, fun A j => by simp [DTerm.vjp]⟩
  | k q =>
    exact ⟨fun _ => 0, fun i => hasFDerivAt_const _ _, fun A j => by simp [DTerm.vjp]⟩
  | mul a b iha ihb =>
    obtain ⟨La, ha, hva⟩ := iha hp.1
    obtain ⟨Lb, hb, hvb⟩ := ihb hp.2
    refine ⟨fun i => a.eval x w i • Lb i + b.eval x w i • La i, fun i => (ha i).mul (hb i), fun A j => ?_⟩
    simp only [DTerm.vjp, Pi.add_apply, hva, hvb, add_apply, smul_apply,
      smul_eq_mul, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring
  | add a b iha ihb =>
    obtain ⟨La, ha, hva⟩ := iha hp.1
    obtain ⟨Lb, hb, hvb⟩ := ihb hp.2
    refine ⟨fun i => La i + Lb i, fun i => (ha i).add (hb i), fun A j => ?_⟩
    simp only [DTerm.vjp, Pi.add_apply, hva, hvb, add_apply, mul_add, Finset.sum_add_distrib]
  | sub a b iha ihb =>
    obtain ⟨La, ha, hva⟩ := iha hp.1
    obtain ⟨Lb, hb, hvb⟩ := ihb hp.2
    refine ⟨fun i => La i - Lb i, fun i => (ha i).sub (hb i), fun A j => ?_⟩
    simp only [DTerm.vjp, Pi.add_apply, hva, hvb, sub_apply, mul_sub, Finset.sum_sub_distrib]
    rw [sub_eq_add_neg, ← Finset.sum_neg_distrib]
    congr 1
    exact Finset.sum_congr rfl fun i _ => by ring
  | sq a iha =>
    obtain ⟨La, ha, hva⟩ := iha hp
    refine ⟨fun i => a.eval x w i • La i + a.eval x w i • La i, fun i => (ha i).mul (ha i), fun A j => ?_⟩
    simp only [DTerm.vjp, hva, add_apply, smul_apply, smul_eq_mul]
    exact Finset.sum_congr rfl fun i _ => by ring
  | rsqrt a iha =>
    obtain ⟨La, ha, hva⟩ := iha hp.1
    refine ⟨fun i => (-1 / 2 * (1 / Real.sqrt (a.eval x w i) * (1 / Real.sqrt (a.eval x w i) *
      (1 / Real.sqrt (a.eval x w i))))) • La i, fun i => ?_, fun A j => ?_⟩
    · exact HasDerivAt.comp_hasFDerivAt (f := fun x' => a.eval x' w i) x (hasDerivAt_rsqrt (hp.2 i)) (ha i)
    · simp only [DTerm.vjp, hva, smul_apply, smul_eq_mul]
      exact Finset.sum_congr rfl fun i _ => by ring
  | mean a iha =>
    obtain ⟨La, ha, hva⟩ := iha hp
    refine ⟨fun _ => (n : ℝ)⁻¹ • ∑ k, La k, fun i => ?_, fun A j => ?_⟩
    · have hs : HasFDerivAt (fun y => ∑ k, a.eval y w k) (∑ k, La k) x :=
        HasFDerivAt.fun_sum (u := Finset.univ) fun k _ => ha k
      have := hs.const_mul (n : ℝ)⁻¹
      simpa only [DTerm.eval, div_eq_inv_mul] using this
    · simp only [DTerm.vjp, hva, smul_apply, _root_.sum_apply, smul_eq_mul]
      simp only [← Finset.mul_sum, ← Finset.sum_mul]
      ring

/-! ### The RMSNorm term is `Ops.rmsnorm`, with the adjoint of `Ops.rmsnormVjp` -/

/-- `x · rsqrt(mean(x²) + ε)`, the shape of the engine's RMSNorm term (`tensor_engine/primitives/norm.py`). -/
def DTerm.rms (q : Rat) : DTerm := .mul .x (.rsqrt (.add (.mean (.sq .x)) (.k q)))

theorem rms_eval (q : Rat) (x w : Fin n → ℝ) (i : Fin n) :
    (DTerm.rms q).eval x w i = Ops.rmsnorm (q : ℝ) x i := by
  simp only [DTerm.rms, DTerm.eval, Ops.rmsnorm_apply, Ops.meanSquare_eq, sq, div_eq_mul_inv, mul_comm, one_mul]

theorem rmsGain_eval (q : Rat) (x w : Fin n → ℝ) (i : Fin n) :
    (DTerm.mul (.rms q) .p).eval x w i = Ops.rmsnormGain (q : ℝ) w x i := by
  simp only [DTerm.eval, rms_eval, Ops.rmsnormGain]

theorem rms_vjp (q : Rat) (x w A : Fin n → ℝ) (j : Fin n) :
    (DTerm.rms q).vjp x w A j = Ops.rmsnormVjp (q : ℝ) A x j := by
  rw [Ops.rmsnormVjp_apply, Ops.meanSquare_eq]
  simp only [DTerm.rms, DTerm.vjp, DTerm.eval, Pi.add_apply, add_zero]
  simp only [sq]
  generalize Real.sqrt ((∑ j, x j * x j) / n + q) = r
  have h : ∀ K : ℝ, ∑ i, A i * x i * (-1 / 2) * K = (∑ i, A i * x i) * (-1 / 2 * K) := fun K => by
    rw [Finset.sum_mul]
    exact Finset.sum_congr rfl fun i _ => by ring
  rw [h]
  ring

theorem rmsGain_vjp (q : Rat) (x w A : Fin n → ℝ) (j : Fin n) :
    (DTerm.mul (.rms q) .p).vjp x w A j = Ops.rmsnormGainVjp (q : ℝ) w A x j := by
  simp only [DTerm.vjp, DTerm.eval, Pi.add_apply, Pi.zero_apply, add_zero, rms_vjp, Ops.rmsnormGainVjp]

theorem rms_pos {q : Rat} (hq : 0 < q) (x w : Fin n → ℝ) : (DTerm.rms q).Pos x w := by
  refine ⟨trivial, ⟨trivial, trivial⟩, fun i => ?_⟩
  have h : 0 < (q : ℝ) := by exact_mod_cast hq
  have hn : 0 ≤ (∑ j, x j * x j) / n := div_nonneg (Finset.sum_nonneg fun j _ => mul_self_nonneg _) n.cast_nonneg
  exact add_pos_of_nonneg_of_pos hn h

/-- `Ops.rmsnormVjp` is the adjoint of the derivative of `Ops.rmsnorm` in its input (for a positive floor), the
    generic theorem at the RMSNorm term. -/
theorem rmsnormVjp_adjoint {q : Rat} (hq : 0 < q) (x : Fin n → ℝ) :
    ∃ L : Fin n → ((Fin n → ℝ) →L[ℝ] ℝ), (∀ i, HasFDerivAt (fun x' => Ops.rmsnorm (q : ℝ) x' i) (L i) x) ∧
      ∀ A j, Ops.rmsnormVjp (q : ℝ) A x j = ∑ i, A i * L i (Pi.single j 1) := by
  obtain ⟨L, hL, hv⟩ := (DTerm.rms q).hasFDerivAt_vjp 0 x (rms_pos hq x 0)
  exact ⟨L, fun i => by simpa only [rms_eval] using hL i, fun A j => by rw [← rms_vjp q x 0 A j, hv]⟩

/-! ### The LayerNorm term is `Ops.layernorm` -/

/-- `x - mean x`. -/
def DTerm.centred : DTerm := .sub .x (.mean .x)

/-- `centred · rsqrt(mean(centred²) + ε)`, the shape of the engine's LayerNorm term. -/
def DTerm.layer (q : Rat) : DTerm := .mul DTerm.centred (.rsqrt (.add (.mean (.sq DTerm.centred)) (.k q)))

theorem layer_eval (q : Rat) (x w : Fin n → ℝ) (i : Fin n) :
    (DTerm.layer q).eval x w i = Ops.layernorm (q : ℝ) x i := by
  simp only [DTerm.layer, DTerm.centred, DTerm.eval, Ops.layernorm, Ops.rmsnorm_apply, Ops.meanSquare_eq,
    Ops.centre_apply, sq, div_eq_mul_inv, mul_comm, one_mul]

theorem layer_vjp (q : Rat) (x w A : Fin n → ℝ) (j : Fin n) :
    (DTerm.layer q).vjp x w A j = Ops.layernormVjp (q : ℝ) A x j := by
  rw [Ops.layernormVjp_apply]
  simp only [DTerm.layer, DTerm.centred, DTerm.vjp, DTerm.eval, Pi.add_apply, add_zero, Ops.rmsnormVjp_apply, Ops.meanSquare_eq, Ops.centre_apply, sq]
  generalize Real.sqrt ((∑ j, (x j - (∑ j, x j) / n) * (x j - (∑ j, x j) / n)) / n + q) = r
  generalize hy : (fun i => x i - (∑ j, x j) / n) = y
  have hy' : ∀ i, x i - (∑ j, x j) / n = y i := fun i => by rw [← hy]
  simp only [hy']
  have h : ∀ K : ℝ, ∑ i, A i * y i * (-1 / 2) * K = (∑ i, A i * y i) * (-1 / 2 * K) := fun K => by
    rw [Finset.sum_mul]
    exact Finset.sum_congr rfl fun i _ => by ring
  simp only [h, Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.sum_mul]
  simp only [Finset.sum_add_distrib, ← Finset.sum_div, ← Finset.sum_mul, ← Finset.mul_sum]
  ring

theorem layerGain_eval (q : Rat) (x w : Fin n → ℝ) (i : Fin n) :
    (DTerm.mul (.layer q) .p).eval x w i = Ops.layernormGain (q : ℝ) w x i := by
  simp only [DTerm.eval, layer_eval, Ops.layernormGain]

theorem layerGain_vjp (q : Rat) (x w A : Fin n → ℝ) (j : Fin n) :
    (DTerm.mul (.layer q) .p).vjp x w A j = Ops.layernormGainVjp (q : ℝ) w A x j := by
  simp only [DTerm.vjp, DTerm.eval, Pi.add_apply, Pi.zero_apply, add_zero, layer_vjp, Ops.layernormGainVjp]

theorem layer_pos {q : Rat} (hq : 0 < q) (x w : Fin n → ℝ) : (DTerm.layer q).Pos x w := by
  refine ⟨⟨trivial, trivial⟩, ⟨⟨⟨trivial, trivial⟩, trivial⟩, fun i => ?_⟩⟩
  have h : 0 < (q : ℝ) := by exact_mod_cast hq
  have hn : 0 ≤ (∑ j, (x j - (∑ k, x k) / n) * (x j - (∑ k, x k) / n)) / n :=
    div_nonneg (Finset.sum_nonneg fun j _ => mul_self_nonneg _) n.cast_nonneg
  exact add_pos_of_nonneg_of_pos hn h

/-- `Ops.layernormVjp` is the adjoint of the derivative of `Ops.layernorm` in its input (for a positive floor). -/
theorem layernormVjp_adjoint {q : Rat} (hq : 0 < q) (x : Fin n → ℝ) :
    ∃ L : Fin n → ((Fin n → ℝ) →L[ℝ] ℝ), (∀ i, HasFDerivAt (fun x' => Ops.layernorm (q : ℝ) x' i) (L i) x) ∧
      ∀ A j, Ops.layernormVjp (q : ℝ) A x j = ∑ i, A i * L i (Pi.single j 1) := by
  obtain ⟨L, hL, hv⟩ := (DTerm.layer q).hasFDerivAt_vjp 0 x (layer_pos hq x 0)
  exact ⟨L, fun i => by simpa only [layer_eval] using hL i, fun A j => by rw [← layer_vjp q x 0 A j, hv]⟩

end TensorEngine.Core.Netsor
