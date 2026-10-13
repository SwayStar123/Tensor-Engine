/- The Gaussian attention witness, part 2: measurability of the witness network's quantities (every coordinate of every
   tensor and every change is a measurable function of the draw), the mean squares used by the events and the
   integrability hypotheses. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.TrainedAttention.GaussNet

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option maxHeartbeats 8000000

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.TrainedAttn.Gw

open Exp Claims TensorEngine.Rules Ops Trained.Witness

variable [Cfg]

theorem meas_Ze (N : ℝ) (i j) : Measurable (Ze N i j) := measurable_pi_apply _
theorem meas_Zq (N : ℝ) (i j) : Measurable (Zq N i j) := measurable_pi_apply _
theorem meas_Zk (N : ℝ) (i j) : Measurable (Zk N i j) := measurable_pi_apply _
theorem meas_Zv (N : ℝ) (i j) : Measurable (Zv N i j) := measurable_pi_apply _
theorem meas_Zo (N : ℝ) (i j) : Measurable (Zo N i j) := measurable_pi_apply _
theorem meas_Zu (N : ℝ) (i j) : Measurable (Zu N i j) := measurable_pi_apply _
attribute [fun_prop] meas_Ze meas_Zq meas_Zk meas_Zv meas_Zo meas_Zu

/-- The token one-hots are constants. -/
theorem x_net (N : ℝ) (ω : Om N) (s : Fin (T N)) : (net N ω).x s = onehot (⟨s.1, s.2⟩ : Fin (V N)) := rfl

theorem meas_h (N : ℝ) (s : Fin (T N)) (i) : Measurable (fun ω : Om N => (net N ω).h s i) := by
  simp only [Inst.h, x_net, linear_apply]
  show Measurable fun ω : Om N => (∑ j, p.sE N * Ze N i j ω * onehot (⟨s.1, s.2⟩ : Fin (V N)) j) * p.ke N
  fun_prop
attribute [fun_prop] meas_h

/-! ### the constant fields -/

section Consts

variable (N : ℝ) (ω : Om N)

@[simp] theorem net_eps : (net N ω).eps = 1 := rfl
@[simp] theorem net_epsf : (net N ω).epsf = 1 := rfl
@[simp] theorem net_Γ (i) : (net N ω).Γ i = 1 := rfl
@[simp] theorem net_Γf (i) : (net N ω).Γf i = 1 := rfl
@[simp] theorem net_dΓ (i) : (net N ω).dΓ i = -1 / 2 := rfl
@[simp] theorem net_dΓf (i) : (net N ω).dΓf i = -1 / 2 := rfl
@[simp] theorem net_ke : (net N ω).ke = 1 := rfl
@[simp] theorem net_kq : (net N ω).kq = 1 := rfl
@[simp] theorem net_kk : (net N ω).kk = 1 := rfl
@[simp] theorem net_kv : (net N ω).kv = 1 := rfl
@[simp] theorem net_ko : (net N ω).ko = 1 := rfl
@[simp] theorem net_ku : (net N ω).ku = 1 := rfl
@[simp] theorem net_κ : (net N ω).κ = 1 / (D N : ℝ) := rfl
@[simp] theorem net_qr : (net N ω).qr = qpos N := rfl
@[simp] theorem net_We (i j) : (net N ω).We i j = Ze N i j ω := by simp [net, inst, p]
@[simp] theorem net_Wq (i j) : (net N ω).Wq i j = (Real.sqrt N)⁻¹ * Zq N i j ω := rfl
@[simp] theorem net_Wk (i j) : (net N ω).Wk i j = (Real.sqrt N)⁻¹ * Zk N i j ω := rfl
@[simp] theorem net_Wv (i j) : (net N ω).Wv i j = (Real.sqrt N)⁻¹ * Zv N i j ω := rfl
@[simp] theorem net_Wo (i j) : (net N ω).Wo i j = (Real.sqrt N)⁻¹ * Zo N i j ω := rfl
@[simp] theorem net_Wu (i j) : (net N ω).Wu i j = N⁻¹ * Zu N i j ω := rfl
@[simp] theorem net_Ge (i j) : (net N ω).Ge i j = -1 / 2 := rfl
@[simp] theorem net_dWe (i j) : (net N ω).dWe i j = -1 / 2 := rfl
@[simp] theorem net_Gq (i j) : (net N ω).Gq i j = -(ee N) / 2 := rfl
@[simp] theorem net_dWq (i j) : (net N ω).dWq i j = -(ee N) / 2 := rfl
@[simp] theorem net_Gk (i j) : (net N ω).Gk i j = -(ee N) / 2 := rfl
@[simp] theorem net_dWk (i j) : (net N ω).dWk i j = -(ee N) / 2 := rfl
@[simp] theorem net_Gv (i j) : (net N ω).Gv i j = -(ee N) / 2 := rfl
@[simp] theorem net_dWv (i j) : (net N ω).dWv i j = -(ee N) / 2 := rfl
@[simp] theorem net_Go (i j) : (net N ω).Go i j = -(ee N) / 2 := rfl
@[simp] theorem net_dWo (i j) : (net N ω).dWo i j = -(ee N) / 2 := rfl
@[simp] theorem net_Gu (i j) : (net N ω).Gu i j = -(ee N) / 2 := rfl
@[simp] theorem net_dWu (i j) : (net N ω).dWu i j = -(ee N) / 2 := rfl

end Consts

/-! ### the layers -/

theorem meas_dh (N : ℝ) (c : Fin 3) (s : Fin (T N)) (i) : Measurable (fun ω : Om N => (net N ω).dh c s i) := by
  fin_cases c <;> simp [Inst.dh, lchg, x_net, noIn] <;> fun_prop
attribute [fun_prop] meas_dh

theorem meas_xh (N : ℝ) (s : Fin (T N)) (i) : Measurable (fun ω : Om N => (net N ω).xh s i) := by
  simp only [Inst.xh, rmsnormGain_apply, meanSquare_eq, net_eps, net_Γ]
  fun_prop
attribute [fun_prop] meas_xh

theorem meas_dxh (N : ℝ) (c : Fin 3) (s : Fin (T N)) (i) : Measurable (fun ω : Om N => (net N ω).dxh c s i) := by
  fin_cases c <;> simp [Inst.dxh, nchg, rmsnormGain_apply, meanSquare_eq] <;> fun_prop
attribute [fun_prop] meas_dxh

theorem meas_q (N : ℝ) (i) : Measurable (fun ω : Om N => (net N ω).q i) := by
  simp only [Inst.q, linear_apply, net_Wq, net_kq, net_qr]
  fun_prop
attribute [fun_prop] meas_q

theorem meas_k (N : ℝ) (s : Fin (T N)) (i) : Measurable (fun ω : Om N => (net N ω).k s i) := by
  simp only [Inst.k, linear_apply, net_Wk, net_kk]
  fun_prop
attribute [fun_prop] meas_k

theorem meas_v (N : ℝ) (s : Fin (T N)) (i) : Measurable (fun ω : Om N => (net N ω).v s i) := by
  simp only [Inst.v, linear_apply, net_Wv, net_kv]
  fun_prop
attribute [fun_prop] meas_v

theorem meas_dq (N : ℝ) (c : Fin 3) (i) : Measurable (fun ω : Om N => (net N ω).dq c i) := by
  fin_cases c <;> simp [Inst.dq, lchg, net_Wq, net_kq, net_qr] <;> fun_prop
attribute [fun_prop] meas_dq

theorem meas_dk (N : ℝ) (c : Fin 3) (s : Fin (T N)) (i) : Measurable (fun ω : Om N => (net N ω).dk c s i) := by
  fin_cases c <;> simp [Inst.dk, lchg, net_Wk, net_kk] <;> fun_prop
attribute [fun_prop] meas_dk

theorem meas_dv (N : ℝ) (c : Fin 3) (s : Fin (T N)) (i) : Measurable (fun ω : Om N => (net N ω).dv c s i) := by
  fin_cases c <;> simp [Inst.dv, lchg, net_Wv, net_kv] <;> fun_prop
attribute [fun_prop] meas_dv

theorem meas_S (N : ℝ) (hd : Fin (H N)) (s : Fin (T N)) : Measurable (fun ω : Om N => (net N ω).S hd s) := by
  simp only [Inst.S, headDot, net_κ]
  fun_prop
attribute [fun_prop] meas_S

theorem meas_dS (N : ℝ) (c : Fin 3) (hd : Fin (H N)) (s : Fin (T N)) :
    Measurable (fun ω : Om N => (net N ω).dS c hd s) := by
  simp only [Inst.dS, headDot, net_κ]
  fun_prop
attribute [fun_prop] meas_dS

/-- The causal softmax row of measurable scores is measurable. -/
theorem meas_softmax {Ω : Type*} [MeasurableSpace Ω] {T : ℕ} (qr : Fin T) (sc : Fin T → Ω → ℝ)
    (hsc : ∀ j, Measurable (sc j)) (s : Fin T) :
    Measurable (fun ω => causalSoftmaxRow qr (fun j => sc j ω) s) := by
  simp only [causalSoftmaxRow_eq]
  split_ifs
  · refine Measurable.div (Real.measurable_exp.comp (hsc s)) (Finset.measurable_sum _ fun j _ => ?_)
    split_ifs
    · exact Real.measurable_exp.comp (hsc j)
    · exact measurable_const
  · exact measurable_const

theorem meas_P (N : ℝ) (hd : Fin (H N)) (s : Fin (T N)) : Measurable (fun ω : Om N => (net N ω).P hd s) :=
  meas_softmax _ _ (fun j => meas_S N hd j) s
attribute [fun_prop] meas_P

theorem meas_dP (N : ℝ) (c : Fin 3) (hd : Fin (H N)) (s : Fin (T N)) :
    Measurable (fun ω : Om N => (net N ω).dP c hd s) := by
  simp only [Inst.dP]
  exact (meas_softmax _ (fun j ω => (net N ω).S hd j + (net N ω).dS c hd j)
    (fun j => (meas_S N hd j).add (meas_dS N c hd j)) s).sub (meas_P N hd s)
attribute [fun_prop] meas_dP

theorem meas_Z (N : ℝ) (i) : Measurable (fun ω : Om N => (net N ω).Z i) := by
  simp only [Inst.Z]
  fun_prop
attribute [fun_prop] meas_Z

theorem meas_dZ (N : ℝ) (c : Fin 3) (i) : Measurable (fun ω : Om N => (net N ω).dZ c i) := by
  simp only [Inst.dZ]
  fun_prop
attribute [fun_prop] meas_dZ

theorem meas_o (N : ℝ) (i) : Measurable (fun ω : Om N => (net N ω).o i) := by
  simp only [Inst.o, linear_apply, net_Wo, net_ko]
  fun_prop
attribute [fun_prop] meas_o

theorem meas_dO (N : ℝ) (c : Fin 3) (i) : Measurable (fun ω : Om N => (net N ω).dO c i) := by
  fin_cases c <;> simp [Inst.dO, lchg, net_Wo, net_ko] <;> fun_prop
attribute [fun_prop] meas_dO

theorem meas_res (N : ℝ) (i) : Measurable (fun ω : Om N => (net N ω).res i) := by
  simp only [Inst.res, net_qr]
  fun_prop
attribute [fun_prop] meas_res

theorem meas_dres (N : ℝ) (c : Fin 3) (i) : Measurable (fun ω : Om N => (net N ω).dres c i) := by
  simp only [Inst.dres, net_qr]
  fun_prop
attribute [fun_prop] meas_dres

theorem meas_y (N : ℝ) (i) : Measurable (fun ω : Om N => (net N ω).y i) := by
  simp only [Inst.y, rmsnormGain_apply, meanSquare_eq, net_epsf, net_Γf]
  fun_prop
attribute [fun_prop] meas_y

theorem meas_dy (N : ℝ) (c : Fin 3) (i) : Measurable (fun ω : Om N => (net N ω).dy c i) := by
  fin_cases c <;> simp [Inst.dy, nchg, rmsnormGain_apply, meanSquare_eq] <;> fun_prop
attribute [fun_prop] meas_dy

theorem meas_lg (N : ℝ) (i) : Measurable (fun ω : Om N => (net N ω).lg i) := by
  simp only [Inst.lg, linear_apply, net_Wu, net_ku]
  fun_prop
attribute [fun_prop] meas_lg

/-- Mean squares of measurable coordinates are measurable. -/
theorem meas_ms {Ω : Type*} [MeasurableSpace Ω] {n : ℕ} (f : Ω → Fin n → ℝ) (hf : ∀ i, Measurable fun ω => f ω i) :
    Measurable fun ω => meanSquare n (f ω) := by
  simp only [meanSquare_eq]
  exact (Finset.measurable_sum _ fun i _ => (hf i).pow_const 2).div_const _

theorem meas_msHT {Ω : Type*} [MeasurableSpace Ω] {H T : ℕ} (f : Ω → Fin H → Fin T → ℝ)
    (hf : ∀ hd s, Measurable fun ω => f ω hd s) : Measurable fun ω => msHT (f ω) := by
  unfold msHT
  exact (Finset.measurable_sum _ fun hd _ => Finset.measurable_sum _ fun s _ => (hf hd s).pow_const 2).div_const _

end TensorEngine.Rules.TrainedAttn.Gw
