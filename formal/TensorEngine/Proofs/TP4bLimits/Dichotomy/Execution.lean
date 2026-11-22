import TensorEngine.OpsReal
import TensorEngine.Proofs.TP4bLimits.Dichotomy.Exponents
import TensorEngine.Proofs.Programs.OuterAS.Primitive
import TensorEngine.Proofs.Programs.Training.Defs
import TensorEngine.Proofs.Blocks.PLx

open MeasureTheory
open scoped BigOperators

noncomputable section
namespace TensorEngine.TP4bLimits

open Programs.OuterAS

abbrev Rows (B : ℕ) := Fin B → ℝ
abbrev Layer (H : ℕ) := Fin ((H + 1) + 1)
abbrev Draw (H d n : ℕ) := PrimitiveDraw H (d + 1) n

/-- H square matrices give H + 1 hidden layers, including the rectangular input layer. -/
inductive Edge (H d n : ℕ) where
  | input (i : Fin n) (j : Fin d)
  | middle (k : Fin H) (i j : Fin n)
  | output (j : Fin n)

variable {H d n B : ℕ}

def Edge.layer : Edge H d n → Layer H
  | .input _ _ => 0
  | .middle k _ _ => k.succ.castSucc
  | .output _ => Fin.last (H + 1)

def Edge.noise (z : Draw H d n) : Edge H d n → ℝ
  | .input i j => z.1 i j.castSucc
  | .middle k i j => z.2 (k, i, j)
  | .output j => z.1 j (Fin.last d)

abbrev Weights (H d n : ℕ) := Edge H d n → ℝ

def layerSum (u : Weights H d n) (l : Layer H) : ℝ :=
  if h₀ : l.val = 0 then ∑ i, ∑ j, u (.input i j)
  else if h : l.val ≤ H then ∑ i, ∑ j, u (.middle ⟨l.val-1, by omega⟩ i j)
  else ∑ j, u (.output j)

def layerMeanSq (u : Weights H d n) (l : Layer H) : ℝ :=
  layerSum (fun e => u e ^ 2) l / layerSum (d := d) (n := n) (fun _ => 1) l

abbrev Optimizer (H : ℕ) := Layer H → (t : ℕ) → Rows (t + 1) → ℝ

structure Routine (H B : ℕ) where
  η : ℝ
  Q : Optimizer H
  error : ℕ → Rows B → Rows B

structure Smooth (φ : ℝ → ℝ) (R : Routine H B) : Prop where
  diff : Differentiable ℝ φ
  derivative : Blocks.PLx (fun z : Rows 1 => deriv φ (z 0))
  signals : ∀ t a, Blocks.PLx (fun z => R.error t z a)
  optimizer : ∀ l t, Blocks.PLx (R.Q l t)

/-- Concrete forward pass of [eqn:MLP] on all fixed data columns. -/
def preact (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (W : Weights H d n) :
    ℕ → Fin B → Fin n → ℝ
  | 0, a => Ops.linear 1 (fun i j => W (.input i j)) (ξ a)
  | k+1, a => if h : k < H then
      Ops.linear 1 (fun i j => W (.middle ⟨k,h⟩ i j)) (fun j => φ (preact φ ξ W k a j))
    else 0

def logits (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (W : Weights H d n) : Rows B :=
  fun a => Ops.linear 1 (fun _ : Fin 1 => fun j => W (.output j))
    (fun j => φ (preact φ ξ W H a j)) 0

/-- Upstream derivatives at depth H − k, starting at the linear readout. -/
def upstream (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (W : Weights H d n) :
    ℕ → Fin B → Fin n → ℝ
  | 0, _ => fun j => W (.output j)
  | k+1, a => if h : k < H then
      Ops.linearT 1 (fun i j => W (.middle ⟨H-1-k, by omega⟩ i j))
        (fun i => upstream φ ξ W k a i * deriv φ (preact φ ξ W (H-k) a i))
    else 0

def sensitivity (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (W : Weights H d n)
    (k : ℕ) (a : Fin B) (i : Fin n) : ℝ :=
  upstream φ ξ W (H-k) a i * deriv φ (preact φ ξ W k a i)

def jacobian (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (W : Weights H d n)
    (a : Fin B) : Weights H d n
  | .input i j => sensitivity φ ξ W 0 a i * ξ a j
  | .middle k i j => sensitivity φ ξ W (k.val+1) a i * φ (preact φ ξ W k.val a j)
  | .output j => φ (preact φ ξ W H a j)

def optimizerInput (p : AbcdParam (H+1)) (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (R : Routine H B) (t : ℕ) (W : Weights H d n) (e : Edge H d n) : ℝ :=
  (n : ℝ) ^ (p.d e.layer - p.a e.layer) *
    ∑ a, R.error t (logits φ ξ W) a * jacobian φ ξ W a e

def rawUpdate (p : AbcdParam (H+1)) (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (R : Routine H B) (t : ℕ) (past : Fin (t+1) → Weights H d n) (e : Edge H d n) : ℝ :=
  R.Q e.layer t fun s => optimizerInput p φ ξ R s.val (past s) e

/-- Receives both the trainable weight and the tensor of entrywise optimizer outputs. -/
abbrev Divisor (H d : ℕ) :=
  (n : ℕ) → ℕ → Weights H d n → Weights H d n → Layer H → ℝ

def plain (H d : ℕ) : Divisor H d := fun _ _ _ _ _ => 1

def initial (p : AbcdParam (H+1)) (z : Draw H d n) : Weights H d n :=
  fun e => (n : ℝ) ^ (-(p.a e.layer + p.b e.layer)) * e.noise z

/-- History of physical weights, with decay applied once per step [eqn:abcdupdate, eq:update_eqn_grad_clip]. -/
def history (p : AbcdParam (H+1)) (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (R : Routine H B) (lwd : ℝ) (ν : Divisor H d) (z : Draw H d n) :
    (t : ℕ) → Fin (t+1) → Weights H d n
  | 0 => fun _ => initial p z
  | t+1 =>
    let past := history p φ ξ R lwd ν z t
    let W := past (Fin.last t)
    let u := rawUpdate p φ ξ R t past
    let w := fun e : Edge H d n => (n : ℝ) ^ (p.a e.layer) * W e
    Fin.snoc past (fun e => (1-lwd) * W e -
      R.η * (n : ℝ) ^ (-(p.a e.layer + p.c e.layer)) * u e / ν n t w u e.layer)

def trained (p : AbcdParam (H+1)) (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (R : Routine H B) (lwd : ℝ) (ν : Divisor H d) (t : ℕ) (z : Draw H d n) :=
  history p φ ξ R lwd ν z t (Fin.last t)

/-- Plain execution is determined by initialization and physical updates. -/
private theorem history_eq_of_updates (p q : AbcdParam (H+1)) (φ : ℝ → ℝ)
    (ξ : Fin B → Fin d → ℝ) (R : Routine H B) (z : Draw H d n) (t : ℕ)
    (hinit : initial p z = initial q z)
    (hstep : ∀ (s : ℕ) (past : Fin (s+1) → Weights H d n) (e : Edge H d n),
      (n : ℝ) ^ (-(p.a e.layer + p.c e.layer)) * rawUpdate p φ ξ R s past e =
        (n : ℝ) ^ (-(q.a e.layer + q.c e.layer)) * rawUpdate q φ ξ R s past e) :
    history p φ ξ R 0 (plain H d) z t = history q φ ξ R 0 (plain H d) z t := by
  induction t with
  | zero => simp only [history, hinit]
  | succ t ih => simp only [history, ih, plain, div_one, mul_assoc, hstep]

/-- All physical tensors agree on the same primitive draws [stmt:SGDsymmetry]. -/
theorem history_shift (p : AbcdParam (H+1)) (θ : Layer H → ℝ) (φ : ℝ → ℝ)
    (ξ : Fin B → Fin d → ℝ) (R : Routine H B) (z : Draw H d n) (t : ℕ) :
    history (p.shift θ) φ ξ R 0 (plain H d) z t = history p φ ξ R 0 (plain H d) z t := by
  have hab (l : Layer H) : (p.shift θ).a l + (p.shift θ).b l = p.a l + p.b l := by
    change (p.a l + θ l) + (p.b l - θ l) = p.a l + p.b l
    ring
  have hac (l : Layer H) : (p.shift θ).a l + (p.shift θ).c l = p.a l + p.c l := by
    change (p.a l + θ l) + (p.c l - θ l) = p.a l + p.c l
    ring
  have hda (l : Layer H) : (p.shift θ).d l - (p.shift θ).a l = p.d l - p.a l := by
    change (p.d l + θ l) - (p.a l + θ l) = p.d l - p.a l
    ring
  apply history_eq_of_updates
  · funext e
    simp only [initial, hab]
  · intro s past e
    simp only [rawUpdate, optimizerInput, hac, hda]

/-- With SGD the physical step has exponent −2a − (c−d) [eqn:abc_reduction]. -/
theorem sgd_reduction (p : AbcdParam (H+1)) (l : Layer H) (hn : 0 < n) (g : ℝ) :
    (n : ℝ) ^ (-(p.a l + p.c l)) * ((n : ℝ) ^ (p.d l - p.a l) * g) =
      (n : ℝ) ^ (-(2 * p.toSgd.a l + p.toSgd.c l)) * g := by
  have hn' : (0 : ℝ) < (n : ℝ) := by exact_mod_cast hn
  have hexp : -(p.a l + p.c l) + (p.d l - p.a l) =
      -(2 * p.toSgd.a l + p.toSgd.c l) := by
    change -(p.a l + p.c l) + (p.d l - p.a l) = -(2 * p.a l + (p.c l - p.d l))
    ring
  rw [← mul_assoc, ← Real.rpow_add hn', hexp]

/-- Executing the reduced abc schedule produces identical SGD trajectories [eqn:abc_reduction]. -/
theorem sgd_history (p : AbcdParam (H+1)) (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (η : ℝ) (ε : ℕ → Rows B → Rows B) (hn : 0 < n) (z : Draw H d n) (t : ℕ) :
    let R : Routine H B := ⟨η, fun _ s g => g (Fin.last s), ε⟩
    let abc := p.toSgd
    history p φ ξ R 0 (plain H d) z t =
      history ⟨abc.a, abc.b, abc.c, 0⟩ φ ξ R 0 (plain H d) z t := by
  let R : Routine H B := ⟨η, fun _ s g => g (Fin.last s), ε⟩
  let q : AbcdParam (H+1) := ⟨p.toSgd.a, p.toSgd.b, p.toSgd.c, 0⟩
  change history p φ ξ R 0 (plain H d) z t = history q φ ξ R 0 (plain H d) z t
  apply history_eq_of_updates
  · rfl
  · intro s past e
    let W : Weights H d n := past (Fin.last s)
    let g : ℝ := ∑ a, ε s (logits φ ξ W) a * jacobian φ ξ W a e
    calc
      _ = (n : ℝ) ^ (-(2 * p.toSgd.a e.layer + p.toSgd.c e.layer)) * g :=
        sgd_reduction p e.layer hn g
      _ = (n : ℝ) ^ (-(2 * q.toSgd.a e.layer + q.toSgd.c e.layer)) * g := by
        change (n : ℝ) ^ (-(2 * p.toSgd.a e.layer + p.toSgd.c e.layer)) * g =
          (n : ℝ) ^ (-(2 * p.toSgd.a e.layer + (p.toSgd.c e.layer - 0))) * g
        rw [sub_zero]
      _ = _ := (sgd_reduction q e.layer hn g).symm

/-- Moving a common positive gradient multiplier to the inside-root ε [TP4b:620–624, eqn:Qexample]. -/
theorem adaptive_epsilon_rescale (m v ε k : ℝ) (hv : 0 ≤ v) (hk : 0 < k) :
    (k*m) / Real.sqrt (k^2*v + ε^2) = m / Real.sqrt (v + (ε/k)^2) := by
  have hε : (ε / k) * k = ε := div_mul_cancel₀ ε hk.ne'
  have hrad : k ^ 2 * v + ε ^ 2 = k ^ 2 * (v + (ε / k) ^ 2) := calc
    k ^ 2 * v + ε ^ 2 = k ^ 2 * v + ((ε / k) * k) ^ 2 := by rw [hε]
    _ = k ^ 2 * (v + (ε / k) ^ 2) := by ring
  have hnonneg : 0 ≤ v + (ε / k) ^ 2 := add_nonneg hv (sq_nonneg _)
  rw [hrad, Real.sqrt_mul' _ hnonneg, Real.sqrt_sq hk.le]
  exact mul_div_mul_left m (Real.sqrt (v + (ε / k) ^ 2)) hk.ne'

/-- The one-hidden-layer forward pass agrees with the shipped Training convention [eqn:MLP]. -/
theorem shallow_training_readout (φ : ℝ → ℝ) (m : ℝ) (U : Fin n → Fin d → ℝ)
    (v : Fin n → ℝ) (ξ : Fin d → ℝ) :
    let W : Weights 0 d n := fun e => match e with
      | .input i j => (1 / Real.sqrt d) * U i j
      | .middle k _ _ => Fin.elim0 k
      | .output j => m * v j
    logits φ (fun _ : Fin 1 => ξ) W 0 = Programs.Training.out φ m U v ξ := by
  intro W
  have scale_linear {r s : ℕ} (c : ℝ) (A : Fin r → Fin s → ℝ) (x : Fin s → ℝ)
      (i : Fin r) : Ops.linear 1 (fun i j => c * A i j) x i = Ops.linear c A x i := by
    simp only [Ops.linear_apply, mul_one, Finset.sum_mul]
    exact Finset.sum_congr rfl fun j _ => by ring
  have hpre (i : Fin n) :
      preact φ (fun _ : Fin 1 => ξ) W 0 0 i = Programs.Training.hid U ξ i := by
    rw [preact, Programs.Training.hid]
    exact scale_linear (1 / Real.sqrt d) U ξ i
  simp only [logits, Programs.Training.out, hpre]
  exact scale_linear m (fun _ : Fin 1 => v) (fun j => φ (Programs.Training.hid U ξ j)) 0

end TensorEngine.TP4bLimits
