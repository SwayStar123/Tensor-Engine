/- Width-ray transport of the rendered Rule groups. The graph supplies the
   AdamNet instructions and outer gradients; this is a change of coordinates
   on that graph, not a proof that a particular trace compiled correctly. -/
import TensorEngine.Proofs.AdamNet.GaugeRun
import Mathlib.Analysis.SpecialFunctions.Pow.Real

open Finset

noncomputable section

namespace TensorEngine.Programs.AdamNet

open AttentionAdam

/-- Stored init, forward multiplier, lr, ε (outside the root), AdamW wd. -/
structure Powers where
  a : ℝ
  m : ℝ
  c : ℝ
  e : ℝ
  w : ℝ

/-- h is 1/2 for matrix blocks, 0 for vectors. The normalized graph
    contracts with n⁻ʳ (r=1/2 matrix, 0 lookup/gain, 1 readout). -/
def Powers.Fits (p : Powers) (h r : ℝ) : Prop :=
  p.a + p.m = -r ∧ p.c = p.a - h ∧ p.e = -(1 + h) - p.a ∧ p.w = -p.c

/-- For monomials, matching the effective init, step, gradient damping and
    decay multiplier at even one expansion x > 1 is equivalent to Fits.
    This is necessity for the coefficient table, not a generic trajectory
    identifiability claim (e.g. a zero base lr hides its exponent). -/
theorem Powers.fits_iff (p : Powers) (h r : ℝ) {x : ℝ} (hx : 1 < x) :
    p.Fits h r ↔
      x ^ p.a * x ^ p.m = 1 / x ^ r ∧ x ^ p.c / x ^ p.a = 1 / x ^ h ∧
      x ^ p.e * x ^ p.a = 1 / (x * x ^ h) ∧ x ^ p.c * x ^ p.w = 1 := by
  have hp := zero_lt_one.trans hx
  have he : x * x ^ h = x ^ (1+h) := by rw [Real.rpow_add hp, Real.rpow_one]
  rw [← Real.rpow_add hp, ← Real.rpow_sub hp, ← Real.rpow_add hp, he, ← Real.rpow_add hp]
  have hw : x ^ (p.c + p.w) = 1 ↔ p.c + p.w = 0 := by
    simpa only [Real.rpow_zero] using
      (Real.rpow_right_inj (y := p.c + p.w) (z := 0) hp hx.ne')
  simp only [hw, one_div, ← Real.rpow_neg hp.le, Real.rpow_right_inj hp hx.ne', Fits]
  constructor <;> rintro ⟨ha,hc,he',hw'⟩ <;> exact ⟨ha, by linarith, by linarith, by linarith⟩

/-- The three distinct tuples in the width projection of the dense run.
    Varying the multiplier also covers redistributing powers to storage. -/
theorem rendered_fits (m : ℝ) :
    (Powers.mk (-1/2-m) m (-1-m) (-1+m) (1+m)).Fits (1/2) (1/2) ∧
    (Powers.mk (-m) m (-m) (-1+m) m).Fits 0 0 ∧
    (Powers.mk (-1-m) m (-1-m) m (1+m)).Fits 0 1 := by
  simp only [Powers.Fits]
  constructor
  · exact ⟨by ring, by ring, by ring, by ring⟩
  constructor <;> exact ⟨by ring, by ring, by ring, by ring⟩

/-- One unit of normalized weight costs σ at the reference width. Include
    σ times the base multiplier in the width-independent graph constants. -/
structure Group extends Powers where
  σ : ℝ
  pos : 0 < σ

namespace Group

variable (p : Group) (n : ℕ)

def unit := p.σ * (n : ℝ) ^ p.a

/-- Convert the effective parameter to the argument of a normalized
    contraction, undoing its built-in n⁻ʳ and reference unit. -/
def read (r : ℝ) := (n : ℝ) ^ r * (n : ℝ) ^ p.m / p.σ

def lr (η : ℝ) := η * p.σ * (n : ℝ) ^ p.c

def eps (ε : ℝ) := ε / p.σ * (n : ℝ) ^ p.e

def wd (decay : ℝ) := decay / p.σ * (n : ℝ) ^ p.w

variable {n} (hn : 0 < n)
include hn

lemma unit_pos : 0 < p.unit n := mul_pos p.pos (Real.rpow_pos_of_pos (by positivity) _)

lemma coeffs {h r : ℝ} (hf : p.Fits h r) (η ε decay : ℝ) :
    p.read n r = 1 / p.unit n ∧
    p.lr n η = p.unit n * (η / (n : ℝ) ^ h) ∧
    p.eps n ε = ε / (n * (n : ℝ) ^ h) / p.unit n ∧
    p.lr n η * p.wd n decay = η * decay := by
  have hx : (0 : ℝ) < n := by positivity
  have hu := p.pos
  have ha := Real.rpow_pos_of_pos hx p.a
  have hh := Real.rpow_pos_of_pos hx h
  have hc := Real.rpow_pos_of_pos hx p.c
  obtain ⟨hm, hl, he, hw⟩ := hf
  unfold read lr eps wd unit
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [← Real.rpow_add hx, show r + p.m = -p.a by linarith, Real.rpow_neg hx.le]
    ring
  · rw [hl, Real.rpow_sub hx]
    ring
  · rw [he, Real.rpow_sub hx, Real.rpow_neg hx.le, Real.rpow_add hx, Real.rpow_one]
    ring
  · rw [hw, Real.rpow_neg hx.le]
    field_simp

end Group

/-- Matrix blocks always use the √n divisor. The compiler specifies a
    vector's divisor: e.g. readout columns in a moment, embeddings as rows. -/
structure Gauge (Mat Vec : Type) where
  mat : Mat → Group
  vec : Vec → Group
  divisor : Vec → ℝ

variable {Tag Mat Vec : Type} {n : ℕ}

namespace Gauge

variable (P : Gauge Mat Vec)

structure Fits : Prop where
  mat : ∀ k, (P.mat k).Fits (1/2) (1/2)
  vec : ∀ v, (P.vec v).Fits 0 (P.divisor v)

/-- All three state fields transform, including the uncorrected second EMA. -/
def store {d : ℕ} (u : ℝ) (M : MatrixState n d) : MatrixState n d where
  weight := fun i j => u * M.weight i j
  first := fun i j => M.first i j / u
  second := fun i j => M.second i j / u ^ 2

def stored (S : State Mat Vec n) : State Mat Vec n where
  mat := fun k => store ((P.mat k).unit n) (S.mat k)
  vec := fun v => store ((P.vec v).unit n) (S.vec v)

def W (S : State Mat Vec n) (k : Mat) (i j : Fin n) :=
  (P.mat k).read n (1/2) * S.W k i j

def w (S : State Mat Vec n) (v : Vec) (i : Fin n) :=
  (P.vec v).read n (P.divisor v) * S.w v i

theorem views (hn : 0 < n) (hf : P.Fits) (S : State Mat Vec n) :
    P.W (P.stored S) = S.W ∧ P.w (P.stored S) = S.w := by
  constructor
  · funext k i j
    simp only [W, State.W, stored, store, ((P.mat k).coeffs hn (hf.mat k) 0 0 0).1]
    have := (P.mat k).unit_pos hn
    field_simp
  · funext v i
    simp only [w, State.w, stored, store, ((P.vec v).coeffs hn (hf.vec v) 0 0 0).1]
    have := (P.vec v).unit_pos hn
    field_simp

/-- On arbitrary stored weights (even before transport), these are the
    executed linear maps with the rendered multiplier, both orientations. -/
theorem matrix_reads (hn : 0 < n) (S : State Mat Vec n) (k : Mat) (x : Fin n → ℝ) :
    let μ := (n : ℝ) ^ (P.mat k).m / (P.mat k).σ
    Ops.linear (1 / Real.sqrt n) (P.W S k) x = Ops.linear μ (S.W k) x ∧
    Ops.linearT (1 / Real.sqrt n) (P.W S k) x = Ops.linearT μ (S.W k) x := by
  intro μ
  have hx : (0 : ℝ) < n := by positivity
  have hσ := (P.mat k).pos
  have he (i j : Fin n) : P.W S k i j = Real.sqrt n * μ * S.W k i j := by
    simp only [W, Group.read, Real.sqrt_eq_rpow, μ]
    ring
  constructor <;> funext i <;>
    simp only [Ops.linear_apply, Ops.linearT_apply, he, Finset.sum_mul] <;>
    refine sum_congr rfl fun j _ => ?_ <;> field_simp

/-- In particular, with divisor 1 a vector readout is a sum, not a
    mean of weights that were already scaled down by the engine. -/
theorem vector_read (hn : 0 < n) (S : State Mat Vec n) (v : Vec) (x : Fin n → ℝ) :
    (∑ i, P.w S v i * x i) / (n : ℝ) ^ P.divisor v =
      (n : ℝ) ^ (P.vec v).m / (P.vec v).σ * ∑ i, S.w v i * x i := by
  have := (P.vec v).pos
  have := Real.rpow_pos_of_pos (show (0 : ℝ) < n by positivity) (P.divisor v)
  rw [Finset.sum_div, Finset.mul_sum]
  refine sum_congr rfl fun i _ => ?_
  unfold w Group.read
  field_simp

private lemma scaled_step {d : ℕ} (a : AdamMlp.Cfg) (s : Clock) (η h r : ℝ)
    (p : Group) (hn : 0 < n) (hf : p.Fits h r) (t : ℕ)
    (G : Fin n → Fin d → ℝ) (M : MatrixState n d) :
    adamW { a with ε := p.eps n a.ε } (p.lr n η * s.rate t)
      (1 - p.lr n η * s.rate t * p.wd n (s.decay t)) t
      (fun i j => p.read n r * (G i j / (n * (n : ℝ) ^ h))) (store (p.unit n) M) =
    store (p.unit n) (adamW { a with ε := a.ε / (n * (n : ℝ) ^ h) }
      (η / (n : ℝ) ^ h * s.rate t) (s.keep η t) t
      (fun i j => G i j / (n * (n : ℝ) ^ h)) M) := by
  obtain ⟨hr, hl, he, hd⟩ := p.coeffs hn hf η a.ε (s.decay t)
  have hk : 1 - p.lr n η * s.rate t * p.wd n (s.decay t) = s.keep η t := by
    rw [mul_right_comm, hd, Clock.keep, mul_right_comm]
  rw [hk, hr, hl, he]
  let g := fun i j => G i j / (n * (n : ℝ) ^ h)
  have h1 (i j) : a.β₁ * (M.first i j / p.unit n) + (1 - a.β₁) * (1 / p.unit n * g i j) =
      (a.β₁ * M.first i j + (1 - a.β₁) * g i j) / p.unit n := by ring
  have h2 (i j) : a.β₂ * (M.second i j / p.unit n ^ 2) +
      (1 - a.β₂) * (1 / p.unit n * g i j * (1 / p.unit n * g i j)) =
      (a.β₂ * M.second i j + (1 - a.β₂) * (g i j * g i j)) / p.unit n ^ 2 := by ring
  simp only [g] at h1 h2
  simp only [adamW, matrixStep, store, h1, h2, AdamMlp.adamUpd_scale' _ _ _ _ (p.unit_pos hn)]
  congr 1
  funext i j
  ring

end Gauge

namespace Net

variable [Fintype Tag] (net : Net Tag Mat Vec) (P : Gauge Mat Vec) (s : Schedule Mat Vec)

def rawMatGrad (S : State Mat Vec n) (k : Mat) (i j : Fin n) :=
  (P.mat k).read n (1/2) * (net.mOuterW (P.W S) (P.w S) k i j / (n * Real.sqrt n))

def rawVecGrad (S : State Mat Vec n) (v : Vec) (i : Fin n) :=
  (P.vec v).read n (P.divisor v) * (net.vOuterW (P.W S) (P.w S) v i / n)

/-- If the compiler got the normalized graph's outer gradients right, the
    gradients passed to the optimizer differentiate the objective on stored
    parameters. This needs no exponent relations, or regularity away from S. -/
theorem raw_gradient [Fintype Mat] [Fintype Vec] (S : State Mat Vec n)
    (loss : (Mat → Fin n → Fin n → ℝ) → (Vec → Fin n → ℝ) → ℝ)
    (hg : ∀ U V, HasDerivAt (fun z : ℝ => loss (P.W S + z • U) (P.w S + z • V))
      ((∑ k, ∑ i, ∑ j, net.mOuterW (P.W S) (P.w S) k i j * U k i j) / (n * Real.sqrt n) +
        (∑ v, ∑ i, net.vOuterW (P.W S) (P.w S) v i * V v i) / n) 0)
    (U : Mat → Fin n → Fin n → ℝ) (V : Vec → Fin n → ℝ) :
    HasDerivAt (fun z : ℝ => loss
      (fun k i j => (P.mat k).read n (1/2) * (S.W k i j + z * U k i j))
      (fun v i => (P.vec v).read n (P.divisor v) * (S.w v i + z * V v i)))
      ((∑ k, ∑ i, ∑ j, net.rawMatGrad P S k i j * U k i j) +
        ∑ v, ∑ i, net.rawVecGrad P S v i * V v i) 0 := by
  let dW := fun k i j => (P.mat k).read n (1/2) * U k i j
  let dw := fun v i => (P.vec v).read n (P.divisor v) * V v i
  have hM (z : ℝ) : (fun k i j => (P.mat k).read n (1/2) * (S.W k i j + z * U k i j)) =
      P.W S + z • dW := by
    funext k i j
    simp only [Gauge.W, Pi.add_apply, Pi.smul_apply, smul_eq_mul, dW]
    ring
  have hv (z : ℝ) : (fun v i => (P.vec v).read n (P.divisor v) * (S.w v i + z * V v i)) =
      P.w S + z • dw := by
    funext v i
    simp only [Gauge.w, Pi.add_apply, Pi.smul_apply, smul_eq_mul, dw]
    ring
  simp_rw [hM, hv]
  refine (hg dW dw).congr_deriv ?_
  simp only [Finset.sum_div]
  simp only [rawMatGrad, rawVecGrad, dW, dw, div_eq_mul_inv, mul_comm, mul_assoc, mul_left_comm]

/-- Rendered dense AdamW step in *stored* units. Both outer gradients
    come from the pass on the pre-step weights. Multiplying by the
    parameter read factor is the pullback of that linear read. -/
def rawStep (t : ℕ) (S : State Mat Vec n) : State Mat Vec n where
  mat := fun k =>
    let p := P.mat k
    let lr := p.lr n (net.mlr k) * (s.mat k).rate t
    adamW (net.acfg (p.eps n (net.meps k))) lr (1 - lr * p.wd n ((s.mat k).decay t)) t
      (net.rawMatGrad P S k)
      (S.mat k)
  vec := fun v =>
    let p := P.vec v
    let lr := p.lr n (net.vlr v) * (s.vec v).rate t
    adamW (net.acfg (p.eps n (net.veps v))) lr (1 - lr * p.wd n ((s.vec v).decay t)) t
      (fun i _ => net.rawVecGrad P S v i) (S.vec v)

variable (W : Mat → Fin n → Fin n → ℝ) (g : Vec → Fin n → ℝ)

def rawRun : ℕ → State Mat Vec n
  | 0 => { mat := fun k => matrixInit fun i j => (P.mat k).unit n * W k i j
           vec := fun v => matrixInit fun i _ => (P.vec v).unit n * net.initVec g v i }
  | t+1 => net.rawStep P s t (rawRun t)

/-- Exact conjugacy of the *whole* trained state, all widths and draws. -/
theorem gauge_transport (hn : 0 < n) (hf : P.Fits) (t : ℕ) :
    net.rawRun P s W g t = P.stored (net.runW s W g t) := by
  induction t with
  | zero =>
    simp [rawRun, runW, init, matrixInit, Gauge.stored, Gauge.store]
    exact ⟨rfl, rfl⟩
  | succ t ih =>
    rw [rawRun, ih, runW]
    let S := net.runW s W g t
    obtain ⟨hW, hw⟩ := P.views hn hf S
    unfold rawStep rawMatGrad rawVecGrad
    rw [hW, hw]
    refine congrArg₂ State.mk (funext fun k => ?_) (funext fun v => ?_)
    · have h := Gauge.scaled_step (net.acfg (net.meps k)) (s.mat k) (net.mlr k) (1/2) (1/2)
        (P.mat k) hn (hf.mat k) t (net.mOuterW S.W S.w k) (S.mat k)
      rw [← Real.sqrt_eq_rpow] at h
      exact h
    · have h := Gauge.scaled_step (net.acfg (net.veps v)) (s.vec v) (net.vlr v) 0 (P.divisor v)
        (P.vec v) hn (hf.vec v) t (fun i _ => net.vOuterW S.W S.w v i) (S.vec v)
      simp only [Real.rpow_zero, mul_one, div_one] at h
      exact h

/-- One trained read, with a deterministic signal unit (e.g. 1/n
    for a backward cotangent). -/
def rawRow (t : ℕ) (e : RE Tag Vec) (u : ℝ) (i : Fin n) :=
  let S := net.rawRun P s W g t
  u * net.reW (P.W S) (P.w S) e i

theorem gauge_row (hn : 0 < n) (hf : P.Fits) (t : ℕ) (e : RE Tag Vec) (u : ℝ) (i : Fin n) :
    net.rawRow P s W g t e u i = u * net.reW (net.runW s W g t).W (net.runW s W g t).w e i := by
  obtain ⟨hW, hw⟩ := P.views hn hf (net.runW s W g t)
  simp only [rawRow, net.gauge_transport P s W g hn hf, hW, hw]

end Net

end TensorEngine.Programs.AdamNet
