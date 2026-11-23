import Batteries.Tactic.OpenPrivate
import TensorEngine.Proofs.TP4Class.Analytic.Observables
import TensorEngine.Proofs.TP4Class.MlpSgd
import TensorEngine.Soundness.Blocks
import TensorEngine.Soundness.GradBasic

open MeasureTheory ProbabilityTheory

noncomputable section
namespace TensorEngine.TP4Class.Analytic

variable {k d n : ℕ}

def parameters (w : Weights k d n) : Soundness.Par (k + 1) d n → ℝ
  | .inl (i, j) => w.input i j
  | .inr (.inl (l, i, j)) => w.hidden l i j
  | .inr (.inr i) => w.readout i

def engineSetup (φ : ℝ → ℝ) (u : Routine d) (t : ℕ) : Soundness.Setup (k + 1) d where
  x := fun j => u.sample t j * (1 / Real.sqrt d)
  φ := φ
  ℓ := u.loss t
  opt := .sgd
  c := fun (_, kind) => match kind with
    | .sigma => 1
    | .mu => u.η
  ε₀ := 0

/-- The shipped multiplier-free gauge uses init exponent −a−b and LR exponent μ−g [TP4:283, MP:357–361]. -/
def engineExponents (p : AbcParam (k + 1)) (g : Fin (k + 2) → ℝ) : Soundness.Coord (k + 1) → ℝ
  | (l, .sigma) => -p.initCost l
  | (l, .mu) => g l - p.stepCost l

def engineDraw (z : Draw k d n) : Soundness.Par (k + 1) d n → ℝ :=
  parameters (⟨Programs.Training.Ue z.1, Programs.blk z.2, Programs.Training.ve z.1⟩ : Weights k d n)

/-- The readout occupies the last column of the input rows. -/
private def drawIndex (k d n : ℕ) :
    Soundness.Par (k + 1) d n ≃ (Fin n × Fin (d + 1)) ⊕ Programs.Idx k n where
  toFun
    | .inl (i, j) => .inl (i, j.castSucc)
    | .inr (.inl e) => .inr e
    | .inr (.inr i) => .inl (i, Fin.last d)
  invFun
    | .inl (i, j) => Fin.lastCases (.inr (.inr i)) (fun a => .inl (i, a)) j
    | .inr e => .inr (.inl e)
  left_inv := by
    rintro (⟨i, j⟩ | e | i)
    · simp
    · rfl
    · simp
  right_inv := by
    rintro (⟨i, j⟩ | e)
    · refine Fin.lastCases ?_ (fun a => ?_) j <;> simp
    · rfl

/-- Regrouping the independent input, body and readout entries preserves the shipped initialization law [MP:25–27]. -/
theorem engine_draw_law : MeasureTheory.MeasurePreserving (engineDraw (k := k) (d := d) (n := n))
    (drawLaw k d n) (Soundness.law (k + 1) d n) := by
  let rows := MeasurableEquiv.curry (Fin n) (Fin (d + 1)) ℝ
  let split := MeasurableEquiv.sumPiEquivProdPi (fun _ : (Fin n × Fin (d + 1)) ⊕ Programs.Idx k n => ℝ)
  let reindex := MeasurableEquiv.piCongrLeft (fun _ : Soundness.Par (k + 1) d n => ℝ)
    (drawIndex k d n).symm
  let flatten := Prod.map (⇑rows.symm) (id : (Programs.Idx k n → ℝ) → (Programs.Idx k n → ℝ))
  have he : (engineDraw (k := k) (d := d) (n := n)) = ⇑reindex ∘ ⇑split.symm ∘ flatten := by
    funext z e
    calc
      engineDraw z e = split.symm (flatten z) (drawIndex k d n e) := by
        rcases e with ⟨i, j⟩ | ⟨l, i, j⟩ | i <;> rfl
      _ = (⇑reindex ∘ ⇑split.symm ∘ flatten) z e := by
        symm
        simpa only [reindex, Function.comp_apply, Equiv.symm_apply_apply] using
          MeasurableEquiv.piCongrLeft_apply_apply (drawIndex k d n).symm
            (β := fun _ : Soundness.Par (k + 1) d n => ℝ) (split.symm (flatten z))
            (drawIndex k d n e)
  have hrows := (Soundness.mp_curry (Fin n) (Fin (d + 1))).symm rows
  have hsplit := measurePreserving_sumPiEquivProdPi_symm
    (X := fun _ : (Fin n × Fin (d + 1)) ⊕ Programs.Idx k n => ℝ) (fun _ => gaussianReal 0 1)
  have hreindex := measurePreserving_piCongrLeft (α := fun _ : Soundness.Par (k + 1) d n => ℝ)
    (fun _ => gaussianReal 0 1) (drawIndex k d n).symm
  rw [he]
  exact hreindex.comp (hsplit.comp (hrows.prod (MeasurePreserving.id (Programs.matsLaw k n))))

/-- The same standard normals and the same initialization powers go into shipProbe [MP:25–27]. -/
theorem engine_init (p : AbcParam (k + 1)) (φ : ℝ → ℝ) (u : Routine d) (t : ℕ)
    (g : Fin (k + 2) → ℝ) (z : Draw k d n) :
    parameters (initWeights p z) = (engineSetup φ u t).init (engineExponents p g) (engineDraw z) := by
  funext e
  rcases e with ⟨i, j⟩ | ⟨l, i, j⟩ | i <;>
    simp only [parameters, initWeights, engineDraw, engineSetup, Soundness.Setup.init,
      engineExponents, widthScale, Soundness.layer, one_mul] <;> rfl

/-- Equality of the executed forward pass in the shipped coordinates [TP4:275–277]. -/
theorem engine_forward (φ : ℝ → ℝ) (u : Routine d) (t : ℕ) (w : Weights k d n) :
    let S : Soundness.Setup (k + 1) d := engineSetup φ u t
    (∀ l : Layer k, S.pre (parameters w) (parameters w) l.val = w.h φ (u.sample t) l) ∧
    S.out (parameters w) (parameters w) 0 = w.f φ (u.sample t) := by
  let S : Soundness.Setup (k + 1) d := engineSetup φ u t
  have hpre (l : Layer k) :
      S.pre (parameters w) (parameters w) l.val = w.h φ (u.sample t) l := by
    induction l using Fin.induction with
    | zero =>
      funext i
      change Ops.linear 1 w.input (fun j => u.sample t j * (1 / Real.sqrt d)) i =
        Programs.Training.hid w.input (u.sample t) i
      simp only [Programs.Training.hid, Ops.linear_apply, mul_one, Finset.sum_mul]
      exact Finset.sum_congr rfl fun j _ => (mul_assoc _ _ _).symm
    | succ l ih =>
      have hl : l.val < (k + 1) - 1 := l.isLt
      have hprev : S.pre (parameters w) (parameters w) l.val = w.h φ (u.sample t) l.castSucc := ih
      change S.pre (parameters w) (parameters w) (l.val + 1) = w.h φ (u.sample t) l.succ
      rw [Soundness.Setup.pre, dif_pos hl, Weights.h, Fin.induction_succ]
      change Ops.linear 1 (w.hidden l) (φ ∘ S.pre (parameters w) (parameters w) l.val) =
        Ops.linear 1 (w.hidden l) (φ ∘ w.h φ (u.sample t) l.castSucc)
      rw [hprev]
  refine ⟨hpre, ?_⟩
  exact congrArg
    (fun h : Fin n → ℝ => Ops.linear 1 (fun _ : Fin 1 => w.readout) (φ ∘ h) 0)
    (hpre (Fin.last k))

section

open private hasDerivAt_out dout_eq_gradDir from TensorEngine.Soundness.GradBasic

/-- The shipped backpropagation formula uses only differentiability at positive depth. -/
private lemma grad_eq_of_differentiable (S : Soundness.Setup k d)
    (hφ : Differentiable ℝ S.φ) (hℓ : Differentiable ℝ S.ℓ) (hk : 1 ≤ k)
    (θ : Soundness.Par k d n → ℝ) (e : Soundness.Par k d n) :
    S.grad θ e = deriv S.ℓ (S.out θ θ 0) * S.gradDir θ e := by
  let f (s : ℝ) : ℝ :=
    let θs := Function.update θ e (θ e + s)
    S.out θs θs 0
  have hf := hasDerivAt_out S hφ hk θ e
  rw [dout_eq_gradDir S θ e] at hf
  change HasDerivAt f (S.gradDir θ e) 0 at hf
  have hzero : S.out θ θ 0 = f 0 := by
    simp only [f, add_zero, Function.update_eq_self]
  exact ((hℓ (S.out θ θ 0)).hasDerivAt.comp_of_eq 0 hf hzero).deriv

end

/-- The two backward recursions agree layer by layer. -/
private lemma engine_back (φ : ℝ → ℝ) (u : Routine d) (t : ℕ) (w : Weights k d n)
    (l : Layer k) :
    (engineSetup φ u t).bp (parameters w) l.val = w.back φ (u.sample t) l := by
  let S : Soundness.Setup (k + 1) d := engineSetup φ u t
  let θ := parameters w
  have hpre (j : Layer k) : S.pre θ θ j.val = w.h φ (u.sample t) j :=
    (engine_forward φ u t w).1 j
  change S.bp θ l.val = _
  refine Fin.reverseInduction (motive := fun j => S.bp θ j.val = w.back φ (u.sample t) j) ?_ ?_ l
  · funext i
    have hz : k + 1 - 1 - (Fin.last k).val = 0 := by simp
    rw [Soundness.Setup.bp, hz, Soundness.Setup.bpR]
    change w.readout i * deriv φ (S.pre θ θ (Fin.last k).val i) = _
    simp only [hpre (Fin.last k), Weights.back, Fin.reverseInduction_last]
  · intro j ih
    funext i
    have hj : j.val < (k + 1) - 1 := by simpa using j.isLt
    have hs := S.bp_succ θ hj i
    change S.bp θ j.castSucc.val i = deriv φ (S.pre θ θ j.castSucc.val i) *
      ∑ a, w.hidden j a i * S.bp θ j.succ.val a at hs
    rw [hs, hpre j.castSucc, ih]
    simp only [Weights.back, Fin.reverseInduction_castSucc, Ops.linearT_apply, mul_one, one_mul,
      mul_comm]

/-- The gradient normalization cancels the matching power in the SGD learning rate [MP:355–361]. -/
theorem engine_step (p : AbcParam (k + 1)) (φ : ℝ → ℝ) (hφ : Differentiable ℝ φ)
    (u : Routine d) (t : ℕ) (w : Weights k d n) (hn : 0 < n) (g : Fin (k + 2) → ℝ) :
    parameters (w.step φ p u t) = parameters w +
      (engineSetup φ u t).shipStep g (engineExponents p g) (parameters w) := by
  let S : Soundness.Setup (k + 1) d := engineSetup φ u t
  let θ := parameters w
  have hpre (l : Layer k) : S.pre θ θ l.val = w.h φ (u.sample t) l :=
    (engine_forward φ u t w).1 l
  have hout : S.out θ θ 0 = w.f φ (u.sample t) := (engine_forward φ u t w).2
  have hb (l : Layer k) : S.bp θ l.val = w.back φ (u.sample t) l := engine_back φ u t w l
  have hgrad (e : Soundness.Par (k + 1) d n) :
      S.grad θ e = deriv (u.loss t) (w.f φ (u.sample t)) * S.gradDir θ e := by
    rw [← hout]
    exact grad_eq_of_differentiable S hφ (u.diff t) (by omega) θ e
  have hn' : (0 : ℝ) < n := Nat.cast_pos.2 hn
  have hrate (l : Fin (k + 2)) :
      (n : ℝ) ^ (g l - p.stepCost l) / (n : ℝ) ^ g l = widthScale n (p.stepCost l) := by
    rw [widthScale, ← Real.rpow_sub hn']
    rw [show g l - p.stepCost l - g l = -p.stepCost l by ring]
  have hstep (e : Soundness.Par (k + 1) d n) :
      S.shipStep g (engineExponents p g) θ e =
        -(u.η * widthScale n (p.stepCost (Soundness.layer e))) * S.grad θ e := by
    let l := Soundness.layer e
    change -(u.η * (n : ℝ) ^ (g l - p.stepCost l)) * (S.grad θ e / (n : ℝ) ^ g l) =
      -(u.η * widthScale n (p.stepCost l)) * S.grad θ e
    rw [← hrate l]
    simp only [div_eq_mul_inv]
    ring
  funext e
  change parameters (w.step φ p u t) e = θ e + S.shipStep g (engineExponents p g) θ e
  rw [hstep e, hgrad e]
  rcases e with ⟨i, j⟩ | ⟨l, i, j⟩ | i
  · have hdir : S.gradDir θ (.inl (i, j)) =
        w.back φ (u.sample t) 0 i * (u.sample t j * (1 / Real.sqrt d)) := by
      have hi : S.bp θ 0 i = w.back φ (u.sample t) 0 i := by
        simpa only [Fin.val_zero] using congrFun (hb 0) i
      change S.bp θ 0 i * (u.sample t j * (1 / Real.sqrt d)) = _
      rw [hi]
    rw [hdir]
    simp only [θ, parameters, Weights.step, Soundness.layer, Fin.castSucc_zero]
    ring
  · have hdir : S.gradDir θ (.inr (.inl (l, i, j))) =
        w.back φ (u.sample t) l.succ i * w.x φ (u.sample t) l.castSucc j := by
      change S.bp θ l.succ.val i * φ (S.pre θ θ l.castSucc.val j) =
        w.back φ (u.sample t) l.succ i * φ (w.h φ (u.sample t) l.castSucc j)
      rw [hb l.succ, hpre l.castSucc]
    have hl : Soundness.layer (.inr (.inl (l, i, j)) : Soundness.Par (k + 1) d n) =
        l.succ.castSucc := rfl
    rw [hdir, hl]
    simp only [θ, parameters, Weights.step]
    ring
  · have hdir : S.gradDir θ (.inr (.inr i)) = w.x φ (u.sample t) (Fin.last k) i := by
      change φ (S.pre θ θ (Fin.last k).val i) = φ (w.h φ (u.sample t) (Fin.last k) i)
      rw [hpre (Fin.last k)]
    rw [hdir]
    simp only [θ, parameters, Weights.step, Soundness.layer]
    ring

/-- Read the initialization and learning-rate columns of the certified two-hidden-layer matrix solution. -/
def certifiedMatrixExponents : Soundness.Coord 2 → ℝ
  | (j, .sigma) => MlpSgd.sigma MlpSgd.solution j
  | (j, .mu) => MlpSgd.mu MlpSgd.solution j

/-- Run the routine through the shipped initializer and the current sample's SGD update. -/
def engineTrajectory (φ : ℝ → ℝ) (u : Routine d) (g : Fin (k + 2) → ℝ)
    (x : Soundness.Coord (k + 1) → ℝ) (z : Draw k d n) : ℕ → Soundness.Par (k + 1) d n → ℝ
  | 0 => (engineSetup φ u 0).init x (engineDraw z)
  | t + 1 =>
    let θ := engineTrajectory φ u g x z t
    θ + (engineSetup φ u t).shipStep g x θ

/-- Using the certificate's exponents in the bias-free matrix network gives every finite-width μP iterate. -/
theorem certified_matrix_trajectory (φ : ℝ → ℝ) (hφ : Differentiable ℝ φ) (u : Routine d)
    (z : Draw 1 d n) (hn : 0 < n) (t : ℕ) :
    engineTrajectory φ u (MlpSgd.grad MlpSgd.solution) certifiedMatrixExponents z t =
      parameters (trajectory (muP 2) φ u z t) := by
  have hx : engineExponents (muP 2) (MlpSgd.grad MlpSgd.solution) = certifiedMatrixExponents := by
    rw [← MlpSgd.certified_muP]
    funext e
    obtain ⟨j, kind⟩ := e
    cases kind <;>
      dsimp [engineExponents, certifiedMatrixExponents, MlpSgd.readAbc, AbcParam.initCost, AbcParam.stepCost] <;>
      ring
  induction t with
  | zero =>
    simpa only [engineTrajectory, trajectory, hx] using
      (engine_init (muP 2) φ u 0 (MlpSgd.grad MlpSgd.solution) z).symm
  | succ t ih =>
    simp only [engineTrajectory, trajectory, ih]
    simpa only [hx] using
      (engine_step (muP 2) φ hφ u t (trajectory (muP 2) φ u z t) hn (MlpSgd.grad MlpSgd.solution)).symm

end TensorEngine.TP4Class.Analytic
