/- EngineOptimizer.step, dense unconstrained branch: scale the old weight by
   1 - lr * wd and take the shipped bias-corrected direction on the ORIGINAL
   gradient. The width-normalized decay parameter is wd / √n on matrices. -/
import TensorEngine.Proofs.AdamNet.Defs

open Finset

noncomputable section

namespace TensorEngine.Programs.AdamNet

open AttentionAdam

/-- Per-group deterministic schedule, including warmup. No division by a
    retention factor, even if a step erases the entire old weight. -/
structure Clock where
  rate : ℕ → ℝ
  decay : ℕ → ℝ

namespace Clock

variable (s : Clock) (η : ℝ)

def keep (t : ℕ) := 1 - η * s.rate t * s.decay t

def retain : ℕ → ℝ
  | 0 => 1
  | t + 1 => s.keep η t * retain t

/-- Old directions decay, not the EMA history used in a new direction. -/
def offset (c : AdamMlp.Cfg) (g : ℕ → ℝ) : ℕ → ℝ
  | 0 => 0
  | t + 1 => s.keep η t * offset c g t +
      s.rate t * AdamMlp.adS c (fun r : Fin (t + 1) => g r)

lemma offset_congr (c : AdamMlp.Cfg) {t : ℕ} {g g' : ℕ → ℝ}
    (h : ∀ r < t, g r = g' r) : s.offset η c g t = s.offset η c g' t := by
  induction t with
  | zero => rfl
  | succ t ih =>
    rw [offset, offset, ih (fun r hr => h r (by omega))]
    exact congrArg (fun G => _ + s.rate t * AdamMlp.adS c G)
      (funext fun r : Fin (t + 1) => h r r.isLt)

end Clock

structure Schedule (Mat Vec : Type) where
  mat : Mat → Clock
  vec : Vec → Clock

def adamW {m n : ℕ} (a : AdamMlp.Cfg) (lr keep : ℝ) (t : ℕ)
    (g : Fin m → Fin n → ℝ) (M : MatrixState m n) : MatrixState m n :=
  matrixStep a lr t g { M with weight := fun i j => keep * M.weight i j }

/-- Unroll even an adaptive trajectory, separating the decayed draw and the
    weighted accumulated update. C scales gradient and ε, d scales lr. -/
private theorem unroll {m n : ℕ} (a : AdamMlp.Cfg) (s : Clock) (η d : ℝ)
    {C : ℝ} (hc : 0 < C) (G : ℕ → Fin m → Fin n → ℝ) (W : Fin m → Fin n → ℝ)
    (M : ℕ → MatrixState m n) (h0 : M 0 = matrixInit W)
    (hs : ∀ t, M (t+1) = adamW { a with ε := a.ε / C } (η / d * s.rate t)
      (s.keep η t) t (fun i j => G t i j / C) (M t)) (i : Fin m) (j : Fin n) (t : ℕ) :
    (M t).weight i j = s.retain η t * W i j - η / d * s.offset η a (fun r => G r i j) t := by
  let g := fun r => G r i j / C
  have inv (r : ℕ) :
      (M r).first i j = AdamMlp.ema a.β₁ (fun l : Fin r => g l) ∧
      (M r).second i j = AdamMlp.ema a.β₂ (fun l : Fin r => g l * g l) := by
    induction r with
    | zero => simp [h0, matrixInit, AdamMlp.ema]
    | succ r ih =>
      rw [hs]
      simp only [adamW, matrixStep, ih.1, ih.2]
      exact ⟨(AdamMlp.ema_succ a.β₁ (fun l : Fin (r+1) => g l)).symm,
        (AdamMlp.ema_succ a.β₂ (fun l : Fin (r+1) => g l * g l)).symm⟩
  induction t with
  | zero => simp [h0, matrixInit, Clock.retain, Clock.offset]
  | succ t ih =>
    have hdir := adS_scale a hc (fun l : Fin (t+1) => G l i j)
    conv_lhs at hdir =>
      unfold AdamMlp.adS
      rw [AdamMlp.ema_succ, AdamMlp.ema_succ]
    rw [hs, Clock.retain, Clock.offset]
    simp only [adamW, matrixStep, ih, (inv t).1, (inv t).2, g]
    simp only [Fin.val_castSucc, Fin.val_last] at hdir
    rw [hdir]
    ring

variable {Tag Mat Vec : Type} [Fintype Tag] (net : Net Tag Mat Vec) (s : Schedule Mat Vec)
  {n : ℕ}

namespace Net

def stepW (t : ℕ) (S : State Mat Vec n) : State Mat Vec n where
  mat := fun k => adamW (net.acfg (net.meps k / (n * Real.sqrt n)))
    (net.mlr k / Real.sqrt n * (s.mat k).rate t) ((s.mat k).keep (net.mlr k) t) t
    (fun i j => net.mOuterW S.W S.w k i j / (n * Real.sqrt n)) (S.mat k)
  vec := fun v => adamW (net.acfg (net.veps v / n))
    (net.vlr v * (s.vec v).rate t) ((s.vec v).keep (net.vlr v) t) t
    (fun i _ => net.vOuterW S.W S.w v i / n) (S.vec v)

variable (W : Mat → Fin n → Fin n → ℝ) (g : Vec → Fin n → ℝ)

def runW : ℕ → State Mat Vec n
  | 0 => net.init W g
  | t + 1 => net.stepW s t (runW t)

theorem runW_plain (t : ℕ) :
    net.runW ⟨fun _ => ⟨fun _ => 1, fun _ => 0⟩, fun _ => ⟨fun _ => 1, fun _ => 0⟩⟩ W g t =
      net.run W g t := by
  induction t with
  | zero => rfl
  | succ t ih =>
    rw [runW, ih, run]
    simp [stepW, step, Clock.keep, adamW]

theorem runW_mat (t : ℕ) (k : Mat) (i j : Fin n) :
    (net.runW s W g t).W k i j = (s.mat k).retain (net.mlr k) t * W k i j -
      net.mlr k / Real.sqrt n * (s.mat k).offset (net.mlr k) (net.acfg (net.meps k))
        (fun r => net.mOuterW (net.runW s W g r).W (net.runW s W g r).w k i j) t := by
  have hn : (0 : ℝ) < n := Nat.cast_pos.mpr (Fin.pos i)
  exact unroll (net.acfg (net.meps k)) (s.mat k) (net.mlr k) (Real.sqrt n)
    (mul_pos hn (Real.sqrt_pos.mpr hn))
    (fun r => net.mOuterW (net.runW s W g r).W (net.runW s W g r).w k) (W k)
    (fun r => (net.runW s W g r).mat k) rfl (fun _ => rfl) i j t

theorem runW_vec (t : ℕ) (v : Vec) (i : Fin n) :
    (net.runW s W g t).w v i = (s.vec v).retain (net.vlr v) t * net.initVec g v i -
      net.vlr v * (s.vec v).offset (net.vlr v) (net.acfg (net.veps v))
        (fun r => net.vOuterW (net.runW s W g r).W (net.runW s W g r).w v i) t := by
  have h := unroll (net.acfg (net.veps v)) (s.vec v) (net.vlr v) 1
    (Nat.cast_pos.mpr (Fin.pos i))
    (fun r i _ => net.vOuterW (net.runW s W g r).W (net.runW s W g r).w v i)
    (fun i _ => net.initVec g v i) (fun r => (net.runW s W g r).vec v)
    rfl (fun t => by
      rw [div_one]
      rfl) i 0 t
  rw [div_one] at h
  exact h

end Net

end TensorEngine.Programs.AdamNet
