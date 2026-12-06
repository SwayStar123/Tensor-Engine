import TensorEngine.Proofs.AdamBatch.Defs
import TensorEngine.Proofs.Programs.Adam.History

noncomputable section

namespace TensorEngine.Programs.AdamBatch

open TensorEngine.BatchLimit (meanGrads)

variable {n d : ℕ}

/-- The trainable arrays without optimizer state. -/
structure Weights (n d : ℕ) where
  U : Fin n → Fin d → ℝ
  W : Fin n → Fin n → ℝ
  v : Fin n → ℝ

def Net.weights (S : Net n d) : Weights n d := ⟨S.U, S.W, S.v⟩

/-- Gradients in the coherent scale read by the update maps. -/
def coherentGrad (c : Cfg d) (S : Weights n d) : Weights n d :=
  let G := meanGrads c.act c.dact c.B c.xs c.dl S.W S.U S.v
  ⟨fun i j => n * G.1 i j, fun i j => (n * Real.sqrt n) * G.2.1 i j, fun i => n * G.2.2 i⟩

/-- One step reads the coherent histories of the three parameter groups. -/
private def stepWeights (fU fv : EntMap) (fW : MatMap) (t : ℕ) (S : Weights n d)
    (G : Fin (t + 1) → Weights n d) : Weights n d :=
  ⟨fun i j => historyStep (fun A => A.U i j) fU t S G,
    historyStep Weights.W (fW n) t S G,
    fun i => historyStep (fun A => A.v i) fv t S G⟩

/-- The closed-loop run of arbitrary history updates. -/
def historyRun (c : Cfg d) (fU fv : EntMap) (fW : MatMap) (S : Weights n d) (t : ℕ) : Weights n d :=
  (runWithHistory (stepWeights fU fv fW) (coherentGrad c) S t).1

/-- Adam with zero initial moments executes the same history maps. -/
theorem run_eq_history (c : Cfg d) (S : Net n d)
    (hmU : S.mU = 0) (hwU : S.wU = 0) (hmW : S.mW = 0) (hwW : S.wW = 0) (hmv : S.mv = 0) (hwv : S.wv = 0)
    (t : ℕ) :
    (run c S t).weights = historyRun c (adamEnt c.η c.β₁ c.β₂ c.ε) (adamEnt c.η c.β₁ c.β₂ c.ε)
      (adamMat c.η c.β₁ c.β₂ c.ε) S.weights t := by
  symm
  have hs : ∀ r < t, (run c S (r + 1)).weights =
      stepWeights (adamEnt c.η c.β₁ c.β₂ c.ε) (adamEnt c.η c.β₁ c.β₂ c.ε)
        (adamMat c.η c.β₁ c.β₂ c.ε) r (run c S r).weights
          (fun u => coherentGrad c (run c S u).weights) := by
    intro r _
    simp only [Net.weights, stepWeights, Weights.mk.injEq]
    refine ⟨funext (fun i => funext fun j => ?_), funext (fun i => funext fun j => ?_), funext fun i => ?_⟩
    all_goals
      have hp : (0 : ℝ) < n := Nat.cast_pos.2 i.pos
      first
      | refine AdamMlp.entryStep c.ad c.η hp (fun s => (run c S s).U i j)
          (fun s => (run c S s).mU i j) (fun s => (run c S s).wU i j)
          (fun s => (coherentGrad c (run c S s).weights).U i j)
          (by simp [run, hmU]) (by simp [run, hwU]) ?_ r
      | refine AdamMlp.entryStep c.ad (c.η / Real.sqrt n) (mul_pos hp (Real.sqrt_pos.2 hp))
          (fun s => (run c S s).W i j) (fun s => (run c S s).mW i j) (fun s => (run c S s).wW i j)
          (fun s => (coherentGrad c (run c S s).weights).W i j)
          (by simp [run, hmW]) (by simp [run, hwW]) ?_ r
      | refine AdamMlp.entryStep c.ad c.η hp (fun s => (run c S s).v i)
          (fun s => (run c S s).mv i) (fun s => (run c S s).wv i)
          (fun s => (coherentGrad c (run c S s).weights).v i)
          (by simp [run, hmv]) (by simp [run, hwv]) ?_ r
      intro s
      have hn : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 i.pos.ne'
      have hsqrt : Real.sqrt n ≠ 0 := Real.sqrt_ne_zero'.2 (Nat.cast_pos.2 i.pos)
      simp [run, step, stepMean, coherentGrad, Net.weights, Cfg.ad, hn, hsqrt]
  exact congrArg Prod.fst (runWithHistory_eq (fun s => (run c S s).weights) hs)

end TensorEngine.Programs.AdamBatch
