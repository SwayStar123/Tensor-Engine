import TensorEngine.Proofs.AdamBatch.Defs
import TensorEngine.Proofs.Programs.Adam.History

noncomputable section

namespace TensorEngine.Programs.AdamBatch

open TensorEngine.BatchLimit (meanGradU meanGradV meanGradW)

variable {n d : ℕ}

/-- The trainable arrays without optimizer state. -/
structure Weights (n d : ℕ) where
  U : Fin n → Fin d → ℝ
  W : Fin n → Fin n → ℝ
  v : Fin n → ℝ

def Net.weights (S : Net n d) : Weights n d := ⟨S.U, S.W, S.v⟩

/-- Gradients in the coherent scale read by the update maps. -/
def coherentGrad (c : Cfg d) (S : Weights n d) : Weights n d :=
  ⟨fun i j => n * meanGradU c.act c.dact c.B c.xs c.dl S.W S.U S.v i j,
   fun i j => (n * Real.sqrt n) * meanGradW c.act c.dact c.B c.xs c.dl S.W S.U S.v i j,
   fun i => n * meanGradV c.act c.B c.xs c.dl S.W S.U S.v i⟩

/-- One step reads the coherent histories of the three parameter groups. -/
def historyStep (fU fv : EntMap) (fW : MatMap) (t : ℕ) (S : Weights n d)
    (G : Fin (t + 1) → Weights n d) : Weights n d :=
  ⟨fun i j => fU t (S.U i j) (fun r => (G r).U i j),
    fW n t S.W (fun r => (G r).W),
    fun i => fv t (S.v i) (fun r => (G r).v i)⟩

/-- The closed-loop run of arbitrary history updates. -/
def historyRun (c : Cfg d) (fU fv : EntMap) (fW : MatMap) (S : Weights n d) (t : ℕ) : Weights n d :=
  (runWithHistory (historyStep fU fv fW) (coherentGrad c) S t).1

/-- Adam with zero initial moments executes the same history maps. -/
theorem run_eq_history (c : Cfg d) (S : Net n d)
    (hmU : S.mU = 0) (hwU : S.wU = 0) (hmW : S.mW = 0) (hwW : S.wW = 0) (hmv : S.mv = 0) (hwv : S.wv = 0)
    (t : ℕ) :
    (run c S t).weights = historyRun c (adamEnt c.η c.β₁ c.β₂ c.ε) (adamEnt c.η c.β₁ c.β₂ c.ε)
      (adamMat c.η c.β₁ c.β₂ c.ε) S.weights t := by
  symm
  have hs : ∀ r < t, (run c S (r + 1)).weights =
      historyStep (adamEnt c.η c.β₁ c.β₂ c.ε) (adamEnt c.η c.β₁ c.β₂ c.ε)
        (adamMat c.η c.β₁ c.β₂ c.ε) r (run c S r).weights
          (fun u => coherentGrad c (run c S u).weights) := by
    intro r _
    simp only [Net.weights, historyStep, Weights.mk.injEq]
    refine ⟨?_, ?_, ?_⟩
    · funext i j
      have hC : (0 : ℝ) < n := Nat.cast_pos.2 (Fin.pos i)
      exact AdamMlp.entryStep c.ad c.η hC (fun s => (run c S s).U i j) (fun s => (run c S s).mU i j)
        (fun s => (run c S s).wU i j)
        (fun s => meanGradU c.act c.dact c.B c.xs c.dl (run c S s).W (run c S s).U (run c S s).v i j)
        (fun s => (coherentGrad c (run c S s).weights).U i j)
        (by simp [run, hmU]) (by simp [run, hwU]) (fun _ => rfl) (fun _ => rfl) (fun _ => rfl)
        (fun _ => (mul_div_cancel_left₀ _ hC.ne').symm) r
    · funext i j
      have hp : (0 : ℝ) < n := Nat.cast_pos.2 (Fin.pos i)
      have hC := mul_pos hp (Real.sqrt_pos.2 hp)
      exact AdamMlp.entryStep c.ad (c.η / Real.sqrt n) hC (fun s => (run c S s).W i j)
        (fun s => (run c S s).mW i j) (fun s => (run c S s).wW i j)
        (fun s => meanGradW c.act c.dact c.B c.xs c.dl (run c S s).W (run c S s).U (run c S s).v i j)
        (fun s => (coherentGrad c (run c S s).weights).W i j)
        (by simp [run, hmW]) (by simp [run, hwW]) (fun _ => rfl) (fun _ => rfl) (fun _ => rfl)
        (fun _ => (mul_div_cancel_left₀ _ hC.ne').symm) r
    · funext i
      have hC : (0 : ℝ) < n := Nat.cast_pos.2 (Fin.pos i)
      exact AdamMlp.entryStep c.ad c.η hC (fun s => (run c S s).v i) (fun s => (run c S s).mv i)
        (fun s => (run c S s).wv i)
        (fun s => meanGradV c.act c.B c.xs c.dl (run c S s).W (run c S s).U (run c S s).v i)
        (fun s => (coherentGrad c (run c S s).weights).v i)
        (by simp [run, hmv]) (by simp [run, hwv]) (fun _ => rfl) (fun _ => rfl) (fun _ => rfl)
        (fun _ => (mul_div_cancel_left₀ _ hC.ne').symm) r
  exact congrArg Prod.fst (runWithHistory_eq (fun s => (run c S s).weights) hs)

end TensorEngine.Programs.AdamBatch
