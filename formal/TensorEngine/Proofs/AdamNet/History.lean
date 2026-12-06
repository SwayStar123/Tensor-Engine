import TensorEngine.Proofs.AdamNet.Defs
import TensorEngine.Proofs.Programs.Adam.History

noncomputable section

namespace TensorEngine.Programs.AdamNet

variable {Tag Mat Vec : Type} [Fintype Tag] {n : ℕ}

abbrev Weights (Mat Vec : Type) (n : ℕ) :=
  (Mat → Fin n → Fin n → ℝ) × (Vec → Fin n → ℝ)

def State.weights (S : State Mat Vec n) : Weights Mat Vec n := (S.W, S.w)

namespace Net

variable (net : Net Tag Mat Vec)

/-- The history update independently acts on each parameter group. -/
def historyStep (F : Mat → MatMap) (f : Vec → EntMap) (t : ℕ) (S : Weights Mat Vec n)
    (G : Fin (t + 1) → Weights Mat Vec n) : Weights Mat Vec n :=
  (fun k => F k n t (S.1 k) (fun r => (G r).1 k),
   fun v i => f v t (S.2 v i) (fun r => (G r).2 v i))

/-- The IR's coherent gradients supply the history without any carried optimizer state. -/
def historyRun (F : Mat → MatMap) (f : Vec → EntMap) (W₀ : Mat → Fin n → Fin n → ℝ)
    (g : Vec → Fin n → ℝ) (t : ℕ) : Weights Mat Vec n :=
  (runWithHistory (historyStep F f) (fun S => (net.mOuterW S.1 S.2, net.vOuterW S.1 S.2))
    (W₀, net.initVec g) t).1

/-- The executed Adam run instantiates the IR's history updates. -/
theorem run_eq_history (W₀ : Mat → Fin n → Fin n → ℝ) (g : Vec → Fin n → ℝ) (t : ℕ) :
    (net.run W₀ g t).weights = net.historyRun
      (fun k => adamMat (net.mlr k) net.β₁ net.β₂ (net.meps k))
      (fun v => adamEnt (net.vlr v) net.β₁ net.β₂ (net.veps v)) W₀ g t := by
  let F k := adamMat (net.mlr k) net.β₁ net.β₂ (net.meps k)
  let f v := adamEnt (net.vlr v) net.β₁ net.β₂ (net.veps v)
  let states s := (net.run W₀ g s).weights
  have hs : ∀ r < t, states (r + 1) = historyStep F f r (states r)
      (fun s => (net.mOuterW (states s).1 (states s).2, net.vOuterW (states s).1 (states s).2)) := by
    intro r _
    apply Prod.ext
    · funext k i j
      have hp : (0 : ℝ) < n := Nat.cast_pos.2 (Fin.pos i)
      have hC := mul_pos hp (Real.sqrt_pos.2 hp)
      let G s := net.mOuterW (states s).1 (states s).2 k i j
      exact AdamMlp.entryStep (net.acfg (net.meps k)) (net.mlr k / Real.sqrt n) hC
        (fun s => (states s).1 k i j) (fun s => ((net.run W₀ g s).mat k).first i j)
        (fun s => ((net.run W₀ g s).mat k).second i j) (fun s => G s / (n * Real.sqrt n)) G
        rfl rfl (fun _ => rfl) (fun _ => rfl) (fun _ => rfl) (fun _ => rfl) r
    · funext v i
      have hC : (0 : ℝ) < n := Nat.cast_pos.2 (Fin.pos i)
      let G s := net.vOuterW (states s).1 (states s).2 v i
      exact AdamMlp.entryStep (net.acfg (net.veps v)) (net.vlr v) hC
        (fun s => (states s).2 v i) (fun s => ((net.run W₀ g s).vec v).first i 0)
        (fun s => ((net.run W₀ g s).vec v).second i 0) (fun s => G s / n) G
        rfl rfl (fun _ => rfl) (fun _ => rfl) (fun _ => rfl) (fun _ => rfl) r
  exact (congrArg Prod.fst (runWithHistory_eq states hs)).symm

end Net

end TensorEngine.Programs.AdamNet
