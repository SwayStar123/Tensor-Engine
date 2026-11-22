import TensorEngine.Proofs.TP4bLimits.Mu.MLP
import TensorEngine.Proofs.NetLaw.Adam

noncomputable section

namespace TensorEngine.Programs.Mu

open Limits (PseudoLipschitz)

variable {M V S H d B D T : ℕ}

def sharedRoutine (η : ℝ) (ε : ℕ → (Fin B → ℝ) → Fin B → ℝ) (q : HistoryMap) :
    Routine M V S B := ⟨η, ε, fun _ => q, fun _ => q, fun _ => q⟩

/-- The stationary, memoryless specialization reads the last coordinate [TP4b:503-513]. -/
def stationary (Q : ℝ → ℝ) : HistoryMap := fun t g => Q (g (Fin.last t))

theorem stationary_regular {Q : ℝ → ℝ} {L : ℝ} {p : ℕ} (h : Limits.PLn Q L p) :
    RegularQ (stationary Q) := by
  intro t
  refine ⟨|L|, p, ?_⟩
  intro x y
  apply (h.abs (x (Fin.last t)) (y (Fin.last t))).trans
  have hx := norm_le_pi_norm x (Fin.last t)
  have hy := norm_le_pi_norm y (Fin.last t)
  have hd := norm_le_pi_norm (x-y) (Fin.last t)
  change ‖x (Fin.last t) - y (Fin.last t)‖ ≤ ‖x-y‖ at hd
  gcongr

theorem sharedRoutine_regular (η : ℝ) (ε : ℕ → (Fin B → ℝ) → Fin B → ℝ)
    (hε : ∀ t b, ∃ L p, PseudoLipschitz (fun z => ε t z b) L p) (q : HistoryMap) (hq : RegularQ q) :
    (sharedRoutine (M := M) (V := V) (S := S) η ε q).Regular :=
  ⟨hε, fun _ => hq, fun _ => hq, fun _ => hq⟩

/-- Constant-beta Adam with positive outside-root damping at every finite depth and horizon [TP4b:1324-1358]. -/
theorem shipped_adam_mu_limit.{w} (φ : ℝ → ℝ) (hφ : SmoothActivation φ) (ξ : Fin B → Fin d → ℝ)
    (c : AdamMlp.Cfg) (_h₁ : 0 ≤ c.β₁) (_h₁' : c.β₁ < 1)
    (h₂ : 0 ≤ c.β₂) (h₂' : c.β₂ < 1) (he : 0 < c.ε)
    (ε : ℕ → (Fin B → ℝ) → Fin B → ℝ) (hε : ∀ t b, ∃ L p, PseudoLipschitz (fun z => ε t z b) L p)
    (q : Selection H (d+1) 0 T D) (hq : ∀ j, (q j).2.kernels KernelPL) :
    MuLimit.{w} (sharedRoutine c.η ε (fun _ g => AdamMlp.adS c g)) (fun b => mlpOutput H φ (ξ b)) q :=
  mlp_mu_limit φ hφ ξ _ (sharedRoutine_regular _ _ hε _ (shipped_adam_regular c h₂ h₂' he)) q hq

def adamWeights {n : ℕ} (w : AdamMlp.Net n) : Weights 1 3 0 n :=
  ⟨fun _ i j => w.W i j / Real.sqrt n, fun v i => Fin.snoc (α := fun _ => ℝ) (w.U i) (w.v i) v, Fin.elim0⟩

def adamRoutine (c : AdamMlp.Cfg) : Routine 1 3 0 1 :=
  sharedRoutine c.η (fun _ z _ => c.dl (z 0)) (fun _ g => AdamMlp.adS c g)

def adamOutputs (c : AdamMlp.Cfg) : Outputs 1 3 0 1 := fun _ => mlpOutput 1 c.act AdamMlp.x0

/-- Physical μP coordinates recover the finite network output at every test input [eqn:MLP]. -/
theorem adam_output_matches {n : ℕ} (c : AdamMlp.Cfg) (w : AdamMlp.Net n) (ξ : Fin 2 → ℝ) :
    logits (B := 1) (fun _ => mlpOutput 1 c.act ξ) (adamWeights w) 0 =
      GenX.netOut c.act w.W w.U w.v ξ := by
  sorry

/-- The engine gauge scales a raw matrix gradient by n√n before applying Q [stmt:SGDsymmetry]. -/
theorem adam_gradients_match {n : ℕ} (hn : 0 < n) (c : AdamMlp.Cfg)
    (hd : ∀ a, HasDerivAt c.act (c.dact a) a) (w : AdamMlp.Net n) :
    let χ := (adamRoutine c).error 0 (logits (adamOutputs c) (adamWeights w))
    let g := gradient (adamOutputs c) (adamWeights w) χ
    (∀ i j, g.matrix 0 i j = (n * Real.sqrt n) *
      GenX.netGradW c.act c.dact c.dl w.W w.U w.v AdamMlp.x0 i j) ∧
    (∀ (i : Fin n) (j : Fin 2), g.vector j.castSucc i = n * GenX.netGradU c.act c.dact c.dl w.W w.U w.v AdamMlp.x0 i j) ∧
    (∀ i, g.vector (Fin.last 2) i = n * GenX.netGradV c.act c.dl w.W w.U w.v AdamMlp.x0 i) := by
  sorry

/-- Exact finite training bridge to AdamMlp.run, including the hidden-matrix lr and ε [eqn:abcdupdate]. -/
theorem adam_run_matches {n : ℕ} (hn : 0 < n) (c : AdamMlp.Cfg)
    (hd : ∀ a, HasDerivAt c.act (c.dact a) a)
    (θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)) (t : ℕ) :
    (run (adamRoutine c) (adamOutputs c) (adamWeights (AdamMlp.networkState θ)) t).1 =
      adamWeights (AdamMlp.run c (AdamMlp.networkState θ) t) := by
  sorry

end TensorEngine.Programs.Mu
