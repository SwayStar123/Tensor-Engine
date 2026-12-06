/- Deferred targets (`docs/research/topk_moe_limit.md`): T SGD / Adam steps of the single-router layer with per-token
   selection noise frozen over training (they model noisy top-k routing, which the release models do not use), and
   B6, the frozen-field CLT (paper proof P420; decomposed on branch `topk-b6plan`). Statements
   only: no claim, no proof. -/
import TensorEngine.Proofs.Programs.Plumbing
import TensorEngine.Proofs.TopKLimit.Defs

open MeasureTheory Filter Topology

noncomputable section

namespace TensorEngine.TopKLimit

variable {T B N : ℕ}

/-- Two members have the same membership at every decision of `A` before step `t`. -/
def SameHistory (A : Hist T B N) (t : Fin T) (e e' : Fin N) : Prop :=
  ∀ t' < t, ∀ b, (e ∈ A t' b ↔ e' ∈ A t' b)

/-- The law of the weights with independent per-token N(0, I_N) selection noise. -/
def noisyLaw (B N n : ℕ) : Measure (MoeW N n × (Fin B → Fin N → ℝ)) :=
  (moeLaw N n).prod (Measure.pi fun _ : Fin B => Programs.stdPi N)

/-- The limit history of the noisy router: at each decision the top-k of `φ(a) + β_b`. -/
def noisyHist (φ : ℝ → ℝ) (k : ℕ) (a : Hist (T + 1) B N → Fin (T + 1) → Fin B → Fin N → ℝ)
    (β : Fin B → Fin N → ℝ) : Hist (T + 1) B N :=
  histRec fun A t b => Ops.routeSel (fun e => φ (a A t b e)) k (some (β b))

/-- **Deferred (B2), T SGD steps of the single-router MoE with nondegenerate ranking keys.** The router at the
    release routers' scaling (`cR = 1/n`, μP rates `η n`), `B` tokens, and a width-independent N(0, I_N)
    selection-only noise `β_b` per token, frozen over training (noisy top-k; the release models have no such noise,
    their `balance` buffer is zero). There are coarse limits `a` of the frozen-history logits and `ℓ` of the frozen
    outputs after `T` steps; members with the same history have equal coarse logits (without noise, ties have positive
    probability: B4); with the noise, the executed history converges in law to the causal top-k of `φ(a) + β` and the
    executed outputs after `T` steps converge in law to `ℓ` along it, with no margin hypothesis (`β_b` has a density,
    `a` is constant on each history). Nondegenerate: two tokens' first selections differ with positive probability
    for `1 ≤ k < N`. A token-shared noise would not do: it selects one subset everywhere, whose exchangeable members
    get no coarse router gradient, so the limit history is constant. -/
def moe_topk_sgd_noisy_statement : Prop :=
  ∀ {T B N : ℕ} (act dact φ dφ : ℝ → ℝ) (hreg : MoeReg act dact φ dφ) (k : ℕ) (hk : k ≤ N)
    (η : ℝ) (dl : Fin B → ℝ → ℝ) (hdl : ∀ b, ∃ L, LipschitzWith L (dl b)) (xs : Fin B → Fin 2 → ℝ),
  ∃ (a : Hist (T + 1) B N → Fin (T + 1) → Fin B → Fin N → ℝ) (ℓ : Hist (T + 1) B N → Fin B → ℝ),
      (∀ A (t : Fin (T + 1)) b e, Programs.CvP (fun n => moeLaw N n)
          (fun n θ => moeLogit act (1 / (n : ℝ)) (moeSgdFrozen act dact φ dφ (1 / (n : ℝ)) η dl xs A θ (t : ℕ))
            (xs b) e) (a A t b e)) ∧
      (∀ A b, Programs.CvP (fun n => moeLaw N n)
          (fun n θ => moeOut act φ (1 / (n : ℝ)) (A (Fin.last T) b)
            (moeSgdFrozen act dact φ dφ (1 / (n : ℝ)) η dl xs A θ T) (xs b)) (ℓ A b)) ∧
      (∀ A t b e e', SameHistory A t e e' → a A t b e = a A t b e') ∧
      (∀ H, Tendsto (fun n => noisyLaw B N n {p | moeSgdHist (T := T) act dact φ dφ k (1 / (n : ℝ)) η dl xs
          (fun b => some (p.2 b)) p.1 = H}) atTop
          (𝓝 (Measure.pi (fun _ : Fin B => Programs.stdPi N) {β | noisyHist φ k a β = H}))) ∧
      (∀ b, InLawTo (fun n => noisyLaw B N n)
          (fun n p => moeOutExec act φ k (1 / (n : ℝ)) (some (p.2 b))
            (moeSgdRun act dact φ dφ k (1 / (n : ℝ)) η dl xs (fun b' => some (p.2 b')) p.1 T) (xs b))
          ((Measure.pi fun _ : Fin B => Programs.stdPi N).map fun β => ℓ (noisyHist φ k a β) b)) ∧
      (1 ≤ k → k < N → ∀ b b', b ≠ b' →
        0 < Measure.pi (fun _ : Fin B => Programs.stdPi N) {β | noisyHist φ k a β 0 b ≠ noisyHist φ k a β 0 b'})

/-- **Deferred (B3), the same under Adam** (`moeAdamStep`: ε > 0, 0 ≤ β1 < 1, 0 < β2 < 1, entrywise on the
    rescaled gradients). -/
def moe_topk_adam_noisy_statement : Prop :=
  ∀ {T B N : ℕ} (act dact φ dφ : ℝ → ℝ) (hreg : MoeReg act dact φ dφ) (k : ℕ) (hk : k ≤ N)
    (η β1 β2 ε : ℝ) (hε : 0 < ε) (hβ1 : 0 ≤ β1 ∧ β1 < 1) (hβ2 : 0 < β2 ∧ β2 < 1)
    (dl : Fin B → ℝ → ℝ) (hdl : ∀ b, ∃ L, LipschitzWith L (dl b)) (xs : Fin B → Fin 2 → ℝ),
  ∃ (a : Hist (T + 1) B N → Fin (T + 1) → Fin B → Fin N → ℝ) (ℓ : Hist (T + 1) B N → Fin B → ℝ),
      (∀ A (t : Fin (T + 1)) b e, Programs.CvP (fun n => moeLaw N n)
          (fun n θ => moeLogit act (1 / (n : ℝ))
            (moeAdamFrozen act dact φ dφ (1 / (n : ℝ)) η β1 β2 ε dl xs A θ (t : ℕ)).1 (xs b) e) (a A t b e)) ∧
      (∀ A b, Programs.CvP (fun n => moeLaw N n)
          (fun n θ => moeOut act φ (1 / (n : ℝ)) (A (Fin.last T) b)
            (moeAdamFrozen act dact φ dφ (1 / (n : ℝ)) η β1 β2 ε dl xs A θ T).1 (xs b)) (ℓ A b)) ∧
      (∀ A t b e e', SameHistory A t e e' → a A t b e = a A t b e') ∧
      (∀ H, Tendsto (fun n => noisyLaw B N n {p | moeAdamHist (T := T) act dact φ dφ k (1 / (n : ℝ)) η β1 β2 ε dl xs
          (fun b => some (p.2 b)) p.1 = H}) atTop
          (𝓝 (Measure.pi (fun _ : Fin B => Programs.stdPi N) {β | noisyHist φ k a β = H}))) ∧
      (∀ b, InLawTo (fun n => noisyLaw B N n)
          (fun n p => moeOutExec act φ k (1 / (n : ℝ)) (some (p.2 b))
            (moeAdamRun act dact φ dφ k (1 / (n : ℝ)) η β1 β2 ε dl xs (fun b' => some (p.2 b')) p.1 T).1 (xs b))
          ((Measure.pi fun _ : Fin B => Programs.stdPi N).map fun β => ℓ (noisyHist φ k a β) b)) ∧
      (1 ≤ k → k < N → ∀ b b', b ≠ b' →
        0 < Measure.pi (fun _ : Fin B => Programs.stdPi N) {β | noisyHist φ k a β 0 b ≠ noisyHist φ k a β 0 b'})

/-- **Deferred (B6), the frozen-field CLT of the single-router layer** at the release routers' init (P420, refereed by
    P422 §2 and P423 §1). For SGD at the μP rates over T steps with weighted C^{1,1} maps (`MoeSmooth`, `C11W`), the
    frozen-history logits converge to deterministic coarse keys a and their √n fluctuation field converges in law,
    jointly over every frozen history, step, token and member, to a centred Gaussian `gaussLaw R` (`MoeGaussianCLT`);
    a = 0 at steps 0 and 1 (B4); with positive stream kernels distinct members' init contrasts have positive variance.
    With `moe_topk_sgd_two_scale` this certifies the executed selection history wherever `NoReachableSplit` holds. Its
    proof is decomposed into sorried lemmas on branch `topk-b6plan` (one research-level step, `input_rate`). -/
def moe_frozen_gaussian_clt_statement : Prop :=
  ∀ {T B N : ℕ} (act dact ddact φ dφ ddφ : ℝ → ℝ) (hsm : MoeSmooth act dact ddact φ dφ ddφ) (η : ℝ)
    (dl ddl : Fin B → ℝ → ℝ) (hdl : ∀ b, C11W (dl b) (ddl b)) (xs : Fin B → Fin 2 → ℝ),
    ∃ (a : Hist (T + 1) B N → Fin (T + 1) → Fin B → Fin N → ℝ)
      (R : Hist (T + 1) B N × Fin (T + 1) × Fin B × Fin N → Hist (T + 1) B N × Fin (T + 1) × Fin B × Fin N → ℝ),
      MoeGaussianCLT act dact φ dφ η dl xs a R ∧
      (∀ A b e, a A 0 b e = 0) ∧ (∀ (h : 1 < T + 1) A b e, a A ⟨1, h⟩ b e = 0) ∧
      ((∀ b, 0 < streamKer act xs b b) → ∀ A b e f, e ≠ f → 0 < contrastVar R (A, 0, b, e) (A, 0, b, f))

end TensorEngine.TopKLimit
