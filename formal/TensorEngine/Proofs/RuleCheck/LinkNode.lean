/- Per-op node hypotheses (`NodeHyp`: forward and change channels) of real ops, from the links (Link3-Link9): a linear
   layer at its init weights with its step and grown part, a zero-initialised bias, an activation, in Link3's
   semantics (expected mean squares of random tensors along the ray). The linear layer's hypotheses include that its
   init rows are independent of its input and of the input's changes: that holds at init, and for the changes under
   the gradient-independence assumption (Yang's GIA), NOT for a network actually trained by backpropagation (the
   step of an earlier layer depends on this layer's init weights through the backward pass). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.RuleCheck.Link9

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]

/-- A linear layer: multiplier kf, init W0 (entries of second moment sd²), grown part G (the past steps' sum) and
    step ΔW, all along the ray. -/
structure LinLayer (Ω : ℝ → Type) (m nn : ℝ → ℕ) where
  kf : ℝ → ℝ
  sd : ℝ → ℝ
  W0 : ∀ N, Fin (m N) → Fin (nn N) → Ω N → ℝ
  G : ∀ N, Ω N → Fin (m N) → Fin (nn N) → ℝ
  ΔW : ∀ N, Ω N → Fin (m N) → Fin (nn N) → ℝ

namespace LinLayer

variable {m nn : ℝ → ℕ}

/-- The init matrix at a draw. -/
def W0' (L : LinLayer Ω m nn) : ∀ N, Ω N → Fin (m N) → Fin (nn N) → ℝ := fun N ω i j => L.W0 N i j ω

/-- The layer's output at init. -/
noncomputable def out (L : LinLayer Ω m nn) (X : ∀ N, Ω N → Fin (nn N) → ℝ) :
    ∀ N, Ω N → Fin (m N) → ℝ :=
  linRV m nn L.kf L.W0' X

/-- The layer's change per channel (the model's decomposition, `linearChange`). -/
noncomputable def chg (L : LinLayer Ω m nn) (X : ∀ N, Ω N → Fin (nn N) → ℝ)
    (DX : Fin 3 → ∀ N, Ω N → Fin (nn N) → ℝ) : Fin 3 → ∀ N, Ω N → Fin (m N) → ℝ :=
  linearChange m nn L.kf L.W0' L.G L.ΔW X DX

/-- The claims' hypotheses for a linear layer on input X with channel changes DX, and the scales it is derived with
    (init σ, step μ, grown gr, multiplier k, fan-in fi, update gains gs, propagation gain pg):
    * claims.LINEAR_INIT_FORWARD's hypotheses at init: each row of W0 has orthogonal entries of second moment sd²
      (in L²) and is independent of the input x and of each channel's change dx_c (independent propagation, which
      gives the propagation gain P = fan_in: `propAction_of_claim`); the independence of the changes is the
      gradient-independence assumption (GIA), false for a network trained by backpropagation;
    * the entries of x and of each dx_c in L² (`hX2`, `hD2`);
    * the scales: sd² ~ σ, kf² ~ k, fan_in of order N^fi (`SizeTheta`: between two positive multiples of N^fi, an
      integer, never an exact power);
    * the update structure's actions (not derived here: the update structure's claim): for some qmu ~ μ (the step's
      entry scale), qG ~ gr (the grown part's), Gq ~ gs (the update gain) and Ka ≥ 1, the step on x and on dx_S and
      the grown part on each dx_c act at most Ka times their model value;
    * integrability of the mean squares involved. -/
structure Claims (L : LinLayer Ω m nn) (A : Finset String) (r : String → ℝ) (X : ∀ N, Ω N → Fin (nn N) → ℝ)
    (DX : Fin 3 → ∀ N, Ω N → Fin (nn N) → ℝ) (σ μ gr k fi pg : Exp) (gs : List Exp) : Prop where
  hm : ∀ N, 0 < m N
  hnn : ∀ N, 0 < nn N
  hn : SizeTheta A r nn fi
  hW2 : ∀ N i j, MemLp (L.W0 N i j) 2
  hX2 : ∀ N j, MemLp (fun ω => X N ω j) 2
  hD2 : ∀ c N j, MemLp (fun ω => DX c N ω j) 2
  horth : ∀ N i j j', j ≠ j' → ∫ ω, L.W0 N i j ω * L.W0 N i j' ω = 0
  hsd : ∀ N i j, ∫ ω, (L.W0 N i j ω) ^ 2 = L.sd N ^ 2
  hind : ∀ N i, IndepFun (fun ω j => L.W0 N i j ω) (fun ω j => X N ω j)
  hindD : ∀ c N i, IndepFun (fun ω j => L.W0 N i j ω) (fun ω j => DX c N ω j)
  hs : Upper A r (fun N => L.sd N ^ 2) σ
  hk2 : Upper A r (fun N => L.kf N ^ 2) k
  actions : ∃ (qmu qG Gq : ℝ → ℝ) (Ka : ℝ), Upper A r qmu μ ∧ Upper A r qG gr ∧ UpperSum A r Gq gs ∧ 1 ≤ Ka ∧
    (Nonneg qmu ∧ Nonneg qG ∧ Nonneg Gq) ∧
    MsInt Ω m (linRV m nn L.kf L.ΔW X) ∧ MsInt Ω m (linRV m nn L.kf L.ΔW (DX 0)) ∧
    (∀ c, MsInt Ω m (linRV m nn L.kf L.G (DX c))) ∧ (∀ c, MsInt Ω m (linRV m nn L.kf L.W0' (DX c))) ∧
    (∀ N : ℝ, 1 ≤ N → EQ Ω m (linRV m nn L.kf L.ΔW X) N ≤ Ka * (Gq N * (L.kf N ^ 2 * qmu N * EQ Ω nn X N))) ∧
    (∀ N : ℝ, 1 ≤ N →
      EQ Ω m (linRV m nn L.kf L.ΔW (DX 0)) N ≤ Ka * (Gq N * (L.kf N ^ 2 * qG N * EQ Ω nn (DX 0) N))) ∧
    (∀ c (N : ℝ), 1 ≤ N →
      EQ Ω m (linRV m nn L.kf L.G (DX c)) N ≤ Ka * (Gq N * (L.kf N ^ 2 * qG N * EQ Ω nn (DX c) N)))

end LinLayer

/-- **A linear layer's node hypotheses from its claims** (forward: claims.LINEAR_INIT_FORWARD; change: the
    decomposition with the propagation from claims.LINEAR_INIT_FORWARD and the update / grown actions). The model's
    side conditions (structure, update gains, propagation gain pg ≥ fan_in/2) are computed values. -/
theorem nodeHyp_linear_real {op : OpInfo} {i : Nat} {σ μ gr k pg : Exp} {ctx : Ctx} {st : String}
    {rk : Option Exp} {gs : List Exp} {m nn : ℝ → ℕ} (hk : op.kind = "linear") (hf : ctx.factor = some k)
    (hcoh : initCoherent op ctx.assumptions = false) (hst : structureOf op ctx.assumptions = pure st)
    (hrank : rankOf op ctx.assumptions = pure rk)
    (hug : updateGains (fans op).1 (fans op).2 st (positionsOf op) rk = pure gs)
    (hpgc : propagationGain (fans op).1 (fans op).2 (shareOf op ctx.assumptions) = pure pg)
    (hpg : ((fans op).1.smul (1 / 2)).le pg = true) (hr : ∀ a, 0 ≤ r a)
    (L : LinLayer Ω m nn) (X : ∀ N, Ω N → Fin (nn N) → ℝ) (DX : Fin 3 → ∀ N, Ω N → Fin (nn N) → ℝ)
    (hL : L.Claims A r X DX σ μ gr k (fans op).1 pg gs) :
    NodeHyp A r ⟨op, [i], some ⟨some σ, some μ, some gr⟩, ctx, none⟩ [CQ Ω nn X DX]
      (CQ Ω m (L.out X) (L.chg X DX)) := by
  obtain ⟨qmu, qG, Gq, Ka, hmu, hG, hGq, hKa, ⟨nmu, nG, nGq⟩, iUA, iUA2, iGA, iPA, hUA, hUA2, hGA⟩ := hL.actions
  have hP : Upper A r (fun N => (nn N : ℝ)) pg :=
    upper_mono hr (upper_count_c hL.hn) ((Exp.le_true_iff _ _).1 hpg)
  refine ⟨FwdHyp.prim (fwdHyp_linearInit_of_claim hk hf hcoh m nn hL.hm L.kf L.sd L.W0 X hL.hW2 hL.hX2 hL.horth hL.hsd
    hL.hind hL.hn hL.hs hL.hk2) rfl, ?_, CQ_nonneg m _ _ 0, CQ_nonneg m _ _ 1, CQ_nonneg m _ _ 2⟩
  refine deltaHyp_linear_of_actions hk hst hrank hug hf hpgc m nn L.kf L.W0' L.G L.ΔW X DX qmu qG
    (fun N => L.sd N ^ 2) (fun N => (nn N : ℝ)) Gq hmu hG hL.hs hL.hk2 hP hGq
    ⟨nmu, nG, fun N _ => sq_nonneg _, nGq, fun N _ => Nat.cast_nonneg _⟩ iUA iUA2 iGA iPA Ka (by linarith)
    hUA hUA2 hGA (fun c N hN => ?_)
  have h := propAction_of_claim m nn L.kf L.sd L.W0 (DX c) N (by exact_mod_cast hL.hm N)
    (by exact_mod_cast hL.hnn N) (hL.hW2 N) (hL.hD2 c N) (hL.horth N) (hL.hsd N) (hL.hindD c N)
  have h0 : 0 ≤ L.kf N ^ 2 * L.sd N ^ 2 * (nn N : ℝ) * EQ Ω nn (DX c) N :=
    mul_nonneg (mul_nonneg (mul_nonneg (sq_nonneg _) (sq_nonneg _)) (Nat.cast_nonneg _)) (EQ_nonneg nn (DX c) N hN)
  calc EQ Ω m (linRV m nn L.kf L.W0' (DX c)) N ≤ 1 * (L.kf N ^ 2 * L.sd N ^ 2 * (nn N : ℝ) * EQ Ω nn (DX c) N) := h
    _ ≤ Ka * (L.kf N ^ 2 * (fun N => L.sd N ^ 2) N * (fun N => (nn N : ℝ)) N * EQ Ω nn (DX c) N) :=
        mul_le_mul_of_nonneg_right hKa h0

/-- **A zero-initialised bias's node hypotheses from its claims** (claims.ADD_BOUND for the forward value
    y = x + b with b the grown bias, and for the change with the step ΔB in the shared channel). -/
theorem nodeHyp_biasZero_real {op : OpInfo} {i : Nat} {μ gr : Exp} {ctx : Ctx} {n : ℝ → ℕ} (hk : op.kind = "bias")
    (X B ΔB : ∀ N, Ω N → Fin (n N) → ℝ) (DX : Fin 3 → ∀ N, Ω N → Fin (n N) → ℝ) (hX : MsInt Ω n X)
    (hB : MsInt Ω n B) (hΔB : MsInt Ω n ΔB) (hDX : ∀ c, MsInt Ω n (DX c)) (hb : Upper A r (EQ Ω n B) gr)
    (hmu : Upper A r (EQ Ω n ΔB) μ) :
    NodeHyp A r ⟨op, [i], some ⟨none, some μ, some gr⟩, ctx, none⟩ [CQ Ω n X DX]
      (CQ Ω n (fun N ω i => Ops.biasAdd (X N ω i) (B N ω i)) fun c N ω i =>
        Ops.biasAdd (X N ω i + DX c N ω i) (B N ω i + stepIn ΔB c N ω i) - Ops.biasAdd (X N ω i) (B N ω i)) :=
  ⟨FwdHyp.prim (fwdHyp_biasZero_of_claim hk n X B hX hB hb) rfl,
    deltaHyp_bias_of_claim hk n X B ΔB DX hDX hΔB hmu, CQ_nonneg n _ _ 0, CQ_nonneg n _ _ 1, CQ_nonneg n _ _ 2⟩

/-- **A ReLU's node hypotheses from its claims** (claims.ACT_LIPSCHITZ: forward at the base point 0, change). -/
theorem nodeHyp_relu_real {op : OpInfo} {i : Nat} {p : Option ParamScales} {ctx : Ctx} {n : ℝ → ℕ}
    (hk : op.kind = "act") (hf : op.fn = "relu") (X : ∀ N, Ω N → Fin (n N) → ℝ)
    (DX : Fin 3 → ∀ N, Ω N → Fin (n N) → ℝ) (hX : MsInt Ω n X) (hDX : ∀ c, MsInt Ω n (DX c))
    (hng : pretrainedShape p = false := by rfl) :
    NodeHyp A r ⟨op, [i], p, ctx, none⟩ [CQ Ω n X DX]
      (CQ Ω n (fun N ω i => actFn op.fn (X N ω i)) fun c N ω i =>
        actFn op.fn (X N ω i + DX c N ω i) - actFn op.fn (X N ω i)) := by
  have e : actFn op.fn = Ops.relu := by rw [hf]; unfold actFn; simp
  refine ⟨?_, deltaHyp_act_of_claim hk (Or.inl hf) n X DX hDX, CQ_nonneg n _ _ 0, CQ_nonneg n _ _ 1,
    CQ_nonneg n _ _ 2⟩
  have h := fwdHyp_act_relu_of_claim (A := A) (r := r) (p := p) (ctx := ctx) (rest := []) hk hf n X hX
  simp only [List.map_cons, List.map_nil, CQ_fst]
  rw [e]
  exact FwdHyp.prim h hng

end TensorEngine.Rules
