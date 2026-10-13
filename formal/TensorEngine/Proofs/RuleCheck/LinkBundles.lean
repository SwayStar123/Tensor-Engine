/- The concrete corollaries' per-op claim bundles (Concrete.lean, ConcreteAttn.lean, ConcreteDeep.lean) discharged by
   the links, for real ops (Link3's semantics: expected mean squares of random tensors on Ω N along the ray): each
   lemma turns a bundle hypothesis into the proven claims' own hypotheses about the actual op. Covered: the linear
   layer at init (forward identity, change channels, attained scale), the zero-initialised bias, the activations
   relu / tanh / SiLU / GELU, the RMS norm with a gain (forward, its change from NormLip.lean, attained scale), the
   causal softmax row, a reshape, a sum, the stream's start; the score contraction for one query row
   (`ContractClaims`) is in LinkContract.lean. The attention (`AttendClaims`) and the residual over L blocks
   (`ResidualClaims`) are derived in Proofs/RuleBundles/ (round 4, with their remaining hypotheses). Sizes are of order N^e (`SizeTheta`: integers between two positive
   multiples of N^e); the ratio n(N) / N^e is absorbed into the multiplier's quantity. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.RuleCheck.LinkNorm
import TensorEngine.Proofs.RuleCheck.LinkMlp2
import TensorEngine.Proofs.RuleCheck.ConcreteDeep

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 2000000

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]

theorem CQ_nonneg4 {n : ℝ → ℕ} (X : ∀ N, Ω N → Fin (n N) → ℝ) (D : Fin 3 → ∀ N, Ω N → Fin (n N) → ℝ) :
    Nonneg (CQ Ω n X D).1 ∧ Nonneg (CQ Ω n X D).2.1 ∧ Nonneg (CQ Ω n X D).2.2.1 ∧ Nonneg (CQ Ω n X D).2.2.2 :=
  ⟨EQ_nonneg n X, EQ_nonneg n (D 0), EQ_nonneg n (D 1), EQ_nonneg n (D 2)⟩

/-- `LinearInitClaims` for a real linear layer (`LinLayer.Claims`), its propagation gain dominating fan_in/2. -/
theorem linearInitClaims_of_real (hr : ∀ a, 0 ≤ r a) {σ μ gr k fi pg : Exp} {gs : List Exp} {m nn : ℝ → ℕ}
    (L : LinLayer Ω m nn) (X : ∀ N, Ω N → Fin (nn N) → ℝ) (DX : Fin 3 → ∀ N, Ω N → Fin (nn N) → ℝ)
    (hL : L.Claims A r X DX σ μ gr k fi pg gs) (hpg : (fi.smul (1 / 2)).le pg = true) :
    LinearInitClaims A r (CQ Ω nn X DX) (CQ Ω m (L.out X) (L.chg X DX)) σ μ gr k fi pg gs := by
  obtain ⟨qmu, qG, Gq, Ka, hmu, hG, hGq, hKa, ⟨nmu, nG, nGq⟩, iUA, iUA2, iGA, iPA, hUA, hUA2, hGA⟩ := hL.actions
  have hn := hL.hn
  obtain ⟨c1, c2, hc1, hc2, hb⟩ := hn.ratio_bounds
  have hP : Upper A r (fun N => (nn N : ℝ)) pg :=
    upper_mono hr (upper_count_c hn) ((Exp.le_true_iff _ _).1 hpg)
  have hPA : ∀ c (N : ℝ), 1 ≤ N → EQ Ω m (linRV m nn L.kf L.W0' (DX c)) N
      ≤ Ka * (L.kf N ^ 2 * L.sd N ^ 2 * (nn N : ℝ) * EQ Ω nn (DX c) N) := fun c N hN => by
    have h := propAction_of_claim m nn L.kf L.sd L.W0 (DX c) N (by exact_mod_cast hL.hm N)
      (by exact_mod_cast hL.hnn N) (hL.hW2 N) (hL.hD2 c N) (hL.horth N) (hL.hsd N) (hL.hindD c N)
    have h0 : 0 ≤ L.kf N ^ 2 * L.sd N ^ 2 * (nn N : ℝ) * EQ Ω nn (DX c) N :=
      mul_nonneg (mul_nonneg (mul_nonneg (sq_nonneg _) (sq_nonneg _)) (Nat.cast_nonneg _)) (EQ_nonneg nn (DX c) N hN)
    exact h.trans (mul_le_mul_of_nonneg_right hKa h0)
  obtain ⟨hbS, hbL, hbP⟩ := linearChange_bounds m nn L.kf L.W0' L.G L.ΔW X DX qmu qG (fun N => L.sd N ^ 2)
    (fun N => (nn N : ℝ)) Gq ⟨nmu, nG, fun N _ => sq_nonneg _, nGq, fun N _ => Nat.cast_nonneg _⟩ iUA iUA2 iGA iPA
    Ka (by linarith) hUA hUA2 hGA hPA
  have hρ0 : ∀ N : ℝ, 1 ≤ N → 0 ≤ sizeRatio A r nn fi N := fun N hN => (hn.ratio_pos hN).le
  have hKa0 : 0 ≤ Ka := by linarith
  -- the multiplier's square times the ratio ρ(N) = nn / N^fi is at least c1 times the multiplier's square
  have scale : ∀ (N : ℝ), 1 ≤ N → ∀ X : ℝ, 0 ≤ X → X ≤ sizeRatio A r nn fi N / c1 * X := fun N hN X hX =>
    le_mul_of_one_le_left hX ((one_le_div hc1).2 (hb N hN).1)
  refine ⟨fun N => L.sd N ^ 2, fun N => sizeRatio A r nn fi N * L.kf N ^ 2, fun N => N ^ val A r fi, qmu, qG,
    fun N => (nn N : ℝ), Gq, 6 * Ka / c1, hL.hs, upper_fmul (c := c2) (fun N hN => ⟨hρ0 N hN, (hb N hN).2⟩)
      (fun N _ => sq_nonneg _) hL.hk2, fun N _ => rfl, hmu, hG, hP, hGq,
    ⟨fun N _ => sq_nonneg _, fun N hN => mul_nonneg (hρ0 N hN) (sq_nonneg _), nmu, nG, fun N _ => Nat.cast_nonneg _,
      nGq⟩,
    CQ_nonneg4 X DX, ⟨EQ_nonneg m _, EQ_nonneg m _, EQ_nonneg m _⟩, fun N hN => ?_,
    fun N hN => (hbS N hN).trans ?_, fun N hN => (hbL N hN).trans ?_, fun N hN => (hbP N hN).trans ?_⟩
  · show EQ Ω m (fun N ω => Ops.linear (L.kf N) (fun i j => L.W0 N i j ω) (X N ω)) N = _
    rw [EQ_linear_init m nn L.kf L.sd L.W0 X N (by exact_mod_cast hL.hm N) (by exact_mod_cast hL.hnn N)
      (hL.hW2 N) (hL.hX2 N) (hL.horth N) (hL.hsd N) (hL.hind N),
      sizeRatio_mul (A := A) (r := r) nn fi hN]
    simp only [CQ]; ring
  all_goals
    have hGq0 := nGq N hN
    have hmu0 := nmu N hN
    have hG0 := nG N hN
    have hx0 := EQ_nonneg nn X N hN
    have hd0 := EQ_nonneg nn (DX 0) N hN
    have hd1 := EQ_nonneg nn (DX 1) N hN
    have hd2 := EQ_nonneg nn (DX 2) N hN
    have hP0 : (0 : ℝ) ≤ (nn N : ℝ) := Nat.cast_nonneg _
    have hk0 := sq_nonneg (L.kf N)
    have hs0 := sq_nonneg (L.sd N)
    simp only [CQ]
    refine le_trans (scale N hN _ (by positivity)) (le_of_eq ?_)
    ring

/-- `LinearInitLower` for a real linear layer: its forward identity with the init variance and multiplier bounded
    below. -/
theorem linearInitLower_of_real {σ k fi : Exp} {m nn : ℝ → ℕ} (L : LinLayer Ω m nn) (X : ∀ N, Ω N → Fin (nn N) → ℝ)
    (DX : Fin 3 → ∀ N, Ω N → Fin (nn N) → ℝ) (DY : Fin 3 → ∀ N, Ω N → Fin (m N) → ℝ)
    (hm : ∀ N, 0 < m N) (hnn : ∀ N, 0 < nn N)
    (hn : SizeTheta A r nn fi)
    (hW2 : ∀ N i j, MemLp (L.W0 N i j) 2) (hX2 : ∀ N j, MemLp (fun ω => X N ω j) 2)
    (horth : ∀ N i j j', j ≠ j' → ∫ ω, L.W0 N i j ω * L.W0 N i j' ω = 0)
    (hsd : ∀ N i j, ∫ ω, (L.W0 N i j ω) ^ 2 = L.sd N ^ 2)
    (hind : ∀ N i, IndepFun (fun ω j => L.W0 N i j ω) (fun ω j => X N ω j))
    (hs : Lower A r (fun N => L.sd N ^ 2) σ) (hk2 : Lower A r (fun N => L.kf N ^ 2) k) :
    LinearInitLower A r (CQ Ω nn X DX) (CQ Ω m (L.out X) DY) σ k fi :=
  by
    obtain ⟨c1, c2, hc1, hc2, hb⟩ := hn.ratio_bounds
    exact ⟨fun N => L.sd N ^ 2, fun N => sizeRatio A r nn fi N * L.kf N ^ 2, fun N => N ^ val A r fi, hs,
      lower_fmul hc1 (fun N hN => (hb N hN).1) hk2, fun N _ => rfl,
      fun N hN => by
        show EQ Ω m (fun N ω => Ops.linear (L.kf N) (fun i j => L.W0 N i j ω) (X N ω)) N = _
        rw [EQ_linear_init m nn L.kf L.sd L.W0 X N (by exact_mod_cast hm N) (by exact_mod_cast hnn N) (hW2 N)
          (hX2 N) (horth N) (hsd N) (hind N), sizeRatio_mul (A := A) (r := r) nn fi hN]
        simp only [CQ]; ring⟩

/-- `BiasZeroClaims` for a real bias (grown value B ~ gr, step ΔB ~ μ in the shared channel), from claims.ADD_BOUND. -/
theorem biasZeroClaims_of_real {μ gr : Exp} {n : ℝ → ℕ} (X B ΔB : ∀ N, Ω N → Fin (n N) → ℝ)
    (DX : Fin 3 → ∀ N, Ω N → Fin (n N) → ℝ) (hX : MsInt Ω n X) (hB : MsInt Ω n B) (hΔB : MsInt Ω n ΔB)
    (hDX : ∀ c, MsInt Ω n (DX c)) (hb : Upper A r (EQ Ω n B) gr) (hmu : Upper A r (EQ Ω n ΔB) μ) :
    BiasZeroClaims A r (CQ Ω n X DX) (CQ Ω n (Mlp2Net.biasOut X B) (Mlp2Net.biasChg X B ΔB DX)) μ gr := by
  have hstep : ∀ c, MsInt Ω n (stepIn ΔB c) := fun c => by
    match c with
    | 0 => exact hΔB
    | 1 => exact fun N => by simp [stepIn, Ops.meanSquare_eq]
    | 2 => exact fun N => by simp [stepIn, Ops.meanSquare_eq]
  have hch : ∀ c (N : ℝ), EQ Ω n (Mlp2Net.biasChg X B ΔB DX c) N
      ≤ 2 * (EQ Ω n (DX c) N + EQ Ω n (stepIn ΔB c) N) := fun c N =>
    EQ_le_two _ (DX c) (stepIn ΔB c) (hDX c) (hstep c) 2 (by norm_num) N (fun ω => by
      have h := add_bound_identity_holds.2.2 (n N) (DX c N ω) (stepIn ΔB c N ω)
      have he : (fun i => Mlp2Net.biasChg X B ΔB DX c N ω i) = fun i => Ops.biasAdd (DX c N ω i) (stepIn ΔB c N ω i) := by
        funext i; simp [Mlp2Net.biasChg, Ops.biasAdd]; ring
      rw [show Mlp2Net.biasChg X B ΔB DX c N ω = fun i => Mlp2Net.biasChg X B ΔB DX c N ω i from rfl, he]
      exact h)
  refine ⟨EQ Ω n B, EQ Ω n ΔB, 2, hb, hmu, EQ_nonneg n B, EQ_nonneg n ΔB, CQ_nonneg4 X DX,
    ⟨EQ_nonneg n _, EQ_nonneg n _, EQ_nonneg n _⟩, fun N _ => ?_, fun N _ => ?_, fun N _ => ?_, fun N _ => ?_⟩
  · simp only [CQ]
    exact EQ_le_two (Mlp2Net.biasOut X B) X B hX hB 2 (by norm_num) N
      (fun ω => add_bound_identity_holds.2.2 (n N) (X N ω) (B N ω))
  · have := hch 0 N; rw [EQ_stepIn] at this; simp only [CQ]; exact this
  · have := hch 1 N; rw [EQ_stepIn] at this; simp only [CQ]; simpa [muQ] using this
  · have := hch 2 N; rw [EQ_stepIn] at this; simp only [CQ]; simpa [muQ] using this

theorem actFn_zero (f : String) (hf : f = "relu" ∨ f = "tanh" ∨ f = "silu" ∨ f = "gelu") : actFn f 0 = 0 := by
  rcases hf with rfl | rfl | rfl | rfl <;> unfold actFn <;> simp [Ops.relu, Ops.tanhAct, Ops.silu, Ops.gelu_real]

/-- `ReluClaims` (the shape the corollaries use for relu and for the bounded activations) for a real activation f ∈
    {relu, tanh, SiLU, GELU}, from claims.ACT_LIPSCHITZ (forward at the base point 0, f(0) = 0, and the change). -/
theorem reluClaims_of_real (f : String) (hf : f = "relu" ∨ f = "tanh" ∨ f = "silu" ∨ f = "gelu") {n : ℝ → ℕ}
    (X : ∀ N, Ω N → Fin (n N) → ℝ) (DX : Fin 3 → ∀ N, Ω N → Fin (n N) → ℝ) (hX : MsInt Ω n X)
    (hDX : ∀ c, MsInt Ω n (DX c)) :
    ReluClaims A r (CQ Ω n X DX) (CQ Ω n (fun N ω i => actFn f (X N ω i)) fun c N ω i =>
      actFn f (X N ω i + DX c N ω i) - actFn f (X N ω i)) := by
  have hf' : f = "relu" ∨ f = "tanh" ∨ f = "sigmoid" ∨ f = "silu" ∨ f = "gelu" := by tauto
  have hch : ∀ c N, EQ Ω n (fun N ω i => actFn f (X N ω i + DX c N ω i) - actFn f (X N ω i)) N
      ≤ 9 / 4 * EQ Ω n (DX c) N := fun c N =>
    EQ_le_one _ (DX c) (hDX c) (9 / 4) N (fun ω => act_change_le f hf' (n N) (X N ω) (DX c N ω))
  refine ⟨9 / 4, CQ_nonneg4 X DX, ⟨EQ_nonneg n _, EQ_nonneg n _, EQ_nonneg n _⟩, fun N _ => ?_,
    fun N _ => hch 0 N, fun N _ => hch 1 N, fun N _ => hch 2 N⟩
  simp only [CQ]
  refine EQ_le_one (fun N ω i => actFn f (X N ω i)) X hX (9 / 4) N (fun ω => ?_)
  have h := act_change_le f hf' (n N) (fun _ => 0) (X N ω)
  simpa [actFn_zero f hf] using h

/-- `NormClaims` for a real RMS norm with a uniform gain gv ~ σ and gain step dg ~ μ (the norm's input concentrating:
    ms ≥ xlow for every draw, E ms ≤ Cx xlow), from claims.RMS_NORM_OUTPUT and the norm's Lipschitz bound. -/
theorem normClaims_of_real {σ μ : Exp} {n : ℝ → ℕ} (eps gv dg xlow : ℝ → ℝ) (heps : ∀ N, 0 ≤ eps N)
    (X : ∀ N, Ω N → Fin (n N) → ℝ) (DX : Fin 3 → ∀ N, Ω N → Fin (n N) → ℝ) (hDX : ∀ c, MsInt Ω n (DX c))
    (hrel : ∀ c, MsInt Ω n (normRel n eps gv X DX c)) (hxlow : ∀ N ω, xlow N ≤ Ops.meanSquare (n N) (X N ω))
    (hxpos : ∀ N : ℝ, 1 ≤ N → 0 < xlow N) (Cx : ℝ) (hconc : ∀ N : ℝ, 1 ≤ N → EQ Ω n X N ≤ Cx * xlow N)
    (hg : Upper A r (fun N => gv N ^ 2) σ) (hmu : Upper A r (fun N => dg N ^ 2) μ) :
    NormClaims A r (CQ Ω n X DX)
      (CQ Ω n (fun N ω => Ops.rmsnormGain (eps N) (fun _ => gv N) (X N ω)) (normChg n eps gv dg X DX)) σ μ := by
  obtain ⟨hb1, hb2, hb3⟩ := normChange_bounds n eps gv dg xlow heps X DX hDX hrel hxlow hxpos Cx hconc
  refine ⟨fun N => gv N ^ 2, fun N => 2 * dg N ^ 2, fun c N => 2 * EQ Ω n (normRel n eps gv X DX c) N, 1,
    8 * |Cx|, 8, hg, ?_, ⟨fun N _ => sq_nonneg _, fun N _ => by positivity, fun c => ⟨fun N hN => by
      have := EQ_nonneg n (normRel n eps gv X DX c) N hN; linarith, CQ_nonneg n X DX c⟩⟩,
    ⟨EQ_nonneg n _, EQ_nonneg n _, EQ_nonneg n _⟩, fun N _ => ?_, fun c N hN => by
      simpa [chq_CQ, CQ_fst] using hb1 c N hN, fun c N hN => hb2 c N hN, fun c N hN => by
      simpa [chq_CQ, CQ_fst] using hb3 c N hN⟩
  · obtain ⟨C, hC⟩ := hmu
    exact ⟨2 * C, fun N hN => by have := hC N hN; show 2 * dg N ^ 2 ≤ _; nlinarith⟩
  · rw [one_mul]
    simp only [CQ]
    exact EQ_le_const (fun N ω => Ops.rmsnormGain (eps N) (fun _ => gv N) (X N ω)) _ N
      (fun ω => (rms_norm_output_identity_holds (n N) (eps N) (gv N) (X N ω) (heps N)).2)

/-- `NormLower` for a real RMS norm, from claims.RMS_NORM_OUTPUT_LOWER (the input's mean square positive and at least
    ε for every draw, the output's mean square integrable). -/
theorem normLower_of_real {σ : Exp} {n : ℝ → ℕ} (eps gv : ℝ → ℝ) (heps : ∀ N, 0 ≤ eps N)
    (X : ∀ N, Ω N → Fin (n N) → ℝ) (DY : Fin 3 → ∀ N, Ω N → Fin (n N) → ℝ)
    (hpos : ∀ N ω, 0 < Ops.meanSquare (n N) (X N ω)) (hge : ∀ N ω, eps N ≤ Ops.meanSquare (n N) (X N ω))
    (hout : MsInt Ω n fun N ω => Ops.rmsnormGain (eps N) (fun _ => gv N) (X N ω))
    (hg : Lower A r (fun N => gv N ^ 2) σ) :
    NormLower A r (CQ Ω n (fun N ω => Ops.rmsnormGain (eps N) (fun _ => gv N) (X N ω)) DY) σ := by
  refine ⟨fun N => gv N ^ 2, 1 / 2, hg, by norm_num, fun N _ => ?_⟩
  simp only [CQ]
  unfold EQ
  calc 1 / 2 * gv N ^ 2 = ∫ _ : Ω N, gv N ^ 2 / 2 := by simp; ring
    _ ≤ ∫ ω, Ops.meanSquare (n N) (Ops.rmsnormGain (eps N) (fun _ => gv N) (X N ω)) :=
        integral_mono (integrable_const _) (hout N) (fun ω =>
          (rms_norm_output_lower_identity_holds (n N) (eps N) 0 (fun _ => gv N) (X N ω) (heps N) (hpos N ω)
            (hge N ω) le_rfl).2 (gv N))

/-- `SoftmaxClaims` for a real causal softmax row (attended scores within 2M for every draw, T ≤ c (q + 1) with
    T of order N^keys keys, `SizeTheta`), from claims.SOFTMAX_UNIFORM_INIT and SOFTMAX_DERIVATIVE (the change to first order). -/
theorem softmaxClaims_of_real {keys : Exp} (T : ℝ → ℕ) (q : ∀ N, Fin (T N)) (s : ∀ N, Ω N → Fin (T N) → ℝ)
    (DS : Fin 3 → ∀ N, Ω N → Fin (T N) → ℝ) (hDS : ∀ c, MsInt Ω T (DS c)) (M cc : ℝ)
    (hM : ∀ N ω j k, j ≤ q N → k ≤ q N → s N ω j - s N ω k ≤ 2 * M)
    (hc : ∀ N, (T N : ℝ) ≤ cc * (((q N : ℕ) : ℝ) + 1)) (hT : SizeTheta A r T keys) :
    SoftmaxClaims A r (CQ Ω T s DS)
      (CQ Ω T (fun N ω => Ops.causalSoftmaxRow (q N) (s N ω)) fun c N ω => softmaxJvp (q N) (s N ω) (DS c N ω))
      keys := by
  obtain ⟨cT, c2, hcT, hc2, hb⟩ := hT
  refine ⟨fun N => N ^ val A r keys, max (Real.exp (4 * M) * |cc| / cT ^ 2) (Real.exp (4 * M) * cc ^ 2 / cT ^ 2),
    fun N _ => rfl, fun c => CQ_nonneg T s DS c, ⟨EQ_nonneg T _, EQ_nonneg T _, EQ_nonneg T _⟩, fun N hN => ?_,
    fun c N hN => ?_⟩
  · exact (EQ_softmax_row_le_c T q s M cc hM hc cT hcT (fun N hN => (hb N hN).1) N hN).trans (le_max_left _ _)
  · have h := EQ_softmaxBack_le_c T q s (DS c) (hDS c) M cc hM hc cT hcT (fun N hN => (hb N hN).1) N hN
    have h0 := EQ_nonneg T (DS c) N hN
    calc chq (CQ Ω T _ _) c N * (N ^ val A r keys) ^ 2 ≤ Real.exp (4 * M) * cc ^ 2 / cT ^ 2 * EQ Ω T (DS c) N := by
          simpa [chq_CQ, softmaxJvp] using h
      _ ≤ _ := by rw [chq_CQ]; exact mul_le_mul_of_nonneg_right (le_max_right _ _) h0

/-- `ReshapeClaims` for a real reshape (a bijection σ of the entries), from claims.RESHAPE_FORWARD. -/
theorem reshapeClaims_of_real {m n : ℝ → ℕ} (σ : ∀ N, Fin (m N) → Fin (n N)) (hσ : ∀ N, Function.Bijective (σ N))
    (X : ∀ N, Ω N → Fin (n N) → ℝ) (DX : Fin 3 → ∀ N, Ω N → Fin (n N) → ℝ) :
    ReshapeClaims A r (CQ Ω n X DX) (CQ Ω m (fun N ω => Ops.reindex (σ N) (X N ω)) fun c N ω =>
      Ops.reindex (σ N) (fun i => X N ω i + DX c N ω i) - Ops.reindex (σ N) (X N ω)) := by
  have hre : ∀ (Y : ∀ N, Ω N → Fin (n N) → ℝ) N,
      EQ Ω m (fun N ω => Ops.reindex (σ N) (Y N ω)) N = EQ Ω n Y N := fun Y N => by
    have := EQ_eq_mul (fun N ω => Ops.reindex (σ N) (Y N ω)) Y (fun _ => 1) N (fun ω => by
      rw [one_mul]; exact (reshape_forward_identity_holds (m N) (n N) (σ N) (Y N ω)).2 (hσ N))
    rw [this, one_mul]
  refine ⟨1, EQ_nonneg n X, fun c => CQ_nonneg n X DX c, ⟨EQ_nonneg m _, EQ_nonneg m _, EQ_nonneg m _⟩,
    fun N _ => by simp only [CQ]; rw [hre, one_mul], fun c N _ => ?_⟩
  have e : (fun N ω => Ops.reindex (σ N) (fun i => X N ω i + DX c N ω i) - Ops.reindex (σ N) (X N ω))
      = fun N ω => Ops.reindex (σ N) (DX c N ω) := by
    funext N ω i; simp [Ops.reindex]
  rw [chq_CQ, chq_CQ, e, hre, one_mul]

/-- `AddClaims` for a real sum, from claims.ADD_BOUND (forward and change). -/
theorem addClaims_of_real {n : ℝ → ℕ} (X Y : ∀ N, Ω N → Fin (n N) → ℝ) (DX DY : Fin 3 → ∀ N, Ω N → Fin (n N) → ℝ)
    (hX : MsInt Ω n X) (hY : MsInt Ω n Y) (hDX : ∀ c, MsInt Ω n (DX c)) (hDY : ∀ c, MsInt Ω n (DY c)) :
    AddClaims A r (CQ Ω n X DX) (CQ Ω n Y DY)
      (CQ Ω n (fun N ω i => Ops.biasAdd (X N ω i) (Y N ω i)) fun c N ω i =>
        Ops.biasAdd (X N ω i + DX c N ω i) (Y N ω i + DY c N ω i) - Ops.biasAdd (X N ω i) (Y N ω i)) := by
  refine ⟨2, ⟨EQ_nonneg n X, EQ_nonneg n Y⟩, fun c => ⟨CQ_nonneg n X DX c, CQ_nonneg n Y DY c⟩,
    ⟨EQ_nonneg n _, EQ_nonneg n _, EQ_nonneg n _⟩, fun N _ => by
      simp only [CQ]
      exact EQ_le_two (fun N ω i => Ops.biasAdd (X N ω i) (Y N ω i)) X Y hX hY 2 (by norm_num) N
        (fun ω => add_bound_identity_holds.2.2 (n N) (X N ω) (Y N ω)),
    fun c N _ => ?_⟩
  simp only [chq_CQ]
  exact EQ_le_two _ (DX c) (DY c) (hDX c) (hDY c) 2 (by norm_num) N (fun ω => by
    have h := add_bound_identity_holds.2.2 (n N) (DX c N ω) (DY c N ω)
    have he : (fun i => Ops.biasAdd (X N ω i + DX c N ω i) (Y N ω i + DY c N ω i) - Ops.biasAdd (X N ω i) (Y N ω i))
        = fun i => Ops.biasAdd (DX c N ω i) (DY c N ω i) := by
      funext i; simp [Ops.biasAdd]; ring
    rw [he]; exact h)

/-- The stream's change: all of it in the prop channel, the sum of its input's channel changes. -/
def streamChg {n : ℝ → ℕ} (DX : Fin 3 → ∀ N, Ω N → Fin (n N) → ℝ) : Fin 3 → ∀ N, Ω N → Fin (n N) → ℝ
  | 2 => fun N ω i => DX 0 N ω i + DX 1 N ω i + DX 2 N ω i
  | _ => fun _ _ _ => 0

/-- `StreamClaims` for the stream's start (the identity on the embedding): its forward value is its input, and its
    real change, the sum of the input's channel changes, is carried in the prop channel, at most 3 times the sum of
    the channels' mean squares (ms of a sum of three). -/
theorem streamClaims_of_real {n : ℝ → ℕ} (X : ∀ N, Ω N → Fin (n N) → ℝ) (DX : Fin 3 → ∀ N, Ω N → Fin (n N) → ℝ)
    (hDX : ∀ c, MsInt Ω n (DX c)) :
    StreamClaims A r (CQ Ω n X DX) (CQ Ω n X (streamChg DX)) := by
  have hz : ∀ N, EQ Ω n (fun _ _ _ => (0 : ℝ)) N = 0 := fun N => by unfold EQ; simp [Ops.meanSquare_eq]
  refine ⟨CQ Ω n X DX, 3, fun N _ => rfl, fun c N _ => le_rfl, ⟨EQ_nonneg n _, EQ_nonneg n _, EQ_nonneg n _,
    EQ_nonneg n _⟩, fun N _ => ⟨hz N, hz N⟩, fun N _ => ?_⟩
  exact EQ_add3_le (DX 0) (DX 1) (DX 2) (hDX 0) (hDX 1) (hDX 2) N

end TensorEngine.Rules
