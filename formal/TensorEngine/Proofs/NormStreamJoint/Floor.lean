/- Normalised-stream transport at α = 1 with the branch normalised by `rmsnorm ε_B` (gpt-6-pro p27, Theorem 8,
   deterministic part), on the executed op: each block is `DepthRay.ngptBlock` = `Ops.normResidual`
   (`torch_ops.normalized_residual`, stream eps ε ∈ [0, 1/4]) of the stream with the branch through `rmsnorm ε_B`.

   Verifies the transport part of `NORMALIZED_STREAM_TRANSPORT` for the engine's α = 1 rows (|factor·step| ≤ A/L, the
   step's init L^-1; A grows like the number t of Adam steps through the step's lr L^-1): for L ≥ 32A the stream from
   block j to block m moves two streams apart by at most exp(4(d0 + 4A/L) + (A/L) Σ_{j ≤ l < m} (17 + K_l Λ_l)),
   K_l the branch's Lipschitz constant and Λ_l = min(1/√ε_B, 2/max(r(F x_l), r(F y_l))), r = √(ms + ε_B), the branch
   normaliser's local constant at the realised states (`ngpt_transport_local`). This is free of width and depth given
   the realised average of K_l Λ_l is O(1): the Lipschitz constant times the local normaliser constant, the quantity
   the assumption's average clause bounds (the unproved probabilistic part, p27 (5.2)). The
   global floor Λ_l ≤ 1/√ε_B (Theorem 8's proof, Λ = 1/ρ) is a corollary but vacuous at the executed ε_B = 1e-12.
   The bound is metric (no Jacobians), so it covers ReLU branches; no lower bound on the raw branch RMS is assumed. -/
import TensorEngine.Proofs.DepthRay.Sphere

open Finset

noncomputable section

namespace TensorEngine.NormStreamJoint

open TensorEngine.DepthRay TensorEngine.Programs
open TensorEngine.Programs.ResNet (nrm nrm_nonneg nrm_sq nrm_add_le nrm_le_mul ms_nonneg')
open Ops

variable {n : ℕ}

/-! ### The branch normaliser's local Lipschitz constant -/

lemma nrm_sub_comm (u v : Fin n → ℝ) : nrm (fun i => u i - v i) = nrm (fun i => v i - u i) := by
  simp only [nrm, Stab.ms]
  rw [sum_congr rfl fun i _ => (by ring : (u i - v i) ^ 2 = (v i - u i) ^ 2)]

/-- √(p² + e) ≤ √(q² + e) + t when p ≤ q + t. -/
lemma sqrt_sq_add_le {p q e t : ℝ} (hp : 0 ≤ p) (hq : 0 ≤ q) (he : 0 ≤ e) (ht0 : 0 ≤ t) (ht : p ≤ q + t) :
    Real.sqrt (p ^ 2 + e) ≤ Real.sqrt (q ^ 2 + e) + t := by
  have hs2 : Real.sqrt (q ^ 2 + e) ^ 2 = q ^ 2 + e := Real.sq_sqrt (by positivity)
  have hqs : q ≤ Real.sqrt (q ^ 2 + e) := by
    calc q = Real.sqrt (q ^ 2) := (Real.sqrt_sq hq).symm
      _ ≤ _ := Real.sqrt_le_sqrt (by linarith)
  calc Real.sqrt (p ^ 2 + e) ≤ Real.sqrt ((Real.sqrt (q ^ 2 + e) + t) ^ 2) := Real.sqrt_le_sqrt (by
        nlinarith [mul_le_mul_of_nonneg_left hqs ht0, pow_le_pow_left₀ hp ht 2])
    _ = _ := Real.sqrt_sq (by positivity)

/-- The normaliser's radius r(u) = √(ms u + ε) is 1-Lipschitz in RMS. -/
lemma radius_sub_le {eps : ℝ} (heps : 0 ≤ eps) (u v : Fin n → ℝ) :
    |Real.sqrt (Stab.ms u + eps) - Real.sqrt (Stab.ms v + eps)| ≤ nrm (fun i => u i - v i) := by
  have hu : nrm u ≤ nrm v + nrm (fun i => u i - v i) := by
    simpa [add_comm] using nrm_add_le (fun i => u i - v i) v
  have hv : nrm v ≤ nrm u + nrm (fun i => u i - v i) := by
    rw [nrm_sub_comm]
    simpa [add_comm] using nrm_add_le (fun i => v i - u i) u
  rw [← nrm_sq u, ← nrm_sq v, abs_sub_le_iff]
  constructor
  · linarith [sqrt_sq_add_le (nrm_nonneg u) (nrm_nonneg v) heps (nrm_nonneg _) hu]
  · linarith [sqrt_sq_add_le (nrm_nonneg v) (nrm_nonneg u) heps (nrm_nonneg _) hv]

/-- `rmsnorm ε` is locally Lipschitz with constant 2/r(u): ‖N u − N v‖ ≤ 2‖u − v‖ / √(ms u + ε). -/
lemma nrm_rmsnorm_local {eps : ℝ} (heps : 0 < eps) (u v : Fin n → ℝ) :
    nrm (fun i => rmsnorm eps u i - rmsnorm eps v i)
      ≤ 2 / Real.sqrt (Stab.ms u + eps) * nrm (fun i => u i - v i) := by
  have hru : 0 < Real.sqrt (Stab.ms u + eps) := Real.sqrt_pos.2 (by linarith [ms_nonneg' u])
  have hrv : 0 < Real.sqrt (Stab.ms v + eps) := Real.sqrt_pos.2 (by linarith [ms_nonneg' v])
  have hm : ∀ w : Fin n → ℝ, meanSquare n w = Stab.ms w := fun w => by simp [Stab.ms, meanSquare_eq]
  have e : (fun i => rmsnorm eps u i - rmsnorm eps v i)
      = fun i => (u i - v i) * (1 / Real.sqrt (Stab.ms u + eps))
        + rmsnorm eps v i * ((Real.sqrt (Stab.ms v + eps) - Real.sqrt (Stab.ms u + eps))
          / Real.sqrt (Stab.ms u + eps)) := by
    funext i
    simp only [rmsnorm_apply, hm]
    field_simp
    ring
  have hN : nrm (rmsnorm eps v) ≤ 1 := nrm_le_one (ms_rmsnorm_le_one heps.le v)
  have hr : |(Real.sqrt (Stab.ms v + eps) - Real.sqrt (Stab.ms u + eps)) / Real.sqrt (Stab.ms u + eps)|
      ≤ nrm (fun i => u i - v i) / Real.sqrt (Stab.ms u + eps) := by
    rw [abs_div, abs_of_pos hru, abs_sub_comm]
    exact div_le_div_of_nonneg_right (radius_sub_le heps.le u v) hru.le
  rw [e]
  calc _ ≤ _ := nrm_add_le _ _
    _ ≤ 1 / Real.sqrt (Stab.ms u + eps) * nrm (fun i => u i - v i)
        + |(Real.sqrt (Stab.ms v + eps) - Real.sqrt (Stab.ms u + eps)) / Real.sqrt (Stab.ms u + eps)|
          * nrm (rmsnorm eps v) := add_le_add
        (nrm_le_mul (by positivity) _ _ fun i => le_of_eq (by rw [abs_mul, abs_of_pos (one_div_pos.2 hru), mul_comm]))
        (nrm_le_mul (abs_nonneg _) _ _ fun i => le_of_eq (by rw [abs_mul, mul_comm]))
    _ ≤ 1 / Real.sqrt (Stab.ms u + eps) * nrm (fun i => u i - v i)
        + nrm (fun i => u i - v i) / Real.sqrt (Stab.ms u + eps) * 1 :=
        add_le_add le_rfl (mul_le_mul hr hN (nrm_nonneg _) (div_nonneg (nrm_nonneg _) hru.le))
    _ = _ := by ring

/-- Block l's branch-normaliser constant at a pair of branch outputs: min(1/√ε_B, 2/max(r(u), r(v))). -/
def branchLam (epsB : ℝ) (u v : Fin n → ℝ) : ℝ :=
  min (1 / Real.sqrt epsB) (2 / max (Real.sqrt (Stab.ms u + epsB)) (Real.sqrt (Stab.ms v + epsB)))

lemma branchLam_nonneg (epsB : ℝ) (u v : Fin n → ℝ) : 0 ≤ branchLam epsB u v :=
  le_min (by positivity) (div_nonneg zero_le_two (le_max_of_le_left (Real.sqrt_nonneg _)))

lemma branchLam_le_floor (epsB : ℝ) (u v : Fin n → ℝ) : branchLam epsB u v ≤ 1 / Real.sqrt epsB :=
  min_le_left _ _

lemma branchLam_le {epsB : ℝ} (hepsB : 0 < epsB) (u v : Fin n → ℝ) :
    branchLam epsB u v ≤ 2 / Real.sqrt (Stab.ms u + epsB) :=
  (min_le_right _ _).trans (div_le_div_of_nonneg_left zero_le_two
    (Real.sqrt_pos.2 (by linarith [ms_nonneg' u])) (le_max_left _ _))

/-- The floored normaliser `rmsnorm ε_B` is `branchLam`-Lipschitz at every pair. -/
lemma nrm_rmsnorm_branchLam {epsB : ℝ} (hepsB : 0 < epsB) (u v : Fin n → ℝ) :
    nrm (fun i => rmsnorm epsB u i - rmsnorm epsB v i) ≤ branchLam epsB u v * nrm (fun i => u i - v i) := by
  rw [branchLam, min_mul_of_nonneg _ _ (nrm_nonneg _)]
  refine le_min (nrm_rmsnorm_sub_le hepsB.le hepsB (by positivity)
    (le_of_eq (by rw [div_pow, one_pow, Real.sq_sqrt hepsB.le, div_mul_cancel₀ 1 hepsB.ne']))
    u v (by linarith [ms_nonneg' u]) (by linarith [ms_nonneg' v])) ?_
  rcases le_total (Real.sqrt (Stab.ms u + epsB)) (Real.sqrt (Stab.ms v + epsB)) with h | h
  · rw [max_eq_right h, nrm_sub_comm, nrm_sub_comm u]
    exact nrm_rmsnorm_local hepsB v u
  · rw [max_eq_left h]
    exact nrm_rmsnorm_local hepsB u v

/-! ### The stack -/

/-- **Stack Lipschitz bound**: L blocks with |factor·step| ≤ a whose normalised branches are M_l-Lipschitz at the
    realised pair map two invariant starts at distance d to distance ≤ exp(4 d0 + a Σ_{k<l} (17 + M_k)) d. -/
theorem stack_lip {L : ℕ} {eps epsB factor a d0 : ℝ} {step : ℕ → Fin n → ℝ} {F : ℕ → (Fin n → ℝ) → Fin n → ℝ}
    {M : ℕ → ℝ} {x0 y0 : Fin n → ℝ} (heps : 0 ≤ eps) (heps' : eps ≤ 1 / 4) (hepsB : 0 ≤ epsB) (ha : 0 ≤ a)
    (ha' : a ≤ 1 / 32) (hd0 : 0 ≤ d0) (hd : d0 + 4 * a ≤ 1 / 4) (hx0 : SInv eps d0 x0) (hy0 : SInv eps d0 y0)
    (he : ∀ l < L, ∀ i, |factor * step l i| ≤ a) (hM0 : ∀ l < L, 0 ≤ M l)
    (hM : ∀ l < L, nrm (fun i => rmsnorm epsB (F l (ngptStream eps epsB factor step F x0 l)) i
        - rmsnorm epsB (F l (ngptStream eps epsB factor step F y0 l)) i)
      ≤ M l * nrm (fun i => ngptStream eps epsB factor step F x0 l i - ngptStream eps epsB factor step F y0 l i)) :
    ∀ l ≤ L, nrm (fun i => ngptStream eps epsB factor step F x0 l i - ngptStream eps epsB factor step F y0 l i)
      ≤ Real.exp (4 * d0 + a * ∑ k ∈ range l, (17 + M k)) * nrm (fun i => x0 i - y0 i) := by
  set X := ngptStream eps epsB factor step F x0
  set Y := ngptStream eps epsB factor step F y0
  set D : ℕ → ℝ := fun k => d0 * (1 / 2) ^ k + 4 * a
  set s : ℕ → ℝ := fun k => 2 * (D k + 4 * a) + a * (1 + M k)
  have hI := stream_inv (F := F) heps heps' hepsB ha ha' hd0 hd hx0 he
  have hJ := stream_inv (F := F) heps heps' hepsB ha ha' hd0 hd hy0 he
  have hprod : ∀ l ≤ L, nrm (fun i => X l i - Y l i) ≤ Real.exp (∑ k ∈ range l, s k) * nrm (fun i => x0 i - y0 i) := by
    intro l hl
    induction l with
    | zero => simp [X, Y, ngptStream]
    | succ l ih =>
        have hlL : l < L := by omega
        have hp : d0 * (1 / 2) ^ l ≤ d0 := mul_le_of_le_one_right hd0 (pow_le_one₀ (by norm_num) (by norm_num))
        have hDl : 0 ≤ D l := by positivity
        have hblk := block_lip_of heps heps' hepsB ha ha' hDl (by simp only [D]; linarith)
          (hI l hlL.le) (hJ l hlL.le) (he l hlL) (hM l hlL)
        have hexp : (1 + 2 * (D l + 4 * a)) * (1 + a * (1 + M l)) ≤ Real.exp (s l) := by
          rw [show s l = 2 * (D l + 4 * a) + a * (1 + M l) from rfl, Real.exp_add]
          have h1 := Real.add_one_le_exp (2 * (D l + 4 * a))
          have h2 := Real.add_one_le_exp (a * (1 + M l))
          have h3 := mul_nonneg ha (add_nonneg zero_le_one (hM0 l hlL))
          exact mul_le_mul (by linarith) (by linarith) (by linarith) (Real.exp_pos _).le
        have hd := nrm_nonneg (fun i => X l i - Y l i)
        calc nrm (fun i => X (l + 1) i - Y (l + 1) i)
            ≤ (1 + 2 * (D l + 4 * a)) * (1 + a * (1 + M l)) * nrm (fun i => X l i - Y l i) := hblk
          _ ≤ Real.exp (s l) * (Real.exp (∑ k ∈ range l, s k) * nrm (fun i => x0 i - y0 i)) :=
              mul_le_mul hexp (ih hlL.le) hd (Real.exp_pos _).le
          _ = _ := by rw [sum_range_succ, Real.exp_add (∑ k ∈ range l, s k) (s l)]; ring
  intro l hl
  refine (hprod l hl).trans (mul_le_mul_of_nonneg_right (Real.exp_le_exp.2 ?_) (nrm_nonneg _))
  have e : ∀ k, s k = 2 * d0 * (1 / 2) ^ k + a * (17 + M k) := fun k => by
    simp only [s, D]
    ring
  simp only [e, sum_add_distrib, ← mul_sum]
  nlinarith [sum_geometric_two_le l]

/-- The stream after j + k blocks is the window map of blocks j .. j+k-1 applied to the stream after j blocks. -/
lemma stream_window {eps epsB factor : ℝ} (step : ℕ → Fin n → ℝ) (F : ℕ → (Fin n → ℝ) → Fin n → ℝ)
    (x0 : Fin n → ℝ) (j : ℕ) : ∀ k, ngptStream eps epsB factor step F x0 (j + k)
      = ngptStream eps epsB factor (fun k => step (j + k)) (fun k => F (j + k))
          (ngptStream eps epsB factor step F x0 j) k
  | 0 => rfl
  | k + 1 => by
      show ngptBlock eps epsB factor (step (j + k)) (F (j + k)) (ngptStream eps epsB factor step F x0 (j + k)) = _
      rw [stream_window step F x0 j k]
      rfl

/-- **α = 1 transport, local form (p27 Thm 8, deterministic part)**: with |factor·step| ≤ A/L, L ≥ 32A, stream
    ε ∈ [0, 1/4], ε_B > 0, K_l-Lipschitz branches and starts in `SInv ε d0` with d0 + 4A/L ≤ 1/8, two streams' distance
    grows from block j to block m by at most exp(4(d0 + 4A/L) + (A/L) Σ_{j ≤ l < m} (17 + K_l Λ_l)), Λ_l = `branchLam`
    at the realised branch outputs. Free of width and depth given the realised average of K_l Λ_l is O(1) (the
    unproved probabilistic part, p27 (5.2)). Verifies `NORMALIZED_STREAM_TRANSPORT`'s transport bound at α = 1. -/
theorem ngpt_transport_local {L : ℕ} {eps epsB factor A d0 : ℝ} {step : ℕ → Fin n → ℝ}
    {F : ℕ → (Fin n → ℝ) → Fin n → ℝ} {K : ℕ → ℝ} {x0 y0 : Fin n → ℝ} (heps : 0 ≤ eps) (heps' : eps ≤ 1 / 4)
    (hepsB : 0 < epsB) (hA : 0 ≤ A) (hL : 32 * A ≤ L) (hd0 : 0 ≤ d0) (hd : d0 + 4 * (A / L) ≤ 1 / 8)
    (hx0 : SInv eps d0 x0) (hy0 : SInv eps d0 y0) (he : ∀ l < L, ∀ i, |factor * step l i| ≤ A / L)
    (hK : ∀ l < L, 0 ≤ K l)
    (hF : ∀ l < L, ∀ x y, nrm (fun i => F l x i - F l y i) ≤ K l * nrm (fun i => x i - y i)) (j m : ℕ)
    (hjm : j ≤ m) (hmL : m ≤ L) :
    nrm (fun i => ngptStream eps epsB factor step F x0 m i - ngptStream eps epsB factor step F y0 m i)
      ≤ Real.exp (4 * (d0 + 4 * (A / L)) + A / L * ∑ k ∈ Ico j m,
          (17 + K k * branchLam epsB (F k (ngptStream eps epsB factor step F x0 k))
            (F k (ngptStream eps epsB factor step F y0 k))))
        * nrm (fun i => ngptStream eps epsB factor step F x0 j i - ngptStream eps epsB factor step F y0 j i) := by
  obtain ⟨k, rfl⟩ : ∃ k, m = j + k := ⟨m - j, by omega⟩
  obtain ⟨ha, ha', -⟩ := step_scale hA hL
  have hI := stream_inv (F := F) heps heps' hepsB.le ha ha' hd0 (by linarith) hx0 he j (by omega)
  have hJ := stream_inv (F := F) heps heps' hepsB.le ha ha' hd0 (by linarith) hy0 he j (by omega)
  have hp : d0 * (1 / 2) ^ j ≤ d0 := mul_le_of_le_one_right hd0 (pow_le_one₀ (by norm_num) (by norm_num))
  have hp0 : 0 ≤ d0 * (1 / 2) ^ j := by positivity
  have h := stack_lip (L := k) (step := fun i => step (j + i)) (F := fun i => F (j + i))
    (M := fun i => K (j + i) * branchLam epsB (F (j + i) (ngptStream eps epsB factor step F x0 (j + i)))
      (F (j + i) (ngptStream eps epsB factor step F y0 (j + i))))
    heps heps' hepsB.le ha ha' (by positivity) (by linarith) hI hJ (fun i hi => he (j + i) (by omega))
    (fun i hi => mul_nonneg (hK _ (by omega)) (branchLam_nonneg _ _ _)) (fun i hi => by
      simp only [← stream_window step F x0 j, ← stream_window step F y0 j]
      refine (nrm_rmsnorm_branchLam hepsB _ _).trans ?_
      exact (mul_le_mul_of_nonneg_left (hF (j + i) (by omega) _ _) (branchLam_nonneg _ _ _)).trans_eq (by ring))
    k le_rfl
  rw [stream_window step F x0 j k, stream_window step F y0 j k]
  refine h.trans (mul_le_mul_of_nonneg_right (Real.exp_le_exp.2 ?_) (nrm_nonneg _))
  rw [sum_Ico_eq_sum_range, Nat.add_sub_cancel_left]
  linarith

/-- The global floor (Theorem 8's Λ = 1/ρ): the same with K_l/√ε_B in place of K_l Λ_l. Vacuous at the executed
    ε_B = 1e-12 unless K_l ≲ √ε_B. -/
theorem ngpt_transport_floor {L : ℕ} {eps epsB factor A d0 : ℝ} {step : ℕ → Fin n → ℝ}
    {F : ℕ → (Fin n → ℝ) → Fin n → ℝ} {K : ℕ → ℝ} {x0 y0 : Fin n → ℝ} (heps : 0 ≤ eps) (heps' : eps ≤ 1 / 4)
    (hepsB : 0 < epsB) (hA : 0 ≤ A) (hL : 32 * A ≤ L) (hd0 : 0 ≤ d0) (hd : d0 + 4 * (A / L) ≤ 1 / 8)
    (hx0 : SInv eps d0 x0) (hy0 : SInv eps d0 y0) (he : ∀ l < L, ∀ i, |factor * step l i| ≤ A / L)
    (hK : ∀ l < L, 0 ≤ K l)
    (hF : ∀ l < L, ∀ x y, nrm (fun i => F l x i - F l y i) ≤ K l * nrm (fun i => x i - y i)) (j m : ℕ)
    (hjm : j ≤ m) (hmL : m ≤ L) :
    nrm (fun i => ngptStream eps epsB factor step F x0 m i - ngptStream eps epsB factor step F y0 m i)
      ≤ Real.exp (4 * (d0 + 4 * (A / L)) + A / L * ∑ k ∈ Ico j m, (17 + K k / Real.sqrt epsB))
        * nrm (fun i => ngptStream eps epsB factor step F x0 j i - ngptStream eps epsB factor step F y0 j i) := by
  obtain ⟨ha, -, -⟩ := step_scale hA hL
  refine (ngpt_transport_local heps heps' hepsB hA hL hd0 hd hx0 hy0 he hK hF j m hjm hmL).trans
    (mul_le_mul_of_nonneg_right (Real.exp_le_exp.2 ?_) (nrm_nonneg _))
  have hs : ∑ k ∈ Ico j m, (17 + K k * branchLam epsB (F k (ngptStream eps epsB factor step F x0 k))
        (F k (ngptStream eps epsB factor step F y0 k))) ≤ ∑ k ∈ Ico j m, (17 + K k / Real.sqrt epsB) :=
      sum_le_sum fun k hk => by
    have hkL : k < L := by simp only [mem_Ico] at hk; omega
    rw [div_eq_mul_one_div (K k)]
    exact add_le_add le_rfl (mul_le_mul_of_nonneg_left (branchLam_le_floor epsB
      (F k (ngptStream eps epsB factor step F x0 k)) (F k (ngptStream eps epsB factor step F y0 k))) (hK k hkL))
  nlinarith [mul_le_mul_of_nonneg_left hs ha]

/-! ### The executed ReLU MLP branch -/

open TensorEngine.Rules.TrainedDeep (OpG)

/-- **The local transport bound for the executed nGPT MLP** W_b relu(W_a x) (`prenorm_mlp_stack(stream="normalized")`)
    with RMS operator envelopes aA_l, aB_l: K_l = aB_l aA_l (p27 (5.1) with M_ℓ's 1/ρ replaced by the realised Λ_l). -/
theorem ngpt_mlp_transport_local {m L : ℕ} {ka kb eps epsB factor A d0 : ℝ} {step : ℕ → Fin n → ℝ}
    {Wa : ℕ → Fin m → Fin n → ℝ} {Wb : ℕ → Fin n → Fin m → ℝ} {aA aB : ℕ → ℝ} {x0 y0 : Fin n → ℝ}
    (haA : ∀ l < L, 0 ≤ aA l) (haB : ∀ l < L, 0 ≤ aB l) (hWa : ∀ l < L, OpG ka (Wa l) (aA l))
    (hWb : ∀ l < L, OpG kb (Wb l) (aB l)) (heps : 0 ≤ eps) (heps' : eps ≤ 1 / 4) (hepsB : 0 < epsB) (hA : 0 ≤ A)
    (hL : 32 * A ≤ L) (hd0 : 0 ≤ d0) (hd : d0 + 4 * (A / L) ≤ 1 / 8) (hx0 : SInv eps d0 x0) (hy0 : SInv eps d0 y0)
    (he : ∀ l < L, ∀ i, |factor * step l i| ≤ A / L) (j m' : ℕ) (hjm : j ≤ m') (hmL : m' ≤ L) :
    nrm (fun i => ngptStream eps epsB factor step (fun l => ngptMlp ka kb (Wa l) (Wb l)) x0 m' i
        - ngptStream eps epsB factor step (fun l => ngptMlp ka kb (Wa l) (Wb l)) y0 m' i)
      ≤ Real.exp (4 * (d0 + 4 * (A / L)) + A / L * ∑ k ∈ Ico j m',
          (17 + aB k * aA k * branchLam epsB
            (ngptMlp ka kb (Wa k) (Wb k) (ngptStream eps epsB factor step (fun l => ngptMlp ka kb (Wa l) (Wb l)) x0 k))
            (ngptMlp ka kb (Wa k) (Wb k) (ngptStream eps epsB factor step (fun l => ngptMlp ka kb (Wa l) (Wb l)) y0 k))))
        * nrm (fun i => ngptStream eps epsB factor step (fun l => ngptMlp ka kb (Wa l) (Wb l)) x0 j i
          - ngptStream eps epsB factor step (fun l => ngptMlp ka kb (Wa l) (Wb l)) y0 j i) :=
  ngpt_transport_local (F := fun l => ngptMlp ka kb (Wa l) (Wb l)) (K := fun l => aB l * aA l) heps heps' hepsB hA
    hL hd0 hd hx0 hy0 he (fun l hl => mul_nonneg (haB l hl) (haA l hl))
    (fun l hl => ngptMlp_lip (haA l hl) (haB l hl) (hWa l hl) (hWb l hl)) j m' hjm hmL

/-! ### Witness: a ReLU MLP branch at the executed ε = ε_B = 1e-12 -/

/-- The rotation (x₀, x₁) ↦ (−x₁, x₀). -/
def rot (x : Fin 2 → ℝ) : Fin 2 → ℝ := ![-x 1, x 0]

lemma nrm_rot_sub (x y : Fin 2 → ℝ) : nrm (fun i => rot x i - rot y i) = nrm (fun i => x i - y i) := by
  simp only [nrm, Stab.ms, rot, Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one]
  ring_nf

lemma ms_rot (x : Fin 2 → ℝ) : Stab.ms (rot x) = Stab.ms x := by
  simp only [Stab.ms, rot, Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one]
  ring_nf

/-- ReLU MLP weights (hidden width 4) computing the rotation: W_a = [R; −R], W_b = [I, −I]. -/
def rotWa : Fin 4 → Fin 2 → ℝ := ![![0, -1], ![1, 0], ![0, 1], ![-1, 0]]

def rotWb : Fin 2 → Fin 4 → ℝ := ![![1, 0, -1, 0], ![0, 1, 0, -1]]

lemma ngptMlp_rot (x : Fin 2 → ℝ) : ngptMlp 1 1 rotWa rotWb x = rot x := by
  have h : ∀ t : ℝ, max t 0 - max (-t) 0 = t := fun t => by
    rcases le_total t 0 with h | h
    · rw [max_eq_right h, max_eq_left (neg_nonneg.2 h)]
      ring
    · rw [max_eq_left h, max_eq_right (neg_nonpos.2 h)]
      ring
  funext i
  fin_cases i <;>
    simp [ngptMlp, rot, rotWa, rotWb, linear_apply, Fin.sum_univ_four, Fin.sum_univ_two] <;>
    linarith [h (x 0), h (x 1), h (-x 0), h (-x 1), neg_neg (x 0), neg_neg (x 1)]

/-- **Witness**: n = 2, the executed ε = ε_B = 1e-12 (global floor 1/√ε_B = 10^6), the executed ReLU MLP branch
    computing a rotation, steps A/L = 1/(32L): for every depth L and sphere starts, two streams' distance grows from
    any block j to any block m by at most e^{9/8} (the local Λ_l ≤ 3); informative (below the diameter 2) for the
    sphere pair (1, 1), (31/25, 17/25). -/
theorem ngpt_transport_local_witness (L : ℕ) :
    ngptMlp 1 1 rotWa rotWb ![1, 1] ≠ 0 ∧ 1 / Real.sqrt 1e-12 = 10 ^ 6 ∧
    (∀ x0 y0 : Fin 2 → ℝ, Stab.ms x0 = 1 → Stab.ms y0 = 1 → ∀ j m, j ≤ m → m ≤ L →
      nrm (fun i => ngptStream 1e-12 1e-12 1 (fun _ _ => 1 / 32 / L) (fun _ => ngptMlp 1 1 rotWa rotWb) x0 m i
          - ngptStream 1e-12 1e-12 1 (fun _ _ => 1 / 32 / L) (fun _ => ngptMlp 1 1 rotWa rotWb) y0 m i)
        ≤ Real.exp (9 / 8)
          * nrm (fun i => ngptStream 1e-12 1e-12 1 (fun _ _ => 1 / 32 / L) (fun _ => ngptMlp 1 1 rotWa rotWb) x0 j i
            - ngptStream 1e-12 1e-12 1 (fun _ _ => 1 / 32 / L) (fun _ => ngptMlp 1 1 rotWa rotWb) y0 j i)) ∧
    Stab.ms (![1, 1] : Fin 2 → ℝ) = 1 ∧ Stab.ms (![31 / 25, 17 / 25] : Fin 2 → ℝ) = 1 ∧
    0 < nrm (fun i => (![1, 1] : Fin 2 → ℝ) i - ![31 / 25, 17 / 25] i) ∧
    Real.exp (9 / 8) * nrm (fun i => (![1, 1] : Fin 2 → ℝ) i - ![31 / 25, 17 / 25] i) < 2 := by
  have hpair : nrm (fun i => (![1, 1] : Fin 2 → ℝ) i - ![31 / 25, 17 / 25] i) = Real.sqrt (2 / 25) := by
    simp only [nrm, Stab.ms, Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one]
    norm_num
  have hsq : Real.sqrt (2 / 25) < 3 / 10 := by
    rw [Real.sqrt_lt' (by norm_num)]
    norm_num
  have he1 : Real.exp (9 / 16) ≤ 1 / (1 - 9 / 16) := Real.exp_bound_div_one_sub_of_interval (by norm_num) (by norm_num)
  have he2 : Real.exp (9 / 8) ≤ 256 / 49 := by
    rw [show (9 / 8 : ℝ) = 9 / 16 + 9 / 16 by norm_num, Real.exp_add]
    nlinarith [Real.exp_pos (9 / 16)]
  refine ⟨fun h => by simpa [ngptMlp_rot, rot] using congrFun h 0, ?_, fun x0 y0 hx hy j m hjm hmL => ?_,
    by simp only [Stab.ms, Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one]; norm_num,
    by simp only [Stab.ms, Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one]; norm_num,
    by rw [hpair]; positivity, by rw [hpair]; nlinarith [Real.sqrt_nonneg (2 / 25), Real.exp_pos (9 / 8)]⟩
  · rw [show (1e-12 : ℝ) = (1 / 10 ^ 6) ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
    norm_num
  rcases Nat.eq_zero_or_pos L with rfl | hL
  · obtain rfl : m = 0 := by omega
    obtain rfl : j = 0 := by omega
    exact le_mul_of_one_le_left (nrm_nonneg _) (Real.one_le_exp (by norm_num))
  have hL1 : (1 : ℝ) ≤ L := by exact_mod_cast hL
  have hLp : (0 : ℝ) < L := by linarith
  obtain ⟨ha, ha', haL⟩ := step_scale (A := 1 / 32) (L := L) (by norm_num) (by linarith)
  have hs : ∀ w : Fin 2 → ℝ, Stab.ms w = 1 → SInv 1e-12 0 w := fun w hw => ⟨hw.le, by rw [hw]; norm_num⟩
  have hI := stream_inv (F := fun _ => ngptMlp 1 1 rotWa rotWb) (step := fun _ _ => 1 / 32 / L) (factor := 1)
    (epsB := 1e-12) (L := L) (by norm_num) (by norm_num) (by norm_num) ha ha' le_rfl (by linarith) (hs x0 hx)
    (fun l _ i => by simp only [one_mul]; exact le_of_eq (abs_of_nonneg (by positivity)))
  have hΛ : ∀ k ∈ Ico j m, 17 + 1 * branchLam 1e-12
      (ngptMlp 1 1 rotWa rotWb (ngptStream 1e-12 1e-12 1 (fun _ _ => 1 / 32 / L) (fun _ => ngptMlp 1 1 rotWa rotWb) x0 k))
      (ngptMlp 1 1 rotWa rotWb (ngptStream 1e-12 1e-12 1 (fun _ _ => 1 / 32 / L) (fun _ => ngptMlp 1 1 rotWa rotWb) y0 k)) ≤ 20 := fun k hk => by
    have hkL : k ≤ L := by simp only [mem_Ico] at hk; omega
    have hms := (hI k hkL).2
    rw [← ms_rot, ← ngptMlp_rot] at hms
    generalize ngptMlp 1 1 rotWa rotWb (ngptStream 1e-12 1e-12 1 (fun _ _ => 1 / 32 / L) (fun _ => ngptMlp 1 1 rotWa rotWb) x0 k) = u at hms ⊢
    generalize ngptMlp 1 1 rotWa rotWb (ngptStream 1e-12 1e-12 1 (fun _ _ => 1 / 32 / L) (fun _ => ngptMlp 1 1 rotWa rotWb) y0 k) = v
    have hr : 2 / 3 ≤ Real.sqrt (Stab.ms u + 1e-12) := by
      calc (2 / 3 : ℝ) = Real.sqrt ((2 / 3) ^ 2) := (Real.sqrt_sq (by norm_num)).symm
        _ ≤ _ := Real.sqrt_le_sqrt (by linarith)
    have h3 : 2 / Real.sqrt (Stab.ms u + 1e-12) ≤ 3 := by
      rw [div_le_iff₀ (by linarith)]
      linarith
    linarith [branchLam_le (by norm_num : (0 : ℝ) < 1e-12) u v]
  have h := ngpt_transport_local (F := fun _ => ngptMlp 1 1 rotWa rotWb) (K := fun _ => 1) (A := 1 / 32) (d0 := 0)
    (step := fun _ _ => 1 / 32 / L) (factor := 1) (eps := 1e-12) (epsB := 1e-12) (by norm_num) (by norm_num)
    (by norm_num) (by norm_num) (by linarith) le_rfl (by linarith) (hs x0 hx) (hs y0 hy)
    (fun l _ i => by simp only [one_mul]; exact le_of_eq (abs_of_nonneg (by positivity))) (fun _ _ => zero_le_one)
    (fun _ _ x y => by simp only [ngptMlp_rot, nrm_rot_sub, one_mul, le_refl]) j m hjm hmL
  refine h.trans (mul_le_mul_of_nonneg_right (Real.exp_le_exp.2 ?_) (nrm_nonneg _))
  have hsum := sum_le_sum hΛ
  rw [sum_const, Nat.card_Ico, nsmul_eq_mul, Nat.cast_sub hjm] at hsum
  have hmj : (m : ℝ) - j ≤ L := by
    have : (m : ℝ) ≤ L := by exact_mod_cast hmL
    have : (0 : ℝ) ≤ j := by positivity
    linarith
  have hsum' := mul_le_mul_of_nonneg_left hsum ha
  nlinarith

end TensorEngine.NormStreamJoint
