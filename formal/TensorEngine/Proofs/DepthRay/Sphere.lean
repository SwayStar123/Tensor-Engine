/- Normalised-stream transport (the engine's nGPT interpretation) at α = 1 (task 45, S4a), on the executed op
   `Ops.normResidual` (= `torch_ops.normalized_residual`) with the branch normalised by `rmsnorm`, as in
   `prenorm_mlp_stack(stream="normalized")`: x_{l+1} = normResidual ε factor step_l x_l (rmsnorm ε_B (F_l x_l)).

   Engine rows verified (α = 1): step init L^-1 and step lr L^-1 (|factor·step| ≤ A/L, moving by ≤ λS/L), block
   matrices moving by O(λ) per unit (trained branch K-Lipschitz, moving by ≤ λΔ on the unit ball, `Hist`). Result:
   the trained final stream is within λ·2(2S + AΔ/β)·exp(4d0 + (18 + 2K/β)A) of the init one in RMS (width- and
   depth-independent), and each block's own update moves its output by ≤ λ·2(2S + AΔ/β)/L (`ngpt_transport`).

   Mechanism: with ε ≤ 1/4 every stream state keeps ms ≤ 1 and ms + ε ≥ 1 − D_l, D_l = d0 2^-l + 4A/L
   (`stream_inv`: the renormalisation restores what a step removes), so every pre-normalisation mix has
   ms + ε ≥ 1 − O(1/L) (`mix_q`) and the renormalisation is (1 + O(1/L))-Lipschitz there (`nrm_renorm_sub`);
   with branch RMS ≥ β (BF) each block is (1 + O(1/L))-Lipschitz (`block_lip`) with own change O(λ/L)
   (`block_own`), and Gronwall gives e^C. The stated
   "pre-normalisation RMS ≥ 1/2" is not enough (it allows Lipschitz constant 2 per block); the 1 − O(1/L) bound is
   derived, not assumed. (BF) is used only at the realised states (no interpolations).

   (BF) along training reduces to the init branches at the init states for λ ≤ λ0 (`ngpt_transport_init_bf`, a
   bootstrap: the trained branches keep RMS ≥ β through the transport bound itself); it holds outright for branches
   bounded below, e.g. orthogonal linear blocks moved by less than 1 in operator norm (`ngpt_transport_expanding`).
   `ngpt_mlp_transport` instantiates the executed ReLU MLP branch W_b relu(W_a x) with operator-norm envelopes. For a
   Gaussian init the block-l weights are independent of x_l, so its (BF0) is a per-block lower tail of a fresh
   Gaussian chi-square (union over L): stated, not proved here. -/
import TensorEngine.Ops.Elementwise
import TensorEngine.Proofs.DepthRay.OpBounds
import TensorEngine.Proofs.TrainedStack.MlpSub

open Finset

noncomputable section

namespace TensorEngine.DepthRay

open TensorEngine.Programs
open TensorEngine.Programs.ResNet (nrm nrm_nonneg nrm_sq nrm_add_le nrm_le_mul nrm_sub_le ms_nonneg')
open Ops

variable {n : ℕ}

/-! ### RMS normalisation -/

lemma ms_rmsnorm {eps : ℝ} (heps : 0 ≤ eps) (x : Fin n → ℝ) :
    Stab.ms (rmsnorm eps x) = Stab.ms x / (Stab.ms x + eps) := by
  have hq : 0 ≤ Stab.ms x + eps := add_nonneg (ms_nonneg' x) heps
  have e : meanSquare n x = Stab.ms x := meanSquare_eq n x
  unfold Stab.ms at *
  simp only [rmsnorm_apply, e, div_pow, Real.sq_sqrt hq]
  rw [← Finset.sum_div, div_div, div_div, mul_comm]

lemma nrm_le_of_ms_le {n' : ℕ} {v : Fin n → ℝ} {w : Fin n' → ℝ} {c : ℝ} (hc : 0 ≤ c)
    (h : Stab.ms v ≤ c ^ 2 * Stab.ms w) :
    nrm v ≤ c * nrm w := by
  unfold nrm
  rw [← Real.sqrt_sq hc, ← Real.sqrt_mul (sq_nonneg c)]
  exact Real.sqrt_le_sqrt h

/-- On {ms + ε ≥ q} RMSNorm scales ms by at most 1/q: ms(N x − N y) ≤ ms(x − y)/q (sharp `ms_rmsnorm_lip`). -/
lemma ms_rmsnorm_sub_le {eps q : ℝ} (heps : 0 ≤ eps) (hq : 0 < q) (x y : Fin n → ℝ)
    (hx : q ≤ Stab.ms x + eps) (hy : q ≤ Stab.ms y + eps) :
    Stab.ms (fun i => rmsnorm eps x i - rmsnorm eps y i) ≤ Stab.ms (fun i => x i - y i) / q := by
  set mx := Stab.ms x
  set my := Stab.ms y
  set mxy := (∑ i, x i * y i) / n
  have hmx : 0 ≤ mx := ms_nonneg' x
  have hmy : 0 ≤ my := ms_nonneg' y
  set u := 1 / Real.sqrt (mx + eps)
  set w := 1 / Real.sqrt (my + eps)
  have hpx : 0 < mx + eps := by linarith
  have hpy : 0 < my + eps := by linarith
  have hu : 0 < u := one_div_pos.2 (Real.sqrt_pos.2 hpx)
  have hw : 0 < w := one_div_pos.2 (Real.sqrt_pos.2 hpy)
  have e1 : u ^ 2 * (mx + eps) = 1 := by
    simp only [u, div_pow, one_pow, Real.sq_sqrt hpx.le]
    exact one_div_mul_cancel hpx.ne'
  have e2 : w ^ 2 * (my + eps) = 1 := by
    simp only [w, div_pow, one_pow, Real.sq_sqrt hpy.le]
    exact one_div_mul_cancel hpy.ne'
  have hmeq : meanSquare n x = mx := meanSquare_eq n x
  have hmeq' : meanSquare n y = my := meanSquare_eq n y
  have hlhs : Stab.ms (fun i => rmsnorm eps x i - rmsnorm eps y i) = mx * u ^ 2 - 2 * mxy * (u * w) + my * w ^ 2 := by
    have e : (fun i => rmsnorm eps x i - rmsnorm eps y i) = fun i => x i * u - y i * w := by
      funext i
      simp only [rmsnorm_apply, hmeq, hmeq', u, w]
      ring
    rw [e]
    simp only [mx, my, mxy, Stab.ms]
    have : ∑ i, (x i * u - y i * w) ^ 2
        = u ^ 2 * ∑ i, x i ^ 2 - 2 * (u * w) * ∑ i, x i * y i + w ^ 2 * ∑ i, y i ^ 2 := by
      simp only [Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl fun i _ => by ring
    rw [this]
    ring
  have hrhs : Stab.ms (fun i => x i - y i) = mx - 2 * mxy + my := by
    simp only [mx, my, mxy, Stab.ms]
    have : ∑ i, (x i - y i) ^ 2 = ∑ i, x i ^ 2 - 2 * ∑ i, x i * y i + ∑ i, y i ^ 2 := by
      simp only [Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl fun i _ => by ring
    rw [this]
    ring
  -- u w (mx u² + my w² − (mx + my) u w) = −(u − w)² (1 + ε u w)
  have key : mx * u ^ 2 + my * w ^ 2 ≤ (mx + my) * (u * w) := by
    have hid : (u * w) * ((mx + my) * (u * w) - mx * u ^ 2 - my * w ^ 2) = (u - w) ^ 2 * (1 + eps * u * w) := by
      linear_combination (w ^ 2 - u * w) * e1 + (u ^ 2 - u * w) * e2
    have h0 : (u * w) * 0 ≤ (u * w) * ((mx + my) * (u * w) - mx * u ^ 2 - my * w ^ 2) := by
      rw [hid, mul_zero]
      exact mul_nonneg (sq_nonneg _) (by have := mul_nonneg (mul_nonneg heps hu.le) hw.le; linarith)
    have := le_of_mul_le_mul_left h0 (mul_pos hu hw)
    linarith
  have huw : u * w ≤ 1 / q := by
    have h1 : u ^ 2 ≤ 1 / q := by
      rw [le_div_iff₀ hq]
      nlinarith [sq_nonneg u]
    have h2 : w ^ 2 ≤ 1 / q := by
      rw [le_div_iff₀ hq]
      nlinarith [sq_nonneg w]
    nlinarith [sq_nonneg (u - w)]
  have hd : 0 ≤ mx - 2 * mxy + my := hrhs ▸ ms_nonneg' _
  rw [hlhs, hrhs, div_eq_mul_one_div]
  nlinarith [mul_le_mul_of_nonneg_left huw hd]

/-- RMS form: N is c-Lipschitz on {ms + ε ≥ q} whenever c² q ≥ 1. -/
lemma nrm_rmsnorm_sub_le {eps q c : ℝ} (heps : 0 ≤ eps) (hq : 0 < q) (hc : 0 ≤ c) (hcq : 1 ≤ c ^ 2 * q)
    (x y : Fin n → ℝ) (hx : q ≤ Stab.ms x + eps) (hy : q ≤ Stab.ms y + eps) :
    nrm (fun i => rmsnorm eps x i - rmsnorm eps y i) ≤ c * nrm (fun i => x i - y i) := by
  refine nrm_le_of_ms_le hc ((ms_rmsnorm_sub_le heps hq x y hx hy).trans ?_)
  rw [div_le_iff₀ hq]
  nlinarith [ms_nonneg' (fun i => x i - y i)]

lemma nrm_le_one {x : Fin n → ℝ} (h : Stab.ms x ≤ 1) : nrm x ≤ 1 := Real.sqrt_le_one.mpr h

lemma nrm_emul_le {a : ℝ} (ha : 0 ≤ a) {e v : Fin n → ℝ} (he : ∀ i, |e i| ≤ a) :
    nrm (fun i => e i * v i) ≤ a * nrm v :=
  nrm_le_mul ha _ _ fun i => by rw [abs_mul]; exact mul_le_mul_of_nonneg_right (he i) (abs_nonneg _)

/-! ### One nGPT block -/

/-- One block as executed (`prenorm_mlp_stack(stream="normalized")`): `normResidual` of the stream x with the
    RMS-normalised branch F x. -/
def ngptBlock (eps epsB factor : ℝ) (step : Fin n → ℝ) (F : (Fin n → ℝ) → Fin n → ℝ) (x : Fin n → ℝ) :
    Fin n → ℝ :=
  normResidual eps factor step x (rmsnorm epsB (F x))

/-- The stream after l blocks from x0. -/
def ngptStream (eps epsB factor : ℝ) (step : ℕ → Fin n → ℝ) (F : ℕ → (Fin n → ℝ) → Fin n → ℝ)
    (x0 : Fin n → ℝ) : ℕ → Fin n → ℝ
  | 0 => x0
  | l + 1 => ngptBlock eps epsB factor (step l) (F l) (ngptStream eps epsB factor step F x0 l)

/-- The stream invariant: ms ≤ 1 and ms + ε ≥ 1 − D. -/
def SInv (eps D : ℝ) (x : Fin n → ℝ) : Prop := Stab.ms x ≤ 1 ∧ 1 - D ≤ Stab.ms x + eps

variable {eps epsB factor a D : ℝ} {step : Fin n → ℝ} {x b : Fin n → ℝ}

lemma ms_rmsnorm_le_one (heps : 0 ≤ eps) (x : Fin n → ℝ) : Stab.ms (rmsnorm eps x) ≤ 1 := by
  rw [ms_rmsnorm heps]
  exact div_le_one_of_le₀ (by linarith) (add_nonneg (ms_nonneg' x) heps)

/-- The pre-normalisation mix keeps ms + ε ≥ 1 − (D + 4a) when every |factor·step| ≤ a. -/
lemma mix_q (ha : 0 ≤ a) (ha' : a ≤ 1 / 32) (hD : D + eps ≤ 1 / 2) (hx : SInv eps D x)
    (he : ∀ i, |factor * step i| ≤ a) (hb : Stab.ms b ≤ 1) :
    1 - (D + 4 * a) ≤ Stab.ms (normResidualMix factor step x b) + eps := by
  set M := normResidualMix factor step x b
  have ex : x = fun i => M i + (-(factor * step i)) * (b i - x i) := by
    funext i
    simp only [M, normResidualMix]
    ring
  have h1 : nrm x ≤ nrm M + a * (nrm b + nrm x) := by
    calc nrm x = nrm (fun i => M i + (-(factor * step i)) * (b i - x i)) := congrArg nrm ex
      _ ≤ nrm M + nrm (fun i => (-(factor * step i)) * (b i - x i)) := nrm_add_le _ _
      _ ≤ nrm M + a * nrm (fun i => b i - x i) := by
          gcongr
          exact nrm_emul_le ha fun i => by rw [abs_neg]; exact he i
      _ ≤ nrm M + a * (nrm b + nrm x) := by gcongr; exact nrm_sub_le _ _
  have hbx := nrm_le_one hb
  have hxx := nrm_le_one hx.1
  have hr2 : nrm x ^ 2 = Stab.ms x := nrm_sq x
  have hm2 : nrm M ^ 2 = Stab.ms M := nrm_sq M
  have hr0 := nrm_nonneg x
  have hm0 := nrm_nonneg M
  have hr : 1 / 2 ≤ nrm x ^ 2 := by linarith [hx.2]
  have hr' : 2 * a ≤ nrm x := by nlinarith
  have hm : nrm x - 2 * a ≤ nrm M := by nlinarith [nrm_nonneg b]
  nlinarith [hx.2, mul_le_mul hm hm (by linarith) hm0]

/-- After the renormalisation the invariant recovers to D/2 + 2a. -/
lemma sInv_normResidual (heps : 0 ≤ eps) (heps' : eps ≤ 1 / 4) (ha : 0 ≤ a) (ha' : a ≤ 1 / 32) (hD0 : 0 ≤ D)
    (hD : D ≤ 1 / 4) (hx : SInv eps D x) (he : ∀ i, |factor * step i| ≤ a) (hb : Stab.ms b ≤ 1) :
    SInv eps (D / 2 + 2 * a) (normResidual eps factor step x b) := by
  have hq := mix_q ha ha' (by linarith) hx he hb
  set m := Stab.ms (normResidualMix factor step x b)
  have hm := ms_nonneg' (normResidualMix factor step x b)
  have hqp : 0 < m + eps := by linarith
  refine ⟨ms_rmsnorm_le_one heps _, ?_⟩
  simp only [normResidual]
  rw [ms_rmsnorm heps, ← sub_nonneg]
  have e : m / (m + eps) + eps - (1 - (D / 2 + 2 * a))
      = (eps * (m + eps - 1) + (D / 2 + 2 * a) * (m + eps)) / (m + eps) := by
    field_simp
    ring
  rw [e]
  apply div_nonneg _ hqp.le
  nlinarith

/-- Both trajectories keep the invariant with D_l = d0 2^-l + 4a. -/
lemma stream_inv {L : ℕ} {d0 : ℝ} {step : ℕ → Fin n → ℝ} {F : ℕ → (Fin n → ℝ) → Fin n → ℝ}
    {x0 : Fin n → ℝ}
    (heps : 0 ≤ eps) (heps' : eps ≤ 1 / 4) (hepsB : 0 ≤ epsB) (ha : 0 ≤ a) (ha' : a ≤ 1 / 32) (hd0 : 0 ≤ d0)
    (hd0' : d0 ≤ 1 / 8) (hx0 : SInv eps d0 x0) (he : ∀ l < L, ∀ i, |factor * step l i| ≤ a) :
    ∀ l ≤ L, SInv eps (d0 * (1 / 2) ^ l + 4 * a) (ngptStream eps epsB factor step F x0 l) := by
  intro l hl
  induction l with
  | zero =>
      show SInv eps _ x0
      rw [pow_zero, mul_one]
      exact ⟨hx0.1, by linarith [hx0.2]⟩
  | succ l ih =>
      have hp : d0 * (1 / 2) ^ l ≤ d0 := mul_le_of_le_one_right hd0 (pow_le_one₀ (by norm_num) (by norm_num))
      have hp0 : 0 ≤ d0 * (1 / 2) ^ l := by positivity
      have h := sInv_normResidual heps heps' ha ha' (by linarith) (by linarith) (ih (by omega)) (he l (by omega))
        (ms_rmsnorm_le_one hepsB (F l (ngptStream eps epsB factor step F x0 l)))
      have e : (d0 * (1 / 2) ^ l + 4 * a) / 2 + 2 * a = d0 * (1 / 2) ^ (l + 1) + 4 * a := by ring
      rw [e] at h
      exact h

/-- The branch normalisation on {RMS ≥ β} (BF) is 1/β-Lipschitz. -/
lemma nrm_branch_sub (hepsB : 0 ≤ epsB) {β : ℝ} (hβ : 0 < β) {u v : Fin n → ℝ} (hu : β ≤ nrm u)
    (hv : β ≤ nrm v) :
    nrm (fun i => rmsnorm epsB u i - rmsnorm epsB v i) ≤ 1 / β * nrm (fun i => u i - v i) := by
  have hq : ∀ w : Fin n → ℝ, β ≤ nrm w → β ^ 2 ≤ Stab.ms w + epsB := fun w hw => by
    rw [← nrm_sq]
    nlinarith
  refine nrm_rmsnorm_sub_le hepsB (by positivity) (by positivity) (le_of_eq ?_) u v (hq u hu) (hq v hv)
  field_simp

/-- The stream renormalisation of two mixes with ms + ε ≥ 1 − t is (1 + 2t)-Lipschitz. -/
lemma nrm_renorm_sub (heps : 0 ≤ eps) {t : ℝ} (ht0 : 0 ≤ t) (ht : t ≤ 1 / 2) {M M' : Fin n → ℝ}
    (hM : 1 - t ≤ Stab.ms M + eps) (hM' : 1 - t ≤ Stab.ms M' + eps) :
    nrm (fun i => rmsnorm eps M i - rmsnorm eps M' i) ≤ (1 + 2 * t) * nrm (fun i => M i - M' i) :=
  nrm_rmsnorm_sub_le heps (by linarith) (by linarith) (by nlinarith [mul_nonneg ht0 ht0]) M M' hM hM'

/-- **Block Lipschitz bound**: between two states with the invariant, with the branch K-Lipschitz and of RMS ≥ β at
    both (BF), the block is (1 + 2(D + 4a))(1 + a(1 + K/β))-Lipschitz. -/
lemma block_lip {F : (Fin n → ℝ) → Fin n → ℝ} {K β : ℝ} {y : Fin n → ℝ} (heps : 0 ≤ eps)
    (heps' : eps ≤ 1 / 4) (hepsB : 0 ≤ epsB) (ha : 0 ≤ a) (ha' : a ≤ 1 / 32) (hD0 : 0 ≤ D) (hD : D ≤ 1 / 4)
    (hβ : 0 < β)
    (hx : SInv eps D x) (hy : SInv eps D y) (he : ∀ i, |factor * step i| ≤ a) (hFx : β ≤ nrm (F x))
    (hFy : β ≤ nrm (F y)) (hF : nrm (fun i => F x i - F y i) ≤ K * nrm (fun i => x i - y i)) :
    nrm (fun i => ngptBlock eps epsB factor step F x i - ngptBlock eps epsB factor step F y i)
      ≤ (1 + 2 * (D + 4 * a)) * (1 + a * (1 + K / β)) * nrm (fun i => x i - y i) := by
  set bx := rmsnorm epsB (F x)
  set bY := rmsnorm epsB (F y)
  set d := nrm (fun i => x i - y i)
  have hd := nrm_nonneg (fun i => x i - y i)
  have hb : nrm (fun i => bx i - bY i) ≤ K / β * d := by
    refine (nrm_branch_sub hepsB hβ hFx hFy).trans ?_
    rw [div_eq_mul_one_div K, mul_comm K, mul_assoc]
    exact mul_le_mul_of_nonneg_left hF (one_div_nonneg.2 hβ.le)
  have hmix : nrm (fun i => normResidualMix factor step x bx i - normResidualMix factor step y bY i)
      ≤ (1 + a * (1 + K / β)) * d := by
    have e : (fun i => normResidualMix factor step x bx i - normResidualMix factor step y bY i)
        = fun i => (x i - y i) + factor * step i * ((bx i - bY i) - (x i - y i)) := by
      funext i
      simp only [normResidualMix]
      ring
    rw [e]
    calc _ ≤ d + nrm (fun i => factor * step i * ((bx i - bY i) - (x i - y i))) := nrm_add_le _ _
      _ ≤ d + a * (nrm (fun i => bx i - bY i) + d) := by
          gcongr
          exact (nrm_emul_le ha he).trans (mul_le_mul_of_nonneg_left (nrm_sub_le _ _) ha)
      _ ≤ d + a * (K / β * d + d) := by gcongr
      _ = (1 + a * (1 + K / β)) * d := by ring
  have hbx := ms_rmsnorm_le_one hepsB (F x)
  have hby := ms_rmsnorm_le_one hepsB (F y)
  have h := nrm_renorm_sub heps (by positivity) (by linarith) (mix_q ha ha' (by linarith) hx he hbx)
    (mix_q ha ha' (by linarith) hy he hby)
  calc _ ≤ _ := h
    _ ≤ (1 + 2 * (D + 4 * a)) * ((1 + a * (1 + K / β)) * d) := by gcongr
    _ = _ := by ring

/-- **Block own change**: at a state with the invariant, moving the step by s and the branch by δ (with RMS ≥ β before
    and after, BF) moves the block output by (1 + 2(D + 4a))(2s + aδ/β). -/
lemma block_own {F F' : (Fin n → ℝ) → Fin n → ℝ} {step' : Fin n → ℝ} {s δ β : ℝ} (heps : 0 ≤ eps)
    (heps' : eps ≤ 1 / 4) (hepsB : 0 ≤ epsB) (ha : 0 ≤ a) (ha' : a ≤ 1 / 32) (hD0 : 0 ≤ D) (hD : D ≤ 1 / 4)
    (hs : 0 ≤ s) (hβ : 0 < β) (hx : SInv eps D x) (he : ∀ i, |factor * step i| ≤ a)
    (he' : ∀ i, |factor * step' i| ≤ a) (hds : ∀ i, |factor * step' i - factor * step i| ≤ s)
    (hFx : β ≤ nrm (F x)) (hF'x : β ≤ nrm (F' x)) (hδ : nrm (fun i => F' x i - F x i) ≤ δ) :
    nrm (fun i => ngptBlock eps epsB factor step' F' x i - ngptBlock eps epsB factor step F x i)
      ≤ (1 + 2 * (D + 4 * a)) * (2 * s + a * (δ / β)) := by
  set b := rmsnorm epsB (F x)
  set b' := rmsnorm epsB (F' x)
  have hbb := ms_rmsnorm_le_one hepsB (F x)
  have hbb' := ms_rmsnorm_le_one hepsB (F' x)
  have hb : nrm (fun i => b' i - b i) ≤ δ / β := by
    refine (nrm_branch_sub hepsB hβ hF'x hFx).trans ?_
    rw [div_eq_mul_one_div δ, mul_comm δ]
    exact mul_le_mul_of_nonneg_left hδ (one_div_nonneg.2 hβ.le)
  have hmix : nrm (fun i => normResidualMix factor step' x b' i - normResidualMix factor step x b i)
      ≤ 2 * s + a * (δ / β) := by
    have e : (fun i => normResidualMix factor step' x b' i - normResidualMix factor step x b i)
        = fun i => (factor * step' i - factor * step i) * (b' i - x i) + factor * step i * (b' i - b i) := by
      funext i
      simp only [normResidualMix]
      ring
    rw [e]
    have h2 : nrm (fun i => b' i - x i) ≤ 2 := by
      linarith [nrm_sub_le b' x, nrm_le_one hbb', nrm_le_one hx.1]
    calc _ ≤ _ := nrm_add_le _ _
      _ ≤ s * nrm (fun i => b' i - x i) + a * nrm (fun i => b' i - b i) :=
          add_le_add (nrm_emul_le hs hds) (nrm_emul_le ha he)
      _ ≤ s * 2 + a * (δ / β) := by gcongr
      _ = 2 * s + a * (δ / β) := by ring
  have h := nrm_renorm_sub heps (by positivity) (by linarith) (mix_q ha ha' (by linarith) hx he' hbb')
    (mix_q ha ha' (by linarith) hx he hbb)
  exact h.trans (by gcongr)

lemma nrm_le_add_sub (u v : Fin n → ℝ) : nrm u ≤ nrm v + nrm (fun i => v i - u i) := by
  have e : u = fun i => v i - (v i - u i) := funext fun i => by ring
  calc nrm u = nrm (fun i => v i - (v i - u i)) := congrArg nrm e
    _ ≤ _ := nrm_sub_le _ _

/-! ### The stack -/

/-- An α = 1 trained history of L blocks: init and trained steps with |factor·step| ≤ A/L (the step's init L^-1)
    moving by at most λS/L (its lr L^-1), trained branches K-Lipschitz and moving by at most λΔ on the unit ball (the
    block matrices' O(λ) per-unit movement). -/
structure Hist (L : ℕ) (factor A S Δ K lam : ℝ) (step step' : ℕ → Fin n → ℝ)
    (F F' : ℕ → (Fin n → ℝ) → Fin n → ℝ) : Prop where
  step_le : ∀ l < L, ∀ i, |factor * step l i| ≤ A / L
  step_le' : ∀ l < L, ∀ i, |factor * step' l i| ≤ A / L
  dstep : ∀ l < L, ∀ i, |factor * step' l i - factor * step l i| ≤ lam * S / L
  lip : ∀ l < L, ∀ x y, nrm (fun i => F' l x i - F' l y i) ≤ K * nrm (fun i => x i - y i)
  own : ∀ l < L, ∀ x, nrm x ≤ 1 → nrm (fun i => F' l x i - F l x i) ≤ lam * Δ

/-- (BF) at one block: branch RMS ≥ β at the init state x (init and trained map) and at the trained state x'. -/
def BF (β : ℝ) (F F' : (Fin n → ℝ) → Fin n → ℝ) (x x' : Fin n → ℝ) : Prop :=
  β ≤ nrm (F x) ∧ β ≤ nrm (F' x) ∧ β ≤ nrm (F' x')

variable {L : ℕ} {A S Δ K β lam d0 : ℝ} {step step' : ℕ → Fin n → ℝ}
  {F F' : ℕ → (Fin n → ℝ) → Fin n → ℝ} {x0 : Fin n → ℝ}

lemma step_scale (hA : 0 ≤ A) (hL : 32 * A ≤ L) : 0 ≤ A / L ∧ A / L ≤ 1 / 32 ∧ A / L * L ≤ A := by
  rcases Nat.eq_zero_or_pos L with h0 | hpos
  · subst h0
    simp [hA]
  have hLr : (0 : ℝ) < L := by exact_mod_cast hpos
  refine ⟨by positivity, by rw [div_le_iff₀ hLr]; linarith, by rw [div_mul_cancel₀ A hLr.ne']⟩

/-- **Transport on a prefix**: if (BF) holds at the first l blocks, the trained stream after l blocks is within
    λ·2(2S + AΔ/β)·exp(4d0 + (18 + 2K/β)A) of the init stream. -/
theorem transport_prefix (h : Hist L factor A S Δ K lam step step' F F') (heps : 0 ≤ eps) (heps' : eps ≤ 1 / 4)
    (hepsB : 0 ≤ epsB) (hA : 0 ≤ A) (hL : 32 * A ≤ L) (hd0 : 0 ≤ d0) (hd0' : d0 ≤ 1 / 8) (hx0 : SInv eps d0 x0)
    (hS : 0 ≤ S) (hΔ : 0 ≤ Δ) (hK : 0 ≤ K) (hβ : 0 < β) (hlam : 0 ≤ lam) :
    ∀ l ≤ L, (∀ j < l, BF β (F j) (F' j) (ngptStream eps epsB factor step F x0 j)
        (ngptStream eps epsB factor step' F' x0 j)) →
      nrm (fun i => ngptStream eps epsB factor step' F' x0 l i - ngptStream eps epsB factor step F x0 l i)
        ≤ lam * (2 * (2 * S + A * Δ / β)) * Real.exp (4 * d0 + (18 + 2 * K / β) * A) := by
  intro l hl hbf
  set X := ngptStream eps epsB factor step F x0
  set X' := ngptStream eps epsB factor step' F' x0
  obtain ⟨ha, ha', haL⟩ := step_scale hA hL
  set a := A / L
  have hI := stream_inv (F := F) heps heps' hepsB ha ha' hd0 hd0' hx0 h.step_le
  have hI' := stream_inv (F := F') heps heps' hepsB ha ha' hd0 hd0' hx0 h.step_le'
  set c1 := 1 + K / β
  have hc1 : 0 ≤ c1 := by positivity
  set D : ℕ → ℝ := fun k => d0 * (1 / 2) ^ k + 4 * a
  have hD0 : ∀ k, 0 ≤ D k := fun k => by positivity
  have hD : ∀ k, D k ≤ 1 / 4 := fun k => by
    have : d0 * (1 / 2) ^ k ≤ d0 := mul_le_of_le_one_right hd0 (pow_le_one₀ (by norm_num) (by norm_num))
    simp only [D]
    linarith
  set κ := 2 * (2 * (lam * S / L) + a * (lam * Δ / β))
  have hκ : 0 ≤ κ := by positivity
  have hrec : ∀ k < l, nrm (fun i => X' (k + 1) i - X (k + 1) i)
      ≤ (1 + (2 * (D k + 4 * a) + 2 * a * c1)) * nrm (fun i => X' k i - X k i) + κ := by
    intro k hk
    have hkL : k < L := by omega
    obtain ⟨b1, b2, b3⟩ := hbf k hk
    have hx := hI k hkL.le
    have hx' := hI' k hkL.le
    have hlip := block_lip heps heps' hepsB ha ha' (hD0 k) (hD k) hβ hx' hx (h.step_le' k hkL) b3 b2
      (h.lip k hkL (X' k) (X k))
    have hown := block_own heps heps' hepsB ha ha' (hD0 k) (hD k) (by positivity) hβ hx (h.step_le k hkL)
      (h.step_le' k hkL) (h.dstep k hkL) b1 b2 (h.own k hkL (X k) (nrm_le_one hx.1))
    have e : (fun i => X' (k + 1) i - X (k + 1) i)
        = fun i => (ngptBlock eps epsB factor (step' k) (F' k) (X' k) i
            - ngptBlock eps epsB factor (step' k) (F' k) (X k) i)
          + (ngptBlock eps epsB factor (step' k) (F' k) (X k) i - ngptBlock eps epsB factor (step k) (F k) (X k) i) := by
      funext i
      simp only [X, X', ngptStream]
      ring
    have hdk := nrm_nonneg (fun i => X' k i - X k i)
    have ht : D k + 4 * a ≤ 3 / 8 := by linarith [hD k]
    have f1 : (1 + 2 * (D k + 4 * a)) * (1 + a * c1) ≤ 1 + (2 * (D k + 4 * a) + 2 * a * c1) := by
      nlinarith [mul_nonneg ha hc1, hD0 k]
    have f2 : (1 + 2 * (D k + 4 * a)) * (2 * (lam * S / L) + a * (lam * Δ / β)) ≤ κ := by
      have : 0 ≤ 2 * (lam * S / L) + a * (lam * Δ / β) := by positivity
      simp only [κ]
      nlinarith
    rw [e]
    calc _ ≤ _ := nrm_add_le _ _
      _ ≤ (1 + 2 * (D k + 4 * a)) * (1 + a * c1) * nrm (fun i => X' k i - X k i)
          + (1 + 2 * (D k + 4 * a)) * (2 * (lam * S / L) + a * (lam * Δ / β)) := add_le_add hlip hown
      _ ≤ _ := add_le_add (mul_le_mul_of_nonneg_right f1 hdk) f2
  have hg := gronwall_var (a := fun k => nrm (fun i => X' k i - X k i)) (fun k => nrm_nonneg _)
    (fun k => by positivity) (fun _ => hκ) l hrec
  have h0 : nrm (fun i => X' 0 i - X 0 i) = 0 := by
    simp [X, X', ngptStream, nrm, Stab.ms]
  rw [h0, zero_add, sum_const, card_range, nsmul_eq_mul] at hg
  have hlL : (l : ℝ) ≤ L := by exact_mod_cast hl
  have hsumr : ∑ k ∈ range l, (2 * (D k + 4 * a) + 2 * a * c1) ≤ 4 * d0 + (18 + 2 * K / β) * A := by
    have e : ∀ k, 2 * (D k + 4 * a) + 2 * a * c1 = 2 * d0 * (1 / 2) ^ k + (16 + 2 * c1) * a := fun k => by
      simp only [D]
      ring
    simp only [e, sum_add_distrib, ← mul_sum, sum_const, card_range, nsmul_eq_mul]
    have hgeo := sum_geometric_two_le l
    have hla : (l : ℝ) * ((16 + 2 * c1) * a) ≤ (16 + 2 * c1) * A := by
      calc (l : ℝ) * ((16 + 2 * c1) * a) = (16 + 2 * c1) * (a * l) := by ring
        _ ≤ (16 + 2 * c1) * (a * L) := by gcongr
        _ ≤ (16 + 2 * c1) * A := by gcongr
    have : 2 * c1 = 2 + 2 * K / β := by simp only [c1]; ring
    nlinarith
  have hsumκ : (l : ℝ) * κ ≤ lam * (2 * (2 * S + A * Δ / β)) := by
    rcases Nat.eq_zero_or_pos L with h0 | hpos
    · subst h0
      have : l = 0 := by omega
      subst this
      simp only [CharP.cast_eq_zero, zero_mul]
      positivity
    have hLr : (0 : ℝ) < L := by exact_mod_cast hpos
    calc (l : ℝ) * κ ≤ L * κ := by gcongr
      _ = lam * (2 * (2 * S + A * Δ / β)) := by
          simp only [κ, a]
          field_simp
  calc _ ≤ _ := hg
    _ ≤ Real.exp (4 * d0 + (18 + 2 * K / β) * A) * (lam * (2 * (2 * S + A * Δ / β))) := by
        gcongr
    _ = _ := by ring

/-- **nGPT transport at α = 1 (S4a)**: under (BF) along the realised states, the trained final stream is within
    λ·2(2S + AΔ/β)·exp(4d0 + (18 + 2K/β)A) of the init one in RMS (width- and depth-independent), and each block's own
    update moves its output by at most λ·2(2S + AΔ/β)/L. Verifies the engine's α = 1 normalised-stream rows (step init
    and lr L^-1, block matrices as the pre-norm table) as lr-linear transport. -/
theorem ngpt_transport (h : Hist L factor A S Δ K lam step step' F F') (heps : 0 ≤ eps) (heps' : eps ≤ 1 / 4)
    (hepsB : 0 ≤ epsB) (hA : 0 ≤ A) (hL : 32 * A ≤ L) (hd0 : 0 ≤ d0) (hd0' : d0 ≤ 1 / 8) (hx0 : SInv eps d0 x0)
    (hS : 0 ≤ S) (hΔ : 0 ≤ Δ) (hK : 0 ≤ K) (hβ : 0 < β) (hlam : 0 ≤ lam)
    (hbf : ∀ l < L, BF β (F l) (F' l) (ngptStream eps epsB factor step F x0 l)
      (ngptStream eps epsB factor step' F' x0 l)) :
    nrm (fun i => ngptStream eps epsB factor step' F' x0 L i - ngptStream eps epsB factor step F x0 L i)
        ≤ lam * (2 * (2 * S + A * Δ / β)) * Real.exp (4 * d0 + (18 + 2 * K / β) * A) ∧
      ∀ l < L, nrm (fun i => ngptBlock eps epsB factor (step' l) (F' l) (ngptStream eps epsB factor step F x0 l) i
          - ngptBlock eps epsB factor (step l) (F l) (ngptStream eps epsB factor step F x0 l) i)
        ≤ lam * (2 * (2 * S + A * Δ / β)) / L := by
  refine ⟨transport_prefix h heps heps' hepsB hA hL hd0 hd0' hx0 hS hΔ hK hβ hlam L le_rfl hbf, fun l hl => ?_⟩
  obtain ⟨ha, ha', -⟩ := step_scale hA hL
  have hx := stream_inv (F := F) heps heps' hepsB ha ha' hd0 hd0' hx0 h.step_le l hl.le
  have hp : d0 * (1 / 2) ^ l ≤ d0 := mul_le_of_le_one_right hd0 (pow_le_one₀ (by norm_num) (by norm_num))
  obtain ⟨b1, b2, -⟩ := hbf l hl
  have hown := block_own heps heps' hepsB ha ha' (by positivity) (by linarith) (by positivity) hβ hx
    (h.step_le l hl) (h.step_le' l hl) (h.dstep l hl) b1 b2 (h.own l hl _ (nrm_le_one hx.1))
  have hLr : (0 : ℝ) < L := by exact_mod_cast (show 0 < L by omega)
  refine hown.trans ?_
  have hm : 0 ≤ 2 * (lam * S / L) + A / L * (lam * Δ / β) := by positivity
  calc _ ≤ 2 * (2 * (lam * S / L) + A / L * (lam * Δ / β)) := by nlinarith
    _ = _ := by field_simp

/-- **(BF) from the init states (bootstrap)**: (BF) is needed only for the init branches at the init states, with
    margin 2β, when λ(Δ + K·2(2S + AΔ/β)e^C) ≤ β; the trained branches then keep RMS ≥ β by the transport bound
    itself. -/
theorem ngpt_transport_init_bf (h : Hist L factor A S Δ K lam step step' F F') (heps : 0 ≤ eps)
    (heps' : eps ≤ 1 / 4) (hepsB : 0 ≤ epsB) (hA : 0 ≤ A) (hL : 32 * A ≤ L) (hd0 : 0 ≤ d0) (hd0' : d0 ≤ 1 / 8)
    (hx0 : SInv eps d0 x0) (hS : 0 ≤ S) (hΔ : 0 ≤ Δ) (hK : 0 ≤ K) (hβ : 0 < β) (hlam : 0 ≤ lam)
    (hbf0 : ∀ l < L, 2 * β ≤ nrm (F l (ngptStream eps epsB factor step F x0 l)))
    (hsmall : lam * (Δ + K * ((2 * (2 * S + A * Δ / β)) * Real.exp (4 * d0 + (18 + 2 * K / β) * A))) ≤ β) :
    nrm (fun i => ngptStream eps epsB factor step' F' x0 L i - ngptStream eps epsB factor step F x0 L i)
        ≤ lam * (2 * (2 * S + A * Δ / β)) * Real.exp (4 * d0 + (18 + 2 * K / β) * A) ∧
      ∀ l < L, nrm (fun i => ngptBlock eps epsB factor (step' l) (F' l) (ngptStream eps epsB factor step F x0 l) i
          - ngptBlock eps epsB factor (step l) (F l) (ngptStream eps epsB factor step F x0 l) i)
        ≤ lam * (2 * (2 * S + A * Δ / β)) / L := by
  set X := ngptStream eps epsB factor step F x0
  set X' := ngptStream eps epsB factor step' F' x0
  set E := lam * (2 * (2 * S + A * Δ / β)) * Real.exp (4 * d0 + (18 + 2 * K / β) * A)
  obtain ⟨ha, ha', -⟩ := step_scale hA hL
  have hE : 0 ≤ lam * K * ((2 * (2 * S + A * Δ / β)) * Real.exp (4 * d0 + (18 + 2 * K / β) * A)) := by positivity
  have hlΔ : lam * Δ ≤ β := by nlinarith
  have hall : ∀ l ≤ L, ∀ j < l, BF β (F j) (F' j) (X j) (X' j) := by
    intro l
    induction l with
    | zero => intro _ j hj; omega
    | succ l ih =>
        intro hl j hj
        have ih' := ih (by omega)
        rcases Nat.lt_succ_iff_lt_or_eq.1 hj with hj | rfl
        · exact ih' j hj
        have hx := stream_inv (F := F) heps heps' hepsB ha ha' hd0 hd0' hx0 h.step_le j (by omega)
        have h0 := hbf0 j (by omega)
        have hown := h.own j (by omega) (X j) (nrm_le_one hx.1)
        have hb2 : 2 * β - lam * Δ ≤ nrm (F' j (X j)) := by linarith [nrm_le_add_sub (F j (X j)) (F' j (X j))]
        have hd := transport_prefix h heps heps' hepsB hA hL hd0 hd0' hx0 hS hΔ hK hβ hlam j (by omega) ih'
        have hlip := h.lip j (by omega) (X' j) (X j)
        have hKd : K * nrm (fun i => X' j i - X j i) ≤ lam * K * ((2 * (2 * S + A * Δ / β))
            * Real.exp (4 * d0 + (18 + 2 * K / β) * A)) := by
          calc _ ≤ K * E := mul_le_mul_of_nonneg_left hd hK
            _ = _ := by simp only [E]; ring
        exact ⟨by linarith, by linarith, by linarith [nrm_le_add_sub (F' j (X j)) (F' j (X' j))]⟩
  exact ngpt_transport h heps heps' hepsB hA hL hd0 hd0' hx0 hS hΔ hK hβ hlam (hall L le_rfl)

/-- **(BF) for branches bounded below**: if every init and trained branch has RMS ≥ γ·RMS(input) (e.g. orthogonal
    linear blocks moved by less than γ' < 1 in operator norm, γ = 1 − γ'), (BF) holds with β = γ/2 and the transport
    bound is unconditional. -/
theorem ngpt_transport_expanding (h : Hist L factor A S Δ K lam step step' F F') (heps : 0 ≤ eps)
    (heps' : eps ≤ 1 / 4) (hepsB : 0 ≤ epsB) (hA : 0 ≤ A) (hL : 32 * A ≤ L) (hd0 : 0 ≤ d0) (hd0' : d0 ≤ 1 / 8)
    (hx0 : SInv eps d0 x0) (hS : 0 ≤ S) (hΔ : 0 ≤ Δ) (hK : 0 ≤ K) (hlam : 0 ≤ lam) {γ : ℝ} (hγ : 0 < γ)
    (hF : ∀ l < L, ∀ x, γ * nrm x ≤ nrm (F l x)) (hF' : ∀ l < L, ∀ x, γ * nrm x ≤ nrm (F' l x)) :
    nrm (fun i => ngptStream eps epsB factor step' F' x0 L i - ngptStream eps epsB factor step F x0 L i)
        ≤ lam * (2 * (2 * S + A * Δ / (γ / 2))) * Real.exp (4 * d0 + (18 + 2 * K / (γ / 2)) * A) ∧
      ∀ l < L, nrm (fun i => ngptBlock eps epsB factor (step' l) (F' l) (ngptStream eps epsB factor step F x0 l) i
          - ngptBlock eps epsB factor (step l) (F l) (ngptStream eps epsB factor step F x0 l) i)
        ≤ lam * (2 * (2 * S + A * Δ / (γ / 2))) / L := by
  obtain ⟨ha, ha', -⟩ := step_scale hA hL
  have half : ∀ {st : ℕ → Fin n → ℝ} {G : ℕ → (Fin n → ℝ) → Fin n → ℝ},
      (∀ l < L, ∀ i, |factor * st l i| ≤ A / L) →
      ∀ l < L, 1 / 2 ≤ nrm (ngptStream eps epsB factor st G x0 l) := by
    intro st G hst l hl
    have hx := stream_inv (F := G) heps heps' hepsB ha ha' hd0 hd0' hx0 hst l hl.le
    have hp : d0 * (1 / 2) ^ l ≤ d0 := mul_le_of_le_one_right hd0 (pow_le_one₀ (by norm_num) (by norm_num))
    have h2 := nrm_sq (ngptStream eps epsB factor st G x0 l)
    nlinarith [hx.2, nrm_nonneg (ngptStream eps epsB factor st G x0 l)]
  refine ngpt_transport h heps heps' hepsB hA hL hd0 hd0' hx0 hS hΔ hK (by positivity) hlam fun l hl => ?_
  have h1 := half (G := F) h.step_le l hl
  have h2 := half (G := F') h.step_le' l hl
  refine ⟨?_, ?_, ?_⟩
  · nlinarith [hF l hl (ngptStream eps epsB factor step F x0 l)]
  · nlinarith [hF' l hl (ngptStream eps epsB factor step F x0 l)]
  · nlinarith [hF' l hl (ngptStream eps epsB factor step' F' x0 l)]

/-! ### The executed MLP branch -/

section Mlp

open TensorEngine.Rules.TrainedDeep (OpG actOK_relu linear_sub linear_subW)

variable {m : ℕ} {ka kb : ℝ}

/-- The nGPT MLP branch before its norm (`prenorm_mlp_stack(stream="normalized")`: the block reads the stream
    directly): W_b relu(W_a x). -/
def ngptMlp (ka kb : ℝ) (Wa : Fin m → Fin n → ℝ) (Wb : Fin n → Fin m → ℝ) (x : Fin n → ℝ) :
    Fin n → ℝ :=
  linear kb Wb fun r => relu (linear ka Wa x r)

lemma nrm_of_opG {nn : ℕ} {k α : ℝ} {W : Fin m → Fin nn → ℝ} (hα : 0 ≤ α) (h : OpG k W α)
    (x : Fin nn → ℝ) :
    nrm (linear k W x) ≤ α * nrm x :=
  nrm_le_of_ms_le (v := linear k W x) (w := x) hα (by
    have := h x
    simp only [TensorEngine.Rules.TrainedDeep.ms, meanSquare_eq] at this
    exact this)

lemma nrm_relu_sub (u v : Fin m → ℝ) : nrm (fun r => relu (u r) - relu (v r)) ≤ nrm (fun r => u r - v r) := by
  simpa using nrm_le_mul zero_le_one _ (fun r => u r - v r) fun r => actOK_relu.2 (u r) (v r)

lemma ngptMlp_lip {aA aB : ℝ} {Wa : Fin m → Fin n → ℝ} {Wb : Fin n → Fin m → ℝ} (haA : 0 ≤ aA)
    (haB : 0 ≤ aB)
    (hA : OpG ka Wa aA) (hB : OpG kb Wb aB) (x y : Fin n → ℝ) :
    nrm (fun i => ngptMlp ka kb Wa Wb x i - ngptMlp ka kb Wa Wb y i) ≤ aB * aA * nrm (fun i => x i - y i) := by
  simp only [ngptMlp]
  rw [linear_sub]
  refine (nrm_of_opG haB hB _).trans ?_
  rw [mul_assoc]
  refine mul_le_mul_of_nonneg_left ((nrm_relu_sub _ _).trans ?_) haB
  rw [linear_sub]
  exact nrm_of_opG haA hA _

lemma ngptMlp_own {aA aB dA dB : ℝ} {Wa Wa' : Fin m → Fin n → ℝ} {Wb Wb' : Fin n → Fin m → ℝ} (haA : 0 ≤ aA)
    (haB : 0 ≤ aB) (hdA : 0 ≤ dA) (hdB : 0 ≤ dB) (hA : OpG ka Wa aA) (hB' : OpG kb Wb' aB)
    (hdA' : OpG ka (fun r a => Wa' r a - Wa r a) dA) (hdB' : OpG kb (fun a r => Wb' a r - Wb a r) dB)
    (x : Fin n → ℝ) :
    nrm (fun i => ngptMlp ka kb Wa' Wb' x i - ngptMlp ka kb Wa Wb x i) ≤ (dB * aA + aB * dA) * nrm x := by
  set h := fun r => relu (linear ka Wa x r)
  set h' := fun r => relu (linear ka Wa' x r)
  have e : (fun i => ngptMlp ka kb Wa' Wb' x i - ngptMlp ka kb Wa Wb x i)
      = fun i => linear kb (fun a r => Wb' a r - Wb a r) h i + linear kb Wb' (fun r => h' r - h r) i := by
    funext i
    have p1 := congrFun (linear_subW kb Wb Wb' h) i
    have p2 := congrFun (linear_sub kb Wb' h' h) i
    simp only [ngptMlp] at *
    rw [← p1, ← p2]
    ring
  have hh : nrm h ≤ aA * nrm x := by
    refine (nrm_le_mul zero_le_one _ (linear ka Wa x) fun r => ?_).trans ?_
    · simpa only [one_mul] using actOK_relu.1 (linear ka Wa x r)
    · simpa only [one_mul] using nrm_of_opG haA hA x
  have hdh : nrm (fun r => h' r - h r) ≤ dA * nrm x := by
    refine (nrm_relu_sub _ _).trans ?_
    rw [linear_subW]
    exact nrm_of_opG hdA hdA' x
  rw [e]
  calc _ ≤ _ := nrm_add_le _ _
    _ ≤ dB * nrm h + aB * nrm (fun r => h' r - h r) :=
        add_le_add (nrm_of_opG hdB hdB' h) (nrm_of_opG haB hB' _)
    _ ≤ dB * (aA * nrm x) + aB * (dA * nrm x) := by gcongr
    _ = _ := by ring

/-- **The executed nGPT MLP stack at α = 1**: blocks W_b relu(W_a x) with RMS operator envelopes aA (W_a, W_a'), aB
    (W_b') and per-unit movements λdA, λdB, steps as in `Hist`; with the init branch RMS ≥ 2β at the init states and
    λ(Δ + K·2(2S + AΔ/β)e^C) ≤ β (K = aB aA, Δ = dB aA + aB dA), the trained final stream is within
    λ·2(2S + AΔ/β)·e^C of the init one and each block's own update moves its output by at most λ·2(2S + AΔ/β)/L.
    Verifies the engine's α = 1 normalised-stream rows on `prenorm_mlp_stack(stream="normalized")`. -/
theorem ngpt_mlp_transport {Wa Wa' : ℕ → Fin m → Fin n → ℝ} {Wb Wb' : ℕ → Fin n → Fin m → ℝ}
    {aA aB dA dB : ℝ}
    (hstep : ∀ l < L, ∀ i, |factor * step l i| ≤ A / L) (hstep' : ∀ l < L, ∀ i, |factor * step' l i| ≤ A / L)
    (hdstep : ∀ l < L, ∀ i, |factor * step' l i - factor * step l i| ≤ lam * S / L)
    (haA : 0 ≤ aA) (haB : 0 ≤ aB) (hdA : 0 ≤ dA) (hdB : 0 ≤ dB)
    (hA : ∀ l < L, OpG ka (Wa l) aA) (hA' : ∀ l < L, OpG ka (Wa' l) aA) (hB' : ∀ l < L, OpG kb (Wb' l) aB)
    (hdA' : ∀ l < L, OpG ka (fun r a => Wa' l r a - Wa l r a) (lam * dA))
    (hdB' : ∀ l < L, OpG kb (fun a r => Wb' l a r - Wb l a r) (lam * dB))
    (heps : 0 ≤ eps) (heps' : eps ≤ 1 / 4) (hepsB : 0 ≤ epsB) (hA0 : 0 ≤ A) (hL : 32 * A ≤ L) (hd0 : 0 ≤ d0)
    (hd0' : d0 ≤ 1 / 8) (hx0 : SInv eps d0 x0) (hS : 0 ≤ S) (hβ : 0 < β) (hlam : 0 ≤ lam)
    (hbf0 : ∀ l < L, 2 * β ≤ nrm (ngptMlp ka kb (Wa l) (Wb l)
      (ngptStream eps epsB factor step (fun l => ngptMlp ka kb (Wa l) (Wb l)) x0 l)))
    (hsmall : lam * ((dB * aA + aB * dA) + aB * aA * ((2 * (2 * S + A * (dB * aA + aB * dA) / β))
      * Real.exp (4 * d0 + (18 + 2 * (aB * aA) / β) * A))) ≤ β) :
    nrm (fun i => ngptStream eps epsB factor step' (fun l => ngptMlp ka kb (Wa' l) (Wb' l)) x0 L i
        - ngptStream eps epsB factor step (fun l => ngptMlp ka kb (Wa l) (Wb l)) x0 L i)
        ≤ lam * (2 * (2 * S + A * (dB * aA + aB * dA) / β)) * Real.exp (4 * d0 + (18 + 2 * (aB * aA) / β) * A) ∧
      ∀ l < L, nrm (fun i => ngptBlock eps epsB factor (step' l) (ngptMlp ka kb (Wa' l) (Wb' l))
            (ngptStream eps epsB factor step (fun l => ngptMlp ka kb (Wa l) (Wb l)) x0 l) i
          - ngptBlock eps epsB factor (step l) (ngptMlp ka kb (Wa l) (Wb l))
            (ngptStream eps epsB factor step (fun l => ngptMlp ka kb (Wa l) (Wb l)) x0 l) i)
        ≤ lam * (2 * (2 * S + A * (dB * aA + aB * dA) / β)) / L := by
  have h : Hist L factor A S (dB * aA + aB * dA) (aB * aA) lam step step' (fun l => ngptMlp ka kb (Wa l) (Wb l))
      (fun l => ngptMlp ka kb (Wa' l) (Wb' l)) :=
    ⟨hstep, hstep', hdstep, fun l hl => ngptMlp_lip haA haB (hA' l hl) (hB' l hl), fun l hl x hx => by
      refine (ngptMlp_own haA haB (by positivity) (by positivity) (hA l hl) (hB' l hl) (hdA' l hl) (hdB' l hl)
        x).trans ?_
      have : 0 ≤ dB * aA + aB * dA := by positivity
      calc _ = lam * (dB * aA + aB * dA) * nrm x := by ring
        _ ≤ lam * (dB * aA + aB * dA) * 1 := by gcongr
        _ = _ := by ring⟩
  exact ngpt_transport_init_bf h heps heps' hepsB hA0 hL hd0 hd0' hx0 hS (by positivity) (by positivity) hβ hlam
    hbf0 hsmall

end Mlp

end TensorEngine.DepthRay

